"""Publication-grade 2D embedding & failure-mode diagnostics saved directly to local disk.

Generates 5 high-DPI PNG figures on the local machine (e.g. `figures/embeddings/` on SageMaker Studio)
from any trained ChromaFM checkpoint (strictly MS1-only inference):
  1. `01_global_studies_vs_sample_types.png`
     3x2 grid (Row 1 = 2D PCA, Row 2 = 2D UMAP, Row 3 = 2D t-SNE):
       - Left: colored by Study ID (visually verifying batch mixing & cosine silhouette)
       - Right: colored by Biological Sample Matrix / Organism Class
  2. `02a_within_study_pca.png` & `02b_within_study_umap.png`
     4-column per-study deep dive on the richest held-out clinical studies (both linear PCA and UMAP):
       - Col 1: Raw MS1 colored by Analytical Batch / Injection-Order Quartile
       - Col 2: ChromaFM h_bio colored by Analytical Batch / Assay / Injection-Order
       - Col 3: Raw MS1 (same coords as Col 1) colored by Biological Phenotype / Class
       - Col 4: ChromaFM h_bio (same coords as Col 2) colored by Biological Phenotype / Class
  3. `03_multi_method_twin_alignment.png`
     Zoom-in on held-out studies with paired multi-method twins (e.g. POS <-> NEG of same biospecimen),
     connecting twin pairs (green = Rank-1 hit, red = miss) with per-study R@1 / R@5 / Random stats.
  4. `04_embedding_geometry_diagnostics.png`
     Failure-mode diagnostics:
       - Left: Pairwise cosine similarity distributions (Different-Study vs Same-Study Diff-Subject
         vs Multi-Method Twins vs Pooled-QC Replicates) — exposes anisotropy, GRL repulsion, or collapse.
       - Right: Singular-value / PCA cumulative variance spectrum + effective rank of h_bio.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from chromafm.corpus.worker import s3_download_file
from chromafm.model.architecture import ChromaFMConfig, ChromaFMModel
from chromafm.model.batch_correction import combat_batch_correct, qc_rlsc_drift_correct
from chromafm.model.client_eval import render_client_embeddings_figures
from chromafm.model.dataset import DiskBackedChromaFMDataset, make_collate_fn, sync_corpus_for_training
from chromafm.model.twin_eval import (
    canonicalize_tissue_matrix,
    is_cross_tissue_pair,
    is_same_matrix_pair,
)

DEFAULT_CORPUS = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/corpus"


def _pca_2d(x: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    """Fast exact 2D PCA via centered SVD; returns (coords [N, 2], (var_pc1_pct, var_pc2_pct))."""
    x_f = np.asarray(x, dtype=np.float64)
    if x_f.shape[0] < 2:
        return np.zeros((x_f.shape[0], 2), dtype=np.float64), (0.0, 0.0)
    xc = x_f - np.mean(x_f, axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    tot_var = float(np.sum(s**2))
    if tot_var <= 1e-12:
        return np.zeros((x_f.shape[0], 2), dtype=np.float64), (0.0, 0.0)
    k = min(2, vt.shape[0])
    proj = xc @ vt[:k].T
    if k == 1:
        proj = np.hstack([proj, np.zeros((x_f.shape[0], 1), dtype=np.float64)])
        return proj, (100.0 * float(s[0] ** 2) / tot_var, 0.0)
    return proj, (100.0 * float(s[0] ** 2) / tot_var, 100.0 * float(s[1] ** 2) / tot_var)


def _umap_2d(x: np.ndarray, *, metric: str = "cosine", seed: int = 42) -> np.ndarray | None:
    """Compute 2D UMAP if `umap-learn` is installed; returns None if unavailable."""
    n = x.shape[0]
    if n < 6:
        return None
    try:
        import umap  # type: ignore[import-not-found]

        n_nb = max(5, min(25, n // 4))
        reducer = umap.UMAP(n_neighbors=n_nb, min_dist=0.25, metric=metric, random_state=seed)
        return np.asarray(reducer.fit_transform(x), dtype=np.float64)
    except Exception:
        return None


def _tsne_2d(x: np.ndarray, *, metric: str = "cosine", seed: int = 42) -> np.ndarray | None:
    """Compute 2D t-SNE via scikit-learn with PCA init; returns None if unavailable."""
    n = x.shape[0]
    if n < 6:
        return None
    try:
        from sklearn.manifold import TSNE  # type: ignore[import-not-found]

        perp = max(3.0, min(30.0, (n - 1) / 3.0))
        reducer = TSNE(
            n_components=2,
            perplexity=perp,
            metric=metric,
            init="pca",
            learning_rate="auto",
            random_state=seed,
        )
        return np.asarray(reducer.fit_transform(x), dtype=np.float64)
    except Exception:
        return None


def _effective_rank(x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute Roy-Vetterli effective rank, singular values, and cumulative variance explained."""
    xc = np.asarray(x, dtype=np.float64) - np.mean(x, axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(xc, full_matrices=False)
    s2 = s**2
    tot = float(np.sum(s2))
    if tot <= 1e-12:
        return 0.0, s, np.zeros_like(s)
    p = s2 / tot
    p_pos = p[p > 1e-12]
    erank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    cumvar = np.cumsum(p)
    return erank, s, cumvar


def _study_silhouette_cosine(embs: np.ndarray, study_ids: list[str]) -> float | None:
    """Exact cosine silhouette score in O(N*C*D) via cluster centroids (~50,000x faster than O(N^2*C))."""
    uniq = sorted(set(study_ids))
    c_num = len(uniq)
    n = len(embs)
    if c_num < 2 or n < 4:
        return None
    u = np.asarray(embs, dtype=np.float64)
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    s_map = {s: idx for idx, s in enumerate(uniq)}
    s_arr = np.array([s_map[s] for s in study_ids], dtype=np.int64)

    counts = np.bincount(s_arr, minlength=c_num).astype(np.float64)
    sums = np.zeros((c_num, u.shape[1]), dtype=np.float64)
    np.add.at(sums, s_arr, u)
    centroids = sums / np.maximum(counts[:, None], 1.0)

    mean_dist = np.clip(1.0 - (u @ centroids.T), 0.0, 2.0)
    own_cnt = counts[s_arr]
    valid = own_cnt > 1.0
    if not np.any(valid):
        return None
    own_dot = np.sum(u[valid] * sums[s_arr[valid]], axis=1) - 1.0
    a_vals = np.clip(1.0 - own_dot / (own_cnt[valid] - 1.0), 0.0, 2.0)

    md_valid = mean_dist[valid].copy()
    md_valid[np.arange(md_valid.shape[0]), s_arr[valid]] = np.inf
    b_vals = np.min(md_valid, axis=1)

    sil_vals = (b_vals - a_vals) / np.maximum(np.maximum(a_vals, b_vals), 1e-12)
    return round(float(np.mean(sil_vals)), 4)


def _zscore_cols(mat: np.ndarray) -> np.ndarray:
    std = np.std(mat, axis=0, keepdims=True)
    return ((mat - np.mean(mat, axis=0, keepdims=True)) / np.where(std > 1e-6, std, 1.0)).astype(np.float32)


def _build_raw_ms1_matrix(ds: DiskBackedChromaFMDataset, idxs: list[int], *, zscore: bool = True) -> np.ndarray:
    samples = [ds[i] for i in idxs]
    feat_to_col: dict[str, int] = {}
    for s in samples:
        if s.feature_ids:
            for fid in s.feature_ids:
                if fid not in feat_to_col:
                    feat_to_col[fid] = len(feat_to_col)
    if not feat_to_col:
        return np.zeros((len(samples), 1), dtype=np.float32)
    mat = np.zeros((len(samples), len(feat_to_col)), dtype=np.float32)
    for r_i, s in enumerate(samples):
        if s.feature_ids:
            for j, fid in enumerate(s.feature_ids):
                mat[r_i, feat_to_col[fid]] = float(s.normalized_abundance[j])
    return _zscore_cols(mat) if zscore else mat


_MISSING_TOKENS = {
    "",
    "none",
    "null",
    "nan",
    "na",
    "n/a",
    "-",
    "missing",
    "missing value",
    "not applicable",
    "not collected",
    "not specified",
    "not available",
    "unknown",
}


def _clean_meta_str(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    return "" if s.lower() in _MISSING_TOKENS else s


def _load_run_ontology_map(assay_dirs: list[Path]) -> dict[tuple[str, str], dict[str, str]]:
    """Read `runs_metadata.parquet` per assay for organism, tissue/matrix, batch, and biological classes."""
    out: dict[tuple[str, str], dict[str, str]] = {}
    cols = (
        "run_id",
        "ncbi_taxon",
        "uberon_tissue",
        "doid_disease",
        "biological_sex",
        "life_stage",
        "batch_id",
        "injection_order",
        "phenotype_label",
    )
    for adir in assay_dirs:
        mpath = adir / "runs_metadata.parquet"
        if not mpath.exists():
            continue
        try:
            mdf = pd.read_parquet(mpath)
        except Exception:
            continue
        uid = adir.name
        present = [c for c in cols if c in mdf.columns]
        if "run_id" not in present:
            continue
        for rec in mdf[present].to_dict(orient="records"):
            rid = _clean_meta_str(rec.get("run_id"))
            if not rid:
                continue
            out[(uid, rid)] = {c: _clean_meta_str(rec.get(c)) for c in present if c != "run_id"}
    return out


def _classify_bio_matrix(meta: dict[str, str], role: str) -> str:
    """Map (ncbi_taxon, uberon_tissue) into clean high-level biological sample-type categories."""
    if role == "blank":
        return "Blank / Control"
    tax = meta.get("ncbi_taxon", "").lower()
    tis = meta.get("uberon_tissue", "").lower()
    joined = f"{tax} {tis}".strip()
    if not joined:
        return "Unannotated"

    is_human = any(k in tax for k in ("homo sapiens", "human", "9606"))
    is_rodent_animal = any(
        k in tax
        for k in (
            "mus musculus",
            "mouse",
            "rattus",
            "rat",
            "sus scrofa",
            "bos taurus",
            "danio",
            "zebrafish",
            "gallus",
            "drosophila",
            "caenorhabditis",
            "canis",
            "macaca",
            "animal",
            "fish",
            "coral",
        )
    )
    is_plant = any(
        k in joined
        for k in (
            "arabidopsis",
            "plant",
            "leaf",
            "leaves",
            "root",
            "seed",
            "fruit",
            "flower",
            "stem",
            "oryza",
            "zea mays",
            "solanum",
            "vitis",
            "triticum",
            "nicotiana",
            "brassica",
            "botanical",
        )
    )
    is_microbe = any(
        k in joined
        for k in (
            "escherichia",
            "bacteria",
            "staphylococcus",
            "pseudomonas",
            "streptomyces",
            "bacillus",
            "saccharomyces",
            "yeast",
            "candida",
            "aspergillus",
            "fungi",
            "fungus",
            "microb",
            "culture",
            "cell line",
            "hela",
            "hek293",
        )
    )

    if any(k in tis for k in ("plasma", "serum")):
        return "Human Plasma/Serum" if (is_human or not is_rodent_animal) else "Animal Plasma/Serum"
    if any(k in tis for k in ("blood", "erythrocyte", "leukocyte", "pbmc")):
        return "Human Blood" if (is_human or not is_rodent_animal) else "Animal Blood"
    if "urine" in tis:
        return "Human Urine" if (is_human or not is_rodent_animal) else "Animal Urine"
    if any(k in tis for k in ("feces", "faeces", "stool", "fecal", "gut", "cecum", "colon")):
        return "Human Feces/Gut" if (is_human or not is_rodent_animal) else "Animal Feces/Gut"
    if is_plant:
        return "Plant / Botanical"
    if is_microbe:
        return "Microbe / Cell Culture"
    if is_human:
        if tis:
            return "Human Tissue/Fluid"
        return "Human (Matrix Unspec.)"
    if is_rodent_animal:
        return "Mouse / Animal Tissue"
    if any(k in joined for k in ("soil", "water", "sediment", "marine", "ocean", "food", "milk", "beer", "wine", "coffee", "tea")):
        return "Food / Environmental"
    if tis:
        return "Other Tissue/Biofluid"
    return "Unannotated"


def _best_study_bio_labels(
    ds: DiskBackedChromaFMDataset,
    idxs: list[int],
    ont_map: dict[tuple[str, str], dict[str, str]],
) -> tuple[list[str], str] | None:
    """Pick the cleanest biological grouping variable within a study (phenotype -> disease -> tissue -> sex -> life_stage)."""
    candidates: list[tuple[str, list[str]]] = [
        ("Phenotype", [_clean_meta_str(ds.index_entries[i].phenotype_label) for i in idxs]),
    ]
    for col, title in (
        ("doid_disease", "Disease"),
        ("uberon_tissue", "Tissue/Matrix"),
        ("biological_sex", "Sex"),
        ("life_stage", "Life Stage"),
    ):
        vals = [
            ont_map.get((ds.index_entries[i].unit_id, ds.index_entries[i].run_id), {}).get(col, "")
            for i in idxs
        ]
        candidates.append((title, vals))

    best: tuple[float, list[str], str] | None = None
    for title, vals in candidates:
        counts = Counter(v for v in vals if v)
        valid_cls = [c for c, cnt in counts.items() if cnt >= 5]
        if len(valid_cls) < 2 or len(valid_cls) > 10:
            continue
        covered = sum(counts[c] for c in valid_cls)
        # Prefer high coverage & crisp 2-6 class groupings
        score = float(covered) + (40.0 if title in ("Phenotype", "Disease", "Tissue/Matrix") else 0.0)
        if best is None or score > best[0]:
            best = (score, vals, title)
    return (best[1], best[2]) if best is not None else None


def _select_showcase_studies(
    ds: DiskBackedChromaFMDataset,
    ont_map: dict[tuple[str, str], dict[str, str]],
    explicit_studies: list[str] | None,
    max_studies: int = 4,
) -> list[str]:
    """Pick the LARGEST studies with both batch/assay variation and >=2 clear biological classes."""
    if explicit_studies:
        avail = {e.study_id for e in ds.index_entries}
        return [s for s in explicit_studies if s in avail]

    by_study: dict[str, list[int]] = defaultdict(list)
    for i, e in enumerate(ds.index_entries):
        if e.role == "biological":
            by_study[e.study_id].append(i)

    scored: list[tuple[float, str]] = []
    for sid, idxs in by_study.items():
        if len(idxs) < 20:
            continue
        bio_res = _best_study_bio_labels(ds, idxs, ont_map)
        if bio_res is None:
            continue
        vals, _ = bio_res
        counts = Counter(v for v in vals if v)
        valid_cls = [c for c, cnt in counts.items() if cnt >= 5]
        n_covered = sum(counts[c] for c in valid_cls)
        n_assays = len({ds.index_entries[i].assay_id for i in idxs})
        batches = {
            ont_map.get((ds.index_entries[i].unit_id, ds.index_entries[i].run_id), {}).get("batch_id", "")
            for i in idxs
        }
        batches.discard("")
        has_real_batch = (n_assays >= 2) or (len(batches) >= 2)
        # Strongly prioritize LARGE multi-assay/multi-batch studies so clusters are unmistakable!
        score = (500.0 if has_real_batch else 0.0) + float(min(n_covered, 400)) * 2.0 + 15.0 * len(valid_cls)
        scored.append((score, sid))

    scored.sort(reverse=True)
    return [sid for _, sid in scored[:max_studies]]


def _run_order_quartiles(run_ids: list[str], inj_orders: list[str] | None = None) -> list[str]:
    """Derive 4 run-order/batch-drift quartiles from numeric injection_order (or lexicographic run_id)."""
    n = len(run_ids)
    keys: list[tuple[int, float, str]] = []
    for i, rid in enumerate(run_ids):
        raw_ord = inj_orders[i] if (inj_orders is not None and i < len(inj_orders)) else ""
        try:
            keys.append((0, float(raw_ord), rid))
        except (TypeError, ValueError):
            keys.append((1, 0.0, rid))
    order = sorted(range(n), key=lambda i: keys[i])
    rank = np.empty(n, dtype=np.int64)
    for pos, orig_i in enumerate(order):
        rank[orig_i] = pos
    labels: list[str] = []
    for r in rank:
        q = min(3, int(4 * r // max(n, 1)))
        labels.append(f"Run-Order Q{q + 1}")
    return labels


@torch.no_grad()
def _encode_dataset(
    model: ChromaFMModel,
    ds: DiskBackedChromaFMDataset,
    *,
    device: torch.device,
    use_bf16: bool,
) -> np.ndarray:
    vis_nw = min(4, max(0, (os.cpu_count() or 2) // 4)) if len(ds) >= 64 else 0
    loader = DataLoader(
        ds,
        batch_size=64,
        shuffle=False,
        num_workers=vis_nw,
        pin_memory=device.type == "cuda",
        collate_fn=make_collate_fn(ds, mask_ratio=0.0, ms2_embed_dim=model.cfg.ms2_embed_dim, training=False),
    )
    parts: list[np.ndarray] = []
    for batch in loader:
        av = bool(batch["token_mask"].all().item())
        bdev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(
                mz=bdev["mz"],
                kmd=bdev["kmd"],
                relative_rt=bdev["relative_rt"],
                abundance=bdev["abundance"],
                intensity_rank=bdev.get("intensity_rank"),
                dqs=bdev["dqs"],
                eic_patches=bdev["eic_patches"],
                iso_features=bdev["iso_features"],
                token_mask=bdev["token_mask"],
                analyzer_id=bdev["analyzer_id"],
                polarity_id=bdev["polarity_id"],
                chrom_id=bdev["chrom_id"],
                abundance_mask=None,
                grl_lambda=0.0,
                all_valid=av,
                compute_ms2=False,
            )
        parts.append(out.sample_embedding.float().cpu().numpy())
    return np.concatenate(parts, axis=0)


def _stratified_subsample_indices(labels: list[str], max_points: int, seed: int = 42) -> np.ndarray:
    """Select up to `max_points` indices stratified proportionally across study labels."""
    n = len(labels)
    if max_points <= 0 or n <= max_points:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    by_lbl: dict[str, list[int]] = defaultdict(list)
    for i, lb in enumerate(labels):
        by_lbl[lb].append(i)
    chosen: list[int] = []
    frac = float(max_points) / float(n)
    for lb in sorted(by_lbl.keys()):
        idxs = by_lbl[lb]
        k = max(1, min(len(idxs), int(round(len(idxs) * frac))))
        if k >= len(idxs):
            chosen.extend(idxs)
        else:
            chosen.extend(rng.choice(idxs, size=k, replace=False).tolist())
    arr = np.array(sorted(set(chosen)), dtype=np.int64)
    if arr.size > max_points:
        arr = np.sort(rng.choice(arr, size=max_points, replace=False))
    return arr


def generate_visualizations(
    checkpoint_path: str,
    corpus_location: str,
    output_dir: str,
    *,
    split: str = "heldout",
    max_tokens: int = 1022,
    min_dqs: float = 0.35,
    cache_dir: str = "/tmp/chromafm_train_cache",
    studies: list[str] | None = None,
    seed: int = 42,
    load_embeddings_path: str | None = None,
    max_tsne_points: int = 6000,
) -> dict[str, object]:
    """Encode runs MS1-only (or reuse cached eval_phase2 embeddings) and render local diagnostic PNGs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    if checkpoint_path.startswith("s3://"):
        local_ckpt = cdir / "chromafm_vis.pt"
        s3_download_file(checkpoint_path, local_ckpt)
    else:
        local_ckpt = Path(checkpoint_path)

    ckpt = torch.load(local_ckpt, map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["config"])
    cfg_dict.setdefault("use_signed_abundance_pooling", False)
    cfg_dict.setdefault("n_pool_queries", 1)
    cfg_dict.setdefault("eic_encoder", "conv1d")
    cfg_dict.setdefault("dino_prototypes", 0)
    cfg_dict.setdefault("use_intensity_rank", False)
    cfg_dict.setdefault("use_contrastive_proj", False)
    cfg_dict.setdefault("use_sample_center", False)
    cfg = ChromaFMConfig(**cfg_dict)

    splits = ckpt.get("splits", {})
    if split == "heldout":
        allowed = set(splits.get("val", [])) | set(splits.get("test", []))
    elif split in ("train", "val", "test"):
        allowed = set(splits.get(split, []))
    else:
        allowed = set()

    dedup = cfg.iso_dim >= 12
    assay_dirs = sync_corpus_for_training(corpus_location, cache_dir=cdir)
    ds = DiskBackedChromaFMDataset.from_assay_dirs(
        assay_dirs,
        allowed_studies=allowed if allowed else None,
        max_tokens=max_tokens,
        min_dqs=min_dqs,
        deduplicate_compounds=dedup,
        token_cache_dir=cdir / "_token_shards",
    )
    if len(ds) < 4:
        raise RuntimeError(f"Need at least 4 runs to visualize (got {len(ds)}).")

    embs: np.ndarray | None = None
    if load_embeddings_path and Path(load_embeddings_path).exists():
        z = np.load(load_embeddings_path, allow_pickle=True)
        if "embs" in z and "unit_ids" in z and "run_ids" in z:
            z_embs = np.asarray(z["embs"], dtype=np.float32)
            z_uids = [str(x) for x in z["unit_ids"].tolist()]
            z_rids = [str(x) for x in z["run_ids"].tolist()]
            ds_keys = [(e.unit_id, e.run_id) for e in ds.index_entries]
            if len(z_uids) == len(ds_keys) and list(zip(z_uids, z_rids, strict=True)) == ds_keys:
                embs = z_embs
                print(f"[viz] Loaded {len(embs)} cached embeddings from {load_embeddings_path}", flush=True)
            else:
                z_map = {(u, r): i for i, (u, r) in enumerate(zip(z_uids, z_rids, strict=True))}
                if all(k in z_map for k in ds_keys):
                    embs = np.stack([z_embs[z_map[k]] for k in ds_keys], axis=0)
                    print(f"[viz] Matched {len(embs)} cached embeddings from {load_embeddings_path}", flush=True)

    if embs is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        model = ChromaFMModel(cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        model.eval()
        embs = _encode_dataset(model, ds, device=device, use_bf16=use_bf16)

    used_units = {e.unit_id for e in ds.index_entries}
    ont_map = _load_run_ontology_map([d for d in assay_dirs if d.name in used_units])
    study_ids = [e.study_id for e in ds.index_entries]
    assay_ids = [e.assay_id for e in ds.index_entries]
    roles = [e.role for e in ds.index_entries]
    bios = [e.biospecimen_id for e in ds.index_entries]
    bio_matrices = [
        _classify_bio_matrix(ont_map.get((e.unit_id, e.run_id), {}), e.role)
        for e in ds.index_entries
    ]
    run_matrices = [
        canonicalize_tissue_matrix(ont_map.get((e.unit_id, e.run_id), {}).get("uberon_tissue"), e.assay_id)
        for e in ds.index_entries
    ]

    sil = _study_silhouette_cosine(embs, study_ids)
    ann_idx = [i for i, m in enumerate(bio_matrices) if m not in ("Unannotated", "Blank / Control")]
    matrix_sil = (
        _study_silhouette_cosine(embs[ann_idx], [bio_matrices[i] for i in ann_idx])
        if len(ann_idx) >= 10
        else None
    )
    all_idx = np.arange(len(embs), dtype=np.int64)
    nl_idx = _stratified_subsample_indices(study_ids, max_tsne_points, seed=seed)
    pca_coords, (v1, v2) = _pca_2d(embs)
    umap_coords = _umap_2d(embs[nl_idx], metric="cosine", seed=seed)
    tsne_coords = _tsne_2d(embs[nl_idx], metric="cosine", seed=seed)

    saved_files: list[str] = []

    # ------------------------------------------------------------------
    # Figure 1: Global Embeddings — 3 rows (PCA, UMAP, t-SNE) x 2 cols (Study ID, Bio Matrix)
    # ------------------------------------------------------------------
    top_studies = [s for s, _ in Counter(study_ids).most_common(12)]
    study_cmap = plt.get_cmap("tab20")
    study_color_map = {s: study_cmap(i / 20.0) for i, s in enumerate(top_studies)}

    matrix_palette = {
        "Human Plasma/Serum": "#d62728",
        "Human Blood": "#e377c2",
        "Human Urine": "#ff7f0e",
        "Human Feces/Gut": "#8c564b",
        "Human Tissue/Fluid": "#9467bd",
        "Human (Matrix Unspec.)": "#f7b6d2",
        "Animal Plasma/Serum": "#17becf",
        "Animal Blood": "#aec7e8",
        "Animal Urine": "#ffbb78",
        "Animal Feces/Gut": "#c49c94",
        "Mouse / Animal Tissue": "#1f77b4",
        "Plant / Botanical": "#2ca02c",
        "Microbe / Cell Culture": "#bcbd22",
        "Food / Environmental": "#393b79",
        "Other Tissue/Biofluid": "#637939",
        "Blank / Control": "#7f7f7f",
        "Unannotated": "#d9d9d9",
    }
    mat_counts = Counter(bio_matrices)
    ordered_mats = [m for m, _ in mat_counts.most_common() if m != "Unannotated"]

    nl_tag = f", n={nl_idx.size}" if nl_idx.size < len(embs) else ""
    proj_rows: list[tuple[np.ndarray, np.ndarray, str]] = [
        (pca_coords, all_idx, f"2D PCA (PC1 {v1:.1f}%, PC2 {v2:.1f}%)"),
    ]
    nl_methods_used: list[str] = []
    if umap_coords is not None:
        proj_rows.append((umap_coords, nl_idx, f"2D UMAP (cosine metric{nl_tag})"))
        nl_methods_used.append("UMAP")
    if tsne_coords is not None:
        proj_rows.append((tsne_coords, nl_idx, f"2D t-SNE (cosine metric{nl_tag})"))
        nl_methods_used.append("t-SNE")

    fig, axes = plt.subplots(len(proj_rows), 2, figsize=(16, 6.4 * len(proj_rows)), dpi=220)
    if len(proj_rows) == 1:
        axes = np.expand_dims(axes, axis=0)
    for r_i, (coords, row_idx, proj_lbl) in enumerate(proj_rows):
        r_studies = [study_ids[int(k)] for k in row_idx]
        r_mats = [bio_matrices[int(k)] for k in row_idx]
        # Left: Study ID
        ax = axes[r_i, 0]
        other_mask = np.array([s not in study_color_map for s in r_studies], dtype=bool)
        if np.any(other_mask):
            ax.scatter(
                coords[other_mask, 0],
                coords[other_mask, 1],
                s=12,
                alpha=0.30,
                color="#cccccc",
                label=f"Other ({int(other_mask.sum())})",
                linewidths=0,
            )
        for sid in top_studies:
            m = np.array([s == sid for s in r_studies], dtype=bool)
            ax.scatter(
                coords[m, 0],
                coords[m, 1],
                s=16,
                alpha=0.72,
                color=study_color_map[sid],
                label=f"{sid} ({int(m.sum())})",
                linewidths=0,
            )
        ax.set_title(f"{proj_lbl} — Colored by Study ID (sil={sil})", fontsize=11, fontweight="bold")
        ax.grid(alpha=0.2)
        if r_i == 0:
            ax.legend(fontsize=7.5, ncol=2, loc="best", framealpha=0.85, markerscale=1.4)

        # Right: Biological Sample Matrix / Organism Class
        ax2 = axes[r_i, 1]
        unann_m = np.array([t == "Unannotated" for t in r_mats], dtype=bool)
        if np.any(unann_m):
            ax2.scatter(
                coords[unann_m, 0],
                coords[unann_m, 1],
                s=11,
                alpha=0.25,
                color=matrix_palette["Unannotated"],
                label=f"Unannotated ({int(unann_m.sum())})",
                linewidths=0,
            )
        for mtype in ordered_mats[:12]:
            m = np.array([t == mtype for t in r_mats], dtype=bool)
            if not np.any(m):
                continue
            ax2.scatter(
                coords[m, 0],
                coords[m, 1],
                s=20,
                alpha=0.78,
                color=matrix_palette.get(mtype, "#333333"),
                label=f"{mtype} ({int(m.sum())})",
                linewidths=0,
            )
        ax2.set_title(
            f"{proj_lbl} — Colored by Biological Sample Matrix (sil={matrix_sil})",
            fontsize=11,
            fontweight="bold",
        )
        ax2.grid(alpha=0.2)
        if r_i == 0:
            ax2.legend(fontsize=7.8, ncol=2, loc="best", framealpha=0.9, markerscale=1.3)

    fig.suptitle(
        f"ChromaFM Sample Embeddings ({len(ds)} runs across {len(set(study_ids))} studies, split={split}, MS1-only)",
        fontsize=13,
        fontweight="bold",
        y=0.996,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    f1 = out_dir / "01_global_studies_vs_sample_types.png"
    fig.savefig(f1, dpi=220)
    plt.close(fig)
    saved_files.append(str(f1))

    # ------------------------------------------------------------------
    # Figure 2a (PCA) & Figure 2b (UMAP): 4-column Within-Study Batch/Order vs Biology
    #   Col 1: Raw MS1 (Batch / Run-Order) | Col 2: ChromaFM h_bio (Batch / Assay / Run-Order)
    #   Col 3: Raw MS1 (Phenotype / Class) | Col 4: ChromaFM h_bio (Phenotype / Class)
    # ------------------------------------------------------------------
    showcase = _select_showcase_studies(ds, ont_map, studies, max_studies=4)
    if showcase:
        tab10 = plt.get_cmap("tab10")
        b_cmap = plt.get_cmap("Set2")
        study_payloads: list[dict[str, object]] = []

        for sid in showcase:
            all_bio_idxs = [i for i, e in enumerate(ds.index_entries) if e.study_id == sid and e.role == "biological"]
            bio_res = _best_study_bio_labels(ds, all_bio_idxs, ont_map)
            if bio_res is None:
                continue
            raw_bio_vals, bio_var_name = bio_res
            s_idxs = [idx_g for idx_g, val in zip(all_bio_idxs, raw_bio_vals, strict=True) if val]
            s_phenos = [val for val in raw_bio_vals if val]
            s_assays = sorted({ds.index_entries[i].assay_id for i in s_idxs})
            s_emb = embs[s_idxs]
            top_phenos = [p for p, _ in Counter(s_phenos).most_common(6)]
            p_colors = {p: tab10(k / 10.0) for k, p in enumerate(top_phenos)}

            # Largest assay for Raw MS1 & Raw MS1 + Batch Correction baselines
            assay_counts = Counter(ds.index_entries[i].assay_id for i in s_idxs)
            main_assay = assay_counts.most_common(1)[0][0]
            main_local = [k for k, idx_g in enumerate(s_idxs) if ds.index_entries[idx_g].assay_id == main_assay]
            main_global = [s_idxs[k] for k in main_local]
            raw_mat_unnorm = _build_raw_ms1_matrix(ds, main_global, zscore=False)
            raw_mat = _zscore_cols(raw_mat_unnorm)

            # Raw MS1 batch / run-order labels
            raw_exp_batches = [
                ont_map.get((ds.index_entries[i].unit_id, ds.index_entries[i].run_id), {}).get("batch_id", "")
                for i in main_global
            ]
            has_exp_batches = len({b for b in raw_exp_batches if b}) >= 2
            if has_exp_batches:
                raw_batch_labels = [b or "Batch Unk" for b in raw_exp_batches]
                raw_batch_kind = "Analytical Batch"
            else:
                raw_inj = [
                    ont_map.get((ds.index_entries[i].unit_id, ds.index_entries[i].run_id), {}).get("injection_order", "")
                    for i in main_global
                ]
                raw_batch_labels = _run_order_quartiles([ds.index_entries[i].run_id for i in main_global], raw_inj)
                raw_batch_kind = "Run-Order Quartile"

            # Batch-corrected Raw MS1 baseline (priority: ComBat(batch) -> QC-RLSC(Pooled-QC) -> ComBat(Q1-Q4))
            main_qc_global = [
                i
                for i, e in enumerate(ds.index_entries)
                if e.study_id == sid and e.assay_id == main_assay and e.role == "pooled_qc"
            ]
            if has_exp_batches:
                raw_bc_mat = _zscore_cols(combat_batch_correct(raw_mat_unnorm, raw_batch_labels))
                raw_bc_label = "Raw MS1 + ComBat"
            elif len(main_qc_global) >= 4:
                joint_g = main_global + main_qc_global
                joint_raw = _build_raw_ms1_matrix(ds, joint_g, zscore=False)
                qmask = np.zeros(len(joint_g), dtype=bool)
                qmask[len(main_global) :] = True
                joint_keys: list[tuple[int, float, str]] = []
                for idx_j in joint_g:
                    ej = ds.index_entries[idx_j]
                    ord_s = ont_map.get((ej.unit_id, ej.run_id), {}).get("injection_order", "")
                    try:
                        joint_keys.append((0, float(ord_s), ej.run_id))
                    except (TypeError, ValueError):
                        joint_keys.append((1, 0.0, ej.run_id))
                if all(k[0] == 0 for k in joint_keys):
                    j_ord = np.array([k[1] for k in joint_keys], dtype=np.float64)
                else:
                    ord_idx = sorted(range(len(joint_g)), key=lambda pos: joint_keys[pos])
                    j_ord = np.empty(len(joint_g), dtype=np.float64)
                    for r_pos, orig_p in enumerate(ord_idx):
                        j_ord[orig_p] = float(r_pos)
                raw_bc_mat = _zscore_cols(qc_rlsc_drift_correct(joint_raw, qmask, run_order=j_ord)[: len(main_global)])
                raw_bc_label = "Raw MS1 + QC-RLSC"
            else:
                raw_bc_mat = _zscore_cols(combat_batch_correct(raw_mat_unnorm, raw_batch_labels))
                raw_bc_label = "Raw MS1 + ComBat(Q1-Q4)"

            # ChromaFM batch / assay / run-order labels across all assays in this study
            cfm_exp_batches = [
                ont_map.get((ds.index_entries[i].unit_id, ds.index_entries[i].run_id), {}).get("batch_id", "")
                for i in s_idxs
            ]
            if len({b for b in cfm_exp_batches if b}) >= 2:
                cfm_batch_labels = [b or "Batch Unk" for b in cfm_exp_batches]
                cfm_batch_kind = "Analytical Batch"
            elif len(s_assays) >= 2:
                cfm_batch_labels = [ds.index_entries[i].assay_id for i in s_idxs]
                cfm_batch_kind = f"Assay/Method ({len(s_assays)})"
            else:
                cfm_inj = [
                    ont_map.get((ds.index_entries[i].unit_id, ds.index_entries[i].run_id), {}).get("injection_order", "")
                    for i in s_idxs
                ]
                cfm_batch_labels = _run_order_quartiles([ds.index_entries[i].run_id for i in s_idxs], cfm_inj)
                cfm_batch_kind = "Run-Order Quartile"

            main_emb = s_emb[main_local]
            c_pca, (cv1, cv2) = _pca_2d(s_emb)
            cm_pca, (cmv1, cmv2) = _pca_2d(main_emb)
            r_pca, (rv1, rv2) = _pca_2d(raw_mat)
            rbc_pca, (rbcv1, rbcv2) = _pca_2d(raw_bc_mat)
            c_umap = _umap_2d(s_emb, metric="cosine", seed=seed)
            cm_umap = _umap_2d(main_emb, metric="cosine", seed=seed)
            r_umap = _umap_2d(raw_mat, metric="euclidean", seed=seed)
            rbc_umap = _umap_2d(raw_bc_mat, metric="euclidean", seed=seed)
            c_tsne = _tsne_2d(s_emb, metric="cosine", seed=seed) if c_umap is None else None
            cm_tsne = _tsne_2d(main_emb, metric="cosine", seed=seed) if cm_umap is None else None
            r_tsne = _tsne_2d(raw_mat, metric="euclidean", seed=seed) if r_umap is None else None
            rbc_tsne = _tsne_2d(raw_bc_mat, metric="euclidean", seed=seed) if rbc_umap is None else None

            study_payloads.append(
                {
                    "sid": sid,
                    "main_assay": main_assay,
                    "main_local": main_local,
                    "n_all": len(s_idxs),
                    "s_phenos": s_phenos,
                    "bio_var_name": bio_var_name,
                    "top_phenos": top_phenos,
                    "p_colors": p_colors,
                    "raw_batch_labels": raw_batch_labels,
                    "raw_batch_kind": raw_batch_kind,
                    "raw_bc_label": raw_bc_label,
                    "cfm_batch_labels": cfm_batch_labels,
                    "cfm_batch_kind": cfm_batch_kind,
                    "c_pca": c_pca,
                    "c_pca_var": (cv1, cv2),
                    "cm_pca": cm_pca,
                    "cm_pca_var": (cmv1, cmv2),
                    "r_pca": r_pca,
                    "r_pca_var": (rv1, rv2),
                    "rbc_pca": rbc_pca,
                    "rbc_pca_var": (rbcv1, rbcv2),
                    "c_umap": c_umap,
                    "cm_umap": cm_umap,
                    "r_umap": r_umap,
                    "rbc_umap": rbc_umap,
                    "c_tsne": c_tsne,
                    "cm_tsne": cm_tsne,
                    "r_tsne": r_tsne,
                    "rbc_tsne": rbc_tsne,
                }
            )

        def _render_within_study_grid(mode: str, fname: str) -> None:
            if mode == "PCA":
                valid_rows = study_payloads
            elif mode == "UMAP":
                valid_rows = [
                    p
                    for p in study_payloads
                    if p["c_umap"] is not None
                    and p["cm_umap"] is not None
                    and p["r_umap"] is not None
                    and p["rbc_umap"] is not None
                ]
            else:
                valid_rows = [
                    p
                    for p in study_payloads
                    if p["c_tsne"] is not None
                    and p["cm_tsne"] is not None
                    and p["r_tsne"] is not None
                    and p["rbc_tsne"] is not None
                ]
            if not valid_rows:
                return
            fig2, axes2 = plt.subplots(len(valid_rows), 7, figsize=(38.5, 4.9 * len(valid_rows)), dpi=220)
            if len(valid_rows) == 1:
                axes2 = np.expand_dims(axes2, axis=0)

            for r_i, p in enumerate(valid_rows):
                sid = str(p["sid"])
                main_assay = str(p["main_assay"])
                main_local = p["main_local"]  # type: ignore[assignment]
                s_phenos = p["s_phenos"]  # type: ignore[assignment]
                bio_var_name = str(p["bio_var_name"])
                top_phenos = p["top_phenos"]  # type: ignore[assignment]
                p_colors = p["p_colors"]  # type: ignore[assignment]
                raw_batch_labels = p["raw_batch_labels"]  # type: ignore[assignment]
                raw_batch_kind = str(p["raw_batch_kind"])
                raw_bc_label = str(p["raw_bc_label"])
                cfm_batch_labels = p["cfm_batch_labels"]  # type: ignore[assignment]
                cfm_batch_kind = str(p["cfm_batch_kind"])

                if mode == "PCA":
                    r_xy = p["r_pca"]  # type: ignore[assignment]
                    rbc_xy = p["rbc_pca"]  # type: ignore[assignment]
                    cm_xy = p["cm_pca"]  # type: ignore[assignment]
                    c_xy = p["c_pca"]  # type: ignore[assignment]
                    rv1, rv2 = p["r_pca_var"]  # type: ignore[misc]
                    rbcv1, rbcv2 = p["rbc_pca_var"]  # type: ignore[misc]
                    cmv1, cmv2 = p["cm_pca_var"]  # type: ignore[misc]
                    cv1, cv2 = p["c_pca_var"]  # type: ignore[misc]
                    r_tag = f"PCA ({rv1:.0f}%+{rv2:.0f}%)"
                    rbc_tag = f"PCA ({rbcv1:.0f}%+{rbcv2:.0f}%)"
                    cm_tag = f"PCA ({cmv1:.0f}%+{cmv2:.0f}%)"
                    c_tag = f"PCA ({cv1:.0f}%+{cv2:.0f}%)"
                elif mode == "UMAP":
                    r_xy = p["r_umap"]  # type: ignore[assignment]
                    rbc_xy = p["rbc_umap"]  # type: ignore[assignment]
                    cm_xy = p["cm_umap"]  # type: ignore[assignment]
                    c_xy = p["c_umap"]  # type: ignore[assignment]
                    r_tag = "UMAP (euclidean)"
                    rbc_tag = "UMAP (euclidean)"
                    cm_tag = "UMAP (cosine)"
                    c_tag = "UMAP (cosine)"
                else:
                    r_xy = p["r_tsne"]  # type: ignore[assignment]
                    rbc_xy = p["rbc_tsne"]  # type: ignore[assignment]
                    cm_xy = p["cm_tsne"]  # type: ignore[assignment]
                    c_xy = p["c_tsne"]  # type: ignore[assignment]
                    r_tag = "t-SNE (euclidean)"
                    rbc_tag = "t-SNE (euclidean)"
                    cm_tag = "t-SNE (cosine)"
                    c_tag = "t-SNE (cosine)"

                uniq_rb = sorted(set(raw_batch_labels))
                # Cols 1-3: Batch / Run-Order Mixing (Raw MS1 vs Raw MS1 + BatchCorr vs ChromaFM h_bio)
                for col_i, (xy_plot, method_lbl) in enumerate(
                    [
                        (r_xy, f"Raw MS1 {r_tag}"),
                        (rbc_xy, f"{raw_bc_label} {rbc_tag}"),
                        (cm_xy, f"ChromaFM h_bio {cm_tag}"),
                    ]
                ):
                    ax_b = axes2[r_i, col_i]
                    for bi, bl in enumerate(uniq_rb[:8]):
                        m = np.array([x == bl for x in raw_batch_labels], dtype=bool)
                        ax_b.scatter(
                            xy_plot[m, 0],
                            xy_plot[m, 1],
                            s=26,
                            alpha=0.82,
                            color=b_cmap(bi / max(min(len(uniq_rb), 8), 1)),
                            label=f"{bl[:22]} ({int(m.sum())})",
                        )
                    ax_b.set_title(
                        f"{sid} ({main_assay[:22]}, n={len(main_local)})\n{method_lbl} — {raw_batch_kind}",
                        fontsize=8.8,
                        fontweight="bold",
                    )
                    ax_b.grid(alpha=0.2)
                    if col_i == 0:
                        ax_b.legend(fontsize=7.0, loc="best", framealpha=0.85)

                # Cols 4-6: Biological Class Separation (Raw MS1 vs Raw MS1 + BatchCorr vs ChromaFM h_bio)
                for off_i, (xy_plot, method_lbl) in enumerate(
                    [
                        (r_xy, f"Raw MS1 {r_tag}"),
                        (rbc_xy, f"{raw_bc_label} {rbc_tag}"),
                        (cm_xy, f"ChromaFM h_bio {cm_tag}"),
                    ]
                ):
                    ax_p = axes2[r_i, 3 + off_i]
                    for ph in top_phenos:
                        m = [k for k, loc in enumerate(main_local) if s_phenos[loc] == ph]
                        if not m:
                            continue
                        ax_p.scatter(
                            xy_plot[m, 0],
                            xy_plot[m, 1],
                            s=26,
                            alpha=0.82,
                            color=p_colors[ph],
                            label=f"{ph[:22]} ({len(m)})",
                        )
                    ax_p.set_title(
                        f"{sid} ({main_assay[:22]}, n={len(main_local)})\n{method_lbl} — {bio_var_name}",
                        fontsize=8.8,
                        fontweight="bold",
                    )
                    ax_p.grid(alpha=0.2)
                    if off_i == 0:
                        ax_p.legend(fontsize=7.0, loc="best", framealpha=0.85)

                # Col 7: ChromaFM h_bio across ALL assays of this study colored by Assay/Polarity Method
                ax6 = axes2[r_i, 6]
                uniq_cb = sorted(set(cfm_batch_labels))
                for bi, bl in enumerate(uniq_cb[:8]):
                    m = np.array([x == bl for x in cfm_batch_labels], dtype=bool)
                    ax6.scatter(
                        c_xy[m, 0],
                        c_xy[m, 1],
                        s=26,
                        alpha=0.80,
                        color=b_cmap(bi / max(min(len(uniq_cb), 8), 1)),
                        label=f"{bl[:22]} ({int(m.sum())})",
                    )
                ax6.set_title(
                    f"{sid} (all assays, n={p['n_all']})\nChromaFM h_bio {c_tag} — {cfm_batch_kind}",
                    fontsize=8.8,
                    fontweight="bold",
                )
                ax6.grid(alpha=0.2)
                ax6.legend(fontsize=7.0, loc="best", framealpha=0.85)

            fig2.suptitle(
                f"Within-Study View ({mode}): Raw MS1 vs Raw MS1 + BatchCorr vs ChromaFM — "
                "Batch/Order (Cols 1-3), Biology (Cols 4-6) & Multi-Assay (Col 7)",
                fontsize=13,
                fontweight="bold",
                y=0.995,
            )
            fig2.tight_layout(rect=[0, 0, 1, 0.978])
            out_f = out_dir / fname
            fig2.savefig(out_f, dpi=220)
            plt.close(fig2)
            saved_files.append(str(out_f))

        _render_within_study_grid("PCA", "02a_within_study_pca.png")
        if any(p["c_umap"] is not None for p in study_payloads):
            _render_within_study_grid("UMAP", "02b_within_study_umap.png")
        else:
            _render_within_study_grid("t-SNE", "02b_within_study_tsne.png")

    # ------------------------------------------------------------------
    # Figure 3: Multi-Method Twin Alignment Zoom-in
    # ------------------------------------------------------------------
    twin_studies: list[tuple[int, str]] = []
    for sid in sorted(set(study_ids)):
        idxs = [i for i in range(len(ds)) if study_ids[i] == sid and bios[i]]
        by_bio: dict[str, set[str]] = defaultdict(set)
        for i in idxs:
            by_bio[str(bios[i])].add(assay_ids[i])
        n_pairs = sum(1 for a_set in by_bio.values() if len(a_set) >= 2)
        if n_pairs >= 5:
            twin_studies.append((n_pairs, sid))
    twin_studies.sort(reverse=True)
    twin_show = [sid for _, sid in twin_studies[:3]]

    if twin_show:
        fig, axes = plt.subplots(1, len(twin_show), figsize=(6.2 * len(twin_show), 5.6), dpi=220)
        if len(twin_show) == 1:
            axes = [axes]
        for ax, sid in zip(axes, twin_show, strict=True):
            idxs = [i for i in range(len(ds)) if study_ids[i] == sid]
            sub_emb = embs[idxs]
            coords, (tv1, tv2) = _pca_2d(sub_emb)
            sub_assays = sorted({assay_ids[i] for i in idxs})
            markers = ["o", "^", "s", "D"]
            colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
            for ai, aid in enumerate(sub_assays):
                m = np.array([assay_ids[idxs[k]] == aid for k in range(len(idxs))], dtype=bool)
                ax.scatter(
                    coords[m, 0],
                    coords[m, 1],
                    s=34,
                    alpha=0.80,
                    marker=markers[ai % len(markers)],
                    color=colors[ai % len(colors)],
                    label=f"{aid} ({int(m.sum())})",
                    zorder=3,
                )
            # Draw lines between SAME-MATRIX twins across assays (colored by Rank-1 hit vs miss);
            # report Cross-Tissue R@1 separately when the study spans multiple organs/biofluids.
            sm_hits = 0
            sm_tot = 0
            ct_hits = 0
            ct_tot = 0
            drawn: set[tuple[int, int]] = set()
            for loc_i, g_i in enumerate(idxs):
                if not bios[g_i]:
                    continue
                mi = run_matrices[g_i]
                sm_partners = [
                    loc_j
                    for loc_j, g_j in enumerate(idxs)
                    if loc_j != loc_i
                    and bios[g_j] == bios[g_i]
                    and assay_ids[g_j] != assay_ids[g_i]
                    and is_same_matrix_pair(mi, run_matrices[g_j])
                ]
                sm_cands = [
                    loc_j
                    for loc_j, g_j in enumerate(idxs)
                    if assay_ids[g_j] != assay_ids[g_i] and is_same_matrix_pair(mi, run_matrices[g_j])
                ]
                if sm_partners and len(sm_cands) >= 2:
                    sims = sub_emb[sm_cands] @ sub_emb[loc_i]
                    top1 = sm_cands[int(np.argmax(sims))]
                    is_hit = top1 in sm_partners
                    sm_tot += 1
                    if is_hit:
                        sm_hits += 1
                    p0 = sm_partners[0]
                    edge = (min(loc_i, p0), max(loc_i, p0))
                    if edge not in drawn:
                        drawn.add(edge)
                        ax.plot(
                            [coords[loc_i, 0], coords[p0, 0]],
                            [coords[loc_i, 1], coords[p0, 1]],
                            color="#2ca02c" if is_hit else "#d62728",
                            alpha=0.55 if is_hit else 0.18,
                            linewidth=1.3 if is_hit else 0.6,
                            zorder=2,
                        )
                ct_partners = [
                    loc_j
                    for loc_j, g_j in enumerate(idxs)
                    if loc_j != loc_i
                    and bios[g_j] == bios[g_i]
                    and assay_ids[g_j] != assay_ids[g_i]
                    and is_cross_tissue_pair(mi, run_matrices[g_j])
                ]
                ct_cands = [
                    loc_j
                    for loc_j, g_j in enumerate(idxs)
                    if assay_ids[g_j] != assay_ids[g_i] and is_cross_tissue_pair(mi, run_matrices[g_j])
                ]
                if ct_partners and len(ct_cands) >= 2:
                    ct_sims = sub_emb[ct_cands] @ sub_emb[loc_i]
                    ct_top1 = ct_cands[int(np.argmax(ct_sims))]
                    ct_tot += 1
                    if ct_top1 in ct_partners:
                        ct_hits += 1
            sm_r1 = sm_hits / max(sm_tot, 1)
            if ct_tot > 0:
                ct_r1 = ct_hits / max(ct_tot, 1)
                title_line2 = f"Same-Matrix R@1={sm_r1:.1%} ({sm_hits}/{sm_tot}) | Cross-Tissue={ct_r1:.1%}"
            else:
                title_line2 = f"Same-Matrix R@1={sm_r1:.1%} ({sm_hits}/{sm_tot}) | PCA {tv1:.0f}%+{tv2:.0f}%"
            ax.set_title(
                f"{sid} Multi-Method Twins\n{title_line2}",
                fontsize=10.2,
                fontweight="bold",
            )
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8, loc="best", framealpha=0.85)

        fig.suptitle(
            "Multi-Method Twin Alignment — Same-Matrix Pairs (Green = Top-1 Hit, Red = Miss)",
            fontsize=13,
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        f3 = out_dir / "03_multi_method_twin_alignment.png"
        fig.savefig(f3, dpi=220)
        plt.close(fig)
        saved_files.append(str(f3))

    # ------------------------------------------------------------------
    # Figure 4: Embedding Geometry & Failure-Mode Diagnostics (Vectorized O(N) sampling!)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(seed)
    n = len(embs)
    diff_study_cos: list[float] = []
    same_study_diff_subj_cos: list[float] = []
    same_matrix_twin_cos: list[float] = []
    cross_tissue_twin_cos: list[float] = []
    qc_cos: list[float] = []
    qc_assay_means: list[float] = []

    # 1. Different-study pairs: vectorized random sampling (avoids 100M+ O(N^2) Python loop on 15k runs!)
    s_arr_str = np.asarray(study_ids, dtype=object)
    if len(set(study_ids)) >= 2 and n >= 2:
        n_draw = 150_000
        ia = rng.integers(0, n, size=n_draw)
        ib = rng.integers(0, n, size=n_draw)
        diff_m = s_arr_str[ia] != s_arr_str[ib]
        if np.any(diff_m):
            diff_study_cos = np.sum(embs[ia[diff_m]] * embs[ib[diff_m]], axis=1).astype(np.float64).tolist()

    # 2. Within-study pairs: exact vectorized matmul per study
    by_sid_idx: dict[str, list[int]] = defaultdict(list)
    for i, sid in enumerate(study_ids):
        by_sid_idx[sid].append(i)
    for sid, idxs in by_sid_idx.items():
        if len(idxs) < 2:
            continue
        sub_e = embs[idxs]
        sub_c = sub_e @ sub_e.T
        iu, ju = np.triu_indices(len(idxs), k=1)
        s_roles = np.asarray([roles[i] for i in idxs], dtype=object)
        s_assays = np.asarray([assay_ids[i] for i in idxs], dtype=object)
        s_bios = np.asarray([bios[i] or "" for i in idxs], dtype=object)
        s_mats = np.asarray([run_matrices[i] for i in idxs], dtype=object)

        is_qc_pair = (s_roles[iu] == "pooled_qc") & (s_roles[ju] == "pooled_qc") & (s_assays[iu] == s_assays[ju])
        if np.any(is_qc_pair):
            # Exclude mislabeled all-QC / >45%-QC assays from Figure 4 QC replicate curve
            for aid_u in sorted(set(s_assays.tolist())):
                a_mask = s_assays == aid_u
                n_a = int(np.sum(a_mask))
                q_mask = a_mask & (s_roles == "pooled_qc")
                n_q = int(np.sum(q_mask))
                if n_q >= 2 and (n_a < 10 or n_q <= 0.45 * n_a):
                    q_loc = np.flatnonzero(q_mask)
                    qi_u, qj_u = np.triu_indices(len(q_loc), k=1)
                    q_vals = sub_c[q_loc[qi_u], q_loc[qj_u]].astype(np.float64)
                    qc_cos.extend(q_vals.tolist())
                    qc_assay_means.append(float(np.mean(q_vals)))

        is_twin = (~is_qc_pair) & (s_bios[iu] != "") & (s_bios[iu] == s_bios[ju]) & (s_assays[iu] != s_assays[ju])
        if np.any(is_twin):
            is_ct_pair = (s_mats[iu] != "") & (s_mats[ju] != "") & (s_mats[iu] != s_mats[ju])
            sm_mask = is_twin & (~is_ct_pair)
            ct_mask = is_twin & is_ct_pair
            if np.any(sm_mask):
                same_matrix_twin_cos.extend(sub_c[iu[sm_mask], ju[sm_mask]].astype(np.float64).tolist())
            if np.any(ct_mask):
                cross_tissue_twin_cos.extend(sub_c[iu[ct_mask], ju[ct_mask]].astype(np.float64).tolist())

        is_diff_subj = (~is_qc_pair) & (~is_twin) & (s_roles[iu] != "pooled_qc") & (s_roles[ju] != "pooled_qc")
        if np.any(is_diff_subj):
            vals_ds = sub_c[iu[is_diff_subj], ju[is_diff_subj]]
            if vals_ds.size > 4000:
                vals_ds = rng.choice(vals_ds, size=4000, replace=False)
            same_study_diff_subj_cos.extend(vals_ds.astype(np.float64).tolist())

    erank, svals, cumvar = _effective_rank(embs)
    fig, (ax_hist, ax_spec) = plt.subplots(1, 2, figsize=(15, 5.5), dpi=220)

    bins = np.linspace(-1.0, 1.0, 60)
    for vals, lbl, col in (
        (diff_study_cos, f"Different Study (mean={np.mean(diff_study_cos):.2f})", "#7f7f7f"),
        (
            same_study_diff_subj_cos,
            f"Same Study, Diff Subject (mean={np.mean(same_study_diff_subj_cos):.2f})" if same_study_diff_subj_cos else "",
            "#1f77b4",
        ),
        (
            same_matrix_twin_cos,
            (
                f"Same-Matrix Twins (mean={np.mean(same_matrix_twin_cos):.2f}, n={len(same_matrix_twin_cos)})"
                if same_matrix_twin_cos
                else ""
            ),
            "#2ca02c",
        ),
        (
            cross_tissue_twin_cos,
            (
                f"Cross-Tissue Twins (mean={np.mean(cross_tissue_twin_cos):.2f}, n={len(cross_tissue_twin_cos)})"
                if cross_tissue_twin_cos
                else ""
            ),
            "#9467bd",
        ),
        (
            qc_cos,
            (
                f"Pooled-QC Replicates (mean={np.mean(qc_cos):.2f}, macro={np.mean(qc_assay_means):.2f}, n={len(qc_cos)})"
                if qc_cos and qc_assay_means
                else (f"Pooled-QC Replicates (mean={np.mean(qc_cos):.2f}, n={len(qc_cos)})" if qc_cos else "")
            ),
            "#d62728",
        ),
    ):
        if vals and lbl:
            ax_hist.hist(vals, bins=bins, density=True, histtype="stepfilled", alpha=0.28, color=col, label=lbl)
            ax_hist.hist(vals, bins=bins, density=True, histtype="step", linewidth=1.6, color=col)
    ax_hist.axvline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax_hist.set_xlabel("Cosine Similarity in h_bio", fontsize=10)
    ax_hist.set_ylabel("Density", fontsize=10)
    ax_hist.set_title("Pairwise Cosine Similarity Distributions (Anisotropy & Repulsion Check)", fontsize=11, fontweight="bold")
    ax_hist.legend(fontsize=8.5, loc="upper left")
    ax_hist.grid(alpha=0.2)

    k_show = min(64, len(cumvar))
    ax_spec.plot(np.arange(1, k_show + 1), cumvar[:k_show] * 100.0, linewidth=2.2, color="#1f77b4", label="Cumulative Variance (%)")
    ax_spec.axhline(90.0, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.7, label="90% Variance")
    ax_spec.set_xlabel("Principal Component Index", fontsize=10)
    ax_spec.set_ylabel("Cumulative Explained Variance (%)", fontsize=10)
    d90 = int(np.searchsorted(cumvar, 0.90) + 1) if len(cumvar) > 0 else 0
    ax_spec.set_title(
        f"h_bio Dimensionality Spectrum (Effective Rank={erank:.1f}/{embs.shape[1]}, d90={d90})",
        fontsize=11,
        fontweight="bold",
    )
    ax_spec.set_ylim(0, 102)
    ax_spec.legend(fontsize=9, loc="lower right")
    ax_spec.grid(alpha=0.25)

    fig.tight_layout()
    f4 = out_dir / "04_embedding_geometry_diagnostics.png"
    fig.savefig(f4, dpi=220)
    plt.close(fig)
    saved_files.append(str(f4))

    all_twin_cos = same_matrix_twin_cos + cross_tissue_twin_cos
    summary = {
        "n_runs": len(ds),
        "n_studies": len(set(study_ids)),
        "study_cosine_silhouette": sil,
        "bio_matrix_cosine_silhouette": matrix_sil,
        "bio_matrix_counts": dict(mat_counts.most_common(12)),
        "nonlinear_methods": nl_methods_used,
        "effective_rank": round(erank, 2),
        "dims_for_90pct_var": d90,
        "mean_cos_diff_study": round(float(np.mean(diff_study_cos)), 4) if diff_study_cos else None,
        "mean_cos_same_study": round(float(np.mean(same_study_diff_subj_cos)), 4) if same_study_diff_subj_cos else None,
        "mean_cos_twins": round(float(np.mean(all_twin_cos)), 4) if all_twin_cos else None,
        "mean_cos_same_matrix_twins": round(float(np.mean(same_matrix_twin_cos)), 4) if same_matrix_twin_cos else None,
        "mean_cos_cross_tissue_twins": round(float(np.mean(cross_tissue_twin_cos)), 4) if cross_tissue_twin_cos else None,
        "mean_cos_qc": round(float(np.mean(qc_cos)), 4) if qc_cos else None,
        "macro_cos_qc": round(float(np.mean(qc_assay_means)), 4) if qc_assay_means else None,
        "n_clean_qc_assays": len(qc_assay_means),
        "showcase_studies": showcase,
        "twin_studies": twin_show,
        "saved_figures": saved_files,
    }
    (out_dir / "embedding_diagnostics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Render local 2D PCA/UMAP & failure-mode embedding figures.")
    parser.add_argument("--checkpoint", required=True, help="Local path or s3:// URI to chromafm_best.pt.")
    parser.add_argument("--corpus", default=DEFAULT_CORPUS, help="Local corpus dir or s3://.../corpus prefix.")
    parser.add_argument("--cache-dir", default="/tmp/chromafm_train_cache", help="Shared local corpus cache dir.")
    parser.add_argument(
        "--output-dir",
        default="figures/embeddings",
        help="Local directory on the SageMaker box where PNG figures are written.",
    )
    parser.add_argument("--split", default="heldout", choices=["heldout", "val", "test", "train", "all"])
    parser.add_argument("--max-tokens", type=int, default=1022)
    parser.add_argument("--min-dqs", type=float, default=0.35)
    parser.add_argument("--studies", nargs="*", default=None, help="Optional explicit study IDs for Figure 2.")
    parser.add_argument(
        "--load-embeddings",
        default=None,
        help="Optional .npz saved by eval_phase2.py --save-embeddings (skips GPU re-encoding).",
    )
    parser.add_argument(
        "--max-tsne-points",
        type=int,
        default=6000,
        help="Stratified point cap for global 2D t-SNE/UMAP scatter plot (0 = all points; PCA/metrics always use all runs).",
    )
    parser.add_argument(
        "--client-dir",
        default=None,
        help="Optional extracted client eval dir or s3:// prefix to render dedicated 4x3 client PNGs.",
    )
    parser.add_argument(
        "--load-client-embeddings",
        default=None,
        help="Optional cached client embeddings .npz (auto-detected from --load-embeddings <stem>_client.npz if omitted).",
    )
    parser.add_argument(
        "--client-only",
        action="store_true",
        help="Render ONLY the client 4x3 embedding PNGs (skip public held-out figures).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary: dict[str, object] = {}
    if not args.client_only:
        summary = generate_visualizations(
            args.checkpoint,
            args.corpus,
            args.output_dir,
            split=args.split,
            max_tokens=args.max_tokens,
            min_dqs=args.min_dqs,
            cache_dir=args.cache_dir,
            studies=args.studies,
            seed=args.seed,
            load_embeddings_path=args.load_embeddings,
            max_tsne_points=args.max_tsne_points,
        )

    if args.client_dir:
        client_embs_p = args.load_client_embeddings
        if not client_embs_p and args.load_embeddings:
            ep = Path(args.load_embeddings)
            cand = ep.with_name(f"{ep.stem}_client{ep.suffix or '.npz'}")
            if cand.exists():
                client_embs_p = str(cand)
        client_viz = render_client_embeddings_figures(
            checkpoint_path=args.checkpoint,
            client_location=args.client_dir,
            output_dir=args.output_dir,
            max_tokens=args.max_tokens,
            min_dqs=args.min_dqs,
            cache_dir=Path(args.cache_dir),
            load_embeddings_path=client_embs_p,
            seed=args.seed,
        )
        summary["client_visualizations"] = client_viz

    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
