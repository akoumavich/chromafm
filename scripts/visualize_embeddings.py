"""Publication-grade 2D embedding & failure-mode diagnostics saved directly to local disk.

Generates 4 high-DPI PNG figures on the local machine (e.g. `figures/embeddings/` on SageMaker Studio)
from any trained ChromaFM checkpoint (strictly MS1-only inference):
  1. `01_global_studies_vs_sample_types.png`
     2x2 grid (2D PCA top row, 2D UMAP/t-SNE bottom row):
       - Left: colored by Study ID (visually verifying batch mixing & cosine silhouette)
       - Right: colored by Sample Type / Polarity (biological POS/NEG, pooled_qc, blank)
  2. `02_within_study_batch_vs_biology.png`
     Multi-row per-study deep dive on the richest held-out clinical studies:
       - Col 1: Raw MS1 2D PCA (or ChromaFM colored by Assay/Polarity for multi-assay studies)
       - Col 2: ChromaFM h_bio 2D projection colored by Analytical Batch / Assay / Run-Order Quartile
       - Col 3: ChromaFM h_bio 2D projection (same coordinates) colored by Biological Phenotype Class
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
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from chromafm.corpus.worker import s3_download_file
from chromafm.model.architecture import ChromaFMConfig, ChromaFMModel
from chromafm.model.dataset import DiskBackedChromaFMDataset, make_collate_fn, sync_corpus_for_training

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


def _nonlinear_2d(x: np.ndarray, *, seed: int = 42) -> tuple[np.ndarray, str]:
    """Compute 2D UMAP if `umap-learn` is installed, otherwise scikit-learn cosine t-SNE, else PCA."""
    n = x.shape[0]
    if n < 5:
        coords, _ = _pca_2d(x)
        return coords, "PCA"
    try:
        import umap  # type: ignore[import-not-found]

        n_nb = max(5, min(25, n // 4))
        reducer = umap.UMAP(n_neighbors=n_nb, min_dist=0.25, metric="cosine", random_state=seed)
        return np.asarray(reducer.fit_transform(x), dtype=np.float64), "UMAP"
    except Exception:
        pass
    try:
        from sklearn.manifold import TSNE  # type: ignore[import-not-found]

        perp = max(3.0, min(30.0, (n - 1) / 3.0))
        reducer = TSNE(
            n_components=2,
            perplexity=perp,
            metric="cosine",
            init="pca",
            learning_rate="auto",
            random_state=seed,
        )
        return np.asarray(reducer.fit_transform(x), dtype=np.float64), "t-SNE"
    except Exception:
        coords, _ = _pca_2d(x)
        return coords, "PCA"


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
    uniq = sorted(set(study_ids))
    if len(uniq) < 2 or len(embs) < 4:
        return None
    dist = np.clip(1.0 - (embs @ embs.T), 0.0, 2.0)
    s_arr = np.array([uniq.index(s) for s in study_ids], dtype=np.int64)
    vals: list[float] = []
    for i in range(len(embs)):
        same = (s_arr == s_arr[i]) & (np.arange(len(embs)) != i)
        if not np.any(same):
            continue
        a_i = float(np.mean(dist[i, same]))
        b_i = min(float(np.mean(dist[i, s_arr == c])) for c in range(len(uniq)) if c != s_arr[i] and np.any(s_arr == c))
        vals.append((b_i - a_i) / max(a_i, b_i, 1e-12))
    return round(float(np.mean(vals)), 4) if vals else None


def _build_raw_ms1_matrix(ds: DiskBackedChromaFMDataset, idxs: list[int]) -> np.ndarray:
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
    # Zero-mean unit-variance per feature for clean PCA
    std = np.std(mat, axis=0, keepdims=True)
    mat = (mat - np.mean(mat, axis=0, keepdims=True)) / np.where(std > 1e-6, std, 1.0)
    return mat


def _infer_polarity_tag(assay_id: str) -> str:
    up = assay_id.upper()
    if "NEG" in up:
        return "NEG"
    if "POS" in up:
        return "POS"
    return "UNK"


def _sample_type_label(role: str, assay_id: str) -> str:
    if role == "pooled_qc":
        return "Pooled QC"
    if role == "blank":
        return "Blank"
    if role == "standard":
        return "Standard"
    pol = _infer_polarity_tag(assay_id)
    return f"Biological ({pol})" if pol != "UNK" else "Biological"


def _select_showcase_studies(
    ds: DiskBackedChromaFMDataset,
    explicit_studies: list[str] | None,
    max_studies: int = 4,
) -> list[str]:
    """Pick the richest held-out studies with >=2 biological classes (preferring multi-assay/batch studies)."""
    if explicit_studies:
        avail = {e.study_id for e in ds.index_entries}
        return [s for s in explicit_studies if s in avail]

    by_study: dict[str, list[int]] = defaultdict(list)
    for i, e in enumerate(ds.index_entries):
        by_study[e.study_id].append(i)

    scored: list[tuple[float, str]] = []
    for sid, idxs in by_study.items():
        bio_labels = [
            str(ds.index_entries[i].phenotype_label)
            for i in idxs
            if ds.index_entries[i].role == "biological" and ds.index_entries[i].phenotype_label
        ]
        counts = Counter(bio_labels)
        valid_cls = [c for c, cnt in counts.items() if cnt >= 4]
        if len(valid_cls) < 2:
            continue
        n_assays = len({ds.index_entries[i].assay_id for i in idxs})
        n_bio = sum(counts[c] for c in valid_cls)
        # Strongly prioritize studies with multiple assays/batches AND rich class counts
        score = (1000.0 if n_assays >= 2 else 0.0) + min(n_bio, 300) + 25.0 * len(valid_cls)
        scored.append((score, sid))

    scored.sort(reverse=True)
    return [sid for _, sid in scored[:max_studies]]


def _run_order_quartiles(run_ids: list[str]) -> list[str]:
    """Derive 4 run-order/batch-drift quartiles from lexicographic run_id order within a study-assay."""
    n = len(run_ids)
    order = np.argsort(np.array(run_ids, dtype=object))
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)
    labels: list[str] = []
    for r in rank:
        q = min(3, int(4 * r // max(n, 1)))
        labels.append(f"Batch/Order Q{q + 1}")
    return labels


@torch.no_grad()
def _encode_dataset(
    model: ChromaFMModel,
    ds: DiskBackedChromaFMDataset,
    *,
    device: torch.device,
    use_bf16: bool,
) -> np.ndarray:
    loader = DataLoader(
        ds,
        batch_size=24,
        shuffle=False,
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
) -> dict[str, object]:
    """Encode runs MS1-only and render 4 local diagnostic PNG figures."""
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
    cfg = ChromaFMConfig(**cfg_dict)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model = ChromaFMModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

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

    embs = _encode_dataset(model, ds, device=device, use_bf16=use_bf16)
    study_ids = [e.study_id for e in ds.index_entries]
    assay_ids = [e.assay_id for e in ds.index_entries]
    roles = [e.role for e in ds.index_entries]
    bios = [e.biospecimen_id for e in ds.index_entries]
    sample_types = [_sample_type_label(e.role, e.assay_id) for e in ds.index_entries]

    sil = _study_silhouette_cosine(embs, study_ids)
    pca_coords, (v1, v2) = _pca_2d(embs)
    nl_coords, nl_name = _nonlinear_2d(embs, seed=seed)

    saved_files: list[str] = []

    # ------------------------------------------------------------------
    # Figure 1: Global Embeddings colored by Study ID & Sample Type
    # ------------------------------------------------------------------
    top_studies = [s for s, _ in Counter(study_ids).most_common(12)]
    study_cmap = plt.get_cmap("tab20")
    study_color_map = {s: study_cmap(i / 20.0) for i, s in enumerate(top_studies)}

    type_palette = {
        "Biological (POS)": "#1f77b4",
        "Biological (NEG)": "#ff7f0e",
        "Biological": "#2ca02c",
        "Pooled QC": "#d62728",
        "Blank": "#7f7f7f",
        "Standard": "#9467bd",
    }

    fig, axes = plt.subplots(2, 2, figsize=(16, 13), dpi=220)
    proj_rows = [
        (pca_coords, f"2D PCA (PC1 {v1:.1f}%, PC2 {v2:.1f}%)"),
        (nl_coords, f"2D {nl_name} (cosine metric)"),
    ]
    for r_i, (coords, proj_lbl) in enumerate(proj_rows):
        # Left: Study ID
        ax = axes[r_i, 0]
        other_mask = np.array([s not in study_color_map for s in study_ids], dtype=bool)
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
            m = np.array([s == sid for s in study_ids], dtype=bool)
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

        # Right: Sample Type / Polarity
        ax2 = axes[r_i, 1]
        for stype in ["Biological (POS)", "Biological (NEG)", "Biological", "Blank", "Standard", "Pooled QC"]:
            m = np.array([t == stype for t in sample_types], dtype=bool)
            if not np.any(m):
                continue
            is_qc = stype == "Pooled QC"
            ax2.scatter(
                coords[m, 0],
                coords[m, 1],
                s=34 if is_qc else 15,
                alpha=0.92 if is_qc else 0.55,
                marker="D" if is_qc else "o",
                edgecolors="black" if is_qc else "none",
                linewidths=0.4 if is_qc else 0.0,
                color=type_palette.get(stype, "#333333"),
                label=f"{stype} ({int(m.sum())})",
            )
        ax2.set_title(f"{proj_lbl} — Colored by Sample Type & Polarity", fontsize=11, fontweight="bold")
        ax2.grid(alpha=0.2)
        if r_i == 0:
            ax2.legend(fontsize=8.5, loc="best", framealpha=0.9, markerscale=1.2)

    fig.suptitle(
        f"ChromaFM Held-Out Sample Embeddings ({len(ds)} runs across {len(set(study_ids))} unseen studies, MS1-only)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    f1 = out_dir / "01_global_studies_vs_sample_types.png"
    fig.savefig(f1, dpi=220)
    plt.close(fig)
    saved_files.append(str(f1))

    # ------------------------------------------------------------------
    # Figure 2: Within-Study Batch / Polarity vs Biological Classes
    # ------------------------------------------------------------------
    showcase = _select_showcase_studies(ds, studies, max_studies=4)
    if showcase:
        fig, axes = plt.subplots(len(showcase), 3, figsize=(18, 5.0 * len(showcase)), dpi=220)
        if len(showcase) == 1:
            axes = np.expand_dims(axes, axis=0)
        tab10 = plt.get_cmap("tab10")

        for row_i, sid in enumerate(showcase):
            s_idxs = [
                i
                for i, e in enumerate(ds.index_entries)
                if e.study_id == sid and e.role == "biological" and e.phenotype_label
            ]
            s_assays = sorted({ds.index_entries[i].assay_id for i in s_idxs})
            s_emb = embs[s_idxs]
            s_phenos = [str(ds.index_entries[i].phenotype_label) for i in s_idxs]
            top_phenos = [p for p, _ in Counter(s_phenos).most_common(6)]
            p_colors = {p: tab10(k / 10.0) for k, p in enumerate(top_phenos)}

            # Compute 2D ChromaFM projection for this study
            c_pca, (cv1, cv2) = _pca_2d(s_emb)
            # For Col 1: Raw MS1 PCA on largest assay (so batch vs biology is directly comparable!)
            assay_counts = Counter(ds.index_entries[i].assay_id for i in s_idxs)
            main_assay = assay_counts.most_common(1)[0][0]
            main_local = [k for k, idx_g in enumerate(s_idxs) if ds.index_entries[idx_g].assay_id == main_assay]
            raw_mat = _build_raw_ms1_matrix(ds, [s_idxs[k] for k in main_local])
            r_pca, (rv1, rv2) = _pca_2d(raw_mat)

            # Col 1: Raw MS1 PCA colored by Biological Class
            ax0 = axes[row_i, 0]
            for p in top_phenos:
                m = [k for k, loc in enumerate(main_local) if s_phenos[loc] == p]
                if not m:
                    continue
                ax0.scatter(
                    r_pca[m, 0],
                    r_pca[m, 1],
                    s=28,
                    alpha=0.80,
                    color=p_colors[p],
                    label=f"{p[:22]} ({len(m)})",
                )
            ax0.set_title(f"{sid} ({main_assay})\nRaw MS1 PCA ({rv1:.0f}%+{rv2:.0f}%) — Biology", fontsize=10, fontweight="bold")
            ax0.grid(alpha=0.2)
            ax0.legend(fontsize=7.5, loc="best", framealpha=0.85)

            # Col 2: ChromaFM h_bio colored by Analytical Batch (Assay/Polarity if multi-assay, else Run-Order Quartiles)
            ax1 = axes[row_i, 1]
            if len(s_assays) >= 2:
                batch_labels = [ds.index_entries[i].assay_id for i in s_idxs]
                batch_title = f"{sid} (all {len(s_assays)} assays)\nChromaFM h_bio PCA ({cv1:.0f}%+{cv2:.0f}%) — Assay/Batch"
            else:
                batch_labels = _run_order_quartiles([ds.index_entries[i].run_id for i in s_idxs])
                batch_title = f"{sid}\nChromaFM h_bio PCA ({cv1:.0f}%+{cv2:.0f}%) — Run-Order Batch"
            uniq_b = sorted(set(batch_labels))
            b_cmap = plt.get_cmap("Set2")
            for bi, bl in enumerate(uniq_b):
                m = np.array([x == bl for x in batch_labels], dtype=bool)
                ax1.scatter(
                    c_pca[m, 0],
                    c_pca[m, 1],
                    s=28,
                    alpha=0.80,
                    color=b_cmap(bi / max(len(uniq_b), 1)),
                    label=f"{bl[:22]} ({int(m.sum())})",
                )
            ax1.set_title(batch_title, fontsize=10, fontweight="bold")
            ax1.grid(alpha=0.2)
            ax1.legend(fontsize=7.5, loc="best", framealpha=0.85)

            # Col 3: ChromaFM h_bio (EXACT SAME coordinates as Col 2!) colored by Biological Class
            ax2 = axes[row_i, 2]
            for p in top_phenos:
                m = np.array([x == p for x in s_phenos], dtype=bool)
                ax2.scatter(
                    c_pca[m, 0],
                    c_pca[m, 1],
                    s=28,
                    alpha=0.82,
                    color=p_colors[p],
                    label=f"{p[:22]} ({int(m.sum())})",
                )
            ax2.set_title(
                f"{sid}\nChromaFM h_bio PCA ({cv1:.0f}%+{cv2:.0f}%) — Biological Class",
                fontsize=10,
                fontweight="bold",
            )
            ax2.grid(alpha=0.2)
            ax2.legend(fontsize=7.5, loc="best", framealpha=0.85)

        fig.suptitle(
            "Within-Study View: Raw MS1 vs ChromaFM Batch Mixing & Biological Class Separation (Unseen Studies)",
            fontsize=13,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.975])
        f2 = out_dir / "02_within_study_batch_vs_biology.png"
        fig.savefig(f2, dpi=220)
        plt.close(fig)
        saved_files.append(str(f2))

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
            # Draw lines between same-biospecimen twins across assays, colored by Rank-1 hit vs miss
            hits = 0
            tot = 0
            drawn: set[tuple[int, int]] = set()
            for loc_i, g_i in enumerate(idxs):
                if not bios[g_i]:
                    continue
                partners = [
                    loc_j
                    for loc_j, g_j in enumerate(idxs)
                    if loc_j != loc_i and bios[g_j] == bios[g_i] and assay_ids[g_j] != assay_ids[g_i]
                ]
                cands = [loc_j for loc_j, g_j in enumerate(idxs) if assay_ids[g_j] != assay_ids[g_i]]
                if not partners or len(cands) < 2:
                    continue
                sims = sub_emb[cands] @ sub_emb[loc_i]
                top1 = cands[int(np.argmax(sims))]
                is_hit = top1 in partners
                tot += 1
                if is_hit:
                    hits += 1
                p0 = partners[0]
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
            r1 = hits / max(tot, 1)
            ax.set_title(
                f"{sid} Multi-Method Twins\nR@1={r1:.1%} ({hits}/{tot}) | PCA {tv1:.0f}%+{tv2:.0f}%",
                fontsize=10.5,
                fontweight="bold",
            )
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8, loc="best", framealpha=0.85)

        fig.suptitle(
            "Multi-Method Twin Alignment (Green Lines = Top-1 Hit, Red Lines = Miss)",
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
    # Figure 4: Embedding Geometry & Failure-Mode Diagnostics
    # ------------------------------------------------------------------
    rng = np.random.default_rng(seed)
    cmat = embs @ embs.T
    n = len(embs)
    diff_study_cos: list[float] = []
    same_study_diff_subj_cos: list[float] = []
    twin_cos: list[float] = []
    qc_cos: list[float] = []

    for i in range(n):
        for j in range(i + 1, n):
            val = float(cmat[i, j])
            if study_ids[i] != study_ids[j]:
                if len(diff_study_cos) < 50000 or rng.random() < 0.05:
                    diff_study_cos.append(val)
            else:
                if roles[i] == "pooled_qc" and roles[j] == "pooled_qc":
                    qc_cos.append(val)
                elif bios[i] and bios[i] == bios[j] and assay_ids[i] != assay_ids[j]:
                    twin_cos.append(val)
                else:
                    same_study_diff_subj_cos.append(val)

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
        (twin_cos, f"Multi-Method Twins (mean={np.mean(twin_cos):.2f}, n={len(twin_cos)})" if twin_cos else "", "#2ca02c"),
        (qc_cos, f"Pooled-QC Replicates (mean={np.mean(qc_cos):.2f}, n={len(qc_cos)})" if qc_cos else "", "#d62728"),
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

    summary = {
        "n_runs": len(ds),
        "n_studies": len(set(study_ids)),
        "study_cosine_silhouette": sil,
        "nonlinear_method": nl_name,
        "effective_rank": round(erank, 2),
        "dims_for_90pct_var": d90,
        "mean_cos_diff_study": round(float(np.mean(diff_study_cos)), 4) if diff_study_cos else None,
        "mean_cos_same_study": round(float(np.mean(same_study_diff_subj_cos)), 4) if same_study_diff_subj_cos else None,
        "mean_cos_twins": round(float(np.mean(twin_cos)), 4) if twin_cos else None,
        "mean_cos_qc": round(float(np.mean(qc_cos)), 4) if qc_cos else None,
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
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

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
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
