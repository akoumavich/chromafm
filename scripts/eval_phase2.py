"""Comprehensive Phase 2 zero-shot evaluation suite on strictly held-out studies (MS1-only inference).

Evaluates all three ChromaFM downstream goals:
  1. Within-study phenotype linear probe (AUROC & accuracy strictly inside each held-out study).
  2. Batch-invariant sample embeddings (Pooled-QC cosine, Multi-Method Twin R@1/R@5/MRR, study silhouette).
  3. Zero-shot MS1-only cross-study feature alignment (Sinkhorn OT Recall@1 / Recall@5 / MRR vs hidden MS2 pairs).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from chromafm.corpus.worker import s3_download_file, s3_object_exists
from chromafm.model.alignment import evaluate_zero_shot_alignment
from chromafm.model.architecture import ChromaFMConfig, ChromaFMModel
from chromafm.model.dataset import DiskBackedChromaFMDataset, make_collate_fn, sync_corpus_for_training

DEFAULT_CORPUS = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/corpus"


def _within_study_linear_probe(
    embs: np.ndarray,
    labels: list[str],
    *,
    seed: int = 42,
) -> dict[str, float] | None:
    """5-fold stratified logistic regression probe strictly inside one held-out study-assay."""
    counts: dict[str, int] = defaultdict(int)
    for lb in labels:
        counts[lb] += 1
    valid_classes = sorted(c for c, cnt in counts.items() if cnt >= 4)
    if len(valid_classes) < 2:
        return None

    keep = [i for i, lb in enumerate(labels) if lb in valid_classes]
    x = embs[keep]
    y = np.array([valid_classes.index(labels[i]) for i in keep], dtype=np.int64)
    n_folds = min(5, min(counts[c] for c in valid_classes))
    if n_folds < 2:
        return None

    try:
        from sklearn.linear_model import LogisticRegression  # type: ignore[import-not-found]
        from sklearn.metrics import accuracy_score, roc_auc_score  # type: ignore[import-not-found]
        from sklearn.model_selection import StratifiedKFold  # type: ignore[import-not-found]

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        accs: list[float] = []
        aurocs: list[float] = []
        for tr, te in skf.split(x, y):
            clf = LogisticRegression(max_iter=500, C=1.0)
            clf.fit(x[tr], y[tr])
            preds = clf.predict(x[te])
            accs.append(float(accuracy_score(y[te], preds)))
            probs = clf.predict_proba(x[te])
            if len(valid_classes) == 2:
                aurocs.append(float(roc_auc_score(y[te], probs[:, 1])))
            else:
                aurocs.append(float(roc_auc_score(y[te], probs, multi_class="ovr")))
        return {
            "n_samples": float(len(keep)),
            "n_classes": float(len(valid_classes)),
            "probe_acc": round(float(np.mean(accs)), 4),
            "probe_auroc": round(float(np.mean(aurocs)), 4),
        }
    except ImportError:
        # Nearest-centroid CV fallback when scikit-learn is not installed
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(y))
        folds = np.array_split(order, n_folds)
        accs = []
        for f_idx in range(n_folds):
            te = folds[f_idx]
            tr = np.concatenate([folds[j] for j in range(n_folds) if j != f_idx])
            cents = np.stack([np.mean(x[tr][y[tr] == c], axis=0) for c in range(len(valid_classes))], axis=0)
            cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12)
            pred = np.argmax(x[te] @ cents.T, axis=1)
            accs.append(float(np.mean(pred == y[te])))
        return {
            "n_samples": float(len(keep)),
            "n_classes": float(len(valid_classes)),
            "probe_acc": round(float(np.mean(accs)), 4),
        }


def _study_silhouette_cosine(embs: np.ndarray, study_ids: list[str]) -> float | None:
    """Compute cosine silhouette score with respect to study_id (closer to 0 = stronger batch mixing)."""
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
        denom = max(a_i, b_i, 1e-12)
        vals.append((b_i - a_i) / denom)
    return round(float(np.mean(vals)), 4) if vals else None


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: str,
    corpus_location: str,
    *,
    split: str = "heldout",
    max_tokens: int = 1024,
    min_dqs: float = 0.35,
    cache_dir: str = "/tmp/chromafm_train_cache",
) -> dict[str, object]:
    """Load checkpoint and evaluate all 3 Phase 2 goals strictly MS1-only."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    if checkpoint_path.startswith("s3://"):
        local_ckpt = cdir / "chromafm_eval.pt"
        s3_download_file(checkpoint_path, local_ckpt)
    else:
        local_ckpt = Path(checkpoint_path)

    ckpt = torch.load(local_ckpt, map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["config"])
    cfg_dict.setdefault("use_signed_abundance_pooling", False)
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
    if len(ds) == 0:
        return {"error": f"No runs found for split={split!r} (allowed={sorted(allowed)})"}

    loader = DataLoader(
        ds,
        batch_size=16,
        shuffle=False,
        collate_fn=make_collate_fn(ds, mask_ratio=0.0, ms2_embed_dim=cfg.ms2_embed_dim, training=False),
    )

    sample_embs: list[np.ndarray] = []
    # Accumulate consensus MS1 contextual feature embeddings per (unit_id, feature_id)
    unit_feat_sum: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    unit_feat_cnt: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    unit_feat_mz: dict[str, dict[str, float]] = defaultdict(dict)

    cursor = 0
    for batch in loader:
        b = batch["mz"].shape[0]
        all_valid = bool(batch["token_mask"].all().item())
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
                all_valid=all_valid,
                compute_ms2=False,
            )
        sample_embs.append(out.sample_embedding.float().cpu().numpy())
        z_np = out.feature_embeddings.float().cpu().numpy()
        for off in range(b):
            s = ds[cursor + off]
            uid = s.unit_id or f"{s.study_id}__{s.assay_id}"
            if s.feature_ids:
                for j, fid in enumerate(s.feature_ids):
                    vec = z_np[off, j]
                    if fid not in unit_feat_sum[uid]:
                        unit_feat_sum[uid][fid] = vec.copy()
                        unit_feat_mz[uid][fid] = float(s.mz[j])
                    else:
                        unit_feat_sum[uid][fid] += vec
                    unit_feat_cnt[uid][fid] += 1
        cursor += b

    embs = np.concatenate(sample_embs, axis=0)
    studies = [s.study_id for s in ds.index_entries]
    assays = [s.assay_id for s in ds.index_entries]
    bios = [s.biospecimen_id for s in ds.index_entries]
    roles = [s.role for s in ds.index_entries]

    # Goal 1: Within-study phenotype linear probes
    pheno_probes: dict[str, dict[str, float]] = {}
    by_unit_idx: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(ds.index_entries):
        if s.phenotype_label and s.role == "biological":
            by_unit_idx[s.unit_id or f"{s.study_id}__{s.assay_id}"].append(i)
    for uid, idxs in sorted(by_unit_idx.items()):
        res_p = _within_study_linear_probe(embs[idxs], [str(ds.index_entries[i].phenotype_label) for i in idxs])
        if res_p is not None:
            pheno_probes[uid] = res_p

    # Goal 2: Batch-invariant sample embeddings (QC cosine, Multi-Method Twin R@1/R@5/MRR, Study Silhouette)
    qc_cos: list[float] = []
    for sid in sorted(set(studies)):
        qi = [i for i in range(len(embs)) if studies[i] == sid and roles[i] == "pooled_qc"]
        if len(qi) >= 2:
            cmat = embs[qi] @ embs[qi].T
            qc_cos.extend(cmat[np.triu_indices(len(qi), k=1)].tolist())

    twin_r1 = 0
    twin_r5 = 0
    twin_mrr = 0.0
    twin_rand_r1 = 0.0
    twin_n = 0
    for i in range(len(embs)):
        if not bios[i]:
            continue
        partners = {
            j for j in range(len(embs)) if j != i and studies[j] == studies[i] and bios[j] == bios[i] and assays[j] != assays[i]
        }
        if not partners:
            continue
        cand = [j for j in range(len(embs)) if studies[j] == studies[i] and assays[j] != assays[i]]
        if len(cand) < 2:
            continue
        order = np.argsort(embs[cand] @ embs[i])[::-1]
        ranked = [cand[int(k)] for k in order]
        best_rank = min(ranked.index(p) + 1 for p in partners if p in ranked)
        twin_n += 1
        twin_rand_r1 += min(1.0, len(partners) / float(len(cand)))
        if best_rank == 1:
            twin_r1 += 1
        if best_rank <= 5:
            twin_r5 += 1
        twin_mrr += 1.0 / float(best_rank)

    # Goal 3: Zero-shot MS1-only Cross-Study Feature Alignment vs hidden MS2 pairs
    align_results: dict[str, dict[str, float]] = {}
    pairs_path: Path | None = None
    if corpus_location.startswith("s3://"):
        puri = f"{corpus_location.rstrip('/')}/cross_study_alignment_pairs.parquet"
        if s3_object_exists(puri):
            pairs_path = cdir / "cross_study_alignment_pairs.parquet"
            s3_download_file(puri, pairs_path)
    else:
        cand_p = Path(corpus_location) / "cross_study_alignment_pairs.parquet"
        if cand_p.exists():
            pairs_path = cand_p

    if pairs_path is not None and pairs_path.exists():
        pdf = pd.read_parquet(pairs_path)
        if not pdf.empty:
            # Also encode any reference-study partner paired with a held-out study (strictly MS1-only, never trained on this pair!)
            partner_studies: set[str] = set()
            for row in pdf.itertuples(index=False):
                sa, sb = str(row.study_a), str(row.study_b)
                if not allowed or (sa in allowed or sb in allowed):
                    if str(row.unit_a) not in unit_feat_sum:
                        partner_studies.add(sa)
                    if str(row.unit_b) not in unit_feat_sum:
                        partner_studies.add(sb)
            if partner_studies:
                p_ds = DiskBackedChromaFMDataset.from_assay_dirs(
                    assay_dirs,
                    allowed_studies=partner_studies,
                    max_tokens=max_tokens,
                    min_dqs=min_dqs,
                    deduplicate_compounds=dedup,
                    token_cache_dir=cdir / "_token_shards",
                )
                if len(p_ds) > 0:
                    p_loader = DataLoader(
                        p_ds,
                        batch_size=16,
                        shuffle=False,
                        collate_fn=make_collate_fn(p_ds, mask_ratio=0.0, ms2_embed_dim=cfg.ms2_embed_dim, training=False),
                    )
                    p_cur = 0
                    for pbatch in p_loader:
                        pb = pbatch["mz"].shape[0]
                        pbdev = {k: v.to(device, non_blocking=True) for k, v in pbatch.items()}
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            pout = model(
                                mz=pbdev["mz"],
                                kmd=pbdev["kmd"],
                                relative_rt=pbdev["relative_rt"],
                                abundance=pbdev["abundance"],
                                dqs=pbdev["dqs"],
                                eic_patches=pbdev["eic_patches"],
                                iso_features=pbdev["iso_features"],
                                token_mask=pbdev["token_mask"],
                                analyzer_id=pbdev["analyzer_id"],
                                polarity_id=pbdev["polarity_id"],
                                chrom_id=pbdev["chrom_id"],
                                abundance_mask=None,
                                grl_lambda=0.0,
                            )
                        pz_np = pout.feature_embeddings.float().cpu().numpy()
                        for off in range(pb):
                            ps = p_ds[p_cur + off]
                            puid = ps.unit_id or f"{ps.study_id}__{ps.assay_id}"
                            if ps.feature_ids:
                                for j, fid in enumerate(ps.feature_ids):
                                    vec = pz_np[off, j]
                                    if fid not in unit_feat_sum[puid]:
                                        unit_feat_sum[puid][fid] = vec.copy()
                                        unit_feat_mz[puid][fid] = float(ps.mz[j])
                                    else:
                                        unit_feat_sum[puid][fid] += vec
                                    unit_feat_cnt[puid][fid] += 1
                        p_cur += pb

            for (ua, ub), grp in pdf.groupby(["unit_a", "unit_b"]):
                ua_s, ub_s = str(ua), str(ub)
                sa_s, sb_s = ua_s.split("__", 1)[0], ub_s.split("__", 1)[0]
                if allowed and (sa_s not in allowed and sb_s not in allowed):
                    continue
                if ua_s not in unit_feat_sum or ub_s not in unit_feat_sum:
                    continue
                fa_ids = sorted(unit_feat_sum[ua_s].keys())
                fb_ids = sorted(unit_feat_sum[ub_s].keys())
                mz_a = np.array([unit_feat_mz[ua_s][f] for f in fa_ids], dtype=np.float64)
                mz_b = np.array([unit_feat_mz[ub_s][f] for f in fb_ids], dtype=np.float64)
                ea = np.stack([unit_feat_sum[ua_s][f] / unit_feat_cnt[ua_s][f] for f in fa_ids], axis=0)
                eb = np.stack([unit_feat_sum[ub_s][f] / unit_feat_cnt[ub_s][f] for f in fb_ids], axis=0)
                gt = {(str(r.feature_a), str(r.feature_b)) for r in grp.itertuples(index=False)}
                ev = evaluate_zero_shot_alignment(mz_a, ea, mz_b, eb, fa_ids, fb_ids, gt)
                if ev["n_gt"] > 0:
                    align_results[f"{ua_s} <-> {ub_s}"] = ev

    align_summary: dict[str, float] = {}
    if align_results:
        tot_gt = sum(v["n_gt"] for v in align_results.values())
        if tot_gt > 0:
            align_summary = {
                "n_study_pairs": float(len(align_results)),
                "total_gt_pairs": float(tot_gt),
                "weighted_recall_at_1": round(sum(v["recall_at_1"] * v["n_gt"] for v in align_results.values()) / tot_gt, 4),
                "weighted_sinkhorn_recall_at_1": round(
                    sum(v.get("sinkhorn_recall_at_1", 0.0) * v["n_gt"] for v in align_results.values()) / tot_gt, 4
                ),
                "weighted_recall_at_5": round(sum(v["recall_at_5"] * v["n_gt"] for v in align_results.values()) / tot_gt, 4),
                "weighted_mrr": round(sum(v["mrr"] * v["n_gt"] for v in align_results.values()) / tot_gt, 4),
                "weighted_sinkhorn_mrr": round(
                    sum(v.get("sinkhorn_mrr", 0.0) * v["n_gt"] for v in align_results.values()) / tot_gt, 4
                ),
                "weighted_mass_only_recall_at_1": round(
                    sum(v.get("mass_only_recall_at_1", 0.0) * v["n_gt"] for v in align_results.values()) / tot_gt, 4
                ),
                "weighted_mass_only_mrr": round(
                    sum(v.get("mass_only_mrr", 0.0) * v["n_gt"] for v in align_results.values()) / tot_gt, 4
                ),
                "weighted_random_recall_at_1": round(
                    sum(v.get("random_recall_at_1", 0.0) * v["n_gt"] for v in align_results.values()) / tot_gt, 4
                ),
                "mean_mass_candidates": round(
                    sum(v.get("mean_mass_candidates", 0.0) * v["n_gt"] for v in align_results.values()) / tot_gt, 3
                ),
            }

    return {
        "split": split,
        "n_runs": len(ds),
        "studies": sorted(set(studies)),
        "goal1_within_study_phenotype_probes": pheno_probes,
        "goal2_batch_invariance": {
            "pooled_qc_cosine": round(float(np.mean(qc_cos)), 4) if qc_cos else None,
            "multi_method_twin_r1": round(twin_r1 / float(twin_n), 4) if twin_n > 0 else None,
            "multi_method_twin_random_r1": round(twin_rand_r1 / float(twin_n), 4) if twin_n > 0 else None,
            "multi_method_twin_r5": round(twin_r5 / float(twin_n), 4) if twin_n > 0 else None,
            "multi_method_twin_mrr": round(twin_mrr / float(twin_n), 4) if twin_n > 0 else None,
            "multi_method_twin_n": twin_n,
            "study_cosine_silhouette": _study_silhouette_cosine(embs, studies),
        },
        "goal3_summary": align_summary,
        "goal3_zero_shot_cross_study_alignment": align_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained ChromaFM Phase 2 checkpoint strictly MS1-only.")
    parser.add_argument("--checkpoint", required=True, help="Local path or s3:// URI to chromafm_best.pt.")
    parser.add_argument("--corpus", default=DEFAULT_CORPUS, help="Local corpus dir or s3://.../corpus prefix.")
    parser.add_argument("--cache-dir", default="/tmp/chromafm_train_cache", help="Shared local corpus cache dir.")
    parser.add_argument("--split", default="heldout", choices=["heldout", "val", "test", "train", "all"])
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--min-dqs", type=float, default=0.35)
    parser.add_argument("--output-json", default=None, help="Optional path to save evaluation report JSON.")
    args = parser.parse_args()

    report = evaluate_checkpoint(
        args.checkpoint,
        args.corpus,
        split=args.split,
        max_tokens=args.max_tokens,
        min_dqs=args.min_dqs,
        cache_dir=args.cache_dir,
    )
    txt = json.dumps(report, indent=2)
    if args.output_json:
        Path(args.output_json).write_text(txt, encoding="utf-8")
    # Print compact headline report (omitting huge per-study-pair dict when >20 pairs)
    pairs_dict = report.get("goal3_zero_shot_cross_study_alignment", {})
    if isinstance(pairs_dict, dict) and len(pairs_dict) > 20:
        compact = {k: v for k, v in report.items() if k != "goal3_zero_shot_cross_study_alignment"}
        hard = [v for v in pairs_dict.values() if isinstance(v, dict) and v.get("mean_mass_candidates", 0) >= 2.0]
        if hard:
            tot = sum(float(v["n_gt"]) for v in hard)
            compact["goal3_hard_isomer_summary"] = {
                "n_study_pairs": len(hard),
                "total_gt_pairs": tot,
                "chromafm_r1": round(sum(float(v["recall_at_1"]) * float(v["n_gt"]) for v in hard) / tot, 4),
                "chromafm_sinkhorn_r1": round(
                    sum(float(v.get("sinkhorn_recall_at_1", 0.0)) * float(v["n_gt"]) for v in hard) / tot, 4
                ),
                "mass_only_r1": round(sum(float(v.get("mass_only_recall_at_1", 0.0)) * float(v["n_gt"]) for v in hard) / tot, 4),
                "random_r1": round(sum(float(v.get("random_recall_at_1", 0.0)) * float(v["n_gt"]) for v in hard) / tot, 4),
                "chromafm_mrr": round(sum(float(v["mrr"]) * float(v["n_gt"]) for v in hard) / tot, 4),
                "chromafm_sinkhorn_mrr": round(
                    sum(float(v.get("sinkhorn_mrr", 0.0)) * float(v["n_gt"]) for v in hard) / tot, 4
                ),
                "mass_only_mrr": round(sum(float(v.get("mass_only_mrr", 0.0)) * float(v["n_gt"]) for v in hard) / tot, 4),
                "chromafm_r5": round(sum(float(v["recall_at_5"]) * float(v["n_gt"]) for v in hard) / tot, 4),
            }
        print(json.dumps(compact, indent=2), flush=True)
    else:
        print(txt, flush=True)


if __name__ == "__main__":
    main()
