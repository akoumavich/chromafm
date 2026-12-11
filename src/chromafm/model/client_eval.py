"""External paired client evaluation & 4x3 PCA/t-SNE embedding visualization (e.g. CoLaus NEG/POS).

Evaluates strictly MS1-only inference on unseen client cohorts (never included in Phase 2 training):
  - Per-polarity (`polar_neg`, `polar_pos`) classification for BOTH `sex` and `case_or_control`:
      Frozen ChromaFM vs Fine-Tuned ChromaFM vs Frozen 5-Shot vs FT 5-Shot vs Raw MS1 vs Raw MS1 5-Shot
  - Paired cross-polarity evaluation (`NEG <-> POS`, strictly subject-disjoint by subject ID):
      Cross-Polarity Zero-Shot Transfer (`NEG->POS`, `POS->NEG`) for `sex` and `case_or_control`,
      Paired concatenated `[h_neg, h_pos]` vs Raw `[x_neg, x_pos]`,
      Cross-Polarity Multi-Method Twin retrieval (R@1 / R@5 / MRR)
  - Batch-effect & QC diagnostics (`b1..b7` cosine silhouette Raw MS1 vs ChromaFM, Pooled-QC cosine)
  - Dedicated 4-row x 3-column visualization PNG per polarity:
      Rows 1-2: 2D PCA (Raw MS1, ChromaFM h_bio)
      Rows 3-4: 2D t-SNE (Raw MS1, ChromaFM h_bio)
      Cols 1-3: Batch Order (b1..b7), Sex (Man/Woman), Case/Control (Control/Case)
"""

from __future__ import annotations

import copy
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from chromafm.corpus.worker import _parse_s3_uri, s3_download_file
from chromafm.model.architecture import ChromaFMModel
from chromafm.model.batch_correction import combat_batch_correct
from chromafm.model.dataset import DiskBackedChromaFMDataset, make_collate_fn

_NA_TOKENS = {"", "na", "n/a", "nan", "none", "null", "-"}


def _clean_str(val: object) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and np.isnan(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() in _NA_TOKENS else s


def _batch_sort_key(batch_str: str) -> tuple[int, str]:
    m = re.search(r"(\d+)", batch_str)
    return (int(m.group(1)) if m else 9999, batch_str)


def sync_client_assay_dirs(client_location: str, cache_dir: Path) -> list[Path]:
    """Resolve local or S3 extracted client unit directories (syncing client_metadata.csv too)."""
    if not client_location.startswith("s3://"):
        root = Path(client_location)
        if not root.exists():
            return []
        if (root / "features.parquet").exists():
            return [root]
        return sorted(p.parent for p in root.glob("*/features.parquet"))

    import boto3  # type: ignore[import-not-found]

    bucket, base_key = _parse_s3_uri(client_location)
    prefix = f"{base_key}/" if base_key else ""
    client = boto3.client("s3")
    paginator = client.get_paginator("list_objects_v2")
    wanted = {
        "features.parquet",
        "eic_patches.npy",
        "runs_metadata.parquet",
        "client_metadata.csv",
        "summary.json",
        "study_meta.json",
    }
    local_root = cache_dir / "_client_eval_cache"
    local_root.mkdir(parents=True, exist_ok=True)
    unit_dirs: set[Path] = set()
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = str(obj["Key"])
            rel = key[len(prefix) :] if prefix and key.startswith(prefix) else key
            parts = rel.split("/")
            if len(parts) < 2:
                continue
            fname = parts[-1]
            if fname not in wanted:
                continue
            unit_name = parts[-2]
            dst = local_root / unit_name / fname
            if not dst.exists() or dst.stat().st_size == 0:
                s3_download_file(f"s3://{bucket}/{key}", dst)
            if fname == "features.parquet":
                unit_dirs.add(dst.parent)
    return sorted(unit_dirs)


def load_client_run_metadata(assay_dirs: list[Path]) -> dict[tuple[str, str], dict[str, str]]:
    """Load per-(unit_id, run_id) client metadata from `client_metadata.csv` or `runs_metadata.parquet`."""
    out: dict[tuple[str, str], dict[str, str]] = {}
    for adir in assay_dirs:
        uid = adir.name
        c_csv = adir / "client_metadata.csv"
        if c_csv.exists():
            df = pd.read_csv(c_csv, dtype=str, keep_default_na=False)
            for rec in df.to_dict(orient="records"):
                rid = _clean_str(rec.get("run_id"))
                if not rid:
                    continue
                out[(uid, rid)] = {
                    "batch": _clean_str(rec.get("batch")),
                    "batch_order": _clean_str(rec.get("batch_order") or rec.get("samp_number")),
                    "sex": _clean_str(rec.get("sex")),
                    "case_or_control": _clean_str(rec.get("case_or_control")),
                    "subject_id": _clean_str(rec.get("colaus_identifier") or rec.get("biospecimen_id")),
                    "role": _clean_str(rec.get("role")) or "biological",
                    "polarity": _clean_str(rec.get("polarity")),
                }
            continue

        rm_p = adir / "runs_metadata.parquet"
        if rm_p.exists():
            df = pd.read_parquet(rm_p)
            for rec in df.to_dict(orient="records"):
                rid = _clean_str(rec.get("run_id"))
                if not rid:
                    continue
                out[(uid, rid)] = {
                    "batch": _clean_str(rec.get("batch_id")),
                    "batch_order": _clean_str(rec.get("injection_order")),
                    "sex": _clean_str(rec.get("biological_sex")),
                    "case_or_control": _clean_str(rec.get("phenotype_label")),
                    "subject_id": _clean_str(rec.get("biospecimen_id")),
                    "role": _clean_str(rec.get("role")) or "biological",
                    "polarity": _clean_str(rec.get("polarity")),
                }
    return out


def _score_predictions(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> tuple[float, float]:
    from sklearn.metrics import accuracy_score, roc_auc_score  # type: ignore[import-not-found]

    preds = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_true, preds))
    if n_classes == 2:
        auroc = float(roc_auc_score(y_true, probs[:, 1]))
    else:
        auroc = float(roc_auc_score(y_true, probs, multi_class="ovr"))
    return acc, auroc


def _fit_logreg_cv(
    x: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    *,
    c_reg: float = 1.0,
    standardize: bool = False,
    seed: int = 42,
) -> tuple[float, float] | None:
    counts = np.bincount(y, minlength=n_classes)
    n_folds = min(5, int(counts.min()))
    if n_folds < 2:
        return None
    from sklearn.linear_model import LogisticRegression  # type: ignore[import-not-found]
    from sklearn.model_selection import StratifiedKFold  # type: ignore[import-not-found]
    from sklearn.preprocessing import StandardScaler  # type: ignore[import-not-found]

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    accs: list[float] = []
    aurocs: list[float] = []
    for tr, te in skf.split(x, y):
        x_tr, x_te = x[tr], x[te]
        if standardize:
            scaler = StandardScaler()
            x_tr = scaler.fit_transform(x_tr)
            x_te = scaler.transform(x_te)
        clf = LogisticRegression(max_iter=500, C=c_reg)
        clf.fit(x_tr, y[tr])
        acc, auc = _score_predictions(y[te], clf.predict_proba(x_te), n_classes)
        accs.append(acc)
        aurocs.append(auc)
    return round(float(np.mean(accs)), 4), round(float(np.mean(aurocs)), 4)


def _fewshot_draws(y: np.ndarray, n_classes: int, k_shot: int = 5, n_trials: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    counts = np.bincount(y, minlength=n_classes)
    if int(counts.min()) < k_shot + 2:
        return []
    rng = np.random.default_rng(seed)
    draws: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n_trials):
        tr_parts, te_parts = [], []
        for c in range(n_classes):
            c_idx = np.flatnonzero(y == c)
            perm = rng.permutation(c_idx)
            tr_parts.append(perm[:k_shot])
            te_parts.append(perm[k_shot:])
        draws.append((np.concatenate(tr_parts), np.concatenate(te_parts)))
    return draws


def _fit_logreg_fewshot(
    x: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    draws: list[tuple[np.ndarray, np.ndarray]],
    *,
    c_reg: float = 1.0,
    standardize: bool = False,
) -> float | None:
    if not draws:
        return None
    from sklearn.linear_model import LogisticRegression  # type: ignore[import-not-found]
    from sklearn.preprocessing import StandardScaler  # type: ignore[import-not-found]

    aurocs: list[float] = []
    for tr, te in draws:
        x_tr, x_te = x[tr], x[te]
        if standardize:
            scaler = StandardScaler()
            x_tr = scaler.fit_transform(x_tr)
            x_te = scaler.transform(x_te)
        clf = LogisticRegression(max_iter=500, C=c_reg)
        clf.fit(x_tr, y[tr])
        _, auc = _score_predictions(y[te], clf.predict_proba(x_te), n_classes)
        aurocs.append(auc)
    return round(float(np.mean(aurocs)), 4)


def _cosine_silhouette(x: np.ndarray, labels: list[str]) -> float | None:
    uniq = sorted(set(labels))
    c_num = len(uniq)
    n = len(x)
    if c_num < 2 or n < 4:
        return None
    u = np.asarray(x, dtype=np.float64)
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    lmap = {lb: i for i, lb in enumerate(uniq)}
    arr = np.array([lmap[lb] for lb in labels], dtype=np.int64)
    counts = np.bincount(arr, minlength=c_num).astype(np.float64)
    sums = np.zeros((c_num, u.shape[1]), dtype=np.float64)
    np.add.at(sums, arr, u)
    centroids = sums / np.maximum(counts[:, None], 1.0)
    mean_dist = np.clip(1.0 - (u @ centroids.T), 0.0, 2.0)
    own_cnt = counts[arr]
    valid = own_cnt > 1.0
    if not np.any(valid):
        return None
    own_dot = np.sum(u[valid] * sums[arr[valid]], axis=1) - 1.0
    a_vals = np.clip(1.0 - own_dot / (own_cnt[valid] - 1.0), 0.0, 2.0)
    md_valid = mean_dist[valid].copy()
    md_valid[np.arange(md_valid.shape[0]), arr[valid]] = np.inf
    b_vals = np.min(md_valid, axis=1)
    sil_vals = (b_vals - a_vals) / np.maximum(np.maximum(a_vals, b_vals), 1e-12)
    return round(float(np.mean(sil_vals)), 4)


def _build_raw_ms1_matrix(ds: DiskBackedChromaFMDataset, idxs: list[int], *, zscore: bool = False) -> np.ndarray:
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
    if zscore:
        std = np.std(mat, axis=0, keepdims=True)
        mat = (mat - np.mean(mat, axis=0, keepdims=True)) / np.where(std > 1e-6, std, 1.0)
    return mat


def _encode_client_dataset(
    model: ChromaFMModel,
    ds: DiskBackedChromaFMDataset,
    *,
    device: torch.device,
    use_bf16: bool,
) -> np.ndarray:
    nw = min(4, max(0, (os.cpu_count() or 2) // 4)) if len(ds) >= 64 else 0
    loader = DataLoader(
        ds,
        batch_size=64,
        shuffle=False,
        num_workers=nw,
        pin_memory=device.type == "cuda",
        collate_fn=make_collate_fn(ds, mask_ratio=0.0, ms2_embed_dim=model.cfg.ms2_embed_dim, training=False),
    )
    parts: list[np.ndarray] = []
    with torch.no_grad():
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


def _extract_penultimate_states(
    model: ChromaFMModel,
    ds: DiskBackedChromaFMDataset,
    idxs: list[int],
    *,
    device: torch.device,
    use_bf16: bool,
    chunk_size: int = 24,
) -> dict[str, torch.Tensor]:
    sub = [ds[i] for i in idxs]
    raw_max_m = max(max(int(s.mz.shape[0]) for s in sub), 1)
    collate = make_collate_fn(
        ds, mask_ratio=0.0, ms2_embed_dim=model.cfg.ms2_embed_dim, training=False, fixed_max_m=raw_max_m
    )
    is_isab = getattr(model, "backbone_type", "sab") == "hybrid_isab"
    has_tail_sab = is_isab and len(model.blocks) > 0
    pure_isab = is_isab and not has_tail_sab
    h_parts, lat_parts, lmask_parts, fmask_parts, tmask_parts, dqs_parts, abund_parts = [], [], [], [], [], [], []
    all_valid_global = True
    for start in range(0, len(sub), chunk_size):
        batch = collate(sub[start : start + chunk_size])
        av = bool(batch["token_mask"].all().item())
        all_valid_global = all_valid_global and av
        bdev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        b = bdev["mz"].shape[0]
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            feat_toks, mod_tok = model.tokenizer(
                mz=bdev["mz"],
                kmd=bdev["kmd"],
                relative_rt=bdev["relative_rt"],
                abundance=bdev["abundance"],
                intensity_rank=bdev.get("intensity_rank"),
                dqs=bdev["dqs"],
                eic_patches=bdev["eic_patches"],
                iso_features=bdev["iso_features"],
                analyzer_id=bdev["analyzer_id"],
                polarity_id=bdev["polarity_id"],
                chrom_id=bdev["chrom_id"],
                abundance_mask=None,
            )
            cls_tok = model.cls_bio.expand(b, -1, -1)
            if is_isab:
                assert model.inducing_points is not None
                lat = torch.cat([cls_tok, mod_tok, model.inducing_points.expand(b, -1, -1)], dim=1)
                lat_mask = torch.ones((b, lat.shape[1]), dtype=torch.bool, device=device)
                toks = feat_toks
                if has_tail_sab:
                    for stage in model.isab_stages:
                        lat, toks = stage(lat, toks, bdev["token_mask"], lat_mask, all_valid=av)
                    h = torch.cat([lat[:, :2, :], toks], dim=1)
                    prefix_valid = torch.ones((b, 2), dtype=torch.bool, device=device)
                    full_mask = torch.cat([prefix_valid, bdev["token_mask"]], dim=1)
                    for blk in model.blocks[:-1]:
                        h = blk(h, full_mask, all_valid=av)
                    h_parts.append(h.detach())
                    fmask_parts.append(full_mask.detach())
                else:
                    for stage in model.isab_stages[:-1]:
                        lat, toks = stage(lat, toks, bdev["token_mask"], lat_mask, all_valid=av)
                    lat_parts.append(lat.detach())
                    h_parts.append(toks.detach())
                    lmask_parts.append(lat_mask.detach())
            else:
                h = torch.cat([cls_tok, mod_tok, feat_toks], dim=1)
                prefix_valid = torch.ones((b, 2), dtype=torch.bool, device=device)
                full_mask = torch.cat([prefix_valid, bdev["token_mask"]], dim=1)
                for blk in model.blocks[:-1]:
                    h = blk(h, full_mask, all_valid=av)
                h_parts.append(h.detach())
                fmask_parts.append(full_mask.detach())
        tmask_parts.append(bdev["token_mask"].detach())
        dqs_parts.append(bdev["dqs"].detach())
        abund_parts.append(bdev["abundance"].detach())
    out_cache: dict[str, torch.Tensor] = {
        "h_prev": torch.cat(h_parts, dim=0),
        "token_mask": torch.cat(tmask_parts, dim=0),
        "dqs": torch.cat(dqs_parts, dim=0),
        "abundance": torch.cat(abund_parts, dim=0),
        "all_valid": torch.tensor(all_valid_global),
    }
    if pure_isab:
        out_cache["lat_prev"] = torch.cat(lat_parts, dim=0)
        out_cache["lat_mask"] = torch.cat(lmask_parts, dim=0)
    else:
        out_cache["full_mask"] = torch.cat(fmask_parts, dim=0)
    return out_cache


def _finetune_single_split(
    model: ChromaFMModel,
    cached: dict[str, torch.Tensor],
    y: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    n_classes: int,
    *,
    device: torch.device,
    use_bf16: bool,
    epochs: int = 15,
    lr: float = 3e-4,
    seed: int = 42,
) -> tuple[float, float]:
    torch.manual_seed(seed)
    is_isab = getattr(model, "backbone_type", "sab") == "hybrid_isab" and len(model.blocks) == 0
    last_blk = copy.deepcopy(model.isab_stages[-1] if is_isab else model.blocks[-1]).to(device).train()
    lat_final_norm = (
        copy.deepcopy(model.latent_final_norm).to(device).train()
        if (is_isab and getattr(model, "latent_final_norm", None) is not None)
        else None
    )
    final_norm = copy.deepcopy(model.final_norm).to(device).train()
    pool_gate = copy.deepcopy(model.pool_gate).to(device).train()
    sample_proj = copy.deepcopy(model.sample_proj).to(device).train()
    sample_norm = copy.deepcopy(model.sample_norm).to(device).train() if hasattr(model, "sample_norm") else None
    sample_center = (
        copy.deepcopy(model.sample_center).to(device).eval()
        if getattr(model, "sample_center", None) is not None
        else None
    )
    use_repr_norm = bool(getattr(model.cfg, "use_contrastive_proj", False)) and sample_norm is not None
    n_q = int(getattr(model, "n_pool_queries", 1))
    q_proj_w = nn.Parameter(model.query_proj_w.detach().clone().to(device)) if model.query_proj_w is not None else None
    q_proj_b = nn.Parameter(model.query_proj_b.detach().clone().to(device)) if model.query_proj_b is not None else None
    head = nn.Linear(model.cfg.d_model, n_classes).to(device)
    n_tok_heads = 4
    tok_gate = nn.Linear(model.cfg.d_model, n_tok_heads).to(device)
    tok_drop = nn.Dropout(0.20)
    tok_head = nn.Linear(n_tok_heads * model.cfg.d_model, n_classes).to(device)
    nn.init.zeros_(tok_head.weight)
    nn.init.zeros_(tok_head.bias)

    use_signed = bool(model.cfg.use_signed_abundance_pooling)
    all_valid = bool(cached["all_valid"].item())
    bb_params = (
        list(last_blk.parameters())
        + (list(lat_final_norm.parameters()) if lat_final_norm is not None else [])
        + list(final_norm.parameters())
        + list(pool_gate.parameters())
        + list(sample_proj.parameters())
        + (list(sample_norm.parameters()) if use_repr_norm and sample_norm is not None else [])
        + ([q_proj_w, q_proj_b] if (q_proj_w is not None and q_proj_b is not None) else [])
    )
    head_params = list(head.parameters()) + list(tok_gate.parameters()) + list(tok_head.parameters())
    params = bb_params + head_params
    opt = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": 0.0, "weight_decay": 0.05},
            {"params": head_params, "lr": 1.5e-3, "weight_decay": 0.05},
        ]
    )

    tr_idx = torch.tensor(tr, dtype=torch.long, device=device)
    te_idx = torch.tensor(te, dtype=torch.long, device=device)
    y_tr = torch.tensor(y[tr], dtype=torch.long, device=device)
    cls_counts = np.bincount(y[tr], minlength=n_classes).astype(np.float32)
    cls_w = torch.tensor(len(tr) / np.maximum(cls_counts * n_classes, 1.0), dtype=torch.float32, device=device)

    def _forward_sub(idx_t: torch.Tensor) -> torch.Tensor:
        if is_isab:
            lat, toks = last_blk(
                cached["lat_prev"][idx_t],
                cached["h_prev"][idx_t],
                cached["token_mask"][idx_t],
                cached["lat_mask"][idx_t],
                all_valid=all_valid,
            )
            assert lat_final_norm is not None
            h_cls = lat_final_norm(lat)[:, 0, :]
            z_feat = final_norm(toks)
        else:
            h = last_blk(cached["h_prev"][idx_t], cached["full_mask"][idx_t], all_valid=all_valid)
            h = final_norm(h)
            h_cls = h[:, 0, :]
            z_feat = h[:, 2:, :]
        dqs_sub = cached["dqs"][idx_t]
        tmask_sub = cached["token_mask"][idx_t]
        abund_eff = torch.clamp(cached["abundance"][idx_t], -6.0, 6.0) / 3.0
        gate_logits = pool_gate(z_feat) + torch.log(torch.clamp(dqs_sub, min=0.05)).unsqueeze(-1)
        gate_logits = gate_logits.masked_fill(~tmask_sub.unsqueeze(-1), -1e4)
        attn_w = F.softmax(gate_logits, dim=1)
        if n_q == 1:
            h_pool = torch.sum(attn_w * z_feat, dim=1)
            if use_signed:
                h_signed = torch.sum(attn_w * (abund_eff.unsqueeze(-1) * z_feat), dim=1)
                raw_s = sample_proj(torch.cat([h_cls, h_pool, h_signed], dim=-1))
            else:
                raw_s = sample_proj(torch.cat([h_cls, h_pool], dim=-1))
        else:
            aw_t = attn_w.transpose(1, 2)
            h_pool_k = torch.bmm(aw_t, z_feat)
            if use_signed:
                h_signed_k = torch.bmm(aw_t, abund_eff.unsqueeze(-1) * z_feat)
                q_in = torch.cat([h_pool_k, h_signed_k], dim=-1)
            else:
                q_in = h_pool_k
            assert q_proj_w is not None and q_proj_b is not None
            q_flat = F.silu(torch.einsum("bkc,kco->bko", q_in, q_proj_w) + q_proj_b).reshape(h_cls.shape[0], -1)
            raw_s = sample_proj(torch.cat([h_cls, q_flat], dim=-1))
        if use_repr_norm and sample_norm is not None:
            h_bio = sample_norm(raw_s)
            if sample_center is not None:
                h_bio = sample_center(h_bio, update=False)
        else:
            h_bio = F.normalize(raw_s, p=2, dim=-1)
        tg = tok_gate(z_feat).masked_fill(~tmask_sub.unsqueeze(-1), -1e4)
        tw = F.softmax(tg, dim=1).transpose(1, 2)
        signed_tok = torch.bmm(tw, abund_eff.unsqueeze(-1) * z_feat).reshape(h_cls.shape[0], -1)
        return head(h_bio) + tok_head(tok_drop(signed_tok))

    bs = min(32, len(tr))
    steps_per_ep = max(1, (len(tr) + bs - 1) // bs)
    eff_epochs = min(45, max(epochs, (60 + steps_per_ep - 1) // steps_per_ep))
    head_warm_ep = max(2, eff_epochs // 4)
    for ep_i in range(eff_epochs):
        if ep_i == head_warm_ep:
            opt.param_groups[0]["lr"] = lr
            opt.param_groups[1]["lr"] = lr * 3.0
        perm = torch.randperm(len(tr), device=device)
        for start in range(0, len(tr), bs):
            sub_p = perm[start : start + bs]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = _forward_sub(tr_idx[sub_p])
                loss = F.cross_entropy(logits, y_tr[sub_p], weight=cls_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

    for m in (last_blk, final_norm, pool_gate, sample_proj, head, tok_gate, tok_drop, tok_head):
        m.eval()
    if sample_norm is not None:
        sample_norm.eval()
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        te_parts = [_forward_sub(te_idx[s : s + 32]).float() for s in range(0, len(te_idx), 32)]
        probs = F.softmax(torch.cat(te_parts, dim=0), dim=-1).cpu().numpy()
    return _score_predictions(y[te], probs, n_classes)


def _zscore_cols(mat: np.ndarray) -> np.ndarray:
    mu = np.mean(mat, axis=0, keepdims=True)
    sd = np.maximum(np.std(mat, axis=0, keepdims=True), 1e-6)
    return ((mat - mu) / sd).astype(np.float32)


def _eval_task_on_unit(
    *,
    embs_unit: np.ndarray,
    x_raw_unit: np.ndarray,
    x_raw_combat_unit: np.ndarray | None = None,
    labels: list[str],
    ds: DiskBackedChromaFMDataset,
    unit_ds_idxs: list[int],
    cached_penult: dict[str, torch.Tensor] | None,
    model: ChromaFMModel | None,
    device: torch.device | None,
    use_bf16: bool,
    run_finetune: bool,
    ft_epochs: int,
    ft_fewshot_trials: int,
    seed: int = 42,
) -> dict[str, Any] | None:
    counts = Counter(lb for lb in labels if lb)
    valid_cls = sorted(c for c, cnt in counts.items() if cnt >= 4)
    if len(valid_cls) < 2:
        return None
    keep = [i for i, lb in enumerate(labels) if lb in valid_cls]
    y = np.array([valid_cls.index(labels[i]) for i in keep], dtype=np.int64)
    n_cls = len(valid_cls)
    x_emb = embs_unit[keep]
    x_raw = x_raw_unit[keep]

    frozen_cv = _fit_logreg_cv(x_emb, y, n_cls, c_reg=1.0, standardize=False, seed=seed)
    if frozen_cv is None:
        return None
    out: dict[str, Any] = {
        "n_samples": len(keep),
        "classes": valid_cls,
        "class_counts": {c: int(counts[c]) for c in valid_cls},
        "probe_acc": frozen_cv[0],
        "probe_auroc": frozen_cv[1],
    }

    draws = _fewshot_draws(y, n_cls, k_shot=5, n_trials=max(1, ft_fewshot_trials), seed=seed)
    f5 = _fit_logreg_fewshot(x_emb, y, n_cls, draws, c_reg=1.0, standardize=False)
    if f5 is not None:
        out["frozen_fewshot5_auroc"] = f5

    raw_cv = _fit_logreg_cv(x_raw, y, n_cls, c_reg=0.1, standardize=True, seed=seed)
    if raw_cv is not None:
        out["raw_ms1_acc"], out["raw_ms1_auroc"] = raw_cv
    r5 = _fit_logreg_fewshot(x_raw, y, n_cls, draws, c_reg=0.1, standardize=True)
    if r5 is not None:
        out["raw_ms1_fewshot5_auroc"] = r5

    if x_raw_combat_unit is not None:
        x_raw_cb = x_raw_combat_unit[keep]
        cb_cv = _fit_logreg_cv(x_raw_cb, y, n_cls, c_reg=0.1, standardize=True, seed=seed)
        if cb_cv is not None:
            out["raw_ms1_combat_acc"], out["raw_ms1_combat_auroc"] = cb_cv
        cb5 = _fit_logreg_fewshot(x_raw_cb, y, n_cls, draws, c_reg=0.1, standardize=True)
        if cb5 is not None:
            out["raw_ms1_combat_fewshot5_auroc"] = cb5

    if run_finetune and model is not None and device is not None and cached_penult is not None:
        from sklearn.model_selection import StratifiedKFold  # type: ignore[import-not-found]

        keep_t = torch.tensor(keep, dtype=torch.long, device=device)
        sub_cached = {k: (v if k == "all_valid" else v[keep_t]) for k, v in cached_penult.items()}
        n_folds = min(5, int(np.bincount(y, minlength=n_cls).min()))
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        ft_lr = 3e-4 if ft_epochs <= 18 else 2e-4
        ft_accs, ft_aucs = [], []
        for f_i, (tr, te) in enumerate(skf.split(x_emb, y)):
            acc, auc = _finetune_single_split(
                model,
                sub_cached,
                y,
                tr,
                te,
                n_cls,
                device=device,
                use_bf16=use_bf16,
                epochs=ft_epochs,
                lr=ft_lr,
                seed=seed + f_i,
            )
            ft_accs.append(acc)
            ft_aucs.append(auc)
        out["finetuned_acc"] = round(float(np.mean(ft_accs)), 4)
        out["finetuned_auroc"] = round(float(np.mean(ft_aucs)), 4)

        if draws:
            ft5_aucs = [
                _finetune_single_split(
                    model,
                    sub_cached,
                    y,
                    tr,
                    te,
                    n_cls,
                    device=device,
                    use_bf16=use_bf16,
                    epochs=ft_epochs,
                    lr=ft_lr,
                    seed=seed + 100 + d_i,
                )[1]
                for d_i, (tr, te) in enumerate(draws)
            ]
            out["finetuned_fewshot5_auroc"] = round(float(np.mean(ft5_aucs)), 4)

    return out


def _cross_polarity_zero_shot_task(
    embs_a: np.ndarray,
    subjs_a: list[str],
    labels_a: list[str],
    embs_b: np.ndarray,
    subjs_b: list[str],
    labels_b: list[str],
    *,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Strict subject-disjoint NEG->POS and POS->NEG frozen linear zero-shot transfer."""
    from sklearn.linear_model import LogisticRegression  # type: ignore[import-not-found]
    from sklearn.model_selection import StratifiedKFold  # type: ignore[import-not-found]

    ca = Counter(lb for lb in labels_a if lb)
    cb = Counter(lb for lb in labels_b if lb)
    shared_cls = sorted(c for c in (set(ca) & set(cb)) if ca[c] >= 4 and cb[c] >= 4)
    if len(shared_cls) < 2:
        return None
    c2i = {c: i for i, c in enumerate(shared_cls)}
    n_cls = len(shared_cls)

    keep_a = [i for i, lb in enumerate(labels_a) if lb in c2i and subjs_a[i]]
    keep_b = [i for i, lb in enumerate(labels_b) if lb in c2i and subjs_b[i]]
    if len(keep_a) < 8 or len(keep_b) < 8:
        return None

    subj_lbl: dict[str, int] = {}
    for i in keep_a:
        subj_lbl[subjs_a[i]] = c2i[labels_a[i]]
    for i in keep_b:
        subj_lbl.setdefault(subjs_b[i], c2i[labels_b[i]])
    all_subjs = sorted(subj_lbl.keys())
    y_subjs = np.array([subj_lbl[s] for s in all_subjs], dtype=np.int64)
    n_folds = min(5, int(np.bincount(y_subjs, minlength=n_cls).min()))
    if n_folds < 2:
        return None

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    def _run_dir(
        src_embs: np.ndarray,
        src_keep: list[int],
        src_subjs: list[str],
        src_lbls: list[str],
        dst_embs: np.ndarray,
        dst_keep: list[int],
        dst_subjs: list[str],
        dst_lbls: list[str],
    ) -> tuple[float, float] | None:
        accs, aucs = [], []
        for f_tr, f_te in skf.split(all_subjs, y_subjs):
            tr_set = {all_subjs[k] for k in f_tr}
            te_set = {all_subjs[k] for k in f_te}
            loc_tr = [i for i in src_keep if src_subjs[i] in tr_set]
            loc_te = [i for i in dst_keep if dst_subjs[i] in te_set]
            if not loc_tr or not loc_te:
                continue
            y_tr = np.array([c2i[src_lbls[i]] for i in loc_tr], dtype=np.int64)
            y_te = np.array([c2i[dst_lbls[i]] for i in loc_te], dtype=np.int64)
            if len(np.unique(y_tr)) < n_cls or len(np.unique(y_te)) < n_cls:
                continue
            clf = LogisticRegression(max_iter=500, C=1.0)
            clf.fit(src_embs[loc_tr], y_tr)
            acc, auc = _score_predictions(y_te, clf.predict_proba(dst_embs[loc_te]), n_cls)
            accs.append(acc)
            aucs.append(auc)
        if not aucs:
            return None
        return round(float(np.mean(accs)), 4), round(float(np.mean(aucs)), 4)

    a2b = _run_dir(embs_a, keep_a, subjs_a, labels_a, embs_b, keep_b, subjs_b, labels_b)
    b2a = _run_dir(embs_b, keep_b, subjs_b, labels_b, embs_a, keep_a, subjs_a, labels_a)
    if a2b is None and b2a is None:
        return None
    aucs = [x[1] for x in (a2b, b2a) if x is not None]
    accs = [x[0] for x in (a2b, b2a) if x is not None]
    return {
        "n_subjects": len(all_subjs),
        "classes": shared_cls,
        "neg_to_pos_auroc": a2b[1] if a2b is not None else None,
        "pos_to_neg_auroc": b2a[1] if b2a is not None else None,
        "mean_xpol_auroc": round(float(np.mean(aucs)), 4),
        "mean_xpol_acc": round(float(np.mean(accs)), 4),
    }


def evaluate_client_dataset(
    model: ChromaFMModel,
    client_location: str,
    *,
    device: torch.device,
    use_bf16: bool,
    max_tokens: int = 1022,
    min_dqs: float = 0.35,
    cache_dir: Path,
    run_finetune: bool = True,
    ft_epochs: int = 15,
    ft_fewshot_trials: int = 5,
    save_embeddings_path: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full MS1-only client benchmark (Sex + Case/Control + Batch + Paired Cross-Polarity)."""
    t0 = time.perf_counter()
    assay_dirs = sync_client_assay_dirs(client_location, cache_dir=cache_dir)
    if not assay_dirs:
        return {"error": f"No extracted client units found at {client_location!r}"}

    dedup = model.cfg.iso_dim >= 12
    ds = DiskBackedChromaFMDataset.from_assay_dirs(
        assay_dirs,
        max_tokens=max_tokens,
        min_dqs=min_dqs,
        deduplicate_compounds=dedup,
        token_cache_dir=cache_dir / "_client_token_shards",
    )
    if len(ds) < 4:
        return {"error": f"Too few client runs loaded ({len(ds)}) from {client_location!r}"}

    print(f"[client-eval] Encoding {len(ds)} client runs across {len(assay_dirs)} unit(s)...", flush=True)
    embs = _encode_client_dataset(model, ds, device=device, use_bf16=use_bf16)
    meta_map = load_client_run_metadata(assay_dirs)

    if save_embeddings_path:
        sp = Path(save_embeddings_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            sp,
            embs=embs.astype(np.float32, copy=False),
            unit_ids=np.asarray([e.unit_id for e in ds.index_entries], dtype=object),
            run_ids=np.asarray([e.run_id for e in ds.index_entries], dtype=object),
        )
        print(f"[client-eval] Saved reusable client embeddings -> {sp}", flush=True)

    by_unit: dict[str, list[int]] = defaultdict(list)
    for i, ent in enumerate(ds.index_entries):
        by_unit[ent.unit_id].append(i)

    per_unit_results: dict[str, dict[str, Any]] = {}
    unit_payloads: dict[str, dict[str, Any]] = {}

    for uid in sorted(by_unit.keys()):
        u_idxs = by_unit[uid]
        u_embs = embs[u_idxs]
        u_meta = [meta_map.get((uid, ds.index_entries[i].run_id), {}) for i in u_idxs]
        u_roles = [m.get("role") or ds.index_entries[i].role for i, m in zip(u_idxs, u_meta, strict=True)]

        bio_loc = [k for k, r in enumerate(u_roles) if r == "biological"]
        qc_loc = [k for k, r in enumerate(u_roles) if r == "pooled_qc"]

        bio_ds_idxs = [u_idxs[k] for k in bio_loc]
        bio_embs = u_embs[bio_loc]
        bio_raw = _build_raw_ms1_matrix(ds, bio_ds_idxs, zscore=False)
        bio_raw_z = _zscore_cols(bio_raw)
        bio_sex = [u_meta[k].get("sex", "") for k in bio_loc]
        bio_cc = [u_meta[k].get("case_or_control", "") for k in bio_loc]
        bio_batches = [u_meta[k].get("batch", "") for k in bio_loc]
        bio_subjs = [u_meta[k].get("subject_id", "") for k in bio_loc]

        has_multi_batch = len({b for b in bio_batches if b}) >= 2
        bio_raw_combat = combat_batch_correct(bio_raw, bio_batches) if has_multi_batch else None
        bio_raw_combat_z = _zscore_cols(bio_raw_combat) if bio_raw_combat is not None else None

        cached_penult = (
            _extract_penultimate_states(model, ds, bio_ds_idxs, device=device, use_bf16=use_bf16)
            if (run_finetune and len(bio_ds_idxs) >= 8)
            else None
        )

        sex_res = _eval_task_on_unit(
            embs_unit=bio_embs,
            x_raw_unit=bio_raw,
            x_raw_combat_unit=bio_raw_combat,
            labels=bio_sex,
            ds=ds,
            unit_ds_idxs=bio_ds_idxs,
            cached_penult=cached_penult,
            model=model,
            device=device,
            use_bf16=use_bf16,
            run_finetune=run_finetune,
            ft_epochs=ft_epochs,
            ft_fewshot_trials=ft_fewshot_trials,
            seed=seed,
        )
        cc_res = _eval_task_on_unit(
            embs_unit=bio_embs,
            x_raw_unit=bio_raw,
            x_raw_combat_unit=bio_raw_combat,
            labels=bio_cc,
            ds=ds,
            unit_ds_idxs=bio_ds_idxs,
            cached_penult=cached_penult,
            model=model,
            device=device,
            use_bf16=use_bf16,
            run_finetune=run_finetune,
            ft_epochs=ft_epochs,
            ft_fewshot_trials=ft_fewshot_trials,
            seed=seed,
        )

        qc_mean = None
        qc_med = None
        if len(qc_loc) >= 2:
            q_e = u_embs[qc_loc]
            cmat = q_e @ q_e.T
            vals = cmat[np.triu_indices(len(qc_loc), k=1)]
            qc_mean = round(float(np.mean(vals)), 4)
            qc_med = round(float(np.median(vals)), 4)

        b_valid = [k for k, b in enumerate(bio_batches) if b]
        raw_b_sil = (
            _cosine_silhouette(bio_raw_z[b_valid], [bio_batches[k] for k in b_valid])
            if len(b_valid) >= 8
            else None
        )
        raw_combat_b_sil = (
            _cosine_silhouette(bio_raw_combat_z[b_valid], [bio_batches[k] for k in b_valid])
            if (bio_raw_combat_z is not None and len(b_valid) >= 8)
            else None
        )
        fm_b_sil = (
            _cosine_silhouette(bio_embs[b_valid], [bio_batches[k] for k in b_valid])
            if len(b_valid) >= 8
            else None
        )

        per_unit_results[uid] = {
            "n_runs_total": len(u_idxs),
            "n_biological": len(bio_loc),
            "n_pooled_qc": len(qc_loc),
            "n_batches": len(set(b for b in bio_batches if b)),
            "pooled_qc_cosine": qc_mean,
            "pooled_qc_median_cosine": qc_med,
            "raw_ms1_batch_silhouette": raw_b_sil,
            "raw_ms1_combat_batch_silhouette": raw_combat_b_sil,
            "chromafm_batch_silhouette": fm_b_sil,
            "sex": sex_res,
            "case_or_control": cc_res,
        }
        unit_payloads[uid] = {
            "embs": bio_embs,
            "raw": bio_raw,
            "raw_combat": bio_raw_combat,
            "sex": bio_sex,
            "cc": bio_cc,
            "subjs": bio_subjs,
        }

    # Paired cross-polarity evaluation if both NEG and POS units exist
    paired_res: dict[str, Any] = {}
    neg_uids = [u for u in sorted(unit_payloads) if "neg" in u.lower()]
    pos_uids = [u for u in sorted(unit_payloads) if "pos" in u.lower()]
    if neg_uids and pos_uids:
        nu, pu = neg_uids[0], pos_uids[0]
        nd, pd_u = unit_payloads[nu], unit_payloads[pu]

        # 1. Subject-disjoint Cross-Polarity Zero-Shot Transfer (NEG <-> POS)
        xpol_sex = _cross_polarity_zero_shot_task(
            nd["embs"], nd["subjs"], nd["sex"], pd_u["embs"], pd_u["subjs"], pd_u["sex"], seed=seed
        )
        xpol_cc = _cross_polarity_zero_shot_task(
            nd["embs"], nd["subjs"], nd["cc"], pd_u["embs"], pd_u["subjs"], pd_u["cc"], seed=seed
        )

        # 2. Paired subject alignment (exact same subject_id across NEG and POS)
        neg_by_s = {s: i for i, s in enumerate(nd["subjs"]) if s}
        pos_by_s = {s: i for i, s in enumerate(pd_u["subjs"]) if s}
        shared_subjs = sorted(set(neg_by_s) & set(pos_by_s))
        if len(shared_subjs) >= 4:
            ni = [neg_by_s[s] for s in shared_subjs]
            pi = [pos_by_s[s] for s in shared_subjs]
            en = nd["embs"][ni]
            ep = pd_u["embs"][pi]
            # Cross-polarity twin retrieval (both NEG->POS and POS->NEG)
            sim_np = en @ ep.T
            r1, r5, mrr_s = 0, 0, 0.0
            for k in range(len(shared_subjs)):
                rk_np = int(np.sum(sim_np[k] > sim_np[k, k])) + 1
                rk_pn = int(np.sum(sim_np[:, k] > sim_np[k, k])) + 1
                for rk in (rk_np, rk_pn):
                    if rk == 1:
                        r1 += 1
                    if rk <= 5:
                        r5 += 1
                    mrr_s += 1.0 / float(rk)
            n_q = 2 * len(shared_subjs)
            paired_res["cross_polarity_twins"] = {
                "n_paired_subjects": len(shared_subjs),
                "n_queries": n_q,
                "r1": round(r1 / float(n_q), 4),
                "r5": round(r5 / float(n_q), 4),
                "mrr": round(mrr_s / float(n_q), 4),
                "random_r1": round(1.0 / float(len(shared_subjs)), 4),
            }

            # Paired concatenated features [h_neg, h_pos] vs Raw [x_neg, x_pos] vs Raw+ComBat
            comb_emb = np.concatenate([en, ep], axis=1)
            comb_raw = np.concatenate([nd["raw"][ni], pd_u["raw"][pi]], axis=1)
            comb_raw_cb = (
                np.concatenate([nd["raw_combat"][ni], pd_u["raw_combat"][pi]], axis=1)
                if (nd.get("raw_combat") is not None and pd_u.get("raw_combat") is not None)
                else None
            )
            for tname, tkey in (("sex", "sex"), ("case_or_control", "cc")):
                lbls = [nd[tkey][k] or pd_u[tkey][p] for k, p in zip(ni, pi, strict=True)]
                cnt = Counter(lb for lb in lbls if lb)
                vcls = sorted(c for c, v in cnt.items() if v >= 4)
                if len(vcls) >= 2:
                    kp = [i for i, lb in enumerate(lbls) if lb in vcls]
                    y_p = np.array([vcls.index(lbls[i]) for i in kp], dtype=np.int64)
                    draws_p = _fewshot_draws(y_p, len(vcls), k_shot=5, n_trials=max(1, ft_fewshot_trials), seed=seed)
                    f_cv = _fit_logreg_cv(comb_emb[kp], y_p, len(vcls), c_reg=1.0, standardize=False, seed=seed)
                    r_cv = _fit_logreg_cv(comb_raw[kp], y_p, len(vcls), c_reg=0.1, standardize=True, seed=seed)
                    rec_p: dict[str, Any] = {
                        "n_samples": len(kp),
                        "classes": vcls,
                        "probe_acc": f_cv[0] if f_cv else None,
                        "probe_auroc": f_cv[1] if f_cv else None,
                        "frozen_fewshot5_auroc": _fit_logreg_fewshot(
                            comb_emb[kp], y_p, len(vcls), draws_p, c_reg=1.0, standardize=False
                        ),
                        "raw_ms1_acc": r_cv[0] if r_cv else None,
                        "raw_ms1_auroc": r_cv[1] if r_cv else None,
                        "raw_ms1_fewshot5_auroc": _fit_logreg_fewshot(
                            comb_raw[kp], y_p, len(vcls), draws_p, c_reg=0.1, standardize=True
                        ),
                    }
                    if comb_raw_cb is not None:
                        cb_cv = _fit_logreg_cv(comb_raw_cb[kp], y_p, len(vcls), c_reg=0.1, standardize=True, seed=seed)
                        rec_p["raw_ms1_combat_acc"] = cb_cv[0] if cb_cv else None
                        rec_p["raw_ms1_combat_auroc"] = cb_cv[1] if cb_cv else None
                        rec_p["raw_ms1_combat_fewshot5_auroc"] = _fit_logreg_fewshot(
                            comb_raw_cb[kp], y_p, len(vcls), draws_p, c_reg=0.1, standardize=True
                        )
                    paired_res[f"paired_concat_{tname}"] = rec_p

        paired_res["cross_polarity_zero_shot_sex"] = xpol_sex
        paired_res["cross_polarity_zero_shot_case_or_control"] = xpol_cc

    return {
        "client_location": client_location,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "per_polarity": per_unit_results,
        "paired_cross_polarity": paired_res,
    }


def _pca_2d(x: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    xf = np.asarray(x, dtype=np.float64)
    if xf.shape[0] < 2:
        return np.zeros((xf.shape[0], 2), dtype=np.float64), (0.0, 0.0)
    xc = xf - np.mean(xf, axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    tot = float(np.sum(s**2))
    if tot <= 1e-12:
        return np.zeros((xf.shape[0], 2), dtype=np.float64), (0.0, 0.0)
    k = min(2, vt.shape[0])
    proj = xc @ vt[:k].T
    if k == 1:
        proj = np.hstack([proj, np.zeros((xf.shape[0], 1), dtype=np.float64)])
        return proj, (100.0 * float(s[0] ** 2) / tot, 0.0)
    return proj, (100.0 * float(s[0] ** 2) / tot, 100.0 * float(s[1] ** 2) / tot)


def _tsne_2d(x: np.ndarray, *, metric: str, seed: int = 42) -> np.ndarray:
    from sklearn.manifold import TSNE  # type: ignore[import-not-found]

    n = x.shape[0]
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


def render_client_embeddings_figures(
    *,
    checkpoint_path: str,
    client_location: str,
    output_dir: str | Path,
    max_tokens: int = 1022,
    min_dqs: float = 0.35,
    cache_dir: Path,
    load_embeddings_path: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Render dedicated 4x3 client PCA/t-SNE PNGs (Batch Order, Sex, Case/Control) per polarity + paired."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    from chromafm.model.architecture import ChromaFMConfig

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if checkpoint_path.startswith("s3://"):
        local_ckpt = cache_dir / "chromafm_client_vis.pt"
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

    assay_dirs = sync_client_assay_dirs(client_location, cache_dir=cache_dir)
    if not assay_dirs:
        return {"error": f"No extracted client units found at {client_location!r}"}

    dedup = cfg.iso_dim >= 12
    ds = DiskBackedChromaFMDataset.from_assay_dirs(
        assay_dirs,
        max_tokens=max_tokens,
        min_dqs=min_dqs,
        deduplicate_compounds=dedup,
        token_cache_dir=cache_dir / "_client_token_shards",
    )
    if len(ds) < 4:
        return {"error": f"Too few client runs loaded ({len(ds)})"}

    embs: np.ndarray | None = None
    if load_embeddings_path and Path(load_embeddings_path).exists():
        z = np.load(load_embeddings_path, allow_pickle=True)
        if "embs" in z and "unit_ids" in z and "run_ids" in z:
            z_embs = np.asarray(z["embs"], dtype=np.float32)
            z_map = {
                (str(u), str(r)): i
                for i, (u, r) in enumerate(zip(z["unit_ids"].tolist(), z["run_ids"].tolist(), strict=True))
            }
            ds_keys = [(e.unit_id, e.run_id) for e in ds.index_entries]
            if all(k in z_map for k in ds_keys):
                embs = np.stack([z_embs[z_map[k]] for k in ds_keys], axis=0)
                print(f"[client-viz] Loaded {len(embs)} cached client embeddings from {load_embeddings_path}", flush=True)

    if embs is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        model = ChromaFMModel(cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        model.eval()
        embs = _encode_client_dataset(model, ds, device=device, use_bf16=use_bf16)

    meta_map = load_client_run_metadata(assay_dirs)
    by_unit: dict[str, list[int]] = defaultdict(list)
    for i, ent in enumerate(ds.index_entries):
        by_unit[ent.unit_id].append(i)

    saved_files: list[str] = []
    sex_palette = {"Man": "#1f77b4", "Woman": "#e15759", "": "#cccccc"}
    cc_palette = {"Control": "#2ca02c", "Case": "#9467bd", "": "#cccccc"}

    paired_chunks: list[dict[str, Any]] = []

    for uid in sorted(by_unit.keys()):
        u_idxs = by_unit[uid]
        u_meta = [meta_map.get((uid, ds.index_entries[i].run_id), {}) for i in u_idxs]
        u_roles = [m.get("role") or ds.index_entries[i].role for i, m in zip(u_idxs, u_meta, strict=True)]
        bio_loc = [k for k, r in enumerate(u_roles) if r == "biological"]
        if len(bio_loc) < 6:
            continue

        bio_ds_idxs = [u_idxs[k] for k in bio_loc]
        bio_embs = embs[bio_ds_idxs]
        bio_raw_unnorm = _build_raw_ms1_matrix(ds, bio_ds_idxs, zscore=False)
        bio_raw = _zscore_cols(bio_raw_unnorm)
        bio_batches = [u_meta[k].get("batch", "") or "unknown" for k in bio_loc]
        bio_sex = [u_meta[k].get("sex", "") for k in bio_loc]
        bio_cc = [u_meta[k].get("case_or_control", "") for k in bio_loc]
        bio_subjs = [u_meta[k].get("subject_id", "") for k in bio_loc]

        ordered_batches = sorted(set(bio_batches), key=_batch_sort_key)
        has_combat = len([b for b in ordered_batches if b != "unknown"]) >= 2

        raw_pca, (rv1, rv2) = _pca_2d(bio_raw)
        fm_pca, (fv1, fv2) = _pca_2d(bio_embs)
        raw_tsne = _tsne_2d(bio_raw, metric="euclidean", seed=seed)
        fm_tsne = _tsne_2d(bio_embs, metric="cosine", seed=seed)

        raw_b_sil = _cosine_silhouette(bio_raw, bio_batches)
        fm_b_sil = _cosine_silhouette(bio_embs, bio_batches)

        b_cmap = plt.get_cmap("viridis")
        b_colors = {
            b: b_cmap(i / float(max(1, len(ordered_batches) - 1))) for i, b in enumerate(ordered_batches)
        }

        if has_combat:
            bio_raw_cb = _zscore_cols(combat_batch_correct(bio_raw_unnorm, bio_batches))
            cb_pca, (cbv1, cbv2) = _pca_2d(bio_raw_cb)
            cb_tsne = _tsne_2d(bio_raw_cb, metric="euclidean", seed=seed)
            cb_b_sil = _cosine_silhouette(bio_raw_cb, bio_batches)
            row_specs = [
                (raw_pca, f"Raw MS1 — 2D PCA ({rv1:.0f}%+{rv2:.0f}%)", raw_b_sil),
                (cb_pca, f"Raw MS1 + ComBat (batch IDs) — 2D PCA ({cbv1:.0f}%+{cbv2:.0f}%)", cb_b_sil),
                (fm_pca, f"ChromaFM h_bio (zero-shot) — 2D PCA ({fv1:.0f}%+{fv2:.0f}%)", fm_b_sil),
                (raw_tsne, "Raw MS1 — 2D t-SNE (euclidean)", raw_b_sil),
                (cb_tsne, "Raw MS1 + ComBat (batch IDs) — 2D t-SNE (euclidean)", cb_b_sil),
                (fm_tsne, "ChromaFM h_bio (zero-shot) — 2D t-SNE (cosine)", fm_b_sil),
            ]
        else:
            row_specs = [
                (raw_pca, f"Raw MS1 — 2D PCA ({rv1:.0f}%+{rv2:.0f}%)", raw_b_sil),
                (fm_pca, f"ChromaFM h_bio — 2D PCA ({fv1:.0f}%+{fv2:.0f}%)", fm_b_sil),
                (raw_tsne, "Raw MS1 — 2D t-SNE (euclidean)", raw_b_sil),
                (fm_tsne, "ChromaFM h_bio — 2D t-SNE (cosine)", fm_b_sil),
            ]

        n_rows = len(row_specs)
        fig, axes = plt.subplots(n_rows, 3, figsize=(18, 4.9 * n_rows), dpi=220)
        for r_i, (coords, row_lbl, b_sil) in enumerate(row_specs):
            # Col 1: Batch Order (b1 -> b7 chronologically ordered)
            ax0 = axes[r_i, 0]
            for b_name in ordered_batches:
                m = np.array([b == b_name for b in bio_batches], dtype=bool)
                ax0.scatter(
                    coords[m, 0],
                    coords[m, 1],
                    s=24,
                    alpha=0.78,
                    color=b_colors[b_name],
                    label=f"{b_name} ({int(m.sum())})",
                    linewidths=0,
                )
            ax0.set_title(f"{row_lbl}\nBatch Order (sil={b_sil})", fontsize=10, fontweight="bold")
            ax0.grid(alpha=0.2)
            if r_i == 0:
                ax0.legend(fontsize=7.5, ncol=2, loc="best", framealpha=0.88)

            # Col 2: Sex (Man vs Woman; NA in light grey)
            ax1 = axes[r_i, 1]
            na_m = np.array([s == "" for s in bio_sex], dtype=bool)
            if np.any(na_m):
                ax1.scatter(
                    coords[na_m, 0],
                    coords[na_m, 1],
                    s=16,
                    alpha=0.35,
                    color=sex_palette[""],
                    label=f"NA ({int(na_m.sum())})",
                    linewidths=0,
                )
            for s_lbl in sorted(c for c in set(bio_sex) if c):
                m = np.array([s == s_lbl for s in bio_sex], dtype=bool)
                ax1.scatter(
                    coords[m, 0],
                    coords[m, 1],
                    s=26,
                    alpha=0.82,
                    color=sex_palette.get(s_lbl, "#333333"),
                    label=f"{s_lbl} ({int(m.sum())})",
                    linewidths=0,
                )
            ax1.set_title(f"{row_lbl}\nSex", fontsize=10, fontweight="bold")
            ax1.grid(alpha=0.2)
            if r_i == 0:
                ax1.legend(fontsize=8, loc="best", framealpha=0.88)

            # Col 3: Case / Control
            ax2 = axes[r_i, 2]
            na_c = np.array([c == "" for c in bio_cc], dtype=bool)
            if np.any(na_c):
                ax2.scatter(
                    coords[na_c, 0],
                    coords[na_c, 1],
                    s=16,
                    alpha=0.35,
                    color=cc_palette[""],
                    label=f"NA ({int(na_c.sum())})",
                    linewidths=0,
                )
            for c_lbl in sorted(c for c in set(bio_cc) if c):
                m = np.array([c == c_lbl for c in bio_cc], dtype=bool)
                ax2.scatter(
                    coords[m, 0],
                    coords[m, 1],
                    s=26,
                    alpha=0.82,
                    color=cc_palette.get(c_lbl, "#333333"),
                    label=f"{c_lbl} ({int(m.sum())})",
                    linewidths=0,
                )
            ax2.set_title(f"{row_lbl}\nCase / Control", fontsize=10, fontweight="bold")
            ax2.grid(alpha=0.2)
            if r_i == 0:
                ax2.legend(fontsize=8, loc="best", framealpha=0.88)

        short_tag = re.sub(r"[^a-zA-Z0-9_]+", "_", uid).lower().removeprefix("client_")
        fig.suptitle(
            f"Client Cohort {uid} (n={len(bio_loc)} biological runs, {len(ordered_batches)} batches) — "
            + ("Raw MS1 vs Raw MS1 + ComBat vs ChromaFM (PCA & t-SNE)" if has_combat else "Raw MS1 vs ChromaFM (PCA & t-SNE)"),
            fontsize=13,
            fontweight="bold",
            y=0.996,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.985])
        fpath = out_dir / f"client_{short_tag}_embeddings.png"
        fig.savefig(fpath, dpi=220)
        plt.close(fig)
        saved_files.append(str(fpath))

        paired_chunks.append(
            {
                "uid": uid,
                "pol": "NEG" if "neg" in uid.lower() else ("POS" if "pos" in uid.lower() else uid),
                "embs": bio_embs,
                "batches": bio_batches,
                "sex": bio_sex,
                "cc": bio_cc,
                "subjs": bio_subjs,
            }
        )

    # Bonus joint POS+NEG ChromaFM figure when paired polarities are present
    if len(paired_chunks) >= 2:
        all_e = np.concatenate([c["embs"] for c in paired_chunks], axis=0)
        all_pol = [c["pol"] for c in paired_chunks for _ in range(len(c["embs"]))]
        all_bat = [b for c in paired_chunks for b in c["batches"]]
        all_sex = [s for c in paired_chunks for s in c["sex"]]
        all_cc = [x for c in paired_chunks for x in c["cc"]]

        j_pca, (jv1, jv2) = _pca_2d(all_e)
        j_tsne = _tsne_2d(all_e, metric="cosine", seed=seed)
        pol_sil = _cosine_silhouette(all_e, all_pol)
        bat_sil = _cosine_silhouette(all_e, all_bat)
        ord_b = sorted(set(all_bat), key=_batch_sort_key)
        b_cmap = plt.get_cmap("viridis")
        b_cols = {b: b_cmap(i / float(max(1, len(ord_b) - 1))) for i, b in enumerate(ord_b)}
        pol_cols = {"NEG": "#1f77b4", "POS": "#ff7f0e"}

        fig, axes = plt.subplots(2, 4, figsize=(22, 10.5), dpi=220)
        for r_i, (coords, rlbl) in enumerate(
            [(j_pca, f"ChromaFM Joint PCA ({jv1:.0f}%+{jv2:.0f}%)"), (j_tsne, "ChromaFM Joint t-SNE (cosine)")]
        ):
            for p_name in sorted(set(all_pol)):
                m = np.array([p == p_name for p in all_pol], dtype=bool)
                axes[r_i, 0].scatter(
                    coords[m, 0], coords[m, 1], s=18, alpha=0.68, color=pol_cols.get(p_name, "#555555"),
                    label=f"{p_name} ({int(m.sum())})", linewidths=0,
                )
            axes[r_i, 0].set_title(f"{rlbl}\nPolarity (sil={pol_sil})", fontsize=10, fontweight="bold")
            axes[r_i, 0].grid(alpha=0.2)
            if r_i == 0:
                axes[r_i, 0].legend(fontsize=8, loc="best")

            for b_name in ord_b:
                m = np.array([b == b_name for b in all_bat], dtype=bool)
                axes[r_i, 1].scatter(
                    coords[m, 0], coords[m, 1], s=18, alpha=0.72, color=b_cols[b_name],
                    label=f"{b_name} ({int(m.sum())})", linewidths=0,
                )
            axes[r_i, 1].set_title(f"{rlbl}\nBatch Order (sil={bat_sil})", fontsize=10, fontweight="bold")
            axes[r_i, 1].grid(alpha=0.2)
            if r_i == 0:
                axes[r_i, 1].legend(fontsize=7.5, ncol=2, loc="best")

            for s_lbl in ["", *sorted(c for c in set(all_sex) if c)]:
                m = np.array([s == s_lbl for s in all_sex], dtype=bool)
                if not np.any(m):
                    continue
                axes[r_i, 2].scatter(
                    coords[m, 0], coords[m, 1], s=16 if s_lbl == "" else 20, alpha=0.3 if s_lbl == "" else 0.78,
                    color=sex_palette.get(s_lbl, "#333333"), label=f"{s_lbl or 'NA'} ({int(m.sum())})", linewidths=0,
                )
            axes[r_i, 2].set_title(f"{rlbl}\nSex", fontsize=10, fontweight="bold")
            axes[r_i, 2].grid(alpha=0.2)
            if r_i == 0:
                axes[r_i, 2].legend(fontsize=8, loc="best")

            for c_lbl in ["", *sorted(c for c in set(all_cc) if c)]:
                m = np.array([c == c_lbl for c in all_cc], dtype=bool)
                if not np.any(m):
                    continue
                axes[r_i, 3].scatter(
                    coords[m, 0], coords[m, 1], s=16 if c_lbl == "" else 20, alpha=0.3 if c_lbl == "" else 0.78,
                    color=cc_palette.get(c_lbl, "#333333"), label=f"{c_lbl or 'NA'} ({int(m.sum())})", linewidths=0,
                )
            axes[r_i, 3].set_title(f"{rlbl}\nCase / Control", fontsize=10, fontweight="bold")
            axes[r_i, 3].grid(alpha=0.2)
            if r_i == 0:
                axes[r_i, 3].legend(fontsize=8, loc="best")

        fig.suptitle(
            f"Client Paired Cohort Joint POS + NEG Space in ChromaFM h_bio (n={len(all_e)} runs)",
            fontsize=13,
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.965])
        fp_joint = out_dir / "client_paired_pos_neg_embeddings.png"
        fig.savefig(fp_joint, dpi=220)
        plt.close(fig)
        saved_files.append(str(fp_joint))

    return {"n_runs": len(ds), "units": sorted(by_unit.keys()), "saved_figures": saved_files}
