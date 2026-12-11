"""Comprehensive Phase 2 zero-shot evaluation suite on strictly held-out studies (MS1-only inference).

Evaluates all three ChromaFM downstream goals:
  1. Within-study phenotype linear probe (AUROC & accuracy strictly inside each held-out study).
  2. Batch-invariant sample embeddings (Pooled-QC cosine, Multi-Method Twin R@1/R@5/MRR, study silhouette).
  3. Zero-shot MS1-only cross-study feature alignment (Sinkhorn OT Recall@1 / Recall@5 / MRR vs hidden MS2 pairs).
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from chromafm.corpus.worker import s3_download_file, s3_object_exists
from chromafm.model.alignment import (
    PreindexedUnit,
    evaluate_zero_shot_alignment_preindexed,
    preindex_unit,
)
from chromafm.model.architecture import ChromaFMConfig, ChromaFMModel
from chromafm.model.batch_correction import combat_batch_correct, qc_rlsc_drift_correct
from chromafm.model.client_eval import evaluate_client_dataset
from chromafm.model.dataset import DiskBackedChromaFMDataset, make_collate_fn, sync_corpus_for_training
from chromafm.model.twin_eval import (
    canonicalize_tissue_matrix,
    evaluate_multi_method_twins,
    is_same_matrix_pair,
    load_run_tissue_map,
)

DEFAULT_CORPUS = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/corpus"

# Module-level copy-on-write state for zero-pickling Linux `fork` Goal 3 scoring
_FORK_UNIT_CACHE: dict[str, PreindexedUnit] = {}
_FORK_RUN_SINKHORN: bool = True


def _score_align_chunk_fork(
    chunk: list[tuple[str, str, set[tuple[str, str]]]],
) -> list[tuple[str, dict[str, float]]]:
    """Score a batch of Goal 3 study-pairs inside a forked worker process (zero GIL contention)."""
    out: list[tuple[str, dict[str, float]]] = []
    for ua_s, ub_s, gt in chunk:
        ev = evaluate_zero_shot_alignment_preindexed(
            _FORK_UNIT_CACHE[ua_s],
            _FORK_UNIT_CACHE[ub_s],
            gt,
            run_sinkhorn=_FORK_RUN_SINKHORN,
        )
        if ev["n_gt"] > 0:
            out.append((f"{ua_s} <-> {ub_s}", ev))
    return out


def _prepare_valid_classes(labels: list[str], min_per_class: int = 4) -> tuple[list[int], np.ndarray, list[str]] | None:
    counts: dict[str, int] = defaultdict(int)
    for lb in labels:
        counts[lb] += 1
    valid_classes = sorted(c for c, cnt in counts.items() if cnt >= min_per_class)
    if len(valid_classes) < 2:
        return None
    keep = [i for i, lb in enumerate(labels) if lb in valid_classes]
    y = np.array([valid_classes.index(labels[i]) for i in keep], dtype=np.int64)
    return keep, y, valid_classes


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
    """Stratified k-fold L2 LogisticRegression CV with optional fold-strict standardization."""
    counts = np.bincount(y, minlength=n_classes)
    n_folds = min(5, int(counts.min()))
    if n_folds < 2:
        return None
    try:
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
            probs = clf.predict_proba(x_te)
            acc, auc = _score_predictions(y[te], probs, n_classes)
            accs.append(acc)
            aurocs.append(auc)
        return round(float(np.mean(accs)), 4), round(float(np.mean(aurocs)), 4)
    except ImportError:
        return None


def _fewshot_draws(y: np.ndarray, n_classes: int, k_shot: int = 5, n_trials: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate stratified k-shot train/test index pairs when every class has >= k_shot + 2 samples."""
    counts = np.bincount(y, minlength=n_classes)
    if int(counts.min()) < k_shot + 2:
        return []
    rng = np.random.default_rng(seed)
    draws: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n_trials):
        tr_parts: list[np.ndarray] = []
        te_parts: list[np.ndarray] = []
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
    try:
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
    except ImportError:
        return None


def _build_raw_ms1_matrix(ds: DiskBackedChromaFMDataset, idxs: list[int]) -> np.ndarray:
    """Build aligned per-study raw MS1 compound-intensity matrix (N_samples, M_compounds)."""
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
    for row_i, s in enumerate(samples):
        if s.feature_ids:
            for j, fid in enumerate(s.feature_ids):
                mat[row_i, feat_to_col[fid]] = float(s.normalized_abundance[j])
    return mat


def _extract_penultimate_states(
    model: ChromaFMModel,
    ds: DiskBackedChromaFMDataset,
    idxs: list[int],
    *,
    device: torch.device,
    use_bf16: bool,
    chunk_size: int = 24,
) -> dict[str, torch.Tensor]:
    """Precompute frozen penultimate Transformer states (input to last block) in bounded GPU chunks."""
    sub = [ds[i] for i in idxs]
    raw_max_m = max(max(int(s.mz.shape[0]) for s in sub), 1)
    collate = make_collate_fn(
        ds, mask_ratio=0.0, ms2_embed_dim=model.cfg.ms2_embed_dim, training=False, fixed_max_m=raw_max_m
    )
    is_isab = getattr(model, "backbone_type", "sab") == "hybrid_isab"
    has_tail_sab = is_isab and len(model.blocks) > 0
    pure_isab = is_isab and not has_tail_sab
    h_parts: list[torch.Tensor] = []
    lat_parts: list[torch.Tensor] = []
    lmask_parts: list[torch.Tensor] = []
    fmask_parts: list[torch.Tensor] = []
    tmask_parts: list[torch.Tensor] = []
    dqs_parts: list[torch.Tensor] = []
    abund_parts: list[torch.Tensor] = []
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
    epochs: int = 25,
    lr: float = 2e-4,
    seed: int = 42,
) -> tuple[float, float]:
    """Fine-tune last Transformer block + pooling readout + linear head strictly on training fold."""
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
    # Residual unnormalized signed-token attention head: isolates subtle 10-20 biomarker shifts
    # directly from (abund_eff * z_feat) without unit-norm squashing, fused with pretrained h_bio.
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
    # Class-balanced weights so imbalanced clinical cohorts don't collapse to majority class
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

        # Unnormalized signed-token residual readout (preserves fold-change magnitude of sparse biomarkers)
        tg = tok_gate(z_feat).masked_fill(~tmask_sub.unsqueeze(-1), -1e4)
        tw = F.softmax(tg, dim=1).transpose(1, 2)  # (B, n_tok_heads, M)
        signed_tok = torch.bmm(tw, abund_eff.unsqueeze(-1) * z_feat).reshape(h_cls.shape[0], -1)
        return head(h_bio) + tok_head(tok_drop(signed_tok))

    bs = min(32, len(tr))
    # Guarantee >= 45-60 gradient steps even on small clinical cohorts (n_tr <= 32 -> 1 batch/epoch),
    # with 2-stage head-first warmup so randomly-initialized heads never scramble pretrained weights.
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

    last_blk.eval()
    final_norm.eval()
    pool_gate.eval()
    sample_proj.eval()
    if sample_norm is not None:
        sample_norm.eval()
    head.eval()
    tok_gate.eval()
    tok_drop.eval()
    tok_head.eval()
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        te_parts = [_forward_sub(te_idx[s : s + 32]).float() for s in range(0, len(te_idx), 32)]
        te_logits = torch.cat(te_parts, dim=0)
        probs = F.softmax(te_logits, dim=-1).cpu().numpy()
    return _score_predictions(y[te], probs, n_classes)


def _load_unit_technical_meta(assay_dirs: list[Path]) -> dict[tuple[str, str], tuple[str, float | None]]:
    """Load optional (batch_id, injection_order) from runs_metadata.parquet for batch-corrected baselines."""
    out: dict[tuple[str, str], tuple[str, float | None]] = {}
    bad = {"", "na", "n/a", "nan", "none", "null", "unknown", "missing", "-"}
    for adir in assay_dirs:
        mp = adir / "runs_metadata.parquet"
        if not mp.exists():
            continue
        try:
            df = pd.read_parquet(mp)
        except Exception:
            continue
        cols = [c for c in ("run_id", "batch_id", "injection_order") if c in df.columns]
        if "run_id" not in cols or len(cols) == 1:
            continue
        uid = adir.name
        for rec in df[cols].to_dict(orient="records"):
            rid = str(rec.get("run_id") or "").strip()
            if not rid:
                continue
            b_raw = rec.get("batch_id")
            b_str = "" if (b_raw is None or (isinstance(b_raw, float) and np.isnan(b_raw))) else str(b_raw).strip()
            if b_str.lower() in bad:
                b_str = ""
            ord_raw = rec.get("injection_order")
            ord_val: float | None = None
            if ord_raw is not None and not (isinstance(ord_raw, float) and np.isnan(ord_raw)):
                try:
                    ord_val = float(ord_raw)
                except (TypeError, ValueError):
                    ord_val = None
            if b_str or ord_val is not None:
                out[(uid, rid)] = (b_str, ord_val)
    return out


def _derive_run_order(
    ds: DiskBackedChromaFMDataset,
    idxs: list[int],
    tech_meta: dict[tuple[str, str], tuple[str, float | None]],
) -> np.ndarray:
    """Numeric injection order for an assay's runs (uses injection_order if available, else run_id rank)."""
    keys: list[tuple[int, float, str]] = []
    for i in idxs:
        e = ds.index_entries[i]
        _, ord_v = tech_meta.get((e.unit_id, e.run_id), ("", None))
        if ord_v is not None and np.isfinite(ord_v):
            keys.append((0, float(ord_v), e.run_id))
        else:
            keys.append((1, 0.0, e.run_id))
    if all(k[0] == 0 for k in keys):
        return np.array([k[1] for k in keys], dtype=np.float64)
    order = sorted(range(len(idxs)), key=lambda pos: keys[pos])
    ranks = np.empty(len(idxs), dtype=np.float64)
    for r, pos in enumerate(order):
        ranks[pos] = float(r)
    return ranks


def _within_study_phenotype_benchmark(
    embs: np.ndarray,
    labels: list[str],
    *,
    ds: DiskBackedChromaFMDataset | None = None,
    idxs: list[int] | None = None,
    qc_idxs: list[int] | None = None,
    tech_meta: dict[tuple[str, str], tuple[str, float | None]] | None = None,
    model: ChromaFMModel | None = None,
    device: torch.device | None = None,
    use_bf16: bool = False,
    run_finetune: bool = True,
    ft_epochs: int = 15,
    ft_fewshot_trials: int = 3,
    seed: int = 42,
) -> dict[str, float] | None:
    """Compare Frozen ChromaFM, Fine-Tuned ChromaFM, and Raw-MS1 L2 LogReg on exact same CV & 5-shot splits."""
    prep = _prepare_valid_classes(labels, min_per_class=4)
    if prep is None:
        return None
    keep, y, valid_classes = prep
    n_classes = len(valid_classes)
    x_emb = embs[keep]
    counts = np.bincount(y, minlength=n_classes)
    n_folds = min(5, int(counts.min()))
    if n_folds < 2:
        return None

    out: dict[str, float] = {
        "n_samples": float(len(keep)),
        "n_classes": float(n_classes),
    }

    frozen_cv = _fit_logreg_cv(x_emb, y, n_classes, c_reg=1.0, standardize=False, seed=seed)
    if frozen_cv is None:
        return None
    out["probe_acc"], out["probe_auroc"] = frozen_cv

    draws = _fewshot_draws(y, n_classes, k_shot=5, n_trials=max(1, int(ft_fewshot_trials)), seed=seed)
    f5 = _fit_logreg_fewshot(x_emb, y, n_classes, draws, c_reg=1.0, standardize=False)
    if f5 is not None:
        out["frozen_fewshot5_auroc"] = f5

    if ds is not None and idxs is not None:
        keep_ds_idxs = [idxs[k] for k in keep]
        x_raw = _build_raw_ms1_matrix(ds, keep_ds_idxs)
        raw_cv = _fit_logreg_cv(x_raw, y, n_classes, c_reg=0.1, standardize=True, seed=seed)
        if raw_cv is not None:
            out["raw_ms1_acc"], out["raw_ms1_auroc"] = raw_cv
        r5 = _fit_logreg_fewshot(x_raw, y, n_classes, draws, c_reg=0.1, standardize=True)
        if r5 is not None:
            out["raw_ms1_fewshot5_auroc"] = r5

        # Label-free Pooled-QC LOESS drift correction baseline (Dunn et al., 2011) when >= 4 Pooled-QCs exist
        if qc_idxs and len(qc_idxs) >= 4:
            joint_idxs = keep_ds_idxs + list(qc_idxs)
            x_joint = _build_raw_ms1_matrix(ds, joint_idxs)
            qc_mask = np.zeros(len(joint_idxs), dtype=bool)
            qc_mask[len(keep_ds_idxs) :] = True
            r_ord = _derive_run_order(ds, joint_idxs, tech_meta or {})
            x_rlsc = qc_rlsc_drift_correct(x_joint, qc_mask, run_order=r_ord)[: len(keep_ds_idxs)]
            rlsc_cv = _fit_logreg_cv(x_rlsc, y, n_classes, c_reg=0.1, standardize=True, seed=seed)
            if rlsc_cv is not None:
                out["raw_ms1_qc_rlsc_acc"], out["raw_ms1_qc_rlsc_auroc"] = rlsc_cv
            rlsc5 = _fit_logreg_fewshot(x_rlsc, y, n_classes, draws, c_reg=0.1, standardize=True)
            if rlsc5 is not None:
                out["raw_ms1_qc_rlsc_fewshot5_auroc"] = rlsc5

        # Label-free Empirical-Bayes ComBat baseline (Johnson et al., 2007) when >= 2 explicit batches exist
        if tech_meta:
            b_labels = [
                tech_meta.get((ds.index_entries[i].unit_id, ds.index_entries[i].run_id), ("", None))[0]
                for i in keep_ds_idxs
            ]
            if len({b for b in b_labels if b}) >= 2:
                x_cb = combat_batch_correct(x_raw, b_labels)
                cb_cv = _fit_logreg_cv(x_cb, y, n_classes, c_reg=0.1, standardize=True, seed=seed)
                if cb_cv is not None:
                    out["raw_ms1_combat_acc"], out["raw_ms1_combat_auroc"] = cb_cv
                cb5 = _fit_logreg_fewshot(x_cb, y, n_classes, draws, c_reg=0.1, standardize=True)
                if cb5 is not None:
                    out["raw_ms1_combat_fewshot5_auroc"] = cb5

        if run_finetune and model is not None and device is not None:
            from sklearn.model_selection import StratifiedKFold  # type: ignore[import-not-found]

            cached = _extract_penultimate_states(model, ds, keep_ds_idxs, device=device, use_bf16=use_bf16)
            skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            ft_accs: list[float] = []
            ft_aucs: list[float] = []
            ft_lr = 3e-4 if ft_epochs <= 18 else 2e-4
            for f_i, (tr, te) in enumerate(skf.split(x_emb, y)):
                acc, auc = _finetune_single_split(
                    model,
                    cached,
                    y,
                    tr,
                    te,
                    n_classes,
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
                ft5_aucs: list[float] = []
                for d_i, (tr, te) in enumerate(draws):
                    _, auc = _finetune_single_split(
                        model,
                        cached,
                        y,
                        tr,
                        te,
                        n_classes,
                        device=device,
                        use_bf16=use_bf16,
                        epochs=ft_epochs,
                        lr=ft_lr,
                        seed=seed + 100 + d_i,
                    )
                    ft5_aucs.append(auc)
                out["finetuned_fewshot5_auroc"] = round(float(np.mean(ft5_aucs)), 4)

    return out


def _infer_pol_tag(pol_id: int, assay_id: str) -> str:
    if pol_id == 1:
        return "pos"
    if pol_id == 2:
        return "neg"
    low = assay_id.lower()
    has_p = ("pos" in low) and ("neg" not in low)
    has_n = ("neg" in low) and ("pos" not in low)
    if has_p:
        return "pos"
    if has_n:
        return "neg"
    return "unk"


def _eval_cross_polarity_zero_shot_transfer(
    embs: np.ndarray,
    ds: DiskBackedChromaFMDataset,
    sample_pols: list[int],
    *,
    seed: int = 42,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Evaluate strict subject-disjoint Cross-Polarity Zero-Shot Phenotype Transfer (NEG->POS & POS->NEG).

    Trains a frozen L2 linear classifier strictly on one ionization polarity (e.g. NEG) of training
    subjects and predicts ZERO-SHOT on the opposite polarity (POS) of unseen held-out subjects.
    Impossible for raw MS1 feature tables (completely disjoint m/z columns).
    """
    try:
        from sklearn.linear_model import LogisticRegression  # type: ignore[import-not-found]
        from sklearn.model_selection import StratifiedKFold  # type: ignore[import-not-found]
    except ImportError:
        return {}, {}

    by_study_assay: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, e in enumerate(ds.index_entries):
        if e.role == "biological" and e.phenotype_label:
            by_study_assay[e.study_id][e.assay_id].append(i)

    def _dir_transfer(
        tr_idxs: list[int],
        te_idxs: list[int],
        class_to_id: dict[str, int],
        n_classes: int,
    ) -> tuple[float, float] | None:
        tr_subj = [ds.index_entries[i].biospecimen_id or ds.index_entries[i].run_id for i in tr_idxs]
        te_subj = [ds.index_entries[i].biospecimen_id or ds.index_entries[i].run_id for i in te_idxs]
        overlap = set(tr_subj) & set(te_subj)

        # Case 1: Completely disjoint subjects -> single zero-shot train(A) -> test(B)
        if not overlap:
            x_tr = embs[tr_idxs]
            y_tr = np.array([class_to_id[str(ds.index_entries[i].phenotype_label)] for i in tr_idxs], dtype=np.int64)
            x_te = embs[te_idxs]
            y_te = np.array([class_to_id[str(ds.index_entries[i].phenotype_label)] for i in te_idxs], dtype=np.int64)
            if len(np.unique(y_tr)) < n_classes or len(np.unique(y_te)) < n_classes:
                return None
            clf = LogisticRegression(max_iter=500, C=1.0)
            clf.fit(x_tr, y_tr)
            probs = clf.predict_proba(x_te)
            acc, auc = _score_predictions(y_te, probs, n_classes)
            return round(acc, 4), round(auc, 4)

        # Case 2: Shared subjects -> strict subject-disjoint stratified K-fold CV across polarities!
        subj_label: dict[str, int] = {}
        for i, s in zip(tr_idxs, tr_subj, strict=True):
            subj_label[s] = class_to_id[str(ds.index_entries[i].phenotype_label)]
        for i, s in zip(te_idxs, te_subj, strict=True):
            subj_label.setdefault(s, class_to_id[str(ds.index_entries[i].phenotype_label)])
        all_subjs = sorted(subj_label.keys())
        y_subjs = np.array([subj_label[s] for s in all_subjs], dtype=np.int64)
        counts = np.bincount(y_subjs, minlength=n_classes)
        n_folds = min(5, int(counts.min()))
        if n_folds < 2:
            return None
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        accs: list[float] = []
        aucs: list[float] = []
        for f_tr, f_te in skf.split(all_subjs, y_subjs):
            tr_set = {all_subjs[k] for k in f_tr}
            te_set = {all_subjs[k] for k in f_te}
            loc_tr = [i for i, s in zip(tr_idxs, tr_subj, strict=True) if s in tr_set]
            loc_te = [i for i, s in zip(te_idxs, te_subj, strict=True) if s in te_set]
            if not loc_tr or not loc_te:
                continue
            y_tr = np.array([class_to_id[str(ds.index_entries[i].phenotype_label)] for i in loc_tr], dtype=np.int64)
            y_te = np.array([class_to_id[str(ds.index_entries[i].phenotype_label)] for i in loc_te], dtype=np.int64)
            if len(np.unique(y_tr)) < n_classes or len(np.unique(y_te)) < n_classes:
                continue
            clf = LogisticRegression(max_iter=500, C=1.0)
            clf.fit(embs[loc_tr], y_tr)
            probs = clf.predict_proba(embs[loc_te])
            acc, auc = _score_predictions(y_te, probs, n_classes)
            accs.append(acc)
            aucs.append(auc)
        if not aucs:
            return None
        return round(float(np.mean(accs)), 4), round(float(np.mean(aucs)), 4)

    pair_results: dict[str, dict[str, float]] = {}
    all_aucs: list[float] = []
    all_accs: list[float] = []

    for sid, assay_map in sorted(by_study_assay.items()):
        if len(assay_map) < 2:
            continue
        # Pick largest POS assay and largest NEG assay per study (avoids combinatoric clutter on 7-assay studies)
        pos_assays = [
            (len(idxs), aid, idxs)
            for aid, idxs in assay_map.items()
            if _infer_pol_tag(sample_pols[idxs[0]], aid) == "pos"
        ]
        neg_assays = [
            (len(idxs), aid, idxs)
            for aid, idxs in assay_map.items()
            if _infer_pol_tag(sample_pols[idxs[0]], aid) == "neg"
        ]
        if not pos_assays or not neg_assays:
            continue
        # Prefer the largest SAME-MATRIX (NEG, POS) pair so multi-tissue studies like MTBLS138
        # pair Serum<->Serum or Cecal<->Cecal instead of testing a Serum classifier on Cecal gut!
        cand_pairs: list[tuple[int, int, str, list[int], str, list[int]]] = []
        for n_len, n_aid, n_idxs in neg_assays:
            n_mat = canonicalize_tissue_matrix(None, n_aid)
            for p_len, p_aid, p_idxs in pos_assays:
                p_mat = canonicalize_tissue_matrix(None, p_aid)
                same_m = 1 if is_same_matrix_pair(n_mat, p_mat) else 0
                cand_pairs.append((same_m, min(n_len, p_len), n_aid, n_idxs, p_aid, p_idxs))
        cand_pairs.sort(key=lambda t: (t[0], t[1], t[2], t[4]), reverse=True)
        _, _, neg_aid, neg_idxs, pos_aid, pos_idxs = cand_pairs[0]

        pos_cnt = Counter(str(ds.index_entries[i].phenotype_label) for i in pos_idxs)
        neg_cnt = Counter(str(ds.index_entries[i].phenotype_label) for i in neg_idxs)
        shared_cls = sorted(c for c in (set(pos_cnt) & set(neg_cnt)) if pos_cnt[c] >= 3 and neg_cnt[c] >= 3)
        if len(shared_cls) < 2:
            continue
        c2i = {c: k for k, c in enumerate(shared_cls)}
        p_keep = [i for i in pos_idxs if str(ds.index_entries[i].phenotype_label) in c2i]
        n_keep = [i for i in neg_idxs if str(ds.index_entries[i].phenotype_label) in c2i]
        n_cls = len(shared_cls)

        n2p = _dir_transfer(n_keep, p_keep, c2i, n_cls)
        p2n = _dir_transfer(p_keep, n_keep, c2i, n_cls)
        if n2p is None and p2n is None:
            continue
        aucs_pair = [x[1] for x in (n2p, p2n) if x is not None]
        accs_pair = [x[0] for x in (n2p, p2n) if x is not None]
        mean_auc = round(float(np.mean(aucs_pair)), 4)
        mean_acc = round(float(np.mean(accs_pair)), 4)
        pair_results[f"{sid}__{neg_aid[:24]}<->{pos_aid[:24]}"] = {
            "n_classes": float(n_cls),
            "n_neg": float(len(n_keep)),
            "n_pos": float(len(p_keep)),
            "neg_to_pos_auroc": n2p[1] if n2p is not None else None,
            "pos_to_neg_auroc": p2n[1] if p2n is not None else None,
            "mean_xpol_auroc": mean_auc,
            "mean_xpol_acc": mean_acc,
        }
        all_aucs.append(mean_auc)
        all_accs.append(mean_acc)

    summary: dict[str, float] = {}
    if all_aucs:
        summary = {
            "n_studies": float(len(all_aucs)),
            "mean_xpol_auroc": round(float(np.mean(all_aucs)), 4),
            "median_xpol_auroc": round(float(np.median(all_aucs)), 4),
            "mean_xpol_acc": round(float(np.mean(all_accs)), 4),
        }
    return pair_results, summary


def _study_silhouette_cosine(embs: np.ndarray, study_ids: list[str]) -> float | None:
    """Compute exact cosine silhouette score in O(N*C*D) via cluster centroids (~50,000x faster than O(N^2*C))."""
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


def evaluate_checkpoint(
    checkpoint_path: str,
    corpus_location: str,
    *,
    split: str = "heldout",
    max_tokens: int = 1024,
    min_dqs: float = 0.35,
    cache_dir: str = "/tmp/chromafm_train_cache",
    run_finetune: bool = True,
    ft_epochs: int = 15,
    ft_fewshot_trials: int = 3,
    max_align_pairs: int = 6000,
    run_sinkhorn: bool = True,
    save_embeddings_path: str | None = None,
    client_dir: str | None = None,
    run_client_finetune: bool = True,
    client_only: bool = False,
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
    cfg_dict.setdefault("n_pool_queries", 1)
    cfg_dict.setdefault("eic_encoder", "conv1d")
    cfg_dict.setdefault("dino_prototypes", 0)
    cfg_dict.setdefault("use_intensity_rank", False)
    cfg_dict.setdefault("use_contrastive_proj", False)
    cfg_dict.setdefault("use_sample_center", False)
    cfg = ChromaFMConfig(**cfg_dict)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model = ChromaFMModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    if client_only:
        if not client_dir:
            return {"error": "--client-only requires --client-dir"}
        client_save = None
        if save_embeddings_path:
            sp = Path(save_embeddings_path)
            client_save = str(sp.with_name(f"{sp.stem}_client{sp.suffix or '.npz'}"))
        return {
            "client_evaluation": evaluate_client_dataset(
                model,
                client_dir,
                device=device,
                use_bf16=use_bf16,
                max_tokens=max_tokens,
                min_dqs=min_dqs,
                cache_dir=cdir,
                run_finetune=run_client_finetune,
                ft_epochs=ft_epochs,
                ft_fewshot_trials=max(ft_fewshot_trials, 5),
                save_embeddings_path=client_save,
            )
        }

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

    t_stage = time.perf_counter()
    eval_nw = min(4, max(0, (os.cpu_count() or 2) // 4)) if len(ds) >= 64 else 0
    print(f"[eval 1/4] Encoding {len(ds)} held-out runs (batch=64, workers={eval_nw})...", flush=True)
    loader = DataLoader(
        ds,
        batch_size=64,
        shuffle=False,
        num_workers=eval_nw,
        pin_memory=device.type == "cuda",
        collate_fn=make_collate_fn(ds, mask_ratio=0.0, ms2_embed_dim=cfg.ms2_embed_dim, training=False),
    )

    sample_embs: list[np.ndarray] = []
    sample_pols: list[int] = []
    # Accumulate consensus MS1 contextual feature embeddings per (unit_id, feature_id)
    # Capping feature-dict accumulation at 24 runs/unit gives >0.999 identical consensus vectors at 10x speed.
    unit_feat_sum: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    unit_feat_cnt: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    unit_feat_mz: dict[str, dict[str, float]] = defaultdict(dict)
    unit_seen_runs: dict[str, int] = defaultdict(int)

    cursor = 0
    with torch.no_grad():
        for batch in loader:
            b = batch["mz"].shape[0]
            all_valid = bool(batch["token_mask"].all().item())
            sample_pols.extend(int(x) for x in batch["polarity_id"].tolist())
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
                    all_valid=all_valid,
                    compute_ms2=False,
                )
            sample_embs.append(out.sample_embedding.float().cpu().numpy())
            z_np = out.feature_embeddings.float().cpu().numpy()
            for off in range(b):
                ent = ds.index_entries[cursor + off]
                uid = ent.unit_id or f"{ent.study_id}__{ent.assay_id}"
                if unit_seen_runs[uid] >= 24:
                    continue
                unit_seen_runs[uid] += 1
                s = ds[cursor + off]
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
    print(f"[eval 1/4] Done encoding {len(ds)} held-out runs in {time.perf_counter() - t_stage:.1f}s", flush=True)

    embs = np.concatenate(sample_embs, axis=0)
    studies = [s.study_id for s in ds.index_entries]
    assays = [s.assay_id for s in ds.index_entries]
    bios = [s.biospecimen_id for s in ds.index_entries]
    roles = [s.role for s in ds.index_entries]

    if save_embeddings_path:
        save_p = Path(save_embeddings_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            save_p,
            embs=embs.astype(np.float32, copy=False),
            sample_pols=np.asarray(sample_pols, dtype=np.int32),
            study_ids=np.asarray(studies, dtype=object),
            assay_ids=np.asarray(assays, dtype=object),
            unit_ids=np.asarray([s.unit_id for s in ds.index_entries], dtype=object),
            run_ids=np.asarray([s.run_id for s in ds.index_entries], dtype=object),
            split=np.asarray([split], dtype=object),
        )
        print(f"[eval 1/4] Saved reusable sample embeddings -> {save_p}", flush=True)

    # Goal 1: Within-study phenotype benchmarks (Frozen ChromaFM vs Fine-Tuned ChromaFM vs Raw MS1 / Batch-Corrected)
    t_stage = time.perf_counter()
    pheno_probes: dict[str, dict[str, float]] = {}
    tech_meta = _load_unit_technical_meta(assay_dirs)
    by_unit_idx: dict[str, list[int]] = defaultdict(list)
    by_unit_qc: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(ds.index_entries):
        uid_k = s.unit_id or f"{s.study_id}__{s.assay_id}"
        if s.phenotype_label and s.role == "biological":
            by_unit_idx[uid_k].append(i)
        elif s.role == "pooled_qc":
            by_unit_qc[uid_k].append(i)
    print(f"[eval 2/4] Running Goal 1 within-study phenotype probes across {len(by_unit_idx)} units...", flush=True)
    for uid, idxs in sorted(by_unit_idx.items()):
        res_p = _within_study_phenotype_benchmark(
            embs[idxs],
            [str(ds.index_entries[i].phenotype_label) for i in idxs],
            ds=ds,
            idxs=idxs,
            qc_idxs=by_unit_qc.get(uid),
            tech_meta=tech_meta,
            model=model,
            device=device,
            use_bf16=use_bf16,
            run_finetune=run_finetune,
            ft_epochs=ft_epochs,
            ft_fewshot_trials=ft_fewshot_trials,
        )
        if res_p is not None:
            pheno_probes[uid] = res_p
    xpol_transfer, xpol_transfer_summary = _eval_cross_polarity_zero_shot_transfer(embs, ds, sample_pols)
    print(
        f"[eval 2/4] Done Goal 1 ({len(pheno_probes)} valid units, "
        f"{len(xpol_transfer)} cross-polarity zero-shot studies) in {time.perf_counter() - t_stage:.1f}s",
        flush=True,
    )

    # Goal 2: Batch-invariant sample embeddings (O(N) pre-grouped QC cosine, Multi-Method Twins, Study Silhouette)
    t_stage = time.perf_counter()
    print("[eval 3/4] Computing Goal 2 batch invariance, Pooled-QC cosine & multi-method twins...", flush=True)
    qc_cos: list[float] = []
    qc_clean_cos: list[float] = []
    qc_assay_means: list[float] = []
    qc_assay_medians: list[float] = []
    by_unit_runs: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx_i in range(len(embs)):
        by_unit_runs[(studies[idx_i], assays[idx_i])].append(idx_i)

    for uid_pair in sorted(by_unit_runs.keys()):
        all_u = by_unit_runs[uid_pair]
        qi = [i for i in all_u if roles[i] == "pooled_qc"]
        if len(qi) >= 2:
            cmat = embs[qi] @ embs[qi].T
            vals = cmat[np.triu_indices(len(qi), k=1)]
            qc_cos.extend(vals.tolist())
            # Exclude mislabeled all-QC studies (e.g. 44/44 QCs) for clean QC replicate fidelity reporting
            if len(all_u) < 10 or len(qi) <= 0.45 * len(all_u):
                qc_clean_cos.extend(vals.tolist())
                qc_assay_means.append(float(np.mean(vals)))
                qc_assay_medians.append(float(np.median(vals)))

    heldout_uids = {s.unit_id for s in ds.index_entries}
    heldout_dirs = [adir for adir in assay_dirs if adir.name in heldout_uids]
    tissue_map = load_run_tissue_map(heldout_dirs)
    run_matrices = [
        canonicalize_tissue_matrix(tissue_map.get((s.unit_id, s.run_id)), s.assay_id)
        for s in ds.index_entries
    ]
    twin_metrics = evaluate_multi_method_twins(
        embs,
        studies,
        assays,
        bios,
        sample_pols,
        run_matrices,
    )

    print(f"[eval 3/4] Done Goal 2 in {time.perf_counter() - t_stage:.1f}s", flush=True)

    # Goal 3: Zero-shot MS1-only Cross-Study Feature Alignment vs hidden MS2 pairs
    t_stage = time.perf_counter()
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
            if allowed:
                pdf = pdf[pdf["study_a"].isin(allowed) | pdf["study_b"].isin(allowed)]
            # Also encode any reference-study partner paired with a held-out study (strictly MS1-only, never trained on this pair!)
            partner_units_needed: set[str] = set()
            partner_studies: set[str] = set()
            for ua_s, ub_s, sa_s, sb_s in zip(
                pdf["unit_a"].astype(str), pdf["unit_b"].astype(str), pdf["study_a"].astype(str), pdf["study_b"].astype(str)
            ):
                if ua_s not in unit_feat_sum:
                    partner_units_needed.add(ua_s)
                    partner_studies.add(sa_s)
                if ub_s not in unit_feat_sum:
                    partner_units_needed.add(ub_s)
                    partner_studies.add(sb_s)
            if partner_studies:
                p_ds = DiskBackedChromaFMDataset.from_assay_dirs(
                    assay_dirs,
                    allowed_studies=partner_studies,
                    max_tokens=max_tokens,
                    min_dqs=min_dqs,
                    deduplicate_compounds=dedup,
                    token_cache_dir=cdir / "_token_shards",
                )
                # Cap at 16 evenly-spaced runs per partner unit (5x fewer runs, >0.999 identical consensus feature vectors!)
                p_by_unit: dict[str, list[int]] = defaultdict(list)
                for idx_p, ent_p in enumerate(p_ds.index_entries):
                    puid = ent_p.unit_id or f"{ent_p.study_id}__{ent_p.assay_id}"
                    if puid in partner_units_needed:
                        p_by_unit[puid].append(idx_p)
                partner_sub_idxs: list[int] = []
                for puid in sorted(p_by_unit):
                    u_idxs = p_by_unit[puid]
                    if len(u_idxs) <= 16:
                        partner_sub_idxs.extend(u_idxs)
                    else:
                        step_pos = np.linspace(0, len(u_idxs) - 1, 16, dtype=int)
                        partner_sub_idxs.extend(u_idxs[int(k)] for k in step_pos)

                if partner_sub_idxs:
                    print(
                        f"[eval 4/4] Encoding {len(partner_sub_idxs)}/{len(p_ds)} representative partner runs "
                        f"across {len(p_by_unit)} units...",
                        flush=True,
                    )
                    p_sub = Subset(p_ds, partner_sub_idxs)
                    p_nw = min(4, max(0, (os.cpu_count() or 2) // 4)) if len(partner_sub_idxs) >= 64 else 0
                    p_loader = DataLoader(
                        p_sub,
                        batch_size=64,
                        shuffle=False,
                        num_workers=p_nw,
                        pin_memory=device.type == "cuda",
                        collate_fn=make_collate_fn(p_ds, mask_ratio=0.0, ms2_embed_dim=cfg.ms2_embed_dim, training=False),
                    )
                    p_cur = 0
                    with torch.no_grad():
                        for pbatch in p_loader:
                            pb = pbatch["mz"].shape[0]
                            p_all_valid = bool(pbatch["token_mask"].all().item())
                            pbdev = {k: v.to(device, non_blocking=True) for k, v in pbatch.items()}
                            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                pout = model(
                                    mz=pbdev["mz"],
                                    kmd=pbdev["kmd"],
                                    relative_rt=pbdev["relative_rt"],
                                    abundance=pbdev["abundance"],
                                    intensity_rank=pbdev.get("intensity_rank"),
                                    dqs=pbdev["dqs"],
                                    eic_patches=pbdev["eic_patches"],
                                    iso_features=pbdev["iso_features"],
                                    token_mask=pbdev["token_mask"],
                                    analyzer_id=pbdev["analyzer_id"],
                                    polarity_id=pbdev["polarity_id"],
                                    chrom_id=pbdev["chrom_id"],
                                    abundance_mask=None,
                                    grl_lambda=0.0,
                                    all_valid=p_all_valid,
                                    compute_ms2=False,
                                )
                            pz_np = pout.feature_embeddings.float().cpu().numpy()
                            for off in range(pb):
                                orig_i = partner_sub_idxs[p_cur + off]
                                ps = p_ds[orig_i]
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

            # Pre-index each unit ONCE (normalized embeddings, sorted m/z, fid lookup) instead of 146k times!
            unit_indexed: dict[str, PreindexedUnit] = {}
            for uid_k, fdict in unit_feat_sum.items():
                if not fdict:
                    continue
                fids_k = sorted(fdict.keys())
                mz_k = np.array([unit_feat_mz[uid_k][f] for f in fids_k], dtype=np.float64)
                emb_k = np.stack([fdict[f] / unit_feat_cnt[uid_k][f] for f in fids_k], axis=0)
                unit_indexed[uid_k] = preindex_unit(mz_k, emb_k, fids_k)

            pair_jobs: list[tuple[str, str, set[tuple[str, str]]]] = []
            for (ua, ub), grp in pdf.groupby(["unit_a", "unit_b"]):
                ua_s, ub_s = str(ua), str(ub)
                if ua_s not in unit_indexed or ub_s not in unit_indexed:
                    continue
                gt = set(zip(grp["feature_a"].astype(str), grp["feature_b"].astype(str)))
                if gt:
                    pair_jobs.append((ua_s, ub_s, gt))

            n_all_pairs = len(pair_jobs)
            if max_align_pairs > 0 and n_all_pairs > max_align_pairs:
                # Deterministic uniform random sample (seed=42) -> unbiased estimator of the full 73k distribution!
                rng_ap = np.random.default_rng(42)
                sel_ap = rng_ap.choice(n_all_pairs, size=max_align_pairs, replace=False)
                pair_jobs = [pair_jobs[int(i)] for i in sorted(sel_ap.tolist())]

            print(
                f"[eval 4/4] Scoring Goal 3 zero-shot alignment across {len(pair_jobs)}/{n_all_pairs} "
                f"study-pairs (sinkhorn={run_sinkhorn})...",
                flush=True,
            )

            n_cpu = max(1, os.cpu_count() or 4)
            n_workers = min(16, n_cpu)
            used_fork = False
            if n_workers >= 2 and len(pair_jobs) >= 64 and "fork" in mp.get_all_start_methods():
                global _FORK_UNIT_CACHE, _FORK_RUN_SINKHORN
                _FORK_UNIT_CACHE = unit_indexed
                _FORK_RUN_SINKHORN = run_sinkhorn
                try:
                    n_chunks = min(len(pair_jobs), n_workers * 8)
                    chunk_sz = max(1, (len(pair_jobs) + n_chunks - 1) // n_chunks)
                    chunks = [pair_jobs[i : i + chunk_sz] for i in range(0, len(pair_jobs), chunk_sz)]
                    ctx = mp.get_context("fork")
                    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
                        for res_chunk in pool.map(_score_align_chunk_fork, chunks):
                            for key_s, ev in res_chunk:
                                align_results[key_s] = ev
                    used_fork = True
                finally:
                    _FORK_UNIT_CACHE = {}

            if not used_fork:
                def _score_pair(job: tuple[str, str, set[tuple[str, str]]]) -> tuple[str, dict[str, float]]:
                    ua_s, ub_s, gt = job
                    ev = evaluate_zero_shot_alignment_preindexed(
                        unit_indexed[ua_s],
                        unit_indexed[ub_s],
                        gt,
                        run_sinkhorn=run_sinkhorn,
                    )
                    return f"{ua_s} <-> {ub_s}", ev

                if n_workers >= 2 and len(pair_jobs) >= 16:
                    with ThreadPoolExecutor(max_workers=n_workers) as pool:
                        for key_s, ev in pool.map(_score_pair, pair_jobs):
                            if ev["n_gt"] > 0:
                                align_results[key_s] = ev
                else:
                    for job in pair_jobs:
                        key_s, ev = _score_pair(job)
                        if ev["n_gt"] > 0:
                            align_results[key_s] = ev
    print(f"[eval 4/4] Done Goal 3 ({len(align_results)} pairs) in {time.perf_counter() - t_stage:.1f}s", flush=True)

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

    xc = embs.astype(np.float64) - np.mean(embs, axis=0, keepdims=True)
    _, sv, _ = np.linalg.svd(xc, full_matrices=False)
    s2 = sv**2
    tot_s2 = float(np.sum(s2))
    erank = 0.0
    if tot_s2 > 1e-12:
        p = s2 / tot_s2
        p_pos = p[p > 1e-12]
        erank = round(float(np.exp(-np.sum(p_pos * np.log(p_pos)))), 2)

    goal1_summary: dict[str, dict[str, float]] = {}
    for k_m in (
        "probe_auroc",
        "finetuned_auroc",
        "raw_ms1_auroc",
        "raw_ms1_qc_rlsc_auroc",
        "raw_ms1_combat_auroc",
        "frozen_fewshot5_auroc",
        "finetuned_fewshot5_auroc",
        "raw_ms1_fewshot5_auroc",
        "raw_ms1_qc_rlsc_fewshot5_auroc",
        "raw_ms1_combat_fewshot5_auroc",
    ):
        vals_m = [float(v[k_m]) for v in pheno_probes.values() if k_m in v and v[k_m] is not None]
        if vals_m:
            goal1_summary[k_m] = {
                "n": float(len(vals_m)),
                "mean": round(float(np.mean(vals_m)), 4),
                "median": round(float(np.median(vals_m)), 4),
            }

    report_out: dict[str, object] = {
        "split": split,
        "n_runs": len(ds),
        "studies": sorted(set(studies)),
        "goal1_within_study_phenotype_probes": pheno_probes,
        "goal1_summary": goal1_summary,
        "goal1_cross_polarity_summary": xpol_transfer_summary,
        "goal1_cross_polarity_zero_shot": xpol_transfer,
        "goal2_batch_invariance": {
            "pooled_qc_cosine": round(float(np.mean(qc_cos)), 4) if qc_cos else None,
            "pooled_qc_median_cosine": round(float(np.median(qc_cos)), 4) if qc_cos else None,
            "pooled_qc_clean_cosine": round(float(np.mean(qc_clean_cos)), 4) if qc_clean_cos else None,
            "pooled_qc_clean_median_cosine": round(float(np.median(qc_clean_cos)), 4) if qc_clean_cos else None,
            "pooled_qc_macro_cosine": round(float(np.mean(qc_assay_means)), 4) if qc_assay_means else None,
            "pooled_qc_macro_median_cosine": round(float(np.mean(qc_assay_medians)), 4) if qc_assay_medians else None,
            "pooled_qc_n_clean_assays": len(qc_assay_means),
            **twin_metrics,
            "study_cosine_silhouette": _study_silhouette_cosine(embs, studies),
            "h_bio_effective_rank": erank,
        },
        "goal3_summary": align_summary,
        "goal3_zero_shot_cross_study_alignment": align_results,
    }
    if client_dir:
        client_save = None
        if save_embeddings_path:
            sp = Path(save_embeddings_path)
            client_save = str(sp.with_name(f"{sp.stem}_client{sp.suffix or '.npz'}"))
        report_out["client_evaluation"] = evaluate_client_dataset(
            model,
            client_dir,
            device=device,
            use_bf16=use_bf16,
            max_tokens=max_tokens,
            min_dqs=min_dqs,
            cache_dir=cdir,
            run_finetune=run_client_finetune,
            ft_epochs=ft_epochs,
            ft_fewshot_trials=max(ft_fewshot_trials, 5),
            save_embeddings_path=client_save,
        )
    return report_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained ChromaFM Phase 2 checkpoint strictly MS1-only.")
    parser.add_argument("--checkpoint", required=True, help="Local path or s3:// URI to chromafm_best.pt.")
    parser.add_argument("--corpus", default=DEFAULT_CORPUS, help="Local corpus dir or s3://.../corpus prefix.")
    parser.add_argument("--cache-dir", default="/tmp/chromafm_train_cache", help="Shared local corpus cache dir.")
    parser.add_argument("--split", default="heldout", choices=["heldout", "val", "test", "train", "all"])
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--min-dqs", type=float, default=0.35)
    parser.add_argument("--no-finetune", action="store_true", help="Skip within-study last-block fine-tuning benchmark.")
    parser.add_argument("--fast", action="store_true", help="Fast ablation eval preset (--no-finetune, top 6k Goal 3 pairs).")
    parser.add_argument("--ft-epochs", type=int, default=15, help="Epochs per CV fold for within-study fine-tuning.")
    parser.add_argument("--ft-fewshot-trials", type=int, default=3, help="Number of 5-shot random draws per unit.")
    parser.add_argument(
        "--max-align-pairs",
        type=int,
        default=6000,
        help="Cap Goal 3 study-pairs to top N richest by GT count (0 = evaluate all study-pairs).",
    )
    parser.add_argument("--no-sinkhorn", action="store_true", help="Skip Sinkhorn OT in Goal 3 (greedy cosine only).")
    parser.add_argument(
        "--save-embeddings",
        default=None,
        help="Optional .npz path to save encoded sample embeddings for reuse in visualize_embeddings.py.",
    )
    parser.add_argument(
        "--client-dir",
        default=None,
        help="Optional extracted client eval dir or s3:// prefix (e.g. CoLaus NEG/POS); printed LAST.",
    )
    parser.add_argument(
        "--no-client-finetune",
        action="store_true",
        help="Skip fine-tuning on --client-dir (by default client fine-tuning runs even under --fast).",
    )
    parser.add_argument(
        "--client-only",
        action="store_true",
        help="Evaluate ONLY --client-dir (skips public held-out corpus evaluation).",
    )
    parser.add_argument("--output-json", default=None, help="Optional path to save evaluation report JSON.")
    args = parser.parse_args()

    run_ft = not (args.no_finetune or args.fast)
    max_ap = 6000 if (args.fast and args.max_align_pairs == 0) else int(args.max_align_pairs)

    report = evaluate_checkpoint(
        args.checkpoint,
        args.corpus,
        split=args.split,
        max_tokens=args.max_tokens,
        min_dqs=args.min_dqs,
        cache_dir=args.cache_dir,
        run_finetune=run_ft,
        ft_epochs=args.ft_epochs,
        ft_fewshot_trials=args.ft_fewshot_trials,
        max_align_pairs=max_ap,
        run_sinkhorn=not args.no_sinkhorn,
        save_embeddings_path=args.save_embeddings,
        client_dir=args.client_dir,
        run_client_finetune=not args.no_client_finetune,
        client_only=args.client_only,
    )
    txt = json.dumps(report, indent=2)
    if args.output_json:
        Path(args.output_json).write_text(txt, encoding="utf-8")

    # Print public headline report FIRST (omitting huge per-study-pair dict), then print Client Evaluation LAST!
    client_block = report.get("client_evaluation")
    public_report = {k: v for k, v in report.items() if k != "client_evaluation"}
    if public_report:
        pairs_dict = public_report.get("goal3_zero_shot_cross_study_alignment", {})
        if isinstance(pairs_dict, dict) and len(pairs_dict) > 20:
            compact = {k: v for k, v in public_report.items() if k != "goal3_zero_shot_cross_study_alignment"}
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
            print(json.dumps(public_report, indent=2), flush=True)

    if client_block is not None:
        print("\n" + "=" * 72, flush=True)
        print("CLIENT EVALUATION (STRICTLY EXTERNAL, MS1-ONLY)", flush=True)
        print("=" * 72, flush=True)
        print(json.dumps(client_block, indent=2), flush=True)


if __name__ == "__main__":
    main()
