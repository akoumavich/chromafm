"""Phase 2 L4 GPU pretraining script for ChromaFM Dual-Level Continuous-Token Set Transformer.

Supports:
  - Direct syncing from S3 corpus (`s3://.../chromafm/corpus`) or local extracted corpus
  - Strict study-level train/val/test splits (never random sample splits)
  - CUDA bf16 FlashAttention (`F.scaled_dot_product_attention`) tailored for NVIDIA L4 (24 GiB VRAM)
  - All 6 self-supervised & weakly-supervised guardrailed objectives
  - Zero-shot held-out study validation (masked abundance R^2, Pooled-QC cosine stability, Twin Recall@1)
  - Checkpoint saving locally & optional upload to S3
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import time
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset

from chromafm.corpus.worker import s3_upload_file
from chromafm.model.architecture import ChromaFMConfig, ChromaFMModel
from chromafm.model.dataset import (
    ChromaFMDataset,
    DiskBackedChromaFMDataset,
    StudyAwareBatchSampler,
    load_alignment_cluster_map,
    make_collate_fn,
    split_studies_strict,
    sync_corpus_for_training,
)
from chromafm.model.losses import ChromaFMMultiTaskLoss, LossWeights
from chromafm.model.tokenizer import SampleFeatureTokens, compute_kendrick_mass_defect
from chromafm.model.twin_eval import evaluate_multi_method_twins

DEFAULT_S3_CORPUS = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/corpus"
DEFAULT_S3_CKPT = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/checkpoints"


def _make_synthetic_dataset(n_studies: int = 6, runs_per_study: int = 12, n_tokens: int = 128, ms2_dim: int = 256) -> ChromaFMDataset:
    """Create a realistic multi-study synthetic dataset for fast L4/CPU end-to-end smoke testing."""
    rng = np.random.default_rng(42)
    samples: list[SampleFeatureTokens] = []
    for s_idx in range(n_studies):
        sid = f"SYNTH_STUDY_{s_idx:02d}"
        base_mz = rng.uniform(100.0, 900.0, size=n_tokens).astype(np.float32)
        base_kmd = compute_kendrick_mass_defect(base_mz)
        base_ms2 = rng.standard_normal((n_tokens, ms2_dim)).astype(np.float32)
        base_ms2 /= np.maximum(np.linalg.norm(base_ms2, axis=1, keepdims=True), 1e-12)
        for pol in (1, 2):
            aid = f"assay_{'pos' if pol == 1 else 'neg'}"
            for r_i in range(runs_per_study // 2):
                role = "pooled_qc" if r_i < 2 else "biological"
                pheno = None if role == "pooled_qc" else ("case" if r_i % 2 == 0 else "control")
                shift = 0.6 if pheno == "case" else -0.6 if pheno == "control" else 0.0
                abund = (rng.standard_normal(n_tokens) * 0.4 + shift * (np.arange(n_tokens) < 16)).astype(np.float32)
                t_grid = np.linspace(-3.0, 3.0, 32, dtype=np.float32)
                eic = np.exp(-0.5 * t_grid[None, :] ** 2).repeat(n_tokens, axis=0)
                samples.append(
                    SampleFeatureTokens(
                        run_id=f"{sid}_{aid}_r{r_i:02d}",
                        study_id=sid,
                        assay_id=aid,
                        unit_id=f"{sid}__{aid}",
                        mz=base_mz + rng.normal(0, 1e-4, size=n_tokens).astype(np.float32),
                        kmd=base_kmd,
                        relative_rt=np.linspace(0.0, 1.0, n_tokens, dtype=np.float32),
                        normalized_abundance=abund,
                        dqs_score=rng.uniform(0.6, 1.0, size=n_tokens).astype(np.float32),
                        eic_patches=eic,
                        isotope_features=rng.uniform(0.0, 1.0, size=(n_tokens, 12)).astype(np.float32),
                        paired_ms2_embeddings=base_ms2,
                        paired_ms2_mask=(np.arange(n_tokens) < n_tokens // 4),
                        modality_ids={"analyzer": 1 + (s_idx % 2), "polarity": pol, "chromatography": 1 + (s_idx % 2)},
                        biospecimen_id=f"BIO_{r_i:02d}" if role == "biological" else None,
                        role=role,
                        phenotype_label=pheno,
                    )
                )
    return ChromaFMDataset(samples)


@torch.no_grad()
def evaluate_heldout_studies(
    model: ChromaFMModel,
    dataset: ChromaFMDataset,
    *,
    device: torch.device,
    use_bf16: bool,
    ms2_embed_dim: int,
    batch_size: int = 16,
) -> dict[str, float]:
    """Evaluate zero-shot generalization on strictly held-out validation/test studies."""
    if len(dataset) == 0:
        return {}

    model.eval()
    # Pass 1: 15%-masked forward strictly for L1 masked abundance R^2 / MAE monitoring.
    # Pass 2: 0%-masked (exact inference mode, abundance_mask=None) for val_qc_cosine, val_twin_r1, and val_erank
    # so validation metrics match eval_phase2.py & visualize_embeddings.py with zero distribution shift!
    loader = DataLoader(
        dataset,
        batch_size=max(batch_size, 64),
        shuffle=False,
        collate_fn=make_collate_fn(
            dataset, mask_ratio=0.15, unmasked_prob=0.0, ms2_embed_dim=ms2_embed_dim, training=True
        ),
        pin_memory=device.type == "cuda",
    )

    preds_all: list[np.ndarray] = []
    targs_all: list[np.ndarray] = []
    embs_all: list[np.ndarray] = []
    meta_studies: list[str] = []
    meta_assays: list[str] = []
    meta_bios: list[str | None] = []
    meta_roles: list[str] = []
    meta_pols: list[int] = []
    meta_mats: list[str] = []

    idx_cursor = 0
    for batch in loader:
        b = batch["mz"].shape[0]
        all_valid = bool(batch["token_mask"].all().item())
        batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out_masked = model(
                mz=batch_dev["mz"],
                kmd=batch_dev["kmd"],
                relative_rt=batch_dev["relative_rt"],
                abundance=batch_dev["abundance"],
                intensity_rank=batch_dev.get("intensity_rank"),
                dqs=batch_dev["dqs"],
                eic_patches=batch_dev["eic_patches"],
                iso_features=batch_dev["iso_features"],
                token_mask=batch_dev["token_mask"],
                analyzer_id=batch_dev["analyzer_id"],
                polarity_id=batch_dev["polarity_id"],
                chrom_id=batch_dev["chrom_id"],
                abundance_mask=batch_dev["abundance_mask"],
                grl_lambda=0.0,
                all_valid=all_valid,
                compute_ms2=False,
            )
            out_unmasked = model(
                mz=batch_dev["mz"],
                kmd=batch_dev["kmd"],
                relative_rt=batch_dev["relative_rt"],
                abundance=batch_dev["abundance"],
                intensity_rank=batch_dev.get("intensity_rank"),
                dqs=batch_dev["dqs"],
                eic_patches=batch_dev["eic_patches"],
                iso_features=batch_dev["iso_features"],
                token_mask=batch_dev["token_mask"],
                analyzer_id=batch_dev["analyzer_id"],
                polarity_id=batch_dev["polarity_id"],
                chrom_id=batch_dev["chrom_id"],
                abundance_mask=None,
                grl_lambda=0.0,
                all_valid=all_valid,
                compute_ms2=False,
            )
        active = (batch_dev["abundance_mask"] & batch_dev["token_mask"]).cpu().numpy()
        if np.any(active):
            preds_all.append(out_masked.pred_abundance.float().cpu().numpy()[active])
            targs_all.append(batch["abundance"].numpy()[active])
        embs_all.append(out_unmasked.sample_embedding.float().cpu().numpy())
        meta_pols.extend(int(x) for x in batch["polarity_id"].tolist())
        for offset in range(b):
            s = dataset.index_entries[idx_cursor + offset]
            meta_studies.append(s.study_id)
            meta_assays.append(s.assay_id)
            meta_bios.append(s.biospecimen_id)
            meta_roles.append(s.role)
            meta_mats.append(s.matrix_id)
        idx_cursor += b

    metrics: dict[str, float] = {}
    if preds_all:
        y_pred = np.concatenate(preds_all)
        y_true = np.concatenate(targs_all)
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        metrics["val_masked_r2"] = round(1.0 - ss_res / max(ss_tot, 1e-12), 4)
        metrics["val_masked_mae"] = round(float(np.mean(np.abs(y_true - y_pred))), 4)

    embs = np.concatenate(embs_all, axis=0)
    # 1. Held-out Pooled-QC pairwise cosine stability (raw + mean-centered, strictly within same study & assay/matrix)
    qc_cos: list[float] = []
    qc_cos_c: list[float] = []
    embs_c = embs
    if len(embs) >= 4:
        e_shift = embs.astype(np.float64) - np.mean(embs.astype(np.float64), axis=0, keepdims=True)
        e_norm = np.linalg.norm(e_shift, axis=1, keepdims=True)
        embs_c = (e_shift / np.clip(e_norm, 1e-12, None)).astype(np.float32)
    for uid_pair in sorted(set(zip(meta_studies, meta_assays, strict=True))):
        q_idx = [
            i
            for i in range(len(embs))
            if (meta_studies[i], meta_assays[i]) == uid_pair and meta_roles[i] == "pooled_qc"
        ]
        if len(q_idx) >= 2:
            sub = embs[q_idx]
            cmat = sub @ sub.T
            triu = cmat[np.triu_indices(len(q_idx), k=1)]
            qc_cos.extend(triu.tolist())
            sub_c = embs_c[q_idx]
            cmat_c = sub_c @ sub_c.T
            qc_cos_c.extend(cmat_c[np.triu_indices(len(q_idx), k=1)].tolist())
    if qc_cos:
        metrics["val_qc_cosine"] = round(float(np.mean(qc_cos)), 4)
        metrics["val_c_qc_cos"] = round(float(np.mean(qc_cos_c)), 4)

    # 2. Held-out SAME-MATRIX Technical-Twin Retrieval Recall@1 (excludes cross-tissue & trivial 1-bio studies)
    twin_res = evaluate_multi_method_twins(
        embs, meta_studies, meta_assays, meta_bios, meta_pols, meta_mats
    )
    sm_n = int(twin_res.get("same_matrix_twin_n") or 0)
    if sm_n > 0 and twin_res.get("same_matrix_twin_r1") is not None:
        metrics["val_twin_r1"] = float(twin_res["same_matrix_twin_r1"])  # type: ignore[arg-type]
        metrics["val_twin_n"] = float(sm_n)

    # 3. 3-number live geometry health trio:
    #    - val_erank: effective rank (catches dimensional collapse)
    #    - val_mean_cos = ||mean(u)||^2 (catches off-center cone shift)
    #    - val_abs_cos = E[|cos(u_i, u_j)|] (catches bipolar +/-e_0 collapse even when val_mean_cos == 0!)
    if len(embs) >= 4:
        e64 = embs.astype(np.float64)
        mean_u = np.mean(e64, axis=0)
        metrics["val_mean_cos"] = round(float(np.dot(mean_u, mean_u)), 4)
        rng_g = np.random.default_rng(42)
        n_e = len(e64)
        n_p = min(20_000, n_e * (n_e - 1))
        ia = rng_g.integers(0, n_e, size=n_p)
        ib = rng_g.integers(0, n_e, size=n_p)
        neq = ia != ib
        if np.any(neq):
            metrics["val_abs_cos"] = round(float(np.mean(np.abs(np.sum(e64[ia[neq]] * e64[ib[neq]], axis=1)))), 4)
        xc = e64 - mean_u[None, :]
        _, sv, _ = np.linalg.svd(xc, full_matrices=False)
        s2 = sv**2
        tot_s2 = float(np.sum(s2))
        if tot_s2 > 1e-12:
            p = s2 / tot_s2
            p_pos = p[p > 1e-12]
            metrics["val_erank"] = round(float(np.exp(-np.sum(p_pos * np.log(p_pos)))), 1)

    return metrics


@torch.no_grad()
def fit_post_training_eval_center(
    model: ChromaFMModel,
    train_dataset: ChromaFMDataset,
    *,
    device: torch.device,
    use_bf16: bool,
    ms2_embed_dim: int,
    max_runs: int = 8192,
    batch_size: int = 64,
) -> float:
    """Compute frozen training-corpus mean `mu_train = E_train[h_bio]` once post-training.

    Eliminates off-center hyperspherical cone bias (`Diff Study = 0.75 -> ~0.002`) at inference
    with zero training instability, zero rank drop, and zero test-split leakage.
    """
    n_tot = len(train_dataset)
    if n_tot < 4:
        return 0.0
    model.eval()
    model.use_eval_center.fill_(False)
    if n_tot > max_runs:
        idxs = np.linspace(0, n_tot - 1, max_runs, dtype=int).tolist()
        ds_sub: torch.utils.data.Dataset[SampleFeatureTokens] = Subset(train_dataset, idxs)
    else:
        ds_sub = train_dataset

    loader = DataLoader(
        ds_sub,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(train_dataset, mask_ratio=0.0, ms2_embed_dim=ms2_embed_dim, training=False),
        pin_memory=device.type == "cuda",
    )
    emb_sum: torch.Tensor | None = None
    n_seen = 0
    for batch in loader:
        b = int(batch["mz"].shape[0])
        all_valid = bool(batch["token_mask"].all().item())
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
        h_f = out.sample_embedding.float().sum(dim=0, keepdim=True)
        emb_sum = h_f if emb_sum is None else emb_sum + h_f
        n_seen += b
    if emb_sum is None or n_seen == 0:
        return 0.0
    mu_train = emb_sum / float(n_seen)
    model.set_eval_center(mu_train)
    return float(mu_train.norm().item())


def _disjoint_half_len(m: int) -> int:
    """Compute largest 8-aligned half length `m_half` so (m_half + 2) % 8 == 0 and 2 * m_half <= m."""
    half = m // 2
    if half <= 6:
        return max(1, half)
    # Round down so (m_half + 2) is divisible by 8 (e.g. 1022 -> 510 -> seq_len 512!)
    return max(6, ((half + 2) // 8) * 8 - 2)


def _gather_disjoint_views(
    batch_dev: dict[str, torch.Tensor],
    *,
    all_valid_parent: bool,
) -> tuple[dict[str, torch.Tensor], bool]:
    """Split each run's valid compounds into 2 completely disjoint halves stacked into a (2B, m_half) batch."""
    mz = batch_dev["mz"]
    tmask = batch_dev["token_mask"]
    b, m = mz.shape
    m_half = _disjoint_half_len(m)

    # Put valid tokens first in random per-sample order, padded tokens last -> alternating even/odd split!
    rand_key = torch.rand((b, m), device=mz.device, dtype=torch.float32) + (~tmask).float() * 2.0
    perm = torch.argsort(rand_key, dim=1)
    idx_a = perm[:, 0 : 2 * m_half : 2]  # (B, m_half)
    idx_b = perm[:, 1 : 2 * m_half : 2]  # (B, m_half)
    idx_2b = torch.cat([idx_a, idx_b], dim=0)  # (2B, m_half)

    def _g2(t: torch.Tensor) -> torch.Tensor:
        t2 = torch.cat([t, t], dim=0)
        return torch.gather(t2, 1, idx_2b)

    def _g3(t: torch.Tensor) -> torch.Tensor:
        t2 = torch.cat([t, t], dim=0)
        return torch.gather(t2, 1, idx_2b.unsqueeze(-1).expand(-1, -1, t.shape[-1]))

    view_batch = {
        "mz": _g2(mz),
        "kmd": _g2(batch_dev["kmd"]),
        "relative_rt": _g2(batch_dev["relative_rt"]),
        "abundance": _g2(batch_dev["abundance"]),
        "intensity_rank": _g2(batch_dev["intensity_rank"]) if "intensity_rank" in batch_dev else _g2(batch_dev["abundance"]).new_full((2 * b, m_half), 0.5),
        "dqs": _g2(batch_dev["dqs"]),
        "eic_patches": _g3(batch_dev["eic_patches"]),
        "iso_features": _g3(batch_dev["iso_features"]),
        "token_mask": _g2(tmask),
        "analyzer_id": torch.cat([batch_dev["analyzer_id"], batch_dev["analyzer_id"]], dim=0),
        "polarity_id": torch.cat([batch_dev["polarity_id"], batch_dev["polarity_id"]], dim=0),
        "chrom_id": torch.cat([batch_dev["chrom_id"], batch_dev["chrom_id"]], dim=0),
    }
    return view_batch, all_valid_parent


def _dion_crop_len(m: int) -> int:
    """Compute 8-aligned dIon chemical-crop length (~38% of m; e.g. 1022 -> 382 -> seq_len 384)."""
    target = max(6, int(round(m * 0.375)))
    if target <= 6:
        return max(1, min(m, target))
    c = ((target + 2) // 8) * 8 - 2
    return max(6, min(m, c))


def _gather_dion_views(
    batch_dev: dict[str, torch.Tensor],
    *,
    all_valid_parent: bool,
    abund_jitter_std: float = 0.15,
    chimeric_swap_prob: float = 0.10,
) -> tuple[dict[str, torch.Tensor], bool]:
    """Build two metabolomics-native chemical student crops stacked into `(2B, m_crop)`:

    - View A (Modality-Withheld Partial Crop): 50% random subset + 50% contiguous RT/m/z chemical
      band with `[MODALITY]` zeroed out (prevents modality shortcuts, inspired by dIon's
      precursor-withheld partial spectrum).
    - View B (Correlated LC-MS Batch-Drift + LOD + Chimeric Crop): 50% uniform / 50% LOD
      sensitivity-biased subset with correlated smooth RT/m/z transmission drift, mild response
      gain warp, residual peak jitter, and 10% chimeric background-ion swaps — directly teaching
      universal batch-drift invariance across all runs against the clean EMA teacher.
    """
    mz = batch_dev["mz"]
    rt = batch_dev["relative_rt"]
    tmask = batch_dev["token_mask"]
    dev = mz.device
    b, m = mz.shape
    m_crop = _dion_crop_len(m)
    irank_src = batch_dev.get("intensity_rank")
    if irank_src is None:
        irank_src = mz.new_full(mz.shape, 0.5)

    # View A indices: even rows = random subset, odd rows = contiguous RT or m/z band
    rand_a = torch.rand((b, m), device=dev, dtype=torch.float32) + (~tmask).float() * 2.0
    idx_rand_a = torch.argsort(rand_a, dim=1)[:, :m_crop]

    use_rt_band = (torch.rand((b, 1), device=dev) < 0.5).expand(b, m)
    band_key = torch.where(use_rt_band, rt.float(), mz.float() / 1000.0)
    band_key = band_key + (~tmask).float() * 1e6
    sorted_band = torch.argsort(band_key, dim=1)
    n_valid = tmask.long().sum(dim=1).clamp(min=1)
    max_start = (n_valid - m_crop).clamp(min=0)
    starts = (torch.rand(b, device=dev) * (max_start.float() + 1.0)).long().clamp(max=max(0, m - m_crop))
    offsets = starts.unsqueeze(1) + torch.arange(m_crop, device=dev).unsqueeze(0)
    idx_band_a = torch.gather(sorted_band, 1, offsets.clamp(max=m - 1))

    odd_rows = (torch.arange(b, device=dev) % 2 == 1).unsqueeze(1)
    idx_a = torch.where(odd_rows, idx_band_a, idx_rand_a)

    # View B indices: 50% uniform random subset + 50% LOD sensitivity-biased subset (drops near-LOD ions)
    use_lod_drop = (torch.rand((b, 1), device=dev) < 0.5).float()
    rand_b = (
        torch.rand((b, m), device=dev, dtype=torch.float32)
        - use_lod_drop * 0.35 * irank_src.float()
        + (~tmask).float() * 4.0
    )
    idx_b = torch.argsort(rand_b, dim=1)[:, :m_crop]

    def _g2(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return torch.gather(t, 1, idx)

    def _g3(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return torch.gather(t, 1, idx.unsqueeze(-1).expand(-1, -1, t.shape[-1]))

    # Gather View A (clean partial subset, modality withheld -> 0)
    mz_a, kmd_a, rt_a = _g2(mz, idx_a), _g2(batch_dev["kmd"], idx_a), _g2(rt, idx_a)
    ab_a, ir_a, dqs_a, tm_a = (
        _g2(batch_dev["abundance"], idx_a),
        _g2(irank_src, idx_a),
        _g2(batch_dev["dqs"], idx_a),
        _g2(tmask, idx_a),
    )
    eic_a, iso_a = _g3(batch_dev["eic_patches"], idx_a), _g3(batch_dev["iso_features"], idx_a)

    # Gather View B (correlated batch-drift + LOD + 10% chimeric background-ion swaps)
    mz_b, kmd_b, rt_b = _g2(mz, idx_b), _g2(batch_dev["kmd"], idx_b), _g2(rt, idx_b)
    ab_b, ir_b, dqs_b, tm_b = (
        _g2(batch_dev["abundance"], idx_b),
        _g2(irank_src, idx_b),
        _g2(batch_dev["dqs"], idx_b),
        _g2(tmask, idx_b),
    )
    eic_b, iso_b = _g3(batch_dev["eic_patches"], idx_b), _g3(batch_dev["iso_features"], idx_b)

    if b >= 2 and chimeric_swap_prob > 0.0:
        donor_tm = torch.roll(tm_b, shifts=1, dims=0)
        swap = (torch.rand((b, m_crop), device=dev) < chimeric_swap_prob) & tm_b & donor_tm
        swap3 = swap.unsqueeze(-1)
        mz_b = torch.where(swap, torch.roll(mz_b, 1, dims=0), mz_b)
        kmd_b = torch.where(swap, torch.roll(kmd_b, 1, dims=0), kmd_b)
        rt_b = torch.where(swap, torch.roll(rt_b, 1, dims=0), rt_b)
        ab_b = torch.where(swap, torch.roll(ab_b, 1, dims=0), ab_b)
        ir_b = torch.where(swap, torch.roll(ir_b, 1, dims=0), ir_b)
        dqs_b = torch.where(swap, torch.roll(dqs_b, 1, dims=0), dqs_b)
        eic_b = torch.where(swap3, torch.roll(eic_b, 1, dims=0), eic_b)
        iso_b = torch.where(swap3, torch.roll(iso_b, 1, dims=0), iso_b)

    if abund_jitter_std > 0.0:
        # Physically realistic correlated LC-MS batch drift: smooth RT slope + matrix-suppression wave
        # + log-m/z ion-optics transmission tilt + mild response gain + residual per-peak integration noise.
        ab_f = ab_b.float()
        rt_f = rt_b.float()
        mz_norm = (torch.log(mz_b.float().clamp(min=50.0)) - 5.7) / 0.7
        tm_f = tm_b.float()
        slope_rt = torch.randn((b, 1), device=dev) * 0.25
        wave_amp = torch.randn((b, 1), device=dev) * 0.18
        wave_phi = torch.rand((b, 1), device=dev) * (2.0 * math.pi)
        slope_mz = torch.randn((b, 1), device=dev) * 0.20
        gain = torch.exp((torch.randn((b, 1), device=dev) * 0.12).clamp(-0.35, 0.35))
        drift = (
            slope_rt * (rt_f - 0.5)
            + wave_amp * torch.sin(2.0 * math.pi * rt_f + wave_phi)
            + slope_mz * mz_norm.clamp(-2.5, 2.5)
        )
        ab_w = gain * ab_f + drift + torch.randn_like(ab_f) * abund_jitter_std
        # Re-standardize drifted abundances within each run (matching real per-sample MS1 normalization)
        cnt = tm_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        mu = (ab_w * tm_f).sum(dim=1, keepdim=True) / cnt
        var = (((ab_w - mu) * tm_f) ** 2).sum(dim=1, keepdim=True) / cnt
        std = torch.sqrt(var + 1e-4)
        ab_b = (((ab_w - mu) / std).clamp(-5.0, 5.0) * tm_f).to(dtype=ab_b.dtype)
        ir_b = (
            (ir_b.float() + (0.06 * drift + torch.randn_like(ab_f) * 0.03) * tm_f).clamp(0.0, 1.0)
        ).to(dtype=ir_b.dtype)

    zeros_b = torch.zeros_like(batch_dev["analyzer_id"])
    tm_2b = torch.cat([tm_a, tm_b], dim=0)
    v_all_valid = True if all_valid_parent else bool(tm_2b.all().item())
    view_batch = {
        "mz": torch.cat([mz_a, mz_b], dim=0),
        "kmd": torch.cat([kmd_a, kmd_b], dim=0),
        "relative_rt": torch.cat([rt_a, rt_b], dim=0),
        "abundance": torch.cat([ab_a, ab_b], dim=0),
        "intensity_rank": torch.cat([ir_a, ir_b], dim=0),
        "dqs": torch.cat([dqs_a, dqs_b], dim=0),
        "eic_patches": torch.cat([eic_a, eic_b], dim=0),
        "iso_features": torch.cat([iso_a, iso_b], dim=0),
        "token_mask": tm_2b,
        # View A: modality withheld (0 = unknown); View B: original modality preserved
        "analyzer_id": torch.cat([zeros_b, batch_dev["analyzer_id"]], dim=0),
        "polarity_id": torch.cat([zeros_b, batch_dev["polarity_id"]], dim=0),
        "chrom_id": torch.cat([zeros_b, batch_dev["chrom_id"]], dim=0),
    }
    return view_batch, v_all_valid


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain ChromaFM Phase 2 Foundation Model on L4 GPU or CPU.")
    parser.add_argument("--corpus", default=DEFAULT_S3_CORPUS, help="Local corpus dir or s3://.../corpus prefix.")
    parser.add_argument("--cache-dir", default="/tmp/chromafm_train_cache", help="Local cache for synced S3 corpus files.")
    parser.add_argument("--output-dir", default="/tmp/chromafm_phase2_run", help="Local checkpoint & log directory.")
    parser.add_argument("--s3-checkpoint-prefix", default=None, help=f"Optional S3 prefix (e.g. {DEFAULT_S3_CKPT}/run1).")
    parser.add_argument("--preset", default="small", choices=["tiny", "small", "base", "large"])
    parser.add_argument(
        "--backbone",
        default="sab",
        choices=["sab", "hybrid_isab"],
        help="Set Transformer backbone: 'sab' (full O(M^2) self-attention) or 'hybrid_isab' (linear O(K*M) induced set attention).",
    )
    parser.add_argument(
        "--n-inducing",
        type=int,
        default=64,
        help="Number of learned chemical-pathway inducing points K when --backbone=hybrid_isab.",
    )
    parser.add_argument(
        "--isab-final-sab-layers",
        type=int,
        default=1,
        help="Number of trailing full-SAB layers after ISAB stages when --backbone=hybrid_isab (0=pure ISAB, 1 or 2=hybrid).",
    )
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max compound/feature tokens stored in shards.")
    parser.add_argument(
        "--train-max-tokens",
        type=int,
        default=0,
        help="Optional fast progressive-resolution token cap during training (e.g. 510) reusing cached max-tokens shards (0=same as --max-tokens).",
    )
    parser.add_argument(
        "--init-from",
        default=None,
        help="Optional local or s3:// checkpoint path to initialize model weights (e.g. for 510->1022 progressive polish).",
    )
    parser.add_argument("--min-dqs", type=float, default=0.35, help="Minimum DQS filter to drop Orbitrap/TOF grass.")
    parser.add_argument("--no-dedup-compounds", action="store_true", help="Disable compound-level group_id deduplication (keep raw ions).")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--studies-per-batch", type=int, default=2)
    parser.add_argument("--samples-per-study", type=int, default=8)
    parser.add_argument("--batches-per-epoch", type=int, default=0, help="0 = auto from dataset size.")
    parser.add_argument("--grad-accum-steps", type=int, default=1, help="Gradient accumulation micro-steps per optimizer step.")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--mask-ratio", type=float, default=0.15)
    parser.add_argument("--mvc-weight", type=float, default=0.0, help="Optional scGPT-style MVC sample-bottleneck loss weight (0.0 = disabled).")
    parser.add_argument("--grl-max", type=float, default=0.0, help="Max GRL study-adversary lambda (0.0 = disabled in v4 5-pillar design).")
    parser.add_argument("--n-pool-queries", type=int, default=8, help="Number of learned multi-pathway sample pooling queries.")
    parser.add_argument(
        "--l7-mode",
        default="dino",
        choices=["dino", "jepa", "infonce", "off"],
        help="Self-supervised chemical-crop L7 mode: 'dino', 'jepa' (I-JEPA/BYOL continuous EMA + cross-tech teacher), 'infonce', or 'off'.",
    )
    parser.add_argument("--l7-every", type=int, default=2, help="Run L7 chemical-crop pass every N steps (0=disable).")
    parser.add_argument(
        "--coral-weight",
        type=float,
        default=1.0,
        help="Weight for L5c within-study same-matrix cross-assay CORAL centroid alignment.",
    )
    parser.add_argument(
        "--sigreg-weight",
        type=float,
        default=0.0,
        help="Optional LeJEPA SIGReg isotropic Gaussianity weight on pre-L2 sample_repr (0.0 = disabled, uses QC/twin-aware VICReg+KoLeo).",
    )
    parser.add_argument(
        "--dino-prototypes",
        type=int,
        default=128,
        help="Number of DINOv2/dIon Sinkhorn-Knopp prototypes when --l7-mode=dino.",
    )
    parser.add_argument(
        "--dino-queue-size",
        type=int,
        default=2048,
        help="SwAV/DINOv2 detached FIFO teacher-logit queue size for Sinkhorn-Knopp (0=disable).",
    )
    parser.add_argument("--no-disjoint-views", action="store_true", help="Disable L7 chemical-crop self-supervision (alias for --l7-mode off).")
    parser.add_argument("--eval-every", type=int, default=2, help="Run held-out validation every N epochs (always runs on epoch 1 & last).")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes (with persistent LRU cache).")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile kernel fusion on CUDA.")
    parser.add_argument("--run-final-eval", action="store_true", help="Run full eval_phase2.py on best checkpoint at end & upload JSON to S3.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic-smoke", action="store_true", help="Run fast synthetic multi-study smoke test.")
    args = parser.parse_args()

    # Initialize PyTorch DDP automatically when launched under `torchrun` (WORLD_SIZE > 1).
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    is_main = rank == 0

    if is_ddp:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            try:
                dist.init_process_group(backend="nccl", timeout=timedelta(minutes=45), device_id=device)
            except TypeError:
                dist.init_process_group(backend="nccl", timeout=timedelta(minutes=45))
        else:
            device = torch.device("cpu")
            dist.init_process_group(backend="gloo", timeout=timedelta(minutes=45))
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Identical model-init seed across all DDP ranks so student & EMA teacher start bit-identical!
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    grad_accum = max(1, int(args.grad_accum_steps))
    nw = max(0, args.num_workers) if not args.synthetic_smoke else 0
    # Bound per-worker LRU cache by host RAM so multi-worker DataLoaders never hit container OOM.
    total_ram_gb = 32.0
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_sz > 0:
            total_ram_gb = (pages * page_sz) / (1024.0**3)
    except (AttributeError, ValueError, OSError):
        pass
    per_rank_ram = total_ram_gb / float(max(1, world_size))
    # v4 assay-bank shards average ~3-5 MB each, so caching 800-1500 shards/worker on >=64 GB RAM eliminates EFS reads!
    if per_rank_ram >= 64.0:
        max_cached = max(300, min(2400, int(3200 // max(1, nw))))
    elif per_rank_ram >= 32.0:
        max_cached = max(120, min(600, int(900 // max(1, nw))))
    else:
        max_cached = max(48, int(200 // max(1, nw)))

    if is_main:
        eff_bs = args.studies_per_batch * args.samples_per_study * world_size * grad_accum
        print(
            f"Device: {device} | world_size={world_size} | bf16={use_bf16} | preset={args.preset} | "
            f"compile={args.compile} | grad_accum={grad_accum} | eff_batch={eff_bs} | "
            f"ram_gb={total_ram_gb:.0f} | lru_cap={max_cached}",
            flush=True,
        )

    if args.synthetic_smoke:
        full_ds = _make_synthetic_dataset()
        splits = split_studies_strict([s.study_id for s in full_ds.samples], seed=args.seed)
        train_ds = ChromaFMDataset([s for s in full_ds.samples if s.study_id in splits["train"]])
        val_ds = ChromaFMDataset([s for s in full_ds.samples if s.study_id in splits["val"]])
        align_cluster_map: dict[tuple[str, str], int] = {}
    else:
        dedup = not args.no_dedup_compounds
        t_shards = Path(args.cache_dir) / "_token_shards"

        # Rank 0 exclusively streams S3 manifests, builds token shards, and downloads alignment pairs
        # before the barrier so ranks 1..N-1 read cached `.meta.json` sidecars in <0.3s with zero races!
        if is_main:
            assay_dirs = sync_corpus_for_training(args.corpus, cache_dir=args.cache_dir)
            if not assay_dirs:
                raise RuntimeError(f"No extracted study-assays found under {args.corpus}")
            all_study_ids = [d.name.split("__", 1)[0] for d in assay_dirs]
            splits = split_studies_strict(all_study_ids, seed=args.seed)
            print(
                f"Strict study-level split: train={len(splits['train'])} studies, "
                f"val={len(splits['val'])} studies, test={len(splits['test'])} studies",
                flush=True,
            )
            train_ds = DiskBackedChromaFMDataset.from_assay_dirs(
                assay_dirs,
                allowed_studies=splits["train"],
                max_tokens=args.max_tokens,
                min_dqs=args.min_dqs,
                deduplicate_compounds=dedup,
                token_cache_dir=t_shards,
                max_cached_assays=max_cached,
            )
            val_ds = DiskBackedChromaFMDataset.from_assay_dirs(
                assay_dirs,
                allowed_studies=splits["val"],
                max_tokens=args.max_tokens,
                min_dqs=args.min_dqs,
                deduplicate_compounds=dedup,
                token_cache_dir=t_shards,
                max_cached_assays=max_cached,
            )
            align_cluster_map = load_alignment_cluster_map(
                args.corpus, allowed_studies=splits["train"], cache_dir=args.cache_dir
            )
        if is_ddp:
            dist.barrier()
        if not is_main:
            assay_dirs = sync_corpus_for_training(str(args.cache_dir), cache_dir=args.cache_dir)
            all_study_ids = [d.name.split("__", 1)[0] for d in assay_dirs]
            splits = split_studies_strict(all_study_ids, seed=args.seed)
            train_ds = DiskBackedChromaFMDataset.from_assay_dirs(
                assay_dirs,
                allowed_studies=splits["train"],
                max_tokens=args.max_tokens,
                min_dqs=args.min_dqs,
                deduplicate_compounds=dedup,
                token_cache_dir=t_shards,
                max_cached_assays=max_cached,
            )
            val_ds = DiskBackedChromaFMDataset.from_assay_dirs(
                assay_dirs,
                allowed_studies=splits["val"],
                max_tokens=args.max_tokens,
                min_dqs=args.min_dqs,
                deduplicate_compounds=dedup,
                token_cache_dir=t_shards,
                max_cached_assays=max_cached,
            )
            align_cluster_map = load_alignment_cluster_map(
                str(args.cache_dir), allowed_studies=splits["train"], cache_dir=args.cache_dir
            )

    if is_main:
        print(
            f"Loaded train={len(train_ds)} runs ({len(train_ds.study_to_int)} studies, "
            f"{len(align_cluster_map)} L3 aligned feature nodes) | "
            f"val={len(val_ds)} runs ({len(val_ds.study_to_int)} studies)",
            flush=True,
        )
    if len(train_ds) < 2:
        raise RuntimeError("Need at least 2 training runs to run Phase 2 pretraining.")

    ms2_dim = train_ds.ms2_embed_dim
    iso_dim = train_ds.iso_feature_dim
    cfg = ChromaFMConfig.preset(
        args.preset,
        ms2_embed_dim=ms2_dim,
        n_studies_adv=max(64, len(train_ds.study_to_int) + 16),
        iso_dim=iso_dim,
    )
    l7_mode = "off" if (args.no_disjoint_views or args.l7_every <= 0) else str(args.l7_mode)
    cfg.n_pool_queries = max(1, int(args.n_pool_queries))
    cfg.dino_prototypes = max(16, int(args.dino_prototypes)) if l7_mode == "dino" else 0
    cfg.use_jepa_predictor = l7_mode == "jepa"
    cfg.backbone_type = str(args.backbone)
    cfg.n_inducing = max(8, int(args.n_inducing))
    cfg.isab_final_sab_layers = max(0, int(args.isab_final_sab_layers)) if cfg.backbone_type == "hybrid_isab" else 0
    cfg.isab_final_sab = cfg.isab_final_sab_layers > 0
    cfg.use_mvc_decoder = float(args.mvc_weight) > 0.0
    raw_model = ChromaFMModel(cfg).to(device)
    if args.init_from:
        init_src = Path(args.cache_dir) / "_init_from.pt" if str(args.init_from).startswith("s3://") else Path(args.init_from)
        if str(args.init_from).startswith("s3://") and is_main:
            from chromafm.corpus.worker import s3_download_file

            init_src.parent.mkdir(parents=True, exist_ok=True)
            s3_download_file(str(args.init_from), init_src)
        if is_ddp:
            dist.barrier()
        init_ckpt = torch.load(init_src, map_location="cpu", weights_only=False)
        missing, unexpected = raw_model.load_state_dict(init_ckpt["model_state_dict"], strict=False)
        if is_main:
            print(
                f"Initialized weights from {args.init_from} (missing={len(missing)}, unexpected={len(unexpected)})",
                flush=True,
            )

    n_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    if is_main:
        bb_desc = (
            f"{cfg.backbone_type}(K={cfg.n_inducing},stages={len(raw_model.isab_stages)}+sab={len(raw_model.blocks)})"
            if cfg.backbone_type == "hybrid_isab"
            else cfg.backbone_type
        )
        print(
            f"ChromaFMModel ({args.preset}, {bb_desc}): {n_params / 1e6:.2f}M trainable parameters | "
            f"ms2_dim={ms2_dim} | iso_dim={iso_dim} | pool_queries={cfg.n_pool_queries} | "
            f"l7_mode={l7_mode} | dino_K={cfg.dino_prototypes} | dino_Q={args.dino_queue_size}",
            flush=True,
        )
    train_m = int(args.train_max_tokens) if int(args.train_max_tokens) > 0 else int(args.max_tokens)
    rem = (train_m + 2) % 8
    padded_m = train_m if rem == 0 else train_m + (8 - rem)

    if args.compile and device.type == "cuda":
        if "CPATH" not in os.environ:
            for cand_inc in (
                "/usr/local/cuda/include",
                "/opt/conda/lib/python3.13/site-packages/tensorflow/include/third_party/gpus/cuda/include",
                "/opt/conda/lib/python3.12/site-packages/tensorflow/include/third_party/gpus/cuda/include",
                "/opt/conda/lib/python3.11/site-packages/tensorflow/include/third_party/gpus/cuda/include",
            ):
                if Path(cand_inc, "cuda.h").exists():
                    os.environ["CPATH"] = cand_inc
                    break

        def _compile_static_bb(mod: ChromaFMModel):
            def _call(*bb_args):
                return mod.encode_backbone(*bb_args)

            return torch.compile(_call, dynamic=False)

        compile_lens = {padded_m}
        if l7_mode in ("dino", "jepa") and padded_m >= 16:
            compile_lens.add(_dion_crop_len(padded_m))
        elif l7_mode == "infonce" and padded_m >= 16:
            compile_lens.add(_disjoint_half_len(padded_m))
        raw_model._compiled_backbones = {m_len: _compile_static_bb(raw_model) for m_len in sorted(compile_lens)}  # type: ignore[attr-defined]

    model: torch.nn.Module = (
        DDP(
            raw_model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            find_unused_parameters=True,
        )
        if is_ddp
        else raw_model
    )

    # IMPORTANT: clone EMA teacher AFTER DDP broadcasts rank-0 weights so all ranks share the exact same
    # teacher prototype space from step 0 (before switching to per-rank RNG seeds for data/augmentations).
    teacher_model: ChromaFMModel | None = None
    teacher_params: list[torch.Tensor] = []
    student_params: list[torch.Tensor] = []
    if l7_mode in ("dino", "jepa"):
        teacher_model = ChromaFMModel(cfg).to(device)
        teacher_model.load_state_dict(raw_model.state_dict())
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
            if is_ddp:
                dist.broadcast(p.data, src=0)
        teacher_params = list(teacher_model.parameters())
        student_params = list(raw_model.parameters())

    # Switch to distinct per-rank RNG seeds now that model & teacher weights are bit-identical across ranks.
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    # Keep effective per-step L7 weight constant regardless of --l7-every (dino: 0.40/step, jepa: 0.80/step)
    if l7_mode == "jepa":
        eff_l7_weight = min(2.0, 0.80 * float(max(1, args.l7_every)))
    elif l7_mode != "off":
        eff_l7_weight = min(1.20, 0.40 * float(max(1, args.l7_every)))
    else:
        eff_l7_weight = 0.0
    eff_sigreg = max(0.0, float(args.sigreg_weight))
    eff_l3_anchors = 1024 if train_m >= 1500 else 512
    loss_weights = LossWeights(
        mvc_abundance=max(0.0, float(args.mvc_weight)),
        study_adversary=0.12 if args.grl_max > 0.0 else 0.0,
        method_coral=max(0.0, float(args.coral_weight)),
        disjoint_view=eff_l7_weight,
        sigreg=eff_sigreg,
        l3_max_anchors=eff_l3_anchors,
    )
    if is_main and l7_mode == "jepa":
        print(
            f"  [jepa] eff_l7_weight={eff_l7_weight:.2f} | sigreg={eff_sigreg:.2f} | "
            f"coral={loss_weights.method_coral:.2f} | l3_anchors={eff_l3_anchors}",
            flush=True,
        )
    criterion = ChromaFMMultiTaskLoss(loss_weights, dino_queue_size=max(0, int(args.dino_queue_size)))
    adam_kwargs: dict[str, object] = {"lr": args.lr, "weight_decay": args.weight_decay, "betas": (0.9, 0.95)}
    if device.type == "cuda":
        adam_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(model.parameters(), **adam_kwargs)

    # Distinct per-rank seed offset ensures all DDP GPUs draw independent study batches every step.
    # Keep full_token_threshold=0 so short & full studies mix freely in every batch (prevents length-axis shortcuts!).
    sampler = StudyAwareBatchSampler(
        train_ds,
        studies_per_batch=args.studies_per_batch,
        samples_per_study=args.samples_per_study,
        batches_per_epoch=args.batches_per_epoch if args.batches_per_epoch > 0 else None,
        seed=args.seed + rank * 10007,
        full_token_threshold=0,
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        collate_fn=make_collate_fn(
            train_ds,
            mask_ratio=args.mask_ratio,
            ms2_embed_dim=ms2_dim,
            alignment_cluster_map=align_cluster_map,
            training=True,
            fixed_max_m=train_m if args.compile else None,
            truncate_m=train_m if train_m < args.max_tokens else None,
        ),
        num_workers=nw,
        pin_memory=device.type == "cuda",
        persistent_workers=nw > 0,
    )

    n_micro_per_ep = len(train_loader)
    opt_steps_per_ep = max(1, math.ceil(n_micro_per_ep / float(grad_accum)))
    total_opt_steps = max(1, args.epochs * opt_steps_per_ep)
    warmup_steps = max(1, int(0.08 * total_opt_steps))
    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []
    micro_step = 0
    opt_step = 0
    best_val_r2 = -1e9
    best_seen_erank = 0.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        sampler.set_epoch(epoch)
        model.train()
        ep_metrics: dict[str, list[float]] = {}
        optimizer.zero_grad(set_to_none=True)
        # Tight DINOv2 teacher temperature warmup: 0.04 -> 0.055 over first ~6 epochs (keeps dIon targets sharp)
        t_warm_epochs = min(6, max(1, args.epochs // 4))
        t_prog = min(1.0, float(epoch - 1) / float(max(1, t_warm_epochs)))
        dino_t_temp = 0.04 + 0.015 * t_prog

        for b_idx, batch in enumerate(train_loader, start=1):
            micro_step += 1
            is_update_step = (b_idx % grad_accum == 0) or (b_idx == n_micro_per_ep)
            # Compute effective divisor for the final potentially-shorter accumulation window
            if b_idx == n_micro_per_ep and (n_micro_per_ep % grad_accum != 0):
                accum_div = float(n_micro_per_ep % grad_accum)
            else:
                accum_div = float(grad_accum)

            next_opt = opt_step + 1
            if next_opt <= warmup_steps:
                lr_scale = next_opt / float(warmup_steps)
            else:
                prog = (next_opt - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
                lr_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = args.lr * lr_scale

            grl_lam = args.grl_max * (2.0 / (1.0 + math.exp(-5.0 * next_opt / float(total_opt_steps))) - 1.0)
            all_valid = bool(batch["token_mask"].all().item())
            has_ms2 = bool(batch["ms2_batch_idx"].numel() > 0)
            batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            sync_ctx = model.no_sync() if (is_ddp and not is_update_step) else contextlib.nullcontext()
            run_l7_step = (
                l7_mode != "off"
                and args.l7_every > 0
                and (micro_step % args.l7_every == 0)
                and batch_dev["mz"].shape[1] >= 16
            )
            use_dino_step = run_l7_step and l7_mode == "dino"
            use_jepa_step = run_l7_step and l7_mode == "jepa"
            with sync_ctx:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(
                        mz=batch_dev["mz"],
                        kmd=batch_dev["kmd"],
                        relative_rt=batch_dev["relative_rt"],
                        abundance=batch_dev["abundance"],
                        intensity_rank=batch_dev.get("intensity_rank"),
                        dqs=batch_dev["dqs"],
                        eic_patches=batch_dev["eic_patches"],
                        iso_features=batch_dev["iso_features"],
                        token_mask=batch_dev["token_mask"],
                        analyzer_id=batch_dev["analyzer_id"],
                        polarity_id=batch_dev["polarity_id"],
                        chrom_id=batch_dev["chrom_id"],
                        abundance_mask=batch_dev["abundance_mask"],
                        grl_lambda=grl_lam,
                        all_valid=all_valid,
                        ms2_batch_idx=batch_dev["ms2_batch_idx"] if has_ms2 else None,
                        ms2_tok_idx=batch_dev["ms2_tok_idx"] if has_ms2 else None,
                        compute_ms2=has_ms2,
                        compute_dino=use_dino_step,
                        compute_jepa=use_jepa_step,
                    )
                    h_view_a: torch.Tensor | None = None
                    h_view_b: torch.Tensor | None = None
                    r_view_a: torch.Tensor | None = None
                    r_view_b: torch.Tensor | None = None
                    dino_s_a: torch.Tensor | None = None
                    dino_s_b: torch.Tensor | None = None
                    dino_t_log: torch.Tensor | None = None
                    dino_t_h: torch.Tensor | None = None
                    jepa_p_a: torch.Tensor | None = None
                    jepa_p_b: torch.Tensor | None = None
                    if run_l7_step:
                        if l7_mode in ("dino", "jepa") and teacher_model is not None:
                            # Clean full-run EMA teacher (no_grad, eval mode -> zero pool dropout, unmasked)
                            with torch.no_grad():
                                t_out = teacher_model(
                                    mz=batch_dev["mz"],
                                    kmd=batch_dev["kmd"],
                                    relative_rt=batch_dev["relative_rt"],
                                    abundance=batch_dev["abundance"],
                                    intensity_rank=batch_dev.get("intensity_rank"),
                                    dqs=batch_dev["dqs"],
                                    eic_patches=batch_dev["eic_patches"],
                                    iso_features=batch_dev["iso_features"],
                                    token_mask=batch_dev["token_mask"],
                                    analyzer_id=batch_dev["analyzer_id"],
                                    polarity_id=batch_dev["polarity_id"],
                                    chrom_id=batch_dev["chrom_id"],
                                    abundance_mask=None,
                                    grl_lambda=0.0,
                                    all_valid=all_valid,
                                    compute_ms2=False,
                                    compute_dino=(l7_mode == "dino"),
                                    compute_jepa=False,
                                )
                                dino_t_log = t_out.dino_logits
                                dino_t_h = t_out.sample_embedding
                            v_dev, v_all_valid = _gather_dion_views(batch_dev, all_valid_parent=all_valid)
                        else:
                            v_dev, v_all_valid = _gather_disjoint_views(batch_dev, all_valid_parent=all_valid)
                        # Call raw_model for the student crop views in the same backward so DDP's reducer hook
                        # triggers exactly once per micro-step while AllReducing the exact combined grad!
                        v_out = raw_model(
                            mz=v_dev["mz"],
                            kmd=v_dev["kmd"],
                            relative_rt=v_dev["relative_rt"],
                            abundance=v_dev["abundance"],
                            intensity_rank=v_dev.get("intensity_rank"),
                            dqs=v_dev["dqs"],
                            eic_patches=v_dev["eic_patches"],
                            iso_features=v_dev["iso_features"],
                            token_mask=v_dev["token_mask"],
                            analyzer_id=v_dev["analyzer_id"],
                            polarity_id=v_dev["polarity_id"],
                            chrom_id=v_dev["chrom_id"],
                            abundance_mask=None,
                            grl_lambda=0.0,
                            all_valid=v_all_valid,
                            compute_ms2=False,
                            compute_dino=use_dino_step,
                            compute_jepa=use_jepa_step,
                            update_center=False,
                        )
                        h_view_a, h_view_b = v_out.sample_embedding.chunk(2, dim=0)
                        if v_out.sample_repr is not None:
                            r_view_a, r_view_b = v_out.sample_repr.chunk(2, dim=0)
                        if l7_mode == "dino" and v_out.dino_logits is not None:
                            dino_s_a, dino_s_b = v_out.dino_logits.chunk(2, dim=0)
                        if l7_mode == "jepa" and v_out.jepa_pred is not None:
                            jepa_p_a, jepa_p_b = v_out.jepa_pred.chunk(2, dim=0)

                    loss, m_dict = criterion(
                        out,
                        target_abundance=batch_dev["abundance"],
                        abundance_mask=batch_dev["abundance_mask"],
                        token_mask=batch_dev["token_mask"],
                        study_int_ids=batch_dev["study_int_ids"],
                        assay_int_ids=batch_dev["assay_int_ids"],
                        biospecimen_int_ids=batch_dev["biospecimen_int_ids"],
                        is_pooled_qc=batch_dev["is_pooled_qc"],
                        phenotype_int_ids=batch_dev["phenotype_int_ids"],
                        ms2_batch_idx=batch_dev["ms2_batch_idx"],
                        ms2_tok_idx=batch_dev["ms2_tok_idx"],
                        ms2_target_vals=batch_dev["ms2_target_vals"],
                        align_cluster_ids=batch_dev["align_cluster_ids"],
                        mz=batch_dev["mz"],
                        h_view_a=h_view_a,
                        h_view_b=h_view_b,
                        r_view_a=r_view_a,
                        r_view_b=r_view_b,
                        dino_student_logits_a=dino_s_a,
                        dino_student_logits_b=dino_s_b,
                        dino_teacher_logits=dino_t_log,
                        dino_teacher_h=dino_t_h,
                        dino_teacher_temp=dino_t_temp,
                        jepa_pred_a=jepa_p_a,
                        jepa_pred_b=jepa_p_b,
                        polarity_id=batch_dev["polarity_id"],
                        chrom_id=batch_dev["chrom_id"],
                        matrix_int_ids=batch_dev.get("matrix_int_ids"),
                    )

                (loss / accum_div).backward()

            if is_update_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if teacher_model is not None and teacher_params:
                    prog_ema = opt_step / float(max(1, total_opt_steps))
                    ema_m = 0.992 + (0.999 - 0.992) * 0.5 * (1.0 - math.cos(math.pi * prog_ema))
                    with torch.no_grad():
                        torch._foreach_lerp_(teacher_params, student_params, 1.0 - ema_m)
                        if (
                            teacher_model.sample_center is not None
                            and raw_model.sample_center is not None
                            and bool(raw_model.sample_center.initialized.item())
                        ):
                            if not bool(teacher_model.sample_center.initialized.item()):
                                teacher_model.sample_center.running_mean.copy_(raw_model.sample_center.running_mean)
                                teacher_model.sample_center.initialized.fill_(True)
                            else:
                                teacher_model.sample_center.running_mean.lerp_(
                                    raw_model.sample_center.running_mean, 1.0 - ema_m
                                )

            for k, v in m_dict.items():
                ep_metrics.setdefault(k, []).append(v)

        # Average scalar training metrics across all DDP ranks using ACTIVE-BATCH means for sparse losses
        # so zero-count batches never dilute reported qc/pheno/twin/align/view/adv loss values.
        sparse_keys = {
            "loss_ms2",
            "loss_align",
            "loss_twin",
            "loss_qc",
            "loss_adv",
            "loss_adv_pol",
            "loss_adv_chrom",
            "loss_coral",
            "loss_pheno",
            "loss_view",
        }
        metric_keys = sorted(ep_metrics.keys())
        local_sums: list[float] = []
        local_cnts: list[float] = []
        for k in metric_keys:
            vals = ep_metrics[k]
            if k in sparse_keys:
                act = [v for v in vals if v > 1e-8]
                local_sums.append(float(sum(act)))
                local_cnts.append(float(len(act)))
            else:
                local_sums.append(float(sum(vals)))
                local_cnts.append(float(len(vals)))
        sum_t = torch.tensor(local_sums, dtype=torch.float64, device=device)
        cnt_t = torch.tensor(local_cnts, dtype=torch.float64, device=device)
        if is_ddp:
            dist.all_reduce(sum_t, op=dist.ReduceOp.SUM)
            dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
        mean_t = torch.where(cnt_t > 0, sum_t / cnt_t.clamp(min=1.0), torch.zeros_like(sum_t))
        row: dict[str, float] = {"epoch": float(epoch), "epoch_sec": round(time.perf_counter() - t0, 2)}
        for k, val in zip(metric_keys, mean_t.cpu().tolist(), strict=True):
            row[k] = round(float(val), 4)

        do_eval = (epoch == 1) or (epoch == args.epochs) or (epoch % max(1, args.eval_every) == 0)
        if is_main:
            val_m = (
                evaluate_heldout_studies(raw_model, val_ds, device=device, use_bf16=use_bf16, ms2_embed_dim=ms2_dim)
                if do_eval
                else {}
            )
            row.update(val_m)
            history.append(row)
            print(
                f"[Epoch {epoch:03d}/{args.epochs:03d}] {row['epoch_sec']:.1f}s | "
                f"tot={row['loss_total']:.3f} abund={row['loss_abund']:.3f} mvc={row.get('loss_mvc', 0.0):.3f} "
                f"ms2={row['loss_ms2']:.3f} align={row['loss_align']:.3f} twin={row['loss_twin']:.3f} "
                f"view={row['loss_view']:.3f} reg={row['loss_reg']:.3f} qc={row['loss_qc']:.3f} "
                f"pheno={row['loss_pheno']:.3f} coral={row.get('loss_coral', 0.0):.3f} | val={val_m}",
                flush=True,
            )

            if do_eval:
                cur_erank = float(val_m.get("val_erank", 0.0))
                best_seen_erank = max(best_seen_erank, cur_erank)
                is_collapsed = best_seen_erank >= 15.0 and cur_erank < 15.0
                erank_bonus = min(cur_erank / 50.0, 1.0)
                qc_term = float(val_m.get("val_c_qc_cos", val_m.get("val_qc_cosine", 0.0)))
                val_score = (
                    float(val_m.get("val_masked_r2", -row["loss_total"]))
                    + 1.5 * float(val_m.get("val_twin_r1", 0.0))
                    + 0.10 * qc_term
                    + 0.25 * erank_bonus
                )
                if (not is_collapsed) and math.isfinite(val_score) and val_score >= best_val_r2:
                    best_val_r2 = val_score
                    ckpt_path = out_dir / "chromafm_best.pt"
                    torch.save(
                        {
                            "config": asdict(cfg),
                            "model_state_dict": raw_model.state_dict(),
                            "epoch": epoch,
                            "metrics": row,
                            "splits": {k: sorted(v) for k, v in splits.items()},
                        },
                        ckpt_path,
                    )
                    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
                    if args.s3_checkpoint_prefix:
                        prefix = args.s3_checkpoint_prefix.rstrip("/")
                        s3_upload_file(ckpt_path, f"{prefix}/chromafm_best.pt")
                        s3_upload_file(out_dir / "train_history.json", f"{prefix}/train_history.json")
        if is_ddp and do_eval:
            dist.barrier()

    if is_main:
        best_ckpt_p = out_dir / "chromafm_best.pt"
        if best_ckpt_p.exists() and len(train_ds) >= 4:
            best_blob = torch.load(best_ckpt_p, map_location=device, weights_only=False)
            raw_model.load_state_dict(best_blob["model_state_dict"], strict=False)
            center_norm = fit_post_training_eval_center(
                raw_model,
                train_ds,
                device=device,
                use_bf16=use_bf16,
                ms2_embed_dim=ms2_dim,
            )
            val_centered = evaluate_heldout_studies(
                raw_model, val_ds, device=device, use_bf16=use_bf16, ms2_embed_dim=ms2_dim
            )
            print(
                f"[post-center] Fitted frozen train-corpus eval_center (||mu||={center_norm:.4f}) | "
                f"val_centered={val_centered}",
                flush=True,
            )
            best_blob["model_state_dict"] = raw_model.state_dict()
            best_blob["eval_center_norm"] = round(center_norm, 4)
            best_blob["val_centered_metrics"] = val_centered
            torch.save(best_blob, best_ckpt_p)

        (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if args.s3_checkpoint_prefix:
            prefix = args.s3_checkpoint_prefix.rstrip("/")
            if best_ckpt_p.exists():
                s3_upload_file(best_ckpt_p, f"{prefix}/chromafm_best.pt")
            s3_upload_file(out_dir / "train_history.json", f"{prefix}/train_history.json")
            print(f"Uploaded checkpoints -> {prefix}/", flush=True)

        if args.run_final_eval and (out_dir / "chromafm_best.pt").exists():
            import subprocess
            import sys

            eval_script = Path(__file__).resolve().parent / "eval_phase2.py"
            eval_json = out_dir / "eval_heldout.json"
            print("Running final held-out evaluation suite (Goal 1/2/3 + Raw-MS1 + Fine-Tuned)...", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    str(eval_script),
                    "--checkpoint",
                    str(out_dir / "chromafm_best.pt"),
                    "--corpus",
                    args.corpus,
                    "--cache-dir",
                    args.cache_dir,
                    "--max-tokens",
                    str(args.max_tokens),
                    "--min-dqs",
                    str(args.min_dqs),
                    "--split",
                    "heldout",
                    "--output-json",
                    str(eval_json),
                ],
                check=False,
            )
            if args.s3_checkpoint_prefix and eval_json.exists():
                prefix = args.s3_checkpoint_prefix.rstrip("/")
                s3_upload_file(eval_json, f"{prefix}/eval_heldout.json")
                print(f"Uploaded final evaluation -> {prefix}/eval_heldout.json", flush=True)

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
