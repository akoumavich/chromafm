"""Train ChromaFM-Peak: Stage 1 Self-Supervised Pretraining (SSL) & Stage 2 Fine-Tuning.

Usage:
  # Stage 1: Self-Supervised Masked Cross-Half Noise2Noise Pretraining on real unlabeled Parquet EICs
  PYTHONPATH=src python scripts/train_peak_ssl.py \
    --mode ssl \
    --ssl-data-dir /tmp/chromafm_peak_ssl_data \
    --output-dir /tmp/chromafm_peak_ssl_ckpt \
    --epochs 20 --batch-size 256

  # Stage 2: Fine-Tune SSL encoder on non-Gaussian ground truth (or from scratch without --init-ssl!)
  PYTHONPATH=src python scripts/train_peak_ssl.py \
    --mode finetune \
    --init-ssl /tmp/chromafm_peak_ssl_ckpt/peak_ssl_best.pt \
    --output-dir /tmp/chromafm_peak_ft_ssl \
    --train-samples 16000 --val-samples 2000 --epochs 25 --batch-size 128
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from chromafm.corpus.worker import _parse_s3_uri, s3_download_file, s3_upload_file
from chromafm.peak_ssl.features import generate_synthetic_eic_samples
from chromafm.peak_ssl.model import (
    ChromaFMPeakConfig,
    ChromaFMPeakNet,
    peak_finetune_loss,
    peak_ssl_loss,
)


def _resolve_ssl_data_dir(ssl_data_loc: str, cache_dir: Path) -> Path:
    """Resolve local path or sync `eic_ssl_shard_*.npz` from an s3:// prefix into local cache."""
    if not ssl_data_loc.startswith("s3://"):
        return Path(ssl_data_loc)
    import boto3  # type: ignore[import-not-found]

    bkt, base = _parse_s3_uri(ssl_data_loc)
    pfx = f"{base}/" if base else ""
    cache_dir.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3")
    paginator = s3.get_paginator("list_objects_v2")
    n_dl = 0
    for page in paginator.paginate(Bucket=bkt, Prefix=pfx):
        for obj in page.get("Contents", []):
            key = str(obj["Key"])
            fname = key.rsplit("/", 1)[-1]
            if fname.startswith("eic_ssl_shard_") and fname.endswith(".npz"):
                dst = cache_dir / fname
                sz = int(obj.get("Size", 0))
                if not dst.exists() or (sz > 0 and dst.stat().st_size != sz):
                    s3_download_file(f"s3://{bkt}/{key}", dst)
                    n_dl += 1
    print(f"[peak-ssl] Synced SSL shards from {ssl_data_loc} -> {cache_dir} (downloaded={n_dl})", flush=True)
    return cache_dir


def _load_ssl_shards(data_dir: Path, val_frac: float = 0.10, seed: int = 42) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load `.npz` Half-Cohort EIC SSL shards with strict study-level train/val split."""
    shards = sorted(data_dir.glob("eic_ssl_shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"No eic_ssl_shard_*.npz files found in {data_dir}")

    parts_a, parts_b, parts_m, parts_an, parts_ch, parts_po, parts_st = [], [], [], [], [], [], []
    for sp in shards:
        with np.load(sp, allow_pickle=True) as z:
            parts_a.append(z["half_a"])
            parts_b.append(z["half_b"])
            parts_m.append(z["metrology"])
            parts_an.append(z["analyzer_id"])
            parts_ch.append(z["chrom_id"])
            parts_po.append(z["polarity_id"])
            parts_st.append(z["study_id"].astype(str))

    half_a = np.concatenate(parts_a, axis=0)
    half_b = np.concatenate(parts_b, axis=0)
    met = np.concatenate(parts_m, axis=0)
    an = np.concatenate(parts_an, axis=0)
    ch = np.concatenate(parts_ch, axis=0)
    po = np.concatenate(parts_po, axis=0)
    studies = np.concatenate(parts_st, axis=0)

    uniq_st = sorted(set(studies.tolist()))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq_st)
    n_val = max(1, int(round(len(uniq_st) * val_frac))) if len(uniq_st) >= 2 else 0
    val_set = set(uniq_st[:n_val])
    val_mask = np.isin(studies, list(val_set)) if val_set else np.zeros(len(studies), dtype=bool)
    tr_mask = ~val_mask

    def _slice(m: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "half_a": half_a[m],
            "half_b": half_b[m],
            "metrology": met[m],
            "analyzer_id": an[m],
            "chrom_id": ch[m],
            "polarity_id": po[m],
        }

    print(
        f"[peak-ssl] Loaded {len(shards)} shard(s): train={int(tr_mask.sum()):,} windows "
        f"({len(uniq_st) - len(val_set)} studies) | val={int(val_mask.sum()):,} windows ({len(val_set)} studies)",
        flush=True,
    )
    return _slice(tr_mask), _slice(val_mask)


def _train_ssl(args: argparse.Namespace, device: torch.device) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    local_data_dir = _resolve_ssl_data_dir(str(args.ssl_data_dir), Path(args.cache_dir))
    tr_d, va_d = _load_ssl_shards(local_data_dir, seed=args.seed)

    cfg = ChromaFMPeakConfig(
        d_model=args.d_model,
        n_layers=args.n_layers,
        use_optional_modality=not args.no_modality,
    )
    model = ChromaFMPeakNet(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[peak-ssl] ChromaFMPeakNet: {n_params / 1e6:.2f}M params | modality={cfg.use_optional_modality}", flush=True)
    train_model = torch.compile(model) if (args.compile and device.type == "cuda") else model

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    rng_flip = np.random.default_rng(args.seed + 777)

    n_tr = tr_d["half_a"].shape[0]
    n_va = va_d["half_a"].shape[0]
    # Keep float16 EIC shards directly in GPU VRAM (~0.7 GB for 200k windows -> ~10x faster epochs!)
    tr_ha = torch.from_numpy(tr_d["half_a"]).to(device)
    tr_hb = torch.from_numpy(tr_d["half_b"]).to(device)
    tr_mv = torch.from_numpy(tr_d["metrology"]).to(device)
    tr_an = torch.from_numpy(tr_d["analyzer_id"].astype(np.int64)).to(device)
    tr_ch = torch.from_numpy(tr_d["chrom_id"].astype(np.int64)).to(device)
    tr_po = torch.from_numpy(tr_d["polarity_id"].astype(np.int64)).to(device)

    va_ha = torch.from_numpy(va_d["half_a"]).to(device) if n_va >= 8 else None
    va_hb = torch.from_numpy(va_d["half_b"]).to(device) if n_va >= 8 else None
    va_mv = torch.from_numpy(va_d["metrology"]).to(device) if n_va >= 8 else None
    del tr_d, va_d

    best_val = float("inf")
    history: list[dict[str, float]] = []

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_model.train()
        perm = torch.randperm(n_tr, device=device)
        tr_tot_t = torch.zeros((), device=device)
        tr_n2n_t = torch.zeros((), device=device)
        tr_inv_t = torch.zeros((), device=device)
        steps = 0
        for s in range(0, n_tr, args.batch_size):
            idx = perm[s : s + args.batch_size]
            if idx.numel() < 8:
                continue
            ha = tr_ha[idx].float()
            hb = tr_hb[idx].float()
            mv = tr_mv[idx]
            an = tr_an[idx]
            ch = tr_ch[idx]
            po = tr_po[idx]

            # Per-batch horizontal flip augmentation on CPU RNG (zero CUDA sync!)
            if float(rng_flip.random()) < 0.5:
                ha = torch.flip(ha, dims=[-1])
                hb = torch.flip(hb, dims=[-1])

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, st = peak_ssl_loss(
                    train_model,
                    ha,
                    hb,
                    mv,
                    mask_ratio=args.mask_ratio,
                    analyzer_id=an,
                    chrom_id=ch,
                    polarity_id=po,
                    return_tensors=True,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_tot_t += st["ssl_tot"]
            tr_n2n_t += st["ssl_n2n"]
            tr_inv_t += st["ssl_inv"]
            steps += 1
        sched.step()
        tr_tot = float(tr_tot_t.item())
        tr_n2n = float(tr_n2n_t.item())
        tr_inv = float(tr_inv_t.item())

        val_n2n = tr_n2n / max(steps, 1)
        if va_ha is not None and va_hb is not None and va_mv is not None:
            train_model.eval()
            v_sum_t = torch.zeros((), device=device)
            v_steps = 0
            with torch.no_grad():
                for s in range(0, n_va, args.batch_size * 2):
                    ha = va_ha[s : s + args.batch_size * 2].float()
                    hb = va_hb[s : s + args.batch_size * 2].float()
                    mv = va_mv[s : s + args.batch_size * 2]
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        _, vst = peak_ssl_loss(
                            train_model, ha, hb, mv, mask_ratio=args.mask_ratio, return_tensors=True
                        )
                    v_sum_t += vst["ssl_n2n"]
                    v_steps += 1
            val_n2n = float(v_sum_t.item()) / max(v_steps, 1)

        rec = {
            "epoch": ep,
            "train_tot": round(tr_tot / max(steps, 1), 4),
            "train_n2n": round(tr_n2n / max(steps, 1), 4),
            "train_inv": round(tr_inv / max(steps, 1), 4),
            "val_n2n": round(val_n2n, 4),
            "sec": round(time.perf_counter() - t0, 1),
        }
        history.append(rec)
        print(
            f"[SSL Epoch {ep:02d}/{args.epochs:02d}] {rec['sec']:4.1f}s | "
            f"tot={rec['train_tot']:.4f} n2n={rec['train_n2n']:.4f} inv={rec['train_inv']:.4f} | val_n2n={val_n2n:.4f}",
            flush=True,
        )
        if val_n2n < best_val:
            best_val = val_n2n
            ckpt_p = out_dir / "peak_ssl_best.pt"
            torch.save({"config": asdict(cfg), "state_dict": model.state_dict(), "val_n2n": best_val}, ckpt_p)
            if args.s3_checkpoint_prefix:
                s3_upload_file(ckpt_p, f"{args.s3_checkpoint_prefix.rstrip('/')}/{ckpt_p.name}")

    (out_dir / "ssl_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


HEAD_PREFIXES = ("mask_head", "apex_head", "quality_head", "pool_gate")


def _resolve_real_pseudo_npz(loc: str, cache_dir: Path) -> Path:
    """Resolve local `.npz`/dir or download `real_pseudolabels.npz` from S3."""
    if loc.startswith("s3://"):
        cache_dir.mkdir(parents=True, exist_ok=True)
        if loc.endswith(".npz"):
            fname = loc.rsplit("/", 1)[-1]
            dst = cache_dir / fname
            if not dst.exists():
                s3_download_file(loc, dst)
            return dst
        uri = f"{loc.rstrip('/')}/real_pseudolabels.npz"
        dst = cache_dir / "real_pseudolabels.npz"
        if not dst.exists():
            s3_download_file(uri, dst)
        return dst
    p = Path(loc)
    if p.is_dir():
        cand = p / "real_pseudolabels.npz"
        if not cand.exists():
            raise FileNotFoundError(f"real_pseudolabels.npz not found in {p}")
        return cand
    if not p.exists():
        raise FileNotFoundError(f"Real pseudo-label file not found: {p}")
    return p


def _load_real_pseudolabels(
    npz_path: Path,
    *,
    val_frac: float = 0.12,
    seed: int = 42,
    max_train: int = 0,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load real DDA-MS2 / tight-QC pseudo-labels with strict study-level train/val split."""
    with np.load(npz_path, allow_pickle=True) as z:
        ch = z["channels"].astype(np.float32)
        mv = z["metrology"].astype(np.float32)
        pm = z["peak_mask"].astype(np.float32)
        ah = z["apex_heatmap"].astype(np.float32)
        ir = z["is_real_peak"].astype(np.float32)
        an = z["analyzer_id"].astype(np.int64) if "analyzer_id" in z else np.zeros(len(ch), dtype=np.int64)
        ch_id = z["chrom_id"].astype(np.int64) if "chrom_id" in z else np.zeros(len(ch), dtype=np.int64)
        po = z["polarity_id"].astype(np.int64) if "polarity_id" in z else np.zeros(len(ch), dtype=np.int64)
        studies = z["study_id"].astype(str) if "study_id" in z else np.full(len(ch), "real_0", dtype=object)

    uniq_st = sorted(set(studies.tolist()))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq_st)
    n_val = max(1, int(round(len(uniq_st) * val_frac))) if len(uniq_st) >= 3 else 0
    val_set = set(uniq_st[:n_val])
    val_mask = np.isin(studies, list(val_set)) if val_set else np.zeros(len(ch), dtype=bool)
    tr_idx = np.flatnonzero(~val_mask)
    va_idx = np.flatnonzero(val_mask)

    if max_train > 0 and tr_idx.size > max_train:
        # Preserve pos/neg ratio when subsampling real training windows
        pos_i = tr_idx[ir[tr_idx] >= 0.5]
        neg_i = tr_idx[ir[tr_idx] < 0.5]
        frac_pos = pos_i.size / max(tr_idx.size, 1)
        n_pos_keep = min(pos_i.size, max(1, int(round(max_train * frac_pos))))
        n_neg_keep = min(neg_i.size, max(0, max_train - n_pos_keep))
        pick = []
        if n_pos_keep > 0:
            pick.append(rng.choice(pos_i, size=n_pos_keep, replace=False))
        if n_neg_keep > 0:
            pick.append(rng.choice(neg_i, size=n_neg_keep, replace=False))
        tr_idx = np.sort(np.concatenate(pick)) if pick else tr_idx[:max_train]

    def _slice(idx: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "channels": ch[idx],
            "metrology": mv[idx],
            "peak_mask": pm[idx],
            "apex_heatmap": ah[idx],
            "is_real_peak": ir[idx],
            "analyzer_id": an[idx],
            "chrom_id": ch_id[idx],
            "polarity_id": po[idx],
        }

    tr_d = _slice(tr_idx)
    va_d = _slice(va_idx)
    print(
        f"[peak-ft] Loaded real pseudo-labels from {npz_path.name}: "
        f"train={len(tr_idx):,} (pos={int((tr_d['is_real_peak'] >= 0.5).sum()):,}, "
        f"neg={int((tr_d['is_real_peak'] < 0.5).sum()):,}, {len(uniq_st) - len(val_set)} studies) | "
        f"val={len(va_idx):,} ({len(val_set)} studies)",
        flush=True,
    )
    return tr_d, va_d


def _build_ft_optimizer(
    model: ChromaFMPeakNet,
    lr: float,
    backbone_lr_scale: float,
    freeze_backbone: bool,
    weight_decay: float = 1e-2,
) -> torch.optim.Optimizer:
    """Create AdamW with optional discriminative LR (lower LR on SSL-pretrained backbone)."""
    head_params: list[torch.nn.Parameter] = []
    backbone_params: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        is_head = any(name.startswith(k) for k in HEAD_PREFIXES)
        if freeze_backbone and not is_head:
            p.requires_grad_(False)
            continue
        if not p.requires_grad:
            continue
        if is_head:
            head_params.append(p)
        else:
            backbone_params.append(p)

    if freeze_backbone or not backbone_params:
        return torch.optim.AdamW(head_params, lr=lr, weight_decay=weight_decay)
    if abs(backbone_lr_scale - 1.0) < 1e-6:
        return torch.optim.AdamW(backbone_params + head_params, lr=lr, weight_decay=weight_decay)
    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr * backbone_lr_scale, "name": "backbone"},
            {"params": head_params, "lr": lr, "name": "heads"},
        ],
        weight_decay=weight_decay,
    )


def _eval_ft_metrics(
    model: ChromaFMPeakNet,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    prefix: str = "val",
) -> dict[str, float]:
    model.eval()
    inter_s, union_s = 0.0, 0.0
    q_preds, q_trues = [], []
    loss_s, steps = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            ch, mv, pm, ah, ir = [t.to(device) for t in batch[:5]]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                # Always evaluate metadata-free (MS1-only physics!) so inference generalizes cleanly
                out = model(ch, mv)
                loss, _ = peak_finetune_loss(out, pm, ah, ir)
            loss_s += float(loss.item())
            steps += 1
            pred_m = (torch.sigmoid(out.peak_mask_logits) >= 0.45).float()
            gt_m = (pm >= 0.5).float()
            inter_s += float((pred_m * gt_m).sum().item())
            union_s += float(((pred_m + gt_m) > 0.5).float().sum().item())
            q_preds.append(torch.sigmoid(out.quality_logit).float().cpu().numpy())
            q_trues.append(ir.float().cpu().numpy())
    qp = np.concatenate(q_preds)
    qt = np.concatenate(q_trues)
    q_acc = float(np.mean((qp >= 0.5) == (qt >= 0.5)))
    return {
        f"{prefix}_loss": round(loss_s / max(steps, 1), 4),
        f"{prefix}_mask_iou": round(inter_s / max(union_s, 1.0), 4),
        f"{prefix}_qual_acc": round(q_acc, 4),
    }


def _train_finetune(args: argparse.Namespace, device: torch.device) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.init_ssl:
        ckpt = torch.load(args.init_ssl, map_location="cpu", weights_only=False)
        cfg = ChromaFMPeakConfig(**ckpt["config"])
        model = ChromaFMPeakNet(cfg).to(device)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        print(f"[peak-ft] Initialized from SSL checkpoint {args.init_ssl} (val_n2n={ckpt.get('val_n2n')})", flush=True)
    else:
        cfg = ChromaFMPeakConfig(
            d_model=args.d_model,
            n_layers=args.n_layers,
            use_optional_modality=not args.no_modality,
        )
        model = ChromaFMPeakNet(cfg).to(device)
        print("[peak-ft] Training from SCRATCH (no SSL init)", flush=True)

    bb_scale = args.backbone_lr_scale
    if bb_scale is None:
        bb_scale = 0.25 if args.init_ssl else 1.0
    if args.freeze_backbone:
        print("[peak-ft] Frozen SSL backbone (training lightweight heads only)", flush=True)
    else:
        print(
            f"[peak-ft] Discriminative LR: heads={args.lr:.2e}, backbone={args.lr * bb_scale:.2e} (scale={bb_scale:.2f})",
            flush=True,
        )

    tr_parts_ch, tr_parts_mv, tr_parts_pm, tr_parts_ah, tr_parts_ir = [], [], [], [], []
    tr_parts_an, tr_parts_cid, tr_parts_po = [], [], []

    if args.train_samples > 0:
        print(f"[peak-ft] Generating synthetic non-Gaussian train={args.train_samples} / val={args.val_samples}...", flush=True)
        tr_syn = generate_synthetic_eic_samples(args.train_samples, seed=args.seed)
        tr_parts_ch.append(tr_syn.channels)
        tr_parts_mv.append(tr_syn.metrology_vec)
        tr_parts_pm.append(tr_syn.peak_mask)
        tr_parts_ah.append(tr_syn.apex_heatmap)
        tr_parts_ir.append(tr_syn.is_real_peak)
        tr_parts_an.append(np.zeros(len(tr_syn.channels), dtype=np.int64))
        tr_parts_cid.append(np.zeros(len(tr_syn.channels), dtype=np.int64))
        tr_parts_po.append(np.zeros(len(tr_syn.channels), dtype=np.int64))

    va_syn = generate_synthetic_eic_samples(max(256, args.val_samples), seed=args.seed + 10_000)
    va_syn_ds = TensorDataset(
        torch.from_numpy(va_syn.channels),
        torch.from_numpy(va_syn.metrology_vec),
        torch.from_numpy(va_syn.peak_mask),
        torch.from_numpy(va_syn.apex_heatmap),
        torch.from_numpy(va_syn.is_real_peak),
    )
    va_syn_loader = DataLoader(va_syn_ds, batch_size=args.batch_size, shuffle=False)

    va_real_loader: DataLoader | None = None
    if args.real_pseudo_dir:
        real_npz = _resolve_real_pseudo_npz(str(args.real_pseudo_dir), Path(args.cache_dir))
        real_tr, real_va = _load_real_pseudolabels(
            real_npz,
            seed=args.seed,
            max_train=args.max_real_samples,
        )
        tr_parts_ch.append(real_tr["channels"])
        tr_parts_mv.append(real_tr["metrology"])
        tr_parts_pm.append(real_tr["peak_mask"])
        tr_parts_ah.append(real_tr["apex_heatmap"])
        tr_parts_ir.append(real_tr["is_real_peak"])
        tr_parts_an.append(real_tr["analyzer_id"])
        tr_parts_cid.append(real_tr["chrom_id"])
        tr_parts_po.append(real_tr["polarity_id"])

        if len(real_va["channels"]) >= 16:
            va_real_ds = TensorDataset(
                torch.from_numpy(real_va["channels"]),
                torch.from_numpy(real_va["metrology"]),
                torch.from_numpy(real_va["peak_mask"]),
                torch.from_numpy(real_va["apex_heatmap"]),
                torch.from_numpy(real_va["is_real_peak"]),
            )
            va_real_loader = DataLoader(va_real_ds, batch_size=args.batch_size, shuffle=False)

    if not tr_parts_ch:
        raise ValueError("No training samples provided (set --train-samples > 0 and/or --real-pseudo-dir).")

    tr_ds = TensorDataset(
        torch.from_numpy(np.concatenate(tr_parts_ch, axis=0)),
        torch.from_numpy(np.concatenate(tr_parts_mv, axis=0)),
        torch.from_numpy(np.concatenate(tr_parts_pm, axis=0)),
        torch.from_numpy(np.concatenate(tr_parts_ah, axis=0)),
        torch.from_numpy(np.concatenate(tr_parts_ir, axis=0)),
        torch.from_numpy(np.concatenate(tr_parts_an, axis=0)),
        torch.from_numpy(np.concatenate(tr_parts_cid, axis=0)),
        torch.from_numpy(np.concatenate(tr_parts_po, axis=0)),
    )
    print(f"[peak-ft] Total Stage 2 training windows: {len(tr_ds):,}", flush=True)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    opt = _build_ft_optimizer(model, args.lr, bb_scale, args.freeze_backbone, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=args.lr * min(bb_scale, 1.0) * 0.05
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    best_score = -1.0
    history: list[dict[str, float]] = []
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_l, steps = 0.0, 0
        for ch, mv, pm, ah, ir, an, cid, po in tr_loader:
            ch = ch.to(device)
            mv = mv.to(device)
            pm = pm.to(device)
            ah = ah.to(device)
            ir = ir.to(device)
            an = an.to(device)
            cid = cid.to(device)
            po = po.to(device)

            # Random horizontal flip (reverses tailing <-> fronting cleanly!)
            if torch.rand(1, device=device).item() < 0.5:
                ch = torch.flip(ch, dims=[-1])
                pm = torch.flip(pm, dims=[-1])
                ah = torch.flip(ah, dims=[-1])
            # 50% modality dropout so inference stays 100% metadata-free
            if torch.rand(1, device=device).item() < 0.5:
                an = cid = po = None

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(ch, mv, analyzer_id=an, chrom_id=cid, polarity_id=po)
                loss, _ = peak_finetune_loss(out, pm, ah, ir)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_l += float(loss.item())
            steps += 1
        sched.step()

        val_m = _eval_ft_metrics(model, va_syn_loader, device, use_bf16, prefix="val")
        score = val_m["val_mask_iou"]
        real_str = ""
        if va_real_loader is not None:
            real_m = _eval_ft_metrics(model, va_real_loader, device, use_bf16, prefix="val_real")
            val_m.update(real_m)
            score = 0.5 * val_m["val_mask_iou"] + 0.5 * real_m["val_real_mask_iou"]
            real_str = f" | real_iou={real_m['val_real_mask_iou']:.4f} real_qual={real_m['val_real_qual_acc']:.4f}"

        rec = {
            "epoch": ep,
            "train_loss": round(tr_l / max(steps, 1), 4),
            **val_m,
            "sel_score": round(score, 4),
            "sec": round(time.perf_counter() - t0, 1),
        }
        history.append(rec)
        print(
            f"[FT Epoch {ep:02d}/{args.epochs:02d}] {rec['sec']:4.1f}s | tr={rec['train_loss']:.4f} | "
            f"syn_iou={val_m['val_mask_iou']:.4f} syn_qual={val_m['val_qual_acc']:.4f}{real_str}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            ckpt_p = out_dir / "peak_ft_best.pt"
            torch.save(
                {
                    "config": asdict(cfg),
                    "state_dict": model.state_dict(),
                    "val_metrics": val_m,
                    "init_ssl": args.init_ssl,
                    "real_pseudo_dir": args.real_pseudo_dir,
                    "backbone_lr_scale": bb_scale,
                },
                ckpt_p,
            )
            if args.s3_checkpoint_prefix:
                s3_upload_file(ckpt_p, f"{args.s3_checkpoint_prefix.rstrip('/')}/{ckpt_p.name}")

    (out_dir / "ft_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ChromaFM-Peak (Stage 1 SSL & Stage 2 Fine-Tuning).")
    parser.add_argument("--mode", choices=["ssl", "finetune"], required=True)
    parser.add_argument("--ssl-data-dir", default="/home/sagemaker-user/chromafm_peak_ssl_data")
    parser.add_argument("--cache-dir", default="/home/sagemaker-user/chromafm_peak_ssl_data")
    parser.add_argument("--s3-checkpoint-prefix", default=None, help="Optional s3:// prefix to upload best checkpoint.")
    parser.add_argument("--init-ssl", default=None, help="Path to Stage 1 peak_ssl_best.pt for Stage 2 fine-tuning.")
    parser.add_argument(
        "--real-pseudo-dir",
        default=None,
        help="Optional local path or s3:// prefix/file for real DDA-MS2 + tight-QC pseudo-labels (.npz).",
    )
    parser.add_argument(
        "--max-real-samples",
        type=int,
        default=0,
        help="Optional cap on real training pseudo-label windows (0 = use all).",
    )
    parser.add_argument(
        "--backbone-lr-scale",
        type=float,
        default=None,
        help="Discriminative LR multiplier for encoder backbone in Stage 2 (default: 0.25 with --init-ssl, 1.0 scratch).",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--no-modality", action="store_true", help="Disable optional categorical metadata FiLM.")
    parser.add_argument("--freeze-backbone", action="store_true", help="Freeze SSL encoder during Stage 2 fine-tuning.")
    parser.add_argument("--mask-ratio", type=float, default=0.40)
    parser.add_argument("--train-samples", type=int, default=16000)
    parser.add_argument("--val-samples", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--compile", action="store_true", help="Compile ChromaFMPeakNet with torch.compile for ~2-3x faster GPU SSL.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[peak-ssl] device={device} | mode={args.mode}", flush=True)
    if args.mode == "ssl":
        _train_ssl(args, device)
    else:
        _train_finetune(args, device)


if __name__ == "__main__":
    main()
