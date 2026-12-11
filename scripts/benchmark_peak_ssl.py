"""Head-to-head Phase 1 benchmark: Physics Consensus vs ChromaFM-Peak (Scratch vs SSL -> FT).

Evaluates strictly on held-out non-Gaussian EICs (severe HILIC tailing, fronting, saturated
plateaus, 2- and 3-peak overlapping isomers with Δppm jumps, Orbitrap grass, continuous bleed,
cosmic spikes) + exact integrated area R^2 and wall-clock throughput.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from chromafm.extractor.consensus import extract_features_from_tensor
from chromafm.extractor.massgrid import CohortEICTensor
from chromafm.extractor.metrology import StudyMetrology
from chromafm.peak_ssl.features import generate_synthetic_eic_samples
from chromafm.peak_ssl.model import ChromaFMPeakConfig, ChromaFMPeakNet, decode_and_integrate_peaks


def _match_apex_f1(
    pred_apexes: list[int],
    gt_apexes: list[int],
    *,
    tol_bins: int = 4,
) -> tuple[int, int, int]:
    """Greedy 1-to-1 apex matching within `tol_bins` (4 bins = 0.5 FWHM). Returns (tp, fp, fn)."""
    used_gt: set[int] = set()
    tp = 0
    for p in pred_apexes:
        best_j = -1
        best_d = tol_bins + 1
        for j, g in enumerate(gt_apexes):
            if j in used_gt:
                continue
            d = abs(p - g)
            if d <= tol_bins and d < best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            used_gt.add(best_j)
            tp += 1
    fp = len(pred_apexes) - tp
    fn = len(gt_apexes) - tp
    return tp, fp, fn


def _area_r2(pred: np.ndarray, truth: np.ndarray) -> float | None:
    if pred.size < 3 or float(np.std(truth)) < 1e-6:
        return None
    if float(np.std(pred)) < 1e-6:
        return 0.0
    corr = float(np.corrcoef(pred, truth)[0, 1])
    return float(max(0.0, corr * corr)) if np.isfinite(corr) else None


def _eval_physics_baseline(batch) -> dict[str, float]:
    """Run current Phase 1 physics consensus extractor on the exact same held-out EIC windows."""
    t0 = time.perf_counter()
    tp_a, fp_a, fn_a = 0, 0, 0
    fp_neg = 0
    n_neg = 0
    tp_pos = 0
    n_pos = 0
    r2_vals: list[float] = []

    n = batch.channels.shape[0]
    for b in range(n):
        sig_ppm = float(np.expm1(batch.metrology_vec[b, 0]))
        fwhm_sec = float(np.expm1(batch.metrology_vec[b, 1]))
        scan_rate = float(np.expm1(batch.metrology_vec[b, 2]))
        x_raw = batch.raw_tensors[b]
        dmz_raw = batch.dmz_tensors[b]
        rt = batch.rt_grids[b]
        noise_mad = float(max(batch.noise_mads[b], 1.0))
        met = StudyMetrology(
            mass_error_ppm_median=sig_ppm,
            mass_error_ppm_p95=sig_ppm * 2.5,
            noise_floor_mad=noise_mad,
            median_fwhm_sec=fwhm_sec,
            scan_rate_hz=scan_rate,
            analyzer_scaling_exponent=float(batch.metrology_vec[b, 4]),
        )
        tensor = CohortEICTensor(
            track_id=b,
            consensus_mz=350.1234,
            aligned_rt_sec=rt,
            normalized_time_u=rt / max(fwhm_sec, 0.5),
            intensities=x_raw,
            mz_residuals_ppm=dmz_raw,
        )
        feats = extract_features_from_tensor(tensor, met, min_dqs=0.35)
        pred_ap = [int(np.argmin(np.abs(rt - f.apex_rt_sec))) for f in feats]
        gt_iv = batch.peak_intervals[b]
        gt_ap = [ap for _, ap, _ in gt_iv]

        if not gt_ap:
            n_neg += 1
            if pred_ap:
                fp_neg += 1
        else:
            n_pos += 1
            if pred_ap:
                tp_pos += 1
        tp, fp, fn = _match_apex_f1(pred_ap, gt_ap)
        tp_a += tp
        fp_a += fp
        fn_a += fn

        # Area R^2 on matched peaks
        for k_g, (_, ap_g, _) in enumerate(gt_iv):
            best_f = min(feats, key=lambda f: abs(int(np.argmin(np.abs(rt - f.apex_rt_sec))) - ap_g), default=None)
            if best_f is not None and abs(int(np.argmin(np.abs(rt - best_f.apex_rt_sec))) - ap_g) <= 4:
                r2 = _area_r2(best_f.sample_areas, batch.true_areas[b][k_g])
                if r2 is not None:
                    r2_vals.append(r2)

    elapsed = time.perf_counter() - t0
    prec = tp_a / max(tp_a + fp_a, 1)
    rec = tp_a / max(tp_a + fn_a, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    return {
        "apex_precision": round(prec, 4),
        "apex_recall": round(rec, 4),
        "apex_f1": round(f1, 4),
        "neg_fpr": round(fp_neg / max(n_neg, 1), 4),
        "pos_tpr": round(tp_pos / max(n_pos, 1), 4),
        "median_area_r2": round(float(np.median(r2_vals)), 4) if r2_vals else 0.0,
        "windows_per_sec": round(n / max(elapsed, 1e-4), 1),
    }


def _eval_peaknet_checkpoint(ckpt_path: Path, batch, device: torch.device) -> dict[str, float]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ChromaFMPeakConfig(**ckpt["config"])
    model = ChromaFMPeakNet(cfg).to(device).eval()
    model.load_state_dict(ckpt["state_dict"], strict=True)

    t0 = time.perf_counter()
    n = batch.channels.shape[0]
    p_masks, p_apex, p_qual = [], [], []
    with torch.no_grad():
        for s in range(0, n, 256):
            ch = torch.from_numpy(batch.channels[s : s + 256]).to(device)
            mv = torch.from_numpy(batch.metrology_vec[s : s + 256]).to(device)
            out = model(ch, mv)
            p_masks.append(torch.sigmoid(out.peak_mask_logits).cpu().numpy())
            p_apex.append(torch.sigmoid(out.apex_logits).cpu().numpy())
            p_qual.append(torch.sigmoid(out.quality_logit).cpu().numpy())
    pm_all = np.concatenate(p_masks, axis=0)
    pa_all = np.concatenate(p_apex, axis=0)
    pq_all = np.concatenate(p_qual, axis=0)

    tp_a, fp_a, fn_a = 0, 0, 0
    fp_neg, n_neg, tp_pos, n_pos = 0, 0, 0, 0
    inter_s, union_s = 0.0, 0.0
    r2_vals: list[float] = []

    for b in range(n):
        peaks = decode_and_integrate_peaks(
            pm_all[b], pa_all[b], float(pq_all[b]), batch.raw_tensors[b], batch.rt_grids[b]
        )
        pred_ap = [p.apex_idx for p in peaks]
        gt_iv = batch.peak_intervals[b]
        gt_ap = [ap for _, ap, _ in gt_iv]

        pred_bin = pm_all[b] >= 0.45
        gt_bin = batch.peak_mask[b] >= 0.5
        inter_s += float(np.sum(pred_bin & gt_bin))
        union_s += float(np.sum(pred_bin | gt_bin))

        if not gt_ap:
            n_neg += 1
            if pred_ap:
                fp_neg += 1
        else:
            n_pos += 1
            if pred_ap:
                tp_pos += 1
        tp, fp, fn = _match_apex_f1(pred_ap, gt_ap)
        tp_a += tp
        fp_a += fp
        fn_a += fn

        for k_g, (_, ap_g, _) in enumerate(gt_iv):
            best_p = min(peaks, key=lambda p: abs(p.apex_idx - ap_g), default=None)
            if best_p is not None and abs(best_p.apex_idx - ap_g) <= 4:
                r2 = _area_r2(best_p.areas, batch.true_areas[b][k_g])
                if r2 is not None:
                    r2_vals.append(r2)

    elapsed = time.perf_counter() - t0
    prec = tp_a / max(tp_a + fp_a, 1)
    rec = tp_a / max(tp_a + fn_a, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    return {
        "mask_iou": round(inter_s / max(union_s, 1.0), 4),
        "apex_precision": round(prec, 4),
        "apex_recall": round(rec, 4),
        "apex_f1": round(f1, 4),
        "neg_fpr": round(fp_neg / max(n_neg, 1), 4),
        "pos_tpr": round(tp_pos / max(n_pos, 1), 4),
        "median_area_r2": round(float(np.median(r2_vals)), 4) if r2_vals else 0.0,
        "windows_per_sec": round(n / max(elapsed, 1e-4), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Phase 1 Physics Consensus vs ChromaFM-Peak.")
    parser.add_argument("--checkpoints", nargs="*", default=[], help="List of label=path.pt pairs to benchmark.")
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=99999)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[peak-bench] Generating {args.n_test} unseen non-Gaussian test windows...", flush=True)
    batch = generate_synthetic_eic_samples(args.n_test, seed=args.seed)

    results: dict[str, dict[str, float]] = {}
    results["phase1_physics_consensus"] = _eval_physics_baseline(batch)
    for item in args.checkpoints:
        if "=" in item:
            lbl, path_s = item.split("=", 1)
        else:
            path_s = item
            lbl = Path(path_s).parent.name
        results[lbl] = _eval_peaknet_checkpoint(Path(path_s), batch, device)

    print(json.dumps(results, indent=2), flush=True)
    if args.output_json:
        p = Path(args.output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
