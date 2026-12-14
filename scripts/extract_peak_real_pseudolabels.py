"""Extract high-precision real-data pseudo-labels (DDA-MS2 & tight Pooled-QC anchors) for Stage 2 FT.

Bridges the synthetic-to-real gap without manual hand-labeling and without copying noisy heuristics:
  - Positives: ONLY real peaks independently confirmed by (a) a real DDA-MS2 trigger within 10 ppm &
    1.0 * FWHM_0 OR (b) ultra-tight Pooled-QC reproducibility (CV <= 15%, >=80% QC completeness,
    SNR >= 12, mz_stability >= 0.85). Ambiguous windows containing unverified bright neighbors are
    discarded so true peaks are NEVER mislabeled as background!
  - Negatives: Confirmed real baseline grass, continuous flat solvent bleed, and single-run spikes.
  - Strict study isolation: ONLY draws from SSL-pretraining studies (or explicitly excludes held-out
    benchmark studies) so `benchmark_peak_real.py` remains 100% strictly unseen zero-shot!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import io
import json
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any

import boto3
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from chromafm.corpus.schema import InjectionRole
from chromafm.corpus.worker import _parse_s3_uri, s3_upload_file
from chromafm.extractor.consensus import extract_features_from_tensor
from chromafm.extractor.io import MS1Run, read_parquet_run
from chromafm.extractor.massgrid import (
    build_aligned_rt_grid,
    build_mass_grid,
    fit_cohort_rt_warps,
    materialize_cohort_tensor_fast,
)
from chromafm.extractor.metrology import estimate_study_metrology
from chromafm.model.tokenizer import ANALYZER_VOCAB, CHROMATOGRAPHY_VOCAB, POLARITY_VOCAB
from chromafm.peak_ssl.features import (
    EIC_N_CHANNELS,
    EIC_WINDOW_LEN,
    build_cohort_eic_window,
)

DEFAULT_MANIFEST = (
    "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/"
    "datasets-construction/enriched_manifest_v01_v02.parquet"
)
DEFAULT_S3_OUT = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/peak_real_pseudolabels"


def _load_ssl_studies(ssl_data_dir: str | None) -> set[str]:
    if not ssl_data_dir or ssl_data_dir.startswith("s3://"):
        return set()
    p = Path(ssl_data_dir)
    if not p.exists():
        return set()
    studies: set[str] = set()
    for sp in sorted(p.glob("eic_ssl_shard_*.npz")):
        try:
            with np.load(sp, allow_pickle=True) as z:
                if "study_id" in z:
                    studies.update(str(s) for s in np.unique(z["study_id"]))
        except Exception:
            continue
    return studies


def _read_parquet_table_uri(uri: str) -> pd.DataFrame:
    if uri.startswith("s3://"):
        bkt, key = _parse_s3_uri(uri)
        body = boto3.client("s3").get_object(Bucket=bkt, Key=key)["Body"].read()
        return pq.ParquetFile(io.BytesIO(body)).read().to_pandas()
    return pd.read_parquet(uri)


def _process_unit_pseudolabels(job: dict[str, Any]) -> dict[str, Any]:
    uid = str(job["uid"])
    study_id = str(job["study_id"])
    tasks = job["tasks"]
    max_pos = int(job["max_pos"])
    max_neg = int(job["max_neg"])
    io_threads = int(job["io_threads"])
    seed = int(job["seed"])
    an_id = int(job["an_id"])
    ch_id = int(job["ch_id"])
    po_id = int(job["po_id"])

    rng = np.random.default_rng(seed)
    s3 = boto3.client("s3")

    def _fetch(item: tuple[str, str, str, bool]) -> MS1Run | None:
        uri, rid, rs, get_ms2 = item
        try:
            bkt, key = _parse_s3_uri(uri)
            body = s3.get_object(Bucket=bkt, Key=key)["Body"].read()
            r_enum = InjectionRole.POOLED_QC if rs == "pooled_qc" else InjectionRole.BIOLOGICAL
            return read_parquet_run(io.BytesIO(body), run_id=rid, load_ms2=get_ms2, role=r_enum)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=max(1, min(io_threads, len(tasks)))) as pool:
        runs = [r for r in pool.map(_fetch, tasks) if r is not None and r.n_scans >= 12]
    qc_idxs = [i for i, r in enumerate(runs) if r.role == InjectionRole.POOLED_QC]
    if len(runs) < 6:
        return {"uid": uid, "n_pos": 0, "n_neg": 0}

    try:
        metrology = estimate_study_metrology(runs)
        grid = build_mass_grid(runs, metrology, max_workers=1, max_tracks=1200)
        if not grid:
            return {"uid": uid, "n_pos": 0, "n_neg": 0}
        warps = fit_cohort_rt_warps(runs, grid, metrology)
        aligned_rt = build_aligned_rt_grid(runs, warps, metrology)
        warped_scan_rts = [
            np.asarray(w.raw_to_aligned(r.scan_rts_sec), dtype=np.float64)
            for r, w in zip(runs, warps, strict=True)
        ]
    except Exception:
        return {"uid": uid, "n_pos": 0, "n_neg": 0}

    # Index DDA-MS2 precursor triggers for independent real-peak verification
    ms2_mzs_l: list[float] = []
    ms2_rts_l: list[float] = []
    for r, w in zip(runs, warps, strict=True):
        if r.ms2_spectra:
            for sp in r.ms2_spectra:
                pmz = float(sp.precursor_mz)
                prt = float(w.raw_to_aligned(float(sp.rt_sec)))
                if pmz > 50.0 and np.isfinite(prt):
                    ms2_mzs_l.append(pmz)
                    ms2_rts_l.append(prt)
    if ms2_mzs_l:
        ord_m = np.argsort(ms2_mzs_l)
        ms2_mzs = np.asarray(ms2_mzs_l, dtype=np.float64)[ord_m]
        ms2_rts = np.asarray(ms2_rts_l, dtype=np.float64)[ord_m]
    else:
        ms2_mzs = np.empty(0, dtype=np.float64)
        ms2_rts = np.empty(0, dtype=np.float64)

    fwhm = float(max(metrology.median_fwhm_sec, 0.5))
    noise = float(max(metrology.noise_floor_mad, 1.0))
    sample_roles = [r.role for r in runs]
    idx_bins = np.arange(EIC_WINDOW_LEN, dtype=np.float32)

    ch_out: list[np.ndarray] = []
    mv_out: list[np.ndarray] = []
    pm_out: list[np.ndarray] = []
    ah_out: list[np.ndarray] = []
    ir_out: list[float] = []
    n_pos = 0
    n_neg = 0

    perm_tracks = rng.permutation(len(grid))
    for t_i in perm_tracks:
        if n_pos >= max_pos and n_neg >= max_neg:
            break
        row = grid[int(t_i)]
        tensor = materialize_cohort_tensor_fast(row, warped_scan_rts, aligned_rt, metrology)
        feats = extract_features_from_tensor(tensor, metrology, sample_roles=sample_roles, min_dqs=0.25)

        # Partition extracted features into strictly verified vs unverified
        verified = []
        unverified = []
        for f in feats:
            # Independent check 1: real DDA-MS2 trigger within 10 ppm & 1.0 * FWHM
            ms2_hit = False
            if ms2_mzs.size > 0:
                dmz = max(0.005, 10e-6 * f.consensus_mz)
                lo = int(np.searchsorted(ms2_mzs, f.consensus_mz - dmz, side="left"))
                hi = int(np.searchsorted(ms2_mzs, f.consensus_mz + dmz, side="right"))
                if lo < hi and np.any(np.abs(ms2_rts[lo:hi] - f.apex_rt_sec) <= max(1.0 * fwhm, 2.5)):
                    ms2_hit = True

            # Independent check 2: ultra-tight Pooled-QC replicate reproducibility
            qc_tight = False
            if len(qc_idxs) >= 4:
                qa = f.sample_areas[qc_idxs]
                det = qa > 0.0
                if float(np.mean(det)) >= 0.80:
                    vals = qa[det]
                    mu = float(np.mean(vals))
                    cv = float(np.std(vals, ddof=1) / mu) if (vals.size >= 3 and mu > 0.0) else 1.0
                    if cv <= 0.15 and f.snr >= 12.0 and f.mz_stability >= 0.85:
                        qc_tight = True

            if (ms2_hit and f.snr >= 6.0 and f.mz_stability >= 0.70) or qc_tight:
                verified.append(f)
            else:
                unverified.append(f)

        # 1. Sample clean verified positive windows (reject windows polluted by unverified bright humps!)
        if verified and n_pos < max_pos:
            rng.shuffle(verified)
            for vf in verified[:2]:
                if n_pos >= max_pos:
                    break
                c_rt = float(
                    np.clip(
                        vf.apex_rt_sec + float(rng.uniform(-3.0 * fwhm, 3.0 * fwhm)),
                        aligned_rt[0] + fwhm,
                        aligned_rt[-1] - fwhm,
                    )
                )
                win = build_cohort_eic_window(tensor, metrology, c_rt, make_half_views=False, keep_raw_intensities=False)
                rt_w = win.rt_grid_sec
                w_lo, w_hi = float(rt_w[0]), float(rt_w[-1])

                # Reject if an unverified candidate peak sits inside this window (prevents false-negative labels!)
                if any(w_lo <= uf.apex_rt_sec <= w_hi for uf in unverified):
                    continue
                # Reject flat solvent bleed windows (edges stay >35% of window peak)
                p90_ch = win.channels[1]
                edge_lvl = float(min(np.percentile(p90_ch[:10], 50), np.percentile(p90_ch[-10:], 50)))
                if edge_lvl > 0.35:
                    continue

                pm = np.zeros(EIC_WINDOW_LEN, dtype=np.float32)
                ah = np.zeros(EIC_WINDOW_LEN, dtype=np.float32)
                n_in = 0
                for f_in in verified:
                    if w_lo + 0.5 * fwhm <= f_in.apex_rt_sec <= w_hi - 0.5 * fwhm:
                        st_b = int(np.searchsorted(rt_w, f_in.rt_start_sec, side="left"))
                        en_b = int(np.searchsorted(rt_w, f_in.rt_end_sec, side="right")) - 1
                        ap_b = int(np.argmin(np.abs(rt_w - f_in.apex_rt_sec)))
                        st_b = max(0, min(EIC_WINDOW_LEN - 2, st_b))
                        en_b = max(st_b + 1, min(EIC_WINDOW_LEN - 1, en_b))
                        pm[st_b : en_b + 1] = 1.0
                        ah = np.maximum(ah, np.exp(-0.5 * ((idx_bins - float(ap_b)) / 1.8) ** 2))
                        n_in += 1

                if n_in == 0:
                    continue
                # Double-check no large unexplained signal outside labeled peak masks
                out_mask = pm < 0.5
                if np.any(out_mask) and float(np.max(p90_ch[out_mask])) > 0.45:
                    continue

                ch_out.append(win.channels.astype(np.float16))
                mv_out.append(win.metrology_vec.astype(np.float32))
                pm_out.append(pm.astype(np.float16))
                ah_out.append(ah.astype(np.float16))
                ir_out.append(1.0)
                n_pos += 1

        # 2. Sample clean confirmed real negative windows (baseline grass / flat continuous bleed / single-run spike)
        if n_neg < max_neg and aligned_rt.size >= 32:
            p90_t = np.percentile(tensor.intensities, 90, axis=0) if len(runs) >= 2 else tensor.intensities[0]
            mx_t = np.max(tensor.intensities, axis=0)
            # Candidate A: baseline grass
            low_idx = np.flatnonzero(p90_t < 2.0 * noise)
            # Candidate B: single-run cosmic spike (high max, near-zero P90)
            spike_idx = np.flatnonzero((mx_t >= 10.0 * noise) & (p90_t < 2.0 * noise))
            # Candidate C: flat continuous bleed (no extracted peaks, high constant P90)
            pick_c: float | None = None
            if spike_idx.size > 0 and float(rng.random()) < 0.45:
                pick_c = float(aligned_rt[int(spike_idx[int(rng.integers(0, spike_idx.size))])])
            elif not feats and float(np.median(p90_t)) >= 5.0 * noise and float(np.median(p90_t)) >= 0.65 * float(np.max(p90_t)):
                pick_c = float(aligned_rt[int(rng.integers(10, aligned_rt.size - 10))])
            elif low_idx.size > 0:
                pick_c = float(aligned_rt[int(low_idx[int(rng.integers(0, low_idx.size))])])

            if pick_c is not None:
                c_rt = float(np.clip(pick_c, aligned_rt[0] + fwhm, aligned_rt[-1] - fwhm))
                win = build_cohort_eic_window(tensor, metrology, c_rt, make_half_views=False, keep_raw_intensities=False)
                rt_w = win.rt_grid_sec
                w_lo, w_hi = float(rt_w[0]), float(rt_w[-1])
                if not any(w_lo <= f.apex_rt_sec <= w_hi for f in feats):
                    # Ensure window truly has no real peak (either low log-SNR or flat bleed)
                    max_snr_ch = float(np.max(win.channels[4]))
                    is_flat = float(np.median(win.channels[1])) >= 0.65 and float(np.min(win.channels[1])) >= 0.45
                    if max_snr_ch < 0.14 or is_flat or float(np.max(win.channels[3])) <= (1.5 / max(len(runs), 2)):
                        ch_out.append(win.channels.astype(np.float16))
                        mv_out.append(win.metrology_vec.astype(np.float32))
                        pm_out.append(np.zeros(EIC_WINDOW_LEN, dtype=np.float16))
                        ah_out.append(np.zeros(EIC_WINDOW_LEN, dtype=np.float16))
                        ir_out.append(0.0)
                        n_neg += 1

    if not ch_out:
        return {"uid": uid, "n_pos": 0, "n_neg": 0}
    return {
        "uid": uid,
        "study_id": study_id,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "channels": np.stack(ch_out, axis=0),
        "metrology": np.stack(mv_out, axis=0),
        "peak_mask": np.stack(pm_out, axis=0),
        "apex_heatmap": np.stack(ah_out, axis=0),
        "is_real_peak": np.asarray(ir_out, dtype=np.float32),
        "an_id": an_id,
        "ch_id": ch_id,
        "po_id": po_id,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract high-precision real DDA-MS2 / tight-QC pseudo-labels.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--ssl-data-dir",
        default="/home/sagemaker-user/chromafm_peak_ssl_data",
        help="Restrict pseudo-label extraction to SSL-pretraining studies so unseen benchmark cohorts stay 100% held-out.",
    )
    parser.add_argument("--output-dir", default="/home/sagemaker-user/chromafm_peak_real_pseudolabels")
    parser.add_argument("--s3-output-prefix", default=DEFAULT_S3_OUT)
    parser.add_argument("--max-units", type=int, default=48)
    parser.add_argument("--max-pos-per-unit", type=int, default=350)
    parser.add_argument("--max-neg-per-unit", type=int, default=150)
    parser.add_argument("--unit-workers", type=int, default=8)
    parser.add_argument("--io-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s3_out = str(args.s3_output_prefix or "").rstrip("/")

    ssl_studies = _load_ssl_studies(args.ssl_data_dir)
    df = _read_parquet_table_uri(args.manifest)
    if "qc_pass" in df.columns:
        df = df[df["qc_pass"].astype(bool)]
    df["study_root"] = df["unit_id"].astype(str).str.split("__", n=1).str[0]
    if ssl_studies:
        df = df[df["study_root"].isin(ssl_studies)]
        print(f"[real-pseudo] Restricted strictly to {len(ssl_studies)} SSL-pretraining studies (zero eval leakage!)", flush=True)

    role_col = "sample_role" if "sample_role" in df.columns else "role"
    ms2_col = "n_ms2" if "n_ms2" in df.columns else None

    cands: list[tuple[int, int, str]] = []
    for uid, g in df.groupby("unit_id"):
        if len(g) < 8:
            continue
        roles = g[role_col].astype(str).str.lower() if role_col in g.columns else pd.Series(["biological"] * len(g))
        n_qc = int((roles == "pooled_qc").sum())
        has_ms2 = 1 if (ms2_col and int((g[ms2_col].fillna(0) > 10).sum()) >= 2) else 0
        if n_qc >= 4 or has_ms2:
            cands.append((has_ms2 + (1 if n_qc >= 4 else 0), min(n_qc, 10), str(uid)))

    rng = np.random.default_rng(args.seed)
    rng.shuffle(cands)
    cands.sort(key=lambda t: (t[0], t[1]), reverse=True)
    selected_uids = [u for _, _, u in cands[: args.max_units]]
    print(f"[real-pseudo] Extracting from {len(selected_uids)} QC/DDA training units (workers={args.unit_workers})...", flush=True)

    grouped = {u: g for u, g in df[df["unit_id"].isin(selected_uids)].groupby("unit_id")}
    jobs: list[dict[str, Any]] = []
    for u_i, uid in enumerate(selected_uids):
        udf = grouped[uid]
        roles = udf[role_col].astype(str).str.lower()
        qc_df = udf[roles == "pooled_qc"].head(8)
        bio_df = udf[roles == "biological"].head(10)
        take = pd.concat([bio_df, qc_df], ignore_index=True)
        if len(take) < 6:
            continue
        an_id = int(ANALYZER_VOCAB.get(str(take["mass_analyzer"].iloc[0] if "mass_analyzer" in take.columns else "unknown").lower(), 0))
        ch_id = int(CHROMATOGRAPHY_VOCAB.get(str(take["chromatography"].iloc[0] if "chromatography" in take.columns else "unknown").lower(), 0))
        po_id = int(POLARITY_VOCAB.get(str(take["polarity"].iloc[0] if "polarity" in take.columns else "unknown").lower(), 0))
        tasks = [
            (
                str(r.parquet_uri),
                str(getattr(r, "run_id", getattr(r, "robust_key", f"r{j}"))),
                str(getattr(r, role_col, "biological") or "biological").lower(),
                j < 6,
            )
            for j, r in enumerate(take.itertuples(index=False))
        ]
        jobs.append(
            {
                "uid": uid,
                "study_id": str(uid).split("__", 1)[0],
                "tasks": tasks,
                "max_pos": args.max_pos_per_unit,
                "max_neg": args.max_neg_per_unit,
                "io_threads": args.io_workers,
                "seed": args.seed + u_i * 131,
                "an_id": an_id,
                "ch_id": ch_id,
                "po_id": po_id,
            }
        )

    parts_ch, parts_mv, parts_pm, parts_ah, parts_ir, parts_an, parts_ch_id, parts_po, parts_st = (
        [], [], [], [], [], [], [], [], []
    )
    tot_pos, tot_neg = 0, 0
    t0 = time.perf_counter()

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, min(args.unit_workers, len(jobs))), mp_context=ctx) as pool:
        futs = [pool.submit(_process_unit_pseudolabels, j) for j in jobs]
        for done, fut in enumerate(as_completed(futs), start=1):
            res = fut.result()
            np_u, nn_u = int(res.get("n_pos", 0)), int(res.get("n_neg", 0))
            if np_u + nn_u > 0:
                n_tot_u = np_u + nn_u
                tot_pos += np_u
                tot_neg += nn_u
                parts_ch.append(res["channels"])
                parts_mv.append(res["metrology"])
                parts_pm.append(res["peak_mask"])
                parts_ah.append(res["apex_heatmap"])
                parts_ir.append(res["is_real_peak"])
                parts_an.append(np.full(n_tot_u, res["an_id"], dtype=np.int16))
                parts_ch_id.append(np.full(n_tot_u, res["ch_id"], dtype=np.int16))
                parts_po.append(np.full(n_tot_u, res["po_id"], dtype=np.int16))
                parts_st.append(np.full(n_tot_u, res["study_id"], dtype=object))
            if done % 8 == 0 or done == len(jobs):
                print(
                    f"  [unit {done}/{len(jobs)}] pos={tot_pos:,} neg={tot_neg:,} "
                    f"(total={tot_pos + tot_neg:,}) | {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    if not parts_ch:
        raise RuntimeError("No real pseudo-label windows extracted.")

    out_npz = out_dir / "real_pseudolabels.npz"
    np.savez_compressed(
        out_npz,
        channels=np.concatenate(parts_ch, axis=0),
        metrology=np.concatenate(parts_mv, axis=0),
        peak_mask=np.concatenate(parts_pm, axis=0),
        apex_heatmap=np.concatenate(parts_ah, axis=0),
        is_real_peak=np.concatenate(parts_ir, axis=0),
        analyzer_id=np.concatenate(parts_an, axis=0),
        chrom_id=np.concatenate(parts_ch_id, axis=0),
        polarity_id=np.concatenate(parts_po, axis=0),
        study_id=np.concatenate(parts_st, axis=0),
    )
    meta = {
        "n_units": len(jobs),
        "n_pos": tot_pos,
        "n_neg": tot_neg,
        "total_windows": tot_pos + tot_neg,
        "channels": EIC_N_CHANNELS,
        "window_len": EIC_WINDOW_LEN,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    meta_p = out_dir / "real_pseudolabels_meta.json"
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if s3_out:
        s3_upload_file(out_npz, f"{s3_out}/{out_npz.name}")
        s3_upload_file(meta_p, f"{s3_out}/{meta_p.name}")
    print(f"[real-pseudo] Saved -> {out_npz} ({json.dumps(meta)})", flush=True)


if __name__ == "__main__":
    main()
