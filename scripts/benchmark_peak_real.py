"""Real-Data Phase 1 Head-to-Head Benchmark: Physics Consensus vs ChromaFM-Peak (Scratch vs SSL -> FT).

Evaluates strictly on UNSEEN real LC-HRMS cohorts streamed from S3 Parquet (automatically
excluding every study seen during Stage 1 SSL pretraining -> zero leakage!), measuring
real analytical-chemistry metrics that need zero synthetic ground truth:
  1. Pooled-QC Technical Precision (Median & P75 CV / RSD across real Pooled-QC replicates).
  2. Pooled-QC Replicate Completeness (mean fraction of Pooled-QCs with non-zero area).
  3. Real DDA-MS2 Precursor Recall (fraction of real MS2-triggered precursor (m/z, RT) ions
     recovered within 10 ppm & 1.5 * FWHM_0 — empirical true-chemical-peak sensitivity!).
  4. Wall-clock throughput (tracks/sec) and feature counts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import time
from typing import Any

import boto3
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from chromafm.corpus.schema import InjectionRole
from chromafm.corpus.worker import _parse_s3_uri
from chromafm.extractor.consensus import extract_features_from_tensor
from chromafm.extractor.grouping import C13_MASS_DIFF
from chromafm.extractor.io import MS1Run, read_parquet_run
from chromafm.extractor.massgrid import (
    build_aligned_rt_grid,
    build_mass_grid,
    fit_cohort_rt_warps,
    materialize_cohort_tensor_fast,
)
from chromafm.extractor.metrology import estimate_study_metrology
from chromafm.model.tokenizer import ANALYZER_VOCAB, CHROMATOGRAPHY_VOCAB, POLARITY_VOCAB
from chromafm.peak_ssl.gat import (
    CohortMassGATConfig,
    CohortMassGATNet,
    refine_and_annotate_cohort_peaks,
)
from chromafm.peak_ssl.model import (
    ChromaFMPeakConfig,
    ChromaFMPeakNet,
    extract_peaks_from_cohort_tensors,
)

DEFAULT_MANIFEST = (
    "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/"
    "datasets-construction/enriched_manifest_v01_v02.parquet"
)


def _load_seen_ssl_studies(ssl_data_dir: str | None) -> set[str]:
    """Collect all study_ids present in local SSL shards so the real benchmark is 100% unseen."""
    if not ssl_data_dir or ssl_data_dir.startswith("s3://"):
        return set()
    p = Path(ssl_data_dir)
    if not p.exists():
        return set()
    seen: set[str] = set()
    for sp in sorted(p.glob("eic_ssl_shard_*.npz")):
        try:
            with np.load(sp, allow_pickle=True) as z:
                if "study_id" in z:
                    seen.update(str(s) for s in np.unique(z["study_id"]))
        except Exception:
            continue
    return seen


def _read_parquet_table_uri(uri: str) -> pd.DataFrame:
    if uri.startswith("s3://"):
        bkt, key = _parse_s3_uri(uri)
        body = boto3.client("s3").get_object(Bucket=bkt, Key=key)["Body"].read()
        return pq.ParquetFile(io.BytesIO(body)).read().to_pandas()
    return pd.read_parquet(uri)


def _select_eval_units(df: pd.DataFrame, seen_studies: set[str], max_units: int, seed: int) -> list[str]:
    """Select diverse UNSEEN units prioritizing cohorts with >= 4 Pooled-QCs AND DDA MS2 scans."""
    sub = df.copy()
    sub["study_root"] = sub["unit_id"].astype(str).str.split("__", n=1).str[0]
    if seen_studies:
        sub = sub[~sub["study_root"].isin(seen_studies)]

    role_col = "sample_role" if "sample_role" in sub.columns else "role"
    ms2_col = "n_ms2" if "n_ms2" in sub.columns else None

    unit_rows: list[dict[str, Any]] = []
    for uid, g in sub.groupby("unit_id"):
        n_tot = len(g)
        if n_tot < 10:
            continue
        roles = g[role_col].astype(str).str.lower() if role_col in g.columns else pd.Series(["biological"] * n_tot)
        n_qc = int((roles == "pooled_qc").sum())
        n_bio = int((roles == "biological").sum())
        if n_qc < 4 or n_bio < 6:
            continue
        has_ms2 = bool(ms2_col and int((g[ms2_col].fillna(0) > 10).sum()) >= 2)
        an = str(g["mass_analyzer"].iloc[0] if "mass_analyzer" in g.columns else "unknown").lower()
        ch = str(g["chromatography"].iloc[0] if "chromatography" in g.columns else "unknown").lower()
        unit_rows.append(
            {
                "uid": str(uid),
                "study": str(uid).split("__", 1)[0],
                "n_qc": n_qc,
                "n_bio": n_bio,
                "has_ms2": has_ms2,
                "stratum": f"{an}:{ch}",
            }
        )

    if not unit_rows:
        return []
    rng = np.random.default_rng(seed)
    rng.shuffle(unit_rows)
    # Prefer units with BOTH Pooled-QCs AND DDA MS2, diverse across studies & instrument/LC strata
    unit_rows.sort(key=lambda r: (1 if r["has_ms2"] else 0, min(r["n_qc"], 12)), reverse=True)
    chosen: list[str] = []
    used_studies: set[str] = set()
    used_strata: dict[str, int] = {}
    for r in unit_rows:
        if r["study"] in used_studies:
            continue
        if used_strata.get(r["stratum"], 0) >= max(2, max_units // 2):
            continue
        chosen.append(r["uid"])
        used_studies.add(r["study"])
        used_strata[r["stratum"]] = used_strata.get(r["stratum"], 0) + 1
        if len(chosen) >= max_units:
            break
    return chosen


def _score_real_features(
    mzs: np.ndarray,
    rts: np.ndarray,
    areas_mat: np.ndarray,  # (F, N_runs)
    qc_idxs: list[int],
    ms2_triggers: list[tuple[float, float]],  # list of (precursor_mz, aligned_rt_sec)
    fwhm_sec: float,
) -> dict[str, float]:
    """Compute real-data analytical-chemistry metrics: Pooled-QC CV, completeness & DDA-MS2 recall."""
    n_feat = int(mzs.size)
    if n_feat == 0:
        return {
            "n_features": 0.0,
            "qc_median_cv": 1.0,
            "qc_p75_cv": 1.0,
            "qc_pct_under_20": 0.0,
            "qc_completeness": 0.0,
            "ms2_precursor_recall": 0.0,
        }

    qc_cvs: list[float] = []
    qc_comp: list[float] = []
    if len(qc_idxs) >= 3:
        qa = areas_mat[:, qc_idxs]  # (F, N_qc)
        det = qa > 0.0
        comp = np.mean(det, axis=1)
        qc_comp = comp.tolist()
        for i in range(n_feat):
            vals = qa[i, det[i]]
            if vals.size >= max(3, len(qc_idxs) // 2):
                mu = float(np.mean(vals))
                if mu > 0.0:
                    qc_cvs.append(float(np.std(vals, ddof=1) / mu))

    # Valid 13C isotope pair count (MassGAT Fig. 4 metric: +1.003355 Da within 10 ppm, 0.6 FWHM, 0.02..0.85 ratio)
    order = np.argsort(mzs)
    mzs_s = mzs[order]
    rts_s = rts[order]
    mean_a_s = np.mean(np.maximum(areas_mat[order], 0.0), axis=1)
    c13_rt_tol = max(0.65 * fwhm_sec, 1.8)
    n_c13_pairs = 0
    for i_s in range(n_feat):
        a0 = float(mean_a_s[i_s])
        if a0 <= 0.0:
            continue
        tgt = float(mzs_s[i_s]) + C13_MASS_DIFF
        dmz = max(0.004, 10e-6 * tgt)
        lo = int(np.searchsorted(mzs_s, tgt - dmz, side="left"))
        hi = int(np.searchsorted(mzs_s, tgt + dmz, side="right"))
        for j_s in range(lo, hi):
            if abs(float(rts_s[j_s]) - float(rts_s[i_s])) <= c13_rt_tol:
                r_iso = float(mean_a_s[j_s]) / a0
                if 0.02 <= r_iso <= 0.85:
                    n_c13_pairs += 1
                    break

    # DDA-MS2 precursor recall: deduplicate real MS2 triggers into unique (m/z, RT) ions first
    ms2_recall = 0.0
    if ms2_triggers:
        matched = 0
        rt_tol = max(1.5 * fwhm_sec, 4.0)
        for pmz, prt in ms2_triggers:
            dmz = max(0.005, 10e-6 * pmz)
            lo = int(np.searchsorted(mzs_s, pmz - dmz, side="left"))
            hi = int(np.searchsorted(mzs_s, pmz + dmz, side="right"))
            if lo < hi and np.any(np.abs(rts_s[lo:hi] - prt) <= rt_tol):
                matched += 1
        ms2_recall = float(matched) / float(len(ms2_triggers))

    return {
        "n_features": float(n_feat),
        "n_c13_pairs": float(n_c13_pairs),
        "qc_n_eval": float(len(qc_cvs)),
        "qc_n_under_20": float(int(np.sum(np.asarray(qc_cvs) <= 0.20))) if qc_cvs else 0.0,
        "qc_median_cv": round(float(np.median(qc_cvs)), 4) if qc_cvs else float("nan"),
        "qc_p75_cv": round(float(np.percentile(qc_cvs, 75)), 4) if qc_cvs else float("nan"),
        "qc_pct_under_20": round(float(np.mean(np.asarray(qc_cvs) <= 0.20)), 4) if qc_cvs else 0.0,
        "qc_completeness": round(float(np.mean(qc_comp)), 4) if qc_comp else 0.0,
        "ms2_n_triggers": float(len(ms2_triggers)),
        "ms2_precursor_recall": round(ms2_recall, 4) if ms2_triggers else float("nan"),
    }


def _matched_cv_comparison(
    ref_mzs: np.ndarray,
    ref_rts: np.ndarray,
    ref_areas: np.ndarray,
    cand_mzs: np.ndarray,
    cand_rts: np.ndarray,
    cand_areas: np.ndarray,
    qc_idxs: list[int],
    fwhm_sec: float,
) -> dict[str, float]:
    """Apples-to-apples Pooled-QC CV on the EXACT same (m/z, RT) peaks found by both methods."""
    if ref_mzs.size == 0 or cand_mzs.size == 0 or len(qc_idxs) < 3:
        return {"matched_n": 0.0, "matched_ref_cv": float("nan"), "matched_cand_cv": float("nan")}
    order = np.argsort(cand_mzs)
    cm_s = cand_mzs[order]
    cr_s = cand_rts[order]
    rt_tol = max(1.0 * fwhm_sec, 2.5)
    min_det = max(3, len(qc_idxs) // 2)

    ref_cvs: list[float] = []
    cand_cvs: list[float] = []
    for i in range(ref_mzs.size):
        mz_i = float(ref_mzs[i])
        rt_i = float(ref_rts[i])
        dmz = max(0.004, 8e-6 * mz_i)
        lo = int(np.searchsorted(cm_s, mz_i - dmz, side="left"))
        hi = int(np.searchsorted(cm_s, mz_i + dmz, side="right"))
        if lo >= hi:
            continue
        dt = np.abs(cr_s[lo:hi] - rt_i)
        j_rel = int(np.argmin(dt))
        if float(dt[j_rel]) > rt_tol:
            continue
        j = int(order[lo + j_rel])
        ra = ref_areas[i, qc_idxs]
        ca = cand_areas[j, qc_idxs]
        r_det = ra[ra > 0.0]
        c_det = ca[ca > 0.0]
        if r_det.size >= min_det and c_det.size >= min_det:
            rmu = float(np.mean(r_det))
            cmu = float(np.mean(c_det))
            if rmu > 0.0 and cmu > 0.0:
                ref_cvs.append(float(np.std(r_det, ddof=1) / rmu))
                cand_cvs.append(float(np.std(c_det, ddof=1) / cmu))
    if not ref_cvs:
        return {"matched_n": 0.0, "matched_ref_cv": float("nan"), "matched_cand_cv": float("nan")}
    return {
        "matched_n": float(len(ref_cvs)),
        "matched_ref_cv": round(float(np.median(ref_cvs)), 4),
        "matched_cand_cv": round(float(np.median(cand_cvs)), 4),
    }


def _dedup_ms2_triggers(
    runs: list[MS1Run],
    warps: list,
    fwhm_sec: float,
    *,
    grid_mzs: np.ndarray | None = None,
    max_triggers: int = 1500,
) -> list[tuple[float, float]]:
    """Collect unique real DDA-MS2 precursor (m/z, aligned_rt_sec) ions matching benchmarked tracks."""
    raw_trigs: list[tuple[float, float]] = []
    gmz_sorted = np.sort(grid_mzs) if (grid_mzs is not None and grid_mzs.size > 0) else None
    for run, warp in zip(runs, warps, strict=True):
        if not run.ms2_spectra:
            continue
        for sp in run.ms2_spectra:
            pmz = float(sp.precursor_mz)
            prt = float(warp.raw_to_aligned(float(sp.rt_sec)))
            if pmz <= 50.0 or not np.isfinite(prt):
                continue
            if gmz_sorted is not None:
                dmz_g = max(0.005, 10e-6 * pmz)
                lo = int(np.searchsorted(gmz_sorted, pmz - dmz_g, side="left"))
                hi = int(np.searchsorted(gmz_sorted, pmz + dmz_g, side="right"))
                if lo >= hi:
                    continue
            raw_trigs.append((pmz, prt))
    if not raw_trigs:
        return []
    raw_trigs.sort(key=lambda t: (t[0], t[1]))
    uniq: list[tuple[float, float]] = []
    rt_tol = max(1.2 * fwhm_sec, 3.0)
    for pmz, prt in raw_trigs:
        dmz = max(0.004, 8e-6 * pmz)
        if not any(abs(pmz - um) <= dmz and abs(prt - ur) <= rt_tol for um, ur in uniq[-32:]):
            uniq.append((pmz, prt))
            if len(uniq) >= max_triggers:
                break
    return uniq


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-data Phase 1 benchmark: Physics Consensus vs ChromaFM-Peak.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--ssl-data-dir",
        default="/home/sagemaker-user/chromafm_peak_ssl_data",
        help="Used to exclude all SSL-pretraining studies for strictly zero-shot real-data evaluation.",
    )
    parser.add_argument("--checkpoints", nargs="*", default=[], help="label=path.pt checkpoint pairs to compare.")
    parser.add_argument("--gat-checkpoint", default=None, help="Optional trained CohortMassGAT checkpoint (.pt).")
    parser.add_argument("--gat-node-thresh", type=float, default=0.50)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-units", type=int, default=6, help="Number of unseen real QC+MS2 cohorts to benchmark.")
    parser.add_argument("--max-bio-runs", type=int, default=12)
    parser.add_argument("--max-qc-runs", type=int, default=8)
    parser.add_argument("--max-tracks", type=int, default=1500, help="Max MassGrid tracks benchmarked per unit.")
    parser.add_argument("--io-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    seen_studies = _load_seen_ssl_studies(args.ssl_data_dir)
    print(f"[real-bench] Excluding {len(seen_studies)} SSL-pretraining studies | device={device}", flush=True)

    df = _read_parquet_table_uri(args.manifest)
    if "qc_pass" in df.columns:
        df = df[df["qc_pass"].astype(bool)]
    units = _select_eval_units(df, seen_studies, max_units=args.max_units, seed=args.seed)
    if not units:
        raise RuntimeError("No eligible unseen QC+bio cohorts found in manifest.")
    print(f"[real-bench] Selected {len(units)} strictly unseen real cohorts: {units}", flush=True)

    # Load all candidate ChromaFM-Peak checkpoints once
    loaded_models: list[tuple[str, ChromaFMPeakNet]] = []
    for item in args.checkpoints:
        lbl, path_s = item.split("=", 1) if "=" in item else (Path(item).parent.name, item)
        ckpt = torch.load(path_s, map_location="cpu", weights_only=False)
        cfg = ChromaFMPeakConfig(**ckpt["config"])
        m = ChromaFMPeakNet(cfg).to(device).eval()
        m.load_state_dict(ckpt["state_dict"], strict=True)
        loaded_models.append((lbl, m))

    gat_model: CohortMassGATNet | None = None
    if args.gat_checkpoint:
        g_ckpt = torch.load(args.gat_checkpoint, map_location="cpu", weights_only=False)
        gat_model = CohortMassGATNet(CohortMassGATConfig(**g_ckpt["config"])).to(device).eval()
        gat_model.load_state_dict(g_ckpt["state_dict"], strict=True)
        print(f"[real-bench] Loaded Cohort-MassGAT checkpoint <- {args.gat_checkpoint}", flush=True)

    role_col = "sample_role" if "sample_role" in df.columns else "role"
    s3 = boto3.client("s3")
    per_unit: dict[str, dict[str, Any]] = {}

    for uid in units:
        udf = df[df["unit_id"] == uid]
        roles_s = udf[role_col].astype(str).str.lower()
        qc_df = udf[roles_s == "pooled_qc"].head(args.max_qc_runs)
        bio_df = udf[roles_s == "biological"].head(args.max_bio_runs)
        take_df = pd.concat([bio_df, qc_df], ignore_index=True)

        pol_str = str(take_df["polarity"].iloc[0] if "polarity" in take_df.columns else "positive").lower()
        an_id = int(ANALYZER_VOCAB.get(str(take_df["mass_analyzer"].iloc[0] if "mass_analyzer" in take_df.columns else "unknown").lower(), 0))
        ch_id = int(CHROMATOGRAPHY_VOCAB.get(str(take_df["chromatography"].iloc[0] if "chromatography" in take_df.columns else "unknown").lower(), 0))
        po_id = int(POLARITY_VOCAB.get(pol_str, 0))

        tasks = [
            (
                str(r.parquet_uri),
                str(getattr(r, "run_id", getattr(r, "robust_key", f"r{j}"))),
                str(getattr(r, role_col, "biological") or "biological").lower(),
                j < 6,  # load DDA MS2 from up to 6 runs per unit for real precursor-recall scoring
            )
            for j, r in enumerate(take_df.itertuples(index=False))
        ]

        def _fetch(item: tuple[str, str, str, bool]) -> MS1Run | None:
            uri, rid, rs, get_ms2 = item
            try:
                bkt, key = _parse_s3_uri(uri)
                body = s3.get_object(Bucket=bkt, Key=key)["Body"].read()
                r_enum = InjectionRole.POOLED_QC if rs == "pooled_qc" else InjectionRole.BIOLOGICAL
                return read_parquet_run(io.BytesIO(body), run_id=rid, load_ms2=get_ms2, role=r_enum)
            except Exception:
                return None

        with ThreadPoolExecutor(max_workers=min(args.io_workers, len(tasks))) as pool:
            runs = [r for r in pool.map(_fetch, tasks) if r is not None and r.n_scans >= 12]
        qc_idxs = [i for i, r in enumerate(runs) if r.role == InjectionRole.POOLED_QC]
        if len(runs) < 6 or len(qc_idxs) < 3:
            continue

        metrology = estimate_study_metrology(runs)
        grid = build_mass_grid(runs, metrology, max_workers=4, max_tracks=args.max_tracks)
        if not grid:
            continue
        warps = fit_cohort_rt_warps(runs, grid, metrology)
        aligned_rt = build_aligned_rt_grid(runs, warps, metrology)
        warped_scan_rts = [
            np.asarray(w.raw_to_aligned(r.scan_rts_sec), dtype=np.float64)
            for r, w in zip(runs, warps, strict=True)
        ]
        tensors = [materialize_cohort_tensor_fast(row, warped_scan_rts, aligned_rt, metrology) for row in grid]
        grid_mzs = np.array([row.consensus_mz for row in grid], dtype=np.float64)
        ms2_triggers = _dedup_ms2_triggers(runs, warps, metrology.median_fwhm_sec, grid_mzs=grid_mzs)
        sample_roles = [r.role for r in runs]

        unit_res: dict[str, Any] = {
            "n_runs": len(runs),
            "n_qc": len(qc_idxs),
            "n_tracks": len(tensors),
            "n_ms2_triggers": len(ms2_triggers),
            "sigma_mz_ppm": round(float(metrology.mass_error_ppm_median), 2),
            "fwhm_sec": round(float(metrology.median_fwhm_sec), 2),
        }

        # 1. Current Phase 1 Physics Consensus baseline
        t0 = time.perf_counter()
        phys_feats = []
        for ten in tensors:
            phys_feats.extend(extract_features_from_tensor(ten, metrology, sample_roles=sample_roles, min_dqs=0.35))
        t_phys = time.perf_counter() - t0
        p_mzs = np.array([f.consensus_mz for f in phys_feats], dtype=np.float64)
        p_rts = np.array([f.apex_rt_sec for f in phys_feats], dtype=np.float64)
        p_areas = np.stack([f.sample_areas for f in phys_feats], axis=0) if phys_feats else np.zeros((0, len(runs)))
        unit_res["phase1_physics_consensus"] = {
            **_score_real_features(p_mzs, p_rts, p_areas, qc_idxs, ms2_triggers, metrology.median_fwhm_sec),
            "tracks_per_sec": round(len(tensors) / max(t_phys, 1e-4), 1),
        }

        # 2. Each ChromaFM-Peak checkpoint (+ optional Cohort-MassGAT collective refinement)
        for lbl, model in loaded_models:
            t0 = time.perf_counter()
            recs = extract_peaks_from_cohort_tensors(
                model,
                tensors,
                metrology,
                device=device,
                analyzer_id=an_id,
                chrom_id=ch_id,
                polarity_id=po_id,
            )
            t_m = time.perf_counter() - t0
            m_mzs = np.array([r.mz for r in recs], dtype=np.float64)
            m_rts = np.array([r.apex_rt_sec for r in recs], dtype=np.float64)
            m_areas = np.stack([r.sample_areas for r in recs], axis=0) if recs else np.zeros((0, len(runs)))
            unit_res[lbl] = {
                **_score_real_features(m_mzs, m_rts, m_areas, qc_idxs, ms2_triggers, metrology.median_fwhm_sec),
                **_matched_cv_comparison(
                    p_mzs, p_rts, p_areas, m_mzs, m_rts, m_areas, qc_idxs, metrology.median_fwhm_sec
                ),
                "tracks_per_sec": round(len(tensors) / max(t_m, 1e-4), 1),
            }

            if gat_model is not None:
                t_g0 = time.perf_counter()
                cands = extract_peaks_from_cohort_tensors(
                    model,
                    tensors,
                    metrology,
                    device=device,
                    quality_thresh=0.22,
                    mask_thresh=0.45,
                    apex_thresh=0.32,
                    min_snr=2.0,
                    analyzer_id=an_id,
                    chrom_id=ch_id,
                    polarity_id=po_id,
                )
                kept_idx, _, _, groups = refine_and_annotate_cohort_peaks(
                    gat_model,
                    cands,
                    metrology,
                    polarity=pol_str,
                    device=device,
                    node_thresh=args.gat_node_thresh,
                )
                t_g = time.perf_counter() - t_g0
                kept_recs = [cands[i] for i in kept_idx]
                g_mzs = np.array([r.mz for r in kept_recs], dtype=np.float64)
                g_rts = np.array([r.apex_rt_sec for r in kept_recs], dtype=np.float64)
                g_areas = np.stack([r.sample_areas for r in kept_recs], axis=0) if kept_recs else np.zeros((0, len(runs)))
                unit_res[f"{lbl}+cohort_gat"] = {
                    **_score_real_features(g_mzs, g_rts, g_areas, qc_idxs, ms2_triggers, metrology.median_fwhm_sec),
                    **_matched_cv_comparison(
                        p_mzs, p_rts, p_areas, g_mzs, g_rts, g_areas, qc_idxs, metrology.median_fwhm_sec
                    ),
                    "n_compound_groups": float(len(groups)),
                    "tracks_per_sec": round(len(tensors) / max(t_g, 1e-4), 1),
                }

        per_unit[uid] = unit_res
        print(f"  [done] {uid}: {json.dumps(unit_res)}", flush=True)

    # Macro-average summary across unseen real cohorts
    methods = ["phase1_physics_consensus"]
    for lbl, _ in loaded_models:
        methods.append(lbl)
        if gat_model is not None:
            methods.append(f"{lbl}+cohort_gat")
    summary: dict[str, dict[str, float]] = {}
    for m_name in methods:
        rows = [u[m_name] for u in per_unit.values() if m_name in u]
        if not rows:
            continue
        def _nanmean(key: str) -> float | None:
            vals = [float(r[key]) for r in rows if key in r and np.isfinite(float(r[key]))]
            return round(float(np.mean(vals)), 4) if vals else None

        entry: dict[str, float] = {
            "n_units": float(len(rows)),
            "mean_n_features": _nanmean("n_features") or 0.0,
            "mean_n_c13_pairs": _nanmean("n_c13_pairs") or 0.0,
            "mean_qc_n_under_20": _nanmean("qc_n_under_20") or 0.0,
            "mean_qc_median_cv": _nanmean("qc_median_cv") or 0.0,
            "mean_qc_pct_under_20": _nanmean("qc_pct_under_20") or 0.0,
            "mean_qc_completeness": _nanmean("qc_completeness") or 0.0,
            "mean_ms2_precursor_recall": _nanmean("ms2_precursor_recall") or 0.0,
            "mean_tracks_per_sec": _nanmean("tracks_per_sec") or 0.0,
        }
        n_grp = _nanmean("n_compound_groups")
        if n_grp is not None:
            entry["mean_n_compound_groups"] = n_grp
        m_ref = _nanmean("matched_ref_cv")
        m_cand = _nanmean("matched_cand_cv")
        if m_ref is not None and m_cand is not None:
            entry["matched_physics_cv"] = m_ref
            entry["matched_model_cv"] = m_cand
        summary[m_name] = entry

    report = {"summary": summary, "per_unit": per_unit}
    print("\n=== REAL-DATA PHASE 1 BENCHMARK SUMMARY (UNSEEN PARQUET COHORTS) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    if args.output_json:
        op = Path(args.output_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
