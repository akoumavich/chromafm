"""Fast 5-unit Phase 1 extraction sanity check streaming directly from S3 ZSTD Parquet (`v0.1.0` + `v0.2.0`).

Validates:
  1. Zero-disk S3 -> `read_parquet_run` speed (ms/run) across Orbitrap MS1, Orbitrap DDA, Q-TOF DDA,
     profile-mode runs, and mwTab-enriched ST studies.
  2. Automatic profile-mode centroiding, metrology calibration (sigma_mz, noise_mad, FWHM),
     consensus feature counts, DQS quality, and paired DDA MS2 attachment rate.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Any

import boto3
import numpy as np
import pandas as pd

from chromafm.corpus.schema import InjectionRole
from chromafm.extractor.io import MS1Run, read_parquet_run
from chromafm.extractor.pipeline import extract_study


def _parse_s3(uri: str) -> tuple[str, str]:
    rest = uri.replace("s3://", "", 1)
    bucket, _, key = rest.partition("/")
    return bucket, key.strip("/")


def _stream_parquet_run(rec: dict[str, Any]) -> tuple[MS1Run, float]:
    t0 = time.perf_counter()
    s3 = boto3.client("s3")
    bucket, key = _parse_s3(str(rec["parquet_uri"]))
    raw_bytes = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    spec_type = str(rec.get("spectrum_type") or "").lower()
    prof_hint: bool | None = True if spec_type == "profile" else (False if spec_type == "centroid" else None)
    role_str = str(rec.get("role") or "biological").lower()
    try:
        role_enum = InjectionRole(role_str)
    except ValueError:
        role_enum = InjectionRole.BIOLOGICAL
    run = read_parquet_run(
        raw_bytes,
        run_id=str(rec["run_id"]),
        load_ms2=True,
        is_profile_hint=prof_hint,
        polarity=str(rec.get("polarity") or "unknown"),
        instrument_model=str(rec.get("instrument_model") or "unknown"),
        mass_analyzer=str(rec.get("analyzer") or "unknown"),
        start_timestamp=rec.get("start_time") or None,
        role=role_enum,
    )
    return run, time.perf_counter() - t0


def _pick_diverse_units(df: pd.DataFrame, max_runs_per_unit: int) -> list[tuple[str, str]]:
    passed = df[df["lc_hrms_pass"]].copy()
    # Keep manageable units (8..80 runs) so selection is representative and fast
    u_counts = passed.groupby("unit_id").size()
    good_units = set(u_counts[(u_counts >= 8) & (u_counts <= 120)].index)
    sub = passed[passed["unit_id"].isin(good_units)]

    picks: list[tuple[str, str]] = []
    used: set[str] = set()

    queries = [
        ("v0.1.0_orbitrap_ms1", (sub["subset_version"] == "0.1.0") & (sub["analyzer"] == "orbitrap") & (sub["repo"] == "MTBLS")),
        ("v0.2.0_orbitrap_dda", (sub["subset_version"] == "0.2.0") & (sub["analyzer"] == "orbitrap") & (sub["n_ms2"] > 200) & (sub["spectrum_type"] == "centroid")),
        ("v0.2.0_qtof_dda", (sub["subset_version"] == "0.2.0") & (sub["analyzer"] == "qtof") & (sub["n_ms2"] > 200)),
        ("v0.2.0_profile_mode", (sub["subset_version"] == "0.2.0") & (sub["spectrum_type"] == "profile")),
        ("st_mwtab_enriched", (sub["repo"] == "ST") & (sub["metadata_enriched_source"] == "mwtab")),
    ]
    for label, mask in queries:
        cand = sub[mask & (~sub["unit_id"].isin(used))]
        if len(cand) == 0:
            continue
        # Prefer units with median file size < 40 MB for snappy validation
        u_med = cand.groupby("unit_id")["parquet_bytes"].median().sort_values()
        chosen = str(u_med.index[min(len(u_med) // 4, len(u_med) - 1)])
        picks.append((label, chosen))
        used.add(chosen)
    return picks


def main() -> None:
    parser = argparse.ArgumentParser(description="5-unit S3 Parquet Phase 1 extraction validation benchmark.")
    parser.add_argument("--manifest", default="/tmp/enriched_manifest_v01_v02.parquet")
    parser.add_argument("--max-runs-per-unit", type=int, default=12)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    df = pd.read_parquet(args.manifest)
    picks = _pick_diverse_units(df, args.max_runs_per_unit)
    print(f"Selected {len(picks)} diverse validation units: {picks}", flush=True)

    results: list[dict[str, Any]] = []
    for label, uid in picks:
        u_df = df[(df["unit_id"] == uid) & df["lc_hrms_pass"]].sort_values("injection_order").head(args.max_runs_per_unit)
        recs = u_df.to_dict(orient="records")
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=min(args.workers, len(recs))) as pool:
            loaded = list(pool.map(_stream_parquet_run, recs))
        runs = [r for r, _ in loaded]
        io_sec = time.perf_counter() - t0
        avg_ms_per_run = 1000.0 * float(np.mean([dt for _, dt in loaded]))
        total_ms2 = sum(len(r.ms2_spectra) for r in runs)
        n_prof = sum(1 for r in runs if r.was_profile)

        t1 = time.perf_counter()
        ext = extract_study(
            runs,
            study_id=uid,
            max_workers=args.workers,
            min_dqs=0.25,
            keep_audit_overlays=False,
        )
        ext_sec = time.perf_counter() - t1

        feats = ext.result.features
        met = ext.result.metrology
        dqs_vals = [f.dqs_score for f in feats]
        n_ms2_linked = len(ext.paired_ms2)
        summary = {
            "category": label,
            "unit_id": uid,
            "n_runs": len(runs),
            "io_wall_sec": round(io_sec, 2),
            "avg_ms_per_run": round(avg_ms_per_run, 1),
            "extract_sec": round(ext_sec, 2),
            "was_profile_runs": n_prof,
            "raw_ms2_spectra": total_ms2,
            "sigma_mz_ppm": round(met.mass_error_ppm_median, 2),
            "noise_mad": round(met.noise_floor_mad, 1),
            "fwhm_sec": round(met.median_fwhm_sec, 2),
            "n_features": len(feats),
            "n_compound_groups": len(ext.groups),
            "dqs_median": round(float(np.median(dqs_vals)), 3) if dqs_vals else 0.0,
            "ms2_attached_features": n_ms2_linked,
            "ms2_attach_pct": round(100.0 * n_ms2_linked / max(1, len(feats)), 1),
        }
        results.append(summary)
        print(f"  [OK] {json.dumps(summary)}", flush=True)

    print(f"\n{'=' * 76}\n5-UNIT PARQUET EXTRACTION SUMMARY\n{'=' * 76}")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
