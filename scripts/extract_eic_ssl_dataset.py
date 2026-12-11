"""Stream diverse raw Parquet cohorts from S3 and build unlabeled Half-Cohort EIC SSL shards.

Produces compact float16 `.npz` shards of `(half_a, half_b, metrology_vec, analyzer_id, chrom_id, polarity_id)`
across diverse instruments (Orbitrap, Q-TOF, timsTOF), chromatographies (RP, HILIC), and polarities
for Stage 1 ChromaFM-Peak self-supervised pretraining (zero labels needed!).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import time

import boto3
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from chromafm.corpus.worker import _parse_s3_uri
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
    METROLOGY_DIM,
    extract_candidate_windows_from_tensor,
)

DEFAULT_MANIFEST = (
    "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/"
    "datasets-construction/enriched_manifest_v01_v02.parquet"
)


def _read_parquet_table_uri(uri: str) -> pd.DataFrame:
    if uri.startswith("s3://"):
        bkt, key = _parse_s3_uri(uri)
        body = boto3.client("s3").get_object(Bucket=bkt, Key=key)["Body"].read()
        return pq.ParquetFile(io.BytesIO(body)).read().to_pandas()
    return pd.read_parquet(uri)


def _download_and_read_run(args: tuple[str, str, str]) -> MS1Run | None:
    uri, run_id, role = args
    try:
        bkt, key = _parse_s3_uri(uri)
        body = boto3.client("s3").get_object(Bucket=bkt, Key=key)["Body"].read()
        return read_parquet_run(io.BytesIO(body), run_id=run_id, role=role)
    except Exception:
        return None


def _select_diverse_units(df: pd.DataFrame, max_units: int, min_runs: int, seed: int) -> list[str]:
    """Stratified selection across (repo, mass_analyzer, chromatography, polarity) for broad SSL coverage."""
    rng = np.random.default_rng(seed)
    counts = df.groupby("unit_id").size()
    valid_units = counts[counts >= min_runs].index.tolist()
    sub = df[df["unit_id"].isin(valid_units)]
    meta = sub.groupby("unit_id").first().reset_index()

    # Stratify by (mass_analyzer, chromatography, polarity) so Orbitrap/Q-TOF/HILIC/RP are all well-represented
    strata: dict[tuple[str, str, str], list[str]] = {}
    for row in meta.itertuples(index=False):
        key = (
            str(getattr(row, "mass_analyzer", "unknown") or "unknown").lower(),
            str(getattr(row, "chromatography", "unknown") or "unknown").lower(),
            str(getattr(row, "polarity", "unknown") or "unknown").lower(),
        )
        strata.setdefault(key, []).append(str(row.unit_id))
    for k in strata:
        rng.shuffle(strata[k])

    selected: list[str] = []
    keys = sorted(strata.keys())
    while len(selected) < max_units:
        added = False
        for k in keys:
            if strata[k]:
                selected.append(strata[k].pop())
                added = True
                if len(selected) >= max_units:
                    break
        if not added:
            break
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract unlabeled Half-Cohort EIC windows for ChromaFM-Peak SSL.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, help="Path or s3:// URI to enriched manifest parquet.")
    parser.add_argument("--output-dir", default="/tmp/chromafm_peak_ssl_data", help="Local directory for .npz shards.")
    parser.add_argument("--max-units", type=int, default=200, help="Number of diverse LC-HRMS units to sample.")
    parser.add_argument("--runs-per-unit", type=int, default=16, help="Max runs streamed per unit (must be >= 6).")
    parser.add_argument("--windows-per-unit", type=int, default=1200, help="Max EIC windows sampled per unit.")
    parser.add_argument("--io-workers", type=int, default=12, help="Parallel S3 Parquet reader threads.")
    parser.add_argument("--shard-size", type=int, default=32768, help="Windows per saved .npz shard.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print(f"[peak-ssl-data] Loading manifest {args.manifest}...", flush=True)
    df = _read_parquet_table_uri(args.manifest)
    if "qc_pass" in df.columns:
        df = df[df["qc_pass"].astype(bool)]
    if "sample_role" in df.columns:
        df = df[df["sample_role"].astype(str).str.lower() != "blank"]

    units = _select_diverse_units(df, max_units=args.max_units, min_runs=6, seed=args.seed)
    print(f"[peak-ssl-data] Selected {len(units)} diverse LC-HRMS units (runs/unit<={args.runs_per_unit})", flush=True)

    buf_a: list[np.ndarray] = []
    buf_b: list[np.ndarray] = []
    buf_m: list[np.ndarray] = []
    buf_an: list[int] = []
    buf_ch: list[int] = []
    buf_po: list[int] = []
    buf_study: list[str] = []
    shard_idx = 0
    total_windows = 0
    t0 = time.perf_counter()

    def _flush_shard(force: bool = False) -> None:
        nonlocal shard_idx, total_windows
        if not buf_a or (not force and len(buf_a) < args.shard_size):
            return
        sp = out_dir / f"eic_ssl_shard_{shard_idx:04d}.npz"
        np.savez_compressed(
            sp,
            half_a=np.stack(buf_a, axis=0).astype(np.float16),
            half_b=np.stack(buf_b, axis=0).astype(np.float16),
            metrology=np.stack(buf_m, axis=0).astype(np.float32),
            analyzer_id=np.asarray(buf_an, dtype=np.int16),
            chrom_id=np.asarray(buf_ch, dtype=np.int16),
            polarity_id=np.asarray(buf_po, dtype=np.int16),
            study_id=np.asarray(buf_study, dtype=object),
        )
        total_windows += len(buf_a)
        print(
            f"  [shard {shard_idx:04d}] Saved {len(buf_a):,} windows -> {sp.name} "
            f"(total={total_windows:,}, elapsed={time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        buf_a.clear()
        buf_b.clear()
        buf_m.clear()
        buf_an.clear()
        buf_ch.clear()
        buf_po.clear()
        buf_study.clear()
        shard_idx += 1

    grouped = {u: g for u, g in df[df["unit_id"].isin(units)].groupby("unit_id")}
    for u_i, uid in enumerate(units, start=1):
        udf = grouped.get(uid)
        if udf is None or len(udf) < 6:
            continue
        if len(udf) > args.runs_per_unit:
            idx_take = np.linspace(0, len(udf) - 1, args.runs_per_unit, dtype=int)
            udf = udf.iloc[idx_take]

        an_str = str(udf["mass_analyzer"].iloc[0] if "mass_analyzer" in udf.columns else "unknown").lower()
        ch_str = str(udf["chromatography"].iloc[0] if "chromatography" in udf.columns else "unknown").lower()
        po_str = str(udf["polarity"].iloc[0] if "polarity" in udf.columns else "unknown").lower()
        an_id = int(ANALYZER_VOCAB.get(an_str, 0))
        ch_id = int(CHROMATOGRAPHY_VOCAB.get(ch_str, 0))
        po_id = int(POLARITY_VOCAB.get(po_str, 0))
        study_id = str(uid).split("__", 1)[0]

        tasks = [
            (
                str(r.parquet_uri),
                str(getattr(r, "run_id", getattr(r, "robust_key", f"r{j}"))),
                str(getattr(r, "sample_role", "biological") or "biological"),
            )
            for j, r in enumerate(udf.itertuples(index=False))
        ]
        with ThreadPoolExecutor(max_workers=min(args.io_workers, len(tasks))) as pool:
            runs = [r for r in pool.map(_download_and_read_run, tasks) if r is not None and r.n_scans >= 12]
        if len(runs) < 6:
            continue

        try:
            metrology = estimate_study_metrology(runs)
            min_pres = max(2, len(runs) // 4)
            grid = [
                row
                for row in build_mass_grid(runs, metrology, max_workers=min(4, args.io_workers))
                if row.n_runs_present >= min_pres
            ]
            if not grid:
                continue
            warps = fit_cohort_rt_warps(runs, grid, metrology)
            aligned_rt = build_aligned_rt_grid(runs, warps, metrology)
            warped_scan_rts = [
                np.asarray(w.raw_to_aligned(r.scan_rts_sec), dtype=np.float64)
                for r, w in zip(runs, warps, strict=True)
            ]
        except Exception as exc:
            print(f"  [skip] {uid}: {type(exc).__name__}: {exc}", flush=True)
            continue

        # Sample tracks spanning full dynamic range (bright + medium + weak tracks!)
        n_tracks = len(grid)
        max_tracks = max(200, args.windows_per_unit // 2)
        if n_tracks > max_tracks:
            pick_t = rng.choice(n_tracks, size=max_tracks, replace=False)
            tracks = [grid[int(k)] for k in pick_t]
        else:
            tracks = grid

        unit_added = 0
        for row in tracks:
            if unit_added >= args.windows_per_unit:
                break
            tensor = materialize_cohort_tensor_fast(row, warped_scan_rts, aligned_rt, metrology)
            wins = extract_candidate_windows_from_tensor(
                tensor,
                metrology,
                max_windows=3,
                include_noise_windows=True,
                make_half_views=True,
                rng=rng,
            )
            for w in wins:
                if w.half_a is None or w.half_b is None:
                    continue
                if w.half_a.shape != (EIC_N_CHANNELS, EIC_WINDOW_LEN):
                    continue
                buf_a.append(w.half_a)
                buf_b.append(w.half_b)
                buf_m.append(w.metrology_vec)
                buf_an.append(an_id)
                buf_ch.append(ch_id)
                buf_po.append(po_id)
                buf_study.append(study_id)
                unit_added += 1
                if len(buf_a) >= args.shard_size:
                    _flush_shard()
                if unit_added >= args.windows_per_unit:
                    break

        if u_i % 10 == 0 or u_i == len(units):
            print(
                f"  [unit {u_i}/{len(units)}] {uid}: +{unit_added} windows | "
                f"buffer={len(buf_a):,} | saved={total_windows:,} | {time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    _flush_shard(force=True)
    meta = {
        "n_units_requested": len(units),
        "n_shards": shard_idx,
        "total_windows": total_windows,
        "channels": EIC_N_CHANNELS,
        "window_len": EIC_WINDOW_LEN,
        "metrology_dim": METROLOGY_DIM,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "ssl_dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[peak-ssl-data] Done: {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
