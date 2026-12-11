"""Stream diverse raw Parquet cohorts from S3 and build reusable Half-Cohort EIC SSL shards.

Fast parallel unit-level extractor (~3-6 min for 180 units on ml.g6.12xlarge):
  - Processes `--unit-workers` (default 8) cohorts concurrently across CPU cores.
  - Reads MS1-only (`load_ms2=False`) with per-worker pooled S3 connections (3x faster I/O).
  - Writes compact float16 `.npz` shards locally AND optionally uploads every shard + metadata
    to `--s3-output-prefix` for permanent reuse across runs and instances.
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
DEFAULT_S3_OUT = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/peak_ssl_data"


def _read_parquet_table_uri(uri: str) -> pd.DataFrame:
    if uri.startswith("s3://"):
        bkt, key = _parse_s3_uri(uri)
        body = boto3.client("s3").get_object(Bucket=bkt, Key=key)["Body"].read()
        return pq.ParquetFile(io.BytesIO(body)).read().to_pandas()
    return pd.read_parquet(uri)


def _select_diverse_units(df: pd.DataFrame, max_units: int, min_runs: int, seed: int) -> list[str]:
    """Stratified selection across (mass_analyzer, chromatography, polarity) for broad SSL coverage."""
    rng = np.random.default_rng(seed)
    counts = df.groupby("unit_id").size()
    valid_units = counts[counts >= min_runs].index.tolist()
    sub = df[df["unit_id"].isin(valid_units)]
    meta = sub.groupby("unit_id").first().reset_index()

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


def _process_one_unit_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Worker: download MS1-only Parquet runs for 1 unit, align MassGrid, and extract Half-Cohort EICs."""
    uid = str(job["uid"])
    study_id = str(job["study_id"])
    tasks = job["tasks"]
    windows_per_unit = int(job["windows_per_unit"])
    io_threads = int(job["io_threads"])
    seed = int(job["seed"])
    an_id = int(job["an_id"])
    ch_id = int(job["ch_id"])
    po_id = int(job["po_id"])

    rng = np.random.default_rng(seed)
    s3 = boto3.client("s3")

    def _fetch(item: tuple[str, str, str]) -> MS1Run | None:
        uri, run_id, role_s = item
        try:
            bkt, key = _parse_s3_uri(uri)
            body = s3.get_object(Bucket=bkt, Key=key)["Body"].read()
            role_enum = InjectionRole.POOLED_QC if role_s == "pooled_qc" else InjectionRole.BIOLOGICAL
            return read_parquet_run(io.BytesIO(body), run_id=run_id, load_ms2=False, role=role_enum)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=max(1, min(io_threads, len(tasks)))) as pool:
        runs = [r for r in pool.map(_fetch, tasks) if r is not None and r.n_scans >= 12]
    if len(runs) < 6:
        return {"uid": uid, "n": 0, "status": "too_few_runs"}

    try:
        metrology = estimate_study_metrology(runs)
        min_pres = max(2, len(runs) // 4)
        grid = [
            row
            for row in build_mass_grid(runs, metrology, max_workers=1)
            if row.n_runs_present >= min_pres
        ]
        if not grid:
            return {"uid": uid, "n": 0, "status": "empty_grid"}
        warps = fit_cohort_rt_warps(runs, grid, metrology)
        aligned_rt = build_aligned_rt_grid(runs, warps, metrology)
        warped_scan_rts = [
            np.asarray(w.raw_to_aligned(r.scan_rts_sec), dtype=np.float64)
            for r, w in zip(runs, warps, strict=True)
        ]
    except Exception as exc:
        return {"uid": uid, "n": 0, "status": f"err:{type(exc).__name__}"}

    n_tracks = len(grid)
    max_tracks = max(200, windows_per_unit // 2)
    if n_tracks > max_tracks:
        pick_t = rng.choice(n_tracks, size=max_tracks, replace=False)
        tracks = [grid[int(k)] for k in pick_t]
    else:
        tracks = grid

    a_list: list[np.ndarray] = []
    b_list: list[np.ndarray] = []
    m_list: list[np.ndarray] = []
    for row in tracks:
        if len(a_list) >= windows_per_unit:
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
            a_list.append(w.half_a.astype(np.float16))
            b_list.append(w.half_b.astype(np.float16))
            m_list.append(w.metrology_vec.astype(np.float32))
            if len(a_list) >= windows_per_unit:
                break

    if not a_list:
        return {"uid": uid, "n": 0, "status": "zero_windows"}

    return {
        "uid": uid,
        "study_id": study_id,
        "n": len(a_list),
        "status": "ok",
        "half_a": np.stack(a_list, axis=0),
        "half_b": np.stack(b_list, axis=0),
        "metrology": np.stack(m_list, axis=0),
        "an_id": an_id,
        "ch_id": ch_id,
        "po_id": po_id,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast parallel Half-Cohort EIC SSL extractor with S3 persistence.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, help="Path or s3:// URI to enriched manifest parquet.")
    parser.add_argument(
        "--output-dir",
        default="/home/sagemaker-user/chromafm_peak_ssl_data",
        help="Persistent local directory for .npz shards.",
    )
    parser.add_argument(
        "--s3-output-prefix",
        default=DEFAULT_S3_OUT,
        help="Optional s3:// prefix to mirror every shard + metadata for permanent reuse (pass '' to disable).",
    )
    parser.add_argument("--max-units", type=int, default=180, help="Number of diverse LC-HRMS units to sample.")
    parser.add_argument("--runs-per-unit", type=int, default=16, help="Max runs streamed per unit (must be >= 6).")
    parser.add_argument("--windows-per-unit", type=int, default=1200, help="Max EIC windows sampled per unit.")
    parser.add_argument("--unit-workers", type=int, default=8, help="Concurrent unit worker processes.")
    parser.add_argument("--io-workers", type=int, default=4, help="S3 download threads per unit worker.")
    parser.add_argument("--shard-size", type=int, default=32768, help="Windows per saved .npz shard.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s3_out = str(args.s3_output_prefix or "").rstrip("/")

    print(f"[peak-ssl-data] Loading manifest {args.manifest}...", flush=True)
    df = _read_parquet_table_uri(args.manifest)
    if "qc_pass" in df.columns:
        df = df[df["qc_pass"].astype(bool)]
    if "sample_role" in df.columns:
        df = df[df["sample_role"].astype(str).str.lower() != "blank"]

    units = _select_diverse_units(df, max_units=args.max_units, min_runs=6, seed=args.seed)
    print(
        f"[peak-ssl-data] Selected {len(units)} diverse LC-HRMS units "
        f"(unit_workers={args.unit_workers}, io_threads/unit={args.io_workers}, s3_out={s3_out or 'local-only'})",
        flush=True,
    )

    grouped = {u: g for u, g in df[df["unit_id"].isin(units)].groupby("unit_id")}
    jobs: list[dict[str, Any]] = []
    for u_i, uid in enumerate(units):
        udf = grouped.get(uid)
        if udf is None or len(udf) < 6:
            continue
        if len(udf) > args.runs_per_unit:
            idx_take = np.linspace(0, len(udf) - 1, args.runs_per_unit, dtype=int)
            udf = udf.iloc[idx_take]
        an_str = str(udf["mass_analyzer"].iloc[0] if "mass_analyzer" in udf.columns else "unknown").lower()
        ch_str = str(udf["chromatography"].iloc[0] if "chromatography" in udf.columns else "unknown").lower()
        po_str = str(udf["polarity"].iloc[0] if "polarity" in udf.columns else "unknown").lower()
        tasks = [
            (
                str(r.parquet_uri),
                str(getattr(r, "run_id", getattr(r, "robust_key", f"r{j}"))),
                str(getattr(r, "sample_role", "biological") or "biological").lower(),
            )
            for j, r in enumerate(udf.itertuples(index=False))
        ]
        jobs.append(
            {
                "uid": uid,
                "study_id": str(uid).split("__", 1)[0],
                "tasks": tasks,
                "windows_per_unit": args.windows_per_unit,
                "io_threads": args.io_workers,
                "seed": args.seed + u_i * 97,
                "an_id": int(ANALYZER_VOCAB.get(an_str, 0)),
                "ch_id": int(CHROMATOGRAPHY_VOCAB.get(ch_str, 0)),
                "po_id": int(POLARITY_VOCAB.get(po_str, 0)),
            }
        )

    buf_a: list[np.ndarray] = []
    buf_b: list[np.ndarray] = []
    buf_m: list[np.ndarray] = []
    buf_an: list[np.ndarray] = []
    buf_ch: list[np.ndarray] = []
    buf_po: list[np.ndarray] = []
    buf_study: list[np.ndarray] = []
    buf_n = 0
    shard_idx = 0
    total_windows = 0
    ok_units = 0
    t0 = time.perf_counter()

    def _flush_shard(force: bool = False) -> None:
        nonlocal shard_idx, total_windows, buf_n
        if buf_n == 0 or (not force and buf_n < args.shard_size):
            return
        sp = out_dir / f"eic_ssl_shard_{shard_idx:04d}.npz"
        np.savez_compressed(
            sp,
            half_a=np.concatenate(buf_a, axis=0).astype(np.float16),
            half_b=np.concatenate(buf_b, axis=0).astype(np.float16),
            metrology=np.concatenate(buf_m, axis=0).astype(np.float32),
            analyzer_id=np.concatenate(buf_an, axis=0).astype(np.int16),
            chrom_id=np.concatenate(buf_ch, axis=0).astype(np.int16),
            polarity_id=np.concatenate(buf_po, axis=0).astype(np.int16),
            study_id=np.concatenate(buf_study, axis=0),
        )
        if s3_out:
            s3_upload_file(sp, f"{s3_out}/{sp.name}")
        total_windows += buf_n
        print(
            f"  [shard {shard_idx:04d}] Saved {buf_n:,} windows -> {sp.name}"
            + (f" + S3" if s3_out else "")
            + f" (total={total_windows:,}, elapsed={time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        buf_a.clear()
        buf_b.clear()
        buf_m.clear()
        buf_an.clear()
        buf_ch.clear()
        buf_po.clear()
        buf_study.clear()
        buf_n = 0
        shard_idx += 1

    done = 0
    n_workers = max(1, min(args.unit_workers, len(jobs)))
    if n_workers == 1:
        results_iter = (_process_one_unit_worker(j) for j in jobs)
        for res in results_iter:
            done += 1
            n_w = int(res.get("n", 0))
            if n_w > 0:
                ok_units += 1
                buf_a.append(res["half_a"])
                buf_b.append(res["half_b"])
                buf_m.append(res["metrology"])
                buf_an.append(np.full(n_w, res["an_id"], dtype=np.int16))
                buf_ch.append(np.full(n_w, res["ch_id"], dtype=np.int16))
                buf_po.append(np.full(n_w, res["po_id"], dtype=np.int16))
                buf_study.append(np.full(n_w, res["study_id"], dtype=object))
                buf_n += n_w
                if buf_n >= args.shard_size:
                    _flush_shard()
            if done % 10 == 0 or done == len(jobs):
                print(
                    f"  [unit {done}/{len(jobs)}] ok={ok_units} | total={total_windows + buf_n:,} windows | "
                    f"{time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
            futs = [pool.submit(_process_one_unit_worker, j) for j in jobs]
            for fut in as_completed(futs):
                done += 1
                res = fut.result()
                n_w = int(res.get("n", 0))
                if n_w > 0:
                    ok_units += 1
                    buf_a.append(res["half_a"])
                    buf_b.append(res["half_b"])
                    buf_m.append(res["metrology"])
                    buf_an.append(np.full(n_w, res["an_id"], dtype=np.int16))
                    buf_ch.append(np.full(n_w, res["ch_id"], dtype=np.int16))
                    buf_po.append(np.full(n_w, res["po_id"], dtype=np.int16))
                    buf_study.append(np.full(n_w, res["study_id"], dtype=object))
                    buf_n += n_w
                    if buf_n >= args.shard_size:
                        _flush_shard()
                if done % 10 == 0 or done == len(jobs):
                    print(
                        f"  [unit {done}/{len(jobs)}] ok={ok_units} | total={total_windows + buf_n:,} windows | "
                        f"{time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )

    _flush_shard(force=True)
    meta = {
        "n_units_requested": len(jobs),
        "n_units_ok": ok_units,
        "n_shards": shard_idx,
        "total_windows": total_windows,
        "channels": EIC_N_CHANNELS,
        "window_len": EIC_WINDOW_LEN,
        "metrology_dim": METROLOGY_DIM,
        "s3_output_prefix": s3_out or None,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    meta_p = out_dir / "ssl_dataset_meta.json"
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if s3_out:
        s3_upload_file(meta_p, f"{s3_out}/{meta_p.name}")
    print(f"[peak-ssl-data] Done: {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
