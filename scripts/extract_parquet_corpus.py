"""Bulk streaming S3-to-S3 Phase 1 consensus extractor for `enriched_manifest_v01_v02.parquet` -> `corpus_v04/`.

Key properties:
  - Server-side S3 copy (zero egress) of the 866 non-overlapping studies from `mohsen_folder/chromafm/corpus/`
    into `mohsen_folder/chromafm/corpus_v04/` so `corpus/` stays frozen for active Phase 2 ablations while
    `corpus_v04/` holds the unified ~2,005-study (~280k-run) LC-HRMS corpus.
  - Bounded-RAM streaming extraction (zero local raw disk, zero raw centroids accumulated in parent RAM):
      Stage 1: Self-calibrate metrology on 10 strided runs (5 Pooled QCs + 5 biologicals when present).
      Stage 2: Stream remaining S3 ZSTD Parquet runs in parallel workers, extract `RunMassTrack`s in-worker,
               discard raw MS1 centroids immediately, and cap in-memory MS2 retention to 48 strided DDA runs.
      Stage 3: Run non-Gaussian consensus segmentation, grouping, paired MS2 linking & float16 export.
  - OOM-isolated per unit (spawned subprocess with `oom_score_adj=500`), fully resumable via S3 `summary.json`,
    smallest-units-first ordering, and shardable via `--shard-idx / --num-shards`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from typing import Any

import boto3
from botocore.config import Config
import numpy as np
import pandas as pd

from chromafm.corpus.schema import InjectionRole, ModalityTag, RunMetadata
from chromafm.corpus.worker import (
    _list_s3_done_and_skipped,
    _parse_s3_uri,
    s3_download_file,
    s3_object_exists,
    s3_upload_dir,
    s3_upload_file,
)
from chromafm.extractor.diagnostics import export_feature_outputs
from chromafm.extractor.io import MS1Run, _parse_iso_timestamp, read_parquet_run
from chromafm.extractor.massgrid import RunMassTrack, extract_run_mass_tracks
from chromafm.extractor.metrology import StudyMetrology, estimate_study_metrology
from chromafm.extractor.pipeline import _build_enriched_run_metadata, extract_study, load_phase1_neural_models

_S3_LOCAL = threading.local()


def _get_s3_client():
    """Return a thread-local pooled S3 client (eliminates per-file TLS handshake overhead)."""
    cli = getattr(_S3_LOCAL, "client", None)
    if cli is None:
        cli = boto3.client("s3", config=Config(max_pool_connections=64, retries={"max_attempts": 4}))
        _S3_LOCAL.client = cli
    return cli

DEFAULT_ENRICHED_MANIFEST = (
    "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/"
    "datasets-construction/enriched_manifest_v01_v02.parquet"
)
DEFAULT_V1_CORPUS = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/corpus"
DEFAULT_V04_CORPUS = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/corpus_v04"


def _copy_unique_v1_units(
    v1_prefix: str,
    dst_prefix: str,
    exclude_studies: set[str],
    *,
    workers: int = 16,
) -> dict[str, int]:
    """Server-side S3 copy of all ChromaFM v1 units whose study_id is NOT in `exclude_studies`."""
    s3 = boto3.client("s3")
    src_bkt, src_base = _parse_s3_uri(v1_prefix)
    dst_bkt, dst_base = _parse_s3_uri(dst_prefix)
    src_pfx = f"{src_base}/" if src_base else ""
    dst_pfx = f"{dst_base}/" if dst_base else ""

    # List existing destination keys once so repeated runs are instant & idempotent
    dst_keys: set[str] = set()
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=dst_bkt, Prefix=dst_pfx):
        for obj in page.get("Contents", []):
            dst_keys.add(str(obj["Key"]))

    copy_jobs: list[tuple[str, str]] = []
    copied_units: set[str] = set()
    skipped_existing = 0
    for page in paginator.paginate(Bucket=src_bkt, Prefix=src_pfx):
        for obj in page.get("Contents", []):
            s_key = str(obj["Key"])
            rel = s_key[len(src_pfx) :] if src_pfx and s_key.startswith(src_pfx) else s_key
            if not rel or "/" not in rel or rel.startswith("_"):
                continue
            unit_id = rel.split("/", 1)[0]
            sid = unit_id.split("__", 1)[0]
            if sid in exclude_studies:
                continue
            d_key = f"{dst_pfx}{rel}"
            copied_units.add(unit_id)
            if d_key in dst_keys:
                skipped_existing += 1
                continue
            copy_jobs.append((s_key, d_key))

    print(
        f"[copy-v1] {len(copied_units)} non-overlapping v1 units | "
        f"objects to copy={len(copy_jobs):,} (already present={skipped_existing:,})",
        flush=True,
    )
    if not copy_jobs:
        return {"units": len(copied_units), "copied_objects": 0, "skipped_existing": skipped_existing}

    def _copy_one(pair: tuple[str, str]) -> bool:
        s_k, d_k = pair
        client = boto3.client("s3")
        client.copy_object(Bucket=dst_bkt, Key=d_k, CopySource={"Bucket": src_bkt, "Key": s_k})
        return True

    t0 = time.perf_counter()
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futs = [pool.submit(_copy_one, job) for job in copy_jobs]
        for fut in as_completed(futs):
            fut.result()
            done += 1
            if done % 1000 == 0 or done == len(copy_jobs):
                print(f"  [copy-v1] copied {done:,}/{len(copy_jobs):,} objects ({time.perf_counter() - t0:.1f}s)", flush=True)
    return {"units": len(copied_units), "copied_objects": done, "skipped_existing": skipped_existing}


def _row_to_run_metadata(rec: dict[str, Any]) -> RunMetadata:
    role_s = str(rec.get("role") or "biological").lower()
    try:
        role_enum = InjectionRole(role_s)
    except ValueError:
        role_enum = InjectionRole.BIOLOGICAL
    factors: dict[str, str] = {}
    f_json = rec.get("factors_json")
    if isinstance(f_json, str) and f_json.strip().startswith("{"):
        try:
            raw_f = json.loads(f_json)
            if isinstance(raw_f, dict):
                factors = {str(k): str(v) for k, v in raw_f.items() if v is not None and str(v).strip() != ""}
        except Exception:
            pass
    repo_map = {"MTBLS": "metabolights", "ST": "metabolomics_workbench", "MSV": "massive_gnps"}
    repo_norm = repo_map.get(str(rec.get("repo") or "").upper(), str(rec.get("repo") or "parquet_v04").lower())
    return RunMetadata(
        run_id=str(rec["run_id"]),
        study_id=str(rec["study_id"]),
        assay_id=str(rec["assay_id"]),
        repository=repo_norm,
        filename=Path(str(rec.get("robust_key") or f"{rec['run_id']}.mzML")).name,
        download_url=str(rec.get("parquet_uri") or ""),
        biospecimen_id=str(rec.get("biospecimen_id") or "") or None,
        role=role_enum,
        injection_timestamp=_parse_iso_timestamp(rec.get("start_time")),
        injection_order=int(rec.get("injection_order") or 0),
        modality=ModalityTag(
            instrument_model=str(rec.get("instrument_model") or "unknown")[:120],
            mass_analyzer=str(rec.get("analyzer") or "unknown"),
            polarity=str(rec.get("polarity") or "unknown"),
            chromatography=str(rec.get("chromatography") or "unknown"),
            has_dda_ms2=bool(int(rec.get("n_ms2") or 0) > 0),
        ),
        ncbi_taxon=str(rec.get("species") or "") or None,
        uberon_tissue=str(rec.get("matrix") or "") or None,
        doid_disease=str(rec.get("disease") or "") or None,
        biological_sex=str(rec.get("sex") or "") or None,
        life_stage=str(rec.get("life_stage") or "") or None,
        phenotype_label=str(rec.get("phenotype_label") or "") or None,
        factors=factors,
    )


def _load_one_parquet_raw(args: tuple[dict[str, Any], bool]) -> tuple[MS1Run | None, int]:
    rec, load_ms2 = args
    try:
        s3 = _get_s3_client()
        bucket, key = _parse_s3_uri(str(rec["parquet_uri"]))
        raw_bytes = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        spec_type = str(rec.get("spectrum_type") or "").lower()
        prof_hint: bool | None = True if spec_type == "profile" else (False if spec_type == "centroid" else None)
        role_s = str(rec.get("role") or "biological").lower()
        try:
            role_enum = InjectionRole(role_s)
        except ValueError:
            role_enum = InjectionRole.BIOLOGICAL
        run = read_parquet_run(
            raw_bytes,
            run_id=str(rec["run_id"]),
            load_ms2=load_ms2,
            is_profile_hint=prof_hint,
            polarity=str(rec.get("polarity") or "unknown"),
            instrument_model=str(rec.get("instrument_model") or "unknown"),
            mass_analyzer=str(rec.get("analyzer") or "unknown"),
            start_timestamp=rec.get("start_time") or None,
            role=role_enum,
        )
        run.injection_order = int(rec.get("injection_order") or 0)
        return run, len(raw_bytes)
    except Exception:
        return None, 0


def _stream_track_worker(args: tuple[dict[str, Any], bool, StudyMetrology]) -> tuple[MS1Run | None, list[RunMassTrack], int]:
    rec, load_ms2, metrology = args
    run, n_bytes = _load_one_parquet_raw((rec, load_ms2))
    if run is None or run.n_scans < 10 or run.n_centroids == 0:
        return None, [], n_bytes
    tracks = extract_run_mass_tracks(run, metrology)
    # Release raw MS1 centroids inside worker so parent RAM stays tiny even for 6,000-run cohorts!
    run.mz = np.empty(0, dtype=np.float64)
    run.intensity = np.empty(0, dtype=np.float32)
    run.scan_offsets = np.zeros(run.n_scans + 1, dtype=np.int64)
    return run, tracks, n_bytes


def _extract_parquet_unit(
    unit_id: str,
    recs: list[dict[str, Any]],
    *,
    s3_output_prefix: str,
    work_dir: Path,
    workers: int,
    min_dqs: float,
    max_ms2_runs: int,
    peak_model_path: str | None = None,
    gat_model_path: str | None = None,
    peak_device: str = "auto",
    gat_node_thresh: float = 0.30,
    peak_model: object | None = None,
    gat_model: object | None = None,
    io_pool: ProcessPoolExecutor | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    study_id = str(recs[0]["study_id"])
    assay_id = str(recs[0]["assay_id"])
    repo_raw = str(recs[0]["repo"]).upper()
    repo_norm = {"MTBLS": "metabolights", "ST": "metabolomics_workbench", "MSV": "massive_gnps"}.get(repo_raw, repo_raw.lower())

    n_total = len(recs)
    if n_total < 2:
        return {"unit_id": unit_id, "status": "skipped_too_few_runs", "n_runs": n_total}

    # Select up to `max_ms2_runs` evenly-strided DDA runs to retain MS2 spectra (caps MS2 RAM on 5,000-run cohorts)
    dda_idxs = [i for i, r in enumerate(recs) if int(r.get("n_ms2") or 0) > 0]
    if len(dda_idxs) <= max_ms2_runs:
        ms2_keep_set = set(dda_idxs)
    else:
        pick = np.linspace(0, len(dda_idxs) - 1, max_ms2_runs, dtype=int)
        ms2_keep_set = {dda_idxs[int(k)] for k in pick}

    n_w = max(1, min(workers, n_total))
    out_dir = Path(tempfile.mkdtemp(prefix=f"ext_{unit_id[:28]}_", dir=str(work_dir)))
    try:
        # Stage 1: Calibrate metrology on 10 representative runs (5 QCs + 5 biologicals when present)
        if n_total <= 24:
            raw_tasks = [(recs[i], i in ms2_keep_set) for i in range(n_total)]
            if io_pool is not None and n_total >= 4:
                loaded = list(io_pool.map(_load_one_parquet_raw, raw_tasks))
            else:
                with ThreadPoolExecutor(max_workers=n_w) as pool:
                    loaded = list(pool.map(_load_one_parquet_raw, raw_tasks))
            valid_pairs = [(recs[i], r, nb) for i, (r, nb) in enumerate(loaded) if r is not None and r.n_scans >= 10 and r.n_centroids > 0]
            if len(valid_pairs) < 2:
                return {"unit_id": unit_id, "status": "skipped_too_few_valid_runs", "n_valid": len(valid_pairs)}
            valid_recs = [p[0] for p in valid_pairs]
            runs = [p[1] for p in valid_pairs]
            total_bytes = sum(p[2] for p in valid_pairs)
            metrology = None
            precomp_tracks = None
            io_sec = round(time.perf_counter() - t0, 2)
        else:
            qc_idxs = [i for i, r in enumerate(recs) if str(r.get("role") or "") == "pooled_qc"]
            bio_idxs = [i for i, r in enumerate(recs) if str(r.get("role") or "") == "biological"]
            cal_idxs: list[int] = []
            if qc_idxs:
                cal_idxs.extend(qc_idxs[int(k)] for k in np.linspace(0, len(qc_idxs) - 1, min(5, len(qc_idxs)), dtype=int))
            if bio_idxs:
                cal_idxs.extend(bio_idxs[int(k)] for k in np.linspace(0, len(bio_idxs) - 1, min(10 - len(cal_idxs), len(bio_idxs)), dtype=int))
            if not cal_idxs:
                cal_idxs = np.linspace(0, n_total - 1, min(10, n_total), dtype=int).tolist()
            cal_idxs = sorted(set(cal_idxs))

            cal_tasks = [(recs[i], i in ms2_keep_set) for i in cal_idxs]
            if io_pool is not None and len(cal_tasks) >= 4:
                cal_loaded = list(io_pool.map(_load_one_parquet_raw, cal_tasks))
            else:
                with ThreadPoolExecutor(max_workers=min(n_w, len(cal_idxs))) as pool:
                    cal_loaded = list(pool.map(_load_one_parquet_raw, cal_tasks))
            cal_pairs = [(cal_idxs[k], r, nb) for k, (r, nb) in enumerate(cal_loaded) if r is not None and r.n_scans >= 10 and r.n_centroids > 0]
            if len(cal_pairs) < 2:
                return {"unit_id": unit_id, "status": "skipped_calibration_failed", "n_cal": len(cal_pairs)}

            metrology = estimate_study_metrology([p[1] for p in cal_pairs])
            runs_by_idx: dict[int, MS1Run] = {}
            tracks_by_idx: dict[int, list[RunMassTrack]] = {}
            total_bytes = 0
            for orig_i, r, nb in cal_pairs:
                tracks_by_idx[orig_i] = extract_run_mass_tracks(r, metrology)
                r.mz = np.empty(0, dtype=np.float64)
                r.intensity = np.empty(0, dtype=np.float32)
                r.scan_offsets = np.zeros(r.n_scans + 1, dtype=np.int64)
                runs_by_idx[orig_i] = r
                total_bytes += nb
            del cal_loaded, cal_pairs

            rem_idxs = [i for i in range(n_total) if i not in set(cal_idxs)]
            rem_tasks = [(recs[i], i in ms2_keep_set, metrology) for i in rem_idxs]
            # Always use true multi-process `spawn` workers for GIL-heavy Parquet scan parsing +
            # extract_run_mass_tracks (100% CUDA-safe, zero PyTorch imported in workers, 6-8x faster!).
            if io_pool is not None:
                for k, (r, trk, nb) in enumerate(io_pool.map(_stream_track_worker, rem_tasks, chunksize=2)):
                    total_bytes += nb
                    if r is not None:
                        orig_i = rem_idxs[k]
                        runs_by_idx[orig_i] = r
                        tracks_by_idx[orig_i] = trk
                    if (k + 1) % 250 == 0:
                        print(
                            f"  [{unit_id}] streamed {k + 1 + len(cal_idxs)}/{n_total} runs "
                            f"({total_bytes / (1024**3):.2f} GB, {time.perf_counter() - t0:.1f}s)",
                            flush=True,
                        )
            else:
                with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as pool:
                    for k, (r, trk, nb) in enumerate(pool.map(_stream_track_worker, rem_tasks, chunksize=2)):
                        total_bytes += nb
                        if r is not None:
                            orig_i = rem_idxs[k]
                            runs_by_idx[orig_i] = r
                            tracks_by_idx[orig_i] = trk
                        if (k + 1) % 250 == 0:
                            print(
                                f"  [{unit_id}] streamed {k + 1 + len(cal_idxs)}/{n_total} runs "
                                f"({total_bytes / (1024**3):.2f} GB, {time.perf_counter() - t0:.1f}s)",
                                flush=True,
                            )

            kept_idxs = sorted(runs_by_idx.keys())
            if len(kept_idxs) < 2:
                return {"unit_id": unit_id, "status": "skipped_too_few_valid_runs", "n_valid": len(kept_idxs)}
            valid_recs = [recs[i] for i in kept_idxs]
            runs = [runs_by_idx[i] for i in kept_idxs]
            precomp_tracks = [tracks_by_idx[i] for i in kept_idxs]
            io_sec = round(time.perf_counter() - t0, 2)

        # Build RunMetadata lookup from enriched manifest before consensus extraction
        meta_lookup: dict[str, RunMetadata] = {}
        for rec in valid_recs:
            rm = _row_to_run_metadata(rec)
            meta_lookup[rm.run_id] = rm
            meta_lookup[rm.filename] = rm

        enriched_meta = _build_enriched_run_metadata(
            runs,
            study_id=study_id,
            assay_id=assay_id,
            repository=repo_norm,
            catalog_metadata=meta_lookup,
        )
        dilution_factors = [r.dilution_factor for r in runs]
        n_prof = sum(1 for r in runs if r.was_profile)

        ext = extract_study(
            runs,
            study_id=study_id,
            min_dqs=min_dqs,
            max_workers=n_w,
            keep_audit_overlays=False,
            release_raw_arrays=True,
            metrology=metrology,
            precomputed_run_tracks=precomp_tracks,
            peak_model=peak_model,
            gat_model=gat_model,
            peak_model_path=None if peak_model is not None else peak_model_path,
            gat_model_path=None if gat_model is not None else gat_model_path,
            peak_device=peak_device,
            gat_node_thresh=gat_node_thresh,
        )
        ext.timings_sec["io_read"] = io_sec
        ext.timings_sec["wall_total"] = round(time.perf_counter() - t0, 2)

        paths = export_feature_outputs(
            ext.result,
            out_dir,
            groups=ext.groups,
            paired_ms2_ids=set(ext.paired_ms2.keys()),
            paired_ms2=ext.paired_ms2,
            run_metadata=enriched_meta,
            timings_sec=ext.timings_sec,
            dilution_factors=dilution_factors,
            write_csv=False,
            patch_float16=True,
        )
        summary_data = json.loads(paths["summary"].read_text(encoding="utf-8"))
        summary_data["unit_id"] = unit_id
        summary_data["assay_id"] = assay_id
        summary_data["repository"] = repo_norm
        summary_data["source"] = "parquet_v04"
        summary_data["subset_versions"] = sorted({str(r.get("subset_version") or "") for r in valid_recs})
        summary_data["was_profile_runs"] = n_prof
        summary_data["parquet_gb_read"] = round(total_bytes / (1024**3), 3)
        paths["summary"].write_text(json.dumps(summary_data, indent=2), encoding="utf-8")

        s3_dst = s3_upload_dir(out_dir, f"{s3_output_prefix.rstrip('/')}/{unit_id}")
        return {
            "unit_id": unit_id,
            "status": "ok",
            "n_runs": len(ext.result.sample_ids),
            "n_features": len(ext.result.features),
            "n_groups": len(ext.groups),
            "n_paired_ms2": len(ext.paired_ms2),
            "was_profile_runs": n_prof,
            "gb_read": round(total_bytes / (1024**3), 3),
            "io_sec": io_sec,
            "consensus_sec": round(float(ext.timings_sec.get("consensus", 0.0)), 1),
            "wall_sec": round(time.perf_counter() - t0, 1),
            "s3_prefix": s3_dst,
        }
    except Exception as exc:
        return {"unit_id": unit_id, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _isolated_unit_worker(
    unit_id: str,
    recs: list[dict[str, Any]],
    kwargs: dict[str, Any],
    result_file: str,
) -> None:
    try:
        Path("/proc/self/oom_score_adj").write_text("800", encoding="utf-8")
    except OSError:
        pass
    rec = _extract_parquet_unit(unit_id, recs, **kwargs)
    Path(result_file).write_text(json.dumps(rec), encoding="utf-8")


def _run_unit_isolated(
    unit_id: str,
    recs: list[dict[str, Any]],
    *,
    work_dir: Path,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    res_path = work_dir / f"_res_{unit_id[:64]}.json"
    res_path.unlink(missing_ok=True)
    ctx = mp.get_context("spawn")
    proc = ctx.Process(target=_isolated_unit_worker, args=(unit_id, recs, kwargs, str(res_path)))
    proc.start()
    proc.join()
    try:
        if proc.exitcode == 0 and res_path.exists():
            return json.loads(res_path.read_text(encoding="utf-8"))
        return {
            "unit_id": unit_id,
            "status": "oom_or_crash",
            "exitcode": int(proc.exitcode) if proc.exitcode is not None else -1,
        }
    finally:
        res_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk S3-to-S3 Phase 1 Parquet extractor -> corpus_v04/.")
    parser.add_argument("--manifest", default="/tmp/enriched_manifest_v01_v02.parquet", help="Local or s3:// enriched manifest parquet.")
    parser.add_argument("--s3-v1-corpus", default=DEFAULT_V1_CORPUS, help="Existing v1 ChromaFM corpus for copying non-overlapping studies.")
    parser.add_argument("--s3-output-prefix", default=DEFAULT_V04_CORPUS, help="Destination S3 corpus prefix.")
    parser.add_argument("--work-dir", default="/tmp/chromafm_parquet_ext_work")
    parser.add_argument("--workers", type=int, default=12, help="Per-unit CPU workers for streaming & consensus.")
    parser.add_argument("--min-dqs", type=float, default=0.25)
    parser.add_argument("--max-ms2-runs", type=int, default=48, help="Max strided DDA runs per unit to retain MS2 in RAM.")
    parser.add_argument("--max-runs-per-unit", type=int, default=0, help="0 = extract ALL runs (no cap).")
    parser.add_argument("--max-units", type=int, default=0, help="Optional cap on newly extracted units (0 = all).")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--unit-filter", default=None, help="Optional substring filter on unit_id.")
    parser.add_argument("--brand-new-only", action="store_true", help="Only extract studies not in existing v1 corpus.")
    parser.add_argument("--skip-copy-v1", action="store_true", help="Skip server-side S3 copy of unique v1 studies.")
    parser.add_argument("--no-isolate", action="store_true", help="Run in-process instead of OOM-isolated child process.")
    parser.add_argument("--peak-model", default=None, help="Optional ChromaFM-Peak checkpoint (.pt local or s3://).")
    parser.add_argument("--gat-model", default=None, help="Optional Cohort-MassGAT checkpoint (.pt local or s3://).")
    parser.add_argument("--peak-device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--gat-node-thresh", type=float, default=0.30, help="Permissive GAT keep threshold (dqs=node_prob).")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    man_path = Path(args.manifest)
    if str(args.manifest).startswith("s3://"):
        man_path = work_dir / "enriched_manifest_v01_v02.parquet"
        s3_download_file(str(args.manifest), man_path)
    elif not man_path.exists():
        print(f"[manifest] Local {man_path} not found; downloading from {DEFAULT_ENRICHED_MANIFEST}...", flush=True)
        man_path = work_dir / "enriched_manifest_v01_v02.parquet"
        s3_download_file(DEFAULT_ENRICHED_MANIFEST, man_path)

    df = pd.read_parquet(man_path)
    passed = df[df["lc_hrms_pass"]].copy()
    v04_studies = set(passed["study_id"].astype(str).unique())

    # 1. Server-side S3 copy of the 866 ChromaFM-only studies from v1 corpus -> corpus_v04 (runs on shard 0)
    if not args.skip_copy_v1 and args.shard_idx == 0:
        _copy_unique_v1_units(args.s3_v1_corpus, args.s3_output_prefix, v04_studies, workers=16)

    if args.brand_new_only:
        passed = passed[~passed["in_existing_chromafm"]]
    if args.unit_filter:
        passed = passed[passed["unit_id"].astype(str).str.lower().str.contains(args.unit_filter.lower(), regex=False)]

    # 2. Single-pass S3 inventory of already-extracted & skipped units
    done_units, skipped_units = _list_s3_done_and_skipped(args.s3_output_prefix)
    print(
        f"[shard {args.shard_idx}/{args.num_shards}] S3 corpus_v04 inventory: "
        f"{len(done_units)} done, {len(skipped_units)} skipped",
        flush=True,
    )

    # Group by unit_id, drop singletons (<2 runs), sort smallest-total-bytes-first
    unit_sizes: list[tuple[int, str]] = []
    for uid, grp in passed.groupby("unit_id", sort=False):
        uid_s = str(uid)
        if uid_s in done_units or uid_s in skipped_units or len(grp) < 2:
            continue
        tot_b = int(grp["parquet_bytes"].sum())
        unit_sizes.append((tot_b, uid_s))
    unit_sizes.sort(key=lambda x: (x[0], x[1]))

    shard_units = [u for idx, (_, u) in enumerate(unit_sizes) if idx % max(1, args.num_shards) == args.shard_idx]
    print(
        f"[shard {args.shard_idx}/{args.num_shards}] {len(shard_units)} fresh Parquet units assigned "
        f"(out of {len(unit_sizes)} remaining total; max_runs_per_unit={args.max_runs_per_unit})",
        flush=True,
    )

    # Index DataFrame by unit_id for fast slicing
    grouped_dfs = {str(u): g.sort_values("injection_order", kind="mergesort") for u, g in passed[passed["unit_id"].isin(set(shard_units))].groupby("unit_id", sort=False)}
    del df, passed
    gc.collect()

    # Lazy in-process neural models & persistent spawn I/O pool: only created when a shard
    # actually processes <=250-run / <=4.0 GB units; when all remaining units are >=4 GB megastudies,
    # the parent stays a ~50 MB orchestrator with 0 VRAM & 0 idle workers while isolated children run!
    pre_peak_model = None
    pre_gat_model = None
    inproc_loaded = False
    io_pool: ProcessPoolExecutor | None = None

    ledger_path = work_dir / f"parquet_shard_{args.shard_idx:03d}_ledger.jsonl"
    succeeded = 0
    try:
      for u_i, uid in enumerate(shard_units, start=1):
        if args.max_units > 0 and succeeded >= args.max_units:
            break
        if s3_object_exists(f"{args.s3_output_prefix.rstrip('/')}/{uid}/summary.json"):
            continue
        g = grouped_dfs[uid]
        if args.max_runs_per_unit > 0 and len(g) > args.max_runs_per_unit:
            g = g.iloc[np.linspace(0, len(g) - 1, args.max_runs_per_unit, dtype=int)]
        recs = g.to_dict(orient="records")
        gb = float(sum(int(r.get("parquet_bytes") or 0) for r in recs)) / (1024**3)
        print(f"[shard {args.shard_idx}/{args.num_shards}] ({u_i}/{len(shard_units)}) Extracting {uid} ({len(recs)} runs, {gb:.2f} GB)...", flush=True)

        kw: dict[str, Any] = {
            "s3_output_prefix": args.s3_output_prefix,
            "work_dir": work_dir,
            "workers": args.workers,
            "min_dqs": args.min_dqs,
            "max_ms2_runs": args.max_ms2_runs,
            "peak_model_path": args.peak_model,
            "gat_model_path": args.gat_model,
            "peak_device": args.peak_device,
            "gat_node_thresh": args.gat_node_thresh,
        }
        use_fast_inproc = args.no_isolate or (len(recs) <= 250 and gb <= 4.0)
        if use_fast_inproc:
            if not inproc_loaded:
                inproc_loaded = True
                if args.peak_model or args.gat_model:
                    pre_peak_model, pre_gat_model, pre_dev = load_phase1_neural_models(
                        args.peak_model, args.gat_model, device=args.peak_device
                    )
                    print(
                        f"[shard {args.shard_idx}/{args.num_shards}] Preloaded Phase 1 neural models on {pre_dev} "
                        "(in-process fast path for <=250 runs / <=4.0 GB + persistent spawn I/O pool)",
                        flush=True,
                    )
                if int(args.workers) > 1:
                    io_pool = ProcessPoolExecutor(
                        max_workers=max(1, int(args.workers)),
                        mp_context=mp.get_context("spawn"),
                    )
            res = _extract_parquet_unit(
                uid,
                recs,
                peak_model=pre_peak_model,
                gat_model=pre_gat_model,
                io_pool=io_pool,
                **kw,
            )
            gc.collect()
        else:
            # Release parent idle pool & CUDA models once we enter the >4 GB megastudy tail
            if gb > 4.0 and io_pool is not None:
                io_pool.shutdown(wait=True)
                io_pool = None
            if gb > 4.0 and (pre_peak_model is not None or pre_gat_model is not None):
                pre_peak_model = None
                pre_gat_model = None
                gc.collect()
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
            res = _run_unit_isolated(uid, recs, work_dir=work_dir, kwargs=kw)

        st = str(res.get("status") or "")
        if st == "ok":
            succeeded += 1
        elif st in {"oom_or_crash", "skipped_too_few_runs", "skipped_too_few_valid_runs", "skipped_calibration_failed"}:
            sk_f = work_dir / f"_skip_{uid[:64]}.json"
            sk_f.write_text(json.dumps(res), encoding="utf-8")
            s3_upload_file(sk_f, f"{args.s3_output_prefix.rstrip('/')}/_skipped/{uid}.json")
            sk_f.unlink(missing_ok=True)
        print(f"  -> {json.dumps(res)}", flush=True)
        with open(ledger_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(res) + "\n")
        if u_i % 5 == 0 or u_i == len(shard_units):
            try:
                s3_upload_file(ledger_path, f"{args.s3_output_prefix.rstrip('/')}/_ledgers/{ledger_path.name}")
            except Exception:
                pass
    finally:
        if io_pool is not None:
            io_pool.shutdown(wait=True)


if __name__ == "__main__":
    main()
