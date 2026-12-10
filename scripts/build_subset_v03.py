"""Build disjoint `corpus-v0.4.0_subset-v0.3.0/` raw ZSTD Parquet archive for ChromaFM-only studies.

Strictly disjoint from `subset-v0.1.0` and `subset-v0.2.0`:
  - Computes `v03_studies = existing_chromafm_studies - (v0.1.0_studies | v0.2.0_studies)` (866 studies).
  - Streams raw `.mzML`/`.mzXML` files one-by-one from MetaboLights, Metabolomics Workbench, and MassIVE
    (keeping local scratch disk < 2 GB by deleting each `.mzML` & `.parquet` immediately after S3 upload).
  - Writes exact `v0.2.0` ZSTD Parquet schema (`robust_key, scan_id, ms_level, precursor_mz,
    precursor_charge, rt, rt_unit, rt_s, tic, mz_array, intensity_array, n_peaks`) under:
      s3://.../mohsen_folder/chromafm/datasets-construction/corpus-v0.4.0_subset-v0.3.0/
        parquet/{MSV,MTBLS,ST}/{study_id}/<filename>.parquet
        manifest/subset.parquet
        stats/file_stats.parquet
        stats/subset_stats.parquet
  - 100% resumable per study via `stats/per_study/{repo}/{study_id}.parquet` and shardable.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any
import zipfile

import boto3
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from chromafm.corpus.massive import harvest_massive_study
from chromafm.corpus.metabolights import harvest_metabolights_study
from chromafm.corpus.metabolomics_workbench import fetch_mw_ftp_archive_index, harvest_mw_study
from chromafm.corpus.schema import RunMetadata
from chromafm.corpus.worker import (
    _MS_EXT_PRIORITY,
    _download_run_file,
    _parse_s3_uri,
    s3_object_exists,
    s3_upload_file,
)
from chromafm.extractor.io import MS1Run, read_mzml, write_parquet_run

DEFAULT_SUBSETS = [
    "s3://sagemaker-eu-central-2-302263068870/qiaochu_folder/datasets-construction/corpus-v0.4.0_subset-v0.1.0/",
    "s3://sagemaker-eu-central-2-302263068870/qiaochu_folder/datasets-construction/corpus-v0.4.0_subset-v0.2.0/",
]
DEFAULT_V1_CORPUS = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/corpus"
DEFAULT_V03_PREFIX = (
    "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/"
    "datasets-construction/corpus-v0.4.0_subset-v0.3.0"
)


def _infer_repo(study_id: str) -> str:
    s = study_id.upper()
    if s.startswith("MTBLS"):
        return "MTBLS"
    if s.startswith("MSV"):
        return "MSV"
    if s.startswith("ST"):
        return "ST"
    return "OTHER"


def _list_s3_study_dirs(s3, prefix_uri: str) -> set[str]:
    bkt, base = _parse_s3_uri(prefix_uri)
    pfx = f"{base}/" if base else ""
    out: set[str] = set()
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bkt, Prefix=pfx, Delimiter="/"):
        for cp in page.get("CommonPrefixes", []):
            unit = str(cp["Prefix"]).rstrip("/").split("/")[-1]
            if not unit.startswith("_"):
                out.add(unit.split("__", 1)[0])
    return out


def _list_subset_studies(s3, subset_uris: list[str]) -> set[str]:
    out: set[str] = set()
    for uri in subset_uris:
        bkt, base = _parse_s3_uri(uri)
        body = s3.get_object(Bucket=bkt, Key=f"{base}/manifest/subset.parquet")["Body"].read()
        df = pq.ParquetFile(io.BytesIO(body)).read(columns=["study"]).to_pandas()
        out.update(df["study"].dropna().astype(str).str.strip().unique())
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _compute_run_stats_record(
    run: MS1Run,
    *,
    repo: str,
    study_id: str,
    robust_key: str,
    original_path: str,
    parquet_uri: str,
    mzml_bytes: int,
    parquet_bytes: int,
    sha256_hex: str,
    rm: RunMetadata | None,
) -> dict[str, Any]:
    ms1_lens = np.diff(run.scan_offsets) if run.scan_offsets.size >= 2 else np.empty(0, dtype=np.int64)
    ms2_lens = np.fromiter((s.mz.size for s in run.ms2_spectra), dtype=np.int64, count=len(run.ms2_spectra))
    all_lens = np.concatenate([ms1_lens, ms2_lens]) if (ms1_lens.size + ms2_lens.size) > 0 else np.array([0], dtype=np.int64)
    n_ms1 = int(run.n_scans)
    n_ms2 = int(len(run.ms2_spectra))
    n_scans = n_ms1 + n_ms2

    rt_start = float(run.scan_rts_sec[0]) if n_ms1 > 0 else float("nan")
    rt_end = float(run.scan_rts_sec[-1]) if n_ms1 > 0 else float("nan")
    rt_span = float(rt_end - rt_start) if n_ms1 > 0 else float("nan")

    mz_min = float(np.min(run.mz)) if run.mz.size > 0 else float("nan")
    mz_max = float(np.max(run.mz)) if run.mz.size > 0 else float("nan")
    mz_range = float(mz_max - mz_min) if run.mz.size > 0 else float("nan")

    pol_short = "pos" if run.polarity == "positive" else ("neg" if run.polarity == "negative" else "unknown")
    if pol_short == "unknown" and rm is not None:
        p = (rm.modality.polarity or "").lower()
        pol_short = "pos" if p == "positive" else ("neg" if p == "negative" else "unknown")

    an = run.mass_analyzer if run.mass_analyzer != "unknown" else (rm.modality.mass_analyzer if rm is not None else "unknown")
    role_val = rm.role.value if rm is not None else run.role.value
    sample_role = "pooledqc" if role_val == "pooled_qc" else ("standard" if role_val == "reference_standard" else role_val)

    return {
        "repo": repo,
        "study": study_id,
        "study_key": f"{repo}/{study_id}",
        "subset_version": "0.3.0",
        "original_path": original_path,
        "robust_key": robust_key,
        "parquet_uri": parquet_uri,
        "mzml_uri": rm.download_url if rm is not None and rm.download_url else "",
        "sample_role": sample_role,
        "mzml_bytes": int(mzml_bytes),
        "parquet_bytes": int(parquet_bytes),
        "sha256": sha256_hex,
        "analyzer": an,
        "instrument_model": run.instrument_model if run.instrument_model != "unknown" else (rm.modality.instrument_model if rm is not None else "unknown"),
        "chromatography": rm.modality.chromatography if rm is not None else "unknown",
        "polarity": pol_short,
        "is_ms1": n_ms2 == 0,
        "has_ms2": n_ms2 > 0,
        "acq_mode": "DDA/DIA" if n_ms2 > 0 else "MS1",
        "n_scans": n_scans,
        "n_ms1": n_ms1,
        "n_ms2": n_ms2,
        "spectrum_type": "profile" if run.was_profile else "centroid",
        "mz_min": mz_min,
        "mz_max": mz_max,
        "mz_range": mz_range,
        "rt_start_s": rt_start,
        "rt_end_s": rt_end,
        "rt_span_s": rt_span,
        "rt_unit": "second",
        "rt_unit_known": True,
        "n_peaks_min": int(np.min(all_lens)),
        "n_peaks_mean": float(np.mean(all_lens)),
        "n_peaks_median": float(np.median(all_lens)),
        "n_peaks_p05": float(np.percentile(all_lens, 5)),
        "n_peaks_p95": float(np.percentile(all_lens, 95)),
        "n_peaks_max": int(np.max(all_lens)),
        "n_peaks_total": int(np.sum(all_lens)),
        "start_time": run.start_timestamp.isoformat() if run.start_timestamp is not None else "",
        "species": (rm.ncbi_taxon or "") if rm is not None else "",
        "matrix": (rm.uberon_tissue or "") if rm is not None else "",
        "biospecimen_id": (rm.biospecimen_id or "") if rm is not None else "",
        "sex": (rm.biological_sex or "") if rm is not None else "",
        "disease": (rm.doid_disease or "") if rm is not None else "",
        "phenotype_label": (rm.phenotype_label or "") if rm is not None else "",
        "assay_id": (rm.assay_id or "") if rm is not None else "",
        "converted_at": datetime.now(timezone.utc).isoformat(),
    }


def _convert_local_mzml_and_upload(
    mzml_path: Path,
    *,
    repo: str,
    study_id: str,
    rm: RunMetadata | None,
    s3_v03_prefix: str,
    tmp_dir: Path,
) -> dict[str, Any] | None:
    fname = mzml_path.name
    pq_name = f"{fname}.parquet" if not fname.endswith(".parquet") else fname
    robust_key = f"{repo}/{study_id}/{fname}"
    parquet_uri = f"{s3_v03_prefix.rstrip('/')}/parquet/{repo}/{study_id}/{pq_name}"
    pq_local = tmp_dir / pq_name
    try:
        mzml_bytes = int(mzml_path.stat().st_size)
        sha = _sha256_file(mzml_path)
        run = read_mzml(mzml_path, load_ms2=True)
        if run.n_scans < 5:
            return None
        write_parquet_run(run, pq_local, robust_key=robust_key)
        pq_bytes = int(pq_local.stat().st_size)
        s3_upload_file(pq_local, parquet_uri)
        return _compute_run_stats_record(
            run,
            repo=repo,
            study_id=study_id,
            robust_key=robust_key,
            original_path=fname,
            parquet_uri=parquet_uri,
            mzml_bytes=mzml_bytes,
            parquet_bytes=pq_bytes,
            sha256_hex=sha,
            rm=rm,
        )
    except Exception as exc:
        print(f"    [warn] convert failed for {study_id}/{fname}: {type(exc).__name__}: {exc}", flush=True)
        return None
    finally:
        mzml_path.unlink(missing_ok=True)
        pq_local.unlink(missing_ok=True)


def _process_one_v03_study(
    study_id: str,
    *,
    s3_v03_prefix: str,
    work_dir: Path,
    mw_ftp_index: dict[str, str],
    workers: int,
    max_file_mb: float,
    max_runs_per_study: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    repo = _infer_repo(study_id)
    per_study_s3 = f"{s3_v03_prefix.rstrip('/')}/stats/per_study/{repo}/{study_id}.parquet"
    if s3_object_exists(per_study_s3):
        return {"study_id": study_id, "status": "skipped_exists"}

    # 1. Harvest downloadable raw mzML/mzXML URLs
    if repo == "MTBLS":
        cat = harvest_metabolights_study(study_id, probe_file_size=False)
    elif repo == "ST":
        cat = harvest_mw_study(study_id, probe_raw_zip=True, ftp_archive_index=mw_ftp_index)
    elif repo == "MSV":
        cat = harvest_massive_study({"study_id": study_id}, min_runs_per_study=1, max_runs_per_study=max_runs_per_study)
    else:
        return {"study_id": study_id, "status": "skipped_unknown_repo"}

    runs = [r for r in cat.runs if r.download_url]
    # Deduplicate by filename (multi-assay catalogs may reference unique files)
    seen_fn: set[str] = set()
    uniq_runs: list[RunMetadata] = []
    for r in runs:
        fn_l = Path(r.filename).name.lower()
        if fn_l not in seen_fn:
            seen_fn.add(fn_l)
            uniq_runs.append(r)
    if max_runs_per_study > 0:
        uniq_runs = uniq_runs[:max_runs_per_study]

    if not uniq_runs:
        return {"study_id": study_id, "status": "skipped_no_urls"}

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"v03_{study_id}_", dir=str(work_dir)))
    records: list[dict[str, Any]] = []
    try:
        # Special case: Metabolomics Workbench study-level ZIP archive (download once, stream-extract one member at a time!)
        first_url = str(uniq_runs[0].download_url or "")
        if repo == "ST" and first_url.lower().endswith(".zip"):
            zip_meta = RunMetadata(
                run_id=f"{study_id}_rawfiles",
                study_id=study_id,
                assay_id="archive",
                repository="metabolomics_workbench",
                filename=f"{study_id}_Rawfiles.zip",
                download_url=first_url,
            )
            zip_path = _download_run_file(zip_meta, tmp_dir, max_file_mb=max(2000.0, max_file_mb * 10.0))
            if zip_path is None:
                return {"study_id": study_id, "status": "skipped_zip_download_failed"}
            rm_by_name = {Path(r.filename).name.lower(): r for r in uniq_runs}
            try:
                with zipfile.ZipFile(zip_path, "r") as zf:
                    members = [m for m in zf.namelist() if m.lower().endswith(_MS_EXT_PRIORITY) and not m.endswith("/")]
                    if max_runs_per_study > 0:
                        members = members[:max_runs_per_study]
                    for member in members:
                        bn = Path(member).name
                        out_f = tmp_dir / bn
                        with zf.open(member) as src, open(out_f, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        rec = _convert_local_mzml_and_upload(
                            out_f,
                            repo=repo,
                            study_id=study_id,
                            rm=rm_by_name.get(bn.lower()),
                            s3_v03_prefix=s3_v03_prefix,
                            tmp_dir=tmp_dir,
                        )
                        if rec is not None:
                            records.append(rec)
            finally:
                zip_path.unlink(missing_ok=True)
        else:
            # Individual .mzML / .mzXML URLs: download -> convert -> upload -> delete in bounded parallel threads
            def _dl_and_conv(rm: RunMetadata) -> dict[str, Any] | None:
                sub_tmp = Path(tempfile.mkdtemp(prefix="f_", dir=str(tmp_dir)))
                try:
                    local_f = _download_run_file(rm, sub_tmp, max_file_mb=max_file_mb)
                    if local_f is None:
                        return None
                    return _convert_local_mzml_and_upload(
                        local_f,
                        repo=repo,
                        study_id=study_id,
                        rm=rm,
                        s3_v03_prefix=s3_v03_prefix,
                        tmp_dir=sub_tmp,
                    )
                finally:
                    shutil.rmtree(sub_tmp, ignore_errors=True)

            with ThreadPoolExecutor(max_workers=max(1, min(workers, len(uniq_runs)))) as pool:
                for rec in pool.map(_dl_and_conv, uniq_runs):
                    if rec is not None:
                        records.append(rec)

        if not records:
            return {"study_id": study_id, "status": "skipped_zero_converted", "n_candidates": len(uniq_runs)}

        st_df = pd.DataFrame(records)
        st_pq = tmp_dir / f"{study_id}_stats.parquet"
        st_df.to_parquet(st_pq, index=False, compression="zstd")
        s3_upload_file(st_pq, per_study_s3)
        return {
            "study_id": study_id,
            "repo": repo,
            "status": "ok",
            "n_files": len(records),
            "parquet_mb": round(float(st_df["parquet_bytes"].sum()) / (1024 * 1024), 2),
            "wall_sec": round(time.perf_counter() - t0, 1),
        }
    except Exception as exc:
        return {"study_id": study_id, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _finalize_v03_manifests(s3_v03_prefix: str, work_dir: Path) -> dict[str, Any]:
    """Combine all `stats/per_study/` tables into exact v0.1.0/v0.2.0-compatible manifest & stats parquets."""
    s3 = boto3.client("s3")
    bkt, base = _parse_s3_uri(s3_v03_prefix)
    pfx = f"{base}/stats/per_study/"
    paginator = s3.get_paginator("list_objects_v2")
    dfs: list[pd.DataFrame] = []
    for page in paginator.paginate(Bucket=bkt, Prefix=pfx):
        for obj in page.get("Contents", []):
            key = str(obj["Key"])
            if not key.endswith(".parquet"):
                continue
            body = s3.get_object(Bucket=bkt, Key=key)["Body"].read()
            dfs.append(pq.ParquetFile(io.BytesIO(body)).read().to_pandas())
    if not dfs:
        print("[finalize] No per-study parquet stats found yet.", flush=True)
        return {"n_files": 0, "n_studies": 0}

    full = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["robust_key"], keep="first")
    man_pq = work_dir / "subset.parquet"
    fstats_pq = work_dir / "file_stats.parquet"
    sstats_pq = work_dir / "subset_stats.parquet"

    full.to_parquet(man_pq, index=False, compression="zstd")
    fstats_cols = [
        c
        for c in (
            "robust_key", "study_key", "subset_version", "start_time", "mzml_uri", "parquet_uri",
            "mzml_bytes", "parquet_bytes", "n_scans", "n_ms1", "n_ms2", "mz_min", "mz_max",
            "mz_range", "rt_start_s", "rt_end_s", "rt_span_s", "rt_unit", "rt_unit_known",
            "n_peaks_min", "n_peaks_mean", "n_peaks_median", "n_peaks_p05", "n_peaks_p95",
            "n_peaks_max", "n_peaks_total", "converted_at",
        )
        if c in full.columns
    ]
    full[fstats_cols].to_parquet(fstats_pq, index=False, compression="zstd")

    sub_summary = {
        "subset_version": "0.3.0",
        "n_files": int(len(full)),
        "n_studies": int(full["study"].nunique()),
        "n_scans": int(full["n_scans"].sum()),
        "n_ms1": int(full["n_ms1"].sum()),
        "n_ms2": int(full["n_ms2"].sum()),
        "n_peaks_min": int(full["n_peaks_min"].min()),
        "n_peaks_mean": float(full["n_peaks_mean"].mean()),
        "n_peaks_max": int(full["n_peaks_max"].max()),
        "n_peaks_total": int(full["n_peaks_total"].sum()),
        "n_start_time": int((full["start_time"].astype(str) != "").sum()),
        "parquet_bytes": int(full["parquet_bytes"].sum()),
        "finalized_at": datetime.now(timezone.utc).isoformat(),
    }
    pd.DataFrame([sub_summary]).to_parquet(sstats_pq, index=False, compression="zstd")

    s3_upload_file(man_pq, f"{s3_v03_prefix.rstrip('/')}/manifest/subset.parquet")
    s3_upload_file(fstats_pq, f"{s3_v03_prefix.rstrip('/')}/stats/file_stats.parquet")
    s3_upload_file(sstats_pq, f"{s3_v03_prefix.rstrip('/')}/stats/subset_stats.parquet")
    print(f"[finalize] Uploaded subset-v0.3.0 manifest + stats: {json.dumps(sub_summary)}", flush=True)
    return sub_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build disjoint corpus-v0.4.0_subset-v0.3.0/ raw Parquet archive.")
    parser.add_argument("--subsets", nargs="+", default=DEFAULT_SUBSETS)
    parser.add_argument("--s3-v1-corpus", default=DEFAULT_V1_CORPUS)
    parser.add_argument("--s3-v03-prefix", default=DEFAULT_V03_PREFIX)
    parser.add_argument("--work-dir", default="/tmp/chromafm_v03_work")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent per-study download/convert threads.")
    parser.add_argument("--max-file-mb", type=float, default=500.0)
    parser.add_argument("--max-runs-per-study", type=int, default=2000)
    parser.add_argument("--max-studies", type=int, default=0, help="0 = all disjoint ChromaFM studies.")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--repo-filter", default=None, choices=["MTBLS", "ST", "MSV"])
    parser.add_argument("--finalize-only", action="store_true", help="Only build manifest/subset.parquet + stats from finished studies.")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    if args.finalize_only:
        _finalize_v03_manifests(args.s3_v03_prefix, work_dir)
        return

    s3 = boto3.client("s3")
    existing_v1 = _list_s3_study_dirs(s3, args.s3_v1_corpus)
    existing_290k = _list_subset_studies(s3, args.subsets)
    v03_studies = sorted(existing_v1 - existing_290k)
    if args.repo_filter:
        v03_studies = [s for s in v03_studies if _infer_repo(s) == args.repo_filter]

    shard_studies = [s for i, s in enumerate(v03_studies) if i % max(1, args.num_shards) == args.shard_idx]
    print(
        f"[v0.3.0 shard {args.shard_idx}/{args.num_shards}] {len(shard_studies)}/{len(v03_studies)} "
        f"strictly-disjoint ChromaFM-only studies assigned.",
        flush=True,
    )

    mw_ftp_index: dict[str, str] = {}
    if any(_infer_repo(s) == "ST" for s in shard_studies):
        print("[v0.3.0] Fetching Metabolomics Workbench FTP archive index once...", flush=True)
        mw_ftp_index = fetch_mw_ftp_archive_index()
        print(f"[v0.3.0] MW FTP index: {len(mw_ftp_index)} study archives", flush=True)

    done_ok = 0
    for idx, sid in enumerate(shard_studies, start=1):
        if args.max_studies > 0 and done_ok >= args.max_studies:
            break
        print(f"[v0.3.0] ({idx}/{len(shard_studies)}) Processing {sid}...", flush=True)
        res = _process_one_v03_study(
            sid,
            s3_v03_prefix=args.s3_v03_prefix,
            work_dir=work_dir,
            mw_ftp_index=mw_ftp_index,
            workers=args.workers,
            max_file_mb=args.max_file_mb,
            max_runs_per_study=args.max_runs_per_study,
        )
        print(f"  -> {json.dumps(res)}", flush=True)
        if res.get("status") == "ok":
            done_ok += 1
            if done_ok % 25 == 0:
                _finalize_v03_manifests(args.s3_v03_prefix, work_dir)

    _finalize_v03_manifests(args.s3_v03_prefix, work_dir)


if __name__ == "__main__":
    main()
