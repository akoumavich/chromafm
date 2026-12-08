"""One-time Phase 1 extraction of the paired CoLaus client cohort (NEG & POS) from S3 mzMLs.

Extracts `CLIENT_COLAUS__polar_neg` and `CLIENT_COLAUS__polar_pos` using ChromaFM's Phase 1
non-Gaussian consensus extractor, preserving every clinical & acquisition metadata column
(`batch`, `batch_order`, `samp_number`, `run_date`, `sex`, `case_or_control`, `colaus_identifier`,
`pair_number`, `role`) so Phase 2 evaluation and 4x3 PCA/t-SNE visualizations run in seconds
without re-extracting raw `.mzML` files.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd

from chromafm.corpus.schema import InjectionRole, ModalityTag, RunMetadata
from chromafm.corpus.worker import _parse_s3_uri, s3_download_file, s3_upload_dir
from chromafm.extractor.diagnostics import export_feature_outputs
from chromafm.extractor.io import MS1Run, read_mzml
from chromafm.extractor.pipeline import _build_enriched_run_metadata, extract_study

DEFAULT_S3_MZML_PREFIX = (
    "s3://dev-isospec-dl-cdk-e2e-302263068870-eu-central-2-dropzone/"
    "nas_uploads/agilent_workstation2/Data_mzml/"
)
DEFAULT_OUTPUT_DIR = "/home/sagemaker-user/chromafm_client_eval/colaus"
STUDY_ID = "CLIENT_COLAUS"

_NA_TOKENS = {"", "na", "n/a", "nan", "none", "null", "-"}


def _clean_val(val: object) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and pd.isna(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() in _NA_TOKENS else s


def _parse_batch_num(batch_str: str) -> int:
    m = re.search(r"(\d+)", batch_str)
    return int(m.group(1)) if m else 9999


def _parse_iso_dt(val: str) -> datetime | None:
    if not val:
        return None
    try:
        return datetime.fromisoformat(val.replace("Z", "+00:00"))
    except ValueError:
        return None


def _strip_ms_ext(filename: str) -> str:
    low = filename.lower()
    for ext in (".mzml.gz", ".mzxml.gz", ".mzml", ".mzxml"):
        if low.endswith(ext):
            return filename[: -len(ext)]
    return Path(filename).stem


def infer_colaus_role(mzmine_type: str, filename: str, case_or_control: str, colaus_id: str) -> InjectionRole:
    """Authoritative role assignment for CoLaus runs (immune to `_istd_mix` spiked into every sample)."""
    low_fn = filename.lower()
    low_t = mzmine_type.lower()
    if "dilutedqc" in low_fn or "diluted_qc" in low_fn:
        return InjectionRole.DILUTION_QC
    if "pooledqc" in low_fn or "pooled_qc" in low_fn or low_t == "qc":
        return InjectionRole.POOLED_QC
    if "blank" in low_fn or low_t == "blank":
        return InjectionRole.BLANK
    if "_nist_" in low_fn or low_fn.endswith("_nist.mzml") or "nist_" in low_fn:
        return InjectionRole.REFERENCE_STANDARD
    if case_or_control or colaus_id or low_t == "sample":
        return InjectionRole.BIOLOGICAL
    return InjectionRole.UNKNOWN


def parse_colaus_metadata_csv(csv_path: Path, polarity: str) -> tuple[pd.DataFrame, dict[str, RunMetadata]]:
    """Parse a CoLaus NEG or POS metadata CSV into an enriched DataFrame and RunMetadata map."""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    pol_norm = "negative" if polarity.lower().startswith("neg") else "positive"
    assay_id = f"polar_{'neg' if pol_norm == 'negative' else 'pos'}"

    rows: list[dict[str, object]] = []
    for idx, rec in df.iterrows():
        fname = _clean_val(rec.get("filename"))
        if not fname:
            continue
        run_id = _strip_ms_ext(fname)
        batch = _clean_val(rec.get("batch"))
        batch_num = _parse_batch_num(batch)
        samp_num_s = _clean_val(rec.get("samp_number"))
        samp_num = int(samp_num_s) if samp_num_s.isdigit() else int(idx)
        run_date = _clean_val(rec.get("run_date"))
        mzmine_t = _clean_val(rec.get("mzmine_sample_type"))
        cc = _clean_val(rec.get("case_or_control"))
        cid = _clean_val(rec.get("colaus_identifier"))
        pair_num = _clean_val(rec.get("pair_number"))
        sex = _clean_val(rec.get("sex"))
        role = infer_colaus_role(mzmine_t, fname, cc, cid)
        biospecimen_id = f"COLAUS_{cid}" if cid else ""

        rows.append(
            {
                "run_id": run_id,
                "filename": fname,
                "study_id": STUDY_ID,
                "assay_id": assay_id,
                "polarity": pol_norm,
                "batch": batch,
                "batch_num": batch_num,
                "samp_number": samp_num,
                "run_day": _clean_val(rec.get("run_day")),
                "run_date": run_date,
                "mzmine_sample_type": mzmine_t,
                "role": role.value,
                "case_or_control": cc,
                "colaus_identifier": cid,
                "biospecimen_id": biospecimen_id,
                "pair_number": pair_num,
                "sex": sex,
                "age": _clean_val(rec.get("age")),
                "hypertension": _clean_val(rec.get("hypertension")),
                "diabetes": _clean_val(rec.get("diabetes")),
                "body_mass_index": _clean_val(rec.get("body_mass_index")),
            }
        )

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        return out_df, {}

    # Assign exact global chronological acquisition order across all batches
    sort_df = out_df.sort_values(["batch_num", "run_date", "samp_number"], kind="mergesort")
    order_map = {str(rid): i + 1 for i, rid in enumerate(sort_df["run_id"].tolist())}
    out_df["batch_order"] = [order_map[str(rid)] for rid in out_df["run_id"].tolist()]

    meta_lookup: dict[str, RunMetadata] = {}
    for rec in out_df.to_dict(orient="records"):
        rid = str(rec["run_id"])
        fname = str(rec["filename"])
        rm = RunMetadata(
            run_id=rid,
            study_id=STUDY_ID,
            repository="client_colaus",
            filename=fname,
            assay_id=assay_id,
            biospecimen_id=str(rec["biospecimen_id"]) or None,
            batch_id=str(rec["batch"]) or None,
            role=InjectionRole(str(rec["role"])),
            injection_timestamp=_parse_iso_dt(str(rec["run_date"])),
            injection_order=int(rec["batch_order"]),
            modality=ModalityTag(
                instrument_model="Agilent Q-TOF",
                mass_analyzer="qtof",
                polarity=pol_norm,
                chromatography="hilic",
                has_dda_ms2=True,
            ),
            ncbi_taxon="Homo sapiens",
            uberon_tissue="blood plasma",
            biological_sex=str(rec["sex"]) or None,
            phenotype_label=str(rec["case_or_control"]) or None,
            factors={
                "batch": str(rec["batch"]),
                "batch_num": str(rec["batch_num"]),
                "batch_order": str(rec["batch_order"]),
                "samp_number": str(rec["samp_number"]),
                "pair_number": str(rec["pair_number"]),
                "colaus_identifier": str(rec["colaus_identifier"]),
                "sex": str(rec["sex"]),
                "case_or_control": str(rec["case_or_control"]),
                "run_date": str(rec["run_date"]),
            },
        )
        meta_lookup[fname] = rm
        meta_lookup[rid] = rm

    return out_df, meta_lookup


def _index_s3_mzml_prefix(s3_prefix: str) -> dict[str, str]:
    """Recursively list all `.mzML`/`.mzML.gz` objects under s3_prefix indexed by lowercased basename & stem."""
    import boto3  # type: ignore[import-not-found]

    bucket, base_key = _parse_s3_uri(s3_prefix)
    prefix = f"{base_key}/" if base_key else ""
    client = boto3.client("s3")
    paginator = client.get_paginator("list_objects_v2")
    index: dict[str, str] = {}
    n_found = 0
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = str(obj["Key"])
            name = Path(key).name
            low = name.lower()
            if not low.endswith((".mzml", ".mzml.gz", ".mzxml", ".mzxml.gz")):
                continue
            uri = f"s3://{bucket}/{key}"
            index[low] = uri
            index.setdefault(_strip_ms_ext(name).lower(), uri)
            n_found += 1
    print(f"[s3-index] Found {n_found} mzML/mzXML objects under {s3_prefix}", flush=True)
    return index


def _stream_download_and_parse(args: tuple[str, str, str, bool]) -> tuple[MS1Run, int]:
    """Download one mzML from S3 into tmp_dir, parse to compact MS1Run, and delete raw file immediately."""
    fname, uri, tmp_dir_s, keep_raw = args
    dst = Path(tmp_dir_s) / Path(uri).name
    try:
        s3_download_file(uri, dst)
        sz = int(dst.stat().st_size) if dst.exists() else 0
        run = read_mzml(dst, load_ms2=False)
        return run, sz
    finally:
        if not keep_raw:
            dst.unlink(missing_ok=True)


def _extract_one_polarity(
    *,
    polarity: str,
    meta_csv: Path,
    s3_index: dict[str, str],
    output_dir: Path,
    s3_output_prefix: str | None,
    tmp_root: Path | None,
    workers: int,
    min_dqs: float,
    keep_raw: bool,
    force: bool,
) -> dict[str, object]:
    pol_short = "neg" if polarity.lower().startswith("neg") else "pos"
    assay_id = f"polar_{pol_short}"
    unit_id = f"{STUDY_ID}__{assay_id}"
    unit_dir = output_dir / unit_id

    meta_df, meta_lookup = parse_colaus_metadata_csv(meta_csv, polarity=polarity)
    if meta_df.empty:
        raise RuntimeError(f"Empty metadata CSV: {meta_csv}")

    if not force and (unit_dir / "features.parquet").exists() and (unit_dir / "client_metadata.csv").exists():
        print(f"[{unit_id}] Already extracted at {unit_dir} (use --force to re-extract).", flush=True)
        return {"unit_id": unit_id, "status": "cached", "output_dir": str(unit_dir)}

    matched: list[tuple[str, str]] = []
    missing: list[str] = []
    for rec in meta_df.to_dict(orient="records"):
        fname = str(rec["filename"])
        rid = str(rec["run_id"])
        uri = s3_index.get(fname.lower()) or s3_index.get(rid.lower())
        if uri is not None:
            matched.append((fname, uri))
        else:
            missing.append(fname)

    print(
        f"[{unit_id}] Matched {len(matched)}/{len(meta_df)} files in S3 "
        f"(missing={len(missing)}, biological={(meta_df['role'] == 'biological').sum()}, "
        f"qc={(meta_df['role'] == 'pooled_qc').sum()})",
        flush=True,
    )
    if missing:
        print(f"[{unit_id}] First missing examples: {missing[:5]}", flush=True)
    if len(matched) < 4:
        raise RuntimeError(f"Too few matched mzML files for {unit_id}: {len(matched)}")

    base_tmp = tmp_root if tmp_root is not None else (output_dir / "_tmp_stream")
    base_tmp.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(tempfile.mkdtemp(prefix=f"colaus_{pol_short}_", dir=str(base_tmp)))
    t0 = time.perf_counter()
    try:
        n_w = max(1, min(workers, len(matched)))
        print(
            f"[{unit_id}] Streaming S3 -> parse MS1Run -> delete raw mzML ({len(matched)} files, {n_w} workers, <2 GB disk)...",
            flush=True,
        )
        tasks = [(fname, uri, str(raw_dir), keep_raw) for fname, uri in matched]
        runs: list[MS1Run] = []
        tot_bytes = 0
        if n_w == 1:
            for idx_f, t_item in enumerate(tasks, start=1):
                r_obj, sz = _stream_download_and_parse(t_item)
                runs.append(r_obj)
                tot_bytes += sz
                if idx_f % 50 == 0 or idx_f == len(tasks):
                    print(
                        f"  [{unit_id}] streamed {idx_f}/{len(tasks)} runs ({tot_bytes / (1024**3):.2f} GB read, "
                        f"{time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
        else:
            with ProcessPoolExecutor(max_workers=n_w) as pool:
                for idx_f, (r_obj, sz) in enumerate(pool.map(_stream_download_and_parse, tasks), start=1):
                    runs.append(r_obj)
                    tot_bytes += sz
                    if idx_f % 50 == 0 or idx_f == len(tasks):
                        print(
                            f"  [{unit_id}] streamed {idx_f}/{len(tasks)} runs ({tot_bytes / (1024**3):.2f} GB read, "
                            f"{time.perf_counter() - t0:.1f}s)",
                            flush=True,
                        )

        io_sec = time.perf_counter() - t0
        n_prof = sum(1 for r in runs if r.was_profile)
        tot_c = sum(r.n_centroids for r in runs)
        print(
            f"[{unit_id}] Streamed & parsed {len(runs)} runs ({tot_bytes / (1024**3):.2f} GB raw, "
            f"{tot_c:,} centroids, profile={n_prof}) in {io_sec:.1f}s",
            flush=True,
        )

        # Preserve authoritative acquisition order & roles from CoLaus metadata CSV
        order_lookup = {str(r): int(o) for r, o in zip(meta_df["run_id"], meta_df["batch_order"], strict=True)}
        runs.sort(key=lambda r: (order_lookup.get(r.run_id, 10**9), r.run_id))
        for ord_i, r in enumerate(runs):
            r.injection_order = ord_i
            fname_r = r.filepath.name if r.filepath is not None else f"{r.run_id}.mzML"
            cm = meta_lookup.get(fname_r) or meta_lookup.get(r.run_id)
            if cm is not None:
                if cm.role != InjectionRole.UNKNOWN:
                    r.role = cm.role
                if cm.dilution_factor is not None:
                    r.dilution_factor = cm.dilution_factor

        enriched_meta = _build_enriched_run_metadata(
            runs,
            study_id=STUDY_ID,
            assay_id=assay_id,
            repository="client_colaus",
            catalog_metadata=meta_lookup,
        )
        dilution_factors = [r.dilution_factor for r in runs]

        unit_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{unit_id}] Running Phase 1 consensus extraction ({workers} workers)...", flush=True)
        ext = extract_study(
            runs,
            study_id=STUDY_ID,
            min_dqs=min_dqs,
            max_workers=workers,
            keep_audit_overlays=False,
            release_raw_arrays=True,
        )
        ext.timings_sec["io_stream"] = round(io_sec, 3)
        ext.timings_sec["wall_total"] = round(io_sec + ext.timings_sec["total"], 3)
        paths = export_feature_outputs(
            ext.result,
            unit_dir,
            groups=ext.groups,
            paired_ms2_ids=set(ext.paired_ms2.keys()),
            paired_ms2=ext.paired_ms2,
            run_metadata=enriched_meta,
            timings_sec=ext.timings_sec,
            dilution_factors=dilution_factors,
            write_csv=False,
            patch_float16=True,
        )

        # Save authoritative client metadata table + ensure runs_metadata.parquet retains exact order/roles
        meta_df.to_csv(unit_dir / "client_metadata.csv", index=False)
        rm_path = unit_dir / "runs_metadata.parquet"
        if rm_path.exists():
            rm_df = pd.read_parquet(rm_path)
            c_idx = meta_df.set_index("run_id")
            for col_src, col_dst in (
                ("batch", "batch_id"),
                ("batch_order", "injection_order"),
                ("role", "role"),
                ("sex", "biological_sex"),
                ("case_or_control", "phenotype_label"),
                ("biospecimen_id", "biospecimen_id"),
            ):
                mapped = [
                    c_idx.at[str(r), col_src] if str(r) in c_idx.index and str(c_idx.at[str(r), col_src]) != "" else None
                    for r in rm_df["run_id"].tolist()
                ]
                rm_df[col_dst] = mapped
            rm_df.to_parquet(rm_path, index=False)

        summary_data = json.loads(paths["summary"].read_text(encoding="utf-8"))
        summary_data["unit_id"] = unit_id
        summary_data["assay_id"] = assay_id
        summary_data["repository"] = "client_colaus"
        summary_data["timings_sec"]["io_stream"] = round(io_sec, 2)
        paths["summary"].write_text(json.dumps(summary_data, indent=2), encoding="utf-8")

        s3_dst = None
        if s3_output_prefix:
            s3_dst = s3_upload_dir(unit_dir, f"{s3_output_prefix.rstrip('/')}/{unit_id}")
            print(f"[{unit_id}] Uploaded extracted unit -> {s3_dst}", flush=True)

        return {
            "unit_id": unit_id,
            "status": "ok",
            "n_runs": len(ext.result.sample_ids),
            "n_features": len(ext.result.features),
            "io_stream_sec": round(io_sec, 1),
            "extract_sec": round(float(ext.timings_sec.get("wall_total", ext.timings_sec["total"])), 1),
            "output_dir": str(unit_dir),
            "s3_prefix": s3_dst,
        }
    finally:
        if not keep_raw:
            shutil.rmtree(raw_dir, ignore_errors=True)


def _resolve_meta_path(path_or_uri: str, cache_dir: Path) -> Path:
    if path_or_uri.startswith("s3://"):
        dst = cache_dir / Path(path_or_uri).name
        s3_download_file(path_or_uri, dst)
        return dst
    return Path(path_or_uri)


def main() -> None:
    parser = argparse.ArgumentParser(description="One-time Phase 1 extraction for paired CoLaus client evaluation.")
    parser.add_argument("--s3-mzml-prefix", default=DEFAULT_S3_MZML_PREFIX, help="S3 prefix containing CoLaus .mzML files.")
    parser.add_argument("--neg-meta", required=True, help="Local path or s3:// URI to 20261207_colaus_neg_metadata.csv.")
    parser.add_argument("--pos-meta", required=True, help="Local path or s3:// URI to 20261207_colaus_pos_metadata.csv.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Local output dir for extracted units.")
    parser.add_argument(
        "--s3-output-prefix",
        default=None,
        help="Optional S3 prefix to upload extracted units (e.g. s3://.../chromafm/client_eval/colaus).",
    )
    parser.add_argument("--workers", type=int, default=8, help="Phase 1 parallel stream/extraction workers.")
    parser.add_argument(
        "--tmp-dir",
        default=None,
        help="Optional scratch dir for transient single-file streaming (defaults to <output-dir>/_tmp_stream, <2 GB peak).",
    )
    parser.add_argument("--download-workers", type=int, default=16, help="(Deprecated alias; streaming uses --workers.)")
    parser.add_argument("--min-dqs", type=float, default=0.35, help="Phase 1 minimum DQS threshold.")
    parser.add_argument("--keep-raw", action="store_true", help="Keep temporary downloaded raw .mzML files.")
    parser.add_argument("--force", action="store_true", help="Re-extract even if already present in --output-dir.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(args.tmp_dir) if args.tmp_dir else (out_dir / "_tmp_stream")
    neg_csv = _resolve_meta_path(args.neg_meta, out_dir)
    pos_csv = _resolve_meta_path(args.pos_meta, out_dir)

    s3_index = _index_s3_mzml_prefix(args.s3_mzml_prefix)
    results = {}
    for pol, csv_p in (("neg", neg_csv), ("pos", pos_csv)):
        results[pol] = _extract_one_polarity(
            polarity=pol,
            meta_csv=csv_p,
            s3_index=s3_index,
            output_dir=out_dir,
            s3_output_prefix=args.s3_output_prefix,
            tmp_root=tmp_root,
            workers=args.workers,
            min_dqs=args.min_dqs,
            keep_raw=args.keep_raw,
            force=args.force,
        )
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
