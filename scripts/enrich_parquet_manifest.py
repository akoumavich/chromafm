"""Enrich the 268k S3 Parquet corpus (v0.1.0 + v0.2.0) with ISA-Tab & mwTab metadata and LC-HRMS QC flags.

Runs 100% on CPU (safe to run alongside GPU training) with resumable per-study JSON caching:
  1. Loads & inner-joins `manifest/subset.parquet` + `stats/file_stats.parquet` across v0.1.0 & v0.2.0.
  2. Applies transparent LC-HRMS quality filters (drops GC-MS EI/CI, quadrupole, direct infusion,
     polarity switching, and <30 MS1 scans / <30s RT span).
  3. Harvests missing biological & experimental metadata from the internet:
       - MetaboLights (MTBLS): fast root-level ISA-Tab (`i_*.txt`, `s_*.txt`, `a_*.txt`) — zero FILES/ crawl.
       - Metabolomics Workbench (ST): MW REST mwTab (`harvest_mw_study(..., probe_raw_zip=False)`).
       - MassIVE (MSV): cleans Pan-ReDU columns already embedded in manifest + infers clean assay partitions.
  4. Writes harmonized `enriched_manifest_v01_v02.parquet` locally and to S3, plus a detailed audit summary.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
import re
import time
from typing import Any

import boto3
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from chromafm.corpus.metabolights import (
    MTBLS_FTP_BASE,
    _SKIP_ASSAY_RE,
    _http_get_text,
    _list_directory_hrefs,
    parse_isa_assay_table,
    parse_isa_sample_table,
)
from chromafm.corpus.metabolomics_workbench import harvest_mw_study
from chromafm.corpus.schema import infer_chromatography, infer_polarity
from chromafm.corpus.worker import s3_upload_file
from chromafm.extractor.io import infer_injection_role, infer_mass_analyzer

DEFAULT_SUBSETS = [
    "s3://sagemaker-eu-central-2-302263068870/qiaochu_folder/datasets-construction/corpus-v0.4.0_subset-v0.1.0/",
    "s3://sagemaker-eu-central-2-302263068870/qiaochu_folder/datasets-construction/corpus-v0.4.0_subset-v0.2.0/",
]
DEFAULT_CHROMAFM_CORPUS = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/corpus/"
DEFAULT_S3_OUT = (
    "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/"
    "datasets-construction/enriched_manifest_v01_v02.parquet"
)

_PLACEHOLDER_VALS = {
    "",
    "na",
    "n/a",
    "nan",
    "none",
    "null",
    "unknown",
    "not specified",
    "not applicable",
    "not_applicable",
    "not available",
    "ml import: not available",
    "missing",
    "-",
    "--",
    "one",
}


def _parse_s3(uri: str) -> tuple[str, str]:
    rest = uri.replace("s3://", "", 1)
    bucket, _, key = rest.partition("/")
    return bucket, key.strip("/")


def _read_parquet_s3(s3, bucket: str, key: str) -> pd.DataFrame:
    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    return pq.ParquetFile(io.BytesIO(body)).read().to_pandas()


def _clean_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    sl = s.lower()
    if sl in _PLACEHOLDER_VALS:
        return ""
    if sl.endswith("_nan") or sl.endswith("_none") or sl.endswith("_not specified"):
        return ""
    return s


def _strip_ms_exts(name: str) -> str:
    s = Path(name).name
    for suf in (".parquet", ".gz", ".mzml", ".mzML", ".mzxml", ".mzXML", ".raw", ".RAW", ".wiff", ".d"):
        if s.lower().endswith(suf.lower()):
            s = s[: -len(suf)]
    return s


def _norm_polarity(raw: Any, fallback_text: str = "") -> str:
    s = _clean_str(raw).lower()
    if s in {"pos", "positive", "+", "esi+"} or "positive" in s:
        return "positive"
    if s in {"neg", "negative", "-", "esi-"} or "negative" in s:
        return "negative"
    if "switch" in s or "alternat" in s:
        return "switching"
    if fallback_text:
        p = infer_polarity(fallback_text)
        if p != "unknown":
            return p
    return "unknown"


def _norm_analyzer(raw: Any, inst_text: str = "") -> str:
    s = _clean_str(raw).lower()
    if s == "tof":
        return "qtof"
    if s in {"orbitrap", "qtof", "timstof", "fticr", "quadrupole"}:
        return s
    if inst_text:
        a = infer_mass_analyzer(inst_text)
        if a != "unknown":
            return a
    return "unknown"


def _norm_role(manifest_role: Any, filename: str, meta_role: str = "") -> str:
    fn_role, _ = infer_injection_role(filename)
    # Explicit blank / dilution / standard in filename wins over generic biological/qc
    if fn_role.value in {"blank", "dilution_qc", "reference_standard"}:
        return fn_role.value
    mr = _clean_str(manifest_role).lower()
    if mr in {"pooledqc", "pooled_qc", "qc"}:
        return "pooled_qc"
    if mr in {"standard", "reference_standard"}:
        return "reference_standard"
    if mr == "blank":
        return "blank"
    if meta_role and meta_role != "biological":
        return meta_role
    if fn_role.value != "biological":
        return fn_role.value
    return "biological"


def _list_existing_chromafm_studies(s3, uri: str) -> set[str]:
    bucket, prefix = _parse_s3(uri)
    pfx = f"{prefix}/" if prefix and not prefix.endswith("/") else prefix
    paginator = s3.get_paginator("list_objects_v2")
    studies: set[str] = set()
    for page in paginator.paginate(Bucket=bucket, Prefix=pfx, Delimiter="/"):
        for cp in page.get("CommonPrefixes", []):
            unit = str(cp["Prefix"]).rstrip("/").split("/")[-1]
            if not unit.startswith("_"):
                studies.add(unit.split("__", 1)[0])
    return studies


def _fetch_mtbls_isatab_fast(study_id: str, study_filenames: list[str], cache_dir: Path) -> dict[str, Any]:
    """Fast ISA-Tab-only MetaboLights harvester (fetches ONLY root i_/s_/a_*.txt, zero FILES/ crawl)."""
    cache_path = cache_dir / f"mtbls_{study_id}.json"
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    study_url = f"{MTBLS_FTP_BASE}/{study_id}/"
    root_hrefs = _list_directory_hrefs(study_url)
    if not root_hrefs:
        res = {"study_id": study_id, "ok": False, "title": "", "runs": []}
        cache_path.write_text(json.dumps(res), encoding="utf-8")
        return res

    title = ""
    inv_files = [h for h in root_hrefs if h.startswith("i_") and h.endswith(".txt")]
    if inv_files:
        inv_txt = _http_get_text(study_url + inv_files[0], retries=2, timeout=20)
        if inv_txt:
            for ln in inv_txt.splitlines():
                if ln.startswith("Study Title"):
                    parts = ln.split("\t", 1)
                    if len(parts) == 2:
                        title = parts[1].strip().strip('"')
                    break

    sample_map: dict[str, dict[str, object]] = {}
    for sf in [h for h in root_hrefs if h.startswith("s_") and h.endswith(".txt")]:
        s_txt = _http_get_text(study_url + sf, retries=2, timeout=25)
        if s_txt:
            sample_map.update(parse_isa_sample_table(s_txt))

    # Build synthetic mzml_url_index directly from our S3 filenames so parse_isa_assay_table resolves stems too!
    mzml_index: dict[str, str] = {}
    for fn in study_filenames:
        bn = Path(fn).name
        mzml_index[bn] = bn
        mzml_index[bn.lower()] = bn
        stem = _strip_ms_exts(bn).lower()
        mzml_index[f"{stem}.mzml"] = bn

    a_files = [h for h in root_hrefs if h.startswith("a_") and h.endswith(".txt") and not _SKIP_ASSAY_RE.search(h)]
    run_recs: list[dict[str, Any]] = []
    for af in a_files:
        a_txt = _http_get_text(study_url + af, retries=2, timeout=25)
        if not a_txt:
            continue
        parsed = parse_isa_assay_table(study_id, af, a_txt, sample_map, mzml_index)
        for r in parsed:
            run_recs.append(
                {
                    "filename": r.filename,
                    "run_id": r.run_id,
                    "assay_id": r.assay_id,
                    "biospecimen_id": r.biospecimen_id or "",
                    "batch_id": r.batch_id or "",
                    "role": r.role.value,
                    "instrument_model": r.modality.instrument_model,
                    "mass_analyzer": r.modality.mass_analyzer,
                    "polarity": r.modality.polarity,
                    "chromatography": r.modality.chromatography,
                    "species": r.ncbi_taxon or "",
                    "matrix": r.uberon_tissue or "",
                    "disease": r.doid_disease or "",
                    "sex": r.biological_sex or "",
                    "life_stage": r.life_stage or "",
                    "phenotype_label": r.phenotype_label or "",
                    "factors": r.factors or {},
                }
            )

    res = {"study_id": study_id, "ok": len(run_recs) > 0, "title": title, "runs": run_recs}
    cache_path.write_text(json.dumps(res), encoding="utf-8")
    return res


def _fetch_mw_study_fast(study_id: str, cache_dir: Path) -> dict[str, Any]:
    """Harvest mwTab metadata for one Metabolomics Workbench study (no raw-zip HEAD probe)."""
    cache_path = cache_dir / f"st_{study_id}.json"
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    try:
        cat = harvest_mw_study(study_id, probe_raw_zip=False)
    except Exception:
        cat = None

    run_recs: list[dict[str, Any]] = []
    title = ""
    if cat is not None:
        title = cat.title or ""
        for r in cat.runs:
            run_recs.append(
                {
                    "filename": r.filename,
                    "run_id": r.run_id,
                    "assay_id": r.assay_id,
                    "biospecimen_id": r.biospecimen_id or "",
                    "batch_id": r.batch_id or "",
                    "role": r.role.value,
                    "instrument_model": r.modality.instrument_model,
                    "mass_analyzer": r.modality.mass_analyzer,
                    "polarity": r.modality.polarity,
                    "chromatography": r.modality.chromatography,
                    "species": r.ncbi_taxon or "",
                    "matrix": r.uberon_tissue or "",
                    "disease": r.doid_disease or "",
                    "sex": r.biological_sex or "",
                    "life_stage": r.life_stage or "",
                    "phenotype_label": r.phenotype_label or "",
                    "factors": r.factors or {},
                }
            )

    res = {"study_id": study_id, "ok": len(run_recs) > 0, "title": title, "runs": run_recs}
    cache_path.write_text(json.dumps(res), encoding="utf-8")
    return res


def _build_run_lookup(run_recs: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    by_name: dict[str, dict[str, Any]] = {}
    by_stem: dict[str, dict[str, Any]] = {}
    study_fallback: dict[str, Any] = {}
    for rec in run_recs:
        fn = str(rec.get("filename") or "").strip()
        rid = str(rec.get("run_id") or "").strip()
        if fn:
            by_name[Path(fn).name.lower()] = rec
            by_stem[_strip_ms_exts(fn).lower()] = rec
        if rid:
            by_stem[rid.lower()] = rec
            by_stem[_strip_ms_exts(rid).lower()] = rec
        if not study_fallback:
            study_fallback = {
                "instrument_model": rec.get("instrument_model", ""),
                "mass_analyzer": rec.get("mass_analyzer", ""),
                "chromatography": rec.get("chromatography", ""),
                "species": rec.get("species", ""),
                "matrix": rec.get("matrix", ""),
                "assay_id": rec.get("assay_id", ""),
            }
    return by_name, by_stem, study_fallback


def _infer_fallback_assay_id(robust_key: str, polarity: str, chromatography: str) -> str:
    """Derive a clean method/assay slug from parent folder + chromatography + polarity when ISA/mwTab lacks one."""
    parts = [p for p in str(robust_key).split("/") if p]
    # Drop repo/study prefix and filename
    mid = parts[2:-1] if len(parts) >= 4 else []
    ignore = {"files", "derived_files", "raw_files", "ccms_peak", "peak", "mzml", "mzxml", "raw", "data"}
    meaningful = [p for p in mid if p.lower() not in ignore]
    folder_slug = re.sub(r"[^A-Za-z0-9_\-]+", "_", "_".join(meaningful[-2:])).strip("_")[:36] if meaningful else ""
    chrom_tok = chromatography if chromatography not in ("", "unknown") else ""
    pol_tok = polarity[:3] if polarity in ("positive", "negative") else ""
    toks = [t for t in (folder_slug, chrom_tok, pol_tok) if t]
    if not toks:
        return "assay_default"
    # Deduplicate overlapping tokens (e.g. NEG folder + neg suffix)
    out_toks: list[str] = []
    joined_low = ""
    for t in toks:
        if t.lower() not in joined_low:
            out_toks.append(t)
            joined_low += "_" + t.lower()
    return "_".join(out_toks)[:48]


def _ensure_polarity_in_assay(assay_id: str, polarity: str) -> str:
    aid = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(assay_id or "").strip()).strip("_")[:48] or "assay1"
    if polarity in ("positive", "negative"):
        short = polarity[:3]
        if not re.search(rf"(?:^|[_\-]){short}(?:$|[_\-\d])", aid, flags=re.IGNORECASE):
            aid = f"{aid}_{short}"
    return aid


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich v0.1.0+v0.2.0 Parquet corpus manifest with ISA-Tab/mwTab & LC-HRMS QC.")
    parser.add_argument("--subsets", nargs="+", default=DEFAULT_SUBSETS)
    parser.add_argument("--chromafm-corpus", default=DEFAULT_CHROMAFM_CORPUS)
    parser.add_argument("--cache-dir", default="/tmp/chromafm_meta_harvest_cache")
    parser.add_argument("--output-parquet", default="/tmp/enriched_manifest_v01_v02.parquet")
    parser.add_argument("--output-summary", default="/tmp/enriched_manifest_summary.json")
    parser.add_argument("--s3-output", default=DEFAULT_S3_OUT, help="Optional S3 URI to upload enriched parquet ('none' to skip).")
    parser.add_argument("--workers", type=int, default=16, help="Concurrent HTTP metadata harvest threads.")
    parser.add_argument("--skip-internet-harvest", action="store_true", help="Skip EBI/MW HTTP calls (use manifest+cache only).")
    args = parser.parse_args()

    t0 = time.perf_counter()
    s3 = boto3.client("s3")
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load and inner-join manifest/subset.parquet + stats/file_stats.parquet for each subset
    dfs: list[pd.DataFrame] = []
    for uri in args.subsets:
        bucket, prefix = _parse_s3(uri)
        sub_name = prefix.split("/")[-1]
        print(f"[load] Reading manifest + file_stats from {sub_name}...", flush=True)
        man = _read_parquet_s3(s3, bucket, f"{prefix}/manifest/subset.parquet")
        fstats = _read_parquet_s3(s3, bucket, f"{prefix}/stats/file_stats.parquet")
        keep_fs = [c for c in ("robust_key", "subset_version", "parquet_uri", "parquet_bytes", "start_time", "n_scans", "n_ms1", "n_ms2", "rt_span_s") if c in fstats.columns]
        # Avoid duplicate columns on join; prefer file_stats for parquet_uri/parquet_bytes/start_time/n_ms1/n_ms2/rt_span_s
        drop_from_man = [c for c in keep_fs if c != "robust_key" and c in man.columns]
        merged = man.drop(columns=drop_from_man).merge(fstats[keep_fs], on="robust_key", how="inner")
        if "n_ms1" not in merged.columns:
            merged["n_ms1"] = merged["n_scans"]
        if "n_ms2" not in merged.columns:
            merged["n_ms2"] = 0
        merged["subset_name"] = sub_name
        print(f"  -> {sub_name}: manifest={len(man):,}, file_stats={len(fstats):,}, joined={len(merged):,}", flush=True)
        dfs.append(merged)

    df = pd.concat(dfs, ignore_index=True)
    # Deduplicate by robust_key if any overlap exists
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["robust_key"], keep="first").reset_index(drop=True)
    print(f"[load] Combined {len(df):,} unique converted Parquet runs (dedup_dropped={before_dedup - len(df)})", flush=True)

    existing_studies = _list_existing_chromafm_studies(s3, args.chromafm_corpus)
    print(f"[load] Found {len(existing_studies)} existing studies in {args.chromafm_corpus}", flush=True)

    # 2. Transparent LC-HRMS quality gate
    an_col = df["analyzer"].fillna("").astype(str).str.lower().str.strip()
    ion_col = df["ionization"].fillna("").astype(str).str.lower().str.strip()
    pol_col = df["polarity"].fillna("").astype(str).str.lower().str.strip()
    di_col = df["is_direct_infusion"].fillna(False).astype(bool)
    sw_col = df["is_polarity_switching"].fillna(False).astype(bool) | (pol_col == "switching")
    nms1_col = pd.to_numeric(df["n_ms1"], errors="coerce").fillna(0)
    rtspan_col = pd.to_numeric(df["rt_span_s"], errors="coerce").fillna(0.0)

    reject_reason = np.full(len(df), "", dtype=object)
    m_quad = an_col == "quadrupole"
    m_gc = ion_col.isin({"ei", "ci"})
    m_di = di_col
    m_sw = sw_col
    m_short = (nms1_col < 30) | (rtspan_col < 30.0)
    # Assign primary reject reason in priority order
    for mask, label in (
        (m_gc, "gcms_ei_ci"),
        (m_quad, "non_hrms_quadrupole"),
        (m_di, "direct_infusion"),
        (m_sw, "polarity_switching"),
        (m_short, "too_few_ms1_or_short_rt"),
    ):
        set_mask = (reject_reason == "") & mask.to_numpy()
        reject_reason[set_mask] = label

    lc_hrms_pass = reject_reason == ""
    print(
        f"[qc-gate] LC-HRMS pass={int(lc_hrms_pass.sum()):,}/{len(df):,} "
        f"| reject breakdown: {dict(Counter(reject_reason[~lc_hrms_pass]))}",
        flush=True,
    )

    # 3. Parallel internet metadata harvest for MTBLS (ISA-Tab) and ST (mwTab)
    mtbls_files_by_study: dict[str, list[str]] = {}
    st_studies: set[str] = set()
    for repo_val, sid_val, rkey_val in zip(df["repo"], df["study"], df["robust_key"]):
        r_u = str(repo_val).upper()
        s_s = str(sid_val).strip()
        if r_u == "MTBLS":
            mtbls_files_by_study.setdefault(s_s, []).append(str(rkey_val))
        elif r_u == "ST":
            st_studies.add(s_s)

    mtbls_harvest: dict[str, dict[str, Any]] = {}
    st_harvest: dict[str, dict[str, Any]] = {}

    if not args.skip_internet_harvest:
        print(
            f"[harvest] Fetching ISA-Tab for {len(mtbls_files_by_study)} MTBLS studies & "
            f"mwTab for {len(st_studies)} ST studies ({args.workers} threads)...",
            flush=True,
        )
        t_h = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
            futs: dict[Any, tuple[str, str]] = {}
            for sid, fns in sorted(mtbls_files_by_study.items()):
                futs[pool.submit(_fetch_mtbls_isatab_fast, sid, fns, cache_dir)] = ("MTBLS", sid)
            for sid in sorted(st_studies):
                futs[pool.submit(_fetch_mw_study_fast, sid, cache_dir)] = ("ST", sid)
            done = 0
            tot = len(futs)
            for fut in as_completed(futs):
                repo_k, sid_k = futs[fut]
                try:
                    res = fut.result()
                except Exception:
                    res = {"study_id": sid_k, "ok": False, "title": "", "runs": []}
                if repo_k == "MTBLS":
                    mtbls_harvest[sid_k] = res
                else:
                    st_harvest[sid_k] = res
                done += 1
                if done % 100 == 0 or done == tot:
                    n_m_ok = sum(1 for v in mtbls_harvest.values() if v.get("ok"))
                    n_s_ok = sum(1 for v in st_harvest.values() if v.get("ok"))
                    print(
                        f"  [harvest] {done}/{tot} studies done ({time.perf_counter() - t_h:.1f}s) | "
                        f"MTBLS_ok={n_m_ok}/{len(mtbls_harvest)} | ST_ok={n_s_ok}/{len(st_harvest)}",
                        flush=True,
                    )

    # Build fast per-study run lookups
    mtbls_lookups = {sid: _build_run_lookup(v.get("runs", [])) for sid, v in mtbls_harvest.items()}
    st_lookups = {sid: _build_run_lookup(v.get("runs", [])) for sid, v in st_harvest.items()}

    # 4. Harmonize every row into canonical ChromaFM enriched manifest
    records: list[dict[str, Any]] = []
    for row_idx, row in enumerate(df.itertuples(index=False)):
        repo = str(getattr(row, "repo", "")).upper()
        sid = str(getattr(row, "study", "")).strip()
        rkey = str(getattr(row, "robust_key", ""))
        fname = Path(rkey).name
        stem = _strip_ms_exts(fname)
        fname_l = fname.lower()
        stem_l = stem.lower()

        # Look up harvested ISA-Tab / mwTab metadata
        h_rec: dict[str, Any] | None = None
        h_fb: dict[str, Any] = {}
        meta_src = "redu" if _clean_str(getattr(row, "metadata_sources", "")) else "manifest_only"

        if repo == "MTBLS" and sid in mtbls_lookups:
            by_n, by_s, h_fb = mtbls_lookups[sid]
            h_rec = by_n.get(fname_l) or by_s.get(stem_l)
            if h_rec is not None:
                meta_src = "isa_tab"
            elif h_fb:
                meta_src = "isa_tab_study"
        elif repo == "ST" and sid in st_lookups:
            by_n, by_s, h_fb = st_lookups[sid]
            h_rec = by_n.get(fname_l) or by_s.get(stem_l)
            if h_rec is not None:
                meta_src = "mwtab"
            elif h_fb:
                meta_src = "mwtab_study"

        # Polarity: manifest > ISA/mwTab > ReDU > filename
        pol = _norm_polarity(getattr(row, "polarity", ""), fallback_text="")
        if pol == "unknown" and h_rec:
            pol = _norm_polarity(h_rec.get("polarity", ""))
        if pol == "unknown":
            pol = _norm_polarity(getattr(row, "redu_IonizationSourceAndPolarity", ""), fallback_text=rkey)

        # Instrument & analyzer
        inst_model = (
            _clean_str(h_rec.get("instrument_model", "") if h_rec else "")
            or _clean_str(getattr(row, "redu_MassSpectrometer", ""))
            or _clean_str(h_fb.get("instrument_model", ""))
            or "unknown"
        )
        analyzer = _norm_analyzer(getattr(row, "analyzer", ""), inst_text=inst_model)
        if analyzer == "unknown" and h_rec:
            analyzer = _norm_analyzer(h_rec.get("mass_analyzer", ""), inst_text=inst_model)

        # Chromatography: ISA/mwTab > ReDU > study fallback > path hint
        chrom = ""
        if h_rec and _clean_str(h_rec.get("chromatography", "")) not in ("", "unknown"):
            chrom = str(h_rec["chromatography"])
        if not chrom:
            redu_c = _clean_str(getattr(row, "redu_ChromatographyAndPhase", ""))
            if redu_c:
                chrom = infer_chromatography(redu_c)
        if not chrom or chrom == "unknown":
            fb_c = _clean_str(h_fb.get("chromatography", ""))
            if fb_c and fb_c != "unknown":
                chrom = fb_c
        if not chrom or chrom == "unknown":
            chrom = infer_chromatography(rkey)

        # Assay & Unit ID (strictly polarity-separated!)
        raw_assay = ""
        if h_rec and _clean_str(h_rec.get("assay_id", "")):
            raw_assay = str(h_rec["assay_id"])
        else:
            raw_assay = _infer_fallback_assay_id(rkey, pol, chrom)
        assay_id = _ensure_polarity_in_assay(raw_assay, pol)
        unit_id = f"{sid}__{assay_id}"

        # Biological / clinical / sample metadata
        species = (
            _clean_str(getattr(row, "species", ""))
            or _clean_str(h_rec.get("species", "") if h_rec else "")
            or _clean_str(h_fb.get("species", ""))
        )
        matrix = (
            _clean_str(getattr(row, "matrix", ""))
            or _clean_str(h_rec.get("matrix", "") if h_rec else "")
            or _clean_str(h_fb.get("matrix", ""))
        )
        biospec = (
            _clean_str(h_rec.get("biospecimen_id", "") if h_rec else "")
            or _clean_str(getattr(row, "redu_UniqueSubjectID", ""))
            or _clean_str(getattr(row, "redu_SubjectIdentifierAsRecorded", ""))
        )
        sex = _clean_str(h_rec.get("sex", "") if h_rec else "") or _clean_str(getattr(row, "sex", ""))
        age = _clean_str(getattr(row, "age", ""))
        life_stage = _clean_str(h_rec.get("life_stage", "") if h_rec else "") or _clean_str(getattr(row, "life_stage", ""))
        disease = _clean_str(h_rec.get("disease", "") if h_rec else "") or _clean_str(getattr(row, "disease", ""))
        health_status = _clean_str(getattr(row, "health_status", ""))
        phenotype = (
            _clean_str(h_rec.get("phenotype_label", "") if h_rec else "")
            or disease
            or health_status
        )
        factors = h_rec.get("factors", {}) if (h_rec and isinstance(h_rec.get("factors"), dict)) else {}
        role = _norm_role(
            getattr(row, "sample_role", ""),
            fname,
            meta_role=str(h_rec.get("role", "")) if h_rec else "",
        )

        records.append(
            {
                "subset_version": str(getattr(row, "subset_version", "")),
                "repo": repo,
                "study_id": sid,
                "assay_id": assay_id,
                "unit_id": unit_id,
                "run_id": stem,
                "robust_key": rkey,
                "parquet_uri": str(getattr(row, "parquet_uri", "")),
                "parquet_bytes": int(getattr(row, "parquet_bytes", 0) or 0),
                "lc_hrms_pass": bool(lc_hrms_pass[row_idx]),
                "lc_hrms_reject_reason": str(reject_reason[row_idx]),
                "spectrum_type": _clean_str(getattr(row, "spectrum_type", "")) or "unknown",
                "n_ms1": int(nms1_col.iloc[row_idx]),
                "n_ms2": int(pd.to_numeric(getattr(row, "n_ms2", 0), errors="coerce") or 0),
                "has_ms2": bool(getattr(row, "has_ms2", False)),
                "rt_span_s": float(rtspan_col.iloc[row_idx]),
                "start_time": _clean_str(getattr(row, "start_time", "")),
                "analyzer": analyzer,
                "instrument_model": inst_model[:120],
                "polarity": pol,
                "chromatography": chrom,
                "role": role,
                "species": species[:120],
                "matrix": matrix[:120],
                "biospecimen_id": biospec[:120],
                "sex": sex[:32],
                "age": age[:32],
                "life_stage": life_stage[:64],
                "disease": disease[:120],
                "health_status": health_status[:64],
                "phenotype_label": phenotype[:160],
                "factors_json": json.dumps(factors, ensure_ascii=False) if factors else "",
                "metadata_enriched_source": meta_src,
                "in_existing_chromafm": sid in existing_studies,
            }
        )

    out_df = pd.DataFrame(records)
    # Assign within-unit injection_order (sort by valid start_time when available, else run_id)
    out_df["_sort_ts"] = out_df["start_time"].where(
        (out_df["start_time"] != "") & (~out_df["start_time"].str.contains("inf", case=False)),
        "9999-99-99",
    )
    out_df = out_df.sort_values(["unit_id", "_sort_ts", "run_id"], kind="mergesort").reset_index(drop=True)
    out_df["injection_order"] = out_df.groupby("unit_id").cumcount().astype(np.int32)
    out_df = out_df.drop(columns=["_sort_ts"])

    out_pq = Path(args.output_parquet)
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_pq, index=False, compression="zstd")

    if args.s3_output and args.s3_output.lower() != "none":
        s3_upload_file(out_pq, args.s3_output)
        print(f"[upload] Uploaded enriched manifest -> {args.s3_output}", flush=True)

    # Detailed before/after summary report
    passed = out_df[out_df["lc_hrms_pass"]]
    passed_new = passed[~passed["in_existing_chromafm"]]
    cov_cols = [
        "chromatography",
        "analyzer",
        "polarity",
        "species",
        "matrix",
        "biospecimen_id",
        "sex",
        "phenotype_label",
        "start_time",
    ]
    cov_report: dict[str, dict[str, float]] = {}
    for label, sub in (("ALL_PASS", passed), ("MTBLS_PASS", passed[passed["repo"] == "MTBLS"]), ("ST_PASS", passed[passed["repo"] == "ST"]), ("MSV_PASS", passed[passed["repo"] == "MSV"])):
        n_s = max(1, len(sub))
        cov_report[label] = {
            "n_runs": int(len(sub)),
            "n_studies": int(sub["study_id"].nunique()),
            "n_units": int(sub["unit_id"].nunique()),
            "n_dda_ms2_runs": int((sub["n_ms2"] > 0).sum()),
            "n_profile_runs": int((sub["spectrum_type"].isin({"profile", "mixed"})).sum()),
            "n_pooled_qc": int((sub["role"] == "pooled_qc").sum()),
            **{
                f"{c}_pct": round(
                    100.0 * float(((sub[c].astype(str) != "") & (sub[c].astype(str) != "unknown")).sum()) / n_s,
                    2,
                )
                for c in cov_cols
            },
        }

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "total_converted_runs": int(len(out_df)),
        "lc_hrms_pass_runs": int(len(passed)),
        "lc_hrms_pass_studies": int(passed["study_id"].nunique()),
        "lc_hrms_pass_units": int(passed["unit_id"].nunique()),
        "lc_hrms_pass_tb": round(float(passed["parquet_bytes"].sum()) / (1024**4), 3),
        "brand_new_studies_pass": int(passed_new["study_id"].nunique()),
        "brand_new_runs_pass": int(len(passed_new)),
        "reject_counts": dict(Counter(out_df.loc[~out_df["lc_hrms_pass"], "lc_hrms_reject_reason"])),
        "metadata_source_counts": dict(Counter(passed["metadata_enriched_source"])),
        "role_counts": dict(Counter(passed["role"])),
        "coverage_by_repo": cov_report,
    }
    Path(args.output_summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n{'=' * 76}\nENRICHED CORPUS v0.4.0 (v0.1.0 + v0.2.0) SUMMARY\n{'=' * 76}")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
