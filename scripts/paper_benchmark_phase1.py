"""Publication-Grade Apples-to-Apples Phase 1 LC-MS1 Feature Detection Benchmark Suite.

Compares ChromaFM Phase 1 (`ChromaFM-Peak v2 + Cohort-MassGAT v3`, `ChromaFM-Peak v2`,
`ChromaFM Physics Consensus`) head-to-head against published SOTA LC-MS tools:
  - `asari` (Nat. Commun. 2023)
  - `MassCube` (Nat. Commun. 2025)
  - `MZmine` (3.9 / 4.x headless CLI)
  - `XCMS` (Bioconductor centWave + obiwarp + peakDensity)
  - `qAlgorithms` (ODEA-project C++ CLI)

across 4 standardized paper benchmark pillars:
  Pillar 1 (`mtbls733`)    : MTBLS733 SA vs SB standard mixture & differential quantification (Li et al. 2018)
  Pillar 2a (`mt02`)       : MT02 Orbitrap HILIC+ plasma QCs (asari home benchmark)
  Pillar 2b (`dilution`)   : Real 7-point serial dilution + Pooled-QC series (MSV000102295)
  Pillar 2c (`unseen_real`): 6 strictly UNSEEN diverse S3 multi-platform cohorts (0% SSL study overlap!)
  Pillar 3 (`synthetic`)   : Controlled Orbitrap & Q-TOF non-Gaussian + co-eluting isomer ground truth
  Pillar 4 (every pillar)  : Wall-clock runtime, runs/min, peak RSS RAM, GPU vs CPU, manual parameters

Usage (SageMaker):
  bash scripts/setup_benchmark_tools.sh
  PYTHONPATH=src python scripts/paper_benchmark_phase1.py \
    --pillars all \
    --ssl-data-dir /home/sagemaker-user/chromafm_peak_ssl_data_v2 \
    --output-dir /tmp/chromafm_phase1_paper_bench \
    --s3-upload-prefix s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/benchmarks/phase1_paper_v1
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from typing import Any

import boto3
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from chromafm.benchmarks.competitors import (
    CompetitorOutput,
    run_asari_competitor,
    run_chromafm_competitor,
    run_masscube_competitor,
    run_mzmine_competitor,
    run_qalgorithms_competitor,
    run_xcms_competitor,
    stage_mzml_dir,
)
from chromafm.benchmarks.paper_metrics import (
    compute_pairwise_matched_cv_matrix,
    score_mtbls733_benchmark,
    score_real_cohort,
    score_synthetic_cohort,
)
from chromafm.benchmarks.synthetic import generate_synthetic_cohort
from chromafm.corpus.schema import InjectionRole
from chromafm.corpus.worker import _parse_s3_uri
from chromafm.extractor.io import MS1Run, infer_injection_role, read_mzml, read_parquet_run, write_mzml
from chromafm.extractor.metrology import estimate_study_metrology

DEFAULT_MANIFEST = (
    "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/"
    "datasets-construction/enriched_manifest_v01_v02.parquet"
)
DEFAULT_PEAK_MODEL = (
    "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/"
    "checkpoints/peak_ft_ssl_mixed_v2/peak_ft_best.pt"
)
DEFAULT_GAT_MODEL = (
    "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/"
    "checkpoints/cohort_gat_v3/cohort_gat_best.pt"
)
DEFAULT_SSL_S3 = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/peak_ssl_data_v2"
DEFAULT_ALL_TOOLS = [
    "chromafm_peak_gat",
    "chromafm_peak",
    "chromafm_physics",
    "asari",
    "masscube",
    "mzmine",
    "xcms",
    "qalgorithms",
]

MT02_ZIP_URLS = [
    "https://github.com/shuzhao-li/data/raw/main/data/MT02Dataset.zip",
    "https://github.com/shuzhao-li/data/raw/master/data/MT02Dataset.zip",
]


# ---------------------------------------------------------------------------
# S3 & Public Dataset Helpers (with strict SSL leakage verification)
# ---------------------------------------------------------------------------


def _ensure_local_file(uri_or_path: str | None, cache_dir: Path) -> str | None:
    if not uri_or_path:
        return None
    if not uri_or_path.startswith("s3://"):
        return uri_or_path
    bkt, key = _parse_s3_uri(uri_or_path)
    dst = cache_dir / Path(key).parent.name / Path(key).name
    if dst.exists() and dst.stat().st_size > 0:
        return str(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[cache] Downloading {uri_or_path} -> {dst}", flush=True)
    boto3.client("s3").download_file(bkt, key, str(dst))
    return str(dst)


def _load_seen_ssl_studies(ssl_data_dir: str | None, cache_dir: Path) -> set[str]:
    """Load EVERY study_id seen during Stage 1 SSL pretraining (local or S3) to guarantee 0% leakage."""
    if not ssl_data_dir:
        return set()
    local_dir: Path
    if ssl_data_dir.startswith("s3://"):
        local_dir = cache_dir / "ssl_study_manifest"
        local_dir.mkdir(parents=True, exist_ok=True)
        # Check cached JSON list first so we don't redownload 18 shards repeatedly
        cached_json = local_dir / "seen_ssl_studies.json"
        if cached_json.exists():
            return set(json.loads(cached_json.read_text(encoding="utf-8")))
        bkt, pref = _parse_s3_uri(ssl_data_dir)
        s3 = boto3.client("s3")
        seen: set[str] = set()
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bkt, Prefix=pref.rstrip("/") + "/"):
            for obj in page.get("Contents", []):
                k = str(obj["Key"])
                if k.endswith(".npz") and "eic_ssl_shard_" in k:
                    body = s3.get_object(Bucket=bkt, Key=k)["Body"].read()
                    with np.load(io.BytesIO(body), allow_pickle=True) as z:
                        if "study_id" in z:
                            seen.update(str(s) for s in np.unique(z["study_id"]))
        cached_json.write_text(json.dumps(sorted(seen), indent=2), encoding="utf-8")
        return seen
    local_dir = Path(ssl_data_dir)
    if not local_dir.exists():
        return set()
    seen = set()
    for sp in sorted(local_dir.glob("eic_ssl_shard_*.npz")):
        try:
            with np.load(sp, allow_pickle=True) as z:
                if "study_id" in z:
                    seen.update(str(s) for s in np.unique(z["study_id"]))
        except Exception:
            continue
    return seen


def _read_parquet_uri(uri: str) -> pd.DataFrame:
    if uri.startswith("s3://"):
        bkt, key = _parse_s3_uri(uri)
        body = boto3.client("s3").get_object(Bucket=bkt, Key=key)["Body"].read()
        return pq.ParquetFile(io.BytesIO(body)).read().to_pandas()
    return pd.read_parquet(uri)


def _fetch_mt02(dest_dir: Path) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(dest_dir.glob("*.mzML"))
    if len(existing) >= 4:
        return existing
    zip_path = dest_dir / "MT02Dataset.zip"
    for url in MT02_ZIP_URLS:
        try:
            print(f"[mt02] Downloading {url} ...", flush=True)
            urllib.request.urlretrieve(url, zip_path)
            if zip_path.exists() and zip_path.stat().st_size > 100_000:
                break
        except Exception as exc:
            print(f"  [mt02] mirror failed: {exc}", flush=True)
    if zip_path.exists() and zip_path.stat().st_size > 100_000:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if member.lower().endswith(".mzml") and not Path(member).name.startswith("."):
                    with zf.open(member) as src, open(dest_dir / Path(member).name, "wb") as dst:
                        shutil.copyfileobj(src, dst)
        zip_path.unlink(missing_ok=True)
    mzmls = sorted(dest_dir.glob("*.mzML"))
    if not mzmls:
        raise RuntimeError("Failed to download MT02 .mzML files.")
    return mzmls


def _http_get_text(url: str, timeout: int = 30) -> str | None:
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ChromaFM-Benchmark/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="ignore")
        except Exception:
            if attempt < 3:
                time.sleep(1.5 * (2**attempt))
    return None


def _list_ebi_hrefs(url: str) -> list[str]:
    body = _http_get_text(url)
    if not body:
        return []
    return re.findall(r'href="([^"]+)"', body)


def _fetch_mtbls733(
    dest_dir: Path,
    *,
    manifest_df: pd.DataFrame | None = None,
    max_per_group: int = 5,
) -> tuple[list[Path], str]:
    """Fetch MTBLS733 SA/SB runs (checking S3 manifest first, then EBI .mzML/.mzXML), returning (paths, study_label)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        p for p in dest_dir.iterdir()
        if p.is_file() and p.name.lower().endswith((".mzml", ".mzml.gz", ".mzxml", ".mzxml.gz"))
    )
    if len(existing) >= 6:
        return existing, "MTBLS733"

    # 1. Check if MTBLS733 is already converted in our S3 Parquet manifest!
    if manifest_df is not None and "unit_id" in manifest_df.columns:
        m733 = manifest_df[manifest_df["unit_id"].astype(str).str.startswith("MTBLS733")]
        if len(m733) >= 6:
            name_col = next((c for c in ("run_id", "robust_key", "original_path") if c in m733.columns), None)
            if name_col is not None:
                sa_df = m733[m733[name_col].astype(str).str.contains(r"(?:^|[_/.-])sa[_-]?\d", case=False, regex=True)].head(max_per_group)
                sb_df = m733[m733[name_col].astype(str).str.contains(r"(?:^|[_/.-])sb[_-]?\d", case=False, regex=True)].head(max_per_group)
                sel = pd.concat([sa_df, sb_df], ignore_index=True) if (len(sa_df) >= 3 and len(sb_df) >= 3) else m733.head(2 * max_per_group)
                uri_col = next((c for c in ("parquet_uri", "s3_uri", "parquet_path", "uri") if c in sel.columns), None)
                if uri_col is not None:
                    print(f"[mtbls733] Exporting {len(sel)} MTBLS733 runs directly from S3 Parquet manifest...", flush=True)
                    paths = _export_manifest_rows_to_mzml(sel, dest_dir, uri_col=uri_col, io_workers=8)
                    if len(paths) >= 6:
                        return paths, "MTBLS733"

    # 2. Scan EBI MetaboLights HTTPS for .mzML AND .mzXML files (depth <= 3)
    roots = [
        "https://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/MTBLS733/FILES/",
        "https://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/MTBLS733/",
    ]
    found: list[tuple[str, str]] = []
    visited: set[str] = set()
    queue: list[tuple[str, int]] = [(r, 0) for r in roots]
    while queue and not found:
        cur, depth = queue.pop(0)
        if cur in visited or depth > 3:
            continue
        visited.add(cur)
        for href in _list_ebi_hrefs(cur):
            if href.startswith("?") or href.startswith("/") or href in ("../", "./"):
                continue
            low = href.lower()
            full = cur.rstrip("/") + "/" + href
            if low.endswith((".mzml", ".mzml.gz", ".mzxml", ".mzxml.gz")):
                found.append((Path(href).name, full))
            elif href.endswith("/") and depth < 3:
                queue.append((full, depth + 1))

    if not found:
        raise RuntimeError(
            "MTBLS733 on EBI MetaboLights contains vendor .raw files only (no open .mzML/.mzXML). "
            "Pass --mtbls733-dir <local_dir> if converted, or let Pillar 1 fall back to an unseen 2-group cohort."
        )

    sa_files = sorted([f for f in found if re.search(r"(^|[_-])sa[_-]?\d", f[0], re.IGNORECASE)])
    sb_files = sorted([f for f in found if re.search(r"(^|[_-])sb[_-]?\d", f[0], re.IGNORECASE)])
    qe_sa = [f for f in sa_files if "qe" in f[0].lower() or "orbitrap" in f[0].lower()]
    qe_sb = [f for f in sb_files if "qe" in f[0].lower() or "orbitrap" in f[0].lower()]
    if len(qe_sa) >= 3 and len(qe_sb) >= 3:
        sa_files, sb_files = qe_sa, qe_sb

    selected = sa_files[:max_per_group] + sb_files[:max_per_group]
    if len(selected) < 6:
        selected = found[: 2 * max_per_group]

    def _dl(item: tuple[str, str]) -> Path:
        name, url = item
        out_f = dest_dir / name
        if out_f.exists() and out_f.stat().st_size > 0:
            return out_f
        print(f"[mtbls733] Downloading {name} ...", flush=True)
        part = out_f.with_suffix(out_f.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "ChromaFM-Benchmark/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(part, "wb") as dst:
            shutil.copyfileobj(resp, dst, length=1024 * 1024)
        part.replace(out_f)
        return out_f

    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(_dl, selected))
    # Ensure all files are standardized .mzML (converts .mzXML losslessly if needed)
    staged = stage_mzml_dir(dest_dir, dest_dir / "_mzml", strip_fractional_ts=True)
    return sorted(staged.glob("*.mzML")), "MTBLS733"


def _export_manifest_rows_to_mzml(
    sel: pd.DataFrame,
    dst_dir: Path,
    *,
    uri_col: str,
    io_workers: int = 8,
    group_prefixes: list[str] | None = None,
) -> list[Path]:
    """Download Parquet runs from S3 via boto3 BytesIO and write standardized .mzML files."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    import threading
    _tls = threading.local()

    def _get_s3():
        if not hasattr(_tls, "client"):
            _tls.client = boto3.client("s3")
        return _tls.client

    def _one(idx: int) -> Path | None:
        row = sel.iloc[idx]
        uri = str(row[uri_col])
        raw_id = str(row.get("run_id", row.get("robust_key", f"r{idx:02d}")))
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(raw_id).stem).strip("_")[:55]
        if group_prefixes is not None:
            stem = f"{group_prefixes[idx]}_{idx:02d}_{stem}"
        out_p = dst_dir / f"{stem}.mzML"
        if out_p.exists() and out_p.stat().st_size > 0:
            return out_p
        try:
            if uri.startswith("s3://"):
                bkt, key = _parse_s3_uri(uri)
                body = _get_s3().get_object(Bucket=bkt, Key=key)["Body"].read()
                run = read_parquet_run(io.BytesIO(body), run_id=stem, load_ms2=True)
            else:
                run = read_parquet_run(uri, run_id=stem, load_ms2=True)
            run.run_id = stem
            if run.start_timestamp is not None:
                run.start_timestamp = run.start_timestamp.replace(microsecond=0)
            write_mzml(run, out_p, compress=True)
            return out_p
        except Exception as exc:
            print(f"  [export-warn] {uri}: {exc}", flush=True)
            return None

    with ThreadPoolExecutor(max_workers=io_workers) as pool:
        res = list(pool.map(_one, range(len(sel))))
    return [p for p in res if p is not None]


def _select_unseen_2group_diff_unit(
    df: pd.DataFrame,
    seen_studies: set[str],
    *,
    dest_dir: Path,
    max_per_group: int = 5,
    io_workers: int = 8,
) -> tuple[Path, str, list[int], list[int]]:
    """Fallback Pillar 1: pick a strictly unseen 2-group biological cohort (e.g. Case vs Control) from manifest."""
    sub = df.copy()
    if "qc_pass" in sub.columns:
        sub = sub[sub["qc_pass"].astype(bool)]
    sub["study_root"] = sub["unit_id"].astype(str).str.split("__", n=1).str[0]
    if seen_studies:
        sub = sub[~sub["study_root"].isin(seen_studies)]
    pheno_col = next(
        (c for c in ("phenotype_label", "disease", "phenotype", "factor_value", "condition", "group", "sample_group") if c in sub.columns),
        None,
    )
    uri_col = next((c for c in ("parquet_uri", "s3_uri", "parquet_path", "uri") if c in sub.columns), None)
    if pheno_col is None or uri_col is None:
        raise RuntimeError("Manifest lacks phenotype/group column for 2-group fallback.")

    role_col = "sample_role" if "sample_role" in sub.columns else "role"
    for uid, g in sub.groupby("unit_id"):
        if role_col in g.columns:
            g = g[g[role_col].astype(str).str.lower() == "biological"]
        vals = g[pheno_col].dropna().astype(str).str.strip()
        vals = vals[(vals != "") & (~vals.str.lower().isin(("unknown", "na", "nan", "none")))]
        vc = vals.value_counts()
        good = [k for k, cnt in vc.items() if cnt >= max_per_group]
        if len(good) >= 2:
            g_a = g[g[pheno_col].astype(str).str.strip() == good[0]].head(max_per_group)
            g_b = g[g[pheno_col].astype(str).str.strip() == good[1]].head(max_per_group)
            sel = pd.concat([g_a, g_b], ignore_index=True)
            prefixes = [f"SA_{i + 1}" for i in range(len(g_a))] + [f"SB_{i + 1}" for i in range(len(g_b))]
            paths = _export_manifest_rows_to_mzml(sel, dest_dir, uri_col=uri_col, io_workers=io_workers, group_prefixes=prefixes)
            if len(paths) >= 6:
                sa_i = [i for i, p in enumerate(sorted(dest_dir.glob("*.mzML"))) if p.name.startswith("SA_")]
                sb_i = [i for i, p in enumerate(sorted(dest_dir.glob("*.mzML"))) if p.name.startswith("SB_")]
                an = str(sel["mass_analyzer"].iloc[0] if "mass_analyzer" in sel.columns else "orbitrap").lower()
                pol = str(sel["polarity"].iloc[0] if "polarity" in sel.columns else "positive").lower()
                ch = str(sel["chromatography"].iloc[0] if "chromatography" in sel.columns else "rp_c18").lower()
                meta = {
                    "analyzer": "qtof" if "tof" in an else "orbitrap",
                    "polarity": "negative" if pol.startswith("neg") else "positive",
                    "chromatography": ch,
                }
                return dest_dir, f"{uid} ({good[0]} vs {good[1]})", sa_i, sb_i, meta
    raise RuntimeError("No unseen 2-group biological cohort with >=5 replicates/group found in manifest.")


def _select_unseen_diverse_units(
    df: pd.DataFrame,
    seen_studies: set[str],
    *,
    max_units: int = 6,
    seed: int = 777,
) -> list[dict[str, Any]]:
    """Pick strictly UNSEEN multi-platform real cohorts (Orbitrap+Q-TOF, RP+HILIC, Pos+Neg, QC+MS2)."""
    sub = df.copy()
    if "qc_pass" in sub.columns:
        sub = sub[sub["qc_pass"].astype(bool)]
    sub["study_root"] = sub["unit_id"].astype(str).str.split("__", n=1).str[0]
    if seen_studies:
        sub = sub[~sub["study_root"].isin(seen_studies)]

    role_col = "sample_role" if "sample_role" in sub.columns else "role"
    ms2_col = "n_ms2" if "n_ms2" in sub.columns else None

    cands: list[dict[str, Any]] = []
    for uid, g in sub.groupby("unit_id"):
        if len(g) < 10:
            continue
        roles = g[role_col].astype(str).str.lower() if role_col in g.columns else pd.Series(["biological"] * len(g))
        n_qc = int((roles == "pooled_qc").sum())
        n_bio = int((roles == "biological").sum())
        if n_qc < 4 or n_bio < 6:
            continue
        has_ms2 = bool(ms2_col and int((g[ms2_col].fillna(0) > 10).sum()) >= 2)
        an = str(g["mass_analyzer"].iloc[0] if "mass_analyzer" in g.columns else "orbitrap").lower()
        ch = str(g["chromatography"].iloc[0] if "chromatography" in g.columns else "unknown").lower()
        pol = str(g["polarity"].iloc[0] if "polarity" in g.columns else "positive").lower()
        cands.append(
            {
                "unit_id": str(uid),
                "study": str(uid).split("__", 1)[0],
                "analyzer": "qtof" if "tof" in an else "orbitrap",
                "chromatography": ch,
                "polarity": "negative" if pol.startswith("neg") else "positive",
                "n_qc": n_qc,
                "n_bio": n_bio,
                "has_ms2": has_ms2,
                "stratum": f"{'qtof' if 'tof' in an else 'orbitrap'}:{ch}:{pol[:3]}",
            }
        )

    rng = np.random.default_rng(seed)
    rng.shuffle(cands)
    cands.sort(key=lambda r: (1 if r["has_ms2"] else 0, min(r["n_qc"], 10)), reverse=True)

    chosen: list[dict[str, Any]] = []
    used_studies: set[str] = set()
    used_strata: dict[str, int] = {}
    for r in cands:
        if r["study"] in used_studies:
            continue
        if used_strata.get(r["stratum"], 0) >= max(2, max_units // 3):
            continue
        chosen.append(r)
        used_studies.add(r["study"])
        used_strata[r["stratum"]] = used_strata.get(r["stratum"], 0) + 1
        if len(chosen) >= max_units:
            break
    return chosen


def _export_s3_unit_to_mzml(
    df_unit: pd.DataFrame,
    dst_dir: Path,
    *,
    max_bio: int = 8,
    max_qc: int = 6,
    max_blank: int = 2,
    io_workers: int = 8,
) -> tuple[list[Path], list[str], list[int], list[int], list[tuple[float, float]], float]:
    """Stream one unseen S3 Parquet cohort and export standardized .mzML files ONCE for all tools."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    role_col = "sample_role" if "sample_role" in df_unit.columns else "role"
    roles = df_unit[role_col].astype(str).str.lower() if role_col in df_unit.columns else pd.Series(["biological"] * len(df_unit))
    qc_df = df_unit[roles == "pooled_qc"].head(max_qc)
    bio_df = df_unit[roles == "biological"].head(max_bio)
    blk_df = df_unit[roles == "blank"].head(max_blank)
    sel = pd.concat([qc_df, bio_df, blk_df], ignore_index=True)

    uri_col = next((c for c in ("parquet_uri", "s3_uri", "parquet_path", "uri") if c in sel.columns), None)
    if uri_col is None:
        raise RuntimeError(f"Manifest missing S3 parquet URI column (columns={list(sel.columns)})")

    import threading
    _tls = threading.local()

    def _get_s3():
        if not hasattr(_tls, "client"):
            _tls.client = boto3.client("s3")
        return _tls.client

    def _load_one(row_idx: int) -> tuple[int, MS1Run, str]:
        row = sel.iloc[row_idx]
        uri = str(row[uri_col])
        role_s = str(row[role_col]).lower() if role_col in sel.columns else "biological"
        raw_id = str(row.get("run_id", row.get("robust_key", f"r{row_idx:02d}")))
        r_enum = (
            InjectionRole.POOLED_QC
            if role_s == "pooled_qc"
            else (InjectionRole.BLANK if role_s == "blank" else InjectionRole.BIOLOGICAL)
        )
        if uri.startswith("s3://"):
            bkt, key = _parse_s3_uri(uri)
            body = _get_s3().get_object(Bucket=bkt, Key=key)["Body"].read()
            run = read_parquet_run(io.BytesIO(body), run_id=raw_id, load_ms2=True, role=r_enum)
        else:
            run = read_parquet_run(uri, run_id=raw_id, load_ms2=True, role=r_enum)
        # Ensure clean unique filesystem-safe run_id encoding role
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(run.run_id).stem).strip("_")[:55]
        if role_s == "pooled_qc" and "qc" not in stem.lower():
            stem = f"QC_{row_idx:02d}_{stem}"
        elif role_s == "blank" and "blank" not in stem.lower():
            stem = f"Blank_{row_idx:02d}_{stem}"
        else:
            stem = f"S{row_idx:02d}_{stem}"
        run.run_id = stem
        if run.start_timestamp is not None:
            run.start_timestamp = run.start_timestamp.replace(microsecond=0)
        out_p = dst_dir / f"{stem}.mzML"
        if not out_p.exists():
            write_mzml(run, out_p, compress=True)
        return row_idx, run, role_s

    with ThreadPoolExecutor(max_workers=io_workers) as pool:
        loaded = list(pool.map(_load_one, range(len(sel))))
    loaded.sort(key=lambda x: x[0])

    runs = [x[1] for x in loaded]
    role_list = [x[2] for x in loaded]
    sample_ids = [r.run_id for r in runs]
    qc_idxs = [i for i, rl in enumerate(role_list) if rl == "pooled_qc"]
    blk_idxs = [i for i, rl in enumerate(role_list) if rl == "blank"]

    # Estimate study FWHM & collect unique raw DDA-MS2 precursor triggers
    metro = estimate_study_metrology(runs)
    fwhm_sec = float(metro.median_fwhm_sec)
    raw_trigs: list[tuple[float, float]] = []
    for run in runs:
        for sp in run.ms2_spectra:
            if sp.precursor_mz > 50.0 and np.isfinite(sp.rt_sec):
                raw_trigs.append((float(sp.precursor_mz), float(sp.rt_sec)))
    raw_trigs.sort()
    uniq_trigs: list[tuple[float, float]] = []
    rt_tol = max(1.2 * fwhm_sec, 4.0)
    for pmz, prt in raw_trigs:
        dmz = max(0.004, 8e-6 * pmz)
        if not any(abs(pmz - um) <= dmz and abs(prt - ur) <= rt_tol for um, ur in uniq_trigs[-32:]):
            uniq_trigs.append((pmz, prt))
            if len(uniq_trigs) >= 2000:
                break

    paths = [dst_dir / f"{sid}.mzML" for sid in sample_ids]
    return paths, sample_ids, qc_idxs, blk_idxs, uniq_trigs, fwhm_sec


# ---------------------------------------------------------------------------
# Unified Cohort Runner Across All Competitors
# ---------------------------------------------------------------------------


def _run_all_tools_on_dir(
    mzml_dir: Path,
    work_out_dir: Path,
    study_id: str,
    sample_ids: list[str],
    *,
    tools: list[str],
    polarity: str,
    analyzer: str,
    chromatography: str,
    peak_model_path: str | None,
    gat_model_path: str | None,
    gat_node_thresh: float,
    device: str,
    also_time_cpu: bool,
    workers: int,
    expected_rt_max_sec: float | None,
    mzmine_bin: str | None,
    rscript_bin: str | None,
    qalg_bin: str | None,
    timeout_sec: int,
) -> dict[str, CompetitorOutput]:
    """Execute every requested competitor on the EXACT same .mzML directory."""
    outputs: dict[str, CompetitorOutput] = {}
    run_list = list(tools)
    if also_time_cpu and "chromafm_peak_gat" in run_list and device != "cpu":
        run_list.insert(run_list.index("chromafm_peak_gat") + 1, "chromafm_peak_gat_cpu")

    for t in run_list:
        print(f"  [run] {study_id} :: {t} ...", flush=True)
        if t == "chromafm_peak_gat":
            out = run_chromafm_competitor(
                mzml_dir, work_out_dir, study_id, sample_ids,
                mode="peak_gat", peak_model_path=peak_model_path, gat_model_path=gat_model_path,
                gat_node_thresh=gat_node_thresh, device=device, workers=workers, chromatography=chromatography,
                tool_label="chromafm_peak_gat",
            )
        elif t == "chromafm_peak_gat_cpu":
            out = run_chromafm_competitor(
                mzml_dir, work_out_dir, study_id, sample_ids,
                mode="peak_gat", peak_model_path=peak_model_path, gat_model_path=gat_model_path,
                gat_node_thresh=gat_node_thresh, device="cpu", workers=workers, chromatography=chromatography,
                tool_label="chromafm_peak_gat_cpu",
            )
        elif t == "chromafm_peak":
            out = run_chromafm_competitor(
                mzml_dir, work_out_dir, study_id, sample_ids,
                mode="peak", peak_model_path=peak_model_path, gat_model_path=None,
                device=device, workers=workers, chromatography=chromatography,
                tool_label="chromafm_peak",
            )
        elif t == "chromafm_physics":
            out = run_chromafm_competitor(
                mzml_dir, work_out_dir, study_id, sample_ids,
                mode="physics", device="cpu", workers=workers, chromatography=chromatography,
                tool_label="chromafm_physics",
            )
        elif t == "asari":
            out = run_asari_competitor(
                mzml_dir, work_out_dir, polarity, sample_ids,
                analyzer=analyzer, expected_rt_max_sec=expected_rt_max_sec, workers=1, timeout_sec=timeout_sec,
            )
        elif t == "masscube":
            out = run_masscube_competitor(
                mzml_dir, work_out_dir, polarity, sample_ids,
                analyzer=analyzer, expected_rt_max_sec=expected_rt_max_sec, timeout_sec=timeout_sec,
            )
        elif t == "mzmine":
            out = run_mzmine_competitor(
                mzml_dir, work_out_dir, analyzer, sample_ids,
                mzmine_bin=mzmine_bin, expected_rt_max_sec=expected_rt_max_sec,
                workers=workers, timeout_sec=timeout_sec,
            )
        elif t == "xcms":
            out = run_xcms_competitor(
                mzml_dir, work_out_dir, analyzer, sample_ids,
                rscript_bin=rscript_bin, expected_rt_max_sec=expected_rt_max_sec,
                workers=min(workers, 4), timeout_sec=timeout_sec,
            )
        elif t == "qalgorithms":
            out = run_qalgorithms_competitor(
                mzml_dir, work_out_dir, sample_ids,
                qalg_bin=qalg_bin, timeout_sec=timeout_sec,
            )
        else:
            continue
        print(
            f"        -> status={out.status} | feats={out.n_features:,} | wall={out.wall_sec:.2f}s | "
            f"rss={out.peak_rss_mb:.0f}MB" + (f" | err={out.error[:100]}" if out.error else ""),
            flush=True,
        )
        outputs[t] = out
    return outputs


def _inspect_mzml_dir_meta(mzml_dir: Path) -> tuple[list[str], float, float]:
    """Read lightweight run stems, max RT (sec), and estimated FWHM from first few mzML files."""
    files = sorted(
        p for p in mzml_dir.iterdir()
        if p.is_file() and p.name.lower().endswith((".mzml", ".mzml.gz", ".mzxml", ".mzxml.gz"))
    )
    sample_ids = []
    for p in files:
        s = p.name
        for suf in (".gz", ".mzML", ".mzml", ".mzXML", ".mzxml"):
            if s.endswith(suf):
                s = s[: -len(suf)]
        sample_ids.append(s)
    probe_runs = [read_mzml(p, load_ms2=False) for p in files[: min(4, len(files))]]
    rt_max = max((float(r.scan_rts_sec[-1]) for r in probe_runs if r.scan_rts_sec.size > 0), default=600.0)
    fwhm = float(estimate_study_metrology(probe_runs).median_fwhm_sec) if probe_runs else 4.0
    return sample_ids, rt_max, fwhm


def _load_mtbls733_truth_csv(path: str | None) -> list[dict[str, float]] | None:
    if not path:
        return None
    df = pd.read_csv(path)
    mz_col = next((c for c in ("mz", "m/z", "mass", "precursor_mz") if c in df.columns), None)
    rt_col = next((c for c in ("rt_sec", "rt", "rtime", "RT", "rt_min") if c in df.columns), None)
    if not (mz_col and rt_col):
        return None
    rts = pd.to_numeric(df[rt_col], errors="coerce").to_numpy(dtype=np.float64)
    if "min" in rt_col.lower() or (rts.size > 0 and float(np.nanmax(rts)) < 45.0):
        rts = rts * 60.0
    fc_col = next((c for c in ("true_log2fc", "log2fc", "log2FC", "ratio") if c in df.columns), None)
    diff_col = next((c for c in ("is_diff", "discriminating", "is_marker") if c in df.columns), None)
    rows: list[dict[str, float]] = []
    for i in range(len(df)):
        mz_v = float(df[mz_col].iloc[i])
        rt_v = float(rts[i])
        if not (np.isfinite(mz_v) and np.isfinite(rt_v)):
            continue
        fc_v = float("nan")
        if fc_col:
            raw_fc = float(df[fc_col].iloc[i])
            if fc_col == "ratio" and raw_fc > 0:
                fc_v = float(np.log2(raw_fc))
            else:
                fc_v = raw_fc
        is_d = float(df[diff_col].iloc[i]) if diff_col else (1.0 if (np.isfinite(fc_v) and abs(fc_v) > 1.0) else 0.0)
        rows.append({"mz": mz_v, "rt_sec": rt_v, "true_log2fc": fc_v, "is_diff": is_d})
    return rows


# ---------------------------------------------------------------------------
# Markdown Paper Table Renderer
# ---------------------------------------------------------------------------


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render concise, publication-ready Markdown summary tables from benchmark JSON."""
    lines = [
        "# ChromaFM Phase 1 — Publication-Grade Feature Detection Benchmark",
        "",
        f"- **Generated (UTC)**: `{report.get('timestamp_utc', '')}`",
        f"- **Zero-Leakage Verification**: Excluded `{report.get('n_excluded_ssl_studies', 0)}` Stage-1 SSL pretraining studies (`leakage_detected = {report.get('leakage_detected', False)}`).",
        f"- **Tools Evaluated**: `{', '.join(report.get('tools_requested', []))}`",
        "",
    ]

    # Pillar 1: MTBLS733
    p1 = report.get("pillar1_mtbls733")
    if p1 and p1.get("tools"):
        lines += [
            "## Pillar 1: Standard Mixture & Differential Quantification (`MTBLS733`, SA vs SB)",
            "",
            "| Tool | Features | Replicate Median CV | Clean (`CV<=20%`) | 100% Complete | Consensus Recall | Split Rate | log2FC $r$ | log2FC MAE | Diff Marker F1 | Wall Time | Peak RAM |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for t, m in p1["tools"].items():
            if m.get("status") != "ok":
                lines.append(f"| `{t}` | — | *{m.get('status')}* | — | — | — | — | — | — | — | {m.get('wall_sec', 0):.1f}s | — |")
                continue
            lines.append(
                f"| `{t}` | {m.get('n_features', 0):,} | {m.get('replicate_median_cv') or '-'} | "
                f"{m.get('replicate_n_under_20', 0):,} | {m.get('completeness_all_runs') or '-'} | "
                f"{m.get('consensus_recall') or '-'} | {m.get('consensus_split_rate') or '-'} | "
                f"{m.get('consensus_log2fc_r') or '-'} | {m.get('consensus_log2fc_mae') or '-'} | "
                f"{m.get('consensus_diff_f1') or '-'} | {m.get('wall_sec', 0):.2f}s | {m.get('peak_rss_mb', 0):.0f} MB |"
            )
        lines.append("")

    # Pillar 2: Real Cohorts (MT02, Dilution, Unseen Multi-Platform)
    p2 = report.get("pillar2_real", {})
    if p2:
        lines += ["## Pillar 2: Real-World Reproducibility, Serial Dilution & Multi-Platform Generalization", ""]
        for cname, cdata in p2.items():
            if not isinstance(cdata, dict) or not cdata.get("tools"):
                continue
            lines += [
                f"### {cname} (`{cdata.get('analyzer', '')}`, `{cdata.get('polarity', '')}`, `{cdata.get('n_runs', 0)}` runs)",
                "",
                "| Tool | Features | Clean (`CV<=20%`) | Median QC CV | `%<=20%` | QC Complete | Dil $R^2$ | Dil Slope | MS2 Recall | 13C Pairs | Wall Time | Peak RAM |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for t, m in cdata.get("tools", {}).items():
                if m.get("status") != "ok":
                    lines.append(f"| `{t}` | — | *{m.get('status')}* | — | — | — | — | — | — | — | {m.get('wall_sec', 0):.1f}s | — |")
                    continue
                lines.append(
                    f"| `{t}` | {m.get('n_features', 0):,} | {m.get('qc_n_under_20', 0):,} | "
                    f"{m.get('qc_median_cv') if m.get('qc_median_cv') is not None else '-'} | "
                    f"{m.get('qc_pct_under_20') if m.get('qc_pct_under_20') is not None else '-'} | "
                    f"{m.get('qc_completeness') if m.get('qc_completeness') is not None else '-'} | "
                    f"{m.get('dil_median_r2') if m.get('dil_median_r2') is not None else '-'} | "
                    f"{m.get('dil_median_slope') if m.get('dil_median_slope') is not None else '-'} | "
                    f"{m.get('ms2_precursor_recall') if m.get('ms2_precursor_recall') is not None else '-'} | "
                    f"{m.get('n_c13_pairs', 0):,} | {m.get('wall_sec', 0):.2f}s | {m.get('peak_rss_mb', 0):.0f} MB |"
                )
            lines.append("")

    # Pillar 3: Synthetic Non-Gaussian & Co-Eluting Stress Test
    p3 = report.get("pillar3_synthetic", {})
    if p3:
        lines += ["## Pillar 3: Non-Gaussian & Co-Eluting Isomer Ground-Truth Stress Test", ""]
        for sname, sdata in p3.items():
            if not isinstance(sdata, dict) or not sdata.get("tools"):
                continue
            lines += [
                f"### {sname} (`{sdata.get('n_truth', 0)}` ground-truth analytes)",
                "",
                "| Tool | Features | Precision | Recall | F1 | Asym Recall | Co-Eluting Recall | Area $r$ | Rel Area Err | QC CV | Dil $R^2$ | Wall Time | Peak RAM |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for t, m in sdata.get("tools", {}).items():
                if m.get("status") != "ok":
                    lines.append(f"| `{t}` | — | *{m.get('status')}* | — | — | — | — | — | — | — | — | {m.get('wall_sec', 0):.1f}s | — |")
                    continue
                lines.append(
                    f"| `{t}` | {m.get('n_features', 0):,} | {m.get('precision')} | {m.get('recall')} | {m.get('f1')} | "
                    f"{m.get('asymmetric_recall')} | {m.get('coeluting_recall')} | {m.get('median_area_corr')} | "
                    f"{m.get('median_rel_area_err')} | {m.get('qc_median_cv')} | {m.get('dil_median_r2')} | "
                    f"{m.get('wall_sec', 0):.2f}s | {m.get('peak_rss_mb', 0):.0f} MB |"
                )
            lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="ChromaFM Phase 1 Publication-Grade Apples-to-Apples Benchmark Suite.")
    parser.add_argument(
        "--pillars",
        default="all",
        help="Comma-separated pillars: all | mtbls733,mt02,dilution,unseen_real,synthetic",
    )
    parser.add_argument("--tools", default=",".join(DEFAULT_ALL_TOOLS), help="Comma-separated tool list.")
    parser.add_argument("--also-time-cpu", action="store_true", help="Also time chromafm_peak_gat on CPU.")
    parser.add_argument("--peak-model", default=DEFAULT_PEAK_MODEL)
    parser.add_argument("--gat-model", default=DEFAULT_GAT_MODEL)
    parser.add_argument("--gat-node-thresh", type=float, default=0.35)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--ssl-data-dir", default=DEFAULT_SSL_S3, help="Local or S3 dir of Stage-1 SSL shards for zero-leakage exclusion.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--n-unseen-cohorts", type=int, default=6)
    parser.add_argument("--mtbls733-dir", default=None, help="Optional pre-downloaded MTBLS733 .mzML dir.")
    parser.add_argument("--mtbls733-truth-csv", default=None, help="Optional ground-truth standard CSV for MTBLS733.")
    parser.add_argument("--mt02-dir", default=None, help="Optional pre-downloaded MT02 .mzML dir.")
    parser.add_argument("--dilution-dir", default=None, help="Optional real dilution cohort dir (e.g. MSV000102295).")
    parser.add_argument("--mzmine-bin", default=None)
    parser.add_argument("--rscript-bin", default=None)
    parser.add_argument("--qalg-bin", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout-sec", type=int, default=900)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--merge-into", default=None, help="Existing paper_benchmark_report.json to merge newly run tools into.")
    parser.add_argument("--only-qtof", action="store_true", help="When merging/re-running, only execute on Q-TOF cohorts.")
    parser.add_argument("--output-dir", default="/tmp/chromafm_phase1_paper_bench")
    parser.add_argument("--s3-upload-prefix", default=None)
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cache_dir = out_root / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    pillars = (
        ["mtbls733", "mt02", "dilution", "unseen_real", "synthetic"]
        if args.pillars.strip().lower() == "all"
        else [p.strip().lower() for p in args.pillars.split(",") if p.strip()]
    )
    tools = [t.strip().lower() for t in args.tools.split(",") if t.strip()]

    # Cache S3 neural checkpoints locally once
    peak_model_local = _ensure_local_file(args.peak_model, cache_dir)
    gat_model_local = _ensure_local_file(args.gat_model, cache_dir)

    # Enforce strict zero-leakage against Stage-1 SSL pretraining studies
    seen_ssl_studies = _load_seen_ssl_studies(args.ssl_data_dir, cache_dir)
    print(f"[paper-bench] Loaded {len(seen_ssl_studies)} SSL-pretraining studies for strict zero-leakage exclusion.", flush=True)
    leakage_detected = "MTBLS733" in seen_ssl_studies
    if leakage_detected:
        print("  [WARN] MTBLS733 found in SSL-pretraining studies! Recording leakage flag in report.", flush=True)

    if args.merge_into and Path(args.merge_into).exists():
        report = json.loads(Path(args.merge_into).read_text(encoding="utf-8"))
        report["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        prev_tools = list(report.get("tools_requested", []))
        for t in tools:
            if t not in prev_tools:
                prev_tools.append(t)
        report["tools_requested"] = prev_tools
        print(f"[paper-bench] Merging new tool runs ({tools}) into {args.merge_into}", flush=True)
    else:
        report = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pillars": pillars,
            "tools_requested": tools,
            "peak_model": args.peak_model,
            "gat_model": args.gat_model,
            "gat_node_thresh": args.gat_node_thresh,
            "n_excluded_ssl_studies": len(seen_ssl_studies),
            "leakage_detected": leakage_detected,
            "pillar1_mtbls733": None,
            "pillar2_real": {},
            "pillar3_synthetic": {},
        }

    def _merge_cohort_block(existing: dict[str, Any] | None, new_block: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(existing, dict) or not existing.get("tools"):
            return new_block
        merged = dict(existing)
        merged_tools = dict(existing.get("tools", {}))
        for tname, new_m in new_block.get("tools", {}).items():
            old_m = merged_tools.get(tname)
            if isinstance(old_m, dict) and isinstance(new_m, dict):
                comb = dict(new_m)
                # Preserve multi-tool consensus fields if single-tool merge didn't recompute them
                for k, v in old_m.items():
                    if k.startswith(("consensus_", "gt_")) and k not in comb:
                        comb[k] = v
                merged_tools[tname] = comb
            else:
                merged_tools[tname] = new_m
        merged["tools"] = merged_tools
        for pw_key in ("pairwise_matched_qc", "pairwise_matched_sa"):
            if new_block.get(pw_key):
                pw_m = dict(existing.get(pw_key, {}))
                for ka, vb in new_block[pw_key].items():
                    pw_m.setdefault(ka, {}).update(vb)
                merged[pw_key] = pw_m
        return merged

    common_kw = dict(
        tools=tools,
        peak_model_path=peak_model_local,
        gat_model_path=gat_model_local,
        gat_node_thresh=args.gat_node_thresh,
        device=args.device,
        also_time_cpu=args.also_time_cpu,
        workers=args.workers,
        mzmine_bin=args.mzmine_bin,
        rscript_bin=args.rscript_bin,
        qalg_bin=args.qalg_bin,
        timeout_sec=args.timeout_sec,
    )

    def _save_progress() -> None:
        (out_root / "paper_benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_root / "paper_benchmark_summary.md").write_text(render_markdown_report(report), encoding="utf-8")

    # Preload manifest once if needed by Pillar 1 or Pillar 2c
    df_man_cache: pd.DataFrame | None = None
    if any(p in pillars for p in ("mtbls733", "unseen_real")):
        try:
            df_man_cache = _read_parquet_uri(args.manifest)
        except Exception as exc:
            print(f"[paper-bench] Manifest preload warning: {exc}", flush=True)

    # ------------------------------------------------------------------
    # PILLAR 1: MTBLS733 (SA vs SB Standard Mixture & Differential FC)
    # ------------------------------------------------------------------
    if "mtbls733" in pillars:
        print("\n=== [Pillar 1] MTBLS733 / 2-Group Differential Quantification ===", flush=True)
        try:
            p1_label = "MTBLS733"
            p1_meta = {"analyzer": "orbitrap", "polarity": "positive", "chromatography": "rp_c18"}
            m_dir = Path(args.mtbls733_dir) if args.mtbls733_dir else (cache_dir / "MTBLS733_mzml")
            sa_idxs: list[int] = []
            sb_idxs: list[int] = []
            if not args.mtbls733_dir:
                try:
                    paths, p1_label = _fetch_mtbls733(m_dir, manifest_df=df_man_cache)
                    if paths:
                        m_dir = paths[0].parent
                except Exception as fetch_exc:
                    print(f"  [Pillar 1] MTBLS733 fetch note: {fetch_exc}", flush=True)
                    if df_man_cache is not None:
                        m_dir, p1_label, sa_idxs, sb_idxs, p1_meta = _select_unseen_2group_diff_unit(
                            df_man_cache, seen_ssl_studies, dest_dir=cache_dir / "Pillar1_2group_mzml", io_workers=args.workers
                        )
                        print(f"  [Pillar 1] Using strictly unseen 2-group biological cohort: {p1_label} ({p1_meta['analyzer']})", flush=True)
                    else:
                        raise
            if not args.only_qtof or "tof" in p1_meta["analyzer"]:
                sample_ids, rt_max, fwhm = _inspect_mzml_dir_meta(m_dir)
                if not sa_idxs or not sb_idxs:
                    sa_idxs = [i for i, s in enumerate(sample_ids) if re.search(r"(^|[_-])sa[_-]?\d", s, re.IGNORECASE)]
                    sb_idxs = [i for i, s in enumerate(sample_ids) if re.search(r"(^|[_-])sb[_-]?\d", s, re.IGNORECASE)]
                if len(sa_idxs) < 2 or len(sb_idxs) < 2:
                    half = len(sample_ids) // 2
                    sa_idxs, sb_idxs = list(range(half)), list(range(half, len(sample_ids)))

                outs = _run_all_tools_on_dir(
                    m_dir, out_root / "work_mtbls733", p1_label.split()[0], sample_ids,
                    polarity=p1_meta["polarity"], analyzer=p1_meta["analyzer"], chromatography=p1_meta["chromatography"],
                    expected_rt_max_sec=rt_max, **common_kw,
                )
                truth_rows = _load_mtbls733_truth_csv(args.mtbls733_truth_csv)
                p1_res = score_mtbls733_benchmark(outs, sa_idxs, sb_idxs, truth_table=truth_rows)
                p1_res["dataset_label"] = p1_label
                p1_res["analyzer"] = p1_meta["analyzer"]
                report["pillar1_mtbls733"] = _merge_cohort_block(report.get("pillar1_mtbls733"), p1_res)
                _save_progress()
        except Exception as exc:
            print(f"[Pillar 1 ERROR] {exc}", flush=True)
            if not report.get("pillar1_mtbls733"):
                report["pillar1_mtbls733"] = {"status": "failed", "error": str(exc)}
            _save_progress()

    # ------------------------------------------------------------------
    # PILLAR 2a: MT02 Orbitrap HILIC+ (asari Home Benchmark)
    # ------------------------------------------------------------------
    if "mt02" in pillars and not args.only_qtof:
        print("\n=== [Pillar 2a] MT02 Orbitrap HILIC+ Plasma QCs ===", flush=True)
        try:
            mt02_dir = Path(args.mt02_dir) if args.mt02_dir else (cache_dir / "MT02_mzml")
            if not args.mt02_dir:
                _fetch_mt02(mt02_dir)
            sample_ids, rt_max, fwhm = _inspect_mzml_dir_meta(mt02_dir)
            qc_idxs = list(range(len(sample_ids)))  # All MT02 runs are inter-batch plasma QCs
            outs = _run_all_tools_on_dir(
                mt02_dir, out_root / "work_mt02", "MT02_HILIC_POS", sample_ids,
                polarity="positive", analyzer="orbitrap", chromatography="hilic",
                expected_rt_max_sec=rt_max, **common_kw,
            )
            scored = {t: score_real_cohort(o, qc_idxs=qc_idxs, fwhm_sec=fwhm) for t, o in outs.items()}
            block = {
                "analyzer": "orbitrap",
                "polarity": "positive",
                "chromatography": "hilic",
                "n_runs": len(sample_ids),
                "n_qc": len(qc_idxs),
                "fwhm_sec": round(fwhm, 2),
                "tools": scored,
                "pairwise_matched_qc": compute_pairwise_matched_cv_matrix(outs, qc_idxs, fwhm_sec=fwhm),
            }
            report["pillar2_real"]["MT02_HILIC_POS"] = _merge_cohort_block(report["pillar2_real"].get("MT02_HILIC_POS"), block)
            _save_progress()
        except Exception as exc:
            print(f"[Pillar 2a ERROR] {exc}", flush=True)
            if "MT02_HILIC_POS" not in report["pillar2_real"]:
                report["pillar2_real"]["MT02_HILIC_POS"] = {"status": "failed", "error": str(exc)}
            _save_progress()

    # ------------------------------------------------------------------
    # PILLAR 2b: Real 7-Point Serial Dilution Series (MSV000102295)
    # ------------------------------------------------------------------
    if "dilution" in pillars:
        print("\n=== [Pillar 2b] Real Serial Dilution Cohort ===", flush=True)
        dil_dir = Path(args.dilution_dir) if args.dilution_dir else Path("/tmp/dil_bench/raw")
        if dil_dir.exists() and any(dil_dir.iterdir()):
            try:
                staged_dil = stage_mzml_dir(dil_dir, cache_dir / "dilution_mzml", strip_fractional_ts=True)
                sample_ids, rt_max, fwhm = _inspect_mzml_dir_meta(staged_dil)
                qc_idxs: list[int] = []
                blk_idxs: list[int] = []
                dil_pairs: list[tuple[int, float]] = []
                for i, sid in enumerate(sample_ids):
                    role, df_val = infer_injection_role(sid)
                    low = sid.lower()
                    if role == InjectionRole.BLANK or "0pct" in low or "_0_" in low:
                        blk_idxs.append(i)
                    elif df_val is not None and df_val > 0:
                        dil_pairs.append((i, float(df_val)))
                        if abs(df_val - 1.0) < 0.05:
                            qc_idxs.append(i)
                    elif role == InjectionRole.POOLED_QC or "100" in low or "_r" in low:
                        qc_idxs.append(i)
                        dil_pairs.append((i, 1.0))

                outs = _run_all_tools_on_dir(
                    staged_dil, out_root / "work_dilution", "MSV000102295_DIL", sample_ids,
                    polarity="positive", analyzer="orbitrap", chromatography="rp_c18",
                    expected_rt_max_sec=rt_max, **common_kw,
                )
                scored = {
                    t: score_real_cohort(o, qc_idxs=qc_idxs, blank_idxs=blk_idxs, dilution_pairs=dil_pairs, fwhm_sec=fwhm)
                    for t, o in outs.items()
                }
                report["pillar2_real"]["MSV000102295_DIL"] = {
                    "analyzer": "orbitrap",
                    "polarity": "positive",
                    "chromatography": "rp_c18",
                    "n_runs": len(sample_ids),
                    "n_qc": len(qc_idxs),
                    "n_dilution_points": len(dil_pairs),
                    "fwhm_sec": round(fwhm, 2),
                    "tools": scored,
                    "pairwise_matched_qc": compute_pairwise_matched_cv_matrix(outs, qc_idxs, fwhm_sec=fwhm),
                }
                _save_progress()
            except Exception as exc:
                print(f"[Pillar 2b ERROR] {exc}", flush=True)
                report["pillar2_real"]["MSV000102295_DIL"] = {"status": "failed", "error": str(exc)}
                _save_progress()
        else:
            print(f"  [skip] Dilution directory not found ({dil_dir}); pass --dilution-dir <path> to include.", flush=True)

    # ------------------------------------------------------------------
    # PILLAR 2c: Strictly Unseen Diverse Multi-Platform S3 Real Cohorts
    # ------------------------------------------------------------------
    if "unseen_real" in pillars and args.n_unseen_cohorts > 0:
        print(f"\n=== [Pillar 2c] {args.n_unseen_cohorts} Strictly Unseen Multi-Platform Real Cohorts ===", flush=True)
        try:
            df_man = df_man_cache if df_man_cache is not None else _read_parquet_uri(args.manifest)
            chosen = _select_unseen_diverse_units(df_man, seen_ssl_studies, max_units=args.n_unseen_cohorts, seed=args.seed)
            print(f"[unseen_real] Selected {len(chosen)} unseen cohorts: {[c['unit_id'] for c in chosen]}", flush=True)
            for cmeta in chosen:
                if args.only_qtof and "tof" not in cmeta["analyzer"]:
                    continue
                uid = cmeta["unit_id"]
                assert cmeta["study"] not in seen_ssl_studies, f"Leakage check failed for {uid}!"
                u_dir = cache_dir / "unseen_mzml" / uid
                df_u = df_man[df_man["unit_id"] == uid]
                _, sample_ids, qc_idxs, blk_idxs, ms2_trigs, fwhm = _export_s3_unit_to_mzml(df_u, u_dir, io_workers=args.workers)
                _, rt_max, _ = _inspect_mzml_dir_meta(u_dir)

                outs = _run_all_tools_on_dir(
                    u_dir, out_root / f"work_{uid}", uid, sample_ids,
                    polarity=cmeta["polarity"], analyzer=cmeta["analyzer"], chromatography=cmeta["chromatography"],
                    expected_rt_max_sec=rt_max, **common_kw,
                )
                scored = {
                    t: score_real_cohort(
                        o, qc_idxs=qc_idxs, blank_idxs=blk_idxs, ms2_triggers=ms2_trigs, fwhm_sec=fwhm
                    )
                    for t, o in outs.items()
                }
                block = {
                    "analyzer": cmeta["analyzer"],
                    "polarity": cmeta["polarity"],
                    "chromatography": cmeta["chromatography"],
                    "n_runs": len(sample_ids),
                    "n_qc": len(qc_idxs),
                    "n_ms2_triggers": len(ms2_trigs),
                    "fwhm_sec": round(fwhm, 2),
                    "tools": scored,
                    "pairwise_matched_qc": compute_pairwise_matched_cv_matrix(outs, qc_idxs, fwhm_sec=fwhm),
                }
                report["pillar2_real"][uid] = _merge_cohort_block(report["pillar2_real"].get(uid), block)
                _save_progress()
        except Exception as exc:
            print(f"[Pillar 2c ERROR] {exc}", flush=True)
            report["pillar2_real"]["_unseen_real_error"] = str(exc)
            _save_progress()

    # ------------------------------------------------------------------
    # PILLAR 3: Synthetic Ground-Truth Non-Gaussian & Co-Eluting Stress Test
    # ------------------------------------------------------------------
    if "synthetic" in pillars:
        print("\n=== [Pillar 3] Synthetic Non-Gaussian & Co-Eluting Isomer Stress Test ===", flush=True)
        for idx_s, (analyzer, sigma_ppm, seed_off) in enumerate([("orbitrap", 2.0, 0), ("qtof", 8.0, 100)]):
            if args.only_qtof and analyzer != "qtof":
                continue
            sname = f"Synthetic_{analyzer.upper()}"
            mzml_dir = cache_dir / f"synth_{analyzer}_mzml"
            if mzml_dir.exists():
                shutil.rmtree(mzml_dir)
            mzml_dir.mkdir(parents=True, exist_ok=True)
            cohort = generate_synthetic_cohort(
                n_bio=10,
                n_qc=6,
                dilution_factors=(1.0, 0.5, 0.25, 0.125),
                n_blank=2,
                n_background_peaks=140,
                analyzer=analyzer,
                sigma_ppm_400=sigma_ppm,
                intensity_scale=25.0,
                seed=args.seed + seed_off + idx_s,
            )
            for run in cohort.runs:
                if run.start_timestamp is not None:
                    run.start_timestamp = run.start_timestamp.replace(microsecond=0)
                write_mzml(run, mzml_dir / f"{run.run_id}.mzML", compress=True)
            sample_ids = [r.run_id for r in cohort.runs]
            outs = _run_all_tools_on_dir(
                mzml_dir, out_root / f"work_synth_{analyzer}", sname, sample_ids,
                polarity="positive", analyzer=analyzer, chromatography="hilic",
                expected_rt_max_sec=240.0, **common_kw,
            )
            block = {
                "analyzer": analyzer,
                "n_runs": len(cohort.runs),
                "n_truth": len(cohort.truths),
                "tools": {t: score_synthetic_cohort(o, cohort) for t, o in outs.items()},
            }
            report["pillar3_synthetic"][sname] = _merge_cohort_block(report["pillar3_synthetic"].get(sname), block)
            _save_progress()

    # Auto-generate publication figures if plotter script is present
    plot_script = Path(__file__).resolve().parent / "plot_phase1_paper_figures.py"
    fig_dir = out_root / "figures"
    if plot_script.exists():
        print(f"\n[paper-bench] Generating publication figures -> {fig_dir}", flush=True)
        subprocess.run(
            [sys.executable, str(plot_script), "--report-json", str(out_root / "paper_benchmark_report.json"), "--output-dir", str(fig_dir)],
            check=False,
        )

    if args.s3_upload_prefix:
        print(f"\n[paper-bench] Syncing results to {args.s3_upload_prefix} ...", flush=True)
        subprocess.run(
            [
                "aws", "s3", "sync", str(out_root), args.s3_upload_prefix.rstrip("/") + "/",
                "--exclude", "_cache/*", "--exclude", "work_*/*",
            ],
            check=False,
        )

    print(f"\n[paper-bench] COMPLETE! Summary -> {out_root / 'paper_benchmark_summary.md'}", flush=True)


if __name__ == "__main__":
    main()
