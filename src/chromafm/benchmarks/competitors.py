"""Unified competitor adapters for apples-to-apples Phase 1 feature-detection benchmarking.

Runs all extractors on the EXACT same `.mzML` directory using default/auto parameters,
measures wall-clock runtime and process-tree peak RSS memory, and returns a standardized
`CompetitorOutput` table `(mzs, rts_sec, areas[N_samples, F])` for identical downstream scoring.

Supported tools:
  - `chromafm_peak_gat`     : ChromaFM-Peak v2 + Cohort-MassGAT v3 (GPU or CPU)
  - `chromafm_peak`         : ChromaFM-Peak v2 ablation (no GAT)
  - `chromafm_physics`      : ChromaFM Phase 1 Physics Consensus (MCR-ALS, zero neural weights)
  - `asari`                 : asari-metabolomics (Nat. Commun. 2023)
  - `masscube`              : MassCube (Nat. Commun. 2025)
  - `mzmine`                : MZmine 3.9 / 4.x headless CLI (ADAP + LocalMin + JoinAlign + PeakFinder)
  - `xcms`                  : Bioconductor XCMS (centWave + obiwarp + peakDensity + fillChromPeaks)
  - `qalgorithms`           : ODEA-project qAlgorithms C++ CLI (+ transparent cohort alignment)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import numpy as np
import pandas as pd

try:
    import psutil
except Exception:  # pragma: no cover - optional fallback
    psutil = None

from chromafm.extractor.io import read_mzml, write_mzml
from chromafm.extractor.pipeline import extract_directory


@dataclass
class CompetitorOutput:
    """Standardized output of one feature-detection algorithm on one cohort."""

    tool: str
    status: str  # "ok" | "not_installed" | "skipped" | "failed" | "timeout"
    version: str = "unknown"
    wall_sec: float = 0.0
    peak_rss_mb: float = 0.0
    n_manual_params: int = 0
    mzs: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    rts_sec: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    areas: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))  # (N_samples, F)
    sample_ids: list[str] = field(default_factory=list)
    n_compounds: int | None = None
    error: str | None = None
    table_path: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def n_features(self) -> int:
        return int(self.mzs.size)


# ---------------------------------------------------------------------------
# Subprocess wall-clock & peak-RSS memory monitor + mzML staging
# ---------------------------------------------------------------------------

_FRAC_TS_RE = re.compile(
    rb'(startTimeStamp="\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.\d+)?(?:\+00:00|Z)(")'
)


def stage_mzml_dir(
    input_dir: Path,
    dst_dir: Path,
    *,
    strip_fractional_ts: bool = False,
) -> Path:
    """Stage standardized .mzML files for external baselines (lossless .mzXML->.mzML & optional header fix)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    raw_files = sorted(
        p
        for p in input_dir.iterdir()
        if p.is_file() and p.name.lower().endswith((".mzml", ".mzml.gz", ".mzxml", ".mzxml.gz"))
    )
    for src in raw_files:
        low = src.name.lower()
        if low.endswith((".mzxml", ".mzxml.gz")):
            stem = src.name
            for suf in (".gz", ".mzXML", ".mzxml"):
                if stem.endswith(suf):
                    stem = stem[: -len(suf)]
            out_f = dst_dir / f"{stem}.mzML"
            if not out_f.exists():
                run = read_mzml(src, load_ms2=False)
                if strip_fractional_ts and run.start_timestamp is not None:
                    run.start_timestamp = run.start_timestamp.replace(microsecond=0)
                write_mzml(run, out_f, compress=True)
            continue

        out_f = dst_dir / src.name
        if out_f.exists():
            continue
        if strip_fractional_ts and low.endswith(".mzml"):
            data = src.read_bytes()
            head = data[:65536]
            patched_head, n_sub = _FRAC_TS_RE.subn(rb"\1Z\2", head)
            if n_sub > 0:
                out_f.write_bytes(patched_head + data[65536:])
                continue
        try:
            out_f.symlink_to(src.resolve())
        except OSError:
            shutil.copy2(src, out_f)
    return dst_dir


def _tree_rss_mb(pid: int) -> float:
    """Sum RSS memory (MB) across a process and all its active descendants."""
    if psutil is None:
        return 0.0
    try:
        root = psutil.Process(pid)
        total = root.memory_info().rss
        for child in root.children(recursive=True):
            try:
                total += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return float(total) / (1024.0 * 1024.0)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0.0


def run_monitored_subprocess(
    cmd: list[str],
    *,
    timeout_sec: int = 900,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> tuple[int, float, float, str, str]:
    """Execute a subprocess while measuring exact wall-clock seconds and process-tree peak RSS MB."""
    t0 = time.perf_counter()
    peak_rss = 0.0
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=str(cwd) if cwd is not None else None,
    )
    try:
        while proc.poll() is None:
            rss = _tree_rss_mb(proc.pid)
            if rss > peak_rss:
                peak_rss = rss
            if (time.perf_counter() - t0) > timeout_sec:
                try:
                    if psutil is not None:
                        root = psutil.Process(proc.pid)
                        for ch in root.children(recursive=True):
                            ch.kill()
                    proc.kill()
                except Exception:
                    pass
                out, err = proc.communicate()
                return -9, time.perf_counter() - t0, peak_rss, out, f"TIMEOUT > {timeout_sec}s\n{err}"
            time.sleep(0.05)
        out, err = proc.communicate()
        elapsed = time.perf_counter() - t0
        return int(proc.returncode or 0), elapsed, peak_rss, out, err
    except Exception as exc:  # pragma: no cover
        try:
            proc.kill()
        except Exception:
            pass
        return -1, time.perf_counter() - t0, peak_rss, "", str(exc)


# ---------------------------------------------------------------------------
# Sample column matching & unit-testable competitor table parsers
# ---------------------------------------------------------------------------


def _normalize_stem(name: str) -> str:
    s = Path(str(name).strip()).name
    for suf in (".gz", ".mzML", ".mzml", ".mzXML", ".mzxml", ".raw", ".RAW"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    # MZmine modular CSV appends " Peak area" / " Peak height" or "datafile:<name>:area"
    s = re.sub(r"^datafile:", "", s)
    s = re.sub(r":(area|height|rt|mz)$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+Peak\s+(area|height)$", "", s, flags=re.IGNORECASE)
    for suf in (".gz", ".mzML", ".mzml", ".mzXML", ".mzxml"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    return s.strip()


def match_sample_columns(columns: list[str], sample_ids: list[str]) -> dict[int, str]:
    """Map each canonical sample_id index to its corresponding abundance column in an exported table."""
    norm_cols = {c: _normalize_stem(c) for c in columns}
    col_map: dict[int, str] = {}
    used_cols: set[str] = set()

    # Pass 1: exact column name or exact normalized stem match
    for idx, sid in enumerate(sample_ids):
        sid_n = _normalize_stem(sid)
        for c in columns:
            if c in used_cols:
                continue
            if c == sid or norm_cols[c] == sid_n:
                col_map[idx] = c
                used_cols.add(c)
                break

    # Pass 2: prefix / substring match for tools that sanitize hyphens or dots
    for idx, sid in enumerate(sample_ids):
        if idx in col_map:
            continue
        sid_clean = re.sub(r"[^a-zA-Z0-9]", "", _normalize_stem(sid)).lower()
        for c in columns:
            if c in used_cols:
                continue
            c_clean = re.sub(r"[^a-zA-Z0-9]", "", norm_cols[c]).lower()
            if c_clean and (c_clean == sid_clean or c_clean.startswith(sid_clean) or sid_clean.startswith(c_clean)):
                col_map[idx] = c
                used_cols.add(c)
                break
    return col_map


def _maybe_minutes_to_seconds(rts: np.ndarray, expected_rt_max_sec: float | None = None) -> np.ndarray:
    """Convert retention times from minutes to seconds when a tool outputs minutes (max RT < 60)."""
    if rts.size == 0:
        return rts
    rmax = float(np.nanmax(rts))
    if expected_rt_max_sec is not None and expected_rt_max_sec > 75.0:
        if rmax > 0.0 and rmax <= (expected_rt_max_sec / 20.0) and rmax < 65.0:
            return rts * 60.0
    elif rmax > 0.0 and rmax < 45.0:
        return rts * 60.0
    return rts


def _extract_areas(df: pd.DataFrame, sample_ids: list[str], col_map: dict[int, str]) -> np.ndarray:
    areas = np.zeros((len(sample_ids), len(df)), dtype=np.float64)
    for idx, col in col_map.items():
        vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        areas[idx] = np.maximum(vals, 0.0)
    return areas


def parse_asari_table(
    table_path: Path,
    sample_ids: list[str],
    *,
    expected_rt_max_sec: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int | None]:
    """Parse asari preferred/full Feature_table.tsv into (mzs, rts_sec, areas, n_compounds)."""
    df = pd.read_csv(table_path, sep="\t")
    if df.empty or "mz" not in df.columns or "rtime" not in df.columns:
        return np.zeros(0), np.zeros(0), np.zeros((len(sample_ids), 0)), 0
    mzs = pd.to_numeric(df["mz"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    rts = pd.to_numeric(df["rtime"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    # asari natively outputs rtime in seconds; still guard extreme edge cases
    if expected_rt_max_sec is not None and expected_rt_max_sec > 120.0 and rts.size > 0 and float(np.nanmax(rts)) < 35.0:
        rts = rts * 60.0
    meta_cols = {
        "id_number", "mz", "rtime", "rtime_left_base", "rtime_right_base",
        "parent_masstrack_id", "peak_area", "cSelectivity", "goodness_fitting",
        "snr", "detection_counts", "emp_compound",
    }
    cand_cols = [c for c in df.columns if c not in meta_cols]
    col_map = match_sample_columns(cand_cols, sample_ids)
    areas = _extract_areas(df, sample_ids, col_map)
    n_cmpd: int | None = None
    if "emp_compound" in df.columns:
        n_cmpd = int(df["emp_compound"].dropna().nunique())
    return mzs, rts, areas, n_cmpd


def parse_masscube_table(
    table_path: Path,
    sample_ids: list[str],
    *,
    expected_rt_max_sec: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int | None]:
    """Parse MassCube aligned feature table (.txt/.tsv/.csv) into (mzs, rts_sec, areas, n_compounds)."""
    sep = "\t" if table_path.suffix.lower() in (".txt", ".tsv") else ","
    df = pd.read_csv(table_path, sep=sep)
    if df.empty:
        return np.zeros(0), np.zeros(0), np.zeros((len(sample_ids), 0)), 0
    mz_col = next((c for c in ("m/z", "mz", "m_z", "precursor_mz", "mzmed") if c in df.columns), None)
    rt_col = next((c for c in ("RT", "rt", "rtime", "retention_time", "rtmed") if c in df.columns), None)
    if mz_col is None or rt_col is None:
        return np.zeros(0), np.zeros(0), np.zeros((len(sample_ids), 0)), 0
    mzs = pd.to_numeric(df[mz_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    rts = pd.to_numeric(df[rt_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    rts = _maybe_minutes_to_seconds(rts, expected_rt_max_sec)
    col_map = match_sample_columns(list(df.columns), sample_ids)
    areas = _extract_areas(df, sample_ids, col_map)
    n_cmpd = None
    for gcol in ("group_id", "feature_group", "compound_id"):
        if gcol in df.columns:
            n_cmpd = int(df[gcol].dropna().nunique())
            break
    return mzs, rts, areas, n_cmpd


def parse_mzmine_csv(
    csv_path: Path,
    sample_ids: list[str],
    *,
    expected_rt_max_sec: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int | None]:
    """Parse MZmine 3/4 modular CSV export into (mzs, rts_sec, areas, n_compounds)."""
    df = pd.read_csv(csv_path)
    if df.empty:
        return np.zeros(0), np.zeros(0), np.zeros((len(sample_ids), 0)), 0
    mz_col = next((c for c in ("mz", "row m/z", "m/z", "average_mz") if c in df.columns), None)
    rt_col = next((c for c in ("rt", "row retention time", "RT", "average_rt") if c in df.columns), None)
    if mz_col is None or rt_col is None:
        return np.zeros(0), np.zeros(0), np.zeros((len(sample_ids), 0)), 0
    mzs = pd.to_numeric(df[mz_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    rts = pd.to_numeric(df[rt_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    # MZmine exports retention times in minutes
    rts = _maybe_minutes_to_seconds(rts, expected_rt_max_sec)

    # Prefer explicit area columns (`datafile:<name>:area` or `<name> Peak area`)
    area_cols = [
        c for c in df.columns
        if c.endswith(":area") or "peak area" in c.lower()
    ]
    if not area_cols:
        area_cols = [c for c in df.columns if c.endswith(":height") or "peak height" in c.lower()]
    if not area_cols:
        area_cols = list(df.columns)
    col_map = match_sample_columns(area_cols, sample_ids)
    areas = _extract_areas(df, sample_ids, col_map)
    n_cmpd = None
    for gcol in ("feature_group", "correlation group ID", "ion_identities:iin_id"):
        if gcol in df.columns:
            n_cmpd = int(df[gcol].dropna().nunique())
            break
    return mzs, rts, areas, n_cmpd


def parse_xcms_csv(
    csv_path: Path,
    sample_ids: list[str],
    *,
    expected_rt_max_sec: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse standardized XCMS CSV (`mz, rt_sec, <sample_ids>`) into (mzs, rts_sec, areas)."""
    df = pd.read_csv(csv_path)
    if df.empty or "mz" not in df.columns:
        return np.zeros(0), np.zeros(0), np.zeros((len(sample_ids), 0))
    rt_col = "rt_sec" if "rt_sec" in df.columns else next((c for c in ("rtmed", "rt", "rtime") if c in df.columns), None)
    if rt_col is None:
        return np.zeros(0), np.zeros(0), np.zeros((len(sample_ids), 0))
    mzs = pd.to_numeric(df["mz"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    rts = pd.to_numeric(df[rt_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    if expected_rt_max_sec is not None and expected_rt_max_sec > 120.0 and rts.size > 0 and float(np.nanmax(rts)) < 35.0:
        rts = rts * 60.0
    cand_cols = [c for c in df.columns if c not in ("mz", "rt_sec", "rtmed", "rt", "rtime")]
    col_map = match_sample_columns(cand_cols, sample_ids)
    areas = _extract_areas(df, sample_ids, col_map)
    return mzs, rts, areas


def align_qalgorithms_csvs(
    per_file_tables: dict[str, Path],
    sample_ids: list[str],
    *,
    mz_tol_ppm: float = 10.0,
    rt_tol_sec: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align single-file qAlgorithms peak CSVs into a cohort feature table (greedy nearest-cluster)."""
    clusters_mz: list[float] = []
    clusters_rt: list[float] = []
    clusters_cnt: list[int] = []
    clusters_areas: list[np.ndarray] = []
    n_s = len(sample_ids)

    for s_idx, sid in enumerate(sample_ids):
        p = per_file_tables.get(sid)
        if p is None or not p.exists():
            continue
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        if df.empty:
            continue
        mz_col = next((c for c in ("mz", "m/z", "mass", "mz_mean") if c in df.columns), None)
        rt_col = next((c for c in ("retentionTime", "rt", "RT", "rtime", "retention_time") if c in df.columns), None)
        area_col = next((c for c in ("area", "peakArea", "intensity", "height") if c in df.columns), None)
        if not (mz_col and rt_col and area_col):
            continue
        mzs = pd.to_numeric(df[mz_col], errors="coerce").to_numpy(dtype=np.float64)
        rts = pd.to_numeric(df[rt_col], errors="coerce").to_numpy(dtype=np.float64)
        vals = pd.to_numeric(df[area_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        valid = np.isfinite(mzs) & np.isfinite(rts) & (vals > 0.0)
        mzs, rts, vals = mzs[valid], rts[valid], vals[valid]
        if mzs.size == 0:
            continue

        # Match against existing clusters using sorted m/z lookup
        if clusters_mz:
            cmz_arr = np.asarray(clusters_mz, dtype=np.float64)
            crt_arr = np.asarray(clusters_rt, dtype=np.float64)
            order = np.argsort(cmz_arr)
            cmz_s = cmz_arr[order]
        else:
            order = np.zeros(0, dtype=np.int64)
            cmz_s = np.zeros(0, dtype=np.float64)
            crt_arr = np.zeros(0, dtype=np.float64)

        for mz_v, rt_v, a_v in zip(mzs, rts, vals, strict=True):
            best_c = -1
            if cmz_s.size > 0:
                dmz = max(0.003, mz_tol_ppm * 1e-6 * mz_v)
                lo = int(np.searchsorted(cmz_s, mz_v - dmz, side="left"))
                hi = int(np.searchsorted(cmz_s, mz_v + dmz, side="right"))
                best_d = 1e9
                for pos in range(lo, hi):
                    cid = int(order[pos])
                    dt = abs(float(crt_arr[cid]) - float(rt_v))
                    if dt <= rt_tol_sec:
                        ppm = abs(float(cmz_s[pos]) - float(mz_v)) / max(float(mz_v), 1.0) * 1e6
                        d = float(np.hypot(ppm / mz_tol_ppm, dt / rt_tol_sec))
                        if d < best_d:
                            best_d = d
                            best_c = cid
            if best_c >= 0:
                clusters_areas[best_c][s_idx] = max(clusters_areas[best_c][s_idx], float(a_v))
                c_n = clusters_cnt[best_c]
                clusters_mz[best_c] = (clusters_mz[best_c] * c_n + float(mz_v)) / (c_n + 1)
                clusters_rt[best_c] = (clusters_rt[best_c] * c_n + float(rt_v)) / (c_n + 1)
                clusters_cnt[best_c] = c_n + 1
            else:
                row = np.zeros(n_s, dtype=np.float64)
                row[s_idx] = float(a_v)
                clusters_mz.append(float(mz_v))
                clusters_rt.append(float(rt_v))
                clusters_cnt.append(1)
                clusters_areas.append(row)

    if not clusters_mz:
        return np.zeros(0), np.zeros(0), np.zeros((n_s, 0))
    return (
        np.asarray(clusters_mz, dtype=np.float64),
        np.asarray(clusters_rt, dtype=np.float64),
        np.stack(clusters_areas, axis=1),  # (N_samples, F)
    )


# ---------------------------------------------------------------------------
# MZmine 3.9 / 4.x headless XML batch builder
# ---------------------------------------------------------------------------


def build_mzmine_batch_xml(
    mzml_files: list[Path],
    output_csv_base: Path,
    *,
    analyzer: str = "orbitrap",
) -> str:
    """Generate a clean, standardized MZmine 3.9/4.x LC-MS1 .mzbatch XML (zero per-dataset tuning)."""
    is_tof = "tof" in analyzer.lower()
    mz_tol_abs = "0.005" if not is_tof else "0.01"
    mz_tol_ppm = "10.0" if not is_tof else "20.0"
    rt_tol_min = "0.25"  # 15 s standard join aligner tolerance

    file_entries = "\n".join(f"            <file>{xml_escape(str(p.resolve()))}</file>" for p in mzml_files)
    csv_str = xml_escape(str(output_csv_base.resolve()))

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<batch mzmine_version="3.9.0">
    <batchstep method="io.github.mzmine.modules.io.import_rawdata_all.AllSpectralDataImportModule" parameter_version="1">
        <parameter name="File names">
{file_entries}
        </parameter>
        <parameter name="Advanced import" selected="false"/>
        <parameter name="Metadata file" selected="false"/>
        <parameter name="Spectral library files"/>
    </batchstep>
    <batchstep method="io.github.mzmine.modules.dataprocessing.featdet_massdetection.MassDetectionModule" parameter_version="1">
        <parameter name="Raw data files" type="BATCH_LAST_FILES"/>
        <parameter name="Scan filters" selected="true">
            <parameter name="Scan number"/>
            <parameter name="Base Filtering Integer"/>
            <parameter name="Retention time"/>
            <parameter name="Mobility"/>
            <parameter name="MS level filter" selected="MS1, level = 1">1</parameter>
            <parameter name="Scan definition"/>
            <parameter name="Polarity">Any</parameter>
            <parameter name="Spectrum type">ANY</parameter>
        </parameter>
        <parameter name="Scan types (IMS)">All scan types</parameter>
        <parameter name="Mass detector" selected_item="Centroid">
            <module name="Centroid">
                <parameter name="Noise level">0.0</parameter>
            </module>
        </parameter>
    </batchstep>
    <batchstep method="io.github.mzmine.modules.dataprocessing.featdet_adapchromatogrambuilder.ModularADAPChromatogramBuilderModule" parameter_version="1">
        <parameter name="Raw data files" type="BATCH_LAST_FILES"/>
        <parameter name="Scan filters" selected="true">
            <parameter name="Scan number"/>
            <parameter name="Base Filtering Integer"/>
            <parameter name="Retention time"/>
            <parameter name="Mobility"/>
            <parameter name="MS level filter" selected="MS1, level = 1">1</parameter>
            <parameter name="Scan definition"/>
            <parameter name="Polarity">Any</parameter>
            <parameter name="Spectrum type">ANY</parameter>
        </parameter>
        <parameter name="Minimum consecutive scans">4</parameter>
        <parameter name="Minimum intensity for consecutive scans">100.0</parameter>
        <parameter name="Minimum absolute height">500.0</parameter>
        <parameter name="m/z tolerance (scan-to-scan)">
            <absolutetolerance>{mz_tol_abs}</absolutetolerance>
            <ppmtolerance>{mz_tol_ppm}</ppmtolerance>
        </parameter>
        <parameter name="Suffix">chromatograms</parameter>
        <parameter name="Allow single scan chromatograms"/>
    </batchstep>
    <batchstep method="io.github.mzmine.modules.dataprocessing.featdet_chromatogramdeconvolution.minimumsearch.MinimumSearchFeatureResolverModule" parameter_version="2">
        <parameter name="Feature lists" type="BATCH_LAST_FEATURELISTS"/>
        <parameter name="Suffix">resolved</parameter>
        <parameter name="Original feature list">REMOVE</parameter>
        <parameter name="MS/MS scan pairing" selected="false"/>
        <parameter name="Dimension">Retention time</parameter>
        <parameter name="Chromatographic threshold">0.85</parameter>
        <parameter name="Minimum search range RT/Mobility (absolute)">0.05</parameter>
        <parameter name="Minimum relative height">0.0</parameter>
        <parameter name="Minimum absolute height">500.0</parameter>
        <parameter name="Min ratio of peak top/edge">1.7</parameter>
        <parameter name="Peak duration range (min/mobility)">
            <min>0.01</min>
            <max>1.5</max>
        </parameter>
        <parameter name="Minimum scans (data points)">4</parameter>
    </batchstep>
    <batchstep method="io.github.mzmine.modules.dataprocessing.align_join.JoinAlignerModule" parameter_version="1">
        <parameter name="Feature lists" type="BATCH_LAST_FEATURELISTS"/>
        <parameter name="Feature list name">Aligned feature list</parameter>
        <parameter name="m/z tolerance (sample-to-sample)">
            <absolutetolerance>{mz_tol_abs}</absolutetolerance>
            <ppmtolerance>{mz_tol_ppm}</ppmtolerance>
        </parameter>
        <parameter name="Weight for m/z">3.0</parameter>
        <parameter name="Retention time tolerance" unit="MINUTES">{rt_tol_min}</parameter>
        <parameter name="Weight for RT">1.0</parameter>
        <parameter name="Mobility tolerance" selected="false"/>
        <parameter name="Mobility weight">1.0</parameter>
        <parameter name="Require same charge state">false</parameter>
        <parameter name="Require same ID">false</parameter>
        <parameter name="Compare isotope pattern" selected="false"/>
        <parameter name="Compare spectra similarity" selected="false"/>
        <parameter name="Original feature list">REMOVE</parameter>
    </batchstep>
    <batchstep method="io.github.mzmine.modules.dataprocessing.gapfill_peakfinder.multithreaded.MultiThreadPeakFinderModule" parameter_version="1">
        <parameter name="Feature lists" type="BATCH_LAST_FEATURELISTS"/>
        <parameter name="Name suffix">gap-filled</parameter>
        <parameter name="Intensity tolerance">0.2</parameter>
        <parameter name="m/z tolerance (sample-to-sample)">
            <absolutetolerance>{mz_tol_abs}</absolutetolerance>
            <ppmtolerance>{mz_tol_ppm}</ppmtolerance>
        </parameter>
        <parameter name="Retention time tolerance" unit="MINUTES">{rt_tol_min}</parameter>
        <parameter name="Minimum scans (data points)">3</parameter>
        <parameter name="Original feature list">REMOVE</parameter>
    </batchstep>
    <batchstep method="io.github.mzmine.modules.io.export_features_csv.CSVExportModularModule" parameter_version="1">
        <parameter name="Feature lists" type="BATCH_LAST_FEATURELISTS"/>
        <parameter name="Filename">
            <current_file>{csv_str}</current_file>
        </parameter>
        <parameter name="Field separator">,</parameter>
        <parameter name="Identification separator">;</parameter>
        <parameter name="Remove empty columns">false</parameter>
        <parameter name="Filter rows">ALL</parameter>
    </batchstep>
</batch>
"""


# ---------------------------------------------------------------------------
# Tool executable discovery helpers
# ---------------------------------------------------------------------------


def discover_mzmine_bin(explicit: str | None = None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    for name in ("mzmine", "MZmine"):
        w = shutil.which(name)
        if w:
            return Path(w)
    candidates = [
        Path.home() / "user-default-efs" / "tools" / "mzmine_current",
        Path.home() / "user-default-efs" / "tools",
    ]
    for root in candidates:
        if not root.exists():
            continue
        for hit in sorted(root.rglob("mzmine")) + sorted(root.rglob("MZmine")):
            if hit.is_file() and os.access(hit, os.X_OK):
                return hit
    return None


def discover_xcms_rscript(explicit: str | None = None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    for cand in (
        Path.home() / "xcms_env" / "bin" / "Rscript",
        Path("/tmp/xcms_env/bin/Rscript"),
        Path.home() / "user-default-efs" / "envs" / "xcms" / "bin" / "Rscript",
    ):
        if cand.exists():
            return cand
    w = shutil.which("Rscript")
    return Path(w) if w else None


def discover_qalgorithms_bin(explicit: str | None = None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    w = shutil.which("qAlgorithms")
    if w:
        return Path(w)
    root = Path.home() / "user-default-efs" / "tools" / "qAlgorithms"
    if root.exists():
        for hit in root.rglob("qAlgorithms"):
            if hit.is_file() and os.access(hit, os.X_OK):
                return hit
    return None


# ---------------------------------------------------------------------------
# Competitor execution adapters
# ---------------------------------------------------------------------------


def run_chromafm_competitor(
    input_dir: Path,
    out_dir: Path,
    study_id: str,
    sample_ids: list[str],
    *,
    mode: str = "peak_gat",  # "peak_gat" | "peak" | "physics"
    peak_model_path: str | None = None,
    gat_model_path: str | None = None,
    gat_node_thresh: float = 0.35,
    device: str = "auto",
    workers: int = 8,
    min_dqs: float = 0.2,
    chromatography: str = "unknown",
    tool_label: str | None = None,
) -> CompetitorOutput:
    """Run ChromaFM Phase 1 in neural (`peak_gat`, `peak`) or physics (`physics`) mode."""
    label = tool_label or f"chromafm_{mode}"
    sub_out = out_dir / label
    if sub_out.exists():
        shutil.rmtree(sub_out)
    sub_out.mkdir(parents=True, exist_ok=True)

    use_peak = peak_model_path if mode in ("peak_gat", "peak") else None
    use_gat = gat_model_path if mode == "peak_gat" else None
    if mode in ("peak_gat", "peak") and not use_peak:
        return CompetitorOutput(tool=label, status="skipped", error="peak_model_path not provided", sample_ids=sample_ids)

    rss_before = _tree_rss_mb(os.getpid())
    t0 = time.perf_counter()
    try:
        ext, _ = extract_directory(
            input_dir,
            sub_out,
            study_id=study_id,
            max_workers=workers,
            min_dqs=min_dqs,
            write_csv=False,
            write_html=False,
            peak_model_path=use_peak,
            gat_model_path=use_gat,
            peak_device=device,
            gat_node_thresh=gat_node_thresh,
        )
        wall = time.perf_counter() - t0
    except Exception as exc:
        return CompetitorOutput(
            tool=label,
            status="failed",
            wall_sec=round(time.perf_counter() - t0, 2),
            error=str(exc),
            sample_ids=sample_ids,
        )
    rss_after = _tree_rss_mb(os.getpid())

    res = ext.result
    feats = res.features
    # Map extracted sample_ids -> canonical sample_ids order
    run_idx = {sid: i for i, sid in enumerate(res.sample_ids)}
    order_map = [run_idx.get(sid, -1) for sid in sample_ids]
    n_f = len(feats)
    mzs = np.array([f.consensus_mz for f in feats], dtype=np.float64)
    rts = np.array([f.apex_rt_sec for f in feats], dtype=np.float64)
    raw_areas = np.stack([f.sample_areas for f in feats], axis=1) if n_f > 0 else np.zeros((len(res.sample_ids), 0))
    areas = np.zeros((len(sample_ids), n_f), dtype=np.float64)
    for out_i, src_i in enumerate(order_map):
        if src_i >= 0 and n_f > 0:
            areas[out_i] = np.maximum(raw_areas[src_i], 0.0)

    metro = res.metrology or ext.metrology
    n_cmpd = len({f.compound_id for f in feats if getattr(f, "compound_id", None)}) if n_f > 0 else 0
    return CompetitorOutput(
        tool=label,
        status="ok",
        version=f"chromafm-v2({mode},{device})",
        wall_sec=round(wall, 2),
        peak_rss_mb=round(max(rss_before, rss_after), 1),
        n_manual_params=0,
        mzs=mzs,
        rts_sec=rts,
        areas=areas,
        sample_ids=list(sample_ids),
        n_compounds=n_cmpd or None,
        table_path=str(sub_out / "features.parquet"),
        extra={
            "sigma_mz_ppm": round(float(metro.mass_error_ppm_median), 3),
            "fwhm_sec": round(float(metro.median_fwhm_sec), 3),
            "noise_mad": round(float(metro.noise_floor_mad), 1),
        },
    )


def run_asari_competitor(
    input_dir: Path,
    out_dir: Path,
    polarity: str,
    sample_ids: list[str],
    *,
    analyzer: str = "orbitrap",
    expected_rt_max_sec: float | None = None,
    workers: int = 1,
    timeout_sec: int = 900,
) -> CompetitorOutput:
    """Run asari-metabolomics in an isolated monitored subprocess (with fair Q-TOF preset when analyzer=qtof)."""
    if shutil.which("asari") is None:
        return CompetitorOutput(tool="asari", status="not_installed", sample_ids=sample_ids)
    mode = "neg" if polarity.lower().startswith("neg") else "pos"
    is_tof = "tof" in analyzer.lower()
    asari_out = out_dir / "asari_baseline"
    if asari_out.exists():
        shutil.rmtree(asari_out)

    has_mzxml = any(p.name.lower().endswith((".mzxml", ".mzxml.gz")) for p in input_dir.iterdir() if p.is_file())
    run_in = stage_mzml_dir(input_dir, out_dir / "_asari_stage", strip_fractional_ts=False) if has_mzxml else input_dir

    # Detect version
    ver = "asari"
    try:
        v_proc = subprocess.run(["asari", "--version"], capture_output=True, text=True, timeout=10)
        v_txt = (v_proc.stdout or v_proc.stderr or "").strip()
        if v_txt:
            ver = v_txt.splitlines()[0][:64]
    except Exception:
        pass

    cmd = ["asari", "process", "-i", str(run_in), "-o", str(asari_out), "--mode", mode, "-c", str(max(1, workers))]
    n_params = 1  # --mode
    if is_tof:
        # Fair documented asari Q-TOF settings (default 5 ppm / 100k height is Orbitrap-only)
        try:
            h_proc = subprocess.run(["asari", "process", "-h"], capture_output=True, text=True, timeout=10)
            h_txt = (h_proc.stdout or "") + (h_proc.stderr or "")
        except Exception:
            h_txt = ""
        if "--mass_accuracy" in h_txt:
            cmd.extend(["--mass_accuracy", "20"])
            n_params += 1
        elif "--ppm" in h_txt:
            cmd.extend(["--ppm", "20"])
            n_params += 1
        if "--min_peak_height" in h_txt:
            cmd.extend(["--min_peak_height", "1000"])
            n_params += 1
        if "--min_intensity_threshold" in h_txt:
            cmd.extend(["--min_intensity_threshold", "200"])
            n_params += 1

    rc, wall, peak_rss, out, err = run_monitored_subprocess(cmd, timeout_sec=timeout_sec)
    if rc == -9:
        return CompetitorOutput(tool="asari", status="timeout", version=ver, wall_sec=round(wall, 2), peak_rss_mb=round(peak_rss, 1), error=err[-400:], sample_ids=sample_ids)
    if rc != 0:
        tail = " | ".join((err or out).strip().splitlines()[-4:])
        return CompetitorOutput(tool="asari", status="failed", version=ver, wall_sec=round(wall, 2), peak_rss_mb=round(peak_rss, 1), error=tail, sample_ids=sample_ids)

    table = None
    for pat in ("preferred_Feature_table.tsv", "full_Feature_table.tsv", "Feature_table.tsv"):
        hits = list(asari_out.rglob(pat))
        if hits:
            table = hits[0]
            break
    if table is None:
        return CompetitorOutput(tool="asari", status="failed", version=ver, wall_sec=round(wall, 2), peak_rss_mb=round(peak_rss, 1), error="No Feature_table.tsv produced", sample_ids=sample_ids)

    mzs, rts, areas, n_cmpd = parse_asari_table(table, sample_ids, expected_rt_max_sec=expected_rt_max_sec)
    return CompetitorOutput(
        tool="asari",
        status="ok",
        version=ver,
        wall_sec=round(wall, 2),
        peak_rss_mb=round(peak_rss, 1),
        n_manual_params=n_params,
        mzs=mzs,
        rts_sec=rts,
        areas=areas,
        sample_ids=list(sample_ids),
        n_compounds=n_cmpd,
        table_path=str(table),
    )


def run_masscube_competitor(
    input_dir: Path,
    out_dir: Path,
    polarity: str,
    sample_ids: list[str],
    *,
    analyzer: str = "orbitrap",
    expected_rt_max_sec: float | None = None,
    timeout_sec: int = 900,
) -> CompetitorOutput:
    """Run MassCube in an isolated monitored subprocess (with fair Q-TOF preset when analyzer=qtof)."""
    check = subprocess.run([sys.executable, "-c", "import masscube; print(getattr(masscube, '__version__', 'installed'))"], capture_output=True, text=True)
    if check.returncode != 0:
        return CompetitorOutput(tool="masscube", status="not_installed", sample_ids=sample_ids)
    ver = f"masscube-{check.stdout.strip() or 'installed'}"

    mc_dir = out_dir / "masscube_baseline"
    if mc_dir.exists():
        shutil.rmtree(mc_dir)
    data_dir = mc_dir / "data"
    stage_mzml_dir(input_dir, data_dir, strip_fractional_ts=True)

    ion_mode = "negative" if polarity.lower().startswith("neg") else "positive"
    is_tof = "tof" in analyzer.lower()
    runner_code = (
        "import inspect, sys\n"
        "from masscube.workflows import untargeted_metabolomics_workflow\n"
        "d, mode, is_tof = sys.argv[1], sys.argv[2], sys.argv[3] == '1'\n"
        "sig = inspect.signature(untargeted_metabolomics_workflow)\n"
        "kw = {}\n"
        "if 'ion_mode' in sig.parameters:\n"
        "    kw['ion_mode'] = mode\n"
        "if is_tof:\n"
        "    for k in ('ms_type', 'instrument_type', 'instrument'):\n"
        "        if k in sig.parameters:\n"
        "            kw[k] = 'tof'\n"
        "            break\n"
        "    if 'int_tol' in sig.parameters:\n"
        "        kw['int_tol'] = 1000\n"
        "    if 'mz_tol_ms1' in sig.parameters:\n"
        "        kw['mz_tol_ms1'] = 0.015\n"
        "    if 'params' in sig.parameters:\n"
        "        try:\n"
        "            from masscube.params import Params\n"
        "            p = Params()\n"
        "            if hasattr(p, 'set_default'):\n"
        "                p.set_default(ms_type='tof', ion_mode=mode)\n"
        "            for attr, val in (('int_tol', 1000), ('mz_tol_ms1', 0.015), ('ms1_tol', 0.015)):\n"
        "                if hasattr(p, attr):\n"
        "                    setattr(p, attr, val)\n"
        "            kw['params'] = p\n"
        "        except Exception:\n"
        "            pass\n"
        "try:\n"
        "    untargeted_metabolomics_workflow(d, **kw)\n"
        "except TypeError:\n"
        "    try:\n"
        "        untargeted_metabolomics_workflow(d, ion_mode=mode)\n"
        "    except TypeError:\n"
        "        untargeted_metabolomics_workflow(d)\n"
    )
    cmd = [sys.executable, "-c", runner_code, str(mc_dir), ion_mode, "1" if is_tof else "0"]
    rc, wall, peak_rss, out, err = run_monitored_subprocess(cmd, timeout_sec=timeout_sec)
    if rc == -9:
        return CompetitorOutput(tool="masscube", status="timeout", version=ver, wall_sec=round(wall, 2), peak_rss_mb=round(peak_rss, 1), error=err[-400:], sample_ids=sample_ids)
    if rc != 0:
        tail = " | ".join((err or out).strip().splitlines()[-4:])
        return CompetitorOutput(tool="masscube", status="failed", version=ver, wall_sec=round(wall, 2), peak_rss_mb=round(peak_rss, 1), error=tail, sample_ids=sample_ids)

    tables = [
        p for p in mc_dir.rglob("*.txt")
        if "aligned" in p.name.lower() or "feature" in p.name.lower()
    ] + [
        p for p in mc_dir.rglob("*.csv")
        if "aligned" in p.name.lower() or "feature" in p.name.lower()
    ]
    if not tables:
        return CompetitorOutput(tool="masscube", status="failed", version=ver, wall_sec=round(wall, 2), peak_rss_mb=round(peak_rss, 1), error="No aligned feature table produced", sample_ids=sample_ids)

    table = sorted(tables, key=lambda p: ("aligned" not in p.name.lower(), len(p.name)))[0]
    mzs, rts, areas, n_cmpd = parse_masscube_table(table, sample_ids, expected_rt_max_sec=expected_rt_max_sec)
    return CompetitorOutput(
        tool="masscube",
        status="ok",
        version=ver,
        wall_sec=round(wall, 2),
        peak_rss_mb=round(peak_rss, 1),
        n_manual_params=2 if is_tof else 1,  # ion_mode (+ Q-TOF preset)
        mzs=mzs,
        rts_sec=rts,
        areas=areas,
        sample_ids=list(sample_ids),
        n_compounds=n_cmpd,
        table_path=str(table),
    )


def _write_mzmine_fontconfig(dst_dir: Path) -> Path | None:
    """Create a minimal fontconfig XML pointing at real .ttf directories (fixes JavaFX PrismFontLoader NPE)."""
    font_dirs: list[Path] = []
    for cand in (
        Path.home() / "xcms_env" / "fonts",
        Path.home() / "xcms_env" / "share" / "fonts",
        Path("/opt/conda/fonts"),
        Path("/opt/conda/share/fonts"),
        Path("/usr/share/fonts"),
    ):
        if cand.exists() and any(cand.rglob("*.ttf")):
            font_dirs.append(cand.resolve())
    if not font_dirs:
        return None
    fc_cache = dst_dir / "_fc_cache"
    fc_cache.mkdir(parents=True, exist_ok=True)
    dir_tags = "\n".join(f"  <dir>{xml_escape(str(d))}</dir>" for d in font_dirs)
    xml = (
        '<?xml version="1.0"?>\n'
        '<!DOCTYPE fontconfig SYSTEM "fonts.dtd">\n'
        "<fontconfig>\n"
        f"{dir_tags}\n"
        f"  <cachedir>{xml_escape(str(fc_cache.resolve()))}</cachedir>\n"
        '  <alias><family>sans-serif</family><prefer><family>DejaVu Sans</family></prefer></alias>\n'
        '  <alias><family>monospace</family><prefer><family>DejaVu Sans Mono</family></prefer></alias>\n'
        "</fontconfig>\n"
    )
    fc_path = dst_dir / "mzmine_fonts.conf"
    fc_path.write_text(xml, encoding="utf-8")
    return fc_path


def run_mzmine_competitor(
    input_dir: Path,
    out_dir: Path,
    analyzer: str,
    sample_ids: list[str],
    *,
    mzmine_bin: str | None = None,
    expected_rt_max_sec: float | None = None,
    workers: int = 8,
    timeout_sec: int = 900,
) -> CompetitorOutput:
    """Run MZmine 3.9/4.x headlessly via generated .mzbatch XML."""
    bin_path = discover_mzmine_bin(mzmine_bin)
    if bin_path is None:
        return CompetitorOutput(tool="mzmine", status="not_installed", sample_ids=sample_ids)

    mz_dir = out_dir / "mzmine_baseline"
    if mz_dir.exists():
        shutil.rmtree(mz_dir)
    mz_dir.mkdir(parents=True, exist_ok=True)

    stage_dir = stage_mzml_dir(input_dir, mz_dir / "staged_mzml", strip_fractional_ts=False)
    mzml_files = sorted(stage_dir.glob("*.mzML"))
    if not mzml_files:
        return CompetitorOutput(tool="mzmine", status="failed", error="No staged .mzML files", sample_ids=sample_ids)

    out_csv_base = mz_dir / "mzmine_features.csv"
    batch_xml = build_mzmine_batch_xml(mzml_files, out_csv_base, analyzer=analyzer)
    batch_file = mz_dir / "workflow.mzbatch"
    batch_file.write_text(batch_xml, encoding="utf-8")

    env = os.environ.copy()
    fc_path = _write_mzmine_fontconfig(mz_dir)
    font_dir_prop = ""
    for cand_f in (
        Path.home() / "xcms_env" / "fonts",
        Path.home() / "xcms_env" / "share" / "fonts",
        Path("/opt/conda/fonts"),
        Path("/usr/share/fonts"),
    ):
        if cand_f.exists() and any(cand_f.rglob("*.ttf")):
            font_dir_prop = f" -Dprism.fontdir={cand_f.resolve()}"
            break
    java_flags = f"-Djava.awt.headless=true -Dprism.order=sw{font_dir_prop} -XX:ActiveProcessorCount={max(1, workers)}"
    env["JAVA_OPTS"] = f"{env.get('JAVA_OPTS', '')} {java_flags}".strip()
    env["_JAVA_OPTIONS"] = f"{env.get('_JAVA_OPTIONS', '')} {java_flags}".strip()
    if fc_path is not None:
        env["FONTCONFIG_FILE"] = str(fc_path.resolve())
        env["FONTCONFIG_PATH"] = str(mz_dir.resolve())
    cmd = [str(bin_path), "--batch", str(batch_file)]
    if shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", *cmd]
    rc, wall, peak_rss, out, err = run_monitored_subprocess(cmd, timeout_sec=timeout_sec, env=env)
    ver = bin_path.parent.parent.name
    if rc == -9:
        return CompetitorOutput(tool="mzmine", status="timeout", version=ver, wall_sec=round(wall, 2), peak_rss_mb=round(peak_rss, 1), error=err[-400:], sample_ids=sample_ids)
    if rc != 0:
        tail = " | ".join((err or out).strip().splitlines()[-5:])
        return CompetitorOutput(tool="mzmine", status="failed", version=ver, wall_sec=round(wall, 2), peak_rss_mb=round(peak_rss, 1), error=tail, sample_ids=sample_ids)

    csv_hits = sorted(mz_dir.glob("*.csv"))
    if not csv_hits:
        return CompetitorOutput(tool="mzmine", status="failed", version=ver, wall_sec=round(wall, 2), peak_rss_mb=round(peak_rss, 1), error="No CSV exported by MZmine", sample_ids=sample_ids)

    table = csv_hits[0]
    mzs, rts, areas, n_cmpd = parse_mzmine_csv(table, sample_ids, expected_rt_max_sec=expected_rt_max_sec)
    return CompetitorOutput(
        tool="mzmine",
        status="ok",
        version=ver,
        wall_sec=round(wall, 2),
        peak_rss_mb=round(peak_rss, 1),
        n_manual_params=10,  # ADAP + LocalMin + JoinAlign + PeakFinder thresholds
        mzs=mzs,
        rts_sec=rts,
        areas=areas,
        sample_ids=list(sample_ids),
        n_compounds=n_cmpd,
        table_path=str(table),
    )


def run_xcms_competitor(
    input_dir: Path,
    out_dir: Path,
    analyzer: str,
    sample_ids: list[str],
    *,
    rscript_bin: str | None = None,
    xcms_script: Path | None = None,
    expected_rt_max_sec: float | None = None,
    workers: int = 4,
    timeout_sec: int = 900,
) -> CompetitorOutput:
    """Run Bioconductor XCMS (centWave + obiwarp + peakDensity + fillChromPeaks) via Rscript."""
    rbin = discover_xcms_rscript(rscript_bin)
    if rbin is None:
        return CompetitorOutput(tool="xcms", status="not_installed", sample_ids=sample_ids)

    script_path = xcms_script or (Path(__file__).resolve().parents[3] / "scripts" / "run_xcms_baseline.R")
    if not script_path.exists():
        return CompetitorOutput(tool="xcms", status="failed", error=f"Missing {script_path}", sample_ids=sample_ids)

    xc_dir = out_dir / "xcms_baseline"
    if xc_dir.exists():
        shutil.rmtree(xc_dir)
    xc_dir.mkdir(parents=True, exist_ok=True)
    out_csv = xc_dir / "xcms_features.csv"

    cmd = [str(rbin), str(script_path), str(input_dir), str(out_csv), analyzer, str(max(1, workers))]
    rc, wall, peak_rss, out, err = run_monitored_subprocess(cmd, timeout_sec=timeout_sec)
    ver = "xcms"
    for ln in out.splitlines():
        m = re.search(r"version=([^\s|]+)", ln)
        if m:
            ver = f"xcms-{m.group(1)}"
            break

    if rc == -9:
        return CompetitorOutput(tool="xcms", status="timeout", version=ver, wall_sec=round(wall, 2), peak_rss_mb=round(peak_rss, 1), error=err[-400:], sample_ids=sample_ids)
    if rc != 0 or not out_csv.exists():
        tail = " | ".join((err or out).strip().splitlines()[-5:])
        return CompetitorOutput(tool="xcms", status="failed", version=ver, wall_sec=round(wall, 2), peak_rss_mb=round(peak_rss, 1), error=tail, sample_ids=sample_ids)

    mzs, rts, areas = parse_xcms_csv(out_csv, sample_ids, expected_rt_max_sec=expected_rt_max_sec)
    return CompetitorOutput(
        tool="xcms",
        status="ok",
        version=ver,
        wall_sec=round(wall, 2),
        peak_rss_mb=round(peak_rss, 1),
        n_manual_params=8,  # ppm, peakwidth[2], snthresh, prefilter[2], bw, binSize
        mzs=mzs,
        rts_sec=rts,
        areas=areas,
        sample_ids=list(sample_ids),
        table_path=str(out_csv),
    )


def run_qalgorithms_competitor(
    input_dir: Path,
    out_dir: Path,
    sample_ids: list[str],
    *,
    qalg_bin: str | None = None,
    timeout_sec: int = 900,
) -> CompetitorOutput:
    """Run ODEA-project qAlgorithms C++ CLI across all .mzML files + transparent cohort alignment."""
    qbin = discover_qalgorithms_bin(qalg_bin)
    if qbin is None:
        return CompetitorOutput(tool="qalgorithms", status="not_installed", sample_ids=sample_ids)

    qa_dir = out_dir / "qalgorithms_baseline"
    if qa_dir.exists():
        shutil.rmtree(qa_dir)
    qa_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = stage_mzml_dir(input_dir, qa_dir / "staged_mzml", strip_fractional_ts=False)

    # Probe help to check supported output flags
    help_res = subprocess.run([str(qbin), "-h"], capture_output=True, text=True, timeout=10)
    help_txt = (help_res.stdout or "") + (help_res.stderr or "")
    extra_flags: list[str] = []
    if "-printfeatures" in help_txt:
        extra_flags.append("-printfeatures")
    elif "-pf" in help_txt:
        extra_flags.append("-pf")

    cmd = [str(qbin), "-i", str(stage_dir), "-o", str(qa_dir), *extra_flags]
    rc, wall, peak_rss, out, err = run_monitored_subprocess(cmd, timeout_sec=timeout_sec)
    combined = (out + "\n" + err).lower()
    if "profile" in combined and ("centroid" in combined or "not supported" in combined or "error" in combined) and not list(qa_dir.glob("*.csv")):
        return CompetitorOutput(
            tool="qalgorithms",
            status="skipped",
            version="qAlgorithms",
            wall_sec=round(wall, 2),
            peak_rss_mb=round(peak_rss, 1),
            error="profile-mode mzML required by qAlgorithms (input cohort is centroided)",
            sample_ids=sample_ids,
        )
    if rc == -9:
        return CompetitorOutput(tool="qalgorithms", status="timeout", version="qAlgorithms", wall_sec=round(wall, 2), peak_rss_mb=round(peak_rss, 1), error=err[-400:], sample_ids=sample_ids)

    csvs = [p for p in qa_dir.rglob("*.csv") if "feature" in p.name.lower() or "peak" in p.name.lower()]
    if not csvs:
        csvs = list(qa_dir.rglob("*.csv"))
    if not csvs:
        tail = " | ".join((err or out).strip().splitlines()[-4:])
        return CompetitorOutput(tool="qalgorithms", status="failed", version="qAlgorithms", wall_sec=round(wall, 2), peak_rss_mb=round(peak_rss, 1), error=tail or "No CSV outputs", sample_ids=sample_ids)

    per_file: dict[str, Path] = {}
    for sid in sample_ids:
        sid_low = _normalize_stem(sid).lower()
        for cp in csvs:
            if sid_low in cp.name.lower():
                per_file[sid] = cp
                break
    mzs, rts, areas = align_qalgorithms_csvs(per_file, sample_ids)
    return CompetitorOutput(
        tool="qalgorithms",
        status="ok",
        version="qAlgorithms",
        wall_sec=round(wall, 2),
        peak_rss_mb=round(peak_rss, 1),
        n_manual_params=0,
        mzs=mzs,
        rts_sec=rts,
        areas=areas,
        sample_ids=list(sample_ids),
        table_path=str(qa_dir),
    )
