"""SageMaker & S3 Phase 1 benchmark runner for ChromaFM (synthetic + real public mzML studies)."""

from __future__ import annotations

import argparse
import html.parser
import json
import re
import shutil
import subprocess
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from chromafm.benchmarks.metrics import (
    compute_dilution_linearity,
    compute_dilution_slope_accuracy,
    compute_pooled_qc_rsd,
    evaluate_feature_recovery,
)
from chromafm.benchmarks.synthetic import SyntheticCohort, generate_synthetic_cohort
from chromafm.corpus.schema import InjectionRole
from chromafm.extractor.io import infer_injection_role, read_mzml, write_mzml
from chromafm.extractor.pipeline import extract_directory

DEFAULT_S3_PREFIX = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm"
MT02_ZIP_URLS = [
    "https://github.com/shuzhao-li/data/raw/main/data/MT02Dataset.zip",
    "https://github.com/shuzhao-li/data/raw/master/data/MT02Dataset.zip",
]


class _HrefParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            for k, v in attrs:
                if k == "href" and v:
                    self.hrefs.append(v)


def _run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    print(f"$ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=True, text=True, capture_output=False)


def _sync_s3(src: str, dst: str, *, exclude_pickles: bool = True) -> None:
    cmd = ["aws", "s3", "sync", src, dst, "--exclude", "masscube_baseline/data/*"]
    if exclude_pickles:
        cmd.extend(["--exclude", "*.pickle"])
    _run_cmd(cmd)


def _http_get_text(url: str, *, retries: int = 4, timeout: int = 30) -> str | None:
    """Fetch text URL with polite User-Agent and exponential backoff against EBI rate limits."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ChromaFM/0.1 (+https://github.com/akoumavich/chromafm)"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="ignore")
        except Exception:
            if attempt + 1 < retries:
                time.sleep(1.5 * (2**attempt))
    return None


def _discover_mtbls_mzmls(url: str, depth: int = 0, max_depth: int = 2) -> list[tuple[str, str]]:
    """Recursively list .mzML / .mzML.gz files from EBI MetaboLights HTTPS directory indexes."""
    # Try FILES/ directly at depth 0 to avoid extra round-trips on EBI.
    urls_to_try = [url.rstrip("/") + "/FILES/", url] if depth == 0 else [url]
    found: list[tuple[str, str]] = []
    for target_url in urls_to_try:
        body = _http_get_text(target_url)
        if not body:
            continue
        parser = _HrefParser()
        parser.feed(body)
        subdirs: list[str] = []
        for href in parser.hrefs:
            if href.startswith("?") or href.startswith("/") or href in ("../", "./"):
                continue
            low = href.lower()
            if low.endswith(".mzml") or low.endswith(".mzml.gz"):
                found.append((Path(href).name, target_url.rstrip("/") + "/" + href))
            elif href.endswith("/") and depth < max_depth:
                if any(k in low for k in ("files", "raw", "derived", "mzml", "pos", "neg", "hilic", "rp")):
                    subdirs.append(target_url.rstrip("/") + "/" + href)
        if found:
            return found
        for sd in subdirs:
            found.extend(_discover_mtbls_mzmls(sd, depth=depth + 1, max_depth=max_depth))
        if found:
            return found
    return found


def _head_size_mb(url: str) -> float | None:
    """Return remote file size in MB via HTTP HEAD with retry."""
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url,
                method="HEAD",
                headers={"User-Agent": "ChromaFM/0.1"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                cl = resp.headers.get("Content-Length")
                return round(int(cl) / (1024 * 1024), 1) if cl else None
        except Exception:
            if attempt + 1 < 3:
                time.sleep(1.0 * (attempt + 1))
    return None


def _download_one(url: str, out_f: Path, idx: int, total: int, role_label: str) -> Path:
    if out_f.exists() and out_f.stat().st_size > 0:
        mb = out_f.stat().st_size / (1024 * 1024)
        print(f"[{idx}/{total}] Cached: {out_f.name} ({mb:.1f} MB, {role_label})", flush=True)
        return out_f
    part = out_f.with_suffix(out_f.suffix + ".part")
    for attempt in range(4):
        try:
            t0 = time.perf_counter()
            req = urllib.request.Request(url, headers={"User-Agent": "ChromaFM/0.1"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                cl = resp.headers.get("Content-Length")
                size_str = f"{int(cl) / (1024 * 1024):.1f} MB" if cl else "? MB"
                print(f"[{idx}/{total}] Downloading {out_f.name} ({size_str}, {role_label}) ...", flush=True)
                with open(part, "wb") as dst:
                    shutil.copyfileobj(resp, dst, length=1024 * 1024)
            part.replace(out_f)
            dt = max(time.perf_counter() - t0, 1e-3)
            got_mb = out_f.stat().st_size / (1024 * 1024)
            print(f"[{idx}/{total}] Done: {out_f.name} ({got_mb:.1f} MB in {dt:.1f}s = {got_mb / dt:.1f} MB/s)", flush=True)
            return out_f
        except Exception as exc:
            part.unlink(missing_ok=True)
            if attempt + 1 == 4:
                raise
            wait = 2.0 * (2**attempt)
            print(f"[{idx}/{total}] Retry {out_f.name} in {wait:.0f}s ({exc})", flush=True)
            time.sleep(wait)
    return out_f


def _fetch_metabolights_mzmls(
    study_id: str,
    dest_dir: Path,
    max_files: int = 24,
    pattern_filter: str | None = None,
    max_file_mb: float = 150.0,
    download_workers: int = 4,
) -> list[Path]:
    """Download centroided .mzML / .mzML.gz files in parallel from EBI MetaboLights HTTPS."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    root_url = f"https://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/{study_id}/"
    found_urls = _discover_mtbls_mzmls(root_url, depth=0, max_depth=2)
    if pattern_filter:
        found_urls = [u for u in found_urls if pattern_filter.lower() in u[0].lower()]

    if not found_urls:
        raise RuntimeError(
            f"No .mzML files found on MetaboLights HTTPS for {study_id}. "
            "Check the accession or pass a local/S3 directory with `run`."
        )

    # Probe file size before downloading so we never pull 800 MB profile-mode files by accident.
    probe_mb = _head_size_mb(found_urls[0][1])
    if probe_mb is not None and probe_mb > max_file_mb:
        raise RuntimeError(
            f"{study_id} files are ~{probe_mb:.0f} MB each (likely profile-mode, > --max-file-mb {max_file_mb:.0f}). "
            "Pick a centroided study via `discover-mtbls` or raise --max-file-mb."
        )

    # Balanced selection: all dilution runs first, then up to 8 QCs, 2 blanks, and biologicals.
    dils = [u for u in found_urls if infer_injection_role(u[0])[0] == InjectionRole.DILUTION_QC]
    qcs = [u for u in found_urls if infer_injection_role(u[0])[0] == InjectionRole.POOLED_QC]
    blks = [u for u in found_urls if infer_injection_role(u[0])[0] == InjectionRole.BLANK]
    bios = [
        u
        for u in found_urls
        if infer_injection_role(u[0])[0]
        not in (InjectionRole.DILUTION_QC, InjectionRole.POOLED_QC, InjectionRole.BLANK)
    ]

    selected: list[tuple[str, str]] = []
    selected.extend(dils[:max_files])
    rem = max_files - len(selected)
    if rem > 0 and qcs:
        qc_take = min(len(qcs), max(6, rem // 2))
        qc_idx = np.linspace(0, len(qcs) - 1, qc_take, dtype=int)
        selected.extend(qcs[i] for i in qc_idx)
    rem = max_files - len(selected)
    if rem > 0 and blks:
        selected.extend(blks[: min(2, rem)])
    rem = max_files - len(selected)
    if rem > 0 and bios:
        selected.extend(bios[:rem])

    tasks = []
    for i, (fname, url) in enumerate(selected, start=1):
        role, df = infer_injection_role(fname)
        label = f"{role.value}, dil={df}" if df is not None else role.value
        tasks.append((url, dest_dir / fname, i, len(selected), label))

    with ThreadPoolExecutor(max_workers=max(1, download_workers)) as pool:
        downloaded = list(pool.map(lambda t: _download_one(*t), tasks))
    return downloaded


def _fetch_mt02_dataset(dest_dir: Path) -> list[Path]:
    """Download Shuzhao Li Lab's official MT02 Orbitrap HILIC+ mzML benchmark dataset."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(dest_dir.glob("*.mzML"))
    if existing:
        print(f"MT02 already cached ({len(existing)} mzML files in {dest_dir}).", flush=True)
        return existing

    zip_path = dest_dir / "MT02Dataset.zip"
    downloaded = False
    for url in MT02_ZIP_URLS:
        try:
            print(f"Downloading MT02 from {url} ...", flush=True)
            urllib.request.urlretrieve(url, zip_path)
            if zip_path.stat().st_size > 100_000:
                downloaded = True
                break
        except Exception as exc:
            print(f"  Mirror failed ({exc}), trying next...", flush=True)

    if not downloaded:
        # Fallback: shallow git clone of shuzhao-li/data
        tmp_repo = dest_dir / "_shuzhao_data"
        if tmp_repo.exists():
            shutil.rmtree(tmp_repo)
        _run_cmd(["git", "clone", "--depth", "1", "https://github.com/shuzhao-li/data.git", str(tmp_repo)])
        for z in tmp_repo.rglob("*MT02*.zip"):
            shutil.copy2(z, zip_path)
            downloaded = True
            break
        if not downloaded:
            for f in tmp_repo.rglob("*.mzML"):
                shutil.copy2(f, dest_dir / f.name)
        shutil.rmtree(tmp_repo, ignore_errors=True)

    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if member.lower().endswith(".mzml") and not Path(member).name.startswith("."):
                    out_f = dest_dir / Path(member).name
                    with zf.open(member) as src, open(out_f, "wb") as dst:
                        shutil.copyfileobj(src, dst)
        zip_path.unlink(missing_ok=True)

    mzmls = sorted(dest_dir.glob("*.mzML"))
    if not mzmls:
        raise RuntimeError("Failed to locate .mzML files inside MT02 archive.")
    return mzmls


_FRAC_TS_RE = re.compile(
    rb'(startTimeStamp="\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.\d+)?(?:\+00:00|Z)(")'
)


def _stage_mzml_for_baseline(
    input_dir: Path,
    dst_dir: Path,
    *,
    strip_fractional_ts: bool = False,
) -> Path:
    """Stage .mzML inputs for competitor tools (converting .mzXML losslessly and optionally fixing timestamps)."""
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
            # Strip fractional seconds ONLY in header startTimeStamp="..." (MassCube crashes on .1156263Z).
            data = src.read_bytes()
            head = data[:65536]
            patched_head, n_sub = _FRAC_TS_RE.subn(rb"\1Z\2", head)
            if n_sub > 0:
                out_f.write_bytes(patched_head + data[65536:])
            else:
                out_f.symlink_to(src.resolve())
        else:
            out_f.symlink_to(src.resolve())
    return dst_dir


def _find_asari_feature_table(asari_out: Path) -> Path | None:
    for pattern in ("preferred_Feature_table.tsv", "full_Feature_table.tsv", "Feature_table.tsv"):
        hits = list(asari_out.rglob(pattern))
        if hits:
            return hits[0]
    return None


def _evaluate_asari_table(
    table_path: Path,
    sample_ids: list[str],
    sample_roles: list[InjectionRole],
    dilution_factors: list[float | None] | None = None,
    synthetic_cohort: SyntheticCohort | None = None,
) -> dict[str, object]:
    """Parse asari's preferred_Feature_table.tsv and compute apples-to-apples benchmark metrics."""
    df = pd.read_csv(table_path, sep="\t")
    if df.empty or "mz" not in df.columns or "rtime" not in df.columns:
        return {"n_features": 0}

    # Map sample_id -> matching asari column name (asari strips .mzML).
    col_map: dict[int, str] = {}
    for idx, sid in enumerate(sample_ids):
        if sid in df.columns:
            col_map[idx] = sid
        else:
            matches = [c for c in df.columns if c.startswith(sid) or sid.startswith(c)]
            if matches:
                col_map[idx] = matches[0]

    n_feats = len(df)
    n_samples = len(sample_ids)
    areas = np.zeros((n_samples, n_feats), dtype=np.float64)
    for idx, col in col_map.items():
        areas[idx] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    metrics: dict[str, object] = {"n_features": n_feats, "table": str(table_path)}

    qc_idx = [i for i, r in enumerate(sample_roles) if r == InjectionRole.POOLED_QC]
    if len(qc_idx) >= 2 and n_feats > 0:
        rsd = compute_pooled_qc_rsd(areas[qc_idx])
        fin = rsd[np.isfinite(rsd)]
        metrics["pooled_qc_median_rsd"] = round(float(np.median(fin)), 4) if fin.size > 0 else None
        metrics["pooled_qc_frac_rsd_lt_20pct"] = round(float(np.mean(fin < 0.20)), 4) if fin.size > 0 else None

    if dilution_factors is not None and n_feats > 0:
        dil_pairs = [(i, d) for i, d in enumerate(dilution_factors) if d is not None and d > 0]
        if len(dil_pairs) >= 3:
            d_idx = [p[0] for p in dil_pairs]
            d_fac = np.array([p[1] for p in dil_pairs], dtype=np.float64)
            if np.std(d_fac) > 0:
                r2 = compute_dilution_linearity(areas[d_idx], d_fac)
                sl = compute_dilution_slope_accuracy(areas[d_idx], d_fac)
                fin_r2 = r2[np.isfinite(r2)]
                fin_sl = sl[np.isfinite(sl)]
                metrics["dilution_median_r2"] = round(float(np.median(fin_r2)), 4) if fin_r2.size > 0 else None
                metrics["dilution_median_slope"] = round(float(np.median(fin_sl)), 4) if fin_sl.size > 0 else None

    if synthetic_cohort is not None and n_feats > 0:
        pred_mz = df["mz"].to_numpy(dtype=np.float64)
        pred_rt = df["rtime"].to_numpy(dtype=np.float64)
        truth_mz = np.array([t.mz for t in synthetic_cohort.truths])
        truth_rt = np.array([t.apex_rt_sec for t in synthetic_cohort.truths])
        truth_areas = np.stack([t.true_areas for t in synthetic_cohort.truths], axis=1)
        rec = evaluate_feature_recovery(
            truth_mz, truth_rt, truth_areas, pred_mz, pred_rt, areas, mz_tol_ppm=15.0, rt_tol_sec=8.0
        )
        metrics["precision"] = round(rec.precision, 4)
        metrics["recall"] = round(rec.recall, 4)
        metrics["f1"] = round(rec.f1, 4)
        metrics["median_area_corr"] = round(rec.median_area_corr, 4)
    return metrics


def _maybe_run_asari(
    input_dir: Path,
    out_dir: Path,
    polarity: str,
    sample_ids: list[str],
    sample_roles: list[InjectionRole],
    dilution_factors: list[float | None] | None = None,
    synthetic_cohort: SyntheticCohort | None = None,
    workers: int = 1,
    timeout_sec: int = 180,
) -> dict[str, object]:
    """Run asari side-by-side if installed and score its output with identical metrics.

    Note: defaults to `-c 1` because asari 2.1.x multiprocessing can hang under Python 3.13.
    """
    if shutil.which("asari") is None:
        return {"status": "not_installed"}
    mode = "neg" if polarity == "negative" else "pos"
    asari_out = out_dir / "asari_baseline"
    if asari_out.exists():
        shutil.rmtree(asari_out)

    # Convert .mzXML inputs losslessly to .mzML so asari can be benchmarked on .mzXML cohorts too.
    has_mzxml = any(p.name.lower().endswith((".mzxml", ".mzxml.gz")) for p in input_dir.iterdir() if p.is_file())
    run_in = _stage_mzml_for_baseline(input_dir, out_dir / "_asari_mzml_stage", strip_fractional_ts=False) if has_mzxml else input_dir

    t0 = time.perf_counter()
    cmd = [
        "asari",
        "process",
        "-i",
        str(run_in),
        "-o",
        str(asari_out),
        "--mode",
        mode,
        "-c",
        str(max(1, workers)),
    ]
    print(f"$ {' '.join(cmd)}", flush=True)
    try:
        proc = subprocess.run(cmd, check=True, text=True, capture_output=True, timeout=timeout_sec)
        elapsed = round(time.perf_counter() - t0, 2)
        if proc.stdout:
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            for ln in lines[-8:]:
                print(f"  [asari] {ln}", flush=True)
    except subprocess.TimeoutExpired:
        return {"status": f"timeout (>{timeout_sec}s)"}
    except subprocess.CalledProcessError as exc:
        err_tail = (exc.stderr or exc.stdout or "").strip().splitlines()[-3:]
        return {"status": f"failed (exit {exc.returncode})", "error": " | ".join(err_tail)}

    table = _find_asari_feature_table(asari_out)
    res: dict[str, object] = {"status": "ok", "wall_sec": elapsed}
    if table is not None:
        res.update(
            _evaluate_asari_table(
                table,
                sample_ids=sample_ids,
                sample_roles=sample_roles,
                dilution_factors=dilution_factors,
                synthetic_cohort=synthetic_cohort,
            )
        )
    return res


def _maybe_run_masscube(
    input_dir: Path,
    out_dir: Path,
    polarity: str,
    sample_ids: list[str],
    sample_roles: list[InjectionRole],
    dilution_factors: list[float | None] | None = None,
    synthetic_cohort: SyntheticCohort | None = None,
) -> dict[str, object]:
    """Run MassCube untargeted workflow side-by-side if installed and score with identical metrics."""
    try:
        from masscube.workflows import untargeted_metabolomics_workflow  # type: ignore[import-not-found]
    except Exception:
        return {"status": "not_installed"}

    mc_dir = out_dir / "masscube_baseline"
    if mc_dir.exists():
        shutil.rmtree(mc_dir)
    data_dir = mc_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Stage mzML files into MassCube's expected `data/` directory (converting .mzXML & sanitizing fractional timestamps).
    _stage_mzml_for_baseline(input_dir, data_dir, strip_fractional_ts=True)

    t0 = time.perf_counter()
    ion_mode = "negative" if polarity == "negative" else "positive"
    try:
        untargeted_metabolomics_workflow(str(mc_dir), ion_mode=ion_mode)
        elapsed = round(time.perf_counter() - t0, 2)
    except TypeError:
        try:
            untargeted_metabolomics_workflow(str(mc_dir))
            elapsed = round(time.perf_counter() - t0, 2)
        except Exception as exc:
            return {"status": f"failed ({exc})"}
    except Exception as exc:
        return {"status": f"failed ({exc})"}

    # Locate MassCube aligned feature table.
    tables = [
        p
        for p in mc_dir.rglob("*.txt")
        if "aligned" in p.name.lower() or "feature" in p.name.lower()
    ] + [
        p
        for p in mc_dir.rglob("*.csv")
        if "aligned" in p.name.lower() or "feature" in p.name.lower()
    ]
    if not tables:
        return {"status": "ok_no_table_found", "wall_sec": elapsed}

    table_path = tables[0]
    sep = "\t" if table_path.suffix.lower() in (".txt", ".tsv") else ","
    df = pd.read_csv(table_path, sep=sep)
    res: dict[str, object] = {"status": "ok", "wall_sec": elapsed, "n_features": len(df), "table": str(table_path)}

    col_map: dict[int, str] = {}
    for idx, sid in enumerate(sample_ids):
        if sid in df.columns:
            col_map[idx] = sid
        else:
            hits = [c for c in df.columns if c.startswith(sid) or sid.startswith(c)]
            if hits:
                col_map[idx] = hits[0]

    if col_map and len(df) > 0:
        areas = np.zeros((len(sample_ids), len(df)), dtype=np.float64)
        for idx, col in col_map.items():
            areas[idx] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

        qc_idx = [i for i, r in enumerate(sample_roles) if r == InjectionRole.POOLED_QC]
        if len(qc_idx) >= 2:
            rsd = compute_pooled_qc_rsd(areas[qc_idx])
            fin = rsd[np.isfinite(rsd)]
            res["pooled_qc_median_rsd"] = round(float(np.median(fin)), 4) if fin.size > 0 else None
            res["pooled_qc_frac_rsd_lt_20pct"] = round(float(np.mean(fin < 0.20)), 4) if fin.size > 0 else None

        if dilution_factors is not None:
            dil_pairs = [(i, d) for i, d in enumerate(dilution_factors) if d is not None and d > 0]
            if len(dil_pairs) >= 3:
                d_idx = [p[0] for p in dil_pairs]
                d_fac = np.array([p[1] for p in dil_pairs], dtype=np.float64)
                if np.std(d_fac) > 0:
                    r2 = compute_dilution_linearity(areas[d_idx], d_fac)
                    sl = compute_dilution_slope_accuracy(areas[d_idx], d_fac)
                    fin_r2 = r2[np.isfinite(r2)]
                    fin_sl = sl[np.isfinite(sl)]
                    res["dilution_median_r2"] = round(float(np.median(fin_r2)), 4) if fin_r2.size > 0 else None
                    res["dilution_median_slope"] = round(float(np.median(fin_sl)), 4) if fin_sl.size > 0 else None

        if synthetic_cohort is not None and len(df) > 0:
            mz_col = next((c for c in ("m/z", "mz", "m_z", "precursor_mz") if c in df.columns), None)
            rt_col = next((c for c in ("RT", "rt", "rtime", "retention_time") if c in df.columns), None)
            if mz_col and rt_col:
                pred_mz = pd.to_numeric(df[mz_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                pred_rt = pd.to_numeric(df[rt_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                # MassCube reports RT in minutes when max(RT) < 60 while truth is in seconds.
                if pred_rt.size > 0 and float(np.nanmax(pred_rt)) < 60.0 and float(max(t.apex_rt_sec for t in synthetic_cohort.truths)) > 60.0:
                    pred_rt = pred_rt * 60.0
                truth_mz = np.array([t.mz for t in synthetic_cohort.truths])
                truth_rt = np.array([t.apex_rt_sec for t in synthetic_cohort.truths])
                truth_areas = np.stack([t.true_areas for t in synthetic_cohort.truths], axis=1)
                rec = evaluate_feature_recovery(
                    truth_mz, truth_rt, truth_areas, pred_mz, pred_rt, areas, mz_tol_ppm=15.0, rt_tol_sec=8.0
                )
                res["precision"] = round(rec.precision, 4)
                res["recall"] = round(rec.recall, 4)
                res["f1"] = round(rec.f1, 4)
                res["median_area_corr"] = round(rec.median_area_corr, 4)
    return res


def cmd_discover_mtbls(args: argparse.Namespace) -> None:
    """Scan candidate MetaboLights accessions for compact centroided .mzML files with QCs/dilutions."""
    candidates = [s.strip() for s in args.studies.split(",") if s.strip()]
    for sid in candidates:
        root_url = f"https://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/{sid}/"
        hits = _discover_mtbls_mzmls(root_url, depth=0, max_depth=2)
        names = [h[0] for h in hits]
        size_mb = _head_size_mb(hits[0][1]) if hits else None
        sz = f"{size_mb:5.1f}MB" if size_mb is not None else "    -  "
        n_qc = sum(1 for n in names if infer_injection_role(n)[0] == InjectionRole.POOLED_QC)
        n_dil = sum(1 for n in names if infer_injection_role(n)[0] == InjectionRole.DILUTION_QC)
        n_blk = sum(1 for n in names if infer_injection_role(n)[0] == InjectionRole.BLANK)
        print(
            f"{sid:10s} | mzML={len(names):4d} | ~{sz}/file | QC={n_qc:3d} | Dil={n_dil:3d} | Blank={n_blk:3d} "
            f"| sample={names[:3]}",
            flush=True,
        )


def cmd_synthetic(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    mzml_dir = work_dir / f"raw_synth_{args.analyzer}"
    out_dir = work_dir / f"out_synth_{args.analyzer}"
    if mzml_dir.exists():
        shutil.rmtree(mzml_dir)
    mzml_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Generating Orbitrap-scale ({args.intensity_scale}x) synthetic benchmark cohort ({args.analyzer})...",
        flush=True,
    )
    cohort = generate_synthetic_cohort(
        n_bio=args.n_bio,
        n_qc=args.n_qc,
        dilution_factors=(1.0, 0.5, 0.25, 0.125),
        n_blank=2,
        n_background_peaks=args.n_peaks,
        analyzer=args.analyzer,
        intensity_scale=args.intensity_scale,
        seed=args.seed,
    )
    for run in cohort.runs:
        write_mzml(run, mzml_dir / f"{run.run_id}.mzML", compress=True)

    ext, paths = extract_directory(
        mzml_dir,
        out_dir,
        study_id=f"synth_{args.analyzer}",
        max_workers=args.workers,
    )
    features = ext.result.features
    pred_mz = np.array([f.consensus_mz for f in features])
    pred_rt = np.array([f.apex_rt_sec for f in features])
    pred_areas = np.stack([f.sample_areas for f in features], axis=1)

    truth_mz = np.array([t.mz for t in cohort.truths])
    truth_rt = np.array([t.apex_rt_sec for t in cohort.truths])
    truth_areas = np.stack([t.true_areas for t in cohort.truths], axis=1)

    rec = evaluate_feature_recovery(
        truth_mz, truth_rt, truth_areas, pred_mz, pred_rt, pred_areas, mz_tol_ppm=15.0, rt_tol_sec=6.0
    )
    qc_idx = [i for i, r in enumerate(cohort.runs) if r.role == InjectionRole.POOLED_QC]
    dil_idx = [i for i, r in enumerate(cohort.runs) if r.role == InjectionRole.DILUTION_QC]
    dil_fac = np.array([cohort.runs[i].dilution_factor for i in dil_idx], dtype=np.float64)

    qc_rsd = compute_pooled_qc_rsd(pred_areas[qc_idx])
    dil_r2 = compute_dilution_linearity(pred_areas[dil_idx], dil_fac)
    dil_slope = compute_dilution_slope_accuracy(pred_areas[dil_idx], dil_fac)

    report: dict[str, object] = {
        "study_id": ext.result.study_id,
        "n_runs": len(cohort.runs),
        "n_truth": rec.n_truth,
        "chromafm": {
            "n_features": rec.n_extracted,
            "precision": round(rec.precision, 4),
            "recall": round(rec.recall, 4),
            "f1": round(rec.f1, 4),
            "median_area_corr": round(rec.median_area_corr, 4),
            "median_rel_area_error": round(rec.median_relative_area_error, 4),
            "pooled_qc_median_rsd": round(float(np.nanmedian(qc_rsd)), 4),
            "dilution_median_r2": round(float(np.nanmedian(dil_r2)), 4),
            "dilution_median_slope": round(float(np.nanmedian(dil_slope)), 4),
            "wall_sec": ext.timings_sec.get("wall_total", ext.timings_sec["total"]),
        },
        "timings_sec": ext.timings_sec,
    }
    if args.compare_asari:
        report["asari"] = _maybe_run_asari(
            mzml_dir,
            out_dir,
            polarity="positive",
            sample_ids=ext.result.sample_ids,
            sample_roles=ext.result.sample_roles,
            dilution_factors=[r.dilution_factor for r in cohort.runs],
            synthetic_cohort=cohort,
            workers=1,
        )
    if args.compare_masscube:
        report["masscube"] = _maybe_run_masscube(
            mzml_dir,
            out_dir,
            polarity="positive",
            sample_ids=ext.result.sample_ids,
            sample_roles=ext.result.sample_roles,
            dilution_factors=[r.dilution_factor for r in cohort.runs],
            synthetic_cohort=cohort,
        )

    report_path = out_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)

    if args.upload_s3:
        s3_dst = f"{args.s3_prefix.rstrip('/')}/benchmarks/synth_{args.analyzer}"
        _sync_s3(str(out_dir), s3_dst)
        print(f"Uploaded benchmark outputs to {s3_dst}", flush=True)


def cmd_run(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    study_id = args.study_id

    if args.input.startswith("s3://"):
        local_raw = work_dir / "raw" / study_id
        local_raw.mkdir(parents=True, exist_ok=True)
        _sync_s3(args.input, str(local_raw))
        mzml_dir = local_raw
    else:
        mzml_dir = Path(args.input)

    out_dir = work_dir / "results" / study_id
    ext, paths = extract_directory(
        mzml_dir,
        out_dir,
        study_id=study_id,
        min_dqs=args.min_dqs,
        max_workers=args.workers,
        force_role=InjectionRole.POOLED_QC if args.all_qc else None,
    )
    summary_data = json.loads(paths["summary"].read_text(encoding="utf-8"))
    if args.compare_asari:
        pol = args.polarity
        if pol == "auto":
            pol = "negative" if any("neg" in s.lower() for s in ext.result.sample_ids) else "positive"
        dil_factors = [infer_injection_role(sid)[1] for sid in ext.result.sample_ids]
        summary_data["asari"] = _maybe_run_asari(
            mzml_dir,
            out_dir,
            polarity=pol,
            sample_ids=ext.result.sample_ids,
            sample_roles=ext.result.sample_roles,
            dilution_factors=dil_factors,
            workers=1,
        )
        paths["summary"].write_text(json.dumps(summary_data, indent=2), encoding="utf-8")

    if args.compare_masscube:
        pol = args.polarity
        if pol == "auto":
            pol = "negative" if any("neg" in s.lower() for s in ext.result.sample_ids) else "positive"
        dil_factors = [infer_injection_role(sid)[1] for sid in ext.result.sample_ids]
        summary_data["masscube"] = _maybe_run_masscube(
            mzml_dir,
            out_dir,
            polarity=pol,
            sample_ids=ext.result.sample_ids,
            sample_roles=ext.result.sample_roles,
            dilution_factors=dil_factors,
        )
        paths["summary"].write_text(json.dumps(summary_data, indent=2), encoding="utf-8")

    print(json.dumps(summary_data, indent=2), flush=True)
    if args.upload_s3:
        s3_dst = f"{args.s3_prefix.rstrip('/')}/results/{study_id}"
        _sync_s3(str(out_dir), s3_dst)
        print(f"Uploaded extraction results & audit.html to {s3_dst}", flush=True)


def cmd_fetch_mtbls(args: argparse.Namespace) -> None:
    raw_dir = Path(args.work_dir) / "raw" / args.study_id
    files = _fetch_metabolights_mzmls(
        args.study_id,
        raw_dir,
        max_files=args.max_files,
        pattern_filter=args.filter,
        max_file_mb=args.max_file_mb,
        download_workers=args.download_workers,
    )
    print(f"Downloaded {len(files)} mzML files to {raw_dir}", flush=True)
    if args.upload_s3:
        s3_dst = f"{args.s3_prefix.rstrip('/')}/raw/{args.study_id}"
        _sync_s3(str(raw_dir), s3_dst)
        print(f"Synced raw mzMLs to {s3_dst}", flush=True)


def cmd_fetch_mt02(args: argparse.Namespace) -> None:
    raw_dir = Path(args.work_dir) / "raw" / "MT02"
    files = _fetch_mt02_dataset(raw_dir)
    print(f"Ready: {len(files)} MT02 Orbitrap HILIC+ mzML files in {raw_dir}", flush=True)
    if args.upload_s3:
        s3_dst = f"{args.s3_prefix.rstrip('/')}/raw/MT02"
        _sync_s3(str(raw_dir), s3_dst)
        print(f"Synced MT02 raw mzMLs to {s3_dst}", flush=True)


def main() -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--s3-prefix", default=DEFAULT_S3_PREFIX, help="Base S3 prefix for ChromaFM data.")
    common.add_argument("--work-dir", default="/tmp/chromafm_work", help="Local scratch directory.")

    parser = argparse.ArgumentParser(description="ChromaFM Phase 1 SageMaker & S3 Benchmark CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_syn = sub.add_parser("synthetic", parents=[common], help="Generate & benchmark a physics-based synthetic study.")
    p_syn.add_argument("--analyzer", choices=["orbitrap", "qtof"], default="orbitrap")
    p_syn.add_argument("--n-bio", type=int, default=12)
    p_syn.add_argument("--n-qc", type=int, default=6)
    p_syn.add_argument("--n-peaks", type=int, default=20)
    p_syn.add_argument("--intensity-scale", type=float, default=25.0, help="Scale intensities to Orbitrap range.")
    p_syn.add_argument("--workers", type=int, default=4)
    p_syn.add_argument("--seed", type=int, default=42)
    p_syn.add_argument("--compare-asari", action="store_true")
    p_syn.add_argument("--compare-masscube", action="store_true")
    p_syn.add_argument("--upload-s3", action="store_true")
    p_syn.set_defaults(func=cmd_synthetic)

    p_run = sub.add_parser("run", parents=[common], help="Run Phase 1 extraction on a local or s3:// mzML directory.")
    p_run.add_argument("--input", required=True, help="Local directory or s3:// URI containing mzML files.")
    p_run.add_argument("--study-id", required=True, help="Study identifier.")
    p_run.add_argument("--polarity", choices=["auto", "positive", "negative"], default="auto")
    p_run.add_argument("--min-dqs", type=float, default=0.20)
    p_run.add_argument("--workers", type=int, default=4)
    p_run.add_argument("--all-qc", action="store_true", help="Treat all runs as technical QC replicates (e.g. MT02).")
    p_run.add_argument("--compare-asari", action="store_true")
    p_run.add_argument("--compare-masscube", action="store_true")
    p_run.add_argument("--upload-s3", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_disc = sub.add_parser("discover-mtbls", parents=[common], help="Check MetaboLights studies for mzML + QC/dilution files.")
    p_disc.add_argument(
        "--studies",
        default="MTBLS558,MTBLS749,MTBLS1129,MTBLS1465,MTBLS315,MTBLS200,MTBLS404,MTBLS1033",
        help="Comma-separated MetaboLights accessions.",
    )
    p_disc.set_defaults(func=cmd_discover_mtbls)

    p_fetch = sub.add_parser("fetch-mtbls", parents=[common], help="Download public mzML study from MetaboLights HTTPS.")
    p_fetch.add_argument("--study-id", required=True, help="MetaboLights study accession (e.g. MTBLS1129).")
    p_fetch.add_argument("--max-files", type=int, default=16)
    p_fetch.add_argument("--filter", default=None, help="Optional filename substring filter (e.g. POS or HILIC).")
    p_fetch.add_argument("--max-file-mb", type=float, default=150.0, help="Guard against downloading huge profile files.")
    p_fetch.add_argument("--download-workers", type=int, default=4)
    p_fetch.add_argument("--upload-s3", action="store_true")
    p_fetch.set_defaults(func=cmd_fetch_mtbls)

    p_mt02 = sub.add_parser("fetch-mt02", parents=[common], help="Download Shuzhao Li Lab MT02 Orbitrap HILIC+ mzMLs.")
    p_mt02.add_argument("--upload-s3", action="store_true")
    p_mt02.set_defaults(func=cmd_fetch_mt02)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
