"""SageMaker & S3 Phase 1 benchmark runner for ChromaFM (synthetic + real public mzML studies)."""

from __future__ import annotations

import argparse
import html.parser
import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np

from chromafm.benchmarks.metrics import (
    compute_dilution_linearity,
    compute_dilution_slope_accuracy,
    compute_pooled_qc_rsd,
    evaluate_feature_recovery,
)
from chromafm.benchmarks.synthetic import generate_synthetic_cohort
from chromafm.corpus.schema import InjectionRole
from chromafm.extractor.io import write_mzml
from chromafm.extractor.pipeline import extract_directory

DEFAULT_S3_PREFIX = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm"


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


def _sync_s3(src: str, dst: str) -> None:
    _run_cmd(["aws", "s3", "sync", src, dst])


def _fetch_metabolights_mzmls(
    study_id: str,
    dest_dir: Path,
    max_files: int = 24,
    pattern_filter: str | None = None,
) -> list[Path]:
    """Download centroided .mzML / .mzML.gz files from EBI MetaboLights public HTTPS archive."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    base_urls = [
        f"https://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/{study_id}/FILES/",
        f"https://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/{study_id}/",
    ]
    found_urls: list[tuple[str, str]] = []
    for base in base_urls:
        try:
            with urllib.request.urlopen(base, timeout=30) as resp:
                body = resp.read().decode("utf-8", errors="ignore")
        except Exception:
            continue
        parser = _HrefParser()
        parser.feed(body)
        for href in parser.hrefs:
            low = href.lower()
            if low.endswith(".mzml") or low.endswith(".mzml.gz"):
                fname = Path(href).name
                if pattern_filter and pattern_filter.lower() not in fname.lower():
                    continue
                found_urls.append((fname, base + href))
        if found_urls:
            break

    if not found_urls:
        raise RuntimeError(
            f"No .mzML files found on MetaboLights HTTPS for {study_id}. "
            "Check the accession or pass a local/S3 directory with `run`."
        )

    # Prioritize QCs, blanks, and dilutions if present, then biological samples.
    def _priority(item: tuple[str, str]) -> tuple[int, str]:
        name_l = item[0].lower()
        if any(k in name_l for k in ("qc", "pool", "dil")):
            return (0, name_l)
        if any(k in name_l for k in ("blank", "blk")):
            return (1, name_l)
        return (2, name_l)

    found_urls.sort(key=_priority)
    selected = found_urls[:max_files]
    downloaded: list[Path] = []
    for i, (fname, url) in enumerate(selected, start=1):
        out_f = dest_dir / fname
        if out_f.exists() and out_f.stat().st_size > 0:
            print(f"[{i}/{len(selected)}] Cached: {fname}", flush=True)
            downloaded.append(out_f)
            continue
        print(f"[{i}/{len(selected)}] Downloading {fname} ...", flush=True)
        urllib.request.urlretrieve(url, out_f)
        downloaded.append(out_f)
    return downloaded


def _maybe_run_asari(input_dir: Path, out_dir: Path, polarity: str) -> dict[str, float | int | str]:
    """Run asari side-by-side if installed in the environment and record wall time."""
    if shutil.which("asari") is None:
        return {"status": "not_installed"}
    mode = "neg" if polarity == "negative" else "pos"
    asari_out = out_dir / "asari_baseline"
    if asari_out.exists():
        shutil.rmtree(asari_out)
    t0 = time.perf_counter()
    try:
        _run_cmd(["asari", "process", "-i", str(input_dir), "-o", str(asari_out), "--mode", mode])
        elapsed = round(time.perf_counter() - t0, 2)
        return {"status": "ok", "wall_sec": elapsed, "output_dir": str(asari_out)}
    except subprocess.CalledProcessError as exc:
        return {"status": f"failed (exit {exc.returncode})"}


def cmd_synthetic(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    mzml_dir = work_dir / "raw_mzml"
    out_dir = work_dir / "chromafm_out"
    mzml_dir.mkdir(parents=True, exist_ok=True)

    print("Generating realistic Orbitrap + HILIC synthetic benchmark cohort...", flush=True)
    cohort = generate_synthetic_cohort(
        n_bio=args.n_bio,
        n_qc=args.n_qc,
        dilution_factors=(1.0, 0.5, 0.25, 0.125),
        n_blank=2,
        n_background_peaks=args.n_peaks,
        analyzer=args.analyzer,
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

    report = {
        "study_id": ext.result.study_id,
        "n_runs": len(cohort.runs),
        "n_truth": rec.n_truth,
        "n_extracted": rec.n_extracted,
        "precision": round(rec.precision, 4),
        "recall": round(rec.recall, 4),
        "f1": round(rec.f1, 4),
        "median_area_corr": round(rec.median_area_corr, 4),
        "median_rel_area_error": round(rec.median_relative_area_error, 4),
        "pooled_qc_median_rsd": round(float(np.nanmedian(qc_rsd)), 4),
        "dilution_median_r2": round(float(np.nanmedian(dil_r2)), 4),
        "dilution_median_slope": round(float(np.nanmedian(dil_slope)), 4),
        "timings_sec": ext.timings_sec,
    }
    if args.compare_asari:
        report["asari"] = _maybe_run_asari(mzml_dir, out_dir, polarity="positive")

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
    )
    summary_data = json.loads(paths["summary"].read_text(encoding="utf-8"))
    if args.compare_asari:
        pol = "negative" if any("neg" in s.lower() for s in ext.result.sample_ids) else "positive"
        summary_data["asari"] = _maybe_run_asari(mzml_dir, out_dir, polarity=pol)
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
    )
    print(f"Downloaded {len(files)} mzML files to {raw_dir}", flush=True)
    if args.upload_s3:
        s3_dst = f"{args.s3_prefix.rstrip('/')}/raw/{args.study_id}"
        _sync_s3(str(raw_dir), s3_dst)
        print(f"Synced raw mzMLs to {s3_dst}", flush=True)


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
    p_syn.add_argument("--workers", type=int, default=4)
    p_syn.add_argument("--seed", type=int, default=42)
    p_syn.add_argument("--compare-asari", action="store_true")
    p_syn.add_argument("--upload-s3", action="store_true")
    p_syn.set_defaults(func=cmd_synthetic)

    p_run = sub.add_parser("run", parents=[common], help="Run Phase 1 extraction on a local or s3:// mzML directory.")
    p_run.add_argument("--input", required=True, help="Local directory or s3:// URI containing mzML files.")
    p_run.add_argument("--study-id", required=True, help="Study identifier.")
    p_run.add_argument("--min-dqs", type=float, default=0.20)
    p_run.add_argument("--workers", type=int, default=4)
    p_run.add_argument("--compare-asari", action="store_true")
    p_run.add_argument("--upload-s3", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_fetch = sub.add_parser("fetch-mtbls", parents=[common], help="Download public mzML study from MetaboLights HTTPS.")
    p_fetch.add_argument("--study-id", required=True, help="MetaboLights study accession (e.g. MTBLS1358).")
    p_fetch.add_argument("--max-files", type=int, default=24)
    p_fetch.add_argument("--filter", default=None, help="Optional filename substring filter (e.g. POS or HILIC).")
    p_fetch.add_argument("--upload-s3", action="store_true")
    p_fetch.set_defaults(func=cmd_fetch_mtbls)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
