"""Bioinformatician 1-command Phase 1 Extraction & MZmine/MassGAT Interactive HTML Visual Audit.

Runs ChromaFM-Peak + Cohort-MassGAT (or classic physics consensus if no checkpoints are passed)
on either a local `.mzML` directory OR an S3 Parquet cohort unit from the enriched manifest,
exporting `features.parquet`, `features_mzmine.csv`, `eic_patches.npz`, `paired_ms2.parquet`,
and a standalone interactive `audit.html` workbench (clickable feature table + multi-sample
aligned EIC overlays + MassGAT Fig. 3-style neutral-mass pseudo-spectrum inspector).

Examples:
  # 1. Audit an unseen S3 Parquet cohort unit directly:
  PYTHONPATH=src python scripts/audit_cohort_peak_gat.py \
    --unit-id MSV000096036__Serum_rp_c18_pos \
    --peak-model /tmp/chromafm_peak_ft_ssl_mixed/peak_ft_best.pt \
    --gat-model /tmp/chromafm_cohort_gat_v2/cohort_gat_best.pt \
    --output-dir /tmp/chromafm_audit_MSV000096036

  # 2. Audit any local folder of .mzML/.mzXML files:
  PYTHONPATH=src python scripts/audit_cohort_peak_gat.py \
    --input-dir /path/to/mzml_study \
    --peak-model s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/checkpoints/peak_ft_ssl_mixed/peak_ft_best.pt \
    --gat-model s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/checkpoints/cohort_gat_v2/cohort_gat_best.pt \
    --output-dir /tmp/chromafm_audit_local
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path

import boto3
import pandas as pd
import pyarrow.parquet as pq

from chromafm.corpus.schema import InjectionRole
from chromafm.corpus.worker import _parse_s3_uri
from chromafm.extractor.diagnostics import export_feature_outputs, export_html_audit
from chromafm.extractor.io import MS1Run, read_parquet_run
from chromafm.extractor.pipeline import extract_directory, extract_study

DEFAULT_MANIFEST = (
    "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/"
    "datasets-construction/enriched_manifest_v01_v02.parquet"
)


def _read_parquet_uri(uri: str) -> pd.DataFrame:
    if uri.startswith("s3://"):
        bkt, key = _parse_s3_uri(uri)
        body = boto3.client("s3").get_object(Bucket=bkt, Key=key)["Body"].read()
        return pq.ParquetFile(io.BytesIO(body)).read().to_pandas()
    return pd.read_parquet(uri)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ChromaFM Phase 1 & generate MZmine/MassGAT interactive audit.html.")
    parser.add_argument("--input-dir", default=None, help="Local directory of .mzML/.mzXML files.")
    parser.add_argument("--unit-id", default=None, help="S3 Parquet unit_id from enriched manifest.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--max-bio-runs", type=int, default=16)
    parser.add_argument("--max-qc-runs", type=int, default=8)
    parser.add_argument("--peak-model", default=None, help="ChromaFM-Peak checkpoint (.pt local or s3://).")
    parser.add_argument("--gat-model", default=None, help="Cohort-MassGAT checkpoint (.pt local or s3://).")
    parser.add_argument("--gat-node-thresh", type=float, default=0.35)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.input_dir:
        ext, paths = extract_directory(
            args.input_dir,
            out_dir,
            max_workers=args.workers,
            write_csv=True,
            write_html=True,
            peak_model_path=args.peak_model,
            gat_model_path=args.gat_model,
            peak_device=args.device,
            gat_node_thresh=args.gat_node_thresh,
        )
        print(
            json.dumps(
                {
                    "study_id": ext.result.study_id,
                    "n_runs": len(ext.result.sample_ids),
                    "n_features": len(ext.result.features),
                    "n_groups": len(ext.groups),
                    "n_paired_ms2": len(ext.paired_ms2),
                    "timings_sec": ext.timings_sec,
                    "audit_html": str(paths.get("audit_html", "")),
                },
                indent=2,
            ),
            flush=True,
        )
        return

    if not args.unit_id:
        raise SystemExit("Provide either --input-dir (local mzML folder) or --unit-id (S3 Parquet unit).")

    df = _read_parquet_uri(args.manifest)
    udf = df[df["unit_id"] == args.unit_id]
    if udf.empty:
        raise SystemExit(f"unit_id not found in manifest: {args.unit_id}")

    role_col = "sample_role" if "sample_role" in udf.columns else "role"
    roles_s = udf[role_col].astype(str).str.lower() if role_col in udf.columns else pd.Series(["biological"] * len(udf))
    qc_df = udf[roles_s == "pooled_qc"].head(args.max_qc_runs)
    bio_df = udf[roles_s != "pooled_qc"].head(args.max_bio_runs)
    take_df = pd.concat([bio_df, qc_df], ignore_index=True)

    s3 = boto3.client("s3")
    tasks = [
        (
            str(r.parquet_uri),
            str(getattr(r, "run_id", getattr(r, "robust_key", f"r{j}"))),
            str(getattr(r, role_col, "biological") or "biological").lower(),
            j < 8,
        )
        for j, r in enumerate(take_df.itertuples(index=False))
    ]

    def _fetch(item: tuple[str, str, str, bool]) -> MS1Run | None:
        uri, rid, rs, get_ms2 = item
        try:
            bkt, key = _parse_s3_uri(uri)
            body = s3.get_object(Bucket=bkt, Key=key)["Body"].read()
            r_enum = InjectionRole.POOLED_QC if rs == "pooled_qc" else InjectionRole.BIOLOGICAL
            return read_parquet_run(io.BytesIO(body), run_id=rid, load_ms2=get_ms2, role=r_enum)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        runs = [r for r in pool.map(_fetch, tasks) if r is not None and r.n_scans >= 12]
    if len(runs) < 2:
        raise SystemExit(f"Too few valid runs loaded for {args.unit_id}")

    ext = extract_study(
        runs,
        study_id=args.unit_id,
        max_workers=args.workers,
        keep_audit_overlays=True,
        max_overlay_features=80,
        release_raw_arrays=True,
        peak_model_path=args.peak_model,
        gat_model_path=args.gat_model,
        peak_device=args.device,
        gat_node_thresh=args.gat_node_thresh,
    )
    paths = export_feature_outputs(
        ext.result,
        out_dir,
        groups=ext.groups,
        paired_ms2_ids=set(ext.paired_ms2.keys()),
        paired_ms2=ext.paired_ms2,
        timings_sec=ext.timings_sec,
        write_csv=True,
    )
    html_path = export_html_audit(
        ext.result,
        out_dir / "audit.html",
        max_features=36,
        warps=ext.warps,
        raw_eic_overlays=ext.audit_overlays,
        groups=ext.groups,
        paired_ms2_ids=set(ext.paired_ms2.keys()),
    )
    paths["audit_html"] = html_path
    print(
        json.dumps(
            {
                "unit_id": args.unit_id,
                "n_runs": len(runs),
                "n_features": len(ext.result.features),
                "n_groups": len(ext.groups),
                "n_paired_ms2": len(ext.paired_ms2),
                "timings_sec": ext.timings_sec,
                "audit_html": str(html_path),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
