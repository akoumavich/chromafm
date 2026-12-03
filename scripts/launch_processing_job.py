"""Launch sharded AWS SageMaker Processing Jobs for Phase 0 -> Phase 1 corpus streaming."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_S3_BASE = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch sharded SageMaker Processing Jobs to extract LC-HRMS studies to S3."
    )
    parser.add_argument(
        "--runs-catalog",
        default=f"{DEFAULT_S3_BASE}/catalog/runs.parquet",
        help="S3 URI of harvested runs.parquet catalog.",
    )
    parser.add_argument(
        "--s3-corpus-prefix",
        default=f"{DEFAULT_S3_BASE}/corpus",
        help="Destination S3 prefix for extracted study shards.",
    )
    parser.add_argument(
        "--instance-type",
        default="ml.c6i.4xlarge",
        help="CPU instance type (ml.c6i.4xlarge = 16 vCPU, ml.c6i.8xlarge = 32 vCPU).",
    )
    parser.add_argument("--num-shards", type=int, default=2, help="Number of parallel Processing Jobs to launch.")
    parser.add_argument("--volume-size-gb", type=int, default=60, help="Ephemeral EBS volume size per job.")
    parser.add_argument("--max-runtime-sec", type=int, default=14400, help="Max runtime per shard (default 4h).")
    parser.add_argument("--max-units", type=int, default=0, help="Optional cap on study-assays per shard (0=all).")
    parser.add_argument("--max-runs-per-unit", type=int, default=0, help="Optional cap on runs per assay (0=all).")
    parser.add_argument("--max-file-mb", type=float, default=150.0)
    parser.add_argument("--workers", type=int, default=0, help="Extract workers per job (0=auto, capped at 8).")
    parser.add_argument("--skip-profile", action="store_true")
    parser.add_argument("--repo-url", default="https://github.com/akoumavich/chromafm.git")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--image-uri", default=None, help="Optional custom ECR image URI (default: SageMaker PyTorch py311 CPU).")
    parser.add_argument("--wait", action="store_true", help="Block until jobs finish (default: async launch).")
    parser.add_argument("--dry-run", action="store_true", help="Print job specs without submitting to AWS.")
    args = parser.parse_args()

    entrypoint = Path(__file__).resolve().parent / "processing_entrypoint.py"
    if not entrypoint.exists():
        raise FileNotFoundError(f"Entrypoint not found: {entrypoint}")

    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")

    if args.dry_run:
        for shard in range(args.num_shards):
            job_name = f"chromafm-p0-s{shard}of{args.num_shards}-{ts}"
            print(
                f"[DRY-RUN] {job_name} | {args.instance_type} | catalog={args.runs_catalog} "
                f"-> {args.s3_corpus_prefix} (max_file_mb={args.max_file_mb}, skip_profile={args.skip_profile})"
            )
        return

    import boto3  # type: ignore[import-not-found]
    import sagemaker  # type: ignore[import-not-found]
    from sagemaker.processing import ScriptProcessor  # type: ignore[import-not-found]

    role = sagemaker.get_execution_role()
    region = boto3.Session().region_name or "eu-central-2"
    image_uri = args.image_uri or sagemaker.image_uris.retrieve(
        framework="pytorch",
        region=region,
        version="2.4.0",
        py_version="py311",
        image_scope="training",
        instance_type=args.instance_type,
    )

    for shard in range(args.num_shards):
        job_name = f"chromafm-p0-s{shard}of{args.num_shards}-{ts}"
        processor = ScriptProcessor(
            role=role,
            image_uri=image_uri,
            command=["python3"],
            instance_count=1,
            instance_type=args.instance_type,
            volume_size_in_gb=args.volume_size_gb,
            max_runtime_in_seconds=args.max_runtime_sec,
            base_job_name="chromafm-corpus",
        )
        job_args = [
            "--runs-catalog",
            args.runs_catalog,
            "--s3-corpus-prefix",
            args.s3_corpus_prefix,
            "--shard-index",
            str(shard),
            "--num-shards",
            str(args.num_shards),
            "--max-units",
            str(args.max_units),
            "--max-runs-per-unit",
            str(args.max_runs_per_unit),
            "--max-file-mb",
            str(args.max_file_mb),
            "--workers",
            str(args.workers),
            "--repo-url",
            args.repo_url,
            "--branch",
            args.branch,
        ]
        if args.skip_profile:
            job_args.append("--skip-profile")

        print(f"Launching SageMaker Processing Job: {job_name} on {args.instance_type} ({region}) ...", flush=True)
        processor.run(
            code=str(entrypoint),
            arguments=job_args,
            job_name=job_name,
            wait=args.wait,
            logs=args.wait,
        )
        print(f"  Submitted: {job_name}", flush=True)


if __name__ == "__main__":
    main()
