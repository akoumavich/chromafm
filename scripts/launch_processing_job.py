"""Launch sharded AWS SageMaker Processing Jobs for Phase 0 -> Phase 1 corpus streaming.

Uses pure boto3 `create_processing_job` (compatible with SageMaker Python SDK v2, v3, or boto3-only).
"""

from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_S3_BASE = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm"


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    body = uri.removeprefix("s3://")
    bucket, _, key = body.partition("/")
    return bucket, key.rstrip("/")


def _resolve_execution_role(explicit_role: str | None) -> str:
    if explicit_role:
        return explicit_role
    # SageMaker SDK v3
    try:
        from sagemaker.core.helper.session_helper import get_execution_role  # type: ignore[import-not-found]

        return str(get_execution_role())
    except Exception:
        pass
    # SageMaker SDK v2
    try:
        import sagemaker  # type: ignore[import-not-found]

        return str(sagemaker.get_execution_role())
    except Exception:
        pass
    raise RuntimeError("Could not auto-detect SageMaker execution role. Pass --role-arn explicitly.")


def _resolve_image_uri(region: str, instance_type: str, explicit_uri: str | None) -> str:
    if explicit_uri:
        return explicit_uri

    retrieve_fn = None
    try:
        from sagemaker.core import image_uris as sm_image_uris  # type: ignore[import-not-found]

        retrieve_fn = sm_image_uris.retrieve
    except Exception:
        try:
            from sagemaker import image_uris as sm_image_uris  # type: ignore[import-not-found]

            retrieve_fn = sm_image_uris.retrieve
        except Exception:
            pass

    if retrieve_fn is not None:
        for version, py_ver in (
            ("2.6.0", "py312"),
            ("2.5.1", "py311"),
            ("2.4.0", "py311"),
            ("2.3.0", "py311"),
            ("2.2.0", "py310"),
        ):
            try:
                return str(
                    retrieve_fn(
                        framework="pytorch",
                        region=region,
                        version=version,
                        py_version=py_ver,
                        image_scope="training",
                        instance_type=instance_type,
                    )
                )
            except Exception:
                continue

    raise RuntimeError(
        f"Could not resolve a PyTorch >=py311 CPU DLC image URI for region={region}. Pass --image-uri explicitly."
    )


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
        default="ml.m5.4xlarge",
        help="CPU instance type (ml.m5.4xlarge = 16 vCPU / 64 GiB, ml.c5.4xlarge = 16 vCPU / 32 GiB).",
    )
    parser.add_argument("--num-shards", type=int, default=2, help="Total number of deterministic shards.")
    parser.add_argument("--start-shard", type=int, default=0, help="First shard index to submit (inclusive).")
    parser.add_argument("--end-shard", type=int, default=-1, help="Last shard index to submit (exclusive; -1 = num-shards).")
    parser.add_argument("--volume-size-gb", type=int, default=100, help="Ephemeral EBS volume size per job.")
    parser.add_argument("--max-runtime-sec", type=int, default=14400, help="Max runtime per shard (default 4h).")
    parser.add_argument("--max-units", type=int, default=0, help="Optional cap on study-assays per shard (0=all).")
    parser.add_argument("--max-runs-per-unit", type=int, default=0, help="Optional cap on runs per assay (0=all).")
    parser.add_argument("--unit-filter", default="", help="Optional substring filter on unit_id (e.g. MSV or MTBLS).")
    parser.add_argument("--max-file-mb", type=float, default=150.0)
    parser.add_argument("--workers", type=int, default=0, help="Extract workers per job (0=auto, capped at 12).")
    parser.add_argument("--download-workers", type=int, default=8, help="Concurrent HTTP download threads per shard.")
    parser.add_argument("--skip-profile", action="store_true")
    parser.add_argument("--repo-url", default="https://github.com/akoumavich/chromafm.git")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--role-arn", default=None, help="Optional IAM Execution Role ARN (auto-detected if omitted).")
    parser.add_argument("--image-uri", default=None, help="Optional custom ECR image URI (default: AWS PyTorch CPU DLC).")
    parser.add_argument("--wait", action="store_true", help="Poll until jobs finish (default: async launch).")
    parser.add_argument("--dry-run", action="store_true", help="Print job specs without submitting to AWS.")
    args = parser.parse_args()

    entrypoint = Path(__file__).resolve().parent / "processing_entrypoint.py"
    if not entrypoint.exists():
        raise FileNotFoundError(f"Entrypoint not found: {entrypoint}")

    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    end_shard = args.num_shards if args.end_shard < 0 else min(args.end_shard, args.num_shards)
    shard_range = range(max(0, args.start_shard), end_shard)

    if args.dry_run:
        for shard in shard_range:
            job_name = f"chromafm-p0-s{shard}of{args.num_shards}-{ts}"
            print(
                f"[DRY-RUN] {job_name} | {args.instance_type} | catalog={args.runs_catalog} "
                f"-> {args.s3_corpus_prefix} (max_file_mb={args.max_file_mb}, skip_profile={args.skip_profile})"
            )
        return

    import boto3  # type: ignore[import-not-found]

    session = boto3.Session()
    region = session.region_name or "eu-central-2"
    role = _resolve_execution_role(args.role_arn)
    image_uri = _resolve_image_uri(region, args.instance_type, args.image_uri)

    # Upload processing_entrypoint.py once to S3 so all shards mount it at /opt/ml/processing/input/code/
    bucket, corpus_key = _parse_s3_uri(args.s3_corpus_prefix)
    base_prefix = corpus_key.rsplit("/", 1)[0] if "/" in corpus_key else corpus_key
    code_key = f"{base_prefix}/processing_code/{ts}/processing_entrypoint.py"
    code_s3_uri = f"s3://{bucket}/{code_key}"
    session.client("s3").upload_file(str(entrypoint), bucket, code_key)
    print(f"Uploaded entrypoint -> {code_s3_uri}", flush=True)
    print(f"Container image     -> {image_uri}", flush=True)
    print(f"Execution role      -> {role}", flush=True)

    sm_client = session.client("sagemaker", region_name=region)
    submitted_jobs: list[str] = []

    for shard in shard_range:
        job_name = f"chromafm-p0-s{shard}of{args.num_shards}-{ts}"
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
            "--download-workers",
            str(args.download_workers),
            "--repo-url",
            args.repo_url,
            "--branch",
            args.branch,
        ]
        if args.unit_filter:
            job_args.extend(["--unit-filter", args.unit_filter])
        if args.skip_profile:
            job_args.append("--skip-profile")

        print(f"Launching SageMaker Processing Job: {job_name} on {args.instance_type} ({region}) ...", flush=True)
        sm_client.create_processing_job(
            ProcessingJobName=job_name,
            RoleArn=role,
            AppSpecification={
                "ImageUri": image_uri,
                "ContainerEntrypoint": ["python3", "/opt/ml/processing/input/code/processing_entrypoint.py"],
                "ContainerArguments": job_args,
            },
            ProcessingInputs=[
                {
                    "InputName": "code",
                    "S3Input": {
                        "S3Uri": code_s3_uri,
                        "LocalPath": "/opt/ml/processing/input/code",
                        "S3DataType": "S3Prefix",
                        "S3InputMode": "File",
                        "S3DataDistributionType": "FullyReplicated",
                    },
                }
            ],
            ProcessingResources={
                "ClusterConfig": {
                    "InstanceCount": 1,
                    "InstanceType": args.instance_type,
                    "VolumeSizeInGB": args.volume_size_gb,
                }
            },
            StoppingCondition={"MaxRuntimeInSeconds": args.max_runtime_sec},
        )
        submitted_jobs.append(job_name)
        print(f"  Submitted: {job_name}", flush=True)

    if args.wait and submitted_jobs:
        print("Waiting for Processing Jobs to finish ...", flush=True)
        pending = set(submitted_jobs)
        while pending:
            time.sleep(30)
            for jn in list(pending):
                desc = sm_client.describe_processing_job(ProcessingJobName=jn)
                st = desc["ProcessingJobStatus"]
                print(f"  [{jn}] status={st}", flush=True)
                if st in ("Completed", "Failed", "Stopped"):
                    if st != "Completed":
                        print(f"    FailureReason: {desc.get('FailureReason')}", flush=True)
                    pending.discard(jn)


if __name__ == "__main__":
    main()
