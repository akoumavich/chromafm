"""Launch an on-demand multi-GPU AWS SageMaker Training Job (e.g. ml.g6.48xlarge = 8x L4 GPUs) for ChromaFM.

Uses pure boto3 `create_training_job` (compatible with SageMaker Python SDK v2, v3, or boto3-only).
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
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
    try:
        from sagemaker.core.helper.session_helper import get_execution_role  # type: ignore[import-not-found]

        return str(get_execution_role())
    except Exception:
        pass
    try:
        import sagemaker  # type: ignore[import-not-found]

        return str(sagemaker.get_execution_role())
    except Exception:
        pass
    raise RuntimeError("Could not auto-detect SageMaker execution role. Pass --role-arn explicitly.")


def _resolve_gpu_image_uri(region: str, instance_type: str, explicit_uri: str | None) -> str:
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
        f"Could not resolve a PyTorch GPU DLC image URI for region={region}, instance={instance_type}. "
        "Pass --image-uri explicitly."
    )


def _package_entrypoint_tar_gz(entrypoint_path: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(str(entrypoint_path), arcname=entrypoint_path.name)
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit a multi-GPU DDP ChromaFM Phase 2 Training Job to AWS SageMaker (on-demand)."
    )
    parser.add_argument("--corpus", default=f"{DEFAULT_S3_BASE}/corpus", help="S3 URI of extracted corpus.")
    parser.add_argument(
        "--run-name",
        default="small_v22_8xl4_ddp",
        help="Human-readable run name used for job name & S3 checkpoint folder.",
    )
    parser.add_argument(
        "--s3-checkpoint-prefix",
        default=None,
        help="Optional explicit S3 checkpoint prefix (defaults to s3://.../checkpoints/<run-name>-<ts>).",
    )
    parser.add_argument(
        "--instance-type",
        default="ml.g6.48xlarge",
        help="On-demand GPU instance (ml.g6.48xlarge = 8x L4, 192 vCPU, 768 GiB; ml.g6.12xlarge = 4x L4).",
    )
    parser.add_argument("--volume-size-gb", type=int, default=200, help="EBS volume size in GB for token cache.")
    parser.add_argument("--max-runtime-sec", type=int, default=43200, help="Max runtime in seconds (default 12h).")
    parser.add_argument("--preset", default="small", choices=["tiny", "small", "base", "large"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--studies-per-batch", type=int, default=4)
    parser.add_argument("--samples-per-study", type=int, default=8)
    parser.add_argument(
        "--batches-per-epoch",
        type=int,
        default=120,
        help="Micro-batches per GPU per epoch (with 8 GPUs x 32 = 256 runs/micro-step -> 30,720 runs/epoch!).",
    )
    parser.add_argument("--grad-accum-steps", type=int, default=2, help="Gradient accumulation steps per optimizer update.")
    parser.add_argument("--max-tokens", type=int, default=1022)
    parser.add_argument("--min-dqs", type=float, default=0.35)
    parser.add_argument("--lr", type=float, default=6e-4, help="Peak LR (sqrt-scaled for 8-GPU DDP large batch).")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--grl-max", type=float, default=0.15)
    parser.add_argument("--n-pool-queries", type=int, default=8)
    parser.add_argument("--l7-every", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers per GPU rank.")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile inside DDP (off by default for safety).")
    parser.add_argument("--no-final-eval", action="store_true", help="Skip final eval_phase2.py at end of training.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repo-url", default="https://github.com/akoumavich/chromafm.git")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--role-arn", default=None)
    parser.add_argument("--image-uri", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Print job specification without submitting.")
    args = parser.parse_args()

    entrypoint = Path(__file__).resolve().parent / "training_entrypoint.py"
    if not entrypoint.exists():
        raise FileNotFoundError(f"Entrypoint not found: {entrypoint}")

    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    safe_name = "".join(c if (c.isalnum() or c == "-") else "-" for c in args.run_name.lower())[:28].strip("-")
    job_name = f"chromafm-{safe_name}-{ts}"[:63]
    ckpt_prefix = args.s3_checkpoint_prefix or f"{DEFAULT_S3_BASE}/checkpoints/{args.run_name}_{ts}"

    if args.dry_run:
        print(
            f"[DRY-RUN] job={job_name} | instance={args.instance_type} (on-demand) | "
            f"preset={args.preset} | epochs={args.epochs} | batches/gpu/ep={args.batches_per_epoch} | "
            f"grad_accum={args.grad_accum_steps} | lr={args.lr} | ckpt->{ckpt_prefix}"
        )
        return

    import boto3  # type: ignore[import-not-found]

    session = boto3.Session()
    region = session.region_name or "eu-central-2"
    role = _resolve_execution_role(args.role_arn)
    image_uri = _resolve_gpu_image_uri(region, args.instance_type, args.image_uri)

    bucket, corpus_key = _parse_s3_uri(args.corpus)
    base_prefix = corpus_key.rsplit("/", 1)[0] if "/" in corpus_key else corpus_key
    code_key = f"{base_prefix}/training_code/{job_name}/sourcedir.tar.gz"
    code_s3_uri = f"s3://{bucket}/{code_key}"
    output_s3_uri = f"s3://{bucket}/{base_prefix}/training_outputs"

    tar_bytes = _package_entrypoint_tar_gz(entrypoint)
    session.client("s3").put_object(Bucket=bucket, Key=code_key, Body=tar_bytes)

    hyperparams = {
        "sagemaker_program": json.dumps(entrypoint.name),
        "sagemaker_submit_directory": json.dumps(code_s3_uri),
        "sagemaker_region": json.dumps(region),
        "repo-url": args.repo_url,
        "branch": args.branch,
        "corpus": args.corpus,
        "s3-checkpoint-prefix": ckpt_prefix,
        "preset": args.preset,
        "epochs": str(args.epochs),
        "studies-per-batch": str(args.studies_per_batch),
        "samples-per-study": str(args.samples_per_study),
        "batches-per-epoch": str(args.batches_per_epoch),
        "grad-accum-steps": str(args.grad_accum_steps),
        "max-tokens": str(args.max_tokens),
        "min-dqs": str(args.min_dqs),
        "lr": str(args.lr),
        "weight-decay": str(args.weight_decay),
        "grl-max": str(args.grl_max),
        "n-pool-queries": str(args.n_pool_queries),
        "l7-every": str(args.l7_every),
        "eval-every": str(args.eval_every),
        "num-workers": str(args.num_workers),
        "compile-flag": "1" if args.compile else "0",
        "run-final-eval-flag": "0" if args.no_final_eval else "1",
        "seed": str(args.seed),
    }

    print(f"Launching SageMaker Training Job: {job_name}", flush=True)
    print(f"  Instance (on-demand): {args.instance_type} ({args.volume_size_gb} GB EBS, max {args.max_runtime_sec}s)", flush=True)
    print(f"  Container image     : {image_uri}", flush=True)
    print(f"  Code bundle         : {code_s3_uri}", flush=True)
    print(f"  S3 checkpoints      : {ckpt_prefix}/", flush=True)

    sm_client = session.client("sagemaker", region_name=region)
    sm_client.create_training_job(
        TrainingJobName=job_name,
        AlgorithmSpecification={
            "TrainingImage": image_uri,
            "TrainingInputMode": "File",
        },
        RoleArn=role,
        OutputDataConfig={"S3OutputPath": output_s3_uri},
        ResourceConfig={
            "InstanceType": args.instance_type,
            "InstanceCount": 1,
            "VolumeSizeInGB": args.volume_size_gb,
        },
        StoppingCondition={"MaxRuntimeInSeconds": args.max_runtime_sec},
        HyperParameters=hyperparams,
        EnableManagedSpotTraining=False,
    )
    print(f"Submitted Training Job: {job_name}", flush=True)
    print(
        f"Check status anytime:\n  aws --no-cli-pager sagemaker describe-training-job "
        f"--training-job-name {job_name} --query \"{{Status:TrainingJobStatus,Secondary:SecondaryStatus,Reason:FailureReason}}\" --output table",
        flush=True,
    )


if __name__ == "__main__":
    main()
