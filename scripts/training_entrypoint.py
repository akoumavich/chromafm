"""AWS SageMaker Training Job container entrypoint launching multi-GPU PyTorch DDP for ChromaFM."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def _bootstrap_repo(repo_url: str, branch: str, repo_dir: Path) -> None:
    if not repo_dir.exists():
        print(f"[entrypoint] Cloning {repo_url}@{branch} -> {repo_dir} ...", flush=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", branch, repo_url, str(repo_dir)],
            check=True,
        )
    print("[entrypoint] Installing chromafm and runtime dependencies ...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--no-cache-dir",
            "boto3>=1.34",
            "pyarrow>=16.0",
            "scikit-learn>=1.4",
            "scipy>=1.11",
            "matplotlib>=3.8",
            "lxml>=5.2",
            "numba>=0.60",
            "pydantic>=2.7",
        ],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(repo_dir)],
        check=True,
    )


def _str2bool(v: str) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes", "y"}


def main() -> None:
    parser = argparse.ArgumentParser(description="ChromaFM SageMaker multi-GPU DDP training entrypoint.")
    parser.add_argument("--repo-url", default="https://github.com/akoumavich/chromafm.git")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--s3-checkpoint-prefix", required=True)
    parser.add_argument("--preset", default="small")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--studies-per-batch", type=int, default=4)
    parser.add_argument("--samples-per-study", type=int, default=8)
    parser.add_argument("--batches-per-epoch", type=int, default=120)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=1022)
    parser.add_argument("--min-dqs", type=float, default=0.35)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--grl-max", type=float, default=0.15)
    parser.add_argument("--n-pool-queries", type=int, default=8)
    parser.add_argument("--l7-every", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--compile-flag", default="0")
    parser.add_argument("--run-final-eval-flag", default="1")
    parser.add_argument("--seed", type=int, default=42)
    # Ignore any extra SageMaker-injected hyperparameters cleanly
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[entrypoint] Ignoring extra SageMaker args: {unknown}", flush=True)

    work_root = Path("/opt/ml/input/chromafm_work") if Path("/opt/ml/input").exists() else Path("/tmp/chromafm_work")
    work_root.mkdir(parents=True, exist_ok=True)
    repo_dir = work_root / "repo"
    cache_dir = work_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir = Path(os.environ.get("SM_MODEL_DIR", str(work_root / "model")))
    output_dir.mkdir(parents=True, exist_ok=True)

    _bootstrap_repo(args.repo_url, args.branch, repo_dir)

    import torch

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"[entrypoint] Launching ChromaFM DDP | n_gpus={n_gpus} ({gpu_name}) | "
        f"preset={args.preset} | epochs={args.epochs} | grad_accum={args.grad_accum_steps} | "
        f"cache_dir={cache_dir} | output_dir={output_dir}",
        flush=True,
    )

    train_script = repo_dir / "scripts" / "train_phase2.py"
    train_args = [
        "--corpus",
        args.corpus,
        "--cache-dir",
        str(cache_dir),
        "--output-dir",
        str(output_dir),
        "--s3-checkpoint-prefix",
        args.s3_checkpoint_prefix,
        "--preset",
        args.preset,
        "--epochs",
        str(args.epochs),
        "--studies-per-batch",
        str(args.studies_per_batch),
        "--samples-per-study",
        str(args.samples_per_study),
        "--batches-per-epoch",
        str(args.batches_per_epoch),
        "--grad-accum-steps",
        str(args.grad_accum_steps),
        "--max-tokens",
        str(args.max_tokens),
        "--min-dqs",
        str(args.min_dqs),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--grl-max",
        str(args.grl_max),
        "--n-pool-queries",
        str(args.n_pool_queries),
        "--l7-every",
        str(args.l7_every),
        "--eval-every",
        str(args.eval_every),
        "--num-workers",
        str(args.num_workers),
        "--seed",
        str(args.seed),
    ]
    if _str2bool(args.compile_flag):
        train_args.append("--compile")
    if _str2bool(args.run_final_eval_flag):
        train_args.append("--run-final-eval")

    if n_gpus > 1:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={n_gpus}",
            str(train_script),
            *train_args,
        ]
    else:
        cmd = [sys.executable, str(train_script), *train_args]

    env = os.environ.copy()
    env.setdefault("NCCL_DEBUG", "WARN")
    env.setdefault("OMP_NUM_THREADS", "4")
    print(f"[entrypoint] Executing: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
