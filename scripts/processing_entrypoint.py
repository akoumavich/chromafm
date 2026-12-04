"""SageMaker Processing Job container entrypoint for streaming Phase 0 -> Phase 1 corpus extraction."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys


def _ensure_chromafm_installed(repo_url: str, branch: str) -> None:
    """Install chromafm[perf,aws] inside the stock SageMaker PyTorch/Python processing container."""
    try:
        import numba  # noqa: F401

        import chromafm  # noqa: F401
        return
    except ImportError:
        pass

    print(f"Installing chromafm from {repo_url}@{branch} ...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            f"git+{repo_url}@{branch}",
            "numba>=0.60",
            "boto3>=1.34",
            "polars>=1.0",
            "pyarrow>=16.0",
            "plotly>=5.22",
            "lxml>=5.2",
            "typer>=0.12",
            "rich>=13.7",
        ],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="ChromaFM SageMaker Processing Job worker")
    parser.add_argument("--runs-catalog", required=True, help="s3://.../catalog/runs.parquet URI")
    parser.add_argument("--s3-corpus-prefix", required=True, help="s3://.../corpus destination prefix")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-units", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--max-runs-per-unit", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--unit-filter", default="", help="Optional substring filter on unit_id")
    parser.add_argument("--max-file-mb", type=float, default=150.0)
    parser.add_argument("--skip-profile", action="store_true")
    parser.add_argument("--workers", type=int, default=0, help="0 = auto (capped at 12 on 16-vCPU/64GiB nodes)")
    parser.add_argument("--download-workers", type=int, default=8)
    parser.add_argument("--repo-url", default="https://github.com/akoumavich/chromafm.git")
    parser.add_argument("--branch", default="main")
    args = parser.parse_args()

    _ensure_chromafm_installed(args.repo_url, args.branch)

    from pathlib import Path

    from chromafm.corpus.worker import process_catalog_shard

    n_cpus = max(1, os.cpu_count() or 4)
    total_ram_gb = 64.0
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_sz > 0:
            total_ram_gb = (pages * page_sz) / (1024.0**3)
    except (AttributeError, ValueError, OSError):
        pass
    # Keep ~7.5 GiB RAM budget per forked Phase 1 worker so 32-64 GiB containers never hit cgroup OOM.
    ram_capped_workers = max(2, int(total_ram_gb // 7.5))
    n_workers = args.workers if args.workers > 0 else min(n_cpus, ram_capped_workers, 12)
    work_dir = "/opt/ml/processing/work" if Path("/opt/ml/processing").exists() else "/tmp/chromafm_proc"
    print(
        f"[entrypoint] shard={args.shard_index}/{args.num_shards} "
        f"cpus={n_cpus} ram_gb={total_ram_gb:.1f} workers={n_workers} work_dir={work_dir}",
        flush=True,
    )
    process_catalog_shard(
        runs_catalog_path=args.runs_catalog,
        s3_corpus_prefix=args.s3_corpus_prefix,
        work_dir=work_dir,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        max_units=args.max_units if args.max_units > 0 else None,
        max_runs_per_unit=args.max_runs_per_unit if args.max_runs_per_unit > 0 else None,
        unit_filter=args.unit_filter or None,
        max_file_mb=args.max_file_mb,
        allow_profile=not args.skip_profile,
        workers=n_workers,
        download_workers=args.download_workers,
        skip_existing=True,
    )


if __name__ == "__main__":
    main()
