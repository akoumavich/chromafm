#!/usr/bin/env bash
# Idempotent SageMaker Studio Space bootstrap & status check for ChromaFM.
# Run after every Space restart:
#   bash scripts/sagemaker_bootstrap.sh

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
S3_BASE="s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm"
S3_CORPUS="${S3_BASE}/corpus"
DREAMS_PY="${HOME}/user-default-efs/envs/dreams/bin/python"

cd "${REPO_DIR}"
echo "=== [1/5] Syncing repo (${REPO_DIR}) ==="
git pull --ff-only origin main || echo "[warn] git pull skipped (local edits or offline)"

echo ""
echo "=== [2/5] Verifying Python environment & GPU ==="
python - <<'PY'
import importlib, subprocess, sys
pkg_map = {
    "numpy": "numpy",
    "pandas": "pandas",
    "pyarrow": "pyarrow",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
    "numba": "numba",
    "lxml": "lxml",
    "boto3": "boto3",
    "pytest": "pytest",
}
missing = []
for mod, pip_name in pkg_map.items():
    try:
        importlib.import_module(mod)
    except ImportError:
        missing.append(pip_name)
if missing:
    print(f"Installing missing packages after Space restart: {missing}", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
import torch
print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | CUDA={torch.cuda.is_available()} | "
      f"GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'} | "
      f"bf16={torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False}")
PY
python -c "import chromafm" 2>/dev/null || pip install -q --no-deps -e .

if [[ -x "${DREAMS_PY}" ]]; then
  echo "EFS DreaMS env: OK (${DREAMS_PY})"
else
  echo "EFS DreaMS env: not found at ${DREAMS_PY}"
fi

echo ""
echo "=== [3/5] Verifying AWS credentials ==="
aws --no-cli-pager sts get-caller-identity --output table

echo ""
echo "=== [4/5] Recent SageMaker Processing & Training Jobs ==="
aws --no-cli-pager sagemaker list-processing-jobs --max-results 12 \
  --query "ProcessingJobSummaries[].{Name:ProcessingJobName,Status:ProcessingJobStatus}" \
  --output table
aws --no-cli-pager sagemaker list-training-jobs --max-results 5 \
  --query "TrainingJobSummaries[].{Name:TrainingJobName,Status:TrainingJobStatus}" \
  --output table || true

echo ""
echo "=== [5/5] S3 Extracted Corpus Summary (${S3_CORPUS}) ==="
aws --no-cli-pager s3 ls "${S3_CORPUS}/" | awk '/PRE / && !/_ledgers|_logs|_skipped/ {
  name=$2;
  if (name ~ /^MSV/) msv++;
  else if (name ~ /^MTBLS/) mtbls++;
  else if (name ~ /^ST/) st++;
  tot++;
} END {
  printf "Extracted Assays: Total=%d (MSV=%d, MTBLS=%d, ST=%d)\n", tot+0, msv+0, mtbls+0, st+0
}'

echo ""
echo "Bootstrap complete! Ready for DreaMS embedding, Phase 2 training, evaluation, or visualization."
