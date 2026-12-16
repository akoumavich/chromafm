#!/usr/bin/env bash
# One-command installer for Phase 1 paper-benchmark external baselines on SageMaker Linux.
# Installs persistent binaries/envs onto EFS so they survive instance restarts:
#   1. Python baselines: asari-metabolomics, masscube, psutil
#   2. MZmine 3.9.0 portable Linux CLI (zero login wall; override via MZMINE_TAG=v4.x)
#   3. Bioconductor XCMS (centWave + obiwarp + peakDensity) in isolated conda env
#   4. qAlgorithms C++ CLI (ODEA-project, built from source via cmake/g++)
set -euo pipefail

EFS_ROOT="${EFS_ROOT:-$HOME/user-default-efs}"
TOOLS_DIR="$EFS_ROOT/tools"
ENVS_DIR="$EFS_ROOT/envs"
MZMINE_TAG="${MZMINE_TAG:-v3.9.0}"

mkdir -p "$TOOLS_DIR" "$ENVS_DIR"

echo "========================================================================"
echo "  ChromaFM Phase 1 Paper Benchmark — External Baseline Setup"
echo "  Tools dir: $TOOLS_DIR | Envs dir: $ENVS_DIR"
echo "========================================================================"

echo ""
echo "=== [1/4] Python baselines: asari-metabolomics, masscube, psutil ==="
pip install --quiet --upgrade psutil asari-metabolomics masscube || {
  echo "[warn] Combined pip install had an issue; installing individually..."
  pip install --quiet psutil || true
  pip install --quiet asari-metabolomics || true
  pip install --quiet masscube || true
}
python -c "import psutil; print('  psutil:', psutil.__version__)" || true
which asari && asari --version 2>/dev/null || echo "  [warn] asari CLI check skipped"
python -c "import masscube; print('  masscube:', getattr(masscube, '__version__', 'installed'))" || echo "  [warn] masscube import failed"

echo ""
echo "=== [2/4] MZmine portable Linux CLI ($MZMINE_TAG) ==="
MZMINE_DIR="$TOOLS_DIR/mzmine_${MZMINE_TAG}"
MZMINE_BIN=""
if [ -d "$MZMINE_DIR" ]; then
  MZMINE_BIN=$(find "$MZMINE_DIR" -maxdepth 4 -type f \( -name "mzmine" -o -name "MZmine" \) -perm -u+x 2>/dev/null | head -n 1 || true)
fi

if [ -n "$MZMINE_BIN" ]; then
  echo "  MZmine already installed: $MZMINE_BIN"
else
  echo "  Querying GitHub Releases API for mzmine/mzmine tag $MZMINE_TAG ..."
  ASSET_URL=$(python - "$MZMINE_TAG" <<'PY'
import json, sys, urllib.request
tag = sys.argv[1]
url = f"https://api.github.com/repos/mzmine/mzmine/releases/tags/{tag}"
req = urllib.request.Request(url, headers={"User-Agent": "ChromaFM-Setup/1.0"})
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
except Exception:
    # Fallback to latest release if tag lookup fails
    req2 = urllib.request.Request("https://api.github.com/repos/mzmine/mzmine/releases/latest", headers={"User-Agent": "ChromaFM-Setup/1.0"})
    with urllib.request.urlopen(req2, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
assets = data.get("assets", [])
# Prefer Linux portable zip/tar.gz
for a in assets:
    name = a.get("name", "").lower()
    if "linux" in name and "portable" in name and (name.endswith(".zip") or name.endswith(".tar.gz")):
        print(a["browser_download_url"])
        sys.exit(0)
for a in assets:
    name = a.get("name", "").lower()
    if "linux" in name and (name.endswith(".zip") or name.endswith(".tar.gz")):
        print(a["browser_download_url"])
        sys.exit(0)
print("")
PY
)
  if [ -n "$ASSET_URL" ]; then
    echo "  Downloading $ASSET_URL ..."
    TMP_ARC="/tmp/mzmine_portable_arc"
    curl -fL "$ASSET_URL" -o "$TMP_ARC"
    rm -rf "$MZMINE_DIR"
    mkdir -p "$MZMINE_DIR"
    if [[ "$ASSET_URL" == *.zip ]]; then
      unzip -q "$TMP_ARC" -d "$MZMINE_DIR"
    else
      tar -xzf "$TMP_ARC" -C "$MZMINE_DIR"
    fi
    rm -f "$TMP_ARC"
    MZMINE_BIN=$(find "$MZMINE_DIR" -maxdepth 4 -type f \( -name "mzmine" -o -name "MZmine" \) 2>/dev/null | head -n 1 || true)
    if [ -n "$MZMINE_BIN" ]; then
      chmod +x "$MZMINE_BIN"
      ln -sfn "$MZMINE_DIR" "$TOOLS_DIR/mzmine_current"
      echo "  Installed MZmine -> $MZMINE_BIN"
    else
      echo "  [warn] Extracted archive but could not locate mzmine binary under $MZMINE_DIR"
    fi
  else
    echo "  [warn] Could not resolve MZmine Linux portable release asset."
  fi
fi

echo ""
echo "=== [3/4] Bioconductor XCMS (isolated conda env on local EBS: $HOME/xcms_env) ==="
# Note: AWS EFS breaks conda sysroot_linux-64 linking; local home EBS ($HOME/xcms_env) is persistent & 50x faster.
XCMS_ENV="${XCMS_ENV:-$HOME/xcms_env}"
if [ -x "$XCMS_ENV/bin/Rscript" ] && "$XCMS_ENV/bin/Rscript" -e "suppressPackageStartupMessages(library(xcms)); cat('xcms', as.character(packageVersion('xcms')), '\n')" >/dev/null 2>&1; then
  echo "  XCMS already installed: $("$XCMS_ENV/bin/Rscript" -e "cat(as.character(packageVersion('xcms')))")"
else
  CONDA_BIN=""
  if command -v mamba >/dev/null 2>&1; then
    CONDA_BIN="mamba"
  elif command -v conda >/dev/null 2>&1; then
    CONDA_BIN="conda"
  fi
  if [ -n "$CONDA_BIN" ]; then
    echo "  Creating XCMS env with $CONDA_BIN (this takes ~3-5 min once on EFS)..."
    "$CONDA_BIN" create -y -p "$XCMS_ENV" -c conda-forge -c bioconda \
      r-base=4.3 bioconductor-xcms bioconductor-msnbase r-optparse || {
        echo "  [warn] Conda XCMS install failed (check network/channels); benchmark will cleanly skip XCMS if absent."
      }
  else
    echo "  [warn] Neither mamba nor conda found in PATH; skipping XCMS install."
  fi
fi

echo ""
echo "=== [4/4] qAlgorithms C++ CLI ($TOOLS_DIR/qAlgorithms) ==="
QALG_DIR="$TOOLS_DIR/qAlgorithms"
QALG_BIN=""
if [ -d "$QALG_DIR" ]; then
  QALG_BIN=$(find "$QALG_DIR" -maxdepth 4 -type f -name "qAlgorithms" -perm -u+x 2>/dev/null | head -n 1 || true)
fi
if [ -n "$QALG_BIN" ]; then
  echo "  qAlgorithms already built: $QALG_BIN"
else
  if command -v git >/dev/null 2>&1 && command -v g++ >/dev/null 2>&1; then
    rm -rf "$QALG_DIR"
    git clone --depth 1 https://github.com/odea-project/qAlgorithms.git "$QALG_DIR" || true
    if [ -d "$QALG_DIR" ]; then
      if [ -f "$QALG_DIR/CMakeLists.txt" ] && command -v cmake >/dev/null 2>&1; then
        (cd "$QALG_DIR" && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 4) || true
      elif [ -f "$QALG_DIR/Makefile" ]; then
        (cd "$QALG_DIR" && make -j 4) || true
      fi
      QALG_BIN=$(find "$QALG_DIR" -maxdepth 4 -type f -name "qAlgorithms" -perm -u+x 2>/dev/null | head -n 1 || true)
      if [ -n "$QALG_BIN" ]; then
        echo "  Built qAlgorithms -> $QALG_BIN"
      else
        echo "  [warn] qAlgorithms source cloned, but automatic build did not produce a binary (optional)."
      fi
    fi
  else
    echo "  [warn] git or g++ missing; skipping qAlgorithms build (optional)."
  fi
fi

echo ""
echo "========================================================================"
echo "  Verification Summary"
echo "========================================================================"
printf "  %-14s : %s\n" "asari"       "$(which asari 2>/dev/null || echo NOT FOUND)"
printf "  %-14s : %s\n" "masscube"    "$(python -c 'import masscube; print(masscube.__file__)' 2>/dev/null || echo NOT FOUND)"
printf "  %-14s : %s\n" "MZmine"      "$(find "$TOOLS_DIR"/mzmine_* -maxdepth 4 -type f \( -name 'mzmine' -o -name 'MZmine' \) -perm -u+x 2>/dev/null | head -n 1 || echo NOT FOUND)"
printf "  %-14s : %s\n" "XCMS (R)"    "$([ -x "$XCMS_ENV/bin/Rscript" ] && "$XCMS_ENV/bin/Rscript" -e "cat(as.character(packageVersion('xcms')))" 2>/dev/null || echo NOT FOUND)"
printf "  %-14s : %s\n" "qAlgorithms" "$(find "$QALG_DIR" -maxdepth 4 -type f -name 'qAlgorithms' -perm -u+x 2>/dev/null | head -n 1 || echo NOT FOUND)"
echo "========================================================================"
