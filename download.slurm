#!/bin/bash
#SBATCH --job-name=tiger-download
#SBATCH --partition=killable
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/download.%j.log
#SBATCH --error=logs/download.%j.log
#SBATCH --export=ALL

set -euo pipefail

cd /home/yandex/APDL2526a/$USER/TIGER-plus

echo "=== Dataset Download ==="
echo "SLURM_JOB_ID = ${SLURM_JOB_ID:-N/A}"
echo "Started at   = $(date)"
echo "========================"

mkdir -p logs

# ── Environment setup ──
export TMPDIR="/tmp/tiger-download-${SLURM_JOB_ID:-$$}"
mkdir -p "$TMPDIR"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"

export HF_HOME="/home/yandex/APDL2526a/$USER/.hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export PYTHONUNBUFFERED=1

# ── Load .env (contains HUGGINGFACE_HUB_TOKEN) ──
if [[ -f .env ]]; then
    set -a && source .env && set +a
fi

# ── Python venv ──
PY="$PWD/venv/bin/python"
if ! $PY -c "import soundfile" 2>/dev/null; then
    echo "NFS venv incompatible, building local venv..."
    LOCAL_VENV="$TMPDIR/venv"
    python3 -m venv --without-pip "$LOCAL_VENV"
    PY="$LOCAL_VENV/bin/python"
    curl -sS https://bootstrap.pypa.io/get-pip.py | "$PY"
    $PY -m pip install --upgrade pip wheel "setuptools<81"
    $PY -m pip install --no-cache-dir --prefer-binary -r "$PWD/requirements.txt"
fi
echo "Python: $PY ($($PY -V 2>&1))"

# ── Download datasets ──
# Pass specific datasets via DATASETS env var, e.g.: DATASETS="echoset lrs2"
# Default: download all datasets
DATASETS="${DATASETS:-all}"

echo "Datasets to download: $DATASETS"
if [[ "$DATASETS" == "all" ]]; then
    $PY download_datasets.py --datasets all
else
    $PY download_datasets.py --datasets $DATASETS
fi

echo "=== Download finished at $(date) ==="
echo "SUCCESS: Download complete!"
