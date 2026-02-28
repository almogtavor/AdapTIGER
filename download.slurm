#!/bin/bash
#SBATCH --job-name=echoset-dl
#SBATCH --partition=killable
#SBATCH --time=4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/download.%j.log
#SBATCH --error=logs/download.%j.log
#SBATCH --export=ALL

set -euo pipefail

cd /home/morg/students/$USER/sampled-kd/vendor/tiger/TIGER-plus

echo "=== EchoSet Download Job ==="
echo "SLURM_JOB_ID   = ${SLURM_JOB_ID:-N/A}"
echo "SLURM_NODELIST = ${SLURM_NODELIST:-N/A}"
echo "Working dir    = $(pwd)"
echo "============================"

# ---------- Redirect caches to project area (home dir has quota) ----------
export TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR"
export HF_HOME="/home/morg/students/$USER/sampled-kd/.hf_cache"
mkdir -p "$HF_HOME/hub" "$HF_HOME/datasets"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export PYTHONUNBUFFERED=1

# ---------- Find Python ----------
PY_SYS="$(command -v python3.10 || command -v python3.11 || command -v python3 || true)"
if [[ -z "${PY_SYS}" ]]; then
    echo "ERROR: python3 not found."
    exit 1
fi

# ---------- Setup venv ----------
VENV_DIR="$PWD/venv"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "Creating venv at $VENV_DIR..."
    "$PY_SYS" -m venv --without-pip "$VENV_DIR"
    curl -sS https://bootstrap.pypa.io/get-pip.py | "$VENV_DIR/bin/python"
fi

PY="$VENV_DIR/bin/python"
echo "Using python: $PY ($($PY -V))"

# ---------- Ensure deps ----------
if ! $PY -c "import datasets; import soundfile" 2>/dev/null; then
    echo "Installing missing dependencies..."
    $PY -m pip install --no-cache-dir datasets soundfile tqdm numpy
fi

# ---------- Download ----------
echo "Starting EchoSet download..."
$PY download_echoset.py --output_dir DataPreProcess/EchoSet

echo "=== Download complete ==="
echo "Verifying output..."
for split in train val test; do
    if [[ -f "DataPreProcess/EchoSet/$split/mix.json" ]]; then
        count=$($PY -c "import json; print(len(json.load(open('DataPreProcess/EchoSet/$split/mix.json'))))")
        echo "$split: $count samples"
    else
        echo "$split: MISSING mix.json!"
    fi
done
echo "Done!"
