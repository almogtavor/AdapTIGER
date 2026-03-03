#!/bin/bash
#SBATCH --job-name=tiger-test
#SBATCH --partition=killable
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/test.%j.log
#SBATCH --error=logs/test.%j.log
#SBATCH --export=ALL
#SBATCH --exclude=rack-omerl-g01

set -euo pipefail

cd /home/yandex/APDL2526a/$USER/TIGER-plus

echo "=== Job Parameters ==="
echo "SLURM_JOB_ID      = ${SLURM_JOB_ID:-N/A}"
echo "SLURM_NODELIST    = ${SLURM_NODELIST:-N/A}"
echo "User              = $USER"
echo "Working directory = $(pwd)"
echo "GPUs requested    = ${SLURM_GPUS:-1}"
echo "Started at        = $(date)"
echo "======================"

mkdir -p logs

# ── Environment setup ──
export TMPDIR="/tmp/tiger-test-${SLURM_JOB_ID:-$$}"
mkdir -p "$TMPDIR"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"

# HF caches: must be writable (avoid /a/home/... issues)
export HF_HOME="$TMPDIR/.hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export TORCH_HOME="$TMPDIR/torch"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$HUGGINGFACE_HUB_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

# ── Load .env (contains WANDB_API_KEY, HUGGINGFACE_HUB_TOKEN) ──
if [[ -f .env ]]; then
    set -a && source .env && set +a
fi

# ── Python venv ──
PY="$PWD/venv/bin/python"
if ! $PY -c "import torch" 2>/dev/null; then
    echo "NFS venv incompatible with $(python3 -V 2>&1) on $(hostname). Building local venv..."
    LOCAL_VENV="$TMPDIR/venv"
    python3 -m venv --without-pip "$LOCAL_VENV"
    PY="$LOCAL_VENV/bin/python"
    curl -sS https://bootstrap.pypa.io/get-pip.py | "$PY"
    $PY -m pip install --upgrade pip wheel "setuptools<81"
    $PY -m pip install --no-cache-dir --prefer-binary -r requirements.txt
fi
echo "Python: $PY ($($PY -V 2>&1))"

echo "Host: $(hostname)"
echo "SLURM-allocated CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not set}"
echo "== nvidia-smi =="
nvidia-smi || true

# ── Torch sanity (must see 1 GPU inside the job) ──
$PY - <<'PY'
import os, torch
print("torch", torch.__version__)
print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("cuda_available", torch.cuda.is_available())
print("device_count", torch.cuda.device_count())
if torch.cuda.is_available() and torch.cuda.device_count() > 0:
    print("current_device", torch.cuda.current_device())
    print("device_name", torch.cuda.get_device_name(0))
PY

# ── Evaluation config ──
# You should create this file once and keep it stable for evaluation runs.
EVAL_CONF="${EVAL_CONF:-configs/tiger-echoset-eval-1gpu.yml}"

echo "=== TIGER Evaluation ==="
echo "Config: $EVAL_CONF"
echo "======================================"

# ── Run test ──
$PY audio_test.py --conf_dir "$EVAL_CONF"

echo "=== Evaluation finished at $(date) ==="
echo "SUCCESS: Evaluation complete!"
