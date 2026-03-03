#!/bin/bash
#SBATCH --job-name=tiger-eval
#SBATCH --partition=killable
#SBATCH --time=4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/eval.%j.log
#SBATCH --error=logs/eval.%j.log
#SBATCH --nodelist=n-601,n-602
#SBATCH --export=ALL

set -euo pipefail

cd /home/yandex/APDL2526a/$USER/TIGER-plus

echo "=== TIGER Evaluation ==="
echo "SLURM_JOB_ID   = ${SLURM_JOB_ID:-N/A}"
echo "SLURM_NODELIST = ${SLURM_NODELIST:-N/A}"
echo "Started at     = $(date)"
echo "========================"

mkdir -p logs

# ── Environment setup ──
export TMPDIR="/tmp/tiger-eval-${SLURM_JOB_ID:-$$}"
mkdir -p "$TMPDIR"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"

export HF_HOME="/home/yandex/APDL2526a/$USER/.hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$TMPDIR/torch"
mkdir -p "$TORCH_HOME"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

# ── Load .env ──
if [[ -f .env ]]; then
    set -a && source .env && set +a
fi

# ── W&B setup ──
export WANDB_PROJECT="${WANDB_PROJECT:-tiger-plus}"
export WANDB_ENTITY="${WANDB_ENTITY:-selective-entropy-knowledge-distillation}"
export WANDB_DIR="$TMPDIR/wandb"
mkdir -p "$WANDB_DIR"
export WANDB_CACHE_DIR="$TMPDIR/wandb_cache"
mkdir -p "$WANDB_CACHE_DIR"
export WANDB_MODE="${WANDB_MODE:-online}"

# ── Python venv (same fallback logic as train.slurm) ──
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

# ── Config file ──
CONFIG_FILE="${CONFIG_FILE:-configs/tiger-echoset-8gpu.yml}"

EXP_NAME="${EXP_NAME:-}"

echo "=== Running evaluation ==="
echo "Config: $CONFIG_FILE"
echo "EXP_NAME: ${EXP_NAME:-<from config>}"
echo "=========================="

if [[ -n "$EXP_NAME" ]]; then
    $PY audio_test.py --conf_dir "$CONFIG_FILE" --exp_name "$EXP_NAME" --wandb
else
    $PY audio_test.py --conf_dir "$CONFIG_FILE" --wandb
fi

echo "=== Evaluation finished at $(date) ==="
echo "SUCCESS: Evaluation complete!"
