#!/bin/bash
#SBATCH --job-name=clean-1338
#SBATCH --partition=killable
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --gres=gpu:8
#SBATCH --output=logs/train.%j.log
#SBATCH --error=logs/train.%j.log
#SBATCH --nodelist=n-202,n-203,n-204,n-205
#SBATCH --export=ALL

# Same as train.slurm but swaps sfc.py to sfc_current.py (Conv2d version)
# for checkpoint compatibility with AdapTIGER-clean-v2-221252 (seed 1338).

set -euo pipefail

cd /home/yandex/APDL2526a/$USER/TIGER-plus

# ── Swap sfc.py to Conv2d version ──
cp look2hear/models/sfc.py "look2hear/models/sfc_backup_${SLURM_JOB_ID}.py"
cp look2hear/models/sfc_current.py look2hear/models/sfc.py
echo "Swapped sfc.py → sfc_current.py (Conv2d) for checkpoint compat"

# Ensure restoration on exit (success or failure)
restore_sfc() {
    if [[ -f "look2hear/models/sfc_backup_${SLURM_JOB_ID}.py" ]]; then
        cp "look2hear/models/sfc_backup_${SLURM_JOB_ID}.py" look2hear/models/sfc.py
        rm -f "look2hear/models/sfc_backup_${SLURM_JOB_ID}.py"
        echo "Restored sfc.py"
    fi
}
trap restore_sfc EXIT

echo "=== Job Parameters ==="
echo "SLURM_JOB_ID      = ${SLURM_JOB_ID:-N/A}"
echo "SLURM_NODELIST    = ${SLURM_NODELIST:-N/A}"
echo "User              = $USER"
echo "Working directory = $(pwd)"
echo "GPUs requested    = ${SLURM_GPUS:-4}"
echo "Started at        = $(date)"
echo "======================"

mkdir -p logs

# ── Environment setup ──
export TMPDIR="/tmp/tiger-train-${SLURM_JOB_ID:-$$}"
mkdir -p "$TMPDIR"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"

export HF_HOME="$PWD/.hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$PWD/.torch_cache"
mkdir -p "$TORCH_HOME"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ── Auto-resubmit: preserve original job ID across continuation jobs ──
export TIGER_ORIGINAL_JOB_ID="${TIGER_ORIGINAL_JOB_ID:-${SLURM_JOB_ID}}"
export TIGER_JOB_NAME="${TIGER_JOB_NAME:-${SLURM_JOB_NAME:-tiger-train}}"
export TIGER_PARTITION="${TIGER_PARTITION:-${SLURM_JOB_PARTITION:-killable}}"
export TIGER_ACCOUNT="${TIGER_ACCOUNT:-${SLURM_JOB_ACCOUNT:-}}"
export TIGER_NODELIST="${TIGER_NODELIST:-}"
export TIGER_TIME_LIMIT_SECS="${TIGER_TIME_LIMIT_SECS:-82800}"
echo "TIGER_ORIGINAL_JOB_ID = $TIGER_ORIGINAL_JOB_ID"
echo "TIGER_PARTITION       = $TIGER_PARTITION"
echo "TIGER_TIME_LIMIT_SECS = $TIGER_TIME_LIMIT_SECS"

# ── Load .env (contains WANDB_API_KEY, HUGGINGFACE_HUB_TOKEN) ──
if [[ -f .env ]]; then
    set -a && source .env && set +a
fi

# ── W&B setup ──
export WANDB_PROJECT="${WANDB_PROJECT:-tiger-plus}"
export WANDB_ENTITY="${WANDB_ENTITY:-selective-entropy-knowledge-distillation}"
export WANDB_DIR="$PWD/.wandb"
mkdir -p "$WANDB_DIR"
export WANDB_CACHE_DIR="$PWD/.wandb_cache"
mkdir -p "$WANDB_CACHE_DIR"
export WANDB_DATA_DIR="$PWD/.wandb_data"
mkdir -p "$WANDB_DATA_DIR"
export WANDB_MODE="${WANDB_MODE:-online}"

# ── Python venv ──
PY=""
for CANDIDATE in "$PWD/venv3_12/bin/python" "$PWD/venv/bin/python"; do
    if [[ -x "$CANDIDATE" ]] && "$CANDIDATE" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
        PY="$CANDIDATE"
        break
    fi
done

if [[ -z "$PY" ]]; then
    echo "No working venv found. Building ./venv for $(python3 -V 2>&1)..."
    rm -rf "$PWD/venv"
    python3 -m venv --without-pip "$PWD/venv"
    curl -sS https://bootstrap.pypa.io/get-pip.py | "$PWD/venv/bin/python"
    "$PWD/venv/bin/python" -m pip install --upgrade pip wheel "setuptools<81"
    "$PWD/venv/bin/python" -m pip install --no-cache-dir --prefer-binary \
        --extra-index-url https://download.pytorch.org/whl/cu124 \
        $(grep -v '^pip-system-certs' "$PWD/requirements.txt" | tr '\n' ' ')
    PY="$PWD/venv/bin/python"
fi

# ── 8-GPU DDP setup ──
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=0
export NCCL_NVML_DISABLE=1

# ── Config file ──
CONFIG_FILE="${CONFIG_FILE:-configs/tiger-sfc-clean-seed1338.yml}"

echo "=== TIGER Training (DDP) — Conv2d SFC ==="
echo "Python: $PY ($($PY -V 2>&1))"
echo "Config: $CONFIG_FILE"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not set}"
echo "NCCL_P2P_DISABLE=$NCCL_P2P_DISABLE"
echo "TMPDIR: $TMPDIR (local, avoids NFS errors)"
echo "============================================"

# ── Download dataset if needed ──
if [[ ! -f "DataPreProcess/EchoSet/train/mix.json" ]]; then
    echo "Dataset not found, downloading EchoSet from HuggingFace..."
    $PY download_datasets.py --datasets echoset
fi

# ── Unset SLURM env vars so Lightning handles DDP spawning internally ──
SAVED_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}"
export SLURM_JOB_ID_SAVED="${SLURM_JOB_ID}"
for v in SLURM_NTASKS SLURM_JOB_NAME SLURM_LOCALID SLURM_PROCID SLURM_NODEID SLURM_JOB_ID; do
    unset "$v"
done
export CUDA_VISIBLE_DEVICES="$SAVED_CUDA_VISIBLE_DEVICES"

# ── Launch training ──
$PY audio_train.py --conf_dir "$CONFIG_FILE"

echo "=== Training finished at $(date) ==="
echo "SUCCESS: Training complete!"
