#!/bin/bash
#SBATCH --job-name=tiger-train
#SBATCH --partition=killable
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --gpus=2
#SBATCH --nodelist=n-202,n-203,n-204,n-205,n-602,n-801,n-802,n-803,n-804,n-805,n-806
#SBATCH --output=logs/train.%j.log
#SBATCH --error=logs/train.%j.log
#SBATCH --export=ALL

set -euo pipefail

# Change to project directory
cd /home/morg/students/$USER/sampled-kd/vendor/tiger/TIGER-plus

echo "=== Job Parameters ==="
echo "SLURM_JOB_ID      = ${SLURM_JOB_ID:-N/A}"
echo "SLURM_NODELIST    = ${SLURM_NODELIST:-N/A}"
echo "User              = $USER"
echo "Working directory = $(pwd)"
echo "GPUs requested    = ${SLURM_GPUS:-2}"
echo "======================"

# Create logs directory
mkdir -p logs

# ---------- Environment setup ----------
export TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export XDG_CACHE_HOME="$PWD/tmp/xdg_cache"
mkdir -p "$XDG_CACHE_HOME"
export HF_HOME="$TMPDIR/hf"
mkdir -p "$HF_HOME/hub" "$HF_HOME/datasets"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$TMPDIR/torch"
mkdir -p "$TORCH_HOME"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ---------- Load .env file ----------
if [[ -f .env ]]; then
    echo "Loading environment from .env file..."
    set -a
    source .env
    set +a
fi

# ---------- Weights & Biases setup ----------
export WANDB_PROJECT="${WANDB_PROJECT:-tiger-plus}"
export WANDB_ENTITY="${WANDB_ENTITY:-selective-entropy-knowledge-distillation}"
export WANDB_DIR="${WANDB_DIR:-$TMPDIR/wandb}"
mkdir -p "$WANDB_DIR"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$TMPDIR/wandb_cache}"
mkdir -p "$WANDB_CACHE_DIR"
export WANDB_DATA_DIR="${WANDB_DATA_DIR:-$TMPDIR/wandb_data}"
mkdir -p "$WANDB_DATA_DIR"
export WANDB_RUN_ID="${WANDB_RUN_ID:-tiger_${SLURM_JOB_ID}}"
export WANDB_MODE="${WANDB_MODE:-online}"

echo "=== Weights & Biases ==="
echo "W&B PROJECT       = $WANDB_PROJECT"
echo "W&B ENTITY        = $WANDB_ENTITY"
echo "W&B RUN_ID        = $WANDB_RUN_ID"
echo "======================"

# ---------- Find Python ----------
PY_SYS="$(command -v python3.10 || command -v python3.11 || command -v python3 || true)"
if [[ -z "${PY_SYS}" ]]; then
    echo "ERROR: python3 not found on this node."
    exit 1
fi
echo "System python: $PY_SYS ($($PY_SYS -V))"

# ---------- Setup venv ----------
VENV_DIR="$PWD/venv"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "Creating venv at $VENV_DIR..."
    # Use --without-pip to avoid ensurepip issues on some cluster nodes
    "$PY_SYS" -m venv --without-pip "$VENV_DIR"
    # Install pip manually using get-pip.py
    echo "Installing pip manually..."
    curl -sS https://bootstrap.pypa.io/get-pip.py | "$VENV_DIR/bin/python"
fi

PY="$VENV_DIR/bin/python"
echo "Using virtual environment: $VENV_DIR"
$PY -V || { echo "Venv python missing"; exit 1; }

# ---------- Install dependencies ----------
if ! $PY -c "import torch; import pytorch_lightning; import wandb" 2>/dev/null; then
    echo "Installing dependencies from requirements.txt..."
    $PY -m pip install --upgrade pip wheel setuptools
    $PY -m pip install --no-cache-dir --prefer-binary -r requirements.txt
fi

# ---------- Quick sanity check ----------
$PY - <<'PY' || true
import sys
print("sys.executable =", sys.executable)
try:
    import torch
    print("torch =", torch.__version__, "cuda =", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU count =", torch.cuda.device_count())
except Exception as e:
    print("torch import failed:", e)
PY

nvidia-smi

# ---------- GPU setup ----------
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a GPU_LIST <<< "$CUDA_VISIBLE_DEVICES"
    NUM_GPUS=${#GPU_LIST[@]}
else
    NUM_GPUS=${SLURM_GPUS:-2}
fi
echo "Using $NUM_GPUS GPUs for training"

# ---------- DDP Configuration ----------
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-$((20000 + RANDOM % 20000))}"

# ---------- Config file ----------
CONFIG_FILE="${CONFIG_FILE:-configs/tiger-echoset-2gpu.yml}"
echo "Using config: $CONFIG_FILE"

# ---------- Download dataset if needed ----------
if [[ ! -f "DataPreProcess/EchoSet/train/mix.json" ]]; then
    echo "Dataset not found, downloading EchoSet from HuggingFace..."
    $PY download_echoset.py --output_dir DataPreProcess/EchoSet
fi

# ---------- Time limit for auto-resubmit (23h of 24h limit = 82800s) ----------
export TIGER_TIME_LIMIT_SECS="${TIGER_TIME_LIMIT_SECS:-82800}"
echo "Time limit for training: ${TIGER_TIME_LIMIT_SECS}s ($(( TIGER_TIME_LIMIT_SECS / 3600 ))h)"

# ---------- Launch training with torchrun for DDP ----------
echo "Starting training with torchrun (DDP)..."
START_TIME=$(date -u)
echo "Job started at $START_TIME"

$PY -m torch.distributed.run \
    --standalone \
    --nproc_per_node="$NUM_GPUS" \
    audio_train.py \
    --conf_dir "$CONFIG_FILE"

END_TIME=$(date -u)
echo "Job finished at $END_TIME"
echo "Training complete!"
