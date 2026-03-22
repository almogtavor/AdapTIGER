#!/bin/bash
#SBATCH --job-name=tiger-eval-ckpts
#SBATCH --partition=killable
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH --output=logs/eval_ckpts.%j.log
#SBATCH --exclude=n-301

cd /home/yandex/APDL2526a/$USER/TIGER-plus

# ── Activate venv ──
VENV="./venv"
if [ -f "$VENV/bin/activate" ]; then
    source "$VENV/bin/activate"
else
    echo "ERROR: venv not found at $VENV"
    exit 1
fi

export HF_HOME="/home/yandex/APDL2526a/$USER/.hf_cache"
export TMPDIR="/tmp/tiger-eval-$SLURM_JOB_ID"
mkdir -p "$TMPDIR"

echo "=== Checkpoint Evaluation ==="
echo "Node: $(hostname)"
echo "GPU:  $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "Date: $(date)"
echo ""

python eval_checkpoints.py

echo ""
echo "=== Done at $(date) ==="
