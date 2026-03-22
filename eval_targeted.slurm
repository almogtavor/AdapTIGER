#!/bin/bash
#SBATCH --job-name=tiger-eval-targeted
#SBATCH --partition=killable
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH --output=logs/eval_targeted.%j.log

set -euo pipefail

cd /home/yandex/APDL2526a/$USER/TIGER-plus
mkdir -p logs

VENV="./venv"
if [[ -f "$VENV/bin/activate" ]]; then
    source "$VENV/bin/activate"
else
    echo "ERROR: venv not found at $VENV"
    exit 1
fi

export HF_HOME="/home/yandex/APDL2526a/$USER/.hf_cache"
export TMPDIR="/tmp/tiger-eval-targeted-$SLURM_JOB_ID"
mkdir -p "$TMPDIR"

# Optional space-separated subset. Defaults to the three line-color targets.
TARGETS=(
    baseline_3s_lr5e4_epoch57
    adaptive_3s_epoch53_seed1337
    adaptive_25s_epoch99_orange
)
if [[ -n "${ONLY_TARGETS:-}" ]]; then
    # shellcheck disable=SC2206
    TARGETS=(${ONLY_TARGETS})
fi

echo "=== Targeted Checkpoint Evaluation ==="
echo "SLURM_JOB_ID: ${SLURM_JOB_ID}"
echo "Node:         $(hostname)"
echo "GPU:          $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "Date:         $(date)"
echo "Targets:      ${TARGETS[*]}"
echo ""

python eval_targeted_runs.py --device cuda --only "${TARGETS[@]}"

echo ""
echo "=== Done at $(date) ==="
