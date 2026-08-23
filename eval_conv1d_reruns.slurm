#!/bin/bash
#SBATCH --job-name=eval-conv1d
#SBATCH --partition=killable
#SBATCH --time=6:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/eval_conv1d.%j.log
#SBATCH --error=logs/eval_conv1d.%j.log
#SBATCH --nodelist=n-202,n-203,n-204,n-205
#SBATCH --export=ALL

# Re-evaluate the 4 runs that failed due to sfc.py being swapped to Conv2d.
# These runs were all trained with Conv1d sfc.py (sfc_v19.py).

set -euo pipefail

cd /home/yandex/APDL2526a/$USER/TIGER-plus

echo "=== Re-eval Conv1d runs ==="
echo "SLURM_JOB_ID   = ${SLURM_JOB_ID:-N/A}"
echo "SLURM_NODELIST = ${SLURM_NODELIST:-N/A}"
echo "Started at     = $(date)"
echo "==========================="

mkdir -p logs results

# ── Environment setup ──
export TMPDIR="/tmp/tiger-eval-conv1d-${SLURM_JOB_ID:-$$}"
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

if [[ -f .env ]]; then
    set -a && source .env && set +a
fi

export WANDB_PROJECT="${WANDB_PROJECT:-tiger-plus}"
export WANDB_ENTITY="${WANDB_ENTITY:-selective-entropy-knowledge-distillation}"
export WANDB_DIR="$TMPDIR/wandb"
mkdir -p "$WANDB_DIR"
export WANDB_CACHE_DIR="$TMPDIR/wandb_cache"
mkdir -p "$WANDB_CACHE_DIR"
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
    echo "ERROR: No working venv found"
    exit 1
fi
echo "Python: $PY ($($PY -V 2>&1))"

# ── Verify sfc.py is Conv1d version ──
if grep -q 'input_conv' look2hear/models/sfc.py; then
    echo "ERROR: sfc.py is Conv2d. Need Conv1d (sfc_v19.py) for these runs."
    echo "Swapping to sfc_v19.py..."
    cp look2hear/models/sfc.py "look2hear/models/sfc_backup_eval_${SLURM_JOB_ID}.py"
    cp look2hear/models/sfc_v19.py look2hear/models/sfc.py
    RESTORE_SFC=1
else
    echo "sfc.py is Conv1d — OK"
    RESTORE_SFC=0
fi

# Ensure restoration on exit
restore_sfc() {
    if [[ "$RESTORE_SFC" -eq 1 ]] && [[ -f "look2hear/models/sfc_backup_eval_${SLURM_JOB_ID}.py" ]]; then
        cp "look2hear/models/sfc_backup_eval_${SLURM_JOB_ID}.py" look2hear/models/sfc.py
        rm -f "look2hear/models/sfc_backup_eval_${SLURM_JOB_ID}.py"
        echo "Restored sfc.py"
    fi
}
trap restore_sfc EXIT

# ── 4 failed runs (all Conv1d) ──
declare -a RUNS=(
    "configs/tiger-sfc-3s.yml|TIGER-SFC-v19-3s-219188|AdapTIGER-SFC|1337"
    "configs/tiger-sfc-3s-seed1338.yml|TIGER-SFC-v19-3s-219189|AdapTIGER-SFC|1338"
    "configs/tiger-sfc-3s-seed1339.yml|TIGER-SFC-v19-3s-219190|AdapTIGER-SFC|1339"
    "configs/tiger-sfc-clean-seed1337.yml|AdapTIGER-clean-v2-219484|AdapTIGER-clean|1337"
)

for entry in "${RUNS[@]}"; do
    IFS='|' read -r CONFIG EXP METHOD SEED <<< "$entry"
    MODEL_PATH="Experiments/checkpoint/$EXP/best_model.pth"

    echo ""
    echo "=== [$METHOD seed=$SEED] $EXP ==="

    if [[ ! -f "$MODEL_PATH" ]]; then
        echo "  SKIP: no best_model.pth"
        continue
    fi

    echo "  Config: $CONFIG"
    echo "  Model:  $MODEL_PATH"

    $PY audio_test.py --conf_dir "$CONFIG" --exp_name "$EXP" --wandb || {
        echo "  ERROR: evaluation failed for $EXP"
        continue
    }
    echo "  Evaluation complete for $EXP"
done

echo ""
echo "=== Conv1d re-eval finished at $(date) ==="
