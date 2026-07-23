#!/bin/bash
#SBATCH --job-name=eval-conv1d-6
#SBATCH --partition=killable
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/eval_conv1d_6.%j.log
#SBATCH --error=logs/eval_conv1d_6.%j.log
#SBATCH --nodelist=n-202,n-203,n-204,n-205
#SBATCH --export=ALL

# Re-eval the 6 Conv1d AdapTIGER models after fixing tiger.py to conditionally
# pass `original_sfc_conv2d` only when SFCEncoder accepts it. Also applies the
# audio_test.py pos_bias_scale fix.

set -euo pipefail
cd /home/yandex/APDL2526a/$USER/TIGER-plus

echo "=== eval_conv1d_6 started at $(date) ==="
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-N/A}"
mkdir -p logs results

export TMPDIR="/tmp/tiger-eval6-${SLURM_JOB_ID:-$$}"
mkdir -p "$TMPDIR"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export HF_HOME="/home/yandex/APDL2526a/$USER/.hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$TMPDIR/torch"
mkdir -p "$TORCH_HOME"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

[[ -f .env ]] && { set -a; source .env; set +a; }

export WANDB_PROJECT="${WANDB_PROJECT:-tiger-plus}"
export WANDB_ENTITY="${WANDB_ENTITY:-selective-entropy-knowledge-distillation}"
export WANDB_DIR="$TMPDIR/wandb"; mkdir -p "$WANDB_DIR"
export WANDB_CACHE_DIR="$TMPDIR/wandb_cache"; mkdir -p "$WANDB_CACHE_DIR"
export WANDB_MODE="${WANDB_MODE:-online}"

PY=""
for CANDIDATE in "$PWD/venv3_12/bin/python" "$PWD/venv/bin/python"; do
    if [[ -x "$CANDIDATE" ]] && "$CANDIDATE" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
        PY="$CANDIDATE"; break
    fi
done
[[ -z "$PY" ]] && { echo "ERROR: No working venv"; exit 1; }
echo "Python: $PY ($($PY -V 2>&1))"

SFC_BACKUP="look2hear/models/sfc_backup_eval6_${SLURM_JOB_ID:-local}.py"
RESTORE_SFC=0
cleanup_sfc() {
    if [[ "$RESTORE_SFC" -eq 1 ]] && [[ -f "$SFC_BACKUP" ]]; then
        cp "$SFC_BACKUP" look2hear/models/sfc.py
        rm -f "$SFC_BACKUP"
        echo "Restored sfc.py from backup"
    fi
}
trap cleanup_sfc EXIT

echo ">>> Swapping sfc.py → sfc_v19.py for Conv1d evals"
cp look2hear/models/sfc.py "$SFC_BACKUP"
cp look2hear/models/sfc_v19.py look2hear/models/sfc.py
RESTORE_SFC=1

run_eval() {
    local CONFIG="$1" EXP="$2" LABEL="$3"
    local MODEL_PATH="Experiments/checkpoint/$EXP/best_model.pth"
    local LAST_PATH="Experiments/checkpoint/$EXP/last.ckpt"

    echo ""
    echo "=== [$LABEL] $EXP ==="

    if [[ ! -f "$MODEL_PATH" ]]; then
        if [[ -f "$LAST_PATH" ]]; then
            echo "  best_model.pth missing; generating from last.ckpt"
            $PY - <<PYEOF
import os, sys, torch, yaml, contextlib, io
sys.path.insert(0, ".")
import look2hear.models
ckpt_dir = "Experiments/checkpoint/$EXP"
last = os.path.join(ckpt_dir, "last.ckpt")
best = os.path.join(ckpt_dir, "best_model.pth")
with open("$CONFIG") as f:
    conf = yaml.safe_load(f)
model_class = getattr(look2hear.models, conf["audionet"]["audionet_name"])
with contextlib.redirect_stdout(io.StringIO()):
    model = model_class(sample_rate=conf["datamodule"]["data_config"]["sample_rate"],
                        **conf["audionet"]["audionet_config"])
ckpt = torch.load(last, map_location="cpu", weights_only=False)
state = ckpt.get("state_dict", ckpt)
cleaned = {}
for k, v in state.items():
    if k.startswith("audio_model."):
        cleaned[k[len("audio_model."):]] = v
    elif k.startswith("model."):
        cleaned[k[len("model."):]] = v
    else:
        cleaned[k] = v
model.load_state_dict(cleaned, strict=True)
serialized = model.serialize() if hasattr(model, "serialize") else {"state_dict": cleaned}
torch.save(serialized, best)
print(f"  wrote {best}")
PYEOF
        else
            echo "  SKIP: no best_model.pth or last.ckpt"
            return 0
        fi
    fi

    $PY audio_test.py --conf_dir "$CONFIG" --exp_name "$EXP" --wandb || {
        echo "  ERROR: evaluation failed for $EXP"; return 1
    }
    echo "  Evaluation complete for $EXP"
}

declare -a CONV1D_RUNS=(
    "configs/tiger-sfc-clean-seed1337.yml|AdapTIGER-clean-v2-219484|clean-1337"
    "configs/tiger-sfc-clean-seed1338.yml|AdapTIGER-clean-v2-221252|clean-1338"
    "configs/tiger-sfc-clean-seed1339.yml|AdapTIGER-clean-v2-225108|clean-1339"
    "configs/tiger-sfc-3s.yml|TIGER-SFC-v19-3s-219188|reg-1337"
    "configs/tiger-sfc-3s-seed1338.yml|TIGER-SFC-v19-3s-219189|reg-1338"
    "configs/tiger-sfc-3s-seed1339.yml|TIGER-SFC-v19-3s-219190|reg-1339"
)

for entry in "${CONV1D_RUNS[@]}"; do
    IFS='|' read -r CFG EXP LBL <<< "$entry"
    run_eval "$CFG" "$EXP" "$LBL" || true
done

echo ""
echo "=== eval_conv1d_6 finished at $(date) ==="
