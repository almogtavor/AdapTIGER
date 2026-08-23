#!/bin/bash
#SBATCH --job-name=eval-all-9
#SBATCH --partition=killable
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/eval_all_9.%j.log
#SBATCH --error=logs/eval_all_9.%j.log
#SBATCH --nodelist=n-202,n-203,n-204,n-205
#SBATCH --export=ALL

set -euo pipefail

cd /home/yandex/APDL2526a/$USER/TIGER-plus

echo "=== TIGER Evaluation — All 9 Runs ==="
echo "SLURM_JOB_ID   = ${SLURM_JOB_ID:-N/A}"
echo "SLURM_NODELIST = ${SLURM_NODELIST:-N/A}"
echo "Started at     = $(date)"
echo "======================================"

mkdir -p logs results

# ── Environment setup ──
export TMPDIR="/tmp/tiger-eval-all-${SLURM_JOB_ID:-$$}"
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

# ── All 9 runs: (config_file, exp_name, method_label, seed) ──
declare -a RUNS=(
    "configs/tiger-baseline-3s.yml|TIGER-Baseline-3s-209593|Baseline|1337"
    "configs/tiger-baseline-3s-seed1338.yml|TIGER-Baseline-3s-197127|Baseline|1338"
    "configs/tiger-baseline-3s-seed1339.yml|TIGER-Baseline-3s-214894|Baseline|1339"
    "configs/tiger-sfc-3s.yml|TIGER-SFC-v19-3s-219188|AdapTIGER-SFC|1337"
    "configs/tiger-sfc-3s-seed1338.yml|TIGER-SFC-v19-3s-219189|AdapTIGER-SFC|1338"
    "configs/tiger-sfc-3s-seed1339.yml|TIGER-SFC-v19-3s-219190|AdapTIGER-SFC|1339"
    "configs/tiger-sfc-clean-seed1337.yml|AdapTIGER-clean-v2-219484|AdapTIGER-clean|1337"
    "configs/tiger-sfc-clean-seed1338.yml|AdapTIGER-clean-v2-221252|AdapTIGER-clean|1338"
    "configs/tiger-sfc-clean-seed1339.yml|AdapTIGER-clean-v2-225108|AdapTIGER-clean|1339"
)

# Output CSV
OUT_CSV="results/table_9runs.csv"
echo "method,seed,exp_name,test_si_sdri,test_sdri,test_si_sdr,test_sdr,test_si_sdri_std,test_sdri_std,val_si_sdri,val_sdri,val_si_sdr,val_sdr,val_si_sdri_std,val_sdri_std,model_params,epochs,status" > "$OUT_CSV"

EVAL_COUNT=0
SKIP_COUNT=0

for entry in "${RUNS[@]}"; do
    IFS='|' read -r CONFIG EXP METHOD SEED <<< "$entry"
    MODEL_PATH="Experiments/checkpoint/$EXP/best_model.pth"

    echo ""
    echo "=== [$METHOD seed=$SEED] $EXP ==="

    if [[ ! -f "$MODEL_PATH" ]]; then
        echo "  SKIP: no best_model.pth (training incomplete)"
        echo "$METHOD,$SEED,$EXP,,,,,,,,,,,,,,incomplete" >> "$OUT_CSV"
        SKIP_COUNT=$((SKIP_COUNT + 1))
        continue
    fi

    echo "  Config: $CONFIG"
    echo "  Model:  $MODEL_PATH"

    # Run evaluation (both test and val splits)
    $PY audio_test.py --conf_dir "$CONFIG" --exp_name "$EXP" --wandb || {
        echo "  ERROR: evaluation failed for $EXP"
        echo "$METHOD,$SEED,$EXP,,,,,,,,,,,,,,eval_failed" >> "$OUT_CSV"
        continue
    }

    EVAL_COUNT=$((EVAL_COUNT + 1))
    echo "  Evaluation complete for $EXP"
done

echo ""
echo "=== All evaluations done ==="
echo "Evaluated: $EVAL_COUNT | Skipped: $SKIP_COUNT"
echo ""

# ── Build the final CSV from per-run results ──
echo "Building consolidated CSV from results/table_test.csv and results/table_validation.csv..."
$PY - <<'PYEOF'
import csv, os, sys

RUNS = [
    ("Baseline", "1337", "TIGER-Baseline-3s-209593"),
    ("Baseline", "1338", "TIGER-Baseline-3s-197127"),
    ("Baseline", "1339", "TIGER-Baseline-3s-214894"),
    ("AdapTIGER-SFC", "1337", "TIGER-SFC-v19-3s-219188"),
    ("AdapTIGER-SFC", "1338", "TIGER-SFC-v19-3s-219189"),
    ("AdapTIGER-SFC", "1339", "TIGER-SFC-v19-3s-219190"),
    ("AdapTIGER-clean", "1337", "AdapTIGER-clean-v2-219484"),
    ("AdapTIGER-clean", "1338", "AdapTIGER-clean-v2-221252"),
    ("AdapTIGER-clean", "1339", "AdapTIGER-clean-v2-225108"),
]

def load_csv(path):
    if not os.path.isfile(path):
        return {}
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows[r.get("exp_name", "")] = r
    return rows

test_rows = load_csv("results/table_test.csv")
val_rows = load_csv("results/table_validation.csv")

out_path = "results/table_9runs.csv"
fields = [
    "method", "seed", "exp_name",
    "test_si_sdri", "test_si_sdri_std", "test_sdri", "test_sdri_std",
    "val_si_sdri", "val_si_sdri_std", "val_sdri", "val_sdri_std",
    "model_params", "epochs", "macs_gs",
    "infer_gpu_ms", "infer_cpu_ms", "checkpoint_mb", "status",
]

with open(out_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for method, seed, exp in RUNS:
        tr = test_rows.get(exp, {})
        vr = val_rows.get(exp, {})
        if not tr and not vr:
            w.writerow({"method": method, "seed": seed, "exp_name": exp, "status": "no_results"})
            continue
        w.writerow({
            "method": method,
            "seed": seed,
            "exp_name": exp,
            "test_si_sdri": tr.get("test_si_sdri", ""),
            "test_si_sdri_std": tr.get("test_si_sdri_std", ""),
            "test_sdri": tr.get("test_sdri", ""),
            "test_sdri_std": tr.get("test_sdri_std", ""),
            "val_si_sdri": vr.get("val_si_sdri", ""),
            "val_si_sdri_std": vr.get("val_si_sdri_std", ""),
            "val_sdri": vr.get("val_sdri", ""),
            "val_sdri_std": vr.get("val_sdri_std", ""),
            "model_params": tr.get("model_params", vr.get("model_params", "")),
            "epochs": tr.get("epochs", vr.get("epochs", "")),
            "macs_gs": tr.get("macs_gs", ""),
            "infer_gpu_ms": tr.get("infer_gpu_ms", ""),
            "infer_cpu_ms": tr.get("infer_cpu_ms", ""),
            "checkpoint_mb": tr.get("checkpoint_mb", ""),
            "status": "evaluated",
        })

print(f"Wrote {out_path}")
# Print table
with open(out_path) as f:
    print(f.read())
PYEOF

echo "=== eval_all_9 finished at $(date) ==="
echo "Results CSV: results/table_9runs.csv"
