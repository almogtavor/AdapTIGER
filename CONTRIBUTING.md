# Contributing: Training TIGER from Scratch

## Prerequisites

- Linux, Python 3.10–3.12, 2+ NVIDIA GPUs (≥12 GB VRAM each)
- ~30 GB free disk space
- SLURM (optional, recommended for cluster use)

## Setup

```bash
git clone https://github.com/almogtavor/TIGER-plus.git
cd TIGER-plus

python3 -m venv --without-pip venv
curl -sS https://bootstrap.pypa.io/get-pip.py | venv/bin/python
venv/bin/python -m pip install --upgrade pip wheel "setuptools<81"
venv/bin/python -m pip install --no-cache-dir --prefer-binary -r requirements.txt
```

Create a `.env` file with your API keys:

```
WANDB_API_KEY=your_key
HUGGINGFACE_HUB_TOKEN=your_token
```

## Download Datasets

```bash
# Download all datasets (EchoSet + LRS2-2Mix + Libri2Mix)
venv/bin/python download_datasets.py --datasets all

# Download specific datasets only - already-downloaded ones are skipped automatically
venv/bin/python download_datasets.py --datasets lrs2
venv/bin/python download_datasets.py --datasets echoset lrs2
```

Datasets land in `DataPreProcess/{EchoSet,LRS2-2Mix,Libri2Mix}/`. Each dataset is detected by its JSON manifests - if they exist, the download is skipped.

## Train

**SLURM (recommended):**
```bash
mkdir -p logs
sbatch train.slurm
tail -f logs/train.<JOB_ID>.log
```

**Direct launch (interactive node):**
```bash
source .env
export NCCL_P2P_DISABLE=1
export TMPDIR="/tmp/tiger-train-$$" && mkdir -p "$TMPDIR"
venv/bin/python audio_train.py --conf_dir configs/tiger-echoset-8gpu.yml
```

Do **not** use `torchrun` - Lightning handles DDP spawning automatically.

Checkpoints go to `Experiments/checkpoint/{exp_name}/`. Training resumes from `last.ckpt` automatically if interrupted.

## Evaluate

```bash
sbatch eval.slurm

# or directly:
venv/bin/python audio_test.py --conf_dir configs/tiger-echoset-8gpu.yml
```

## Configs

| Config | GPUs | Epochs | Use Case |
|--------|------|--------|----------|
| `tiger-echoset-8gpu.yml` | 8 | 50 | Default |
| `tiger-large.yml` | 8 | 500 | Full-scale |
| `tiger-small.yml` | 8 | 500 | 4-block smaller model |

## Troubleshooting

- **OOM**: keep `batch_size: 1`; set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- **NCCL hang**: set `NCCL_P2P_DISABLE=1`; never use `torchrun`
- **NFS temp errors**: set `TMPDIR=/tmp/...` to use local disk
- **Python version mismatch on SLURM**: `train.slurm` auto-builds a local venv on `/tmp`
- **W&B issues**: set `WANDB_MODE=offline` or run `venv/bin/python -m wandb login $WANDB_API_KEY`
