# Contributing: Training TIGER from Scratch

This guide walks you through every step needed to train the TIGER speech separation model from a clean clone of this repository.

## Prerequisites

- **OS**: Linux (tested on Ubuntu with kernel 6.x)
- **Python**: 3.10, 3.11, or 3.12
- **GPUs**: 2+ NVIDIA GPUs with at least 12 GB VRAM each (tested on TITAN Xp and RTX 3090)
- **Disk**: ~30 GB free (11 GB for HuggingFace cache, 16 GB for extracted audio, ~1 GB for venv/checkpoints)
- **SLURM** (optional): Only needed if training on a cluster; you can also train directly on a GPU node

## 1. Clone and Enter the Repository

```bash
git clone https://github.com/almogtavor/TIGER-plus.git
cd TIGER-plus
git checkout feature/initial-tiger-implementation
```

## 2. Create a Python Virtual Environment

```bash
python3 -m venv --without-pip venv
curl -sS https://bootstrap.pypa.io/get-pip.py | venv/bin/python
```

The `--without-pip` flag avoids `ensurepip` failures on some cluster nodes. Pip is installed manually via `get-pip.py`.

## 3. Install Dependencies

```bash
venv/bin/python -m pip install --upgrade pip wheel "setuptools<81"
venv/bin/python -m pip install --no-cache-dir --prefer-binary -r requirements.txt
```

Verify the installation:

```bash
venv/bin/python -c "
import torch, pytorch_lightning, wandb, soundfile, look2hear
print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())
print('GPU count:', torch.cuda.device_count())
"
```

You should see `CUDA: True` and a non-zero GPU count.

## 4. Set Up Environment Variables

Create a `.env` file in the project root with your API keys:

```bash
WANDB_API_KEY=your_wandb_api_key_here
HUGGINGFACE_HUB_TOKEN=your_hf_token_here
```

These are loaded automatically by `train.slurm`. If running directly (not via SLURM), source them manually:

```bash
set -a && source .env && set +a
```

Additional environment variables you can set (all have sensible defaults):

| Variable | Default | Purpose |
|----------|---------|---------|
| `WANDB_PROJECT` | `tiger-plus` | Weights & Biases project name |
| `WANDB_ENTITY` | `selective-entropy-knowledge-distillation` | W&B team/user |
| `WANDB_MODE` | `online` | Set to `offline` to disable W&B uploads |
| `TIGER_TIME_LIMIT_SECS` | `0` (disabled) | Auto-resubmit timer for SLURM (set to `82800` for 23h of a 24h job) |
| `TMPDIR` | system default | Temp/cache directory (set this if your home has limited quota) |
| `HF_HOME` | `~/.cache/huggingface` | HuggingFace cache location |
| `PYTORCH_CUDA_ALLOC_CONF` | (unset) | Set to `expandable_segments:True` to reduce CUDA OOM |

## 5. Download the EchoSet Dataset

EchoSet is hosted on HuggingFace at [`JusperLee/EchoSet`](https://huggingface.co/datasets/JusperLee/EchoSet). The download script handles everything: fetching the split tar.gz files, concatenating, extracting, and generating the JSON metadata files that the data loader expects.

```bash
export TMPDIR="$PWD/tmp"
export HF_HOME="$PWD/.hf_cache"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR" "$HF_HOME/hub" "$HF_HOME/datasets"

venv/bin/python download_echoset.py --output_dir DataPreProcess/EchoSet
```

This takes roughly 30-40 minutes and produces:

```
DataPreProcess/EchoSet/
├── train/
│   ├── mix.json    (20,268 samples)
│   ├── s1.json
│   └── s2.json
├── val/
│   ├── mix.json    (4,604 samples)
│   ├── s1.json
│   └── s2.json
└── test/
    ├── mix.json    (2,650 samples)
    ├── s1.json
    └── s2.json
```

Each JSON file contains entries of the form `["/absolute/path/to/audio.wav", num_frames]`.

**Verify the download:**

```bash
for split in train val test; do
    count=$(venv/bin/python -c "import json; print(len(json.load(open('DataPreProcess/EchoSet/$split/mix.json'))))")
    echo "$split: $count samples"
done
```

Expected: train=20,268, val=4,604, test=2,650.

### Alternative Datasets

The codebase also supports Libri2Mix and LRS2. Preprocessing scripts are in `DataPreProcess/`:

- **Libri2Mix**: `python DataPreProcess/process_librimix.py --in_dir /path/to/Libri2Mix --out_dir DataPreProcess/Libri2Mix`
- **LRS2**: `python DataPreProcess/preprocess_lrs2_audio.py --in_dir /path/to/LRS2 --out_dir DataPreProcess/LRS2`

You will need to update the config YAML `datamodule` section to point to the corresponding data module and directories.

## 6. Choose a Configuration

Three configs are provided in `configs/`:

| Config | Blocks | Batch Size | GPUs | Epochs | Use Case |
|--------|--------|------------|------|--------|----------|
| `tiger-echoset-8gpu.yml` | 8 | 1 | 8 | 50 | Default: 8-GPU training on EchoSet |
| `tiger-large.yml` | 8 | 1 | 8 | 500 | Full-scale 8-GPU training |
| `tiger-small.yml` | 4 | 1 | 8 | 500 | Smaller model, fewer parameters |

Key configuration sections:

```yaml
audionet:
  audionet_name: TIGER
  audionet_config:
    out_channels: 128      # Feature channels
    in_channels: 256        # Hidden channels
    num_blocks: 8           # 4 for small, 8 for large
    upsampling_depth: 5     # Multi-scale depth
    win: 640                # STFT window size
    stride: 160             # STFT hop size
    num_sources: 2          # Number of speakers to separate

training:
  gpus: [0, 1, 2, 3, 4, 5, 6, 7]  # Which GPUs to use
  epochs: 50                # Training epochs
  early_stop:
    patience: 20            # Stop if no improvement for 20 epochs

optimizer:
  optim_name: adam
  lr: 0.001

scheduler:
  sche_name: ReduceLROnPlateau
  sche_config:
    patience: 10            # Halve LR after 10 epochs without improvement
    factor: 0.5

datamodule:
  data_name: EchoSetDataModule
  data_config:
    train_dir: DataPreProcess/EchoSet/train
    valid_dir: DataPreProcess/EchoSet/val
    test_dir: DataPreProcess/EchoSet/test
    sample_rate: 16000
    segment: 3.0            # 3-second training clips
    batch_size: 1           # Keep at 1 to avoid OOM during validation (full-length audio)
    num_workers: 4
```

## 7. Train the Model

### Option A: Direct Launch (Interactive GPU Node)

PyTorch Lightning handles DDP spawning automatically — no need for `torchrun`. Just set the environment and run:

```bash
source .env 2>/dev/null
export NCCL_P2P_DISABLE=1          # Prevents NCCL hangs on GPUs across different PCIe bridges
export TMPDIR="/tmp/tiger-train-$$" # Use local /tmp to avoid NFS cleanup errors
mkdir -p "$TMPDIR"

venv/bin/python audio_train.py --conf_dir configs/tiger-echoset-8gpu.yml
```

Lightning detects all visible GPUs via `CUDA_VISIBLE_DEVICES` and spawns one DDP worker per GPU.

**Important**: Do NOT use `torchrun` / `torch.distributed.run` — it can cause deadlocks with Lightning's own DDP spawning.

### Option B: SLURM Submission (Recommended)

First, edit the `cd` path in `train.slurm` to match your project location. Then submit:

```bash
mkdir -p logs
sbatch train.slurm
```

Monitor with:

```bash
tail -f logs/train.<JOB_ID>.log
```

The SLURM script automatically:
- Builds a local venv on `/tmp` if the NFS venv is incompatible with the node's Python version
- Downloads the dataset if missing
- Disables NCCL P2P to prevent hangs across PCIe bridges
- Unsets SLURM env vars so Lightning handles DDP spawning (not srun)
- Uses local `/tmp` for temp files to avoid NFS cleanup errors
- Sets up W&B logging
- Supports auto-resubmission for long training runs (via `TIGER_TIME_LIMIT_SECS`)

## 8. What Happens During Training

### Loss Functions

- **Training loss**: `pairwise_neg_sisdr` (Scale-Invariant Signal-to-Distortion Ratio) — matches the paper (Le Roux et al., 2019)
- **Validation loss**: `pairwise_neg_sisdr` (same metric, used for checkpointing and early stopping)

Both are wrapped in `PITLossWrapper` (Permutation Invariant Training) to handle speaker permutation ambiguity.

### Checkpoints and Outputs

All outputs go to `Experiments/checkpoint/{exp_name}/`:

```
Experiments/checkpoint/TIGER-EchoSet-8GPU/
├── conf.yml              # Saved training config
├── last.ckpt             # Latest checkpoint (for resuming)
├── epoch=N.ckpt          # Top-5 checkpoints by val loss
├── best_k_models.json    # Paths and scores of best checkpoints
└── best_model.pth        # Serialized best model (for inference)
```

### Automatic Resumption

If training is interrupted, simply re-run the same command. The trainer detects `last.ckpt` and resumes automatically.

### Monitoring

- **W&B**: Metrics are logged to Weights & Biases in real time. Open your W&B dashboard to track `train_loss`, `val_loss`, learning rate, and SI-SNR.
- **TensorBoard**: Logs also go to `Experiments/tensorboard_logs/`. View with `tensorboard --logdir Experiments/tensorboard_logs`.
- **Console**: The `SimpleProgressCallback` prints one line per 50 steps and a summary after each epoch.

## 9. Evaluate the Trained Model

```bash
venv/bin/python audio_test.py --conf_dir Experiments/checkpoint/TIGER-EchoSet-8GPU/conf.yml
```

This loads `best_model.pth` from the experiment directory, runs inference on the test set, and saves:
- Metrics CSV to `Experiments/checkpoint/TIGER-EchoSet-8GPU/results/metrics.csv`
- Separated audio files to `result/TIGER/`

## 10. Run Inference on New Audio

Using your trained model:

```bash
venv/bin/python inference_speech.py \
    --audio_path /path/to/mixture.wav \
    --output_dir separated_audio
```

This loads the pretrained model from HuggingFace (`JusperLee/TIGER-speech`). To use your own trained model, modify `inference_speech.py` to load from your `best_model.pth` instead.

For dialog/noise/music separation (DnR task):

```bash
venv/bin/python inference_dnr.py --audio_path /path/to/mixture.wav
```

## 11. Compute Model Efficiency Metrics

```bash
venv/bin/python evaluated_mac_params.py
```

Reports parameter count (in millions) and MACs (in GMACs). Note: edit the `device` variable in the script to match your hardware (`cuda`, `cpu`, or `mps`).

## Troubleshooting

### CUDA Out of Memory
- Reduce `batch_size` to 1 in the config (validation loads full-length 6-second audio, which uses more memory than training's 3-second clips)
- Set `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Use `tiger-small.yml` (4 blocks instead of 8)

### DDP Hangs / NCCL Timeout
If training hangs during DDP initialization with high GPU utilization but no output:
```bash
export NCCL_P2P_DISABLE=1  # Required when GPUs span different PCIe bridges (e.g. TITAN Xp)
```
Also: do NOT use `torchrun` — let Lightning handle DDP spawning by running `python audio_train.py` directly.

### NFS Temp File Errors
If you see `OSError: [Errno 16] Device or resource busy: '.nfs...'`, redirect temp directories to local disk:
```bash
export TMPDIR="/tmp/tiger-train-$$"
mkdir -p "$TMPDIR"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
```
The `train.slurm` script does this automatically.

### SLURM: Python Version Mismatch
The NFS venv is tied to the Python version on the node where it was created. If SLURM assigns a node with a different Python version, the venv won't work. The `train.slurm` script handles this by automatically building a local venv on `/tmp` when the NFS venv is incompatible.

### Home Directory Quota
Redirect all caches to a project directory with more space:
```bash
export TMPDIR=/path/to/large/disk/tmp
export HF_HOME=/path/to/large/disk/.hf_cache
export TORCH_HOME=$TMPDIR/torch
```

### W&B Login Issues
```bash
venv/bin/python -m wandb login $WANDB_API_KEY
```
Or set `WANDB_MODE=offline` to train without uploading.

### Dataset Download Fails
The download script has built-in retry logic (3 attempts). If it still fails:
1. Check your HuggingFace token: `HUGGINGFACE_HUB_TOKEN`
2. Check disk space: `df -h .`
3. Try downloading manually: `huggingface-cli download JusperLee/EchoSet --repo-type dataset`
