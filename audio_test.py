"""
TIGER evaluation script.

Computes SI-SDRi and SDRi on the EchoSet test and validation sets, matching
the paper (arXiv:2410.01469) evaluation protocol.  Per-sample results are
saved to ``<exp_dir>/results/metrics_{test,val}.csv``, and a one-row summary
is appended to the global ``results/table_test.csv`` and
``results/table_validation.csv``.

Usage:
    python audio_test.py --conf_dir configs/tiger-echoset-8gpu.yml [--wandb]
"""

import csv
import os
import re
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml

warnings.filterwarnings("ignore")

import look2hear.datas
import look2hear.models
from look2hear.metrics import MetricsTracker
from look2hear.utils import tensors_to_device


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _count_params(model):
    return sum(p.numel() for p in model.parameters())


def _file_size_mb(path):
    try:
        return os.path.getsize(path) / (1024 * 1024)
    except OSError:
        return None


def _compute_macs(model, sample_rate=16000):
    """Compute MACs (G/s) for 1 second of audio using ptflops."""
    try:
        from ptflops import get_model_complexity_info
        with torch.no_grad():
            macs, _ = get_model_complexity_info(
                model.cpu(), (1, sample_rate),
                as_strings=False, print_per_layer_stat=False, verbose=False,
            )
        return round(macs / 1e9, 2)  # G/s
    except Exception as e:
        print(f"  Warning: MACs computation failed: {e}")
        return None


def _measure_inference(model, sample_rate=16000, n_runs=20, device="cpu"):
    """Measure inference time (ms) and GPU memory (MB) for 1s audio."""
    x = torch.randn(1, 1, sample_rate).to(device)
    model.to(device).eval()
    # Warmup
    with torch.no_grad():
        for _ in range(3):
            model(x)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    # Timed runs
    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.time() - t0) * 1000)  # ms
    result = {"time_ms": round(np.median(times), 2)}
    if device == "cuda":
        result["mem_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 2)
    return result


def _parse_training_log(exp_name):
    """Extract metadata from the training log matching *exp_name*."""
    meta = {}
    # Try to find the SLURM job ID from the exp_name (format: ...-<JOB_ID>)
    m = re.search(r"-(\d{5,})$", exp_name)
    slurm_job_id = m.group(1) if m else None
    meta["slurm_job_id"] = slurm_job_id or ""

    log_path = None
    if slurm_job_id:
        candidate = f"logs/train.{slurm_job_id}.log"
        if os.path.isfile(candidate):
            log_path = candidate

    if log_path is None:
        # Fallback: find any log that mentions the exp_name
        for f in sorted(Path("logs").glob("train.*.log"), reverse=True):
            try:
                head = f.read_text(errors="ignore")[:5000]
                if exp_name in head or (slurm_job_id and slurm_job_id in str(f)):
                    log_path = str(f)
                    break
            except OSError:
                continue

    meta["training_time"] = ""
    meta["gpu_type"] = ""
    meta["peak_gpu_mem_gb"] = ""
    meta["epochs_completed"] = ""

    if log_path and os.path.isfile(log_path):
        try:
            text = open(log_path, errors="ignore").read()
        except OSError:
            return meta

        # GPU type
        gpu_match = re.search(r"CUDA device \('([^']+)'\)", text)
        if gpu_match:
            meta["gpu_type"] = gpu_match.group(1)

        # Training time from last "epoch N done ... total=XXX"
        time_matches = re.findall(r"total=(\d+h\d+m\d+s|\d+m\d+s)", text)
        if time_matches:
            meta["training_time"] = time_matches[-1]

        # Epochs completed (last epoch number + 1)
        epoch_matches = re.findall(r"\[TRAIN\] epoch (\d+) done", text)
        if epoch_matches:
            meta["epochs_completed"] = str(int(epoch_matches[-1]) + 1)

        # Peak GPU memory (if logged)
        mem_match = re.search(r"peak_gpu_mem[_=:]\s*([\d.]+)", text)
        if mem_match:
            meta["peak_gpu_mem_gb"] = mem_match.group(1)

    return meta


def _evaluate_split(model, dataset, device, split_name, csv_path):
    """Run evaluation on a dataset split. Returns MetricsTracker."""
    metrics = MetricsTracker(save_file=csv_path)
    n = len(dataset)
    t0 = time.time()

    with torch.no_grad():
        for idx in range(n):
            mix, sources, key = tensors_to_device(dataset[idx], device=device)
            est_sources = model(mix[None]).squeeze(0)
            metrics(mix=mix, clean=sources, estimate=est_sources, key=key)

            if (idx + 1) % 100 == 0 or (idx + 1) == n:
                elapsed = time.time() - t0
                running = metrics.update()
                print(
                    f"  [{split_name}] [{idx + 1}/{n}]  "
                    f"SI-SDRi={running['si-snr_i']:.2f} dB  "
                    f"SDRi={running['sdr_i']:.2f} dB  "
                    f"({elapsed:.0f}s)",
                    flush=True,
                )

    metrics.final()
    return metrics


def _metrics_to_dict(metrics):
    return {
        "si_sdri": round(np.mean(metrics.all_sisnrs_i), 2),
        "sdri": round(np.mean(metrics.all_sdrs_i), 2),
        "si_sdr": round(np.mean(metrics.all_sisnrs), 2),
        "sdr": round(np.mean(metrics.all_sdrs), 2),
        "si_sdri_std": round(np.std(metrics.all_sisnrs_i), 2),
        "sdri_std": round(np.std(metrics.all_sdrs_i), 2),
        "n_samples": len(metrics.all_sisnrs),
    }


def _append_table_row(table_path, row_dict):
    """Append or replace a row in a CSV table, keyed by (exp_name, slurm_job_id)."""
    rows = []
    fieldnames = list(row_dict.keys())
    if os.path.isfile(table_path):
        with open(table_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(dict.fromkeys(list(reader.fieldnames or []) + fieldnames))
            rows = [r for r in reader
                    if not (r.get("exp_name") == row_dict["exp_name"]
                            and r.get("slurm_job_id") == row_dict.get("slurm_job_id"))]
    rows.append(row_dict)
    with open(table_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(config, use_wandb: bool = False, split: str = None):
    conf = config["train_conf"]
    exp_name = conf["exp"]["exp_name"]
    exp_dir = os.path.join(os.getcwd(), "Experiments", "checkpoint", exp_name)
    model_path = os.path.join(exp_dir, "best_model.pth")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"best_model.pth not found at {model_path}")

    # ── Load model ──
    print(f"Loading model from {model_path}")
    model_class = getattr(look2hear.models, conf["audionet"]["audionet_name"])
    model = model_class(
        sample_rate=conf["datamodule"]["data_config"]["sample_rate"],
        **conf["audionet"]["audionet_config"],
    )
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    # Ensure pos_bias_scale uses its end-of-schedule value at eval time.
    # During training, audio_litmodule sets `_current_epoch`; here we pin it
    # to a large value so sfc_encoder.schedule_epoch (via tiger.py forward)
    # makes _pos_bias_scale() return pos_bias_scale_end.
    model._current_epoch = 10**6
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    n_params = _count_params(model)
    print(f"Model loaded on {device}  ({n_params:,} params)")

    # ── Load datasets ──
    datamodule = getattr(look2hear.datas, conf["datamodule"]["data_name"])(
        **conf["datamodule"]["data_config"]
    )
    datamodule.setup()
    _, val_set, test_set = datamodule.make_sets
    print(f"Val set: {len(val_set)} samples | Test set: {len(test_set)} samples")

    # ── Results dirs ──
    per_sample_dir = os.path.join(exp_dir, "results")
    os.makedirs(per_sample_dir, exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # ── Optionally init W&B ──
    wandb_run = None
    if use_wandb:
        import wandb
        wandb_run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "tiger-plus"),
            entity=os.environ.get("WANDB_ENTITY", None),
            name=f"{exp_name}-eval",
            job_type="evaluation",
            config=conf,
        )

    # ── Evaluate requested splits ──
    test_results = None
    val_results = None

    if split is None or split == "test":
        print("\n=== Evaluating TEST set ===")
        test_metrics = _evaluate_split(
            model, test_set, device, "test",
            os.path.join(per_sample_dir, "metrics_test.csv"),
        )
        test_results = _metrics_to_dict(test_metrics)

    if split is None or split == "val":
        print("\n=== Evaluating VALIDATION set ===")
        val_metrics = _evaluate_split(
            model, val_set, device, "val",
            os.path.join(per_sample_dir, "metrics_val.csv"),
        )
        val_results = _metrics_to_dict(val_metrics)

    # ── Collect training metadata ──
    log_meta = _parse_training_log(exp_name)
    ckpt_size_mb = _file_size_mb(model_path)

    # Read peak_gpu_mem from training metadata file if available
    meta_file = os.path.join(exp_dir, "train_metadata.json")
    if os.path.isfile(meta_file):
        import json
        try:
            saved_meta = json.load(open(meta_file))
            if not log_meta["peak_gpu_mem_gb"] and "peak_gpu_mem_gb" in saved_meta:
                log_meta["peak_gpu_mem_gb"] = saved_meta["peak_gpu_mem_gb"]
        except Exception:
            pass

    # ── Compute MACs and inference metrics ──
    print("\n=== Computing efficiency metrics ===")
    macs_gs = _compute_macs(model, conf["datamodule"]["data_config"]["sample_rate"])
    if macs_gs is not None:
        print(f"  MACs: {macs_gs} G/s")

    infer_gpu = {}
    if device == "cuda":
        infer_gpu = _measure_inference(model, conf["datamodule"]["data_config"]["sample_rate"], device="cuda")
        print(f"  Inference GPU: {infer_gpu['time_ms']} ms, {infer_gpu['mem_mb']} MB")

    infer_cpu = _measure_inference(model, conf["datamodule"]["data_config"]["sample_rate"], device="cpu")
    print(f"  Inference CPU: {infer_cpu['time_ms']} ms")

    model.to(device)  # move back after benchmarking

    common_cols = {
        "exp_name": exp_name,
        "slurm_job_id": log_meta["slurm_job_id"],
        "training_time": log_meta["training_time"],
        "epochs": log_meta["epochs_completed"] or conf["training"].get("epochs", ""),
        "num_gpus": len(conf["training"].get("gpus", [])),
        "gpu_type": log_meta["gpu_type"],
        "peak_gpu_mem_gb": log_meta["peak_gpu_mem_gb"],
        "model_params": n_params,
        "macs_gs": macs_gs or "",
        "infer_gpu_ms": infer_gpu.get("time_ms", ""),
        "infer_gpu_mem_mb": infer_gpu.get("mem_mb", ""),
        "infer_cpu_ms": infer_cpu["time_ms"],
        "checkpoint_mb": round(ckpt_size_mb, 1) if ckpt_size_mb else "",
        "learning_rate": conf["optimizer"].get("lr", ""),
        "train_loss": conf["loss"]["train"].get("sdr_type", ""),
        "val_loss_fn": conf["loss"]["val"].get("sdr_type", ""),
    }

    # ── Write table rows ──
    if test_results is not None:
        test_row = {**common_cols, **{f"test_{k}": v for k, v in test_results.items()}}
        _append_table_row("results/table_test.csv", test_row)
    if val_results is not None:
        val_row = {**common_cols, **{f"val_{k}": v for k, v in val_results.items()}}
        _append_table_row("results/table_validation.csv", val_row)

    # ── Print summary ──
    print("\n=== Final Results ===")
    if test_results is not None:
        print(f"  TEST  - SI-SDRi: {test_results['si_sdri']:.2f} +/- {test_results['si_sdri_std']:.2f} dB  |  SDRi: {test_results['sdri']:.2f} +/- {test_results['sdri_std']:.2f} dB")
    if val_results is not None:
        print(f"  VAL   - SI-SDRi: {val_results['si_sdri']:.2f} +/- {val_results['si_sdri_std']:.2f} dB  |  SDRi: {val_results['sdri']:.2f} +/- {val_results['sdri_std']:.2f} dB")
    print(f"  Params: {n_params:,}  |  Checkpoint: {ckpt_size_mb:.1f} MB" if ckpt_size_mb else f"  Params: {n_params:,}")
    print(f"  Table rows updated in results/")

    # ── Log to W&B ──
    if wandb_run is not None:
        wandb_run.summary.update({
            "test/si_sdri": test_results["si_sdri"],
            "test/sdri": test_results["sdri"],
            "test/si_sdr": test_results["si_sdr"],
            "test/sdr": test_results["sdr"],
            "val/si_sdri": val_results["si_sdri"],
            "val/sdri": val_results["sdri"],
            "val/si_sdr": val_results["si_sdr"],
            "val/sdr": val_results["sdr"],
            "model/params": n_params,
        })
        wandb_run.finish()
        print("Results logged to W&B")

    return {"test": test_results, "val": val_results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate TIGER on EchoSet test & val sets")
    parser.add_argument(
        "--conf_dir",
        default="configs/tiger-echoset-8gpu.yml",
        help="Path to the training config YAML",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Log evaluation results to Weights & Biases",
    )
    parser.add_argument(
        "--exp_name",
        default=None,
        help="Override exp_name (e.g. TIGER-EchoSet-8GPU-156483) to evaluate a specific run",
    )
    parser.add_argument(
        "--split",
        default=None,
        choices=["test", "val"],
        help="Evaluate only one split instead of both",
    )
    args = parser.parse_args()

    with open(args.conf_dir) as f:
        train_conf = yaml.safe_load(f)

    if args.exp_name:
        train_conf["exp"]["exp_name"] = args.exp_name

    config = {"train_conf": train_conf}
    config["train_conf"].setdefault("main_args", {})
    main(config, use_wandb=args.wandb, split=args.split)
