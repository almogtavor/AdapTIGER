#!/usr/bin/env python3
"""Evaluate specific Lightning checkpoints on EchoSet test set."""

import os
import sys
import warnings
import time

import numpy as np
import torch
import yaml

warnings.filterwarnings("ignore")

import look2hear.datas
import look2hear.models
from look2hear.metrics import MetricsTracker
from look2hear.utils import tensors_to_device


EVALS = [
    # (config_path, checkpoint_path)
    ("configs/tiger-baseline-25s.yml",          "Experiments/checkpoint/TIGER-Baseline-25s-181055/epoch=46.ckpt"),
    ("configs/tiger-baseline-25s.yml",          "Experiments/checkpoint/TIGER-Baseline-25s-181055/epoch=48.ckpt"),
    ("configs/tiger-baseline-25s.yml",          "Experiments/checkpoint/TIGER-Baseline-25s-181055/epoch=50.ckpt"),
    ("configs/tiger-bandmix.yml",               "Experiments/checkpoint/TIGER-BandMix-181945/epoch=41.ckpt"),
    ("configs/tiger-bandmix.yml",               "Experiments/checkpoint/TIGER-BandMix-181945/epoch=43.ckpt"),
    ("configs/tiger-bandmix.yml",               "Experiments/checkpoint/TIGER-BandMix-181945/epoch=45.ckpt"),
    ("configs/tiger-adaptive-bandmix.yml",      "Experiments/checkpoint/TIGER-AdaptiveBandMix-181946/epoch=39.ckpt"),
    ("configs/tiger-adaptive-bandmix.yml",      "Experiments/checkpoint/TIGER-AdaptiveBandMix-181946/epoch=41.ckpt"),
    ("configs/tiger-adaptive-bandmix.yml",      "Experiments/checkpoint/TIGER-AdaptiveBandMix-181946/epoch=43.ckpt"),
    ("configs/tiger-adaptive-boundaries.yml",   "Experiments/checkpoint/TIGER-Adaptive-Tau07-183634/epoch=9.ckpt"),
    ("configs/tiger-adaptive-boundaries.yml",   "Experiments/checkpoint/TIGER-Adaptive-Tau07-183634/epoch=10.ckpt"),
    ("configs/tiger-adaptive-boundaries.yml",   "Experiments/checkpoint/TIGER-Adaptive-Tau07-183634/epoch=11.ckpt"),
]


def load_model_from_ckpt(config_path, ckpt_path, device):
    with open(config_path) as f:
        conf = yaml.safe_load(f)

    model_class = getattr(look2hear.models, conf["audionet"]["audionet_name"])
    model = model_class(
        sample_rate=conf["datamodule"]["data_config"]["sample_rate"],
        **conf["audionet"]["audionet_config"],
    )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    # Strip Lightning prefix from keys (audio_model. or model.)
    cleaned = {}
    for k, v in state.items():
        if k.startswith("audio_model."):
            key = k[len("audio_model."):]
        elif k.startswith("model."):
            key = k[len("model."):]
        else:
            key = k
        cleaned[key] = v
    model.load_state_dict(cleaned, strict=True)
    model.to(device).eval()
    return model, conf


def evaluate(model, test_set, device):
    """Evaluate using MetricsTracker (handles PIT correctly)."""
    n = len(test_set)
    metrics = MetricsTracker(save_file="/dev/null")
    t0 = time.time()

    with torch.no_grad():
        for idx in range(n):
            mix, sources, key = tensors_to_device(test_set[idx], device=device)
            est = model(mix[None]).squeeze(0)
            metrics(mix=mix, clean=sources, estimate=est, key=key)

            if (idx + 1) % 500 == 0:
                elapsed = time.time() - t0
                running = metrics.update()
                print(
                    f"    [{idx+1}/{n}] SI-SDRi={running['si-snr_i']:.2f}  "
                    f"SDRi={running['sdr_i']:.2f}  ({elapsed:.0f}s)",
                    flush=True,
                )

    metrics.final()
    si_sdri = np.mean(metrics.all_sisnrs_i)
    si_std = np.std(metrics.all_sisnrs_i)
    sdri = np.mean(metrics.all_sdrs_i)
    sdr_std = np.std(metrics.all_sdrs_i)
    return si_sdri, si_std, sdri, sdr_std


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load test set once (same for all configs)
    with open(EVALS[0][0]) as f:
        conf = yaml.safe_load(f)
    dm = getattr(look2hear.datas, conf["datamodule"]["data_name"])(
        **conf["datamodule"]["data_config"]
    )
    dm.setup()
    _, _, test_set = dm.make_sets
    print(f"Test set: {len(test_set)} samples\n")

    print(f"{'Config':<35} {'Checkpoint':<45} {'SI-SDRi':>8} {'std':>6} {'SDRi':>8} {'std':>6}")
    print("-" * 120)

    for config_path, ckpt_path in EVALS:
        if not os.path.exists(ckpt_path):
            print(f"SKIP (not found): {ckpt_path}")
            continue

        label = os.path.basename(os.path.dirname(ckpt_path))
        epoch = os.path.basename(ckpt_path)
        print(f"  Evaluating {label}/{epoch} ...", flush=True)

        model, _ = load_model_from_ckpt(config_path, ckpt_path, device)
        si_sdri, si_std, sdri, sdr_std = evaluate(model, test_set, device)

        short_cfg = os.path.basename(config_path).replace("tiger-", "").replace(".yml", "")
        print(f"{short_cfg:<35} {epoch:<45} {si_sdri:>8.2f} {si_std:>6.2f} {sdri:>8.2f} {sdr_std:>6.2f}")
        sys.stdout.flush()
        del model
        torch.cuda.empty_cache()

    print("\nDone.")


if __name__ == "__main__":
    main()
