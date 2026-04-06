#!/usr/bin/env python3
"""Evaluate targeted TIGER checkpoints, including inference-only sharing ablations."""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import importlib.util
import io
import json
import os
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

warnings.filterwarnings("ignore")

import look2hear.models
from look2hear.metrics import MetricsTracker
from look2hear.utils import tensors_to_device


ROOT = Path(__file__).resolve().parent
SUMMARY_CSV = ROOT / "results" / "targeted_eval_summary.csv"


@dataclass(frozen=True)
class ShareSpec:
    width: int
    components: Tuple[str, ...]
    prototype: str = "mean"


@dataclass(frozen=True)
class EvalTarget:
    name: str
    ckpt_path: Path
    config_path: Path
    output_tag: str
    share: Optional[ShareSpec] = None


DEFAULT_TARGETS: Tuple[EvalTarget, ...] = (
    EvalTarget(
        name="baseline_3s_lr5e4_epoch57",
        ckpt_path=ROOT / "Experiments/checkpoint/TIGER-EchoSet-8GPU-lr5e4-167038/epoch=57.ckpt",
        config_path=ROOT / "configs/tiger-echoset-8gpu-lr5e4.yml",
        output_tag="epoch57_cpu",
    ),
    EvalTarget(
        name="adaptive_3s_epoch53_seed1337",
        ckpt_path=ROOT / "Experiments/checkpoint/TIGER-Adaptive-3s-189943/epoch=53.ckpt",
        config_path=ROOT / "configs/tiger-adaptive-boundaries-3s.yml",
        output_tag="epoch53_cpu",
    ),
    EvalTarget(
        name="adaptive_25s_epoch99_orange",
        ckpt_path=ROOT / "Experiments/checkpoint/TIGER-Adaptive-Tau07-187061/epoch=99.ckpt",
        config_path=ROOT / "configs/tiger-adaptive-boundaries.yml",
        output_tag="epoch99_cpu",
    ),
    EvalTarget(
        name="adaptive_25s_epoch99_orange_share20_bn_mask_mean",
        ckpt_path=ROOT / "Experiments/checkpoint/TIGER-Adaptive-Tau07-187061/epoch=99.ckpt",
        config_path=ROOT / "configs/tiger-adaptive-boundaries.yml",
        output_tag="epoch99_share20_bn_mask_mean_cpu",
        share=ShareSpec(width=20, components=("BN", "mask"), prototype="mean"),
    ),
)


def strip_lightning_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith("audio_model."):
            cleaned[key[len("audio_model.") :]] = value
        elif key.startswith("model."):
            cleaned[key[len("model.") :]] = value
        else:
            cleaned[key] = value
    return cleaned


def load_yaml(path: Path) -> dict:
    with path.open("r") as f:
        return yaml.safe_load(f)


def load_echoset_datamodule_class():
    module_path = ROOT / "look2hear" / "datas" / "echosetdatamodule.py"
    spec = importlib.util.spec_from_file_location("echosetdatamodule", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.EchoSetDataModule


def load_model(config_path: Path, ckpt_path: Path, device: str) -> Tuple[torch.nn.Module, dict]:
    conf = load_yaml(config_path)
    model_class = getattr(look2hear.models, conf["audionet"]["audionet_name"])
    with contextlib.redirect_stdout(io.StringIO()):
        model = model_class(
            sample_rate=conf["datamodule"]["data_config"]["sample_rate"],
            **conf["audionet"]["audionet_config"],
        )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    model.load_state_dict(strip_lightning_prefix(state), strict=True)
    model.to(device).eval()
    return model, conf


def average_modules(modules: Sequence[torch.nn.Module]) -> torch.nn.Module:
    shared = copy.deepcopy(modules[0]).cpu()
    states = [module.state_dict() for module in modules]
    averaged = {}
    for key in states[0].keys():
        tensors = [state[key].detach().float() for state in states]
        averaged[key] = torch.stack(tensors, dim=0).mean(dim=0).to(dtype=states[0][key].dtype)
    shared.load_state_dict(averaged, strict=True)
    return shared


def apply_sharing_ablation(model: torch.nn.Module, share: ShareSpec) -> List[int]:
    indices = [idx for idx, width in enumerate(model.band_width) if int(width) == int(share.width)]
    if len(indices) <= 1:
        raise ValueError(f"No repeated bands with width={share.width} were found.")

    for component_name in share.components:
        modules = getattr(model, component_name)
        selected = [modules[idx] for idx in indices]
        if share.prototype != "mean":
            raise ValueError(f"Unsupported prototype mode: {share.prototype}")
        shared_module = average_modules(selected).to(next(model.parameters()).device)
        for idx in indices:
            modules[idx] = shared_module
    return indices


def count_params(model: torch.nn.Module) -> int:
    return sum(param.numel() for param in model.parameters())


def build_dataloader_cache(targets: Sequence[EvalTarget]) -> Dict[Path, Tuple[object, object]]:
    cache = {}
    datamodule_class = load_echoset_datamodule_class()
    for target in targets:
        config_path = target.config_path.resolve()
        if config_path in cache:
            continue
        conf = load_yaml(config_path)
        datamodule = datamodule_class(**conf["datamodule"]["data_config"])
        datamodule.setup()
        _, val_set, test_set = datamodule.make_sets
        cache[config_path] = (val_set, test_set)
    return cache


def evaluate_split(model: torch.nn.Module, dataset, device: str, csv_path: Path) -> dict:
    metrics = MetricsTracker(save_file=str(csv_path))
    t0 = time.time()
    n = len(dataset)
    with torch.no_grad():
        for idx in range(n):
            mix, sources, key = tensors_to_device(dataset[idx], device=device)
            estimate = model(mix[None]).squeeze(0)
            metrics(mix=mix, clean=sources, estimate=estimate, key=key)
            if (idx + 1) % 100 == 0 or (idx + 1) == n:
                metrics.results_csv.flush()
                running = metrics.update()
                elapsed = time.time() - t0
                print(
                    f"    [{idx + 1}/{n}] SI-SDRi={running['si-snr_i']:.2f} "
                    f"SDRi={running['sdr_i']:.2f} ({elapsed:.0f}s)",
                    flush=True,
                )
    metrics.final()
    return {
        "si_sdri": float(np.mean(metrics.all_sisnrs_i)),
        "si_sdri_std": float(np.std(metrics.all_sisnrs_i)),
        "sdri": float(np.mean(metrics.all_sdrs_i)),
        "sdri_std": float(np.std(metrics.all_sdrs_i)),
        "n_samples": int(len(metrics.all_sisnrs_i)),
    }


def append_summary_row(row: dict, summary_path: Path) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    exists = summary_path.exists()
    with summary_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def output_csv_path(target: EvalTarget) -> Path:
    exp_dir = target.ckpt_path.parent
    results_dir = exp_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir / f"metrics_test_{target.output_tag}.csv"


def metrics_csv_completed(csv_path: Path) -> bool:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return False
    try:
        with csv_path.open("r", newline="") as f:
            rows = [line.strip() for line in f if line.strip()]
    except OSError:
        return False
    if len(rows) < 3:
        return False
    return rows[-2].startswith("avg,") and rows[-1].startswith("std,")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        nargs="*",
        default=[],
        help="Optional subset of target names to evaluate.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if the output CSV already exists.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=SUMMARY_CSV,
        help="Where to append one-row evaluation summaries.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "auto"],
        default="cpu",
        help="Evaluation device. Defaults to cpu to avoid fragile cluster CUDA state.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    target_map = {target.name: target for target in DEFAULT_TARGETS}
    if args.only:
        selected = [target_map[name] for name in args.only]
    else:
        selected = list(DEFAULT_TARGETS)
    if not selected:
        raise SystemExit("No targets selected.")

    cache = build_dataloader_cache(selected)
    print(f"Device: {device}")
    print("Targets:")
    for target in selected:
        print(f"  - {target.name}")

    for target in selected:
        csv_path = output_csv_path(target)
        if metrics_csv_completed(csv_path) and not args.force:
            print(f"SKIP {target.name}: {csv_path.name} already exists")
            continue

        print(f"\nEvaluating {target.name}")
        print(f"  checkpoint: {target.ckpt_path}")
        model, conf = load_model(target.config_path, target.ckpt_path, device)
        shared_indices: List[int] = []
        if target.share is not None:
            shared_indices = apply_sharing_ablation(model, target.share)
            print(
                f"  applied sharing: width={target.share.width} "
                f"components={','.join(target.share.components)} "
                f"indices={shared_indices}"
            )

        _, test_set = cache[target.config_path.resolve()]
        metrics = evaluate_split(model, test_set, device, csv_path)
        row = {
            "target_name": target.name,
            "exp_name": conf["exp"]["exp_name"],
            "checkpoint": str(target.ckpt_path.relative_to(ROOT)),
            "config": str(target.config_path.relative_to(ROOT)),
            "output_csv": str(csv_path.relative_to(ROOT)),
            "device": device,
            "model_params": count_params(model),
            "share_width": target.share.width if target.share else "",
            "share_components": ",".join(target.share.components) if target.share else "",
            "share_prototype": target.share.prototype if target.share else "",
            "shared_indices": json.dumps(shared_indices) if shared_indices else "",
            "test_si_sdri": round(metrics["si_sdri"], 4),
            "test_si_sdri_std": round(metrics["si_sdri_std"], 4),
            "test_sdri": round(metrics["sdri"], 4),
            "test_sdri_std": round(metrics["sdri_std"], 4),
            "test_n_samples": metrics["n_samples"],
        }
        append_summary_row(row, args.summary_csv)
        print(
            f"  done: SI-SDRi={metrics['si_sdri']:.2f} +/- {metrics['si_sdri_std']:.2f}, "
            f"SDRi={metrics['sdri']:.2f} +/- {metrics['sdri_std']:.2f}"
        )
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
