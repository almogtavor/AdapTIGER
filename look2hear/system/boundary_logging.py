"""W&B logging utilities for adaptive band boundaries."""

import torch
import numpy as np


def log_boundary_charts(logger, model, epoch):
    """Log adaptive boundary metrics to W&B with rich visualizations.

    Args:
        logger: W&B logger instance (logger.experiment is the wandb.run).
        model: TIGER model with adaptive_boundaries=True.
        epoch: Current training epoch.
    """
    if not getattr(model, 'adaptive_boundaries', False):
        return

    try:
        import wandb
    except ImportError:
        return

    info = model.get_learned_boundaries()
    widths = info["widths"]
    boundaries = info["boundaries"]
    init_widths = model.band_width  # original LowFreqNarrowSplit widths

    # 1. Band widths: current vs initial (bar chart)
    band_table = wandb.Table(
        columns=["band_idx", "current_width", "initial_width", "width_change"],
        data=[
            [i, widths[i], float(init_widths[i]), widths[i] - float(init_widths[i])]
            for i in range(len(widths))
        ],
    )
    logger.experiment.log({
        "boundary/band_widths_table": band_table,
        "epoch": epoch,
    })

    # 2. Scalar metrics
    widths_t = torch.tensor(widths)
    init_t = torch.tensor([float(w) for w in init_widths])
    drift = (widths_t - init_t).abs().mean().item()
    max_drift = (widths_t - init_t).abs().max().item()
    width_std = widths_t.std().item()
    width_min = widths_t.min().item()
    width_max = widths_t.max().item()

    logger.experiment.log({
        "boundary/mean_drift_from_init": drift,
        "boundary/max_drift_from_init": max_drift,
        "boundary/width_std": width_std,
        "boundary/width_min": width_min,
        "boundary/width_max": width_max,
        "boundary/tau": info["tau"],
        "epoch": epoch,
    })

    # 3. Boundary positions histogram
    logger.experiment.log({
        "boundary/positions_histogram": wandb.Histogram(boundaries),
        "boundary/widths_histogram": wandb.Histogram(widths),
        "epoch": epoch,
    })

    # 4. Per-region analysis (low/mid-low/mid-high/high frequency)
    # Regions: bands 0-39 (0-1kHz), 40-49 (1-2kHz), 50-57 (2-4kHz), 58-66 (4-8kHz)
    regions = {
        "0-1kHz": slice(0, 40),
        "1-2kHz": slice(40, 50),
        "2-4kHz": slice(50, 58),
        "4-8kHz": slice(58, 67),
    }
    for name, s in regions.items():
        region_widths = widths_t[s]
        region_init = init_t[s]
        logger.experiment.log({
            f"boundary/region_{name}_mean_width": region_widths.mean().item(),
            f"boundary/region_{name}_mean_drift": (region_widths - region_init).abs().mean().item(),
            "epoch": epoch,
        })
