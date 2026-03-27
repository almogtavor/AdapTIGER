"""Benchmark per-step time: baseline TIGER vs SFC v6 vs SFC v7."""
import time
import sys
import torch
sys.path.insert(0, '.')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

CONFIGS = [
    ("Baseline TIGER", dict(use_sfc=False)),
    ("SFC v6 (d=32, h=2, no SIGReg)", dict(use_sfc=True, sfc_d_inner=32, sfc_n_heads=2, sigreg_lambda=0.0)),
    ("SFC v7 (d=16, h=2, SIGReg default)", dict(use_sfc=True, sfc_d_inner=16, sfc_n_heads=2, sigreg_lambda=0.1, sigreg_n_proj=64, sigreg_n_quad=32)),
    ("SFC v7 (d=16, h=2, SIGReg light)", dict(use_sfc=True, sfc_d_inner=16, sfc_n_heads=2, sigreg_lambda=0.1, sigreg_n_proj=16, sigreg_n_quad=8)),
]

COMMON = dict(out_channels=128, in_channels=256, num_blocks=8, upsampling_depth=5,
              win=640, stride=160, num_sources=2, sample_rate=16000)

N_WARMUP = 5
N_STEPS = 20

import contextlib, io
from look2hear.models.tiger import TIGER

for label, sfc_kwargs in CONFIGS:
    kwargs = {**COMMON, **sfc_kwargs}
    with contextlib.redirect_stdout(io.StringIO()):
        model = TIGER(**kwargs).to(device).train()

    x = torch.randn(1, 1, 48000, device=device)  # 3s @ 16kHz
    target = torch.randn(1, 2, 48000, device=device)

    # Warmup
    for _ in range(N_WARMUP):
        y = model(x)
        loss = (y - target).pow(2).mean()
        sig = getattr(model, '_sigreg_loss', None)
        if sig is not None:
            loss = loss + 0.1 * sig
        loss.backward()
        model.zero_grad()

    if device.type == 'cuda':
        torch.cuda.synchronize()

    times = []
    for _ in range(N_STEPS):
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        y = model(x)
        loss = (y - target).pow(2).mean()
        sig = getattr(model, '_sigreg_loss', None)
        if sig is not None:
            loss = loss + 0.1 * sig
        loss.backward()
        model.zero_grad()

        if device.type == 'cuda':
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    mean_ms = 1000 * sum(times) / len(times)
    std_ms = 1000 * (sum((t - sum(times)/len(times))**2 for t in times) / len(times)) ** 0.5
    print(f"{label:45s}  {mean_ms:7.1f} ± {std_ms:4.1f} ms/step")

    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
