#!/usr/bin/env python3
"""Checkpoint-side comparison of candidate band/adaptivity regularizers.

This script does not modify training code. It measures candidate losses on the
actual saved checkpoints so we can decide whether they align with the observed
failure modes before wiring anything into training.
"""

import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graphs.plot_sfc_interpretability import (  # noqa: E402
    BASELINE_3S_CKPT_DIR,
    TEST_DIR,
    audio_to_spec_RI,
    compute_band_features,
    compute_baseline_band_features,
    load_model,
)
from look2hear.models.sigreg import SIGReg  # noqa: E402


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "analysis_outputs", "sfc_interpretability")
os.makedirs(OUT_DIR, exist_ok=True)


CHECKPOINTS = [
    {
        "label": "baseline_3s_197127",
        "kind": "baseline",
    },
    {
        "label": "v12_s1337_job212398",
        "kind": "sfc",
        "config": os.path.join(ROOT, "configs", "tiger-sfc-v12-3s.yml"),
        "ckpt_dir": os.path.join(ROOT, "Experiments", "checkpoint", "TIGER-SFC-v12-3s-212398"),
    },
    {
        "label": "v12_s1338_job212397",
        "kind": "sfc",
        "config": os.path.join(ROOT, "configs", "tiger-sfc-v12-3s-seed1338.yml"),
        "ckpt_dir": os.path.join(ROOT, "Experiments", "checkpoint", "TIGER-SFC-v12-3s-212397"),
    },
    {
        "label": "v12_s1339_job212396",
        "kind": "sfc",
        "config": os.path.join(ROOT, "configs", "tiger-sfc-v12-3s-seed1339.yml"),
        "ckpt_dir": os.path.join(ROOT, "Experiments", "checkpoint", "TIGER-SFC-v12-3s-212396"),
    },
    {
        "label": "v13_s1337_job212461",
        "kind": "sfc",
        "config": os.path.join(ROOT, "configs", "tiger-sfc-v13-3s.yml"),
        "ckpt_dir": os.path.join(ROOT, "Experiments", "checkpoint", "TIGER-SFC-v13-3s-212461"),
    },
    {
        "label": "v13_s1338_job212462",
        "kind": "sfc",
        "config": os.path.join(ROOT, "configs", "tiger-sfc-v13-3s-seed1338.yml"),
        "ckpt_dir": os.path.join(ROOT, "Experiments", "checkpoint", "TIGER-SFC-v13-3s-212462"),
    },
    {
        "label": "v13_s1339_job212463",
        "kind": "sfc",
        "config": os.path.join(ROOT, "configs", "tiger-sfc-v13-3s-seed1339.yml"),
        "ckpt_dir": os.path.join(ROOT, "Experiments", "checkpoint", "TIGER-SFC-v13-3s-212463"),
    },
    {
        "label": "v14_s1337_job213705",
        "kind": "sfc",
        "config": os.path.join(ROOT, "configs", "tiger-sfc-v14-3s.yml"),
        "ckpt_dir": os.path.join(ROOT, "Experiments", "checkpoint", "TIGER-SFC-v14-3s-213705"),
    },
    {
        "label": "v14_s1338_job213704",
        "kind": "sfc",
        "config": os.path.join(ROOT, "configs", "tiger-sfc-v14-3s-seed1338.yml"),
        "ckpt_dir": os.path.join(ROOT, "Experiments", "checkpoint", "TIGER-SFC-v14-3s-213704"),
    },
    {
        "label": "v14_s1339_job213706",
        "kind": "sfc",
        "config": os.path.join(ROOT, "configs", "tiger-sfc-v14-3s-seed1339.yml"),
        "ckpt_dir": os.path.join(ROOT, "Experiments", "checkpoint", "TIGER-SFC-v14-3s-213706"),
    },
]


def normalize_rows(x):
    return torch.nn.functional.normalize(x, dim=-1)


def topk_barrier(sample_feats, top_frac=0.05, eps=1e-4):
    z = normalize_rows(sample_feats)
    gram = z @ z.transpose(0, 1)
    n_bands = gram.shape[0]
    eye = torch.eye(n_bands, device=gram.device, dtype=torch.bool)
    offdiag = gram[~eye]
    penalties = -torch.log1p(-(offdiag.square()).clamp(max=1.0 - eps) + eps)
    k = max(1, math.ceil(top_frac * penalties.numel()))
    vals, _ = torch.topk(penalties, k=k, largest=True)
    return vals.mean()


def cosine_matrix(sample_feats):
    z = normalize_rows(sample_feats)
    return z @ z.transpose(0, 1)


def cosine_distance_profile(sample_feats):
    gram = cosine_matrix(sample_feats)
    n_bands = gram.shape[0]
    profile = []
    for dist in range(1, n_bands):
        vals = [gram[i, i + dist] for i in range(n_bands - dist)]
        profile.append(torch.stack(vals).mean())
    return torch.stack(profile)


def smooth_profile_loss(sample_feats, target_profile):
    profile = cosine_distance_profile(sample_feats)
    monotonic_violation = torch.relu(profile[1:] - profile[:-1]).mean()
    return torch.mean((profile - target_profile.to(profile.device)) ** 2) + monotonic_violation


def offdiag_cosine_mean(sample_feats):
    gram = cosine_matrix(sample_feats)
    n_bands = gram.shape[0]
    eye = torch.eye(n_bands, device=gram.device, dtype=torch.bool)
    return gram[~eye].mean()


def effective_rank(sample_feats):
    _, s, _ = torch.linalg.svd(sample_feats, full_matrices=False)
    probs = s / (s.sum() + 1e-8)
    return torch.exp(-(probs * torch.log(probs + 1e-8)).sum())


def compute_attention_signatures(model, n_samples=50):
    enc = model.sfc_encoder
    sigs = []
    for i in range(n_samples):
        from graphs.plot_sfc_interpretability import get_test_audio

        wav, _ = get_test_audio(TEST_DIR, idx=i)
        with torch.no_grad():
            spec_RI = audio_to_spec_RI(model, wav)
            bsz, _, fr, n_frames = spec_RI.shape
            x = spec_RI.permute(0, 3, 1, 2).reshape(bsz * n_frames, 2, fr)
            x = enc.input_proj(x).transpose(1, 2)
            attn = enc.attn
            queries = enc.queries.unsqueeze(0).expand(bsz * n_frames, -1, -1)
            q = attn.q_proj(queries).view(bsz * n_frames, -1, attn.n_heads, attn.d_head).transpose(1, 2)
            k = attn.k_proj(x).view(bsz * n_frames, -1, attn.n_heads, attn.d_head).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / (attn.d_head ** 0.5)
            qk_std = scores.std()
            bias_scale = qk_std / (enc.pos_bias.std() + 1e-6)
            scores = scores + enc.pos_bias * bias_scale
            weights = torch.softmax(scores, dim=-1)
            per_sample = weights.view(bsz, n_frames, attn.n_heads, enc.n_bands, enc.n_freq).mean(dim=1)
            sigs.append(per_sample.squeeze(0).reshape(-1).cpu())
    return torch.stack(sigs)


def queue_adaptivity(signatures, buffer_size=12):
    vals = []
    buffer = []
    dim = signatures.shape[1]
    scale = math.sqrt(dim)
    for sig in signatures:
        if buffer:
            ref = torch.stack(buffer).mean(dim=0)
            vals.append(torch.norm(sig - ref, p=2).item() / scale)
        buffer.append(sig)
        if len(buffer) > buffer_size:
            buffer.pop(0)
    return {
        "adaptivity_l2_queue_mean": float(np.mean(vals)) if vals else 0.0,
        "adaptivity_l2_queue_std": float(np.std(vals)) if vals else 0.0,
        "adaptivity_l2_queue_last": float(vals[-1]) if vals else 0.0,
    }


def summarize_features(feats_np, sigreg, target_profile):
    feats = torch.tensor(feats_np, dtype=torch.float32)
    avg_feats = feats.mean(dim=0)
    sigreg_vals = []
    topk_vals = []
    smooth_vals = []
    offdiag_vals = []
    rank_vals = []
    for sample_feats in feats:
        sigreg_vals.append(sigreg(sample_feats).item())
        topk_vals.append(topk_barrier(sample_feats).item())
        smooth_vals.append(smooth_profile_loss(sample_feats, target_profile).item())
        offdiag_vals.append(offdiag_cosine_mean(sample_feats).item())
        rank_vals.append(effective_rank(sample_feats).item())
    return {
        "sigreg_sample_mean": float(np.mean(sigreg_vals)),
        "sigreg_avg_feats": float(sigreg(avg_feats).item()),
        "topk_sample_mean": float(np.mean(topk_vals)),
        "topk_avg_feats": float(topk_barrier(avg_feats).item()),
        "smooth_sample_mean": float(np.mean(smooth_vals)),
        "smooth_avg_feats": float(smooth_profile_loss(avg_feats, target_profile).item()),
        "offdiag_cos_mean": float(np.mean(offdiag_vals)),
        "offdiag_cos_avg_feats": float(offdiag_cosine_mean(avg_feats).item()),
        "eff_rank_sample_mean": float(np.mean(rank_vals)),
        "eff_rank_avg_feats": float(effective_rank(avg_feats).item()),
    }


def main():
    sigreg = SIGReg(n_proj=128, n_quad=32)
    print("Loading baseline band features for target smoothness profile...")
    baseline_feats_np = compute_baseline_band_features(TEST_DIR, n_samples=20)
    baseline_feats = torch.tensor(baseline_feats_np, dtype=torch.float32)
    baseline_profiles = [cosine_distance_profile(sample_feats) for sample_feats in baseline_feats]
    target_profile = torch.stack(baseline_profiles).mean(dim=0).detach()

    results = []
    for item in CHECKPOINTS:
        print(f"\n[{item['label']}]")
        if item["kind"] == "baseline":
            feats_np = baseline_feats_np
            row = {"label": item["label"], "epoch": "baseline"}
            row.update(summarize_features(feats_np, sigreg, target_profile))
        else:
            model, _, epoch = load_model(item["config"], item["ckpt_dir"])
            feats_np = compute_band_features(model, TEST_DIR, n_samples=20)
            row = {"label": item["label"], "epoch": int(epoch) if epoch is not None else None}
            row.update(summarize_features(feats_np, sigreg, target_profile))
            sigs = compute_attention_signatures(model, n_samples=50)
            row.update(queue_adaptivity(sigs, buffer_size=12))
        results.append(row)
        print(json.dumps(row, indent=2))

    out_json = os.path.join(OUT_DIR, "regularizer_research.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results: {out_json}")


if __name__ == "__main__":
    main()
