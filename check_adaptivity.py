#!/usr/bin/env python3
"""Quick adaptivity check: how much do SFC attention weights vary across inputs?

Usage: python check_adaptivity.py <checkpoint_dir> [config_path]
  e.g. python check_adaptivity.py Experiments/checkpoint/TIGER-SFC-3s-198083
"""
import contextlib, io, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import yaml
import look2hear.models

N_SAMPLES = 20  # test samples to check

def load_model(config_path, ckpt_dir):
    with open(config_path) as f:
        conf = yaml.safe_load(f)
    cls = getattr(look2hear.models, conf["audionet"]["audionet_name"])
    with contextlib.redirect_stdout(io.StringIO()):
        model = cls(sample_rate=conf["datamodule"]["data_config"]["sample_rate"],
                     **conf["audionet"]["audionet_config"])
    ckpt = torch.load(os.path.join(ckpt_dir, "last.ckpt"), map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    cleaned = {k.replace("audio_model.", "").replace("model.", ""): v for k, v in state.items()}
    model.load_state_dict(cleaned, strict=True)
    model.eval()
    return model, ckpt.get("epoch", "?")

def get_attention_weights(model, audio):
    """Return attention weights (K, F) for one audio input."""
    enc = model.sfc_encoder
    with torch.no_grad():
        x = audio.view(-1, audio.shape[-1])
        spec = torch.stft(x, n_fft=model.win, hop_length=model.stride,
                          window=torch.hann_window(model.win).type(x.type()),
                          return_complex=True)
        spec_RI = torch.stack([spec.real, spec.imag], dim=1)
        B, _, Fr, T = spec_RI.shape
        x = spec_RI.permute(0, 3, 1, 2).reshape(B * T, 2, Fr)
        x = enc.input_proj(x)
        x = x.transpose(1, 2)
        attn = enc.attn
        q = attn.q_proj(enc.queries.unsqueeze(0).expand(B * T, -1, -1))
        q = q.view(B * T, -1, attn.n_heads, attn.d_head).transpose(1, 2)
        k = attn.k_proj(x).view(B * T, -1, attn.n_heads, attn.d_head).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (attn.d_head ** 0.5)
        # Scale bias to match QK magnitude (same as model forward)
        qk_std = scores.std()
        bias_scale = qk_std / (enc.pos_bias.std() + 1e-6)
        scores = scores + enc.pos_bias * bias_scale
        w = torch.softmax(scores, dim=-1).mean(dim=(0, 1))
    return w.numpy()

def main():
    ckpt_dir = sys.argv[1]
    config_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ckpt_dir, "conf.yml")
    if not os.path.isfile(config_path):
        config_path = "configs/tiger-sfc-3s.yml"

    model, epoch = load_model(config_path, ckpt_dir)
    print(f"Checkpoint: {ckpt_dir}  epoch={epoch}")

    # Load test audio
    test_dir = "DataPreProcess/EchoSet/test"
    manifest = os.path.join(test_dir, "mix.json")
    import torchaudio
    with open(manifest) as f:
        entries = json.load(f)

    all_w = []
    for i in range(min(N_SAMPLES, len(entries))):
        wav, sr = torchaudio.load(entries[i][0])
        wav = wav[:1, :int(16000 * 3.0)].unsqueeze(0)
        all_w.append(get_attention_weights(model, wav))

    all_w = np.stack(all_w)  # (N, K, F)
    std_w = all_w.std(axis=0)  # (K, F)
    mean_w = all_w.mean(axis=0, keepdims=True)
    centered = all_w - mean_w

    # Cross-input adaptivity metrics
    adapt_per_band = np.sqrt((centered ** 2).mean(axis=2)).mean(axis=0)  # (K,)
    adapt_score = np.sqrt((centered ** 2).mean(axis=(1, 2))).mean()
    adapt_max = adapt_per_band.max()
    adapt_top10 = np.sort(adapt_per_band)[-10:].mean()

    # QK vs bias magnitude
    enc = model.sfc_encoder
    bias = enc.pos_bias.detach().numpy().squeeze()
    bias_range = bias.max() - bias.min()

    print(f"  adaptivity_l2_mean  = {adapt_score:.6f}")
    print(f"  adaptivity_l2_max   = {adapt_max:.6f}")
    print(f"  adaptivity_l2_top10 = {adapt_top10:.6f}")
    print(f"  attention_std_mean  = {std_w.mean():.6f}")
    print(f"  bias_range       = {bias_range:.3f}")
    print(f"  ratio (top10/bias) = {adapt_top10/bias_range:.4f}")
    print(f"  VERDICT: {'ADAPTIVE' if adapt_top10 > 0.005 else 'NOT ADAPTIVE (bias dominates)'}")

if __name__ == "__main__":
    main()
