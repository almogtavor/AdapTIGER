"""
Spectral Feature Compression (SFC) encoder/decoder for TIGER.

Adapted from: https://github.com/b-sigpro/spectral-feature-compression
Paper: "Input-Adaptive Spectral Feature Compression by Sequence Modeling
        for Source Separation" (Saijo & Bando, IEEE TASLP 2026)

Minimal cross-attention variant: no FFN, no Conv2d. TIGER's separator
(MSA + F³A) provides the non-linear processing and cross-band attention
that the full SFC architecture includes in its encoder/decoder.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LightCrossAttention(nn.Module):
    """Minimal cross-attention with positional bias. No FFN."""

    def __init__(self, d_model, n_heads=1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x_kv, x_q, pos_bias=None, return_weights=False):
        """
        Args:
            x_kv: (B, kv_len, d_model)
            x_q:  (B, q_len, d_model) or (q_len, d_model) for shared queries
            pos_bias: (1, n_heads, q_len, kv_len)
            return_weights: if True, return (output, attn_weights)
        """
        B = x_kv.shape[0]
        if x_q.dim() == 2:
            x_q = x_q.unsqueeze(0).expand(B, -1, -1)

        q = self.q_proj(x_q).view(B, -1, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x_kv).view(B, -1, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x_kv).view(B, -1, self.n_heads, self.d_head).transpose(1, 2)

        if return_weights:
            # Manual attention to extract weights
            scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)
            if pos_bias is not None:
                scores = scores + pos_bias
            weights = torch.softmax(scores, dim=-1)
            out = torch.matmul(weights, v)
            out = out.transpose(1, 2).contiguous().view(B, -1, self.d_model)
            return self.out_proj(out), weights
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=pos_bias)
            out = out.transpose(1, 2).contiguous().view(B, -1, self.d_model)
            return self.out_proj(out)


def build_position_bias(band_widths, n_freq, n_bands, n_heads):
    """Build position bias from TIGER band widths.

    Each query (band) has high affinity to freq bins inside its band
    and linearly decaying affinity outside.

    Returns:
        encoder_bias: (1, n_heads, n_bands, n_freq)
        decoder_bias: (1, n_heads, n_freq, n_bands)
    """
    bias = torch.zeros(1, 1, n_bands, n_freq)
    start = 0
    for k in range(n_bands):
        w = int(band_widths[k])
        end = start + w
        center = (start + end) / 2.0
        half_bw = w / 2.0 + 1.0
        f = torch.arange(n_freq, dtype=torch.float32)
        inside = (f >= start) & (f < end)
        left = f < start
        right = f >= end
        bias[0, 0, k, inside] = -(f[inside] - center).abs() / half_bw
        bias[0, 0, k, left] = f[left] - start
        bias[0, 0, k, right] = (end - 1) - f[right]
        start = end

    # No clamp — EMA scaling in forward() normalizes P to match QK magnitude.
    # The raw P values encode relative band structure (center vs edge vs outside),
    # and the EMA scale factor adjusts the absolute magnitude dynamically.

    encoder_bias = bias.expand(1, n_heads, n_bands, n_freq).clone()
    decoder_bias = encoder_bias.permute(0, 1, 3, 2).contiguous()
    return encoder_bias, decoder_bias


class SFCEncoder(nn.Module):
    """Compress F freq bins → K bands via cross-attention.

    Replaces TIGER's 67 per-band BN (GroupNorm + Conv1d) modules.

    Input:  spec_RI (B, 2, F, T)
    Output: (B, K, d_model, T) for the separator
    """

    def __init__(self, n_freq, n_bands, d_model, band_widths,
                 d_inner=16, n_heads=1, sigreg_config=None):
        super().__init__()
        self.n_freq = n_freq
        self.n_bands = n_bands
        self.d_inner = d_inner

        # Conv1d feature extractor: creates input-dependent features per freq bin.
        # Paper uses Conv2D; we use Conv1d along frequency (equivalent per-frame).
        self.input_proj = nn.Sequential(
            nn.Conv1d(2, d_inner, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_inner, d_inner, kernel_size=3, padding=1),
            nn.GroupNorm(1, d_inner),  # normalize features so QK scores stay bounded
        )
        # Cross-attention: 67 queries attend to 321 frequency keys/values
        self.attn = LightCrossAttention(d_inner, n_heads)
        # Learnable band queries
        self.queries = nn.Parameter(torch.randn(n_bands, d_inner) * 0.02)
        # Project from d_inner to separator feature dim
        self.output_proj = nn.Linear(d_inner, d_model)

        # Position bias: learnable, scaled at runtime to match QK magnitude via EMA.
        # No arbitrary clamp — instead we normalize P to have similar std to QK scores,
        # so neither dominates regardless of d_inner or training stage.
        enc_bias, _ = build_position_bias(band_widths, n_freq, n_bands, n_heads)
        self.pos_bias = nn.Parameter(enc_bias)
        self.register_buffer('_qk_ema', torch.tensor(0.1))

        # SIGReg: anti key-collapse regularization (LeWorldModel paper)
        self._sigreg_loss = None
        if sigreg_config is not None:
            from .sigreg import SIGReg
            self.sigreg = SIGReg(**sigreg_config)
        else:
            self.sigreg = None

    def forward(self, spec_RI):
        """
        Args:
            spec_RI: (B, 2, F, T)
        Returns:
            features: (B, K, d_model, T)
        """
        B, _, F, T = spec_RI.shape
        # (B, 2, F, T) → (B*T, 2, F) for Conv1d along frequency
        x = spec_RI.permute(0, 3, 1, 2).reshape(B * T, 2, F)
        # Conv1d feature extraction: (B*T, 2, F) → (B*T, d_inner, F)
        x = self.input_proj(x)
        # (B*T, d_inner, F) → (B*T, F, d_inner)
        x = x.transpose(1, 2)
        # Estimate QK magnitude and scale bias to match (no grad, cheap sample)
        with torch.no_grad():
            q_s = self.attn.q_proj(self.queries.unsqueeze(0))
            k_s = self.attn.k_proj(x[:1])
            qk_std = (q_s @ k_s.transpose(-1, -2)).std() / (self.attn.d_head ** 0.5)
            if self.training:
                self._qk_ema.lerp_(qk_std, 0.01)
        bias_scale = self._qk_ema / (self.pos_bias.detach().std() + 1e-6)
        scaled_bias = self.pos_bias * bias_scale
        # Cross-attention with optional weight extraction for SIGReg
        if self.training and self.sigreg is not None:
            out, weights = self.attn(x, self.queries, scaled_bias, return_weights=True)
            # SIGReg on attention weights across time frames:
            # weights: (B*T, n_heads, K, F) — sample time frames, flatten K*F per frame
            n_frames = weights.shape[0]
            n_sample = min(16, n_frames)
            idx = torch.randperm(n_frames, device=x.device)[:n_sample]
            # (n_sample, n_heads, K, F) → (n_sample, n_heads*K*F)
            w_sample = weights[idx].reshape(n_sample, -1)
            self._sigreg_loss = self.sigreg(w_sample)
        else:
            out = self.attn(x, self.queries, scaled_bias)
            self._sigreg_loss = None
        # Project to d_model: (B*T, K, d_model)
        out = self.output_proj(out)
        # Reshape to separator format: (B, K, d_model, T)
        return out.view(B, T, self.n_bands, -1).permute(0, 2, 3, 1)


class SFCDecoder(nn.Module):
    """Decompress K bands → F freq bins via cross-attention.

    Replaces TIGER's 67 per-band mask (PReLU + Conv1d) modules.

    Input:  separator output (B, K, d_model, T)
    Output: mask_real, mask_imag each (B, num_sources, F, T)
    """

    def __init__(self, n_freq, n_bands, d_model, num_sources, band_widths,
                 d_inner=16, n_heads=1):
        super().__init__()
        self.n_freq = n_freq
        self.n_bands = n_bands
        self.d_inner = d_inner
        self.num_sources = num_sources

        # Project separator output to d_inner
        self.input_proj = nn.Linear(d_model, d_inner)
        # Cross-attention: 321 freq queries attend to 67 band keys/values
        self.attn = LightCrossAttention(d_inner, n_heads)
        # Learnable frequency queries
        self.queries = nn.Parameter(torch.randn(n_freq, d_inner) * 0.02)
        # Project to mask: 4 = 2 (mag/gate sigmoid) × 2 (real/imag)
        self.output_proj = nn.Linear(d_inner, num_sources * 4)

        # Position bias: learnable, scaled via EMA to match QK magnitude.
        _, dec_bias = build_position_bias(band_widths, n_freq, n_bands, n_heads)
        self.pos_bias = nn.Parameter(dec_bias)
        self.register_buffer('_qk_ema', torch.tensor(0.1))

    def forward(self, sep_output):
        """
        Args:
            sep_output: (B, K, d_model, T)
        Returns:
            mask_real: (B, num_sources, F, T)
            mask_imag: (B, num_sources, F, T)
        """
        B, K, D, T = sep_output.shape
        # (B, K, d_model, T) → (B, T, K, d_model) → (B*T, K, d_model)
        x = sep_output.permute(0, 3, 1, 2).reshape(B * T, K, D)
        # Project to d_inner: (B*T, K, d_inner)
        x = self.input_proj(x)
        # Scale bias to match QK magnitude via EMA
        with torch.no_grad():
            q_s = self.attn.q_proj(self.queries.unsqueeze(0))
            k_s = self.attn.k_proj(x[:1])
            qk_std = (q_s @ k_s.transpose(-1, -2)).std() / (self.attn.d_head ** 0.5)
            if self.training:
                self._qk_ema.lerp_(qk_std, 0.01)
        bias_scale = self._qk_ema / (self.pos_bias.detach().std() + 1e-6)
        # Cross-attention: (B*T, F, d_inner)
        out = self.attn(x, self.queries, self.pos_bias * bias_scale)
        # Project to masks: (B*T, F, num_sources*4)
        out = self.output_proj(out)
        # Reshape: (B, T, F, num_sources*4) → (B, num_sources*4, F, T)
        out = out.view(B, T, self.n_freq, -1).permute(0, 3, 2, 1)

        # Sigmoid gating (same as TIGER's per-band masks)
        out = out.view(B, 2, 2, self.num_sources, self.n_freq, T)
        mask = out[:, 0] * torch.sigmoid(out[:, 1])  # (B, 2, num_src, F, T)
        mask_real = mask[:, 0]  # (B, num_src, F, T)
        mask_imag = mask[:, 1]

        # Sum-normalize across sources (same as TIGER)
        mask_real = mask_real - (mask_real.sum(1, keepdim=True) - 1) / self.num_sources
        mask_imag = mask_imag - mask_imag.sum(1, keepdim=True) / self.num_sources
        return mask_real, mask_imag
