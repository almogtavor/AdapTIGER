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


class RMSNorm1d(nn.Module):
    """RMSNorm for (B, C, L) tensors, normalizing over C."""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        rms = x.float().pow(2).mean(dim=1, keepdim=True).add(self.eps).rsqrt()
        return (x * rms).type_as(x) * self.weight[:, None]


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


class SwiGLUFFN(nn.Module):
    """SwiGLU FFN from SFC paper (Eq. 91). Hidden dim = 2 * d_model."""

    def __init__(self, d_model, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or 2 * d_model
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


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

    # Log-compress: raw ranges to -320, std≈87 → EMA dead.
    # Log1p: [-320,0]→[-5.77,0], std≈1.16, preserves relative order.
    bias = -torch.log1p(bias.abs())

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
            RMSNorm1d(d_inner),
        )
        # Cross-attention: 67 queries attend to 321 frequency keys/values
        self.attn = LightCrossAttention(d_inner, n_heads)
        # SwiGLU FFN with residual (SFC paper Eq. 91)
        self.ffn = SwiGLUFFN(d_inner)
        # Learnable band queries
        self.queries = nn.Parameter(torch.randn(n_bands, d_inner) * 0.02)
        # Project from d_inner to separator feature dim
        self.output_proj = nn.Linear(d_inner, d_model)

        # Position bias: learnable, log-compressed at init so P and QK are similar scale.
        # With normalized inputs (RMSNorm), QK scores are bounded → no EMA needed.
        enc_bias, _ = build_position_bias(band_widths, n_freq, n_bands, n_heads)
        self.pos_bias = nn.Parameter(enc_bias)

        # SIGReg: anti key-collapse regularization via rolling buffer.
        # Buffer stores per-sample time-averaged attention patterns so SIGReg
        # measures inter-sample diversity (not intra-sample temporal diversity).
        self._sigreg_loss = None
        self._adaptivity = None
        if sigreg_config is not None:
            from .sigreg import SIGReg
            self.sigreg = SIGReg(**sigreg_config)
            buf_size = 32
            self.buffer_size = buf_size
            self.register_buffer('attn_buffer',
                                 torch.zeros(buf_size, n_heads * n_bands * n_freq))
            self.register_buffer('buffer_ptr', torch.zeros(1, dtype=torch.long))
            self.register_buffer('buffer_full', torch.zeros(1, dtype=torch.bool))
        else:
            self.sigreg = None

    def forward(self, spec_RI):
        """
        Args:
            spec_RI: (B, 2, F, T)
        Returns:
            features: (B, K, d_model, T)
        """
        B, _, Fr, T = spec_RI.shape
        # (B, 2, F, T) → (B*T, 2, F) for Conv1d along frequency
        x = spec_RI.permute(0, 3, 1, 2).reshape(B * T, 2, Fr)
        # Conv1d feature extraction: (B*T, 2, F) → (B*T, d_inner, F)
        x = self.input_proj(x)
        # (B*T, d_inner, F) → (B*T, F, d_inner)
        x = x.transpose(1, 2)
        # Cross-attention + SIGReg on rolling buffer of per-sample attention
        if self.training and self.sigreg is not None:
            out, weights = self.attn(x, self.queries, self.pos_bias, return_weights=True)
            # weights: (B*T, n_heads, K, F)
            # Average over time → per-sample attention pattern
            per_sample = weights.view(B, T, *weights.shape[1:]).mean(dim=1)  # (B, H, K, F)
            per_sample_flat = per_sample.reshape(B, -1)  # (B, H*K*F)

            # SIGReg on current sample + buffer of recent samples
            ptr = int(self.buffer_ptr)
            buf_len = self.buffer_size if self.buffer_full else ptr
            if buf_len >= 4:
                z = torch.cat([per_sample_flat,
                               self.attn_buffer[:buf_len].detach()], dim=0)
                self._sigreg_loss = self.sigreg(z)
            else:
                self._sigreg_loss = None

            # Update buffer (detached)
            self.attn_buffer[ptr] = per_sample_flat[0].detach()
            self.buffer_ptr = (self.buffer_ptr + 1) % self.buffer_size
            if int(self.buffer_ptr) == 0:
                self.buffer_full.fill_(True)

            # Adaptivity proxy: std across sampled time frames
            self._adaptivity = weights.std(dim=0).mean().detach()
        else:
            out = self.attn(x, self.queries, self.pos_bias)
            self._sigreg_loss = None
            self._adaptivity = None
        # SwiGLU FFN with residual (paper Eq. 91: Z = FFN(Z) + Z)
        out = self.ffn(out) + out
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

        # Project separator output to d_inner + normalize so QK scores are bounded.
        self.input_proj = nn.Sequential(
            nn.Linear(d_model, d_inner),
            nn.RMSNorm(d_inner),
        )
        # Cross-attention: 321 freq queries attend to 67 band keys/values
        self.attn = LightCrossAttention(d_inner, n_heads)
        # SwiGLU FFN with residual (SFC paper Eq. 91)
        self.ffn = SwiGLUFFN(d_inner)
        # Learnable frequency queries
        self.queries = nn.Parameter(torch.randn(n_freq, d_inner) * 0.02)
        # Project to mask: 4 = 2 (mag/gate sigmoid) × 2 (real/imag)
        self.output_proj = nn.Linear(d_inner, num_sources * 4)

        # Position bias: learnable, log-compressed at init. No EMA needed
        # because normalized inputs keep QK scores bounded.
        _, dec_bias = build_position_bias(band_widths, n_freq, n_bands, n_heads)
        self.pos_bias = nn.Parameter(dec_bias)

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
        # Project to d_inner + normalize: (B*T, K, d_inner)
        x = self.input_proj(x)
        # Cross-attention: (B*T, F, d_inner)
        out = self.attn(x, self.queries, self.pos_bias)
        # SwiGLU FFN with residual (paper Eq. 91)
        out = self.ffn(out) + out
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
