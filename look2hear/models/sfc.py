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


class RMSNorm(nn.Module):
    """Fallback RMSNorm for (B, ..., D) tensors when nn.RMSNorm is unavailable."""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x * rms).type_as(x) * self.weight


class LightCrossAttention(nn.Module):
    """Minimal cross-attention with positional bias and optional G1 gating.

    G1 gating (Qiu et al., COLM 2024): a per-head sigmoid gate applied after
    the SDPA output and before out_proj. This breaks the W_V·W_O low-rank
    bottleneck and eliminates attention sinks by letting queries produce
    near-zero output when no useful key exists.
    """

    def __init__(self, d_model, n_heads=1, gated=False):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # G1 gate: per-head elementwise sigmoid gate on SDPA output.
        # Input: x_kv features (input-dependent). Output: (B, n_heads, 1, d_head).
        self.gated = gated
        if gated:
            self.gate_proj = nn.Linear(d_model, d_model, bias=False)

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

        # G1 gate: input-dependent, computed from x_kv (not x_q which is
        # the shared queries parameter and would make the gate static).
        # Mean-pool over kv_len to get a per-head gate: (B, n_heads, 1, d_head).
        if self.gated:
            gate = torch.sigmoid(
                self.gate_proj(x_kv).view(B, -1, self.n_heads, self.d_head)
                    .transpose(1, 2).mean(dim=2, keepdim=True)
            )

        if return_weights:
            # Manual attention to extract weights
            scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)
            if pos_bias is not None:
                scores = scores + pos_bias
            weights = torch.softmax(scores, dim=-1)
            out = torch.matmul(weights, v)
            if self.gated:
                out = out * gate
            out = out.transpose(1, 2).contiguous().view(B, -1, self.d_model)
            return self.out_proj(out), weights
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=pos_bias)
            if self.gated:
                out = out * gate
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
                 d_inner=16, n_heads=1, gated_attention=False,
                 sigreg_config=None,
                 track_adaptivity=True, attn_buffer_size=12,
                 pos_bias_scale_start=1.0, pos_bias_scale_end=1.0,
                 pos_bias_scale_epochs=0,
                 original_sfc_conv2d=False):
        super().__init__()
        self.n_freq = n_freq
        self.n_bands = n_bands
        self.d_inner = d_inner
        self.track_adaptivity = track_adaptivity
        self.schedule_epoch = 0
        self.pos_bias_scale_start = float(pos_bias_scale_start)
        self.pos_bias_scale_end = float(pos_bias_scale_end)
        self.pos_bias_scale_epochs = int(pos_bias_scale_epochs)
        self.original_sfc_conv2d = original_sfc_conv2d

        # Conv2d feature extractor over (F, T).
        if original_sfc_conv2d:
            # Single Conv2d + RMSNorm (SFC paper Eq. 38 exact).
            self.input_conv = nn.Conv2d(2, d_inner, kernel_size=3, padding=1)
            self.input_norm = RMSNorm(d_inner)
        else:
            # 2-layer Conv2d with GELU: more capacity + local freq-time context.
            self.input_conv = nn.Sequential(
                nn.Conv2d(2, d_inner, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(d_inner, d_inner, kernel_size=3, padding=1),
            )
            self.input_norm = RMSNorm(d_inner)
        # Cross-attention: 67 queries attend to 321 frequency keys/values
        self.attn = LightCrossAttention(d_inner, n_heads, gated=gated_attention)
        # SwiGLU FFN with residual (SFC paper Eq. 91)
        self.ffn = SwiGLUFFN(d_inner)
        # Project from d_inner to separator feature dim
        self.output_proj = nn.Linear(d_inner, d_model)

        # Position bias: learnable, log-compressed at init so P and QK are similar scale.
        # With normalized inputs (RMSNorm), QK scores are bounded → no EMA needed.
        enc_bias, _ = build_position_bias(band_widths, n_freq, n_bands, n_heads)
        self.pos_bias = nn.Parameter(enc_bias)

        # Learnable band queries - deterministic SVD init from position bias.
        # SVD of (n_bands, n_freq) bias → top-d_inner left singular vectors give
        # each band a unique direction encoding its prior attention structure.
        bias_2d = enc_bias[0, 0]  # (n_bands, n_freq)
        U, S, _ = torch.linalg.svd(bias_2d, full_matrices=False)
        q_init = U[:, :d_inner]  # (n_bands, d_inner) - directions only
        q_init = q_init * (0.02 / q_init.std())  # rescale to match original init magnitude
        self.queries = nn.Parameter(q_init)
        # Auxiliary losses and metrics.
        self._sigreg_loss = None
        self._band_sigreg_loss = None
        self._band_collapse_loss = None
        self._band_smooth_loss = None
        self._adaptivity_reward = None
        self._adaptivity = None
        self._band_cosine_offdiag = None
        self._band_eff_rank = None
        if sigreg_config is not None:
            from .sigreg import SIGReg
            self.sigreg = SIGReg(**sigreg_config)
        else:
            self.sigreg = None
        if track_adaptivity:
            self.buffer_size = attn_buffer_size
            self.register_buffer(
                "attn_buffer",
                torch.zeros(attn_buffer_size, n_heads * n_bands * n_freq),
            )
            self.register_buffer("buffer_ptr", torch.zeros(1, dtype=torch.long))
            self.register_buffer("buffer_full", torch.zeros(1, dtype=torch.bool))
        else:
            self.buffer_size = 0

    def _buffer_len(self):
        if self.buffer_size == 0:
            return 0
        return self.buffer_size if bool(self.buffer_full.item()) else int(self.buffer_ptr.item())

    def _enqueue_signatures(self, signatures):
        if self.buffer_size == 0:
            return
        ptr = int(self.buffer_ptr.item())
        full = bool(self.buffer_full.item())
        for signature in signatures.detach():
            self.attn_buffer[ptr] = signature
            ptr = (ptr + 1) % self.buffer_size
            if ptr == 0:
                full = True
        self.buffer_ptr.fill_(ptr)
        self.buffer_full.fill_(full)

    def _compute_band_metrics(self, band_feats):
        offdiag_vals = []
        eff_ranks = []
        eye = torch.eye(self.n_bands, device=band_feats.device, dtype=torch.bool)
        for sample_feats in band_feats.detach():
            normed = F.normalize(sample_feats, dim=-1, eps=1e-8)
            cos = normed @ normed.transpose(0, 1)
            offdiag_vals.append(cos.masked_select(~eye).mean())
            singular_vals = torch.linalg.svdvals(sample_feats)
            probs = singular_vals / singular_vals.sum().clamp(min=1e-8)
            eff_ranks.append(torch.exp(-(probs * torch.log(probs + 1e-8)).sum()))
        self._band_cosine_offdiag = torch.stack(offdiag_vals).mean()
        self._band_eff_rank = torch.stack(eff_ranks).mean()

    def _pos_bias_scale(self):
        if self.pos_bias_scale_epochs <= 0:
            return self.pos_bias_scale_end
        progress = min(max(float(self.schedule_epoch), 0.0) / float(self.pos_bias_scale_epochs), 1.0)
        return self.pos_bias_scale_start + (self.pos_bias_scale_end - self.pos_bias_scale_start) * progress

    def _band_collapse_barrier(self, sample_feats):
        """Log-barrier on all pairwise cosine similarities (pushes toward 0)."""
        z = F.normalize(sample_feats, dim=-1, eps=1e-8)
        gram = z @ z.transpose(0, 1)
        eye = torch.eye(self.n_bands, device=gram.device, dtype=torch.bool)
        offdiag_sq = gram.masked_select(~eye).pow(2)
        penalties = -torch.log((1.0 - offdiag_sq).clamp(min=1e-4))
        return penalties.mean()

    def _band_smoothness_loss(self, sample_feats):
        """Penalise sharp jumps between adjacent entries in each row of the
        cosine-similarity matrix.  For row i the loss is
        sum_j |cos(i,j-1) - 2*cos(i,j) + cos(i,j+1)|  (second-derivative).
        Positions whose 3-column window touches the diagonal are excluded."""
        z = F.normalize(sample_feats, dim=-1, eps=1e-8)
        gram = z @ z.transpose(0, 1)
        K = self.n_bands
        second_deriv = gram[:, :-2] - 2 * gram[:, 1:-1] + gram[:, 2:]
        # second_deriv[i, j] uses gram columns j, j+1, j+2.
        # Exclude where the diagonal (column i) falls in that window.
        rows = torch.arange(K, device=gram.device).unsqueeze(1)      # (K, 1)
        cols = torch.arange(K - 2, device=gram.device).unsqueeze(0)  # (1, K-2)
        mask = (cols != rows) & (cols + 1 != rows) & (cols + 2 != rows)
        return second_deriv[mask].abs().mean()

    def forward(self, spec_RI):
        """
        Args:
            spec_RI: (B, 2, F, T)
        Returns:
            features: (B, K, d_model, T)
        """
        B, _, Fr, T = spec_RI.shape
        # Conv2d over (F, T): (B, 2, F, T) → (B, d_inner, F, T)
        x = self.input_conv(spec_RI)
        # (B, d_inner, F, T) → (B*T, F, d_inner) for cross-attention
        x = x.permute(0, 3, 2, 1).reshape(B * T, Fr, self.d_inner)
        x = self.input_norm(x)
        self._sigreg_loss = None
        self._band_sigreg_loss = None
        self._band_collapse_loss = None
        self._band_smooth_loss = None
        self._adaptivity_reward = None
        self._adaptivity = None
        self._band_cosine_offdiag = None
        self._band_eff_rank = None

        pos_bias = self.pos_bias * self._pos_bias_scale()
        need_attn_signatures = self.training and self.track_adaptivity
        if need_attn_signatures:
            out, weights = self.attn(x, self.queries, pos_bias, return_weights=True)
        else:
            out = self.attn(x, self.queries, pos_bias)
        # SwiGLU FFN with residual (paper Eq. 91: Z = FFN(Z) + Z)
        out = self.ffn(out) + out
        band_feats = out.view(B, T, self.n_bands, self.d_inner).mean(dim=1)  # (B, K, d_inner)

        if self.training:
            self._compute_band_metrics(band_feats)
            self._band_collapse_loss = torch.stack(
                [self._band_collapse_barrier(sample_feats) for sample_feats in band_feats]
            ).mean()
            self._band_smooth_loss = torch.stack(
                [self._band_smoothness_loss(sample_feats) for sample_feats in band_feats]
            ).mean()
            if self.sigreg is not None:
                self._band_sigreg_loss = torch.stack(
                    [self.sigreg(sample_feats) for sample_feats in band_feats]
                ).mean()
                self._sigreg_loss = self._band_sigreg_loss

            if need_attn_signatures:
                per_sample = weights.view(B, T, *weights.shape[1:]).mean(dim=1)  # (B, H, K, F)
                per_sample_flat = per_sample.reshape(B, -1)  # (B, H*K*F)
                buf_len = self._buffer_len()
                if buf_len > 0:
                    buffer_mean = self.attn_buffer[:buf_len].mean(dim=0, keepdim=True)
                    delta = per_sample_flat - buffer_mean.detach()
                    scale = float(per_sample_flat.shape[-1]) ** 0.5
                    self._adaptivity_reward = delta.norm(dim=-1).mean() / scale
                    self._adaptivity = self._adaptivity_reward.detach()
                self._enqueue_signatures(per_sample_flat)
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
                 d_inner=16, n_heads=1, gated_attention=False):
        super().__init__()
        self.n_freq = n_freq
        self.n_bands = n_bands
        self.d_inner = d_inner
        self.num_sources = num_sources

        # Project separator output to d_inner + normalize so QK scores are bounded.
        self.input_proj = nn.Sequential(
            nn.Linear(d_model, d_inner),
            nn.RMSNorm(d_inner) if hasattr(nn, "RMSNorm") else RMSNorm(d_inner),
        )
        # Cross-attention: 321 freq queries attend to 67 band keys/values
        self.attn = LightCrossAttention(d_inner, n_heads, gated=gated_attention)
        # SwiGLU FFN with residual (SFC paper Eq. 91)
        self.ffn = SwiGLUFFN(d_inner)
        # Project to mask: 4 = 2 (mag/gate sigmoid) × 2 (real/imag)
        self.output_proj = nn.Linear(d_inner, num_sources * 4)

        # Position bias: learnable, log-compressed at init. No EMA needed
        # because normalized inputs keep QK scores bounded.
        _, dec_bias = build_position_bias(band_widths, n_freq, n_bands, n_heads)
        self.pos_bias = nn.Parameter(dec_bias)

        # Learnable frequency queries - deterministic SVD init from position bias.
        # SVD of (n_freq, n_bands) bias → top-d_inner left singular vectors give
        # each freq bin a unique direction encoding its prior attention structure.
        bias_2d = dec_bias[0, 0]  # (n_freq, n_bands)
        U, S, _ = torch.linalg.svd(bias_2d, full_matrices=False)
        q_init = U[:, :d_inner]  # (n_freq, d_inner) - directions only
        q_init = q_init * (0.02 / q_init.std())  # rescale to match original init magnitude
        self.queries = nn.Parameter(q_init)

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
