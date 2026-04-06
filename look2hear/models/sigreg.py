"""
SIGReg: Sketched-Isotropic-Gaussian Regularizer.

Prevents representation collapse by matching embeddings to an isotropic
Gaussian via random 1D projections and the Epps-Pulley test statistic.

Reference: LeWorldModel (2025), Appendix A.
"""

import torch
import torch.nn as nn


class SIGReg(nn.Module):
    def __init__(self, n_proj=64, n_quad=32, t_min=0.2, t_max=4.0):
        super().__init__()
        self.n_proj = n_proj
        t = torch.linspace(t_min, t_max, n_quad)
        self.register_buffer('t', t)
        self.register_buffer('dt', torch.tensor((t_max - t_min) / (n_quad - 1)))
        self.register_buffer('phi0', torch.exp(-t ** 2 / 2))
        self.register_buffer('w', torch.exp(-t ** 2 / 2))

    def forward(self, Z):
        """
        Args:
            Z: (N, D) embedding matrix.
        Returns:
            Scalar SIGReg loss.
        """
        N, D = Z.shape

        # Standardize to zero mean, unit variance
        Z = Z - Z.mean(dim=0, keepdim=True)
        std = Z.std(dim=0, keepdim=True).clamp(min=1e-6)
        Z = Z / std

        # Random unit directions on hypersphere
        U = torch.randn(D, self.n_proj, device=Z.device, dtype=Z.dtype)
        U = U / U.norm(dim=0, keepdim=True)

        # Project: (N, M)
        H = Z @ U

        # Epps-Pulley test per projection
        # tH: (Q, N, M)
        tH = self.t[:, None, None] * H[None, :, :]
        phi_real = tH.cos().mean(dim=1)  # (Q, M)
        phi_imag = tH.sin().mean(dim=1)  # (Q, M)

        # |phi_N(t) - phi_0(t)|^2
        sq_diff = (phi_real - self.phi0[:, None]) ** 2 + phi_imag ** 2

        # Weighted trapezoid integration
        T_m = (self.w[:, None] * sq_diff * self.dt).sum(dim=0)  # (M,)

        return T_m.mean()
