"""Side tests for candidate band regularizers.

These tests do not modify training code. They are meant to answer:
- what does SIGReg catch?
- what does the top-k collapse barrier catch?
- what does a distance-aware smoothness loss catch?
"""

import math
import random
import sys

import numpy as np
import torch

sys.path.insert(0, ".")


def l_sigreg(sample_feats, n_proj=128, n_quad=32):
    from look2hear.models.sigreg import SIGReg

    sig = SIGReg(n_proj=n_proj, n_quad=n_quad)
    return sig(sample_feats)


def l_topk(sample_feats, top_frac=0.05, eps=1e-4):
    z = torch.nn.functional.normalize(sample_feats, dim=-1)
    gram = z @ z.transpose(0, 1)
    n_bands = gram.shape[0]
    eye = torch.eye(n_bands, device=gram.device, dtype=torch.bool)
    offdiag = gram[~eye]
    penalties = -torch.log1p(-(offdiag.square()).clamp(max=1.0 - eps) + eps)
    k = max(1, math.ceil(top_frac * penalties.numel()))
    topk_vals, _ = torch.topk(penalties, k=k, largest=True)
    return topk_vals.mean()


def cosine_distance_profile(sample_feats):
    z = torch.nn.functional.normalize(sample_feats, dim=-1)
    gram = z @ z.transpose(0, 1)
    n_bands = gram.shape[0]
    profile = []
    for dist in range(1, n_bands):
        vals = []
        for i in range(n_bands - dist):
            vals.append(gram[i, i + dist])
        profile.append(torch.stack(vals).mean())
    return torch.stack(profile)


def l_smooth(sample_feats, target_profile):
    profile = cosine_distance_profile(sample_feats)
    monotonic_violation = torch.relu(profile[1:] - profile[:-1]).mean()
    return torch.mean((profile - target_profile.to(profile.device)) ** 2) + monotonic_violation


def make_smooth_chain(n_bands=67, dim=48, noise=0.02):
    t = torch.linspace(0, 2 * math.pi, n_bands)
    base = torch.stack(
        [
            torch.cos(t),
            torch.sin(t),
            torch.cos(2 * t),
            torch.sin(2 * t),
        ],
        dim=1,
    )
    proj = torch.randn(base.shape[1], dim)
    feats = base @ proj + noise * torch.randn(n_bands, dim)
    return feats


def test_regularizer_roles():
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)

    chain = make_smooth_chain()
    shuffled = chain[torch.randperm(chain.shape[0])]
    collapsed = torch.randn(1, chain.shape[1]).expand(chain.shape[0], -1).clone()
    gaussian = torch.randn_like(chain)

    target_profile = cosine_distance_profile(chain).detach()

    sig_chain = l_sigreg(chain).item()
    sig_shuffled = l_sigreg(shuffled).item()
    sig_collapsed = l_sigreg(collapsed).item()
    sig_gaussian = l_sigreg(gaussian).item()

    topk_chain = l_topk(chain).item()
    topk_shuffled = l_topk(shuffled).item()
    topk_collapsed = l_topk(collapsed).item()
    topk_gaussian = l_topk(gaussian).item()

    smooth_chain = l_smooth(chain, target_profile).item()
    smooth_shuffled = l_smooth(shuffled, target_profile).item()
    smooth_collapsed = l_smooth(collapsed, target_profile).item()
    smooth_gaussian = l_smooth(gaussian, target_profile).item()

    print("SIGReg")
    print(f"  smooth chain: {sig_chain:.6f}")
    print(f"  shuffled:     {sig_shuffled:.6f}")
    print(f"  collapsed:    {sig_collapsed:.6f}")
    print(f"  gaussian:     {sig_gaussian:.6f}")
    print("Top-k barrier")
    print(f"  smooth chain: {topk_chain:.6f}")
    print(f"  shuffled:     {topk_shuffled:.6f}")
    print(f"  collapsed:    {topk_collapsed:.6f}")
    print(f"  gaussian:     {topk_gaussian:.6f}")
    print("Smoothness loss")
    print(f"  smooth chain: {smooth_chain:.6f}")
    print(f"  shuffled:     {smooth_shuffled:.6f}")
    print(f"  collapsed:    {smooth_collapsed:.6f}")
    print(f"  gaussian:     {smooth_gaussian:.6f}")

    # SIGReg and top-k should both strongly reject full collapse.
    assert sig_collapsed > sig_chain
    assert sig_collapsed > sig_gaussian
    assert topk_collapsed > topk_chain
    assert topk_collapsed > topk_gaussian

    # SIGReg and top-k are mostly permutation-insensitive.
    assert abs(sig_chain - sig_shuffled) < 0.05
    assert abs(topk_chain - topk_shuffled) < 0.2

    # Smoothness should prefer the ordered chain over a band permutation.
    assert smooth_chain < smooth_shuffled
    assert smooth_chain < smooth_collapsed
    print("PASS: regularizer roles are separated as expected")


if __name__ == "__main__":
    test_regularizer_roles()
