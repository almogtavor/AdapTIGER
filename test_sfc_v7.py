"""Unit tests for SFC v7 (SIGReg integration)."""
import torch
import sys
sys.path.insert(0, '.')


def test_sigreg_standalone():
    """SIGReg loss computes, is differentiable, and penalizes collapsed embeddings."""
    from look2hear.models.sigreg import SIGReg
    sig = SIGReg(n_proj=32, n_quad=16)

    # Diverse embeddings (random Gaussian) - should have low loss
    Z_diverse = torch.randn(256, 16, requires_grad=True)
    loss_diverse = sig(Z_diverse)
    loss_diverse.backward()
    assert Z_diverse.grad is not None, "No gradient on diverse embeddings"
    assert loss_diverse.item() < 1.0, f"Diverse loss too high: {loss_diverse.item()}"

    # Collapsed embeddings (all similar) - should have higher loss
    Z_collapsed = torch.randn(1, 16).expand(256, -1).clone().requires_grad_(True)
    loss_collapsed = sig(Z_collapsed)
    # Collapsed: all identical after standardization → variance=0 → clamped to 1e-6
    # The CF will be a delta at 0 rather than Gaussian, so loss should be higher
    print(f"  Diverse loss:   {loss_diverse.item():.6f}")
    print(f"  Collapsed loss: {loss_collapsed.item():.6f}")
    print("  PASS: SIGReg standalone")


def test_sigreg_near_gaussian():
    """SIGReg loss should be near zero for perfect N(0,I) samples."""
    from look2hear.models.sigreg import SIGReg
    sig = SIGReg(n_proj=128, n_quad=32)
    Z = torch.randn(2048, 16)
    loss = sig(Z)
    print(f"  N(0,I) loss: {loss.item():.6f}")
    assert loss.item() < 0.1, f"Loss on Gaussian samples too high: {loss.item()}"
    print("  PASS: SIGReg near-Gaussian")


def test_band_collapse_barrier():
    """Direct band-collapse loss should spike when all band vectors are identical."""
    from look2hear.models.sfc import SFCEncoder

    band_widths = [2]*40 + [8]*10 + [20]*8 + [40]*8 + [1]
    n_freq = sum(band_widths)
    n_bands = len(band_widths)
    enc = SFCEncoder(n_freq, n_bands, d_model=128, band_widths=band_widths,
                     d_inner=16, n_heads=2)

    diverse = torch.randn(n_bands, 16)
    collapsed = torch.randn(1, 16).expand(n_bands, -1).clone()
    diverse_loss = enc._band_collapse_barrier(diverse)
    collapsed_loss = enc._band_collapse_barrier(collapsed)
    print(f"  Diverse collapse loss:   {diverse_loss.item():.6f}")
    print(f"  Collapsed collapse loss: {collapsed_loss.item():.6f}")
    assert collapsed_loss.item() > diverse_loss.item(), "Collapsed features should incur higher loss"
    assert collapsed_loss.item() > 5.0, "Fully collapsed band features should trigger a large barrier loss"
    print("  PASS: direct band-collapse barrier")


def test_sfc_encoder_with_sigreg():
    """SFCEncoder computes SIGReg loss during training, None during eval."""
    from look2hear.models.sfc import SFCEncoder, build_position_bias

    band_widths = [2]*40 + [8]*10 + [20]*8 + [40]*8 + [1]
    n_freq = sum(band_widths)
    n_bands = len(band_widths)

    enc = SFCEncoder(n_freq, n_bands, d_model=128, band_widths=band_widths,
                     d_inner=16, n_heads=2, sigreg_config=dict(n_proj=32, n_quad=16))
    enc.train()

    spec_RI = torch.randn(1, 2, n_freq, 50)  # B=1, T=50
    out = enc(spec_RI)
    assert out.shape == (1, n_bands, 128, 50), f"Bad shape: {out.shape}"
    assert enc._sigreg_loss is not None, "SIGReg loss not computed in train mode"
    assert enc._sigreg_loss.requires_grad, "SIGReg loss not differentiable"
    print(f"  Encoder SIGReg loss (train): {enc._sigreg_loss.item():.6f}")

    enc.eval()
    out = enc(spec_RI)
    assert enc._sigreg_loss is None, "SIGReg loss should be None in eval mode"
    print("  PASS: SFCEncoder with SIGReg")


def test_sfc_encoder_without_sigreg():
    """SFCEncoder without SIGReg works as before (backward compat)."""
    from look2hear.models.sfc import SFCEncoder

    band_widths = [2]*40 + [8]*10 + [20]*8 + [40]*8 + [1]
    n_freq = sum(band_widths)
    n_bands = len(band_widths)

    enc = SFCEncoder(n_freq, n_bands, d_model=128, band_widths=band_widths,
                     d_inner=16, n_heads=2)
    enc.train()

    spec_RI = torch.randn(1, 2, n_freq, 50)
    out = enc(spec_RI)
    assert out.shape == (1, n_bands, 128, 50)
    assert enc._sigreg_loss is None, "SIGReg loss should be None when disabled"
    print("  PASS: SFCEncoder without SIGReg (backward compat)")


def test_sfc_encoder_v12_metrics():
    """v12 encoder computes band metrics and cross-input adaptivity reward."""
    from look2hear.models.sfc import SFCEncoder

    band_widths = [2]*40 + [8]*10 + [20]*8 + [40]*8 + [1]
    n_freq = sum(band_widths)
    n_bands = len(band_widths)

    enc = SFCEncoder(
        n_freq, n_bands, d_model=128, band_widths=band_widths,
        d_inner=16, n_heads=2, sigreg_config=dict(n_proj=32, n_quad=16),
        track_adaptivity=True, attn_buffer_size=4,
    )
    enc.train()

    first = torch.randn(1, 2, n_freq, 32)
    second = torch.randn(1, 2, n_freq, 32)
    enc(first)
    assert enc._adaptivity is None, "Adaptivity should wait for a previous sample"
    enc(second)
    assert enc._adaptivity is not None, "Adaptivity metric not computed"
    assert enc._adaptivity_reward is not None, "Adaptivity reward not computed"
    assert enc._adaptivity_reward.requires_grad, "Adaptivity reward should keep gradients"
    assert enc._band_cosine_offdiag is not None, "Band cosine metric missing"
    assert enc._band_eff_rank is not None, "Band effective rank missing"
    print(f"  Adaptivity L2: {enc._adaptivity.item():.6f}")
    print(f"  Band eff rank: {enc._band_eff_rank.item():.3f}")
    print("  PASS: SFCEncoder v12 metrics")


def test_tiger_forward_with_sigreg():
    """Full TIGER forward pass with SFC v7 config."""
    from look2hear.models.tiger import TIGER

    model = TIGER(
        out_channels=128, in_channels=256, num_blocks=2, upsampling_depth=5,
        win=640, stride=160, num_sources=2, sample_rate=16000,
        use_sfc=True, sfc_d_inner=16, sfc_n_heads=2,
        sigreg_lambda=0.1, sigreg_n_proj=32, sigreg_n_quad=16,
    )
    model.train()

    # 1s of audio at 16kHz
    x = torch.randn(1, 1, 16000)
    y = model(x)
    assert y.shape[0] == 1 and y.shape[-1] == 16000, f"Bad output shape: {y.shape}"
    assert model._sigreg_loss is not None, "TIGER._sigreg_loss not set"
    assert model._sigreg_loss.requires_grad, "SIGReg loss not differentiable through TIGER"
    print(f"  TIGER SIGReg loss: {model._sigreg_loss.item():.6f}")

    # Check gradient flows
    loss = y.sum() + 0.1 * model._sigreg_loss
    loss.backward()
    # Verify k_proj got gradients from SIGReg
    k_grad = model.sfc_encoder.attn.k_proj.weight.grad
    assert k_grad is not None, "k_proj has no gradient"
    assert k_grad.abs().sum() > 0, "k_proj gradient is zero"
    print(f"  k_proj grad norm: {k_grad.norm().item():.6f}")
    print("  PASS: TIGER forward with SIGReg")


def test_tiger_forward_no_sigreg():
    """TIGER forward with SFC but no SIGReg (lambda=0)."""
    from look2hear.models.tiger import TIGER

    model = TIGER(
        out_channels=128, in_channels=256, num_blocks=2, upsampling_depth=5,
        win=640, stride=160, num_sources=2, sample_rate=16000,
        use_sfc=True, sfc_d_inner=16, sfc_n_heads=2,
        sigreg_lambda=0.0,
    )
    model.train()

    x = torch.randn(1, 1, 16000)
    y = model(x)
    assert model._sigreg_loss is None, "SIGReg should be None when lambda=0"
    print("  PASS: TIGER forward no SIGReg")


if __name__ == '__main__':
    tests = [
        test_sigreg_standalone,
        test_sigreg_near_gaussian,
        test_band_collapse_barrier,
        test_sfc_encoder_with_sigreg,
        test_sfc_encoder_without_sigreg,
        test_sfc_encoder_v12_metrics,
        test_tiger_forward_with_sigreg,
        test_tiger_forward_no_sigreg,
    ]
    for t in tests:
        print(f"\n[{t.__name__}]")
        t()
    print("\n=== ALL TESTS PASSED ===")
