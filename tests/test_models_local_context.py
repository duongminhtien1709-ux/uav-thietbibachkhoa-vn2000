"""Model v2 (Drawing #21): local-context PhenoPhysSpectralNet must be weight-compatible with v1
and much less dependent on the inference tile size."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rgb_to_m3m_pipeline"))
from models import build_model  # noqa: E402


def _smooth_input(seed: int = 0, size: int = 256) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    low = torch.rand(1, 3, size // 8, size // 8, generator=g)
    x = torch.nn.functional.interpolate(low, size=size, mode="bilinear", align_corners=False) * 0.5
    return (x + 0.1 * torch.rand(1, 3, size, size, generator=g)).clamp(0, 1)


def test_same_parameters_and_strict_load():
    v1 = build_model("phenophys_lite", 16)
    v2 = build_model("phenophys_local", 16)
    assert list(v1.state_dict().keys()) == list(v2.state_dict().keys())
    assert sum(p.numel() for p in v1.parameters()) == sum(p.numel() for p in v2.parameters())
    v2.load_state_dict(v1.state_dict(), strict=True)


def test_output_shape_odd_size():
    m = build_model("phenophys_local", 8).eval()
    with torch.no_grad():
        y = m(torch.rand(1, 3, 100, 140))
    assert y.shape == (1, 4, 100, 140)
    assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0


def test_tile_independence_better_than_v1():
    torch.manual_seed(0)
    v1 = build_model("phenophys_lite", 16).eval()
    # make global SE matter: random non-trivial weights
    with torch.no_grad():
        for p in v1.parameters():
            p.add_(0.05 * torch.randn_like(p))
    v2 = build_model("phenophys_local", 16).eval()
    v2.load_state_dict(v1.state_dict())
    x = _smooth_input(size=256)
    diffs = []
    with torch.no_grad():
        for m in (v1, v2):
            full = m(x)[0, :, 32:96, 32:96]
            tile = m(x[:, :, :128, :128])[0, :, 32:96, 32:96]
            diffs.append(float((full - tile).abs().mean()))
    assert diffs[1] < diffs[0], diffs


def test_v1_arch_unchanged():
    torch.manual_seed(1)
    a = build_model("phenophys_lite", 8).eval()
    b = build_model("phenophys_lite", 8).eval()
    b.load_state_dict(a.state_dict())
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(a(x), b(x))
    assert all(getattr(mod, "cell", 0) == 0 for mod in a.modules())
    assert all(getattr(mod, "window", 0) == 0 for mod in a.modules())
