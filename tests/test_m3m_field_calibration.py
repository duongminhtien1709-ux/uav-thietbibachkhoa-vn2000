"""Unit tests for the Stage-1 field training / Stage-2 calibration pipeline (no real data needed)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rgb_to_m3m_pipeline"))
pytest.importorskip("cv2")
pytest.importorskip("tifffile")
torch = pytest.importorskip("torch")

from m3m_field_dataset import _patch_grid, _vignetting_map, discover_shots  # noqa: E402
from calibrate_stage2 import apply_calibration, fit_cross, fit_per_band, masked_metrics, predict_tiled  # noqa: E402


def test_discover_pairs_by_sequence_even_if_timestamps_differ(tmp_path):
    # DJI writes RGB and MS of the same capture with timestamps 1 s apart
    for n in ("DJI_20261024094117_0290_D.JPG", "DJI_20261024094118_0290_MS_G.TIF", "DJI_20261024094118_0290_MS_R.TIF",
              "DJI_20261024094118_0290_MS_RE.TIF", "DJI_20261024094118_0290_MS_NIR.TIF",
              "DJI_20261024094120_0291_D.JPG"):  # incomplete capture -> dropped
        (tmp_path / n).write_bytes(b"")
    shots = discover_shots(str(tmp_path))
    assert len(shots) == 1 and shots[0].seq == 290 and set(shots[0].band_paths) == {"G", "R", "RE", "NIR"}


def test_vignetting_is_one_at_center_and_grows_outward():
    meta = {"VignettingData": "-0.000036895, 1.339990e-06, -3.580996e-09, 5.901682e-12, -4.384228e-15, 1.239666e-18",
            "CalibratedOpticalCenterX": "50", "CalibratedOpticalCenterY": "40"}
    v = _vignetting_map(meta, (80, 100))
    assert abs(v[40, 50] - 1.0) < 1e-6 and v[0, 0] > v[40, 50]


def test_patch_grid_respects_valid_mask():
    valid = np.zeros((600, 600), bool)
    valid[:300, :300] = True
    assert _patch_grid(valid, 256, 128) == [(0, 0)]


def test_per_band_and_cross_calibration_recover_linear_distortion():
    rng = np.random.default_rng(0)
    G = rng.uniform(0.02, 0.6, (20000, 4))
    gain, off = np.array([0.8, 1.2, 0.9, 1.3]), np.array([0.02, -0.01, 0.03, -0.02])
    P = (G - off) / gain + rng.normal(0, 0.002, G.shape)
    pb = fit_per_band(P, G)
    np.testing.assert_allclose(np.array(pb["gain_offset"])[:, 0], gain, rtol=0.02)
    for cal in (pb, fit_cross(P, G, lam=1e-6)):
        assert np.abs(apply_calibration(P, cal) - G).mean() < 0.005


def test_masked_metrics_perfect_prediction():
    rng = np.random.default_rng(1)
    gt = rng.uniform(0.05, 0.5, (32, 32, 4)).astype(np.float32)
    m = masked_metrics(gt, gt, np.ones((32, 32), bool))
    assert m["R2_mean"] > 0.999 and m["NDVI_MAE"] < 1e-6 and m["SAM_deg"] < 0.01


def test_predict_tiled_covers_whole_image():
    class Echo(torch.nn.Module):
        def forward(self, x):
            return torch.cat([x, x[:, :1]], 1)
    rgb = np.random.default_rng(2).uniform(0, 1, (300, 420, 3)).astype(np.float32)
    out = predict_tiled(Echo(), rgb, torch.device("cpu"), tile=128, overlap=32)
    np.testing.assert_allclose(out[..., :3], rgb, atol=1e-4)
