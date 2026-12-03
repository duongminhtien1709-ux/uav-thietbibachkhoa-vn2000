"""Tests for rgb_to_m3m_pipeline/virtual_ms_from_rgb.py (Architecture Drawing #20)."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import tifffile
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rgb_to_m3m_pipeline"))
import virtual_ms_from_rgb as v  # noqa: E402


def _fake_predictor(rgb):
    # deterministic "spectral" mapping on whatever grid it receives
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return np.stack([0.8 * g, 0.7 * r, 0.5 * (r + g) / 2 + 0.1, 0.3 + 0.4 * g - 0.2 * r], -1).astype(np.float32)


def _make_jpg(path, w=640, h=480):
    rng = np.random.default_rng(0)
    img = (rng.random((h, w, 3)) * 255).astype(np.uint8)
    im = Image.fromarray(img)
    exif = Image.Exif()
    exif[271] = "DJI"
    exif[272] = "FC6310R"
    ifd = exif.get_ifd(0x8769)
    ifd[37386] = 8.8
    ifd[41989] = 24
    gps = exif.get_ifd(0x8825)
    gps[1], gps[2] = "N", (21.0, 2.0, 3.5)
    gps[3], gps[4] = "E", (105.0, 50.0, 10.25)
    im.save(path, exif=exif, quality=95)
    return img


def test_naming():
    assert v.output_prefix("/a/DJI_20261128082736_0295_D.JPG") == "DJI_20261128082736_0295"
    assert v.output_prefix("DJI_0001.JPG") == "DJI_0001"
    outs = [os.path.basename(p) for p in v.output_paths("x/DJI_0001.JPG", "o")]
    assert outs == ["DJI_0001_MS_G.TIF", "DJI_0001_MS_R.TIF", "DJI_0001_MS_RE.TIF", "DJI_0001_MS_NIR.TIF"]


def test_gsd_phantom4rtk():
    # P4RTK: f=8.8 mm, 13.2x8.8 mm sensor, 5472x3648 -> GSD(cm) ~ H/36.5
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "DJI_0001.JPG")
        _make_jpg(p)
        g = v.estimate_gsd_cm(p, 5472, 3648, altitude_m=45.6)
        assert g == pytest.approx(1.25, rel=0.03)


def test_guided_upsample_keeps_grid_and_mean():
    rng = np.random.default_rng(1)
    guide = rng.random((400, 600)).astype(np.float32)
    ms_low = np.full((200, 300, 4), 0.3, np.float32)
    out = v.guided_upsample(ms_low, guide, r_low=2, eps=1e-3)
    assert out.shape == (400, 600, 4)
    assert np.allclose(out, 0.3, atol=1e-4)  # constant band stays constant


def test_predict_full_res_same_size():
    rgb = np.random.default_rng(2).random((300, 500, 3)).astype(np.float32)
    out = v.predict_full_res(rgb, _fake_predictor, scale=0.5)
    assert out.shape == (300, 500, 4)
    ref = _fake_predictor(rgb)
    assert abs(float(out.mean()) - float(ref.mean())) < 0.01


def test_process_frame_writes_4_bands_with_metadata(tmp_path):
    src = tmp_path / "DJI_0001.JPG"
    _make_jpg(str(src))
    r = v.process_frame(str(src), str(tmp_path / "out"), _fake_predictor, gsd_cm=1.5, model_gsd_cm=3.0)
    outs = v.output_paths(str(src), str(tmp_path / "out"))
    for p in outs:
        arr = tifffile.imread(p)
        assert arr.shape == (480, 640) and arr.dtype == np.uint16
    assert r["width"] == 640 and r["height"] == 480
    assert (tmp_path / "out" / "DJI_0001.JPG").exists()  # RGB copied next to the bands
    if shutil.which("exiftool"):
        o = subprocess.run(["exiftool", "-s3", "-n", "-Model", "-GPSLatitude", "-BandName", "-CentralWavelength",
                            "-FocalLength", outs[3]], capture_output=True, text=True).stdout.split()
        assert o[0] == "FC6310R"
        assert float(o[1]) == pytest.approx(21.0 + 2 / 60 + 3.5 / 3600, abs=1e-6)
        assert o[2] == "NIR" and o[3] == "860"
        assert float(o[4]) == pytest.approx(8.8)
