"""Unit & integration tests for Option 3 Sentinel-2 anti-stripe anchor (Architecture Drawing #22)."""
import json
import os
import sys

import cv2
import numpy as np
import pytest
import rasterio
import tifffile
from PIL import Image
from rasterio.transform import from_origin

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rgb_to_m3m_pipeline"))
import sentinel2_anchor as s2a  # noqa: E402
import virtual_ms_from_rgb as vms  # noqa: E402


def _make_anchor(h=12, w=12, x0=584000.0, y1=1040200.0, clear_frac=0.98, day_diff=1):
    # Create spatially varying 10 m grid with sharp jumps across adjacent 10 m cells (realistic bund/canopy)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    left = xx < (w // 2)
    top = yy < (h // 2)
    g = np.where(left, 0.09, 0.14)
    r = np.where(left, 0.06, 0.15)
    re = np.where(top, 0.24, 0.19)
    nir = np.where(left, 0.48, 0.26) * np.where(top, 1.05, 0.85)
    bands = np.stack([g, r, re, nir], axis=-1).astype(np.float32)
    clear = np.ones((h, w), dtype=bool)
    if clear_frac < 1.0:
        n_bad = int(round((1.0 - clear_frac) * h * w))
        clear.ravel()[:n_bad] = False
    return s2a.S2AnchorGrid(
        bands=bands, clear=clear, crs="EPSG:32648", x0=x0, y1=y1, res_m=10.0,
        scene_date="2026-12-20", flight_date="2026-12-20", day_diff=day_diff,
        clear_fraction=clear_frac, scale_mode="m3m",
    )


def test_decode_s2_l2a_dn_boa_offset_guard():
    raw = np.array([[0, 600, 2600]], dtype=np.uint16)
    # Earth Search COG already applied -1000 offset -> must NOT subtract 0.1 again!
    dec_applied = s2a.decode_s2_l2a_dn(raw, boa_offset_applied=True, processing_baseline="05.13")
    assert np.isnan(dec_applied[0, 0])
    assert dec_applied[0, 1] == pytest.approx(0.06, abs=1e-4)
    assert dec_applied[0, 2] == pytest.approx(0.26, abs=1e-4)

    # Raw Copernicus baseline >= 04.00 JP2 (offset NOT yet applied) -> must subtract 1000
    raw_pb = np.array([[0, 1600, 3600]], dtype=np.uint16)
    dec_raw = s2a.decode_s2_l2a_dn(raw_pb, boa_offset_applied=False, processing_baseline="05.13")
    assert np.isnan(dec_raw[0, 0])
    assert dec_raw[0, 1] == pytest.approx(0.06, abs=1e-4)
    assert dec_raw[0, 2] == pytest.approx(0.26, abs=1e-4)


def test_select_anchor_strategy_3_tiers():
    s_a = s2a.select_anchor_strategy(clear_fraction=0.95, day_diff=2, stage_preset="ck3_booting")
    assert s_a.mode == "s2_10m_smooth" and s_a.block_m == 10.0 and s_a.blend == 1.0 and s_a.iters == 2

    s_b = s2a.select_anchor_strategy(clear_fraction=0.82, day_diff=6, stage_preset="ck3_booting")
    assert s_b.mode == "s2_30m_soft" and s_b.block_m == 30.0 and 0.5 <= s_b.blend <= 0.8

    s_c = s2a.select_anchor_strategy(clear_fraction=0.40, day_diff=9, stage_preset="ck4_ripening")
    assert s_c.mode == "stage_preset_fallback"

    s_n = s2a.select_anchor_strategy(clear_fraction=0.40, day_diff=9, stage_preset="none")
    assert s_n.mode == "none"


def test_smooth_ratio_eliminates_10m_stripes_and_conserves_mean():
    anc = _make_anchor(h=10, w=10)
    # 400x400 UAV pixels spanning 4x4 Sentinel-2 cells (40 m x 40 m -> 0.1 m/px)
    h, w = 400, 400
    rng = np.random.default_rng(7)
    # Realistic fine-scale leaf/row texture where Red & NIR vary independently (so NDVI varies per leaf!)
    row_wave = np.sin(np.linspace(0, 40 * np.pi, w))[None, :]
    base = np.array([0.11, 0.11, 0.20, 0.30], np.float32)
    noise = 1.0 + 0.05 * rng.standard_normal((h, w, 4))
    noise[..., 1] -= 0.06 * row_wave
    noise[..., 3] += 0.08 * row_wave
    pred = np.clip(base[None, None, :] * noise.astype(np.float32), 0.02, 0.95)

    gx = np.linspace(3.0, 7.0, w, endpoint=False, dtype=np.float32)[None, :].repeat(h, axis=0)
    gy = np.linspace(3.0, 7.0, h, endpoint=False, dtype=np.float32)[:, None].repeat(w, axis=1)
    col_i, row_i = np.floor(gx).astype(np.int32), np.floor(gy).astype(np.int32)
    cid = row_i * 1000 + col_i
    valid = np.ones((h, w), dtype=bool)

    # Naive Nearest baseline (exact per-10m-cell ratio -> blocky stripes on 10m cell borders!)
    r_near = np.clip((anc.bands + 0.015) / (base[None, None, :] + 0.015), 0.35, 2.8)
    out_near = np.clip(pred * r_near[row_i, col_i], 0, 1)
    nd_near = (out_near[..., 3] - out_near[..., 1]) / (out_near[..., 3] + out_near[..., 1] + 1e-6)
    seam_near = s2a.measure_seam_ratio(nd_near, cid, valid)

    # Smooth Ratio Modulation (anti-stripe!)
    strat = s2a.select_anchor_strategy(1.0, 0)
    out_sm = s2a.apply_smooth_ratio_anchor(pred, gx, gy, anc, strat, valid=valid)
    nd_sm = (out_sm[..., 3] - out_sm[..., 1]) / (out_sm[..., 3] + out_sm[..., 1] + 1e-6)
    seam_sm = s2a.measure_seam_ratio(nd_sm, cid, valid)

    assert seam_near > 1.8, f"Expected blocky Nearest seam > 1.8, got {seam_near:.2f}"
    assert seam_sm < 1.10, f"Expected smooth ratio seam ~1.0, got {seam_sm:.2f}"

    # Verify 10 m cell means match S2 anchor on interior cells (4..6)
    for row in (4, 5):
        for col in (4, 5):
            m = (row_i == row) & (col_i == col)
            err = np.abs(out_sm[m].mean(axis=0) - anc.bands[row, col]).max()
            assert err < 0.03, f"10m mean conservation drift too high at ({row},{col}): {err:.4f}"


def test_stage_preset_fallback_multiplicative_only_and_smooth():
    h, w = 200, 200
    ms = np.zeros((h, w, 4), np.float32)
    # Top half: bare water/mud (NDVI ~ -0.05); Bottom half: green rice canopy (NDVI ~ 0.65)
    ms[:100, :] = [0.12, 0.14, 0.14, 0.13]
    ms[100:, :] = [0.10, 0.08, 0.22, 0.38]

    out, info = s2a.apply_stage_preset_fallback(ms, "ck4_ripening", scale_mode="m3m")
    assert info["applied"] is True
    # Bare mud/water (top away from transition) must stay essentially untouched (no additive shift!)
    assert np.allclose(out[:70, :], ms[:70, :], atol=1e-3)
    # Canopy (bottom) shifted smoothly toward CK4 ripening target (~0.145, 0.140, 0.255, 0.330)
    canopy_med = np.median(out[130:, :], axis=(0, 1))
    assert canopy_med[1] > 0.12 and canopy_med[3] < 0.36
    # BOA scale mode scales target down by ~1.35x
    out_boa, _ = s2a.apply_stage_preset_fallback(ms, "ck3_booting", scale_mode="boa", m3m_scale=1.35)
    assert float(np.median(out_boa[130:, :, 3])) < float(np.median(ms[130:, :, 3]))


def test_anchor_grid_roundtrip_npz_and_geotiff(tmp_path):
    anc = _make_anchor(h=8, w=8)
    npz_p = str(tmp_path / "anc.npz")
    s2a.save_anchor_grid(anc, npz_p)
    anc2 = s2a.load_anchor_grid(npz_p)
    assert np.allclose(anc2.bands, anc.bands)
    assert anc2.crs == anc.crs and anc2.scene_date == anc.scene_date

    tif_p = str(tmp_path / "s2.tif")
    with rasterio.open(
        tif_p, "w", driver="GTiff", height=8, width=8, count=4, dtype="uint16",
        crs="EPSG:32648", transform=from_origin(anc.x0, anc.y1, 10.0, 10.0),
    ) as dst:
        dst.write(np.rint(anc.bands.transpose(2, 0, 1) * 10000.0).astype(np.uint16))
    anc3 = s2a.load_s2_geotiff(tif_p, flight_date="2026-12-20", scene_date="2026-12-19", scale_mode="boa")
    assert anc3.day_diff == 1 and np.allclose(anc3.bands, anc.bands, atol=1e-3)


def test_anchor_orthomosaic_tiled_zero_seams_and_4_vis(tmp_path):
    anc = _make_anchor(h=10, w=10, x0=584000.0, y1=1040200.0, clear_frac=1.0, day_diff=0)
    # Build a 500x500 orthomosaic (0.1 m/px -> 50 m x 50 m inside anchor [20..70 m]), tiled at 200x200!
    H, W = 500, 500
    rng = np.random.default_rng(11)
    tex = 1.0 + 0.06 * rng.standard_normal((H, W, 4))
    base = np.array([0.11, 0.10, 0.21, 0.30], np.float32)
    ortho = np.clip(base[None, None, :] * tex.astype(np.float32), 0.02, 0.95)
    in_tif = str(tmp_path / "ortho_in.tif")
    out_tif = str(tmp_path / "ortho_anchored.tif")
    with rasterio.open(
        in_tif, "w", driver="GTiff", height=H, width=W, count=4, dtype="float32",
        crs="EPSG:32648", transform=from_origin(584020.0, 1040180.0, 0.1, 0.1),
    ) as dst:
        dst.write(ortho.transpose(2, 0, 1))

    rep = s2a.anchor_orthomosaic(
        [in_tif], out_tif, anchor=anc, scale_mode="m3m", tile_size=200, export_vis=True,
    )
    assert rep["anchor_mode"] == "s2_10m_smooth"
    assert rep["seam_ratio_10m"] < 1.10
    assert os.path.isfile(out_tif) and os.path.isfile(rep["report_json"])
    for vn in ("NDVI", "NDRE", "GNDVI", "OSAVI"):
        assert os.path.isfile(rep["vi_paths"][vn])
    # Verify ZERO tile boundary discontinuity at row/col = 200 and 400!
    with rasterio.open(out_tif) as src:
        arr = src.read().transpose(1, 2, 0)
        assert arr.shape == (H, W, 4)
        jump_200 = float(np.abs(arr[:, 200, 3] - arr[:, 199, 3]).mean())
        jump_in = float(np.abs(arr[:, 150, 3] - arr[:, 149, 3]).mean())
        assert jump_200 < jump_in * 1.25


def test_virtual_ms_from_rgb_with_option3_anchor_and_fallback(tmp_path):
    # Create an RGB JPG positioned directly inside our Sóc Trăng anchor grid
    # UTM 48N (584050, 1040150) -> WGS84 (~105.76528 E, 9.40861 N)
    from pyproj import Transformer
    lon, lat = Transformer.from_crs("EPSG:32648", "EPSG:4326", always_xy=True).transform(584050.0, 1040150.0)

    def _deg_to_dms(val):
        val = abs(val)
        d = int(val)
        m = int((val - d) * 60)
        s = (val - d - m / 60.0) * 3600.0
        return (float(d), float(m), float(s))

    src = str(tmp_path / "DJI_0001.JPG")
    rng = np.random.default_rng(3)
    img = (rng.uniform(0.2, 0.7, (320, 400, 3)) * 255).astype(np.uint8)
    im = Image.fromarray(img)
    exif = Image.Exif()
    exif[271], exif[272] = "DJI", "FC6310R"
    ifd = exif.get_ifd(0x8769)
    ifd[37386], ifd[41989], ifd[36867] = 8.8, 24, "2026:12:20 09:30:00"
    gps = exif.get_ifd(0x8825)
    gps[1], gps[2] = "N", _deg_to_dms(lat)
    gps[3], gps[4] = "E", _deg_to_dms(lon)
    im.save(src, exif=exif, quality=95)

    def _fake_pred(rgb):
        return np.stack([
            np.full(rgb.shape[:2], 0.10, np.float32),
            np.full(rgb.shape[:2], 0.08, np.float32),
            np.full(rgb.shape[:2], 0.20, np.float32),
            np.full(rgb.shape[:2], 0.32, np.float32),
        ], axis=-1)

    anc = _make_anchor(h=12, w=12, x0=584000.0, y1=1040200.0, clear_frac=0.98, day_diff=1)
    r_s2 = vms.process_frame(
        src, str(tmp_path / "out_s2"), _fake_pred, gsd_cm=10.0, model_gsd_cm=10.0,
        use_exiftool=False, s2_anchor=anc, stage_preset="ck3_booting",
    )
    assert r_s2["anchor_mode"] == "s2_10m_smooth"
    assert "gndvi_mean" in r_s2 and "osavi_mean" in r_s2
    nir_out = tifffile.imread(str(tmp_path / "out_s2" / "DJI_0001_MS_NIR.TIF"))
    assert nir_out.shape == (320, 400) and nir_out.dtype == np.uint16

    # Cloudy fallback -> stage_preset_fallback (CK4 ripening)
    r_fb = vms.process_frame(
        src, str(tmp_path / "out_fb"), _fake_pred, gsd_cm=10.0, model_gsd_cm=10.0,
        use_exiftool=False, s2_anchor=None, stage_preset="ck4_ripening",
    )
    assert r_fb["anchor_mode"] == "stage_preset_fallback"
    assert r_fb["mean_R"] > 0.11  # pulled up from 0.08 toward CK4 ripening red ~0.14
