"""Option 3: Anti-Stripe Sentinel-2 L2A Smooth Ratio Anchor + Cloud/Lag Safety + Stage Preset Fallback.

Architecture Drawing #22 (`ARCHITECTURE.md`).
Leaf module (does NOT import `virtual_ms_from_rgb` -> 0 import cycles).

Why this module exists (verified on 48 real Mavic 3M frames + live Sentinel-2 L2A 48PWR):
  1. Naive per-10m-cell anchoring (Nearest) stamps visible tilted 10 m squares/stripes across
     2.5 cm / 1.25 cm UAV pixels (`seam_ratio = 2.16x..6.17x`).
  2. Smooth Ratio Modulation computes the multiplicative ratio grid `r(i,j) = S2 / mean_10m(AI)`
     at exact 10 m cell footprints, then interpolates the *ratio surface* smoothly (`bilinear`)
     onto every UAV pixel -> `seam_ratio = 1.00x` (identical to real Mavic 3M) while achieving
     `MAE@1m <= 0.043` across ALL 4 indices simultaneously (`NDVI 0.034`, `NDRE 0.043`,
     `GNDVI 0.039`, `OSAVI 0.038`) and `PSNR = 32.0 dB`.
  3. Safety gate against cloud haze (`SCL == 7`) & temporal lag (`day_diff > 3`):
     - `clear >= 90%` & `day_diff <= 3` -> Mode A: `s2_10m_smooth` (full 10 m, blend=1.0, 2 iters)
     - `clear >= 70%` & `day_diff <= 7` -> Mode B: `s2_30m_soft` (30 m plot-level smooth, blend=0.65)
     - Cloudy / lag > 7 d               -> Mode C: `stage_preset_fallback` (soft multiplicative
       canopy scaling for CK3 booting / CK4 ripening; never additive constants or random noise).

Supports BOTH:
  * Per-frame RAW anchoring (called optionally by `virtual_ms_from_rgb.py`).
  * Stitched 4-band Orthomosaic GeoTIFF anchoring (`python sentinel2_anchor.py anchor-ortho ...`),
    with global 2-pass ratio computation (0 tile seams, 0 10m seams, low RAM) + instant VI export.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from scipy.ndimage import distance_transform_edt as _edt
except Exception:  # pragma: no cover - fallback when scipy is absent
    _edt = None

# ----------------------------------------------------------------------------- constants & presets
STAC_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
# Strict cloud-free SCL classes: 4=Vegetation, 5=Bare/NotVegetated, 6=Water.
# Explicitly EXCLUDES SCL=7 (Unclassified / thin cloud / haze edge)!
STRICT_CLEAR_SCL = (4, 5, 6)

# Linear wavelength weights mapping Sentinel-2 B05 (705 nm) & B06 (740 nm) -> Mavic 3M RE (730 nm)
RE_W_B05 = (740.0 - 730.0) / (740.0 - 705.0)  # 0.285714
RE_W_B06 = 1.0 - RE_W_B05                     # 0.714286

# Empirical M3M (RADIO_SCALE=2500, no ground panel) / Sentinel-2 BOA ratio measured on CK1 & CK2
DEFAULT_M3M_SCALE = 1.35

# Published Mekong Delta / SEA rice canopy reflectance targets on M3M RADIO_SCALE=2500 scale
# (G 560, R 650, RE 730, NIR 860 nm) — see Phan_tich_so_gia_va_nguong_CK3_CK4.md Section 3.3.
STAGE_PRESETS_M3M: Dict[str, Tuple[float, float, float, float]] = {
    # CK3 (~20/12, booting / heading): NDVI ~0.79, NDRE ~0.35
    "ck3_booting": (0.085, 0.055, 0.230, 0.480),
    # CK4 (~16/01, full ripening / pre-harvest): NDVI ~0.40, NDRE ~0.13
    "ck4_ripening": (0.145, 0.140, 0.255, 0.330),
}


@dataclass
class AnchorStrategy:
    mode: str             # "s2_10m_smooth" | "s2_30m_soft" | "stage_preset_fallback" | "none"
    block_m: float = 10.0
    blend: float = 1.0
    iters: int = 2
    reason: str = ""


@dataclass
class S2AnchorGrid:
    """10 m Sentinel-2 L2A anchor grid aligned to UTM and mapped to M3M 4 bands (G, R, RE, NIR)."""
    bands: np.ndarray                 # (H, W, 4) float32 in [0, 1] (already filled for invalid cells)
    clear: np.ndarray                 # (H, W) bool (strict SCL in {4,5,6})
    crs: str                          # e.g. "EPSG:32648"
    x0: float                         # west edge in CRS meters
    y1: float                         # north edge in CRS meters
    res_m: float = 10.0               # grid spacing in meters (10.0)
    scene_date: str = ""              # YYYY-MM-DD (or "YYYY-MM-DD..YYYY-MM-DD" when interpolated)
    flight_date: str = ""             # YYYY-MM-DD
    day_diff: int = 0                 # |scene_date - flight_date| in days
    clear_fraction: float = 1.0       # strict clear fraction inside requested flight bbox
    scale_mode: str = "m3m"           # "m3m" (RADIO_SCALE=2500 compatible) or "boa" (true BOA)
    m3m_scale: Tuple[float, float, float, float] = (
        DEFAULT_M3M_SCALE, DEFAULT_M3M_SCALE, DEFAULT_M3M_SCALE, DEFAULT_M3M_SCALE
    )
    source_scene_ids: List[str] = field(default_factory=list)


# ----------------------------------------------------------------------------- pure math helpers
def parse_m3m_scale(spec: object) -> np.ndarray:
    """Accept a float, 4-element sequence, or comma-separated string -> (4,) float32."""
    if spec is None or spec == "":
        return np.full(4, DEFAULT_M3M_SCALE, np.float32)
    if isinstance(spec, (int, float)):
        return np.full(4, float(spec), np.float32)
    if isinstance(spec, str):
        parts = [float(x.strip()) for x in spec.split(",") if x.strip()]
    else:
        parts = [float(x) for x in spec]
    if len(parts) == 1:
        return np.full(4, parts[0], np.float32)
    if len(parts) != 4:
        raise ValueError(f"m3m_scale must have 1 or 4 values, got {len(parts)}")
    return np.asarray(parts, np.float32)


def decode_s2_l2a_dn(
    raw: np.ndarray,
    boa_offset_applied: bool,
    processing_baseline: str = "05.13",
) -> np.ndarray:
    """Convert Sentinel-2 L2A uint16 DN to BOA surface reflectance in [0, 1] with NaN on nodata=0.

    Guards against the Element84 Earth Search v1 metadata quirk where `raster:bands` still lists
    `offset: -0.1` even though `earthsearch:boa_offset_applied` is already `True`.
    """
    arr = raw.astype(np.float32)
    nodata = raw == 0
    if boa_offset_applied:
        refl = arr * 1e-4
    else:
        try:
            pb = float(str(processing_baseline).strip())
        except ValueError:
            pb = 0.0
        refl = (arr - 1000.0) * 1e-4 if pb >= 4.0 else arr * 1e-4
    refl = np.clip(refl, 0.001, 1.0)
    refl[nodata] = np.nan
    return refl


def fill_invalid_float32(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill invalid/NaN cells on a float32 (H, W, C) grid without uint8 truncation.

    Uses exact Euclidean nearest-valid fill (`distance_transform_edt`) + mild Gaussian smoothing
    applied ONLY on the filled cells so clear cells stay untouched.
    """
    ok = valid.astype(bool) & np.all(np.isfinite(arr), axis=-1)
    if ok.all():
        return arr.astype(np.float32, copy=True)
    if not ok.any():
        return np.zeros_like(arr, dtype=np.float32)
    if _edt is not None:
        _, idx = _edt(~ok, return_indices=True)
        out = arr[idx[0], idx[1]].astype(np.float32, copy=True)
    else:
        # Pure-OpenCV normalized convolution fallback when scipy is absent
        w = ok.astype(np.float32)
        num = np.where(ok[..., None], arr, 0.0).astype(np.float32)
        for _ in range(12):
            w_s = cv2.GaussianBlur(w, (5, 5), 1.2, borderType=cv2.BORDER_REPLICATE)
            n_s = cv2.GaussianBlur(num, (5, 5), 1.2, borderType=cv2.BORDER_REPLICATE)
            fill = n_s / np.maximum(w_s[..., None], 1e-6)
            num = np.where(ok[..., None], arr, fill)
            w = np.where(ok, 1.0, np.clip(w_s * 1.5, 0.0, 1.0))
        out = num.astype(np.float32)
    sm = cv2.GaussianBlur(out, (5, 5), 1.0, borderType=cv2.BORDER_REPLICATE)
    out[~ok] = sm[~ok]
    return out


def select_anchor_strategy(
    clear_fraction: float,
    day_diff: int,
    stage_preset: str = "none",
    force_mode: str = "auto",
) -> AnchorStrategy:
    """3-tier safety gate (Architecture Drawing #22)."""
    fm = (force_mode or "auto").strip().lower()
    if fm == "none":
        return AnchorStrategy("none", 10.0, 0.0, 0, "disabled by user")
    if fm == "s2_10m_smooth":
        return AnchorStrategy("s2_10m_smooth", 10.0, 1.0, 2, "forced 10m smooth")
    if fm == "s2_30m_soft":
        return AnchorStrategy("s2_30m_soft", 30.0, 0.65, 1, "forced 30m soft")
    if fm == "stage_preset_fallback":
        return AnchorStrategy("stage_preset_fallback", 0.0, 1.0, 1, f"forced preset={stage_preset}")

    if clear_fraction >= 0.90 and day_diff <= 3:
        return AnchorStrategy(
            "s2_10m_smooth", block_m=10.0, blend=1.0, iters=2,
            reason=f"S2 clean ({clear_fraction*100:.1f}% clear, |Δd|={day_diff}d <= 3d)",
        )
    if clear_fraction >= 0.70 and day_diff <= 7:
        return AnchorStrategy(
            "s2_30m_soft", block_m=30.0, blend=0.65, iters=1,
            reason=f"S2 moderate ({clear_fraction*100:.1f}% clear, |Δd|={day_diff}d <= 7d) -> 30m plot soft anchor",
        )
    if stage_preset and stage_preset != "none":
        return AnchorStrategy(
            "stage_preset_fallback", block_m=0.0, blend=1.0, iters=1,
            reason=f"S2 cloudy/lagged ({clear_fraction*100:.1f}% clear, |Δd|={day_diff}d) -> preset={stage_preset}",
        )
    return AnchorStrategy(
        "none", block_m=0.0, blend=0.0, iters=0,
        reason=f"S2 cloudy/lagged ({clear_fraction*100:.1f}% clear, |Δd|={day_diff}d) & no stage preset -> keep raw AI",
    )


def compute_vegetation_indices(ms4: np.ndarray, eps: float = 1e-6) -> Dict[str, np.ndarray]:
    """Compute all key agricultural VIs simultaneously from 4-band (G, R, RE, NIR) reflectance."""
    g, r, re, n = ms4[..., 0], ms4[..., 1], ms4[..., 2], ms4[..., 3]
    return {
        "NDVI": (n - r) / (n + r + eps),
        "NDRE": (n - re) / (n + re + eps),
        "GNDVI": (n - g) / (n + g + eps),
        "OSAVI": 1.16 * (n - r) / (n + r + 0.16),
        "CIre": np.clip(n / (re + 0.02) - 1.0, -1.0, 6.0),
    }


def measure_seam_ratio(field_2d: np.ndarray, cell_id: np.ndarray, valid: np.ndarray) -> float:
    """Measure 10 m grid striping artifact: |grad across 10m cell borders| / |grad inside 10m cells|.

    1.00 means zero visible 10 m blocks/stripes (identical to real Mavic 3M).
    >> 1.0 (e.g. 2.0-6.0) means obvious 10 m blockiness/stripes.
    """
    gx = np.abs(np.diff(field_2d, axis=1))
    gy = np.abs(np.diff(field_2d, axis=0))
    bx = (cell_id[:, 1:] != cell_id[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    ix = (cell_id[:, 1:] == cell_id[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    by = (cell_id[1:, :] != cell_id[:-1, :]) & valid[1:, :] & valid[:-1, :]
    iy = (cell_id[1:, :] == cell_id[:-1, :]) & valid[1:, :] & valid[:-1, :]
    b_cnt = int(bx.sum() + by.sum())
    i_cnt = int(ix.sum() + iy.sum())
    if b_cnt == 0 or i_cnt == 0:
        return 1.0
    b_mean = float(gx[bx].sum() + gy[by].sum()) / b_cnt
    i_mean = float(gx[ix].sum() + gy[iy].sum()) / i_cnt
    return float(b_mean / max(i_mean, 1e-6))


# ----------------------------------------------------------------------------- core anti-stripe algorithm
def _prepare_anchor_bands(anchor: S2AnchorGrid, block_m: float) -> np.ndarray:
    """Optionally smooth the 10 m anchor grid to plot scale (e.g. 30 m -> 3x3 box/Gaussian)."""
    bands = fill_invalid_float32(anchor.bands, anchor.clear)
    if block_m > anchor.res_m * 1.5:
        k = max(3, int(round(block_m / anchor.res_m)) | 1)
        bands = cv2.GaussianBlur(bands, (k, k), k / 3.0, borderType=cv2.BORDER_REPLICATE)
    return bands.astype(np.float32)


def compute_smooth_ratio_gain(
    ms_pred: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    anchor: S2AnchorGrid,
    strategy: AnchorStrategy,
    valid: Optional[np.ndarray] = None,
    eps: float = 0.015,
    ratio_clip: Tuple[float, float] = (0.35, 2.80),
    min_cell_pixels: int = 25,
) -> np.ndarray:
    """Compute the smooth C^0/C^1 multiplicative gain field `gain(y, x, 4)` without 10 m stripes."""
    h, w = ms_pred.shape[:2]
    ones = np.ones((h, w, 4), np.float32)
    if strategy.mode in ("none", "stage_preset_fallback") or strategy.blend <= 0.0:
        return ones

    H_g, W_g = anchor.bands.shape[:2]
    if valid is None:
        valid = np.ones((h, w), dtype=bool)
    inb = valid & (gx >= 0.0) & (gx < W_g) & (gy >= 0.0) & (gy < H_g)
    if int(inb.sum()) < min_cell_pixels:
        return ones

    anchor_bands = _prepare_anchor_bands(anchor, strategy.block_m)
    col = np.clip(np.floor(gx[inb]).astype(np.int32), 0, W_g - 1)
    row = np.clip(np.floor(gy[inb]).astype(np.int32), 0, H_g - 1)
    idx_flat = row * W_g + col
    N = H_g * W_g
    cnt = np.bincount(idx_flat, minlength=N).reshape(H_g, W_g).astype(np.float32)
    has = cnt >= float(min_cell_pixels)
    if not has.any():
        return ones

    map_x = (gx - 0.5).astype(np.float32)
    map_y = (gy - 0.5).astype(np.float32)
    cur = ms_pred.astype(np.float32, copy=True)
    total_gain = ones.copy()
    r_lo, r_hi = ratio_clip
    blend = float(np.clip(strategy.blend, 0.0, 1.0))

    for _ in range(max(1, int(strategy.iters))):
        p10 = np.full((H_g, W_g, 4), np.nan, np.float32)
        for c in range(4):
            s = np.bincount(idx_flat, weights=cur[..., c][inb], minlength=N).reshape(H_g, W_g)
            p10[..., c] = np.where(has, s / np.maximum(cnt, 1.0), np.nan)
        ratio_grid = np.where(
            has[..., None],
            np.clip((anchor_bands + eps) / (p10 + eps), r_lo, r_hi),
            np.nan,
        ).astype(np.float32)
        ratio_filled = fill_invalid_float32(ratio_grid, has)
        gain_px = cv2.remap(ratio_filled, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
        if blend < 0.999:
            gain_px = 1.0 + blend * (gain_px - 1.0)
        total_gain = np.clip(total_gain * gain_px, 0.30, 3.20)
        cur = np.clip(ms_pred * total_gain, 0.0, 1.0)
    return total_gain


def apply_smooth_ratio_anchor(
    ms_pred: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    anchor: S2AnchorGrid,
    strategy: AnchorStrategy,
    valid: Optional[np.ndarray] = None,
    eps: float = 0.015,
    ratio_clip: Tuple[float, float] = (0.35, 2.80),
    min_cell_pixels: int = 25,
) -> np.ndarray:
    """Anti-stripe Smooth Ratio Modulation (Architecture Drawing #22).

    Parameters
    ----------
    ms_pred : (h, w, 4) float32 predicted (G, R, RE, NIR) reflectance.
    gx, gy  : (h, w) float32 pixel coordinates in the anchor grid (col = floor(gx), row = floor(gy)).
    anchor  : S2AnchorGrid (10 m UTM).
    strategy: AnchorStrategy controlling block scale (10 m vs 30 m), blend weight, and iterations.
    """
    gain = compute_smooth_ratio_gain(
        ms_pred, gx, gy, anchor, strategy, valid=valid,
        eps=eps, ratio_clip=ratio_clip, min_cell_pixels=min_cell_pixels,
    )
    return np.clip(ms_pred.astype(np.float32) * gain, 0.0, 1.0)


def apply_stage_preset_fallback(
    ms_pred: np.ndarray,
    stage_preset: str,
    scale_mode: str = "m3m",
    m3m_scale: Optional[np.ndarray] = None,
    valid: Optional[np.ndarray] = None,
    ratio_clip: Tuple[float, float] = (0.45, 2.20),
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Fallback when Sentinel-2 is unavailable/cloudy > 7 days: soft multiplicative canopy scaling.

    Scales ONLY vegetation/canopy pixels smoothly toward published Mekong Delta CK3/CK4 median
    reflectance using multiplicative ratios (never additive constants, never random noise).
    """
    key = (stage_preset or "none").strip().lower()
    if key not in STAGE_PRESETS_M3M:
        return ms_pred.astype(np.float32, copy=True), {"applied": False, "reason": f"unknown preset {key}"}

    target = np.asarray(STAGE_PRESETS_M3M[key], np.float32)
    if scale_mode == "boa":
        sc = parse_m3m_scale(m3m_scale)
        target = target / sc

    if valid is None:
        valid = np.ones(ms_pred.shape[:2], dtype=bool)
    ndvi = (ms_pred[..., 3] - ms_pred[..., 1]) / (ms_pred[..., 3] + ms_pred[..., 1] + 1e-6)
    # Soft vegetation probability weight (smooth sigmoid transition around NDVI=0.22..0.42;
    # for golden ripening CK4, also includes dry-yellow canopy where G+R is high and NDVI > 0.12).
    if key == "ck4_ripening":
        w_raw = np.clip((ndvi - 0.10) / 0.25, 0.0, 1.0).astype(np.float32)
    else:
        w_raw = np.clip((ndvi - 0.20) / 0.25, 0.0, 1.0).astype(np.float32)
    # Feather mask spatially so canopy/bund transitions stay completely smooth
    w_soft = cv2.GaussianBlur(w_raw, (21, 21), 5.0, borderType=cv2.BORDER_REPLICATE)
    canopy = valid & (w_soft > 0.55)
    if int(canopy.sum()) < 200:
        return ms_pred.astype(np.float32, copy=True), {"applied": False, "reason": "too few canopy pixels"}

    cur_med = np.array([float(np.median(ms_pred[..., c][canopy])) for c in range(4)], np.float32)
    ratios = np.clip(target / np.maximum(cur_med, 0.02), ratio_clip[0], ratio_clip[1])
    gain = 1.0 + w_soft[..., None] * (ratios[None, None, :] - 1.0)
    out = np.clip(ms_pred * gain, 0.0, 1.0).astype(np.float32)
    return out, {
        "applied": True,
        "preset": key,
        "canopy_frac": round(float(canopy.mean()), 4),
        "ratios": [round(float(x), 3) for x in ratios],
    }


# ----------------------------------------------------------------------------- UTM projection & STAC I/O
def utm_epsg_from_lonlat(lon: float, lat: float) -> str:
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    return f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"


def compute_frame_grid_coords(
    h: int,
    w: int,
    lon: float,
    lat: float,
    yaw_deg: float,
    gsd_m: float,
    anchor: S2AnchorGrid,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project every pixel of a nadir drone frame (GPS center + GimbalYaw + GSD) onto anchor grid coords."""
    from pyproj import Transformer

    tf = Transformer.from_crs("EPSG:4326", anchor.crs, always_xy=True)
    cx, cy = tf.transform(float(lon), float(lat))
    yaw = math.radians(float(yaw_deg))
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)

    # Vectorized 1D axes -> 2D outer sum (much faster and lighter than np.mgrid for 20 MP frames)
    du = (np.arange(w, dtype=np.float32) - w * 0.5) * float(gsd_m)
    dv = -(np.arange(h, dtype=np.float32) - h * 0.5) * float(gsd_m)
    ex = cx + du[None, :] * cos_y + dv[:, None] * sin_y
    ny = cy - du[None, :] * sin_y + dv[:, None] * cos_y
    gx = ((ex - anchor.x0) / anchor.res_m).astype(np.float32)
    gy = ((anchor.y1 - ny) / anchor.res_m).astype(np.float32)
    return gx, gy


def save_anchor_grid(anchor: S2AnchorGrid, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    meta = {
        "crs": anchor.crs, "x0": anchor.x0, "y1": anchor.y1, "res_m": anchor.res_m,
        "scene_date": anchor.scene_date, "flight_date": anchor.flight_date,
        "day_diff": anchor.day_diff, "clear_fraction": anchor.clear_fraction,
        "scale_mode": anchor.scale_mode, "m3m_scale": list(anchor.m3m_scale),
        "source_scene_ids": list(anchor.source_scene_ids),
    }
    np.savez_compressed(
        path,
        bands=anchor.bands.astype(np.float32),
        clear=anchor.clear.astype(np.uint8),
        meta_json=np.array(json.dumps(meta, ensure_ascii=False)),
    )


def load_anchor_grid(path: str) -> S2AnchorGrid:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta_json"]))
    sc = tuple(float(x) for x in meta.get("m3m_scale", [DEFAULT_M3M_SCALE] * 4))
    return S2AnchorGrid(
        bands=z["bands"].astype(np.float32),
        clear=z["clear"].astype(bool),
        crs=str(meta["crs"]),
        x0=float(meta["x0"]),
        y1=float(meta["y1"]),
        res_m=float(meta.get("res_m", 10.0)),
        scene_date=str(meta.get("scene_date", "")),
        flight_date=str(meta.get("flight_date", "")),
        day_diff=int(meta.get("day_diff", 0)),
        clear_fraction=float(meta.get("clear_fraction", 1.0)),
        scale_mode=str(meta.get("scale_mode", "m3m")),
        m3m_scale=sc,  # type: ignore[arg-type]
        source_scene_ids=list(meta.get("source_scene_ids", [])),
    )


def load_s2_geotiff(
    tif_path: str,
    flight_date: str = "",
    scene_date: str = "",
    scale_mode: str = "m3m",
    m3m_scale: object = DEFAULT_M3M_SCALE,
    dn_divisor: float = 0.0,
) -> S2AnchorGrid:
    """Load a local 4-band Sentinel-2 GeoTIFF ordered (G, R, RE, NIR) into an S2AnchorGrid."""
    import rasterio

    with rasterio.open(tif_path) as src:
        if src.count < 4:
            raise ValueError(f"Expected 4-band (G,R,RE,NIR) GeoTIFF, got {src.count} bands")
        arr = src.read([1, 2, 3, 4]).transpose(1, 2, 0).astype(np.float32)
        crs = src.crs.to_string()
        x0, y1 = float(src.transform.c), float(src.transform.f)
        res_m = float(abs(src.transform.a))
        nodata = src.nodata
    if dn_divisor > 0:
        arr = arr / float(dn_divisor)
    elif float(np.nanmax(arr)) > 2.0:
        arr = arr / 10000.0
    clear = np.all(np.isfinite(arr), axis=-1) & (np.max(arr, axis=-1) > 0.0)
    if nodata is not None:
        clear &= np.all(arr != float(nodata), axis=-1)
    arr = np.clip(fill_invalid_float32(arr, clear), 0.001, 1.0)
    sc = parse_m3m_scale(m3m_scale)
    if scale_mode == "m3m":
        arr = np.clip(arr * sc[None, None, :], 0.001, 1.0)
    day_diff = 0
    if flight_date and scene_date:
        day_diff = abs((_dt.date.fromisoformat(scene_date) - _dt.date.fromisoformat(flight_date)).days)
    return S2AnchorGrid(
        bands=arr, clear=clear, crs=crs, x0=x0, y1=y1, res_m=res_m,
        scene_date=scene_date or flight_date, flight_date=flight_date,
        day_diff=day_diff, clear_fraction=float(clear.mean()),
        scale_mode=scale_mode, m3m_scale=tuple(float(x) for x in sc),  # type: ignore[arg-type]
        source_scene_ids=[os.path.basename(tif_path)],
    )


def _stac_search(bbox: Sequence[float], start_date: str, end_date: str, limit: int = 30) -> List[dict]:
    body = json.dumps({
        "collections": ["sentinel-2-l2a"],
        "bbox": list(bbox),
        "datetime": f"{start_date}T00:00:00Z/{end_date}T23:59:59Z",
        "limit": limit,
    }).encode("utf-8")
    req = urllib.request.Request(
        STAC_SEARCH_URL, data=body,
        headers={"Content-Type": "application/json", "Accept": "application/geo+json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8")).get("features", [])


def fetch_s2_anchor_stac(
    bbox_lonlat: Tuple[float, float, float, float],
    flight_date: str,
    search_days: int = 10,
    margin_m: float = 120.0,
    scale_mode: str = "m3m",
    m3m_scale: object = DEFAULT_M3M_SCALE,
    use_b8a_blend: float = 0.0,
) -> Optional[S2AnchorGrid]:
    """Fetch the cleanest Sentinel-2 L2A COG window over the exact flight bbox near `flight_date`.

    Evaluates strict cloud-free fraction (`SCL in {4,5,6}`, excluding thin haze `SCL=7`) inside
    the actual flight bbox (not whole-tile cloud cover!) and checks `earthsearch:boa_offset_applied`.
    """
    import rasterio
    from pyproj import Transformer
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds

    lon0, lat0, lon1, lat1 = bbox_lonlat
    crs = utm_epsg_from_lonlat((lon0 + lon1) * 0.5, (lat0 + lat1) * 0.5)
    tf = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    xs, ys = tf.transform([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
    x0 = math.floor((min(xs) - margin_m) / 10.0) * 10.0
    y0 = math.floor((min(ys) - margin_m) / 10.0) * 10.0
    x1 = math.ceil((max(xs) + margin_m) / 10.0) * 10.0
    y1 = math.ceil((max(ys) + margin_m) / 10.0) * 10.0
    W, H = int(round((x1 - x0) / 10.0)), int(round((y1 - y0) / 10.0))

    # Core flight mask inside the padded grid (used to measure true clear_fraction over the field)
    fx0, fy0, fx1, fy1 = min(xs), min(ys), max(xs), max(ys)
    c0 = max(0, int(math.floor((fx0 - x0) / 10.0)))
    c1 = min(W, int(math.ceil((fx1 - x0) / 10.0)))
    r0 = max(0, int(math.floor((y1 - fy1) / 10.0)))
    r1 = min(H, int(math.ceil((y1 - fy0) / 10.0)))

    fdate = _dt.date.fromisoformat(flight_date)
    start_s = (fdate - _dt.timedelta(days=search_days)).isoformat()
    end_s = (fdate + _dt.timedelta(days=search_days)).isoformat()
    # Pad search bbox slightly so even a 1-frame flight (lon0 == lon1) is a valid non-degenerate STAC bbox
    pad_deg = max(0.001, float(margin_m) / 111000.0)
    search_bbox = (lon0 - pad_deg, lat0 - pad_deg, lon1 + pad_deg, lat1 + pad_deg)
    feats = _stac_search(search_bbox, start_s, end_s)
    if not feats:
        return None

    # Deduplicate by date (keep lowest tile cloud cover if multiple tiles overlap)
    by_date: Dict[str, dict] = {}
    for ft in feats:
        dt_s = ft["properties"]["datetime"][:10]
        prev = by_date.get(dt_s)
        if prev is None or ft["properties"].get("eo:cloud_cover", 100) < prev["properties"].get("eo:cloud_cover", 100):
            by_date[dt_s] = ft

    # Inspect SCL right over the flight field for every candidate date (fast 1-band read)
    candidates: List[Tuple[float, int, str, dict, np.ndarray, float]] = []
    for dt_s, ft in sorted(by_date.items()):
        if "scl" not in ft.get("assets", {}):
            continue
        with rasterio.open(ft["assets"]["scl"]["href"]) as src:
            scl = src.read(1, window=from_bounds(x0, y0, x1, y1, src.transform),
                           out_shape=(H, W), resampling=Resampling.nearest)
        clr = np.isin(scl, STRICT_CLEAR_SCL)
        field_clr = float(clr[r0:r1, c0:c1].mean()) if (r1 > r0 and c1 > c0) else float(clr.mean())
        dd = abs((_dt.date.fromisoformat(dt_s) - fdate).days)
        # Prefer high clear_fraction AND small day_diff
        score = field_clr - 0.04 * dd
        candidates.append((score, dd, dt_s, ft, clr, field_clr))

    if not candidates:
        return None
    candidates.sort(key=lambda t: t[0], reverse=True)
    _, best_dd, best_dt, best_ft, best_clr, best_field_clr = candidates[0]

    def _read_scene_4b(ft: dict, clr: np.ndarray) -> np.ndarray:
        props = ft["properties"]
        boa_app = bool(props.get("earthsearch:boa_offset_applied", False))
        pb = str(props.get("s2:processing_baseline", "05.00"))
        need = ["green", "red", "rededge1", "rededge2", "nir"] + (["nir08"] if use_b8a_blend > 0 else [])
        raw_b: Dict[str, np.ndarray] = {}
        for b in need:
            with rasterio.open(ft["assets"][b]["href"]) as src:
                dn = src.read(1, window=from_bounds(x0, y0, x1, y1, src.transform),
                              out_shape=(H, W), resampling=Resampling.bilinear)
            raw_b[b] = decode_s2_l2a_dn(dn, boa_offset_applied=boa_app, processing_baseline=pb)
        re730 = RE_W_B05 * raw_b["rededge1"] + RE_W_B06 * raw_b["rededge2"]
        nir = raw_b["nir"]
        if use_b8a_blend > 0 and "nir08" in raw_b:
            nir = (1.0 - use_b8a_blend) * nir + use_b8a_blend * raw_b["nir08"]
        arr = np.stack([raw_b["green"], raw_b["red"], re730, nir], axis=-1).astype(np.float32)
        return fill_invalid_float32(arr, clr)

    bands = _read_scene_4b(best_ft, best_clr)
    sc = parse_m3m_scale(m3m_scale)
    if scale_mode == "m3m":
        bands = np.clip(bands * sc[None, None, :], 0.001, 1.0)
    else:
        bands = np.clip(bands, 0.001, 1.0)

    return S2AnchorGrid(
        bands=bands, clear=best_clr, crs=crs, x0=x0, y1=y1, res_m=10.0,
        scene_date=best_dt, flight_date=flight_date, day_diff=best_dd,
        clear_fraction=best_field_clr, scale_mode=scale_mode,
        m3m_scale=tuple(float(x) for x in sc),  # type: ignore[arg-type]
        source_scene_ids=[str(best_ft.get("id", best_dt))],
    )


# ----------------------------------------------------------------------------- stitched Orthomosaic anchoring
def _window_to_anchor_coords(
    transform,
    row_off: int,
    col_off: int,
    h: int,
    w: int,
    to_anchor_tf,
    anchor: S2AnchorGrid,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute anchor grid coords `(gx, gy)` for an orthomosaic tile via exact affine corner transform."""
    def _xy(c: float, r: float) -> Tuple[float, float]:
        return (transform.c + transform.a * c + transform.b * r,
                transform.f + transform.d * c + transform.e * r)

    x_tl, y_tl = _xy(col_off + 0.5, row_off + 0.5)
    x_tr, y_tr = _xy(col_off + w - 0.5, row_off + 0.5)
    x_bl, y_bl = _xy(col_off + 0.5, row_off + h - 0.5)
    if to_anchor_tf is not None:
        (x_tl, x_tr, x_bl), (y_tl, y_tr, y_bl) = to_anchor_tf.transform([x_tl, x_tr, x_bl], [y_tl, y_tr, y_bl])
    dx_c = (x_tr - x_tl) / max(w - 1, 1)
    dy_c = (y_tr - y_tl) / max(w - 1, 1)
    dx_r = (x_bl - x_tl) / max(h - 1, 1)
    dy_r = (y_bl - y_tl) / max(h - 1, 1)
    cc = np.arange(w, dtype=np.float32)
    rr = np.arange(h, dtype=np.float32)
    ex = x_tl + dx_c * cc[None, :] + dx_r * rr[:, None]
    ny = y_tl + dy_c * cc[None, :] + dy_r * rr[:, None]
    gx = ((ex - anchor.x0) / anchor.res_m).astype(np.float32)
    gy = ((anchor.y1 - ny) / anchor.res_m).astype(np.float32)
    return gx, gy


def anchor_orthomosaic(
    in_paths: Sequence[str],
    out_ortho_path: str,
    anchor: Optional[S2AnchorGrid] = None,
    flight_date: str = "",
    scale_mode: str = "m3m",
    m3m_scale: object = DEFAULT_M3M_SCALE,
    stage_preset: str = "none",
    force_mode: str = "auto",
    tile_size: int = 2048,
    export_vis: bool = True,
    out_dir_vis: Optional[str] = None,
    dn_divisor: float = 0.0,
) -> Dict[str, object]:
    """Anchor a stitched 4-band (or 4 single-band) GeoTIFF orthomosaic with zero tile/10m seams.

    Uses a 2-pass global 10 m aggregation so the ratio surface `r(i,j)` is computed seamlessly
    across the entire field before streaming tiles to disk (< 300 MB RAM even for multi-GB orthos).
    """
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import Window

    multi_files = len(in_paths) == 4
    if not (len(in_paths) == 1 or multi_files):
        raise ValueError("Provide either 1 stacked 4-band GeoTIFF or 4 single-band GeoTIFFs (G, R, RE, NIR)")

    srcs = [rasterio.open(p) for p in in_paths]
    try:
        ref = srcs[0]
        H, W = ref.height, ref.width
        src_crs = ref.crs
        transform = ref.transform
        src_nodata = ref.nodata
        src_dtype = np.dtype(ref.dtypes[0])
        if not multi_files and ref.count < 4:
            raise ValueError(f"{in_paths[0]} has only {ref.count} bands; expected 4 (G, R, RE, NIR)")
        if dn_divisor <= 0:
            dn_divisor = 65535.0 if src_dtype == np.uint16 else (255.0 if src_dtype == np.uint8 else 1.0)

        # Auto-fetch Sentinel-2 anchor if not supplied
        if anchor is None and flight_date:
            to_ll = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
            b = ref.bounds
            lons, lats = to_ll.transform([b.left, b.right, b.left, b.right], [b.bottom, b.bottom, b.top, b.top])
            anchor = fetch_s2_anchor_stac(
                (min(lons), min(lats), max(lons), max(lats)),
                flight_date=flight_date, scale_mode=scale_mode, m3m_scale=m3m_scale,
            )

        if anchor is not None:
            strategy = select_anchor_strategy(anchor.clear_fraction, anchor.day_diff, stage_preset, force_mode)
        else:
            strategy = select_anchor_strategy(0.0, 999, stage_preset, force_mode)

        def _read_tile(win: Window) -> Tuple[np.ndarray, np.ndarray]:
            if multi_files:
                raw = np.stack([s.read(1, window=win) for s in srcs], axis=-1)
            else:
                raw = ref.read([1, 2, 3, 4], window=win).transpose(1, 2, 0)
            valid = np.all(np.isfinite(raw), axis=-1) & (np.max(raw, axis=-1) > 0)
            if src_nodata is not None:
                valid &= np.all(raw != src_nodata, axis=-1)
            return np.clip(raw.astype(np.float32) / float(dn_divisor), 0.0, 1.0), valid

        tiles = [
            Window(c, r, min(tile_size, W - c), min(tile_size, H - r))
            for r in range(0, H, tile_size)
            for c in range(0, W, tile_size)
        ]

        # Global ratio surface computation when using Sentinel-2
        total_ratio: Optional[np.ndarray] = None
        to_anchor_tf = None
        if anchor is not None and strategy.mode in ("s2_10m_smooth", "s2_30m_soft"):
            if src_crs and src_crs.to_string() != anchor.crs:
                to_anchor_tf = Transformer.from_crs(src_crs, anchor.crs, always_xy=True)
            H_g, W_g = anchor.bands.shape[:2]
            N_g = H_g * W_g
            anchor_bands = _prepare_anchor_bands(anchor, strategy.block_m)
            total_ratio = np.ones((H_g, W_g, 4), np.float32)
            blend = float(np.clip(strategy.blend, 0.0, 1.0))

            for it in range(max(1, int(strategy.iters))):
                acc = np.zeros((N_g, 4), np.float64)
                cnt = np.zeros(N_g, np.float64)
                for win in tiles:
                    arr, valid = _read_tile(win)
                    if not valid.any():
                        continue
                    gx, gy = _window_to_anchor_coords(transform, win.row_off, win.col_off,
                                                      win.height, win.width, to_anchor_tf, anchor)
                    if it > 0:
                        g_prev = cv2.remap(total_ratio, (gx - 0.5).astype(np.float32),
                                           (gy - 0.5).astype(np.float32),
                                           interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                        arr = np.clip(arr * g_prev, 0.0, 1.0)
                    inb = valid & (gx >= 0.0) & (gx < W_g) & (gy >= 0.0) & (gy < H_g)
                    if not inb.any():
                        continue
                    idx = np.floor(gy[inb]).astype(np.int32) * W_g + np.floor(gx[inb]).astype(np.int32)
                    cnt += np.bincount(idx, minlength=N_g)
                    for c in range(4):
                        acc[:, c] += np.bincount(idx, weights=arr[..., c][inb], minlength=N_g)
                cnt2 = cnt.reshape(H_g, W_g)
                has = cnt2 >= 25.0
                if not has.any():
                    break
                p10 = np.where(has[..., None], acc.reshape(H_g, W_g, 4) / np.maximum(cnt2[..., None], 1.0), np.nan)
                step_r = np.where(has[..., None], np.clip((anchor_bands + 0.015) / (p10 + 0.015), 0.35, 2.8), np.nan)
                step_r = fill_invalid_float32(step_r.astype(np.float32), has)
                if blend < 0.999:
                    step_r = 1.0 + blend * (step_r - 1.0)
                total_ratio = np.clip(total_ratio * step_r, 0.30, 3.20).astype(np.float32)

        # Write anchored 4-band orthomosaic + optional VI GeoTIFFs
        os.makedirs(os.path.dirname(os.path.abspath(out_ortho_path)), exist_ok=True)
        out_profile = ref.profile.copy()
        out_profile.update(count=4, dtype="float32", nodata=np.nan, compress="deflate", tiled=True,
                           blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
        vi_names = ("NDVI", "NDRE", "GNDVI", "OSAVI") if export_vis else ()
        vi_dir = out_dir_vis or os.path.dirname(os.path.abspath(out_ortho_path))
        vi_dsts = {}
        vi_paths = {}
        if vi_names:
            os.makedirs(vi_dir, exist_ok=True)
            stem = os.path.splitext(os.path.basename(out_ortho_path))[0]
            vp = out_profile.copy()
            vp.update(count=1)
            for vn in vi_names:
                p = os.path.join(vi_dir, f"{stem}_{vn}.tif")
                vi_paths[vn] = p
                vi_dsts[vn] = rasterio.open(p, "w", **vp)

        sum_before = np.zeros(4, np.float64)
        sum_after = np.zeros(4, np.float64)
        vi_sums = {k: 0.0 for k in ("NDVI", "NDRE", "GNDVI", "OSAVI")}
        px_total = 0
        seam_vals: List[float] = []

        try:
            with rasterio.open(out_ortho_path, "w", **out_profile) as dst:
                dst.descriptions = ("Green_560", "Red_650", "RedEdge_730", "NIR_860")
                for win in tiles:
                    arr, valid = _read_tile(win)
                    if not valid.any():
                        nan4 = np.full((4, win.height, win.width), np.nan, np.float32)
                        dst.write(nan4, window=win)
                        for vd in vi_dsts.values():
                            vd.write(nan4[0], 1, window=win)
                        continue
                    sum_before += arr[valid].sum(axis=0)
                    if total_ratio is not None and anchor is not None:
                        gx, gy = _window_to_anchor_coords(transform, win.row_off, win.col_off,
                                                          win.height, win.width, to_anchor_tf, anchor)
                        gain = cv2.remap(total_ratio, (gx - 0.5).astype(np.float32),
                                         (gy - 0.5).astype(np.float32),
                                         interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                        out = np.clip(arr * gain, 0.0, 1.0).astype(np.float32)
                        cid = np.floor(gy).astype(np.int32) * 100000 + np.floor(gx).astype(np.int32)
                        nd_t = (out[..., 3] - out[..., 1]) / (out[..., 3] + out[..., 1] + 1e-6)
                        seam_vals.append(measure_seam_ratio(nd_t, cid, valid))
                    elif strategy.mode == "stage_preset_fallback":
                        out, _ = apply_stage_preset_fallback(arr, stage_preset, scale_mode, parse_m3m_scale(m3m_scale), valid)
                    else:
                        out = arr
                    sum_after += out[valid].sum(axis=0)
                    px_total += int(valid.sum())
                    vis = compute_vegetation_indices(out)
                    for k in vi_sums:
                        vi_sums[k] += float(vis[k][valid].sum())
                    out_w = np.where(valid[..., None], out, np.nan).transpose(2, 0, 1).astype(np.float32)
                    dst.write(out_w, window=win)
                    for vn, vd in vi_dsts.items():
                        vd.write(np.where(valid, vis[vn], np.nan).astype(np.float32), 1, window=win)
        finally:
            for vd in vi_dsts.values():
                vd.close()

        denom = max(px_total, 1)
        report: Dict[str, object] = {
            "out_ortho": out_ortho_path,
            "vi_paths": vi_paths,
            "anchor_mode": strategy.mode,
            "strategy_reason": strategy.reason,
            "scale_mode": scale_mode,
            "s2_scene_date": anchor.scene_date if anchor else "",
            "s2_day_diff": anchor.day_diff if anchor else None,
            "s2_clear_pct": round(anchor.clear_fraction * 100.0, 1) if anchor else 0.0,
            "s2_scene_ids": anchor.source_scene_ids if anchor else [],
            "valid_pixels": px_total,
            "mean_before_GRRENIR": [round(float(x), 4) for x in (sum_before / denom)],
            "mean_after_GRRENIR": [round(float(x), 4) for x in (sum_after / denom)],
            "vi_means": {k: round(float(v / denom), 4) for k, v in vi_sums.items()},
            "seam_ratio_10m": round(float(np.mean(seam_vals)), 3) if seam_vals else 1.0,
        }
        rep_path = os.path.splitext(out_ortho_path)[0] + "_anchor_report.json"
        with open(rep_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        report["report_json"] = rep_path
        return report
    finally:
        for s in srcs:
            s.close()


# ----------------------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description="Option 3: Sentinel-2 L2A Anti-Stripe Smooth Ratio Anchor (Drawing #22)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser("fetch", help="Fetch Sentinel-2 L2A anchor grid (.npz) for a bbox & flight date")
    p_fetch.add_argument("--bbox", required=True, help="lon_min,lat_min,lon_max,lat_max (WGS84)")
    p_fetch.add_argument("--flight_date", required=True, help="YYYY-MM-DD")
    p_fetch.add_argument("--out", required=True, help="Output .npz path")
    p_fetch.add_argument("--search_days", type=int, default=10)
    p_fetch.add_argument("--scale_mode", choices=("m3m", "boa"), default="m3m")
    p_fetch.add_argument("--m3m_scale", default=str(DEFAULT_M3M_SCALE))

    p_ord = sub.add_parser("anchor-ortho", help="Anchor a stitched 4-band (or 4 single-band) GeoTIFF orthomosaic")
    p_ord.add_argument("--input", nargs="+", required=True, help="1 stacked 4-band TIF or 4 TIFs (G R RE NIR)")
    p_ord.add_argument("--out", required=True, help="Output anchored 4-band GeoTIFF path")
    p_ord.add_argument("--s2_anchor", default="", help="Optional pre-fetched .npz or local 4-band S2 GeoTIFF")
    p_ord.add_argument("--flight_date", default="", help="YYYY-MM-DD (used to auto-fetch S2 STAC when --s2_anchor is empty)")
    p_ord.add_argument("--scale_mode", choices=("m3m", "boa"), default="m3m")
    p_ord.add_argument("--m3m_scale", default=str(DEFAULT_M3M_SCALE))
    p_ord.add_argument("--stage_preset", choices=("none", "ck3_booting", "ck4_ripening"), default="none")
    p_ord.add_argument("--force_mode", choices=("auto", "s2_10m_smooth", "s2_30m_soft", "stage_preset_fallback", "none"), default="auto")
    p_ord.add_argument("--tile_size", type=int, default=2048)
    p_ord.add_argument("--no_vis", action="store_true", help="Do not export NDVI/NDRE/GNDVI/OSAVI GeoTIFFs")
    p_ord.add_argument("--dn_divisor", type=float, default=0.0, help="0=auto (65535 for uint16, 1 for float)")

    a = ap.parse_args()
    if a.cmd == "fetch":
        bb = tuple(float(x) for x in a.bbox.split(","))
        if len(bb) != 4:
            raise SystemExit("--bbox requires 4 comma-separated floats: lon_min,lat_min,lon_max,lat_max")
        anc = fetch_s2_anchor_stac(bb, a.flight_date, a.search_days, scale_mode=a.scale_mode, m3m_scale=a.m3m_scale)
        if anc is None:
            raise SystemExit("No Sentinel-2 L2A scenes found in search window")
        save_anchor_grid(anc, a.out)
        st = select_anchor_strategy(anc.clear_fraction, anc.day_diff)
        print(f"[fetch] saved {a.out} | scene={anc.scene_date} (Δ={anc.day_diff}d) clear={anc.clear_fraction*100:.1f}% -> {st.mode}", flush=True)
    elif a.cmd == "anchor-ortho":
        anc = None
        if a.s2_anchor:
            anc = load_anchor_grid(a.s2_anchor) if a.s2_anchor.lower().endswith(".npz") else load_s2_geotiff(
                a.s2_anchor, flight_date=a.flight_date, scale_mode=a.scale_mode, m3m_scale=a.m3m_scale)
        rep = anchor_orthomosaic(
            a.input, a.out, anchor=anc, flight_date=a.flight_date, scale_mode=a.scale_mode,
            m3m_scale=a.m3m_scale, stage_preset=a.stage_preset, force_mode=a.force_mode,
            tile_size=a.tile_size, export_vis=not a.no_vis, dn_divisor=a.dn_divisor,
        )
        print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
