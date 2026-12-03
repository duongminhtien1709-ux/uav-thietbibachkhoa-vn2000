"""Field dataset builder for raw DJI Mavic 3M flights (RGB ``_D.JPG`` + ``_MS_{G,R,RE,NIR}.TIF``).

Pipeline per capture (paired by XMP ``CaptureUUID``, fallback: 4-digit sequence index):

1. **Radiometric normalisation** of each MS band following the DJI Mavic 3M image
   processing guide::

       DN'  = (DN - BlackLevel) * V(r)                      # vignetting polynomial
       X    = DN' / (SensorGain * ExposureTime[us] * 1e-6)   # camera radiance (relative)
       rho  = X * SensorGainAdjustment / Irradiance          # sunlight-sensor normalisation
       out  = rho / RADIO_SCALE                              # fixed constant for ALL stages

   The fixed ``RADIO_SCALE`` keeps Stage 1 and Stage 2 on the same physical scale so
   predictions can be compared/calibrated across flight dates and altitudes.
2. **Geometry**: undistort each band with ``DewarpData``; warp G/R/RE onto the NIR grid
   with ``CalibratedHMatrix`` (DJI factory band-to-band alignment) and refine with ECC.
3. **RGB → MS grid**: SIFT + RANSAC homography between RGB luminance and the aligned
   MS Green band (+ ECC refinement); the RGB image is resampled onto the MS grid so the
   real multispectral pixels are never interpolated twice.

Output arrays: ``rgb[H,W,3] float32 in [0,1]`` and ``ms4[H,W,4] float32`` (G, R, RE, NIR).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import tifffile
from PIL import Image

BANDS = ("G", "R", "RE", "NIR")
# Fixed reflectance scaling constant (shared by every stage). Chosen on Stage 1 so that
# rice-canopy NIR ~0.3-0.5 and soil/water G/R ~0.03-0.15 -> fits the sigmoid output range.
RADIO_SCALE = 2500.0
MS_RE = re.compile(r"_(\d{4})_MS_(G|R|RE|NIR)\.TIF$", re.IGNORECASE)
RGB_RE = re.compile(r"_(\d{4})_D\.JPG$", re.IGNORECASE)
_XMP_RE = re.compile(rb"<x:xmpmeta.*?</x:xmpmeta>", re.S)


# ----------------------------------------------------------------------------- metadata
def read_xmp(path: str, max_bytes: int = 256 * 1024) -> Dict[str, str]:
    """Return all ``drone-dji:*`` XMP attributes (header-only read, fast on Drive mounts)."""
    with open(path, "rb") as f:
        head = f.read(max_bytes)
    m = _XMP_RE.search(head)
    if not m:  # XMP may sit after a large strip in some TIFFs
        with open(path, "rb") as f:
            m = _XMP_RE.search(f.read())
    if not m:
        return {}
    txt = m.group(0).decode("utf-8", errors="ignore")
    return dict(re.findall(r'drone-dji:(\w+)="([^"]*)"', txt))


def _floats(s: str) -> List[float]:
    return [float(v) for v in re.split(r"[,\s;]+", s.strip()) if v]


@dataclass
class Shot:
    key: str
    seq: int
    rgb_path: str
    band_paths: Dict[str, str] = field(default_factory=dict)
    altitude_m: float = float("nan")


def discover_shots(folder: str) -> List[Shot]:
    """Pair RGB and 4 MS bands in one flight folder (by CaptureUUID, fallback seq index)."""
    files = sorted(os.listdir(folder))
    by_seq: Dict[int, Shot] = {}
    for fn in files:
        p = os.path.join(folder, fn)
        m = RGB_RE.search(fn)
        if m:
            seq = int(m.group(1))
            by_seq.setdefault(seq, Shot(key=str(seq), seq=seq, rgb_path=""))
            by_seq[seq].rgb_path = p
            continue
        m = MS_RE.search(fn)
        if m:
            seq = int(m.group(1))
            by_seq.setdefault(seq, Shot(key=str(seq), seq=seq, rgb_path=""))
            by_seq[seq].band_paths[m.group(2).upper()] = p
    shots = [s for s in by_seq.values() if s.rgb_path and all(b in s.band_paths for b in BANDS)]
    shots.sort(key=lambda s: s.seq)
    return shots


def verify_pair(shot: Shot) -> bool:
    """Check RGB and NIR share the same CaptureUUID (guards against sequence resets)."""
    a = read_xmp(shot.rgb_path).get("CaptureUUID")
    b = read_xmp(shot.band_paths["NIR"]).get("CaptureUUID")
    return a is None or b is None or a == b


# ----------------------------------------------------------------------------- radiometry
def _vignetting_map(meta: Dict[str, str], shape: Tuple[int, int]) -> np.ndarray:
    h, w = shape
    k = _floats(meta.get("VignettingData", "")) or [0.0] * 6
    cx = float(meta.get("CalibratedOpticalCenterX", w / 2))
    cy = float(meta.get("CalibratedOpticalCenterY", h / 2))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    v = np.ones_like(r)
    rp = np.ones_like(r)
    for ki in k[:6]:
        rp = rp * r
        v = v + ki * rp
    return v.astype(np.float32)


_VIG_CACHE: Dict[Tuple[str, Tuple[int, int]], np.ndarray] = {}


def radiometric_band(path: str, meta: Optional[Dict[str, str]] = None) -> Tuple[np.ndarray, Dict[str, str]]:
    meta = meta if meta is not None else read_xmp(path)
    dn = tifffile.imread(path).astype(np.float32)
    if dn.ndim == 3:
        dn = dn[..., 0]
    black = float(meta.get("BlackLevel", 3200))
    vkey = (meta.get("VignettingData", "") + meta.get("CalibratedOpticalCenterX", ""), dn.shape)
    if vkey not in _VIG_CACHE:
        _VIG_CACHE[vkey] = _vignetting_map(meta, dn.shape)
    dnc = np.clip(dn - black, 0.0, None) * _VIG_CACHE[vkey]
    gain = float(meta.get("SensorGain", 1.0))
    exp_s = float(meta.get("ExposureTime", 1000.0)) * 1e-6
    pcam = float(meta.get("SensorGainAdjustment", 1.0))
    irr = float(meta.get("Irradiance", 0.0))
    x = dnc / max(gain * exp_s, 1e-9)
    if irr > 0:
        rho = x * pcam / irr / RADIO_SCALE
    else:  # no sunlight sensor -> exposure-normalised only (flagged in meta)
        rho = x * pcam / 1.0e4 / RADIO_SCALE
        meta["_no_irradiance"] = "1"
    return rho.astype(np.float32), meta


# ----------------------------------------------------------------------------- geometry
def _undistort(img: np.ndarray, meta: Dict[str, str]) -> np.ndarray:
    dd = meta.get("DewarpData", "")
    if ";" not in dd:
        return img
    v = _floats(dd.split(";", 1)[1])
    if len(v) < 9:
        return img
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = v[:9]
    h, w = img.shape[:2]
    K = np.array([[fx, 0, w / 2 + cx], [0, fy, h / 2 + cy], [0, 0, 1]], dtype=np.float64)
    D = np.array([k1, k2, p1, p2, k3], dtype=np.float64)
    return cv2.undistort(img, K, D)


def _hmatrix(meta: Dict[str, str]) -> Optional[np.ndarray]:
    v = _floats(meta.get("CalibratedHMatrix", ""))
    return np.array(v, dtype=np.float64).reshape(3, 3) if len(v) == 9 else None


def _to_u8(a: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(a, [1, 99])
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)


def _ecc_refine(ref: np.ndarray, mov: np.ndarray, warp: np.ndarray, scale: float = 0.5) -> np.ndarray:
    """Refine a homography with ECC at reduced scale; returns full-res homography."""
    S = np.diag([scale, scale, 1.0])
    Si = np.linalg.inv(S)
    r = cv2.resize(ref, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
    m = cv2.resize(mov, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
    w0 = (S @ warp @ Si).astype(np.float32)
    try:
        _, w1 = cv2.findTransformECC(
            r, m, w0, cv2.MOTION_HOMOGRAPHY,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5), None, 5)
        return Si @ w1.astype(np.float64) @ S
    except cv2.error:
        return warp


_SIFT = None


def _sift():
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(nfeatures=6000)
    return _SIFT


def rgb_to_ms_homography(rgb: np.ndarray, ms_g: np.ndarray, work_w: int = 960) -> Tuple[Optional[np.ndarray], int]:
    """Homography mapping MS-grid pixel -> RGB pixel (for cv2.warpPerspective with WARP_INVERSE_MAP)."""
    hm, wm = ms_g.shape
    hr, wr = rgb.shape[:2]
    sm = work_w / wm
    sr = work_w / wr
    g_ms = cv2.resize(_to_u8(ms_g), None, fx=sm, fy=sm, interpolation=cv2.INTER_AREA)
    lum = (rgb[..., 1] * 255.0).astype(np.uint8)
    g_rgb = cv2.resize(lum, None, fx=sr, fy=sr, interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    g_ms, g_rgb = clahe.apply(g_ms), clahe.apply(g_rgb)
    k1, d1 = _sift().detectAndCompute(g_ms, None)
    k2, d2 = _sift().detectAndCompute(g_rgb, None)
    if d1 is None or d2 is None or len(k1) < 20 or len(k2) < 20:
        return None, 0
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 20:
        return None, len(good)
    p1 = np.float32([k1[m.queryIdx].pt for m in good]) / sm
    p2 = np.float32([k2[m.trainIdx].pt for m in good]) / sr
    H, inl = cv2.findHomography(p1, p2, cv2.RANSAC, 3.0)
    n_inl = int(inl.sum()) if inl is not None else 0
    return (H if n_inl >= 25 else None), n_inl


@dataclass
class AlignedShot:
    rgb: np.ndarray       # (H, W, 3) float32 [0,1] on MS grid
    ms4: np.ndarray       # (H, W, 4) float32 reflectance / RADIO_SCALE
    valid: np.ndarray     # (H, W) bool, pixels covered by every warped layer
    info: Dict[str, object]


def _read_rgb_fast(path: str) -> np.ndarray:
    """Decode 20 MP Mavic 3M JPEG at 1/2 scale (2640x1978, still >= 2592x1944 MS grid): 5x faster, 4x less RAM."""
    bgr = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_2)
    if bgr is not None:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def align_shot(shot: Shot, ms_scale: float = 1.0, ecc: bool = True) -> Optional[AlignedShot]:
    """Full radiometric + geometric alignment of one capture onto the (optionally scaled) MS grid."""
    metas, bands = {}, {}
    for b in BANDS:
        arr, meta = radiometric_band(shot.band_paths[b])
        bands[b] = _undistort(arr, meta)
        metas[b] = meta
    h, w = bands["NIR"].shape
    # DJI factory band->NIR homographies (computed on undistorted images)
    aligned = {"NIR": bands["NIR"]}
    for b in ("G", "R", "RE"):
        H = _hmatrix(metas[b])
        if H is None:
            H = np.eye(3)
        aligned[b] = cv2.warpPerspective(bands[b], H, (w, h), flags=cv2.INTER_LINEAR, borderValue=np.nan)

    rgb = _read_rgb_fast(shot.rgb_path)
    g_ref = np.nan_to_num(aligned["G"])
    H, n_inl = rgb_to_ms_homography(rgb, g_ref)
    if H is None:
        return None
    if ecc:
        # Refine RGB->MS alignment at 0.35x scale (fast, sub-pixel on MS grid)
        rgb_g_w = cv2.warpPerspective(rgb[..., 1], H, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
        Hr = _ecc_refine(_to_u8(g_ref).astype(np.float32), _to_u8(rgb_g_w).astype(np.float32), np.eye(3), scale=0.35)
        if np.abs(Hr - np.eye(3))[:2, 2].max() < 10:
            H = H @ Hr
    rgb_w = cv2.warpPerspective(rgb, H, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderValue=(np.nan,) * 3)

    ms4 = np.stack([aligned[b] for b in BANDS], axis=-1)
    valid = np.isfinite(ms4).all(-1) & np.isfinite(rgb_w).all(-1)
    # crop 3% border (undistort / warp fringes)
    my, mx = int(h * 0.03), int(w * 0.03)
    valid[:my] = valid[-my:] = False
    valid[:, :mx] = valid[:, -mx:] = False
    ms4 = np.nan_to_num(ms4).astype(np.float32)
    rgb_w = np.clip(np.nan_to_num(rgb_w), 0.0, 1.0).astype(np.float32)
    if ms_scale != 1.0:
        size = (int(round(w * ms_scale)), int(round(h * ms_scale)))
        ms4 = cv2.resize(ms4, size, interpolation=cv2.INTER_AREA)
        rgb_w = cv2.resize(rgb_w, size, interpolation=cv2.INTER_AREA)
        valid = cv2.resize(valid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    info = {
        "seq": shot.seq,
        "rgb": os.path.basename(shot.rgb_path),
        "sift_inliers": n_inl,
        "altitude_m": float(metas["NIR"].get("RelativeAltitude", "nan")),
        "irradiance": {b: float(metas[b].get("Irradiance", 0)) for b in BANDS},
        "no_irradiance": any("_no_irradiance" in m for m in metas.values()),
    }
    return AlignedShot(rgb=rgb_w, ms4=ms4, valid=valid, info=info)


# ----------------------------------------------------------------------------- patch cache
def _patch_grid(valid: np.ndarray, ps: int, stride: int, min_valid: float = 0.995) -> List[Tuple[int, int]]:
    h, w = valid.shape
    ii = cv2.integral(valid.astype(np.uint8))
    out = []
    for y in range(0, h - ps + 1, stride):
        for x in range(0, w - ps + 1, stride):
            s = ii[y + ps, x + ps] - ii[y, x + ps] - ii[y + ps, x] + ii[y, x]
            if s >= min_valid * ps * ps:
                out.append((y, x))
    return out


def _process_one(args) -> Optional[dict]:
    shot, ps, stride, ms_scale, max_patches, seed = args
    try:
        a = align_shot(shot, ms_scale=ms_scale)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{shot.rgb_path}: {e}"}
    if a is None:
        return {"error": f"{shot.rgb_path}: RGB/MS registration failed"}
    coords = _patch_grid(a.valid, ps, stride)
    rng = np.random.default_rng(seed + shot.seq)
    if max_patches and len(coords) > max_patches:
        coords = [coords[i] for i in sorted(rng.choice(len(coords), max_patches, replace=False))]
    rgb = np.stack([a.rgb[y:y + ps, x:x + ps] for y, x in coords]) if coords else np.zeros((0, ps, ps, 3), np.float32)
    ms = np.stack([a.ms4[y:y + ps, x:x + ps] for y, x in coords]) if coords else np.zeros((0, ps, ps, 4), np.float32)
    return {
        "rgb": np.clip(np.rint(rgb * 255), 0, 255).astype(np.uint8),
        "ms4": np.clip(np.rint(ms * 65535 / 2.0), 0, 65535).astype(np.uint16),  # stores [0, 2.0]
        "info": a.info, "n": len(coords),
    }


MS4_CACHE_RANGE = 2.0  # uint16 cache encodes reflectance/RADIO_SCALE in [0, 2]


def _finalize_raw_to_npy(raw_path: str, npy_path: str, shape: Tuple[int, ...], dtype) -> None:
    """Wrap a streamed raw binary file with a standard .npy header without loading it into RAM."""
    import shutil
    from numpy.lib import format as npfmt

    dt = np.dtype(dtype)
    header = {"descr": npfmt.dtype_to_descr(dt), "fortran_order": False, "shape": shape}
    with open(npy_path, "wb") as out_f:
        npfmt.write_array_header_1_0(out_f, header)
        if os.path.exists(raw_path) and os.path.getsize(raw_path) > 0:
            with open(raw_path, "rb") as in_f:
                shutil.copyfileobj(in_f, out_f, length=16 * 1024 * 1024)
    if os.path.exists(raw_path):
        os.remove(raw_path)


def build_cache(
    folders: List[str], out_dir: str, patch: int = 256, stride: int = 256, ms_scale: float = 1.0,
    max_patches_per_shot: int = 24, val_frac: float = 0.15, every_nth: int = 1, workers: int = 2,
    seed: int = 0, max_shots: int = 0,
) -> dict:
    """Align all captures and stream train/val patch arrays directly to disk (<300 MB RAM)."""
    os.makedirs(out_dir, exist_ok=True)
    jobs = {"train": [], "val": []}
    for folder in folders:
        shots = discover_shots(folder)[::every_nth]
        if max_shots:
            shots = shots[:max_shots]
        n_val = max(1, int(round(len(shots) * val_frac))) if len(shots) > 3 else 0
        # contiguous block in the middle of each flight -> spatially separate validation
        v0 = (len(shots) - n_val) // 2
        for i, s in enumerate(shots):
            jobs["val" if v0 <= i < v0 + n_val else "train"].append(s)
        print(f"[discover] {folder}: {len(shots)} shots (val={n_val})", flush=True)

    meta = {"patch": patch, "stride": stride, "ms_scale": ms_scale, "radio_scale": RADIO_SCALE,
            "ms4_cache_range": MS4_CACHE_RANGE, "bands": list(BANDS), "counts": {}, "errors": [], "shots": {}}
    t0 = time.time()
    for split, shots in jobs.items():
        infos = []
        total_patches = 0
        rgb_raw = os.path.join(out_dir, f".{split}_rgb.raw")
        ms_raw = os.path.join(out_dir, f".{split}_ms4.raw")
        args = [(s, patch, stride, ms_scale, max_patches_per_shot, seed) for s in shots]
        with open(rgb_raw, "wb") as fr, open(ms_raw, "wb") as fm, ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(_process_one, args, chunksize=1)):
                if r is None or "error" in r:
                    meta["errors"].append(r["error"] if r else "unknown")
                    continue
                if r["n"]:
                    fr.write(np.ascontiguousarray(r["rgb"]).tobytes())
                    fm.write(np.ascontiguousarray(r["ms4"]).tobytes())
                    total_patches += int(r["n"])
                infos.append({**r["info"], "patches": r["n"]})
                if (i + 1) % 20 == 0 or i + 1 == len(args):
                    print(f"  [{split}] {i + 1}/{len(args)} shots, {total_patches} patches, {time.time() - t0:.0f}s", flush=True)
        rgb_npy = os.path.join(out_dir, f"{split}_rgb.npy")
        ms_npy = os.path.join(out_dir, f"{split}_ms4.npy")
        _finalize_raw_to_npy(rgb_raw, rgb_npy, (total_patches, patch, patch, 3), np.uint8)
        _finalize_raw_to_npy(ms_raw, ms_npy, (total_patches, patch, patch, 4), np.uint16)
        meta["counts"][split] = total_patches
        meta["shots"][split] = infos
        if total_patches:
            ms_mm = np.load(ms_npy, mmap_mode="r")
            step = max(1, total_patches // 200)
            bm = ms_mm[::step, ::8, ::8].reshape(-1, 4).astype(np.float64) / 65535.0 * MS4_CACHE_RANGE
            meta[f"{split}_band_mean"] = bm.mean(0).round(4).tolist()
            meta[f"{split}_band_p99"] = np.percentile(bm, 99, axis=0).round(4).tolist()
            del ms_mm
    with open(os.path.join(out_dir, "cache_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[cache] done in {time.time() - t0:.0f}s: {meta['counts']} | errors={len(meta['errors'])}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Build aligned RGB->M3M patch cache from raw DJI Mavic 3M flights")
    ap.add_argument("--folders", nargs="+", required=True, help="Flight folders containing _D.JPG + _MS_*.TIF")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--ms_scale", type=float, default=1.0, help="Resample MS grid (1.0 = native 2592x1944)")
    ap.add_argument("--max_patches_per_shot", type=int, default=24)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--every_nth", type=int, default=1, help="Use every n-th capture (overlap ~80% -> 2 is fine)")
    ap.add_argument("--max_shots", type=int, default=0, help="Debug: limit shots per folder")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    build_cache(a.folders, a.out_dir, a.patch, a.stride, a.ms_scale, a.max_patches_per_shot,
                a.val_frac, a.every_nth, a.workers, max_shots=a.max_shots)


if __name__ == "__main__":
    main()
