"""Virtual M3M multispectral RAW frames from RGB RAW frames (Architecture Drawing #20).

1 RGB RAW in  ->  4 multispectral RAW out, named exactly like a DJI Mavic 3 Multispectral capture:

    DJI_0001.JPG            (Phantom 4 RTK, 5472x3648)    or   DJI_..._0001_D.JPG (M3M RGB)
      -> DJI_0001_MS_G.TIF    Green    560 nm
      -> DJI_0001_MS_R.TIF    Red      650 nm
      -> DJI_0001_MS_RE.TIF   RedEdge  730 nm
      -> DJI_0001_MS_NIR.TIF  NIR      860 nm

Guarantees (so Pix4D / Metashape / DJI Terra / ODM can process them like real captures):
  * Same width x height and the SAME pixel grid as the source RGB (no warp / undistort / crop),
    so the principal point, focal length and lens distortion of the source camera stay valid.
  * Full EXIF + GPS + XMP of the source frame copied with ``exiftool`` (Make/Model/FocalLength,
    GPS lat/lon/alt, gimbal yaw/pitch/roll, RTK flags, timestamps ...).
  * XMP band description (Pix4D ``Camera:`` namespace): BandName, CentralWavelength, WavelengthFWHM,
    RigName, RigCameraIndex.
  * Pixel values are *already calibrated reflectance*: ``DN = round(rho * 65535)`` (UInt16).
    No DJI radiometric tags (Irradiance / SensorGain / BlackLevel) are written, so disable
    reflectance / sun-irradiance correction in the photogrammetry software.

Resolution handling: the network was trained on the multispectral grid (~2.3-3.7 cm GSD).
The RGB frame is resampled to ``--model_gsd_cm``, the 4 bands are predicted there, then brought
back to the full source resolution with a fast RGB-guided filter (edges / detail come from the RGB).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import tifffile
from PIL import Image

BAND_SPECS = (
    # idx, file suffix, band name, centre wavelength, FWHM  (DJI Mavic 3M spec)
    (0, "_MS_G.TIF", "Green", 560, 16),
    (1, "_MS_R.TIF", "Red", 650, 16),
    (2, "_MS_RE.TIF", "RedEdge", 730, 16),
    (3, "_MS_NIR.TIF", "NIR", 860, 26),
)
DN_SCALE = 65535.0
RGB_EXTS = (".jpg", ".jpeg")
_D_SUFFIX = re.compile(r"_D$", re.IGNORECASE)


# ----------------------------------------------------------------------------- naming / discovery
def output_prefix(rgb_path: str) -> str:
    """``DJI_..._0001_D.JPG`` -> ``DJI_..._0001``; ``DJI_0001.JPG`` -> ``DJI_0001``."""
    return _D_SUFFIX.sub("", Path(rgb_path).stem)


def output_paths(rgb_path: str, out_dir: str) -> List[str]:
    pre = output_prefix(rgb_path)
    return [os.path.join(out_dir, pre + s[1]) for s in BAND_SPECS]


def discover_rgb(input_path: str) -> List[str]:
    p = Path(input_path)
    if p.is_file():
        return [str(p)]
    files = [str(f) for f in sorted(p.rglob("*")) if f.is_file() and f.suffix.lower() in RGB_EXTS]
    return files


# ----------------------------------------------------------------------------- GSD from metadata
def _xmp_text(path: str) -> str:
    with open(path, "rb") as f:
        head = f.read(1 << 20)
    a, b = head.find(b"<x:xmpmeta"), head.find(b"</x:xmpmeta>")
    return head[a:b + 12].decode("utf-8", "ignore") if a >= 0 and b > a else ""


def _xmp_float(xmp: str, key: str) -> Optional[float]:
    m = re.search(rf'drone-dji:{key}\s*=\s*"([^"]+)"', xmp) or re.search(
        rf"<drone-dji:{key}>([^<]+)</drone-dji:{key}>", xmp)
    try:
        return float(m.group(1)) if m else None
    except ValueError:
        return None


def estimate_gsd_cm(path: str, width: int, height: int, altitude_m: Optional[float] = None) -> Optional[float]:
    """GSD = H * pixel_pitch / f, pixel pitch derived from the 35 mm-equivalent focal length."""
    try:
        exif = Image.open(path).getexif().get_ifd(0x8769)
        f_mm = float(exif.get(37386) or 0)
        f35 = float(exif.get(41989) or 0)
    except Exception:
        return None
    if altitude_m is None:
        altitude_m = _xmp_float(_xmp_text(path), "RelativeAltitude")
    if not (f_mm > 0 and f35 > 0 and altitude_m and altitude_m > 0):
        return None
    sensor_diag_mm = 43.2666 / (f35 / f_mm)
    pitch_mm = sensor_diag_mm / math.hypot(width, height)
    return float(altitude_m * pitch_mm / f_mm * 100.0)


# ----------------------------------------------------------------------------- guided super-resolution
def _box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_upsample(ms_low: np.ndarray, guide_full: np.ndarray, r_low: int = 2, eps: float = 1e-3) -> np.ndarray:
    """Fast guided filter (He & Sun 2015): local linear model band = a*I + b fitted at low resolution,
    coefficients upsampled and applied to the full-resolution RGB luminance ``guide_full``.

    ms_low: (h, w, C) float32, guide_full: (H, W) float32 in [0, 1]  ->  (H, W, C) float32.
    Exact pass-through when the resolutions match and the band is locally constant.
    """
    H, W = guide_full.shape
    h, w = ms_low.shape[:2]
    if (h, w) == (H, W) and r_low <= 0:
        return ms_low.astype(np.float32, copy=True)
    g_low = cv2.resize(guide_full, (w, h), interpolation=cv2.INTER_AREA)
    mI = _box(g_low, r_low)
    vI = _box(g_low * g_low, r_low) - mI * mI
    out = np.empty((H, W, ms_low.shape[2]), np.float32)
    for c in range(ms_low.shape[2]):
        p = np.ascontiguousarray(ms_low[..., c], dtype=np.float32)
        mp = _box(p, r_low)
        cov = _box(g_low * p, r_low) - mI * mp
        a = cov / (vI + eps)
        b = mp - a * mI
        A = cv2.resize(_box(a, r_low), (W, H), interpolation=cv2.INTER_LINEAR)
        B = cv2.resize(_box(b, r_low), (W, H), interpolation=cv2.INTER_LINEAR)
        out[..., c] = A * guide_full + B
    return out


def predict_full_res(
    rgb: np.ndarray, predictor: Callable[[np.ndarray], np.ndarray], scale: float,
    r_low: int = 2, eps: float = 1e-3,
) -> np.ndarray:
    """rgb (H,W,3) [0,1] -> virtual MS (H,W,4) on exactly the same pixel grid."""
    H, W = rgb.shape[:2]
    scale = float(min(max(scale, 0.05), 1.0))
    if scale < 0.999:
        low = cv2.resize(rgb, (max(32, round(W * scale)), max(32, round(H * scale))), interpolation=cv2.INTER_AREA)
    else:
        low = rgb
    ms_low = predictor(np.ascontiguousarray(low, dtype=np.float32))
    guide = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return guided_upsample(ms_low, guide, r_low=r_low, eps=eps)


# ----------------------------------------------------------------------------- writing + metadata
def band_xmp_attrs(band_name: str, wl: int, fwhm: int, idx: int) -> str:
    """Pix4D ``Camera:`` band description (also read by Metashape / ODM for multispectral rigs)."""
    return (f' xmlns:Camera="http://pix4d.com/camera/1.0/" Camera:BandName="{band_name}"'
            f' Camera:CentralWavelength="{wl}" Camera:WavelengthFWHM="{fwhm}" Camera:RigName="VirtualM3M"'
            f' Camera:RigCameraIndex="{idx}" Camera:IsNormalized="1"')


def inject_band_xmp(xmp: str, attrs: str) -> str:
    xmp = re.sub(r'\s(xmlns:Camera|Camera:\w+)="[^"]*"', "", xmp)  # idempotent
    if "<rdf:Description" in xmp:
        return xmp.replace("<rdf:Description", "<rdf:Description" + attrs, 1)
    return ('<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/">'
            '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            f'<rdf:Description rdf:about=""{attrs}/></rdf:RDF></x:xmpmeta><?xpacket end="w"?>')


def copy_metadata_exiftool(src: str, dst: str, band: Tuple[int, str, str, int, int], exiftool: str = "exiftool") -> None:
    idx, _, name, wl, fwhm = band
    # 1) EXIF + GPS + whole XMP packet of the source (keeps DJI drone-dji tags incl. unknown ones),
    #    never the structural TIFF tags of the destination.
    subprocess.run(
        [exiftool, "-q", "-q", "-m", "-overwrite_original", "-TagsFromFile", src, "-xmp", "-exif:all", "-gps:all",
         "--ThumbnailImage", "--PreviewImage", "--ThumbnailOffset", "--ThumbnailLength",
         "--Orientation", dst],
        check=True, capture_output=True)
    # 2) band description injected into the copied packet, written back as one XMP block
    cur = subprocess.run([exiftool, "-b", "-xmp", dst], capture_output=True).stdout.decode("utf-8", "ignore")
    xmp_path = dst + ".xmp.tmp"
    with open(xmp_path, "w", encoding="utf-8") as fh:
        fh.write(inject_band_xmp(cur, band_xmp_attrs(name, wl, fwhm, idx)))
    try:
        subprocess.run(
            [exiftool, "-q", "-q", "-m", "-overwrite_original", f"-xmp<={xmp_path}",
             "-ImageDescription=VirtualMS " + name, "-Software=uav-thietbibachkhoa virtual_ms_from_rgb", dst],
            check=True, capture_output=True)
    finally:
        os.remove(xmp_path)


def write_band_tif(path: str, band: np.ndarray, src_make: str = "DJI", src_model: str = "") -> None:
    dn = np.clip(np.rint(band * DN_SCALE), 0, 65535).astype(np.uint16)
    extratags = [(271, "s", 0, src_make or "DJI", False)]
    if src_model:
        extratags.append((272, "s", 0, src_model, False))
    tifffile.imwrite(path, dn, photometric="minisblack", extratags=extratags)


def _fallback_xmp_inject(src: str, dst: str, band: Tuple[int, str, str, int, int]) -> None:
    """Without exiftool: rewrite the TIFF with the source XMP packet (DJI GPS / gimbal) + band attributes."""
    idx, _, name, wl, fwhm = band
    xmp = inject_band_xmp(_xmp_text(src), band_xmp_attrs(name, wl, fwhm, idx))
    data = tifffile.imread(dst)
    with Image.open(src) as im:
        make, model = str(im.getexif().get(271, "DJI")), str(im.getexif().get(272, ""))
    xb = xmp.encode("utf-8")
    tifffile.imwrite(dst, data, photometric="minisblack",
                     extratags=[(271, "s", 0, make, False), (272, "s", 0, model or "Virtual", False),
                                (700, "B", len(xb), xb, True)])


# ----------------------------------------------------------------------------- model wrapper
def build_predictor(ckpt: str, device_name: str = "auto", tile: int = 512, overlap: int = 256) -> Callable:
    # 512 px tiles = best accuracy on Stage-2 tests (256/384/768/960 were worse); 50 % overlap averages the
    # per-tile level shifts caused by the global channel attention -> no visible block seams.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if ckpt.lower().endswith(".onnx"):
        import onnxruntime as ort
        sess = ort.InferenceSession(ckpt, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        from infer_p4rtk_to_m3m import run_tiled_onnx

        def _p(rgb: np.ndarray) -> np.ndarray:
            return run_tiled_onnx(rgb, ckpt, tile_size=256, overlap=48, session=sess).transpose(1, 2, 0)
        return _p
    import torch
    from calibrate_stage2 import load_model, predict_tiled
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device_name)
    model = load_model(ckpt, dev)

    def _p(rgb: np.ndarray) -> np.ndarray:
        t = min(tile, rgb.shape[0], rgb.shape[1])
        t -= t % 32
        return predict_tiled(model, rgb, dev, tile=t, overlap=min(overlap, t // 2))
    return _p


def load_calibration(path: str) -> Optional[np.ndarray]:
    """Return (4,2) gain/offset from ``calibration_stage2.json`` (per_band) or a plain {"gain_offset": ...}."""
    if not path:
        return None
    with open(path) as f:
        d = json.load(f)
    go = d.get("gain_offset") or d.get("calibrations", {}).get("per_band", {}).get("gain_offset")
    return np.asarray(go, np.float32) if go is not None else None


# ----------------------------------------------------------------------------- per-frame pipeline
def process_frame(
    rgb_path: str, out_dir: str, predictor: Callable, model_gsd_cm: float = 3.0,
    gsd_cm: Optional[float] = None, altitude_m: Optional[float] = None, calib: Optional[np.ndarray] = None,
    r_low: int = 2, eps: float = 1e-3, use_exiftool: bool = True, copy_rgb: bool = True,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    bgr = cv2.imread(rgb_path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise IOError(f"cannot read {rgb_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
    del bgr
    H, W = rgb.shape[:2]
    g = gsd_cm or estimate_gsd_cm(rgb_path, W, H, altitude_m)
    scale = (g / model_gsd_cm) if g else 1.0
    ms = predict_full_res(rgb, predictor, scale, r_low=r_low, eps=eps)
    del rgb
    if calib is not None:
        ms = ms * calib[:, 0] + calib[:, 1]
    np.clip(ms, 0.0, 1.0, out=ms)

    with Image.open(rgb_path) as im:
        ex = im.getexif()
        make, model = str(ex.get(271, "DJI")).strip("\x00 "), str(ex.get(272, "")).strip("\x00 ")
    have_exiftool = use_exiftool and shutil.which("exiftool") is not None
    outs = output_paths(rgb_path, out_dir)
    for spec, op in zip(BAND_SPECS, outs):
        write_band_tif(op, ms[..., spec[0]], make, model)
        if have_exiftool:
            copy_metadata_exiftool(rgb_path, op, spec)
        else:
            _fallback_xmp_inject(rgb_path, op, spec)
    if copy_rgb:
        dst_rgb = os.path.join(out_dir, Path(rgb_path).name)
        if os.path.abspath(dst_rgb) != os.path.abspath(rgb_path) and not os.path.exists(dst_rgb):
            shutil.copy2(rgb_path, dst_rgb)
    G, R, RE, NIR = (ms[..., i] for i in range(4))
    ndvi = (NIR - R) / (NIR + R + 1e-6)
    ndre = (NIR - RE) / (NIR + RE + 1e-6)
    return {
        "rgb": os.path.basename(rgb_path), "width": W, "height": H,
        "gsd_cm": round(g, 3) if g else "", "infer_scale": round(min(scale, 1.0), 4),
        "mean_G": float(G.mean()), "mean_R": float(R.mean()), "mean_RE": float(RE.mean()), "mean_NIR": float(NIR.mean()),
        "ndvi_mean": float(ndvi.mean()), "ndre_mean": float(ndre.mean()),
        "exiftool": have_exiftool, "seconds": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="RGB RAW -> virtual M3M _MS_G/_MS_R/_MS_RE/_MS_NIR.TIF (same size, same EXIF/GPS)")
    ap.add_argument("--input", required=True, help="1 RGB JPG or a flight folder (searched recursively)")
    ap.add_argument("--ckpt", required=True, help="best_m3m_field.pt (recommended) or .onnx")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--calibration", default="", help="calibration_stage2.json (per_band gain/offset), optional")
    ap.add_argument("--model_gsd_cm", type=float, default=3.0, help="GSD the network was trained at")
    ap.add_argument("--gsd_cm", type=float, default=0.0, help="Override source GSD (0 = from EXIF/XMP)")
    ap.add_argument("--altitude_m", type=float, default=0.0, help="Override flight height above ground")
    ap.add_argument("--guided_radius", type=int, default=2)
    ap.add_argument("--guided_eps", type=float, default=1e-3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument("--no_copy_rgb", action="store_true", help="Do not copy the source RGB next to the 4 bands")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--keep_tree", action="store_true", help="Mirror input sub-folders inside out_dir")
    a = ap.parse_args()

    files = discover_rgb(a.input)
    if not files:
        sys.exit(f"no RGB JPG found in {a.input}")
    predictor = build_predictor(a.ckpt, a.device, a.tile, a.overlap)
    calib = load_calibration(a.calibration)
    if shutil.which("exiftool") is None:
        print("[warn] exiftool not found -> only XMP (GPS/gimbal) copied. Install: apt-get install libimage-exiftool-perl",
              flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    rows: List[Dict[str, object]] = []
    root = Path(a.input) if Path(a.input).is_dir() else Path(a.input).parent
    for i, f in enumerate(files, 1):
        od = os.path.join(a.out_dir, str(Path(f).parent.relative_to(root))) if a.keep_tree else a.out_dir
        if not a.overwrite and all(os.path.exists(p) for p in output_paths(f, od)):
            print(f"[{i}/{len(files)}] skip (exists) {os.path.basename(f)}", flush=True)
            continue
        try:
            r = process_frame(f, od, predictor, a.model_gsd_cm, a.gsd_cm or None, a.altitude_m or None, calib,
                              a.guided_radius, a.guided_eps, copy_rgb=not a.no_copy_rgb)
            rows.append(r)
            print(f"[{i}/{len(files)}] {r['rgb']} {r['width']}x{r['height']} GSD={r['gsd_cm']}cm "
                  f"NDVI={r['ndvi_mean']:.3f} ({r['seconds']}s)", flush=True)
        except Exception as e:  # keep the batch going
            print(f"[{i}/{len(files)}] ERROR {os.path.basename(f)}: {e}", flush=True)
            rows.append({"rgb": os.path.basename(f), "error": str(e)})
    if rows:
        man = os.path.join(a.out_dir, "virtual_ms_manifest.csv")
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "rgb", k))
        new = not os.path.exists(man)
        with open(man, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            if new:
                w.writeheader()
            w.writerows(rows)
    print(f"[done] {len(rows)} frames -> {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
