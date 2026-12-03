"""Compare predicted (RGB -> M3M) spectra with REAL Stage-2 multispectral flight data and calibrate.

For every Stage-2 capture (28/11/2026, 80 m):
  1. Align RGB + radiometrically normalised MS bands (same physics as Stage 1, ``m3m_field_dataset``).
  2. Predict 4 bands from the RGB with the Stage-1 fine-tuned model (tiled, Hann-blended).
  3. Compare prediction vs real MS (per-band RMSE / PSNR / R2 / SSIM, SAM, NDVI / NDRE errors).

Then fit a radiometric calibration on a *calibration block* (default: first 20% of captures):
  * ``per_band``: gt_b = a_b * pred_b + c_b  (Huber-IRLS, 8 parameters)
  * ``cross``  : gt = A(4x4) * pred + c     (ridge, 20 parameters)
and report metrics BEFORE vs AFTER calibration on the remaining, never-seen evaluation captures.
Optionally exports a patch cache of the calibration block for a quick Stage-2 fine-tune
(``--export_calib_cache``), after which this script can be re-run with the new checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch

from m3m_field_dataset import BANDS, MS4_CACHE_RANGE, AlignedShot, align_shot, discover_shots
from models import build_model

BAND_NAMES = ("G_560nm", "R_650nm", "RE_730nm", "NIR_860nm")


# ----------------------------------------------------------------------------- inference
def load_model(ckpt_path: str, device: torch.device) -> torch.nn.Module:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(ck.get("arch", "phenophys_lite"), base_ch=ck.get("base_ch", 24))
    model.load_state_dict(ck["model_state_dict"])
    return model.to(device).eval()


def _hann(t: int) -> np.ndarray:
    w = np.hanning(t + 2)[1:-1].astype(np.float32)
    return np.outer(w, w) + 1e-3


@torch.no_grad()
def predict_tiled(model, rgb: np.ndarray, device, tile: int = 512, overlap: int = 64, batch: int = 4) -> np.ndarray:
    h, w = rgb.shape[:2]
    step = tile - overlap
    ys = list(range(0, max(h - tile, 0) + 1, step)) or [0]
    xs = list(range(0, max(w - tile, 0) + 1, step)) or [0]
    if ys[-1] + tile < h:
        ys.append(h - tile)
    if xs[-1] + tile < w:
        xs.append(w - tile)
    out = np.zeros((h, w, 4), np.float32)
    acc = np.zeros((h, w, 1), np.float32)
    win = _hann(tile)[..., None]
    coords = [(y, x) for y in ys for x in xs]
    use_amp = device.type == "cuda"
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]
        x = torch.from_numpy(np.stack([rgb[y:y + tile, x0:x0 + tile].transpose(2, 0, 1) for y, x0 in cs])).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            p = model(x).float().cpu().numpy().transpose(0, 2, 3, 1)
        for (y, x0), pi in zip(cs, p):
            out[y:y + tile, x0:x0 + tile] += pi * win
            acc[y:y + tile, x0:x0 + tile] += win
    return out / np.maximum(acc, 1e-6)


# ----------------------------------------------------------------------------- metrics
def _r2(p: np.ndarray, g: np.ndarray) -> float:
    ss = float(((g - g.mean()) ** 2).sum())
    return float(1 - ((g - p) ** 2).sum() / ss) if ss > 1e-12 else 0.0


def _ssim_global(p: np.ndarray, g: np.ndarray, L: float = 1.0) -> float:
    c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    mp, mg = p.mean(), g.mean()
    cov = ((p - mp) * (g - mg)).mean()
    return float((2 * mp * mg + c1) * (2 * cov + c2) / ((mp ** 2 + mg ** 2 + c1) * (p.var() + g.var() + c2)))


def masked_metrics(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> Dict[str, float]:
    P = pred[valid].astype(np.float64)
    G = gt[valid].astype(np.float64)
    m: Dict[str, float] = {}
    for b, name in enumerate(BAND_NAMES):
        rmse = math.sqrt(max(float(((P[:, b] - G[:, b]) ** 2).mean()), 1e-12))
        m[f"RMSE_{name}"] = rmse
        m[f"PSNR_{name}"] = 20 * math.log10(1.0 / rmse)
        m[f"R2_{name}"] = _r2(P[:, b], G[:, b])
        m[f"SSIM_{name}"] = _ssim_global(P[:, b], G[:, b])
        m[f"BIAS_{name}"] = float((P[:, b] - G[:, b]).mean())
    m["PSNR_mean"] = float(np.mean([m[f"PSNR_{n}"] for n in BAND_NAMES]))
    m["R2_mean"] = float(np.mean([m[f"R2_{n}"] for n in BAND_NAMES]))
    cos = (P * G).sum(1) / (np.linalg.norm(P, axis=1) * np.linalg.norm(G, axis=1) + 1e-9)
    m["SAM_deg"] = float(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean())
    for vi, (a, b) in {"NDVI": (3, 1), "NDRE": (3, 2)}.items():
        pv = (P[:, a] - P[:, b]) / (P[:, a] + P[:, b] + 1e-6)
        gv = (G[:, a] - G[:, b]) / (G[:, a] + G[:, b] + 1e-6)
        m[f"{vi}_MAE"] = float(np.abs(pv - gv).mean())
        m[f"{vi}_R2"] = _r2(pv, gv)
        m[f"{vi}_mean_pred"] = float(pv.mean())
        m[f"{vi}_mean_real"] = float(gv.mean())
    return m


# ----------------------------------------------------------------------------- calibration
def fit_per_band(P: np.ndarray, G: np.ndarray, iters: int = 10, delta: float = 0.02) -> Dict[str, List[float]]:
    coefs = []
    for b in range(4):
        X = np.stack([P[:, b], np.ones(len(P))], 1)
        y = G[:, b]
        wts = np.ones(len(P))
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        for _ in range(iters):  # Huber IRLS
            r = np.abs(y - X @ beta)
            wts = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-12))
            Xw = X * wts[:, None]
            beta = np.linalg.solve(X.T @ Xw + 1e-9 * np.eye(2), Xw.T @ y)
        coefs.append([float(beta[0]), float(beta[1])])
    return {"gain_offset": coefs}


def fit_cross(P: np.ndarray, G: np.ndarray, lam: float = 1e-3) -> Dict[str, List]:
    X = np.concatenate([P, np.ones((len(P), 1))], 1)
    W = np.linalg.solve(X.T @ X + lam * len(P) * np.diag([1, 1, 1, 1, 0]), X.T @ G)  # (5,4)
    return {"matrix": W[:4].T.tolist(), "offset": W[4].tolist()}


def apply_calibration(pred: np.ndarray, cal: Dict) -> np.ndarray:
    if "gain_offset" in cal:
        go = np.asarray(cal["gain_offset"], np.float32)
        out = pred * go[:, 0] + go[:, 1]
    else:
        A = np.asarray(cal["matrix"], np.float32)
        out = pred @ A.T + np.asarray(cal["offset"], np.float32)
    return np.clip(out, 0.0, MS4_CACHE_RANGE)


# ----------------------------------------------------------------------------- plots
def save_comparison(path: str, a: AlignedShot, pred: np.ndarray, cal: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def ndvi(x):
        return (x[..., 3] - x[..., 1]) / (x[..., 3] + x[..., 1] + 1e-6)
    v = a.valid
    vmax = np.percentile(a.ms4[v][:, 3], 99.5)
    fig, ax = plt.subplots(2, 4, figsize=(20, 9))
    ax[0, 0].imshow(a.rgb); ax[0, 0].set_title("RGB (aligned to MS grid)")
    ax[0, 1].imshow(a.ms4[..., 3], vmin=0, vmax=vmax, cmap="magma"); ax[0, 1].set_title("NIR real (Stage 2)")
    ax[0, 2].imshow(pred[..., 3], vmin=0, vmax=vmax, cmap="magma"); ax[0, 2].set_title("NIR predicted (raw)")
    ax[0, 3].imshow(cal[..., 3], vmin=0, vmax=vmax, cmap="magma"); ax[0, 3].set_title("NIR predicted (calibrated)")
    ax[1, 0].imshow(np.abs(cal[..., 3] - a.ms4[..., 3]) * v, vmin=0, vmax=vmax * 0.3, cmap="inferno"); ax[1, 0].set_title("|NIR cal - real|")
    ax[1, 1].imshow(ndvi(a.ms4), vmin=-0.2, vmax=0.9, cmap="RdYlGn"); ax[1, 1].set_title("NDVI real")
    ax[1, 2].imshow(ndvi(pred), vmin=-0.2, vmax=0.9, cmap="RdYlGn"); ax[1, 2].set_title("NDVI predicted (raw)")
    ax[1, 3].imshow(ndvi(cal), vmin=-0.2, vmax=0.9, cmap="RdYlGn"); ax[1, 3].set_title("NDVI predicted (calibrated)")
    for x in ax.ravel():
        x.axis("off")
    fig.suptitle(a.info["rgb"]); fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


def save_scatter(path: str, P: np.ndarray, Pc: np.ndarray, G: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    idx = np.random.default_rng(0).choice(len(G), min(len(G), 40000), replace=False)
    fig, ax = plt.subplots(2, 4, figsize=(18, 9))
    for b, n in enumerate(BAND_NAMES):
        for r, (X, t) in enumerate(((P, "raw"), (Pc, "calibrated"))):
            ax[r, b].hexbin(G[idx, b], X[idx, b], gridsize=80, bins="log", cmap="viridis")
            hi = np.percentile(G[:, b], 99.5)
            ax[r, b].plot([0, hi], [0, hi], "r--", lw=1)
            ax[r, b].set_xlim(0, hi); ax[r, b].set_ylim(0, hi)
            ax[r, b].set_title(f"{n} {t}"); ax[r, b].set_xlabel("real"); ax[r, b].set_ylabel("pred")
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


# ----------------------------------------------------------------------------- main
def _mean_dict(rows: List[Dict[str, float]]) -> Dict[str, float]:
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
    return {k: round(float(np.mean([r[k] for r in rows])), 5) for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folders", nargs="+", required=True, help="Stage-2 flight folder(s)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ms_scale", type=float, default=0.5, help="Resample MS grid for speed (0.5 -> 1296x972)")
    ap.add_argument("--every_nth", type=int, default=1)
    ap.add_argument("--max_shots", type=int, default=0)
    ap.add_argument("--calib_frac", type=float, default=0.2)
    ap.add_argument("--calib_mode", default="per_band", choices=("per_band", "cross", "auto"))
    ap.add_argument("--pixels_per_shot", type=int, default=20000)
    ap.add_argument("--n_previews", type=int, default=6)
    ap.add_argument("--export_calib_cache", default="", help="Write patch cache of calibration block for fine-tune")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    dev = torch.device("cuda" if (a.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    model = load_model(a.ckpt, dev)
    shots = []
    for f in a.folders:
        s = discover_shots(f)[:: a.every_nth]
        shots += s[: a.max_shots] if a.max_shots else s
    n_cal = max(1, int(round(len(shots) * a.calib_frac)))
    cal_shots, eval_shots = shots[:n_cal], shots[n_cal:]
    print(f"[stage2] {len(shots)} shots: calibration={len(cal_shots)} evaluation={len(eval_shots)} device={dev}", flush=True)

    rng = np.random.default_rng(0)
    samples = {"cal": ([], []), "eval": ([], [])}
    rows, kept = [], {}
    t0 = time.time()
    for i, s in enumerate(shots):
        split = "cal" if i < n_cal else "eval"
        al = align_shot(s, ms_scale=a.ms_scale)
        if al is None:
            rows.append({"seq": s.seq, "split": split, "status": "align_failed"}); continue
        pred = predict_tiled(model, al.rgb, dev)
        m = masked_metrics(pred, al.ms4, al.valid)
        rows.append({"seq": s.seq, "rgb": al.info["rgb"], "split": split, "status": "ok",
                     "sift_inliers": al.info["sift_inliers"], **{f"raw_{k}": v for k, v in m.items()}})
        vi = np.flatnonzero(al.valid.ravel())
        pick = rng.choice(vi, min(len(vi), a.pixels_per_shot), replace=False)
        samples[split][0].append(pred.reshape(-1, 4)[pick]); samples[split][1].append(al.ms4.reshape(-1, 4)[pick])
        if split == "eval" and len(kept) < a.n_previews and (i - n_cal) % max(1, len(eval_shots) // a.n_previews) == 0:
            kept[s.seq] = (al, pred)
        if (i + 1) % 10 == 0 or i + 1 == len(shots):
            print(f"  {i + 1}/{len(shots)} ({time.time() - t0:.0f}s) last raw PSNR={m['PSNR_mean']:.2f} NDVI_MAE={m['NDVI_MAE']:.3f}", flush=True)

    Pc, Gc = (np.concatenate(x) for x in samples["cal"])
    Pe, Ge = (np.concatenate(x) for x in samples["eval"])
    cals = {"per_band": fit_per_band(Pc, Gc), "cross": fit_cross(Pc, Gc)}
    cal_err = {k: float(((apply_calibration(Pc, c) - Gc) ** 2).mean()) for k, c in cals.items()}
    best = a.calib_mode if a.calib_mode != "auto" else min(cal_err, key=cal_err.get)
    print(f"[calibration] fitted on {len(Pc):,} px: mse per_band={cal_err['per_band']:.3e} cross={cal_err['cross']:.3e} -> use {best}", flush=True)

    # evaluation (pixel pool of never-seen evaluation captures + per-image averages)
    allv = np.ones(len(Ge), bool)
    before = masked_metrics(Pe[:, None, :].reshape(-1, 1, 4), Ge.reshape(-1, 1, 4), allv.reshape(-1, 1))
    after = {k: masked_metrics(apply_calibration(Pe, c).reshape(-1, 1, 4), Ge.reshape(-1, 1, 4), allv.reshape(-1, 1)) for k, c in cals.items()}
    save_scatter(os.path.join(a.out_dir, "scatter_eval_raw_vs_calibrated.png"), Pe, apply_calibration(Pe, cals[best]), Ge)
    for seq, (al, pred) in kept.items():
        calp = apply_calibration(pred.reshape(-1, 4), cals[best]).reshape(pred.shape)
        save_comparison(os.path.join(a.out_dir, f"compare_{seq:04d}.png"), al, pred, calp)
        r = next(x for x in rows if x.get("seq") == seq)
        r.update({f"cal_{k}": v for k, v in masked_metrics(calp, al.ms4, al.valid).items()})

    ok = [r for r in rows if r["status"] == "ok"]
    with open(os.path.join(a.out_dir, "per_image_metrics_stage2.csv"), "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("seq", "rgb", "split", "status"), k))
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.out_dir, "calibration_stage2.json"), "w") as f:
        json.dump({"selected": best, "calibrations": cals, "calib_mse": cal_err, "band_order": BAND_NAMES,
                   "applies_to": "model output in Stage-1 reflectance units (RADIO_SCALE)", "ckpt": a.ckpt}, f, indent=2)
    rnd = lambda d: {k: round(v, 4) for k, v in d.items()}  # noqa: E731
    report = {
        "n_shots": len(shots), "n_ok": len(ok), "n_calibration_shots": len(cal_shots), "n_eval_shots": len(eval_shots),
        "ms_scale": a.ms_scale, "ckpt": a.ckpt, "selected_calibration": best,
        "eval_pixels_BEFORE_calibration": rnd(before),
        "eval_pixels_AFTER_calibration": {k: rnd(v) for k, v in after.items()},
        "per_image_mean_raw_eval": _mean_dict([{k[4:]: v for k, v in r.items() if k.startswith("raw_")} for r in ok if r["split"] == "eval"]) if ok else {},
    }
    with open(os.path.join(a.out_dir, "report_stage2_comparison.json"), "w") as f:
        json.dump(report, f, indent=2)
    keys = ["PSNR_mean", "R2_mean", "SAM_deg", "NDVI_MAE", "NDVI_R2", "NDRE_MAE", "NDRE_R2"]
    print("\n=== Stage-2 evaluation captures: BEFORE vs AFTER calibration ===", flush=True)
    print(f"{'metric':12s} {'before':>10s} {'per_band':>10s} {'cross':>10s}")
    for k in keys:
        print(f"{k:12s} {before[k]:10.4f} {after['per_band'][k]:10.4f} {after['cross'][k]:10.4f}")

    if a.export_calib_cache:
        from m3m_field_dataset import RADIO_SCALE, _finalize_raw_to_npy, _process_one
        os.makedirs(a.export_calib_cache, exist_ok=True)
        nv = max(1, int(len(cal_shots) * 0.15))
        counts = {}
        for split, ss in (("train", cal_shots[:-nv]), ("val", cal_shots[-nv:])):
            r_raw = os.path.join(a.export_calib_cache, f".{split}_rgb.raw")
            m_raw = os.path.join(a.export_calib_cache, f".{split}_ms4.raw")
            tot = 0
            with open(r_raw, "wb") as fr, open(m_raw, "wb") as fm:
                for s in ss:
                    r = _process_one((s, 256, 256, 1.0, 24, 0))
                    if r and "error" not in r and r["n"]:
                        fr.write(np.ascontiguousarray(r["rgb"]).tobytes())
                        fm.write(np.ascontiguousarray(r["ms4"]).tobytes())
                        tot += int(r["n"])
            _finalize_raw_to_npy(r_raw, os.path.join(a.export_calib_cache, f"{split}_rgb.npy"), (tot, 256, 256, 3), np.uint8)
            _finalize_raw_to_npy(m_raw, os.path.join(a.export_calib_cache, f"{split}_ms4.npy"), (tot, 256, 256, 4), np.uint16)
            counts[split] = tot
        with open(os.path.join(a.export_calib_cache, "cache_meta.json"), "w") as f:
            json.dump({"counts": counts, "calib_shots": len(cal_shots), "radio_scale": RADIO_SCALE, "ms_scale": 1.0,
                       "ms4_cache_range": MS4_CACHE_RANGE, "bands": list(BANDS)}, f)
        print(f"[export] Stage-2 calibration-block cache -> {a.export_calib_cache} ({counts})", flush=True)


if __name__ == "__main__":
    main()
