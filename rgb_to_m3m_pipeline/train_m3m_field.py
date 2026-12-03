"""Fine-tune PhenoPhysSpectralNet (RGB -> G/R/RE/NIR) on aligned real-field Mavic 3M patches.

Inputs: patch cache built by ``m3m_field_dataset.py`` (Stage 1, 24/10/2026).
Devices: ``--device auto`` picks CUDA (with AMP) > TPU (torch_xla) > CPU.

Example (Colab/Kaggle GPU):
    python train_m3m_field.py --cache_dir /content/cache_stage1 --out_dir /content/run_stage1 \
        --init trained_model_final/best_phenophys_rgb_to_m3m.pt --epochs 30 --batch_size 32
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from losses import BiophysicalSpectralLoss
from m3m_field_dataset import MS4_CACHE_RANGE
from models import build_model
from spectral_physics import M3M_BAND_NAMES, _ssim_2d, compute_ndre, compute_ndvi


# ----------------------------------------------------------------------------- device
def pick_device(name: str):
    if name in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda"), "cuda"
    if name in ("auto", "xla"):
        try:
            import torch_xla.core.xla_model as xm  # type: ignore
            return xm.xla_device(), "xla"
        except Exception:  # noqa: BLE001
            if name == "xla":
                raise
    return torch.device("cpu"), "cpu"


# ----------------------------------------------------------------------------- data
class FieldPatchDataset(Dataset):
    def __init__(self, cache_dir: str, split: str, crop: int = 0, train: bool = True,
                 scale_range: Tuple[float, float] = (0.625, 1.0)) -> None:
        self.rgb = np.load(os.path.join(cache_dir, f"{split}_rgb.npy"), mmap_mode="r")
        self.ms4 = np.load(os.path.join(cache_dir, f"{split}_ms4.npy"), mmap_mode="r")
        self.crop = crop
        self.train = train
        self.scale_range = scale_range

    def __len__(self) -> int:
        return int(self.rgb.shape[0])

    def __getitem__(self, i: int):
        rgb = self.rgb[i].astype(np.float32) / 255.0
        ms = self.ms4[i].astype(np.float32) / 65535.0 * MS4_CACHE_RANGE
        ms = np.clip(ms, 0.0, 1.0)  # model output range is sigmoid [0,1]
        h, w = rgb.shape[:2]
        c = self.crop or h
        if self.train and self.scale_range[0] < 1.0:
            # GSD augmentation: Stage 1 flown at 50 m, Stage 2 at 80 m (x0.625)
            s = np.random.uniform(max(self.scale_range[0], c / h), self.scale_range[1])
            if s < 0.999:
                sz = (int(round(w * s)), int(round(h * s)))
                rgb = cv2.resize(rgb, sz, interpolation=cv2.INTER_AREA)
                ms = cv2.resize(ms, sz, interpolation=cv2.INTER_AREA)
                h, w = rgb.shape[:2]
        if c < h:
            y = np.random.randint(0, h - c + 1) if self.train else (h - c) // 2
            x = np.random.randint(0, w - c + 1) if self.train else (w - c) // 2
            rgb, ms = rgb[y:y + c, x:x + c], ms[y:y + c, x:x + c]
        if self.train:
            k = np.random.randint(4)
            rgb, ms = np.rot90(rgb, k), np.rot90(ms, k)
            if np.random.rand() < 0.5:
                rgb, ms = rgb[:, ::-1], ms[:, ::-1]
            # mild exposure jitter on the RGB only (camera auto-exposure varies between flights)
            g = np.random.uniform(0.85, 1.15)
            gamma = np.random.uniform(0.9, 1.1)
            rgb = np.clip(rgb * g, 0, 1) ** gamma
        return (torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))),
                torch.from_numpy(np.ascontiguousarray(ms.transpose(2, 0, 1))))


class FieldLoss(nn.Module):
    """Biophysical loss (L1/MRAE/SAM/grad/VI) + direct MSE on bands and NDVI/NDRE."""

    def __init__(self) -> None:
        super().__init__()
        self.base = BiophysicalSpectralLoss(w_l1=1.0, w_mrae=0.5, w_sam=0.25, w_grad=0.35, w_vi=0.65)

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        base, parts = self.base(pred, gt, None)
        bw = torch.tensor([1.0, 1.0, 1.6, 1.8], device=pred.device, dtype=pred.dtype)[None, :, None, None]
        mse = (((pred - gt) ** 2) * bw).mean() / bw.mean()
        vi = ((compute_ndvi(pred) - compute_ndvi(gt)) ** 2).mean() + ((compute_ndre(pred) - compute_ndre(gt)) ** 2).mean()
        return base + 4.0 * mse + 0.75 * vi, parts


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device, max_batches: int = 0) -> Dict[str, float]:
    """Streaming exact spectral evaluation (<30 MB RAM regardless of validation set size)."""
    model.eval()
    use_amp = getattr(device, "type", "") == "cuda"
    n_pix = 0
    n_img = 0
    sse = np.zeros(4, np.float64)
    mrae_sum = np.zeros(4, np.float64)
    g_sum = np.zeros(4, np.float64)
    g_sq = np.zeros(4, np.float64)
    ssim_sum = np.zeros(4, np.float64)
    sam_sum = 0.0

    # Vegetation index accumulators: NDVI(3,1), NDRE(3,2), GNDVI(3,0)
    vi_specs = (("NDVI", 3, 1, True), ("NDRE", 3, 2, True), ("GNDVI", 3, 0, False))
    vi_acc = {k: {"abs": 0.0, "sse": 0.0, "g": 0.0, "g2": 0.0} for k, _, _, _ in vi_specs}

    for i, (rgb, ms) in enumerate(loader):
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            pred_t = model(rgb.to(device, non_blocking=True))
        p = np.clip(pred_t.float().cpu().numpy(), 0.0, 1.0)
        g = np.clip(ms.numpy(), 0.0, 1.0)
        bs, _, h, w = p.shape
        n_img += bs
        n_pix += bs * h * w

        for b in range(4):
            pb = p[:, b].astype(np.float64, copy=False)
            gb = g[:, b].astype(np.float64, copy=False)
            diff = pb - gb
            sse[b] += float(np.sum(diff * diff))
            mrae_sum[b] += float(np.sum(np.abs(diff) / (gb + 0.05)))
            g_sum[b] += float(np.sum(gb))
            g_sq[b] += float(np.sum(gb * gb))
            for j in range(bs):
                ssim_sum[b] += _ssim_2d(p[j, b], g[j, b])

        # Spectral Angle Mapper (SAM) per patch
        dot = np.sum(p * g, axis=1)
        denom = np.linalg.norm(p, axis=1) * np.linalg.norm(g, axis=1) + 1e-8
        sam_sum += float(np.degrees(np.arccos(np.clip(dot / denom, -1.0, 1.0))).mean(axis=(1, 2)).sum())

        # Vegetation indices
        for name, hi, lo, _ in vi_specs:
            pv = (p[:, hi] - p[:, lo]) / (p[:, hi] + p[:, lo] + 1e-5)
            gv = (g[:, hi] - g[:, lo]) / (g[:, hi] + g[:, lo] + 1e-5)
            d = (pv - gv).astype(np.float64)
            gv64 = gv.astype(np.float64)
            a = vi_acc[name]
            a["abs"] += float(np.sum(np.abs(d)))
            a["sse"] += float(np.sum(d * d))
            a["g"] += float(np.sum(gv64))
            a["g2"] += float(np.sum(gv64 * gv64))

        if max_batches and i + 1 >= max_batches:
            break

    n_pix = max(n_pix, 1)
    n_img = max(n_img, 1)
    metrics: Dict[str, float] = {}
    psnrs, ssims, mraes, rmses = [], [], [], []
    for b, bname in enumerate(M3M_BAND_NAMES):
        mse = sse[b] / n_pix
        rmse = math.sqrt(max(mse, 1e-12))
        psnr = 20.0 * math.log10(1.0 / max(rmse, 1e-8))
        mrae = mrae_sum[b] / n_pix
        ssim = ssim_sum[b] / n_img
        ss_tot = g_sq[b] - (g_sum[b] * g_sum[b]) / n_pix
        r2 = 0.0 if ss_tot < 1e-12 else 1.0 - sse[b] / ss_tot
        metrics[f"PSNR_{bname}"] = round(psnr, 3)
        metrics[f"SSIM_{bname}"] = round(ssim, 4)
        metrics[f"RMSE_{bname}"] = round(rmse, 5)
        metrics[f"MRAE_{bname}"] = round(mrae, 4)
        metrics[f"R2_{bname}"] = round(r2, 4)
        psnrs.append(psnr); ssims.append(ssim); mraes.append(mrae); rmses.append(rmse)

    metrics["PSNR_mean"] = round(float(np.mean(psnrs)), 3)
    metrics["SSIM_mean"] = round(float(np.mean(ssims)), 4)
    metrics["RMSE_mean"] = round(float(np.mean(rmses)), 5)
    metrics["MRAE_mean"] = round(float(np.mean(mraes)), 4)
    metrics["SAM_deg"] = round(sam_sum / n_img, 3)

    for name, _, _, want_rmse in vi_specs:
        a = vi_acc[name]
        ss_tot = a["g2"] - (a["g"] * a["g"]) / n_pix
        r2 = 0.0 if ss_tot < 1e-12 else 1.0 - a["sse"] / ss_tot
        metrics[f"{name}_MAE"] = round(a["abs"] / n_pix, 4)
        if want_rmse:
            metrics[f"{name}_RMSE"] = round(math.sqrt(max(a["sse"] / n_pix, 1e-12)), 4)
        metrics[f"{name}_R2"] = round(r2, 4)
    return metrics


@torch.no_grad()
def update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    for e, m in zip(ema.parameters(), model.parameters()):
        e.mul_(decay).add_(m.detach(), alpha=1 - decay)
    for e, m in zip(ema.buffers(), model.buffers()):
        e.copy_(m)


def save_ckpt(path: str, model: nn.Module, args, epoch: int, metrics: Dict[str, float], cache_meta: dict) -> None:
    torch.save({
        "arch": args.arch, "base_ch": args.base_ch, "band_names": M3M_BAND_NAMES, "epoch": epoch,
        "val_metrics": metrics, "radio_scale": cache_meta.get("radio_scale"),
        "ms_scale": cache_meta.get("ms_scale"), "model_state_dict": model.state_dict(),
        "source": "Stage1 24-10-2026 field fine-tune" + (" + joint " + ",".join(getattr(args, "extra_cache_dir", []) or []) if getattr(args, "extra_cache_dir", None) else ""),
    }, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--init", default="", help="Checkpoint to start from (pretrained PhenoPhys)")
    ap.add_argument("--arch", default="phenophys_lite")
    ap.add_argument("--base_ch", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--crop", type=int, default=160)
    ap.add_argument("--min_scale", type=float, default=0.625, help="GSD aug lower bound (50 m -> 80 m = 0.625)")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--max_batches_per_epoch", type=int, default=0)
    ap.add_argument("--val_max_batches", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "xla", "cpu"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--extra_cache_dir", nargs="*", default=[],
                    help="Model v2 joint training: extra patch caches (e.g. cache_stage2_calib, 20%% Stage-2 shots)")
    ap.add_argument("--extra_repeat", type=int, default=2, help="Oversample factor for each extra train cache")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.cache_dir, "cache_meta.json")) as f:
        cache_meta = json.load(f)
    device, kind = pick_device(args.device)
    print(f"=== device={device} ({kind}) | cache={cache_meta['counts']} ===", flush=True)
    if kind == "cpu":
        print("[WARN] Đang chạy bằng CPU (rất chậm). Hãy đổi Colab Runtime -> T4 GPU hoặc TPU v5e!", flush=True)

    tr = FieldPatchDataset(args.cache_dir, "train", crop=args.crop, train=True, scale_range=(args.min_scale, 1.0))
    va = FieldPatchDataset(args.cache_dir, "val", crop=0, train=False)
    tl = DataLoader(tr, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True,
                    pin_memory=kind == "cuda", persistent_workers=args.workers > 0)
    vl = DataLoader(va, batch_size=max(4, args.batch_size // 2), shuffle=False, num_workers=0)
    extra_vl = []
    if args.extra_cache_dir:
        parts = [tr]
        for d in args.extra_cache_dir:
            ex = FieldPatchDataset(d, "train", crop=args.crop, train=True, scale_range=(1.0, 1.0))
            parts += [ex] * max(1, args.extra_repeat)
            exv = FieldPatchDataset(d, "val", crop=0, train=False)
            extra_vl.append((os.path.basename(os.path.normpath(d)),
                             DataLoader(exv, batch_size=max(4, args.batch_size // 2), shuffle=False, num_workers=0)))
            print(f"[joint] + {d}: train {len(ex)} x{max(1, args.extra_repeat)} | val {len(exv)}", flush=True)
        tl = DataLoader(ConcatDataset(parts), batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        drop_last=True, pin_memory=kind == "cuda", persistent_workers=args.workers > 0)
    if kind == "xla":
        import torch_xla.distributed.parallel_loader as pl  # type: ignore

    if args.arch == "phenophys_gpu":
        args.base_ch = 64
    model = build_model(args.arch, base_ch=args.base_ch)
    if args.init and os.path.isfile(args.init):
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck["model_state_dict"], strict=False)
        print(f"[init] {args.init} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    model.to(device)
    ema = copy.deepcopy(model).eval()

    def score_of(m: Dict[str, float]) -> float:
        return m["PSNR_mean"] + 10 * m.get("NDVI_R2", 0) + 10 * m.get("NDRE_R2", 0)

    def eval_all(net: nn.Module) -> Dict[str, float]:
        """Stage-1 val metrics (top level) + per extra cache val (``extra_<name>``); joint score = mean."""
        m = evaluate(net, vl, device, args.val_max_batches)
        scores = [score_of(m)]
        for name, loader in extra_vl:
            mx = evaluate(net, loader, device, args.val_max_batches)
            m[f"extra_{name}"] = mx
            scores.append(score_of(mx))
            print(f"    [val {name}] PSNR={mx['PSNR_mean']:.2f} NIR_R2={mx['R2_NIR_860nm']:.3f} "
                  f"NDVI_R2={mx.get('NDVI_R2', 0):.3f} NDRE_R2={mx.get('NDRE_R2', 0):.3f}", flush=True)
        m["joint_score"] = float(np.mean(scores))
        return m

    base = eval_all(model)
    print(f"[baseline pretrained on Stage-1 val] PSNR={base['PSNR_mean']:.2f} NIR_R2={base['R2_NIR_860nm']:.3f} "
          f"NDVI_R2={base.get('NDVI_R2', 0):.3f}", flush=True)

    crit = FieldLoss().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (args.max_batches_per_epoch or len(tl))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(steps, 1), pct_start=0.1)
    use_amp = kind == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_path = os.path.join(args.out_dir, "best_m3m_field.pt")
    best_score, history = -1e9, []
    save_ckpt(best_path, model, args, 0, base, cache_meta)
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); tot = n = 0
        it = pl.MpDeviceLoader(tl, device) if kind == "xla" else tl
        for rgb, ms in it:
            rgb, ms = rgb.to(device, non_blocking=True), ms.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred = model(rgb)
            loss, _ = crit(pred.float(), ms)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            if kind == "xla":
                import torch_xla.core.xla_model as xm  # type: ignore
                xm.optimizer_step(opt)
            else:
                scaler.step(opt); scaler.update()
            sched.step(); update_ema(ema, model, args.ema)
            tot += float(loss.detach()); n += 1
            if args.max_batches_per_epoch and n >= args.max_batches_per_epoch:
                break
        m = eval_all(ema)
        score = m["joint_score"]
        mark = ""
        if score > best_score:
            best_score, mark = score, " *BEST*"
            save_ckpt(best_path, ema, args, ep, m, cache_meta)
        history.append({"epoch": ep, "loss": tot / max(n, 1), "sec": time.time() - t0, **m})
        print(f"Ep {ep:03d}/{args.epochs} {time.time() - t0:.0f}s loss={tot / max(n, 1):.4f} | PSNR={m['PSNR_mean']:.2f} "
              f"SSIM={m['SSIM_mean']:.3f} SAM={m.get('SAM_deg', 0):.2f} RE_R2={m['R2_RE_730nm']:.3f} "
              f"NIR_R2={m['R2_NIR_860nm']:.3f} NDVI_R2={m.get('NDVI_R2', 0):.3f} NDRE_R2={m.get('NDRE_R2', 0):.3f}{mark}", flush=True)
        with open(os.path.join(args.out_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=1)

    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model_cpu = build_model(args.arch, base_ch=args.base_ch)
    model_cpu.load_state_dict(best["model_state_dict"])
    onnx_diff = None
    try:
        from train_rgb_to_m3m import export_verified_onnx
        onnx_diff = export_verified_onnx(model_cpu, os.path.join(args.out_dir, "m3m_field_stage1.onnx"), 256)
    except Exception as e:  # noqa: BLE001
        print(f"[onnx] export skipped: {e}", flush=True)
    report = {"baseline_pretrained_val": base, "best_epoch": best["epoch"], "best_val": best["val_metrics"],
              "onnx_max_abs_diff": onnx_diff, "cache": cache_meta.get("counts"), "args": vars(args)}
    with open(os.path.join(args.out_dir, "training_report_stage1.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({"baseline": base.get("PSNR_mean"), "best": best["val_metrics"].get("PSNR_mean")}), flush=True)


if __name__ == "__main__":
    main()
