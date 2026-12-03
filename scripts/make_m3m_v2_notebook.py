#!/usr/bin/env python3
"""Generate rgb_to_m3m_pipeline/Train_M3M_v2_LocalContext_Joint.ipynb (Colab, Architecture Drawing #21).

Model v2 = PhenoPhysSpectralNet with local context (no tile/block artefacts) trained jointly on
Stage-1 patches + the 20% Stage-2 calibration patches, then evaluated on the SAME 80% unseen Stage-2 shots
as v1 so the comparison table is apples-to-apples.

Re-uses the thread-safe Drive helper cell of Train_M3M_Field_Stage1_Calibrate_Stage2.ipynb.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.join(HERE, "..", "rgb_to_m3m_pipeline")
train_nb = json.load(open(os.path.join(PIPE, "Train_M3M_Field_Stage1_Calibrate_Stage2.ipynb"), encoding="utf-8"))
helper_src = "".join(train_nb["cells"][2]["source"])
assert "def restore_dir" in helper_src and "def download_flight" in helper_src

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md("""
# Model v2 — RGB → G/R/RE/NIR (Mavic 3M): ngữ cảnh cục bộ + huấn luyện chung Chu kỳ 1 + 20% Chu kỳ 2

**Khác gì v1?**
1. **Hết vệt khối/ô vuông** trên NIR: các lớp "nén toàn cục" (SE + Gram phổ) đổi sang **cục bộ** (~100 px quanh mỗi điểm)
   → kết quả không còn phụ thuộc kích thước ô cắt khi suy luận. Cùng bộ trọng số với v1 → khởi tạo thẳng từ `run_stage1`.
2. **Huấn luyện chung**: 6.208 patch Chu kỳ 1 + 1.464 patch của **20% đầu Chu kỳ 2** (lặp ×2) → model thấy cả 2 giai đoạn lúa.
3. Đánh giá trên **đúng 80% ảnh Chu kỳ 2 còn lại** (chưa từng thấy) như v1 → bảng so sánh v1 vs v2 ở ô cuối.

**Cách chạy:** Runtime → *Change runtime type* → **T4 GPU** → *Run all*. Mỗi bước lưu ngay lên Drive
(`Training_RGB2MS/Checkpoints/run_v2`, `stage2_compare_v2`) → Colab ngắt thì chạy lại, tự bỏ qua bước đã xong.
Thời gian ước tính (T4): huấn luyện ~60–80 phút + tải & đánh giá Chu kỳ 2 ~40–60 phút.
""")

code("""
# ==== 1. CẤU HÌNH ====
DATA_ROOT_ID = "1UdV4Yk3j60TUxz_gCTezM1zsDlMgrfQf"   # DATA RAW+ XU LY 2/4 STAGE
DEVICE = "auto"            # "auto" (CUDA nếu có) | "cuda" | "xla" (TPU) | "cpu"
EPOCHS = 30
BATCH = 32
LR = 4e-4                  # khởi tạo từ v1 nên dùng LR thấp hơn lần đầu (6e-4)
EXTRA_REPEAT = 2           # lặp patch Chu kỳ 2 ×2 để cân bằng với Chu kỳ 1
STAGE2_EVERY_NTH = 1       # phải = 1 để tập đánh giá 80% trùng với v1
DOWNLOAD_WORKERS = 6
FORCE_REBUILD = False      # False = tự khôi phục bước đã xong từ Drive
""")

code(helper_src)

code("""
# ==== 3. TẢI MÃ NGUỒN (bản mới có arch 'phenophys_local' + --extra_cache_dir) ====
CODE = "/content/code"
cid = child(TRAIN_ROOT_ID, "code")
for f in ls(cid):
    download(f["id"], os.path.join(CODE, f["name"]), expected_size=int(f["size"]) if f.get("size") else None,
             force=f["name"].endswith(".py"))
import subprocess
assert "phenophys_local" in open(os.path.join(CODE, "models.py"), encoding="utf-8").read(), "models.py trên Drive chưa cập nhật v2"
assert "--extra_cache_dir" in open(os.path.join(CODE, "train_m3m_field.py"), encoding="utf-8").read(), "train_m3m_field.py chưa cập nhật v2"
INIT_V1 = "/content/models/run_stage1/best_m3m_field.pt"
download(child(child(CKPT_ROOT_ID, "run_stage1"), "best_m3m_field.pt"), INIT_V1)
print("CODE =", CODE, "| INIT (v1) =", INIT_V1)
""")

code("""
# ==== 4. KHÔI PHỤC 2 BỘ CACHE PATCH ĐÃ CÓ TRÊN DRIVE (không cần tải lại ảnh thô Chu kỳ 1) ====
CACHE1 = "/content/cache_stage1"
CACHE2 = "/content/cache_stage2_calib"
assert restore_dir(CKPT_ROOT_ID, "cache_stage1", CACHE1, "cache_meta.json"), "Thiếu Checkpoints/cache_stage1"
assert restore_dir(CKPT_ROOT_ID, "cache_stage2_calib", CACHE2, "cache_meta.json"), "Thiếu Checkpoints/cache_stage2_calib"
for d in (CACHE1, CACHE2):
    print(d, json.load(open(f"{d}/cache_meta.json"))["counts"])
!df -h /content | tail -1
""")

code("""
# ==== 5. HUẤN LUYỆN MODEL v2 (ngữ cảnh cục bộ + chung Chu kỳ 1 & 20% Chu kỳ 2) → LƯU DRIVE ====
RUNV2 = "/content/run_v2"
if not restore_dir(CKPT_ROOT_ID, "run_v2", RUNV2, "training_report_stage1.json"):
    run_py([
        "train_m3m_field.py",
        "--cache_dir", CACHE1,
        "--extra_cache_dir", CACHE2,
        "--extra_repeat", str(EXTRA_REPEAT),
        "--out_dir", RUNV2,
        "--arch", "phenophys_local",
        "--init", INIT_V1,
        "--epochs", str(EPOCHS),
        "--batch_size", str(BATCH),
        "--lr", str(LR),
        "--device", DEVICE,
        "--workers", "2",
    ], cwd=CODE)
    upload_dir(RUNV2, CKPT_ROOT_ID, "run_v2")
rep_v2 = json.load(open(f"{RUNV2}/training_report_stage1.json"))
bv = rep_v2["best_val"]
print("Best epoch:", rep_v2["best_epoch"], "| Stage-1 val NDVI_R2 =", bv.get("NDVI_R2"),
      "| Stage-2(20%) val NDVI_R2 =", bv.get("extra_cache_stage2_calib", {}).get("NDVI_R2"))
""")

code("""
# ==== 6. ĐÁNH GIÁ v2 TRÊN 80% ẢNH CHU KỲ 2 CHƯA THẤY (cùng tập với v1) → LƯU DRIVE ====
CMPV2 = "/content/stage2_compare_v2"
if not restore_dir(CKPT_ROOT_ID, "stage2_compare_v2", CMPV2, "report_stage2_comparison.json"):
    if not torch.cuda.is_available():
        print("[CẢNH BÁO] Không có GPU: đánh giá 354 ảnh bằng CPU mất ~2–3 giờ. Nên đổi Runtime -> T4 GPU.")
    S2_DIRS = []
    s2 = child(child(DATA_ROOT_ID, "Stage2_28-11-2026"), "Raw_RGB_MS")
    for f in sorted(ls(s2), key=lambda x: x["name"]):
        if f["mimeType"] == "application/vnd.google-apps.folder":
            d = f"/content/data/stage2/{f['name']}"
            download_flight(f["id"], d, every_nth=STAGE2_EVERY_NTH)
            S2_DIRS.append(d)
    run_py([
        "calibrate_stage2.py",
        "--folders", *S2_DIRS,
        "--ckpt", f"{RUNV2}/best_m3m_field.pt",
        "--out_dir", CMPV2,
        "--ms_scale", "0.5",
        "--calib_frac", "0.2",
        "--calib_mode", "per_band",
    ], cwd=CODE)
    upload_dir(CMPV2, CKPT_ROOT_ID, "stage2_compare_v2")
""")

code("""
# ==== 7. BẢNG SO SÁNH v1 vs v2 (80% ảnh Chu kỳ 2 chưa thấy, sau hiệu chỉnh per_band) ====
from IPython.display import Image, display
CMPV1 = "/content/stage2_compare_stage1model"
os.makedirs(CMPV1, exist_ok=True)
download(child(child(CKPT_ROOT_ID, "stage2_compare_stage1model"), "report_stage2_comparison.json"),
         f"{CMPV1}/report_stage2_comparison.json")
KEYS = ["NDVI_MAE", "NDVI_R2", "NDRE_MAE", "NDRE_R2", "R2_RE_730nm", "R2_NIR_860nm", "PSNR_NIR_860nm", "PSNR_mean", "SAM_deg"]
rows = {}
for name, d in (("v1 (run_stage1)", CMPV1), ("v2 (local+joint)", CMPV2)):
    r = json.load(open(f"{d}/report_stage2_comparison.json"))
    rows[name + " | trước HC"] = r["eval_pixels_BEFORE_calibration"]
    rows[name + " | sau HC"] = r["eval_pixels_AFTER_calibration"][r["selected_calibration"]]
print(f"{'':32s}" + "".join(f"{k:>15s}" for k in KEYS))
for name, m in rows.items():
    print(f"{name:32s}" + "".join(f"{m.get(k, float('nan')):15.4f}" for k in KEYS))
print("\\nNgưỡng tham khảo: NDVI MAE ≤0.05 tốt, ≤0.03 rất tốt | NDVI R² ≥0.85 | PSNR ≥30 tốt")
display(Image(f"{CMPV2}/scatter_eval_raw_vs_calibrated.png"))
for f in sorted(os.listdir(CMPV2)):
    if f.startswith("compare_"):
        display(Image(f"{CMPV2}/{f}"))
print("Model v2 + báo cáo: https://drive.google.com/drive/folders/" + CKPT_ROOT_ID)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                    "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(PIPE, "Train_M3M_v2_LocalContext_Joint.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", os.path.normpath(out))
