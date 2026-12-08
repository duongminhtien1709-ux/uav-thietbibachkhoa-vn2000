#!/usr/bin/env python3
"""Generate rgb_to_m3m_pipeline/Virtual_MS_From_RGB.ipynb (Colab):
Drive RGB flight folder (Phantom 4 RTK / M3M _D.JPG) -> virtual M3M _MS_G/_MS_R/_MS_RE/_MS_NIR.TIF
(same size, same EXIF/GPS/XMP) -> Drive, in resumable batches. Architecture Drawing #20.

Re-uses the thread-safe Drive helper cell of Train_M3M_Field_Stage1_Calibrate_Stage2.ipynb.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.join(HERE, "..", "rgb_to_m3m_pipeline")
train_nb = json.load(open(os.path.join(PIPE, "Train_M3M_Field_Stage1_Calibrate_Stage2.ipynb"), encoding="utf-8"))
helper_src = "".join(train_nb["cells"][2]["source"])  # cell "2. CÀI THƯ VIỆN, XÁC THỰC GOOGLE DRIVE ..."
assert "def upload_dir" in helper_src and "def download" in helper_src

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md("""
# Ảnh RGB RAW → Ảnh phổ RAW giả lập kiểu Mavic 3M (`_MS_G / _MS_R / _MS_RE / _MS_NIR.TIF`) — Hướng 3 Chống Sọc Sentinel-2

1 ảnh RGB (`DJI_0001.JPG` của Phantom 4 RTK hoặc `DJI_..._D.JPG` của M3M) → 4 ảnh phổ **cùng kích thước, cùng tâm ảnh,
cùng EXIF/GPS/XMP** → nạp thẳng vào Pix4D / Metashape / DJI Terra / ODM như ảnh chụp thật.

**Hướng 3 (Bản vẽ #22 & #23 — mặc định Model v2 `run_v2` · Sóc Trăng CK1+CK2):**
- Độ nét tán lá `1,25–2,5 cm` từ AI RGB→4 kênh (`G, R, RE, NIR`), mặc định **`run_v2`** (`phenophys_local`).
- **Tự tải Sentinel-2 L2A** đúng ngày bay (lọc bỏ mây mỏng `SCL=7`) và **neo mặt phẳng tỷ lệ trơn** → **không bị sọc/ô vuông (`1,00×`)**, đồng nhất tất cả chỉ số (`NDVI, NDRE, GNDVI, OSAVI`).
- **Chốt an toàn tự động:** S2 sạch & lệch `≤ 3 ngày` → neo trơn `10 m`; lệch `4–7 ngày` → neo mềm cấp thửa `30 m`; mây kín `> 7 ngày` → tự chuyển sang dự phòng ngưỡng `CK3/CK4`.
- **Ô 6 (tuỳ chọn):** Neo trực tiếp lên **Orthomosaic 4 kênh đã ghép** (Pix4D/Metashape/Terra) — khuyên dùng để khớp toạ độ RTK/VN2000 tuyệt đối 100%.

> Ảnh đầu ra là **phản xạ đã hiệu chỉnh** (`DN = ρ × 65535`). Trong phần mềm, **tắt hiệu chỉnh phản xạ / bức xạ mặt trời**
> (Pix4D: *Radiometric correction = None*; Metashape: bỏ *Calibrate Reflectance*).
""")

code("""
# ==== 1. CẤU HÌNH ====
DATA_ROOT_ID = "1UdV4Yk3j60TUxz_gCTezM1zsDlMgrfQf"   # DATA RAW+ XU LY 2/4 STAGE
INPUT_FOLDER_ID = ""            # <-- ID thư mục ảnh RGB trên Drive (phần cuối link .../folders/<ID>)
OUTPUT_NAME = "Lan_bay_moi"      # tên thư mục kết quả trên Drive
MODEL_CHOICE = "run_v2"         # "run_v2" (mặc định: chung CK1+CK2, ngữ cảnh cục bộ) | "run_stage1" (v1) | "run_stage2ft"
MODEL_GSD_CM = {"run_stage1": 3.0, "run_v2": 3.7, "run_stage2ft": 7.4}[MODEL_CHOICE]
USE_STAGE2_CALIBRATION = False  # True chỉ khi bay bằng M3M ở giai đoạn giống chu kỳ 2
ALTITUDE_M = 0                  # 0 = đọc độ cao bay từ XMP; nhập tay nếu ảnh thiếu RelativeAltitude

# --- Hướng 3: Neo phổ trơn chống sọc Sentinel-2 L2A + Dự phòng CK3/CK4 ---
ENABLE_S2_ANCHOR = True         # True = bật Hướng 3; False = chỉ chạy AI RGB->MS thô
FLIGHT_DATE = ""                # "" = tự đọc từ EXIF ảnh; hoặc nhập "2026-12-20" (CK3) / "2027-01-16" (CK4)
STAGE_PRESET_FALLBACK = "ck3_booting"  # "none" | "ck3_booting" (20/12) | "ck4_ripening" (16/01)
S2_SCALE_MODE = "m3m"           # "m3m" (khớp thang CK1/CK2) | "boa" (phản xạ bề mặt chuẩn 0..1)
S2_FORCE_MODE = "auto"          # "auto" (khuyên dùng) | "s2_10m_smooth" | "s2_30m_soft" | "stage_preset_fallback"

BATCH_FRAMES = 40               # số ảnh mỗi lô (tải -> xử lý -> lưu Drive -> xoá máy ảo)
DOWNLOAD_WORKERS = 6
FORCE_REBUILD = False
assert INPUT_FOLDER_ID, "Hãy dán ID thư mục ảnh RGB vào INPUT_FOLDER_ID"
""")

code(helper_src.replace(
    "!pip -q install tifffile imagecodecs onnx onnxruntime opencv-python-headless",
    "!pip -q install tifffile imagecodecs onnx onnxruntime opencv-python-headless rasterio pyproj scipy\n"
    "!apt-get -qq install -y libimage-exiftool-perl > /dev/null && exiftool -ver"))

code("""
# ==== 3. TẢI MÃ NGUỒN + MODEL ĐÃ HUẤN LUYỆN TỪ DRIVE ====
CODE = "/content/code"
cid = child(TRAIN_ROOT_ID, "code")
for f in ls(cid):
    download(f["id"], os.path.join(CODE, f["name"]), expected_size=int(f["size"]) if f.get("size") else None,
             force=f["name"].endswith(".py"))
mdir = child(CKPT_ROOT_ID, MODEL_CHOICE)
CKPT = f"/content/models/{MODEL_CHOICE}/best_m3m_field.pt"
download(child(mdir, "best_m3m_field.pt"), CKPT)
CAL = ""
if USE_STAGE2_CALIBRATION:
    sub = {"run_stage1": "stage2_compare_stage1model", "run_v2": "stage2_compare_v2",
           "run_stage2ft": "stage2_compare_ftmodel"}[MODEL_CHOICE]
    CAL = f"/content/models/{sub}/calibration_stage2.json"
    download(child(child(CKPT_ROOT_ID, sub), "calibration_stage2.json"), CAL)
assert os.path.isfile(os.path.join(CODE, "virtual_ms_from_rgb.py")), "Thiếu virtual_ms_from_rgb.py trong Training_RGB2MS/code"
assert os.path.isfile(os.path.join(CODE, "sentinel2_anchor.py")), "Thiếu sentinel2_anchor.py trong Training_RGB2MS/code"
print("Model:", CKPT, "| GSD model:", MODEL_GSD_CM, "cm | Neo S2:", ENABLE_S2_ANCHOR, "| Dự phòng:", STAGE_PRESET_FALLBACK)
""")

code("""
# ==== 4. XỬ LÝ THEO LÔ: TẢI RGB -> GIẢ LẬP 4 KÊNH + NEO S2 TRƠN -> LƯU DRIVE (TỰ BỎ QUA ẢNH ĐÃ XONG) ====
import glob
OUT_PARENT = mkdir(TRAIN_ROOT_ID, "Virtual_MS")
OUT_ID = mkdir(OUT_PARENT, OUTPUT_NAME)
rgb_files = sorted([f for f in ls(INPUT_FOLDER_ID) if f["name"].lower().endswith((".jpg", ".jpeg"))],
                   key=lambda f: f["name"])
done_names = {f["name"] for f in ls(OUT_ID)}
def _prefix(n):
    s = os.path.splitext(n)[0]
    return s[:-2] if s.upper().endswith("_D") else s
todo = [f for f in rgb_files if f"{_prefix(f['name'])}_MS_NIR.TIF" not in done_names]
print(f"Tổng {len(rgb_files)} ảnh RGB | đã xong {len(rgb_files) - len(todo)} | còn {len(todo)}")
dev = "cuda" if torch.cuda.is_available() else "cpu"
S2_CACHE = "/content/s2_anchor_flight.npz"
if os.path.exists(S2_CACHE):
    os.remove(S2_CACHE)
for b in range(0, len(todo), BATCH_FRAMES):
    lot = todo[b:b + BATCH_FRAMES]
    IN_DIR, OUT_DIR = "/content/vms_in", "/content/vms_out"
    shutil.rmtree(IN_DIR, ignore_errors=True); shutil.rmtree(OUT_DIR, ignore_errors=True)
    with cf.ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as ex:
        list(ex.map(lambda f: download(f["id"], os.path.join(IN_DIR, f["name"]),
                                       int(f["size"]) if f.get("size") else None), lot))
    args = ["virtual_ms_from_rgb.py", "--input", IN_DIR, "--ckpt", CKPT, "--out_dir", OUT_DIR,
            "--model_gsd_cm", str(MODEL_GSD_CM), "--device", dev, "--no_copy_rgb"]
    if CAL: args += ["--calibration", CAL]
    if ALTITUDE_M: args += ["--altitude_m", str(ALTITUDE_M)]
    if ENABLE_S2_ANCHOR:
        args += ["--s2_anchor", S2_CACHE if os.path.exists(S2_CACHE) else "auto",
                 "--s2_scale_mode", S2_SCALE_MODE, "--stage_preset", STAGE_PRESET_FALLBACK,
                 "--s2_force_mode", S2_FORCE_MODE]
        if FLIGHT_DATE:
            args += ["--s2_flight_date", FLIGHT_DATE]
    run_py(args, cwd=CODE)
    # Giữ lại lưới S2 đã tải ở lô đầu để tái sử dụng nhanh cho các lô sau
    cached = os.path.join(OUT_DIR, "s2_anchor_used.npz")
    if os.path.exists(cached) and not os.path.exists(S2_CACHE):
        shutil.copy2(cached, S2_CACHE)
    man = os.path.join(OUT_DIR, "virtual_ms_manifest.csv")
    if os.path.exists(man):
        os.rename(man, os.path.join(OUT_DIR, f"virtual_ms_manifest_{b // BATCH_FRAMES:04d}.csv"))
    upload_dir(OUT_DIR, OUT_PARENT, OUTPUT_NAME)
    print(f"[Lô {b // BATCH_FRAMES + 1}] xong {min(b + BATCH_FRAMES, len(todo))}/{len(todo)}", flush=True)
print("Kết quả: https://drive.google.com/drive/folders/" + OUT_ID)
""")

code("""
# ==== 5. XEM NHANH 1 ẢNH: RGB | NIR | NDVI | NDRE ====
import numpy as np, tifffile, cv2, matplotlib.pyplot as plt
f = sorted(glob.glob("/content/vms_out/*_MS_NIR.TIF"))
if f:
    p = f[0][:-len("_MS_NIR.TIF")]
    nir = tifffile.imread(p + "_MS_NIR.TIF").astype(np.float32) / 65535
    red = tifffile.imread(p + "_MS_R.TIF").astype(np.float32) / 65535
    re  = tifffile.imread(p + "_MS_RE.TIF").astype(np.float32) / 65535
    rgb = cv2.cvtColor(cv2.imread(glob.glob("/content/vms_in/" + os.path.basename(p) + "*")[0]), cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.8))
    ax[0].imshow(rgb); ax[0].set_title(f"RGB gốc {rgb.shape[1]}x{rgb.shape[0]}")
    ax[1].imshow(nir, cmap="gray"); ax[1].set_title("NIR (860 nm)")
    ax[2].imshow((nir - red) / (nir + red + 1e-6), cmap="RdYlGn", vmin=-0.2, vmax=0.9); ax[2].set_title("NDVI")
    ax[3].imshow((nir - re) / (nir + re + 1e-6), cmap="RdYlGn", vmin=-0.1, vmax=0.6); ax[3].set_title("NDRE")
    for a in ax: a.axis("off")
    plt.show()
    !exiftool -s -Model -FocalLength -GPSLatitude -GPSLongitude -RelativeAltitude -BandName -CentralWavelength "{p}_MS_NIR.TIF"
""")

code("""
# ==== 6. (TUỲ CHỌN — KHUYÊN DÙNG) NEO TRƠN SENTINEL-2 LÊN ORTHOMOSAIC 4 KÊNH ĐÃ GHÉP ====
# Sau khi ghép ảnh bằng Pix4D / Metashape / DJI Terra ra GeoTIFF 4 băng (G, R, RE, NIR),
# dán ID tệp GeoTIFF trên Drive vào ORTHO_FILE_ID và chạy ô này để neo chuẩn RTK/VN2000 + xuất NDVI/NDRE/GNDVI/OSAVI.
ORTHO_FILE_ID = ""              # <-- ID tệp Orthomosaic 4 kênh (.tif) trên Drive (để trống = bỏ qua)
ORTHO_FLIGHT_DATE = FLIGHT_DATE # vd "2026-12-20" hoặc "2027-01-16"
if ORTHO_FILE_ID:
    assert ORTHO_FLIGHT_DATE, "Nhập ORTHO_FLIGHT_DATE (YYYY-MM-DD) để tự tải Sentinel-2"
    os.makedirs("/content/ortho_out", exist_ok=True)
    in_ortho = "/content/ortho_in.tif"
    out_ortho = f"/content/ortho_out/{OUTPUT_NAME}_anchored_4band.tif"
    download(ORTHO_FILE_ID, in_ortho)
    run_py(["sentinel2_anchor.py", "anchor-ortho", "--input", in_ortho, "--out", out_ortho,
            "--flight_date", ORTHO_FLIGHT_DATE, "--scale_mode", S2_SCALE_MODE,
            "--stage_preset", STAGE_PRESET_FALLBACK, "--force_mode", S2_FORCE_MODE], cwd=CODE)
    upload_dir("/content/ortho_out", OUT_PARENT, f"{OUTPUT_NAME}_OrthoAnchored")
    print("Đã tải Orthomosaic neo + 4 bản đồ chỉ số lên Drive!")
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                    "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(PIPE, "Virtual_MS_From_RGB.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", os.path.normpath(out))
