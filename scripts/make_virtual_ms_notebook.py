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
# Ảnh RGB RAW → Ảnh phổ RAW giả lập kiểu Mavic 3M (`_MS_G / _MS_R / _MS_RE / _MS_NIR.TIF`)

1 ảnh RGB (`DJI_0001.JPG` của Phantom 4 RTK hoặc `DJI_..._D.JPG` của M3M) → 4 ảnh phổ **cùng kích thước, cùng tâm ảnh,
cùng EXIF/GPS/XMP** → nạp thẳng vào Pix4D / Metashape / DJI Terra / ODM như ảnh chụp thật.

**Cách dùng:** dán ID thư mục ảnh RGB trên Drive vào `INPUT_FOLDER_ID` (ô 1) → **Chạy tất cả**.
Kết quả lưu ở `DATA RAW+ XU LY 2/4 STAGE/Training_RGB2MS/Virtual_MS/<OUTPUT_NAME>/`.
Chạy theo lô và **tự bỏ qua ảnh đã xử lý** → nếu Colab ngắt, chỉ cần chạy lại.

> Ảnh đầu ra là **phản xạ đã hiệu chỉnh** (`DN = ρ × 65535`). Trong phần mềm, **tắt hiệu chỉnh phản xạ / bức xạ mặt trời**
> (Pix4D: *Radiometric correction = None*; Metashape: bỏ *Calibrate Reflectance*).
""")

code("""
# ==== 1. CẤU HÌNH ====
DATA_ROOT_ID = "1UdV4Yk3j60TUxz_gCTezM1zsDlMgrfQf"   # DATA RAW+ XU LY 2/4 STAGE
INPUT_FOLDER_ID = ""            # <-- ID thư mục ảnh RGB trên Drive (phần cuối link .../folders/<ID>)
OUTPUT_NAME = "Lan_bay_moi"      # tên thư mục kết quả trên Drive
MODEL_CHOICE = "run_stage1"     # "run_stage1" (v1, GSD 2.3–3.7 cm) | "run_v2" (v2 ngữ cảnh cục bộ + chung 2 chu kỳ) | "run_stage2ft"
MODEL_GSD_CM = {"run_stage1": 3.0, "run_v2": 3.7, "run_stage2ft": 7.4}[MODEL_CHOICE]
USE_STAGE2_CALIBRATION = False  # True chỉ khi bay bằng M3M ở giai đoạn giống chu kỳ 2
ALTITUDE_M = 0                  # 0 = đọc độ cao bay từ XMP; nhập tay nếu ảnh thiếu RelativeAltitude
BATCH_FRAMES = 40               # số ảnh mỗi lô (tải -> xử lý -> lưu Drive -> xoá máy ảo)
DOWNLOAD_WORKERS = 6
FORCE_REBUILD = False
assert INPUT_FOLDER_ID, "Hãy dán ID thư mục ảnh RGB vào INPUT_FOLDER_ID"
""")

code(helper_src.replace(
    "!pip -q install tifffile imagecodecs onnx onnxruntime opencv-python-headless",
    "!pip -q install tifffile imagecodecs onnx onnxruntime opencv-python-headless\n"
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
print("Model:", CKPT, "| GSD model:", MODEL_GSD_CM, "cm | Hiệu chỉnh:", CAL or "không")
""")

code("""
# ==== 4. XỬ LÝ THEO LÔ: TẢI RGB -> GIẢ LẬP 4 KÊNH PHỔ -> LƯU DRIVE (TỰ BỎ QUA ẢNH ĐÃ XONG) ====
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
    run_py(args, cwd=CODE)
    man = os.path.join(OUT_DIR, "virtual_ms_manifest.csv")
    if os.path.exists(man):
        os.rename(man, os.path.join(OUT_DIR, f"virtual_ms_manifest_{b // BATCH_FRAMES:04d}.csv"))
    upload_dir(OUT_DIR, OUT_PARENT, OUTPUT_NAME)
    print(f"[Lô {b // BATCH_FRAMES + 1}] xong {min(b + BATCH_FRAMES, len(todo))}/{len(todo)}", flush=True)
print("Kết quả: https://drive.google.com/drive/folders/" + OUT_ID)
""")

code("""
# ==== 5. XEM NHANH 1 ẢNH: RGB | NIR giả lập | NDVI giả lập ====
import numpy as np, tifffile, cv2, matplotlib.pyplot as plt
f = sorted(glob.glob("/content/vms_out/*_MS_NIR.TIF"))
if f:
    p = f[0][:-len("_MS_NIR.TIF")]
    nir = tifffile.imread(p + "_MS_NIR.TIF").astype(np.float32) / 65535
    red = tifffile.imread(p + "_MS_R.TIF").astype(np.float32) / 65535
    rgb = cv2.cvtColor(cv2.imread(glob.glob("/content/vms_in/" + os.path.basename(p) + "*")[0]), cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    ax[0].imshow(rgb); ax[0].set_title(f"RGB gốc {rgb.shape[1]}x{rgb.shape[0]}")
    ax[1].imshow(nir, cmap="gray"); ax[1].set_title(f"NIR giả lập {nir.shape[1]}x{nir.shape[0]}")
    ax[2].imshow((nir - red) / (nir + red + 1e-6), cmap="RdYlGn", vmin=-0.2, vmax=0.9); ax[2].set_title("NDVI giả lập")
    for a in ax: a.axis("off")
    plt.show()
    !exiftool -s -Model -FocalLength -GPSLatitude -GPSLongitude -RelativeAltitude -BandName -CentralWavelength "{p}_MS_NIR.TIF"
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                    "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(PIPE, "Virtual_MS_From_RGB.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", os.path.normpath(out))
