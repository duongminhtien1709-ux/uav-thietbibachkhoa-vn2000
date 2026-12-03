#!/usr/bin/env python3
"""Generate rgb_to_m3m_pipeline/Train_M3M_Field_Stage1_Calibrate_Stage2.ipynb (Colab GPU/TPU)."""
import json
import os

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md("""
# RGB → 4 băng phổ Mavic 3M (G, R, RE, NIR) — Huấn luyện chu kỳ 1 (24/10/2026), so sánh & hiệu chỉnh với ảnh phổ bay thật chu kỳ 2 (28/11/2026)

**Runtime → Change runtime type → GPU (T4 / L4 / A100)** (hoặc TPU v5e: đặt `DEVICE = "xla"`).

Luồng xử lý (Bản vẽ kiến trúc #19 trong `ARCHITECTURE.md`):
1. Tải dữ liệu từ Drive `DATA RAW+ XU LY 2/4 STAGE` theo folder ID (không phụ thuộc đường dẫn mount).
2. `m3m_field_dataset.py`: ghép cặp `_D.JPG` ↔ `_MS_{G,R,RE,NIR}.TIF`, hiệu chỉnh bức xạ DJI (Irradiance cảm biến ánh sáng), chỉnh méo, căn băng, căn RGB lên lưới MS (SIFT + Homography) → cache patch.
3. `train_m3m_field.py`: fine-tune `PhenoPhysSpectralNet` từ model đã huấn luyện sẵn.
4. `calibrate_stage2.py`: suy luận ảnh phổ từ RGB chu kỳ 2 → so với MS bay thật → hiệu chỉnh gain/offset từng băng → báo cáo trước/sau.
5. (Tuỳ chọn) fine-tune nhanh trên khối hiệu chỉnh chu kỳ 2, đánh giá lại.
6. Đẩy kết quả lên Drive `DATA RAW+ XU LY 2/4 STAGE/Training_RGB2MS_Results`.
""")

code("""
# ==== CẤU HÌNH ====
DATA_ROOT_ID = "1UdV4Yk3j60TUxz_gCTezM1zsDlMgrfQf"   # DATA RAW+ XU LY 2/4 STAGE
DEVICE = "auto"            # "auto" (CUDA nếu có) | "cuda" | "xla" (TPU) | "cpu"
STAGE1_EVERY_NTH = 2       # ảnh chụp chồng phủ ~80% -> lấy 1/2 số ảnh là đủ, giảm 1/2 dung lượng tải
STAGE2_EVERY_NTH = 1
EPOCHS = 30
BATCH = 32
STAGE2_FINETUNE_EPOCHS = 8 # 0 = bỏ qua bước fine-tune nhanh trên chu kỳ 2
""")

code("""
!pip -q install tifffile imagecodecs onnx onnxruntime opencv-python-headless
from google.colab import auth
auth.authenticate_user()
import io, os, re, json, subprocess, concurrent.futures as cf
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaFileUpload
import google.auth
creds, _ = google.auth.default()
drive = build("drive", "v3", credentials=creds, cache_discovery=False)

def ls(fid):
    out, tok = [], None
    while True:
        r = drive.files().list(q=f"'{fid}' in parents and trashed=false", pageSize=1000, pageToken=tok,
                               fields="nextPageToken, files(id,name,mimeType,size)",
                               supportsAllDrives=True, includeItemsFromAllDrives=True).execute()
        out += r["files"]; tok = r.get("nextPageToken")
        if not tok: return out

def child(fid, name):
    hit = [f for f in ls(fid) if f["name"] == name]
    assert hit, f"không thấy '{name}' trong {fid}"
    return hit[0]["id"]

def download(fid, path):
    if os.path.exists(path) and os.path.getsize(path) > 0: return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    req = drive.files().get_media(fileId=fid, supportsAllDrives=True)
    with io.FileIO(path + ".part", "wb") as fh:
        dl = MediaIoBaseDownload(fh, req, chunksize=32 * 1024 * 1024)
        done = False
        while not done: _, done = dl.next_chunk()
    os.replace(path + ".part", path)

SEQ = re.compile(r"_(\\d{4})_(D\\.JPG|MS_(G|R|RE|NIR)\\.TIF)$", re.I)
def download_flight(fid, out_dir, every_nth=1, workers=16):
    files = [f for f in ls(fid) if SEQ.search(f["name"])]
    seqs = sorted({int(SEQ.search(f["name"]).group(1)) for f in files})
    keep = set(seqs[::every_nth])
    files = [f for f in files if int(SEQ.search(f["name"]).group(1)) in keep]
    print(f"{out_dir}: {len(files)} files ({len(keep)} shots)")
    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda f: download(f["id"], os.path.join(out_dir, f["name"])), files))
""")

code("""
# Mã nguồn pipeline: clone repo GitHub (hoặc dùng bản trong Drive nếu repo private)
REPO = "https://github.com/duongminhtien1709-ux/uav-thietbibachkhoa-vn2000.git"
if not os.path.isdir("/content/repo"):
    r = subprocess.run(["git", "clone", "--depth", "1", REPO, "/content/repo"])
CODE = "/content/repo/rgb_to_m3m_pipeline"
if not os.path.isfile(os.path.join(CODE, "m3m_field_dataset.py")):
    CODE = "/content/code"
    cid = child(child(DATA_ROOT_ID, "Training_RGB2MS"), "code")
    for f in ls(cid):
        download(f["id"], os.path.join(CODE, f["name"]))
INIT = os.path.join(CODE, "trained_model_final", "best_phenophys_rgb_to_m3m.pt")
if not os.path.isfile(INIT):
    INIT = os.path.join(CODE, "best_phenophys_rgb_to_m3m.pt")
print("CODE =", CODE, "| INIT =", INIT)
""")

code("""
# Tải dữ liệu thô
s1 = child(child(DATA_ROOT_ID, "Stage1_24-10-2026"), "Raw_RGB_MS")
s2 = child(child(DATA_ROOT_ID, "Stage2_28-11-2026"), "Raw_RGB_MS")
S1_DIRS, S2_DIRS = [], []
for f in ls(s1):
    d = f"/content/data/stage1/{f['name']}"; download_flight(f["id"], d, STAGE1_EVERY_NTH); S1_DIRS.append(d)
for f in ls(s2):
    d = f"/content/data/stage2/{f['name']}"; download_flight(f["id"], d, STAGE2_EVERY_NTH); S2_DIRS.append(d)
!df -h /content | tail -1
""")

code("""
# Bước 2 — cache patch chu kỳ 1 (CPU, song song). ~20-40 phút tuỳ số nhân CPU.
import multiprocessing as mp
NW = max(1, mp.cpu_count())
!cd "$CODE" && python m3m_field_dataset.py --folders {" ".join(f'"{d}"' for d in S1_DIRS)} \\
    --out_dir /content/cache_stage1 --patch 256 --stride 256 --max_patches_per_shot 24 --workers {NW}
print(json.load(open("/content/cache_stage1/cache_meta.json"))["counts"])
""")

code("""
# Bước 3 — fine-tune trên chu kỳ 1 (GPU/TPU)
!cd "$CODE" && python train_m3m_field.py --cache_dir /content/cache_stage1 --out_dir /content/run_stage1 \\
    --init "$INIT" --epochs {EPOCHS} --batch_size {BATCH} \\
    --device {DEVICE} --workers 2
""")

code("""
# Bước 4 — so sánh ảnh phổ suy luận với ảnh phổ bay thật chu kỳ 2 + hiệu chỉnh
!cd "$CODE" && python calibrate_stage2.py --folders {" ".join(f'"{d}"' for d in S2_DIRS)} \\
    --ckpt /content/run_stage1/best_m3m_field.pt --out_dir /content/stage2_compare_stage1model \\
    --ms_scale 0.5 --calib_frac 0.2 --export_calib_cache /content/cache_stage2_calib
""")

code("""
# Bước 5 (tuỳ chọn) — fine-tune nhanh trên khối hiệu chỉnh 20% đầu của chu kỳ 2, rồi đánh giá lại trên 80% còn lại
if STAGE2_FINETUNE_EPOCHS > 0:
    !cd "$CODE" && python train_m3m_field.py --cache_dir /content/cache_stage2_calib --out_dir /content/run_stage2ft \\
        --init /content/run_stage1/best_m3m_field.pt --epochs {STAGE2_FINETUNE_EPOCHS} --batch_size {BATCH} \\
        --lr 2e-4 --min_scale 1.0 --device {DEVICE} --workers 2
    !cd "$CODE" && python calibrate_stage2.py --folders {" ".join(f'"{d}"' for d in S2_DIRS)} \\
        --ckpt /content/run_stage2ft/best_m3m_field.pt --out_dir /content/stage2_compare_ftmodel \\
        --ms_scale 0.5 --calib_frac 0.2
""")

code("""
# Xem kết quả
from IPython.display import Image, display
for d in ["/content/stage2_compare_stage1model", "/content/stage2_compare_ftmodel"]:
    if not os.path.isdir(d): continue
    rep = json.load(open(f"{d}/report_stage2_comparison.json"))
    print("====", d); print(json.dumps({"before": rep["eval_pixels_BEFORE_calibration"],
                                       "after": rep["eval_pixels_AFTER_calibration"][rep["selected_calibration"]]}, indent=1))
    display(Image(f"{d}/scatter_eval_raw_vs_calibrated.png"))
    for f in sorted(os.listdir(d))[:2]:
        if f.startswith("compare_"): display(Image(f"{d}/{f}"))
""")

code("""
# Bước 6 — đẩy kết quả (model .pt/.onnx, báo cáo, hình) lên Drive
def mkdir(parent, name):
    hit = [f for f in ls(parent) if f["name"] == name]
    if hit: return hit[0]["id"]
    return drive.files().create(body={"name": name, "mimeType": "application/vnd.google-apps.folder", "parents": [parent]},
                                fields="id", supportsAllDrives=True).execute()["id"]
import datetime
res_root = mkdir(mkdir(DATA_ROOT_ID, "Training_RGB2MS"), "Results_" + datetime.datetime.now().strftime("%Y%m%d_%H%M"))
for d in ["/content/run_stage1", "/content/run_stage2ft", "/content/stage2_compare_stage1model", "/content/stage2_compare_ftmodel"]:
    if not os.path.isdir(d): continue
    sub = mkdir(res_root, os.path.basename(d))
    for f in os.listdir(d):
        p = os.path.join(d, f)
        if os.path.isfile(p):
            drive.files().create(body={"name": f, "parents": [sub]}, media_body=MediaFileUpload(p, resumable=True),
                                 supportsAllDrives=True).execute()
    print("uploaded", d)
print("https://drive.google.com/drive/folders/" + res_root)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                    "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rgb_to_m3m_pipeline",
                   "Train_M3M_Field_Stage1_Calibrate_Stage2.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", os.path.normpath(out))
