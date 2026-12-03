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

**Trước khi chạy:** **Thời gian chạy → Thay đổi loại thời gian chạy → T4 GPU (hoặc L4 / A100)** (nếu dùng TPU v5e: đổi `DEVICE = "xla"`).

Luồng xử lý (Bản vẽ kiến trúc #19 trong `ARCHITECTURE.md`):
1. Tải mã nguồn & model khởi tạo từ Drive `DATA RAW+ XU LY 2/4 STAGE/Training_RGB2MS/code` (ổn định, thread-safe bằng `AuthorizedSession`).
2. Tải ảnh thô chu kỳ 1 (24/10) → `m3m_field_dataset.py` hiệu chỉnh bức xạ DJI (Irradiance), căn băng, căn RGB lên lưới MS → tạo cache patch (ghi luồng trực tiếp ra đĩa, tốn < 300 MB RAM).
3. `train_m3m_field.py`: fine-tune `PhenoPhysSpectralNet` trên GPU/TPU → xuất `.pt` + `.onnx`.
4. Tải ảnh thô chu kỳ 2 (28/11) → `calibrate_stage2.py`: suy luận ảnh phổ từ RGB → so sánh với ảnh phổ bay thật → hiệu chỉnh gain/offset từng băng → báo cáo trước/sau.
5. (Tuỳ chọn) fine-tune nhanh trên khối hiệu chỉnh 20% đầu chu kỳ 2 → đánh giá lại trên 80% còn lại.
6. Tự động đẩy toàn bộ model, báo cáo và hình so sánh lên `DATA RAW+ XU LY 2/4 STAGE/Training_RGB2MS/Results_*`.
""")

code("""
# ==== 1. CẤU HÌNH ====
DATA_ROOT_ID = "1UdV4Yk3j60TUxz_gCTezM1zsDlMgrfQf"   # DATA RAW+ XU LY 2/4 STAGE
DEVICE = "auto"                # "auto" (CUDA nếu có) | "cuda" | "xla" (TPU) | "cpu"
STAGE1_EVERY_NTH = 2           # ảnh chồng phủ ~80% -> lấy 1/2 số ảnh (~460 lượt chụp, ~20 GB)
STAGE2_EVERY_NTH = 1           # lấy toàn bộ chu kỳ 2 (~354 lượt chụp, ~16 GB)
DOWNLOAD_WORKERS = 6           # số luồng tải song song an toàn (không quá tải mạng/SSL)
EPOCHS = 30
BATCH = 32
STAGE2_FINETUNE_EPOCHS = 8     # 0 = bỏ qua bước fine-tune nhanh trên chu kỳ 2
FREE_STAGE1_RAW_AFTER_CACHE = True  # xoá ảnh thô Stage 1 sau khi đã dựng cache để dư ổ đĩa cho Stage 2
""")

code("""
# ==== 2. CÀI THƯ VIỆN, XÁC THỰC GOOGLE DRIVE & BỘ TẢI THREAD-SAFE ====
!pip -q install tifffile imagecodecs onnx onnxruntime opencv-python-headless
from google.colab import auth
auth.authenticate_user()

import os, re, sys, time, json, shutil, threading, subprocess, concurrent.futures as cf
import google.auth
from google.auth.transport.requests import AuthorizedSession, Request

creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive"])
creds.refresh(Request())

_tls = threading.local()
def get_session():
    s = getattr(_tls, "session", None)
    if s is None:
        s = AuthorizedSession(creds)
        _tls.session = s
    return s

def _req_with_retry(fn, retries=5):
    for k in range(retries):
        try:
            r = fn(get_session())
            if r.status_code == 401:
                creds.refresh(Request())
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(2 ** k, 20))
                continue
            r.raise_for_status()
            return r
        except Exception as e:
            if k == retries - 1:
                raise
            time.sleep(min(2 ** k, 20))

def ls(fid):
    out, tok = [], None
    while True:
        params = {
            "q": f"'{fid}' in parents and trashed=false",
            "pageSize": 1000,
            "fields": "nextPageToken, files(id,name,mimeType,size)",
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        if tok:
            params["pageToken"] = tok
        r = _req_with_retry(lambda s: s.get("https://www.googleapis.com/drive/v3/files", params=params, timeout=(15, 60))).json()
        out.extend(r.get("files", []))
        tok = r.get("nextPageToken")
        if not tok:
            return out

def child(fid, name):
    hit = [f for f in ls(fid) if f["name"] == name]
    assert hit, f"Không thấy '{name}' trong thư mục {fid}"
    return hit[0]["id"]

def download(fid, path, expected_size=None, force=False):
    if not force and os.path.exists(path):
        sz = os.path.getsize(path)
        if sz > 0 and (expected_size is None or sz == expected_size):
            return "skip"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    url = f"https://www.googleapis.com/drive/v3/files/{fid}"
    part = path + ".part"
    for k in range(5):
        try:
            s = get_session()
            with s.get(url, params={"alt": "media", "supportsAllDrives": "true"}, stream=True, timeout=(15, 90)) as r:
                if r.status_code == 401:
                    creds.refresh(Request()); continue
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(2 ** k, 20)); continue
                r.raise_for_status()
                with open(part, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
            os.replace(part, path)
            return "ok"
        except Exception:
            if os.path.exists(part):
                try: os.remove(part)
                except OSError: pass
            if k == 4:
                raise
            time.sleep(min(2 ** k, 20))

SEQ = re.compile(r"_(\\d{4})_(D\\.JPG|MS_(G|R|RE|NIR)\\.TIF)$", re.I)
def download_flight(fid, out_dir, every_nth=1, workers=None):
    workers = workers or DOWNLOAD_WORKERS
    files = [f for f in ls(fid) if SEQ.search(f["name"])]
    seqs = sorted({int(SEQ.search(f["name"]).group(1)) for f in files})
    keep = set(seqs[::every_nth])
    files = [f for f in files if int(SEQ.search(f["name"]).group(1)) in keep]
    print(f"[Tải] {out_dir}: {len(files)} tệp ({len(keep)} lần chụp), workers={workers}", flush=True)
    t0 = time.time()
    done = skipped = failed = 0
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(download, f["id"], os.path.join(out_dir, f["name"]),
                      int(f["size"]) if f.get("size") else None): f["name"]
            for f in files
        }
        for fut in cf.as_completed(futs):
            try:
                res = fut.result()
                if res == "skip": skipped += 1
                else: done += 1
            except Exception as e:
                failed += 1
                print(f"  LỖI {futs[fut]}: {e}", flush=True)
            tot = done + skipped + failed
            if tot % 100 == 0 or tot == len(files):
                dt = max(time.time() - t0, 1e-3)
                print(f"  tiến độ {tot}/{len(files)} (mới={done}, bỏ_qua={skipped}, lỗi={failed}) | {dt:.0f}s", flush=True)
    if failed:
        raise RuntimeError(f"Có {failed} tệp tải lỗi ở {out_dir} — hãy chạy lại ô này để tải bù các tệp thiếu.")

def run_py(args, cwd):
    print(">>>", " ".join(args), flush=True)
    p = subprocess.Popen([sys.executable, *args], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Lệnh kết thúc với mã lỗi {rc}")

import torch
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
""")

code("""
# ==== 3. TẢI MÃ NGUỒN & MODEL KHỞI TẠO TỪ DRIVE ====
CODE = "/content/code"
cid = child(child(DATA_ROOT_ID, "Training_RGB2MS"), "code")
for f in ls(cid):
    is_py = f["name"].endswith(".py")
    download(f["id"], os.path.join(CODE, f["name"]),
             expected_size=int(f["size"]) if f.get("size") else None,
             force=is_py)
INIT = os.path.join(CODE, "best_phenophys_rgb_to_m3m.pt")
assert os.path.isfile(INIT), f"Không thấy model khởi tạo: {INIT}"
print("CODE =", CODE, "| INIT =", INIT)
print("Files:", sorted(os.listdir(CODE)))
""")

code("""
# ==== 4. TẢI ẢNH THÔ CHU KỲ 1 (24/10/2026) & DỰNG CACHE PATCH ====
s1 = child(child(DATA_ROOT_ID, "Stage1_24-10-2026"), "Raw_RGB_MS")
S1_DIRS = []
for f in sorted(ls(s1), key=lambda x: x["name"]):
    if f["mimeType"] == "application/vnd.google-apps.folder":
        d = f"/content/data/stage1/{f['name']}"
        download_flight(f["id"], d, every_nth=STAGE1_EVERY_NTH)
        S1_DIRS.append(d)

import multiprocessing as mp
NW = min(4, max(1, mp.cpu_count()))
run_py([
    "m3m_field_dataset.py",
    "--folders", *S1_DIRS,
    "--out_dir", "/content/cache_stage1",
    "--patch", "256", "--stride", "256",
    "--max_patches_per_shot", "24",
    "--workers", str(NW),
], cwd=CODE)

meta1 = json.load(open("/content/cache_stage1/cache_meta.json"))
print("Cache Stage 1:", meta1["counts"], "| errors:", len(meta1["errors"]), "| band_mean:", meta1.get("train_band_mean"))

if FREE_STAGE1_RAW_AFTER_CACHE and meta1["counts"].get("train", 0) > 0:
    shutil.rmtree("/content/data/stage1", ignore_errors=True)
    print("Đã dọn ảnh thô Stage 1 sau khi dựng cache để giải phóng ổ đĩa.")
!df -h /content | tail -1
""")

code("""
# ==== 5. HUẤN LUYỆN (FINE-TUNE) TRÊN CHU KỲ 1 (GPU / TPU) ====
run_py([
    "train_m3m_field.py",
    "--cache_dir", "/content/cache_stage1",
    "--out_dir", "/content/run_stage1",
    "--init", INIT,
    "--epochs", str(EPOCHS),
    "--batch_size", str(BATCH),
    "--device", DEVICE,
    "--workers", "2",
], cwd=CODE)
""")

code("""
# ==== 6. TẢI ẢNH CHU KỲ 2 (28/11/2026) → SO SÁNH VỚI MS BAY THẬT & HIỆU CHỈNH ====
s2 = child(child(DATA_ROOT_ID, "Stage2_28-11-2026"), "Raw_RGB_MS")
S2_DIRS = []
for f in sorted(ls(s2), key=lambda x: x["name"]):
    if f["mimeType"] == "application/vnd.google-apps.folder":
        d = f"/content/data/stage2/{f['name']}"
        download_flight(f["id"], d, every_nth=STAGE2_EVERY_NTH)
        S2_DIRS.append(d)

run_py([
    "calibrate_stage2.py",
    "--folders", *S2_DIRS,
    "--ckpt", "/content/run_stage1/best_m3m_field.pt",
    "--out_dir", "/content/stage2_compare_stage1model",
    "--ms_scale", "0.5",
    "--calib_frac", "0.2",
    "--calib_mode", "per_band",
    "--export_calib_cache", "/content/cache_stage2_calib",
], cwd=CODE)
""")

code("""
# ==== 7. (TUỲ CHỌN) FINE-TUNE NHANH TRÊN 20% ĐẦU CHU KỲ 2 → ĐÁNH GIÁ LẠI TRÊN 80% CÒN LẠI ====
if STAGE2_FINETUNE_EPOCHS > 0:
    run_py([
        "train_m3m_field.py",
        "--cache_dir", "/content/cache_stage2_calib",
        "--out_dir", "/content/run_stage2ft",
        "--init", "/content/run_stage1/best_m3m_field.pt",
        "--epochs", str(STAGE2_FINETUNE_EPOCHS),
        "--batch_size", str(BATCH),
        "--lr", "2e-4",
        "--min_scale", "1.0",
        "--device", DEVICE,
        "--workers", "2",
    ], cwd=CODE)
    run_py([
        "calibrate_stage2.py",
        "--folders", *S2_DIRS,
        "--ckpt", "/content/run_stage2ft/best_m3m_field.pt",
        "--out_dir", "/content/stage2_compare_ftmodel",
        "--ms_scale", "0.5",
        "--calib_frac", "0.2",
        "--calib_mode", "per_band",
    ], cwd=CODE)
""")

code("""
# ==== 8. XEM BÁO CÁO & HÌNH SO SÁNH ====
from IPython.display import Image, display
for d in ["/content/stage2_compare_stage1model", "/content/stage2_compare_ftmodel"]:
    if not os.path.isdir(d):
        continue
    rep = json.load(open(f"{d}/report_stage2_comparison.json"))
    sel = rep["selected_calibration"]
    print("====", os.path.basename(d), f"(calibration={sel}) ====")
    print(json.dumps({
        "BEFORE_calibration": rep["eval_pixels_BEFORE_calibration"],
        "AFTER_calibration": rep["eval_pixels_AFTER_calibration"][sel],
    }, indent=2))
    display(Image(f"{d}/scatter_eval_raw_vs_calibrated.png"))
    for f in sorted(os.listdir(d)):
        if f.startswith("compare_"):
            display(Image(f"{d}/{f}"))
""")

code("""
# ==== 9. ĐẨY TOÀN BỘ KẾT QUẢ (MODEL .pt/.onnx, BÁO CÁO, HÌNH) LÊN DRIVE ====
import datetime
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

drive = build("drive", "v3", credentials=creds, cache_discovery=False)

def mkdir(parent, name):
    hit = [f for f in ls(parent) if f["name"] == name]
    if hit:
        return hit[0]["id"]
    return drive.files().create(
        body={"name": name, "mimeType": "application/vnd.google-apps.folder", "parents": [parent]},
        fields="id", supportsAllDrives=True,
    ).execute()["id"]

res_root = mkdir(mkdir(DATA_ROOT_ID, "Training_RGB2MS"), "Results_" + datetime.datetime.now().strftime("%Y%m%d_%H%M"))
for d in ["/content/run_stage1", "/content/run_stage2ft", "/content/stage2_compare_stage1model", "/content/stage2_compare_ftmodel"]:
    if not os.path.isdir(d):
        continue
    sub = mkdir(res_root, os.path.basename(d))
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        if os.path.isfile(p):
            drive.files().create(
                body={"name": f, "parents": [sub]},
                media_body=MediaFileUpload(p, resumable=True),
                supportsAllDrives=True,
            ).execute()
    print("Đã đẩy lên Drive:", os.path.basename(d))
print("Thư mục kết quả trên Drive: https://drive.google.com/drive/folders/" + res_root)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                    "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rgb_to_m3m_pipeline",
                   "Train_M3M_Field_Stage1_Calibrate_Stage2.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", os.path.normpath(out))
