#!/usr/bin/env python3
"""Generate rgb_to_m3m_pipeline/Train_M3M_Field_Stage1_Calibrate_Stage2.ipynb (Colab GPU/TPU)
with automatic Drive checkpointing & resume after every step."""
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

**Tự động lưu mốc (Auto-Checkpoint) vào Google Drive sau từng bước:**
- Nếu Colab bị **Reconnecting / ngắt kết nối** giữa chừng, bạn chỉ cần mở lại và bấm **▶ Chạy tất cả** — bước nào đã xong (dựng cache Stage 1, huấn luyện Stage 1, so sánh Stage 2, fine-tune Stage 2) sẽ tự khôi phục từ `DATA RAW+ XU LY 2/4 STAGE/Training_RGB2MS/Checkpoints` trong ~20 giây, **không bao giờ phải làm lại từ đầu**.
""")

code("""
# ==== 1. CẤU HÌNH ====
DATA_ROOT_ID = "1UdV4Yk3j60TUxz_gCTezM1zsDlMgrfQf"   # DATA RAW+ XU LY 2/4 STAGE
DEVICE = "auto"                # "auto" (CUDA nếu có) | "cuda" | "xla" (TPU) | "cpu"
STAGE1_EVERY_NTH = 2           # ảnh chồng phủ ~80% -> lấy 1/2 số ảnh (~460 lượt chụp, ~20 GB)
STAGE2_EVERY_NTH = 1           # lấy toàn bộ chu kỳ 2 (~354 lượt chụp, ~16 GB)
MAX_PATCHES_PER_SHOT = 16      # 460 * 16 = ~7.360 patch (~5.2 GB cache, đủ lớn & lưu/khôi phục Drive rất nhanh)
DOWNLOAD_WORKERS = 6           # số luồng tải song song an toàn (không quá tải mạng/SSL)
EPOCHS = 30
BATCH = 32
STAGE2_FINETUNE_EPOCHS = 8     # 0 = bỏ qua bước fine-tune nhanh trên chu kỳ 2
FREE_STAGE1_RAW_AFTER_CACHE = True  # xoá ảnh thô Stage 1 sau khi đã dựng & lưu cache để dư ổ đĩa cho Stage 2
FORCE_REBUILD = False          # False = tự khôi phục bước đã xong từ Drive; True = buộc chạy lại từ đầu
""")

code("""
# ==== 2. CÀI THƯ VIỆN, XÁC THỰC GOOGLE DRIVE & BỘ TẢI/LƯU CHECKPOINT AN TOÀN ====
!pip -q install tifffile imagecodecs onnx onnxruntime opencv-python-headless
from google.colab import auth
auth.authenticate_user()

import os, re, sys, time, json, shutil, threading, subprocess, concurrent.futures as cf
import google.auth
from google.auth.transport.requests import AuthorizedSession, Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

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
        except Exception:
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

def child(fid, name, must_exist=True):
    hit = [f for f in ls(fid) if f["name"] == name]
    if hit:
        return hit[0]["id"]
    if must_exist:
        raise AssertionError(f"Không thấy '{name}' trong thư mục {fid}")
    return None

def mkdir(parent, name):
    ex = child(parent, name, must_exist=False)
    if ex:
        return ex
    dapi = build("drive", "v3", credentials=creds, cache_discovery=False)
    return dapi.files().create(
        body={"name": name, "mimeType": "application/vnd.google-apps.folder", "parents": [parent]},
        fields="id", supportsAllDrives=True,
    ).execute()["id"]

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
            with s.get(url, params={"alt": "media", "supportsAllDrives": "true"}, stream=True, timeout=(15, 120)) as r:
                if r.status_code == 401:
                    creds.refresh(Request()); continue
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(2 ** k, 20)); continue
                r.raise_for_status()
                with open(part, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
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

def upload_dir(local_dir, parent_id, folder_name):
    """Lưu toàn bộ tệp trong local_dir lên Drive (bỏ qua tệp đã có cùng dung lượng)."""
    if not os.path.isdir(local_dir):
        return None
    sub = mkdir(parent_id, folder_name)
    existing = {f["name"]: f for f in ls(sub)}
    dapi = build("drive", "v3", credentials=creds, cache_discovery=False)
    for fn in sorted(os.listdir(local_dir)):
        p = os.path.join(local_dir, fn)
        if not os.path.isfile(p) or fn.startswith("."):
            continue
        sz = os.path.getsize(p)
        ex = existing.get(fn)
        if ex and ex.get("size") and int(ex["size"]) == sz:
            continue
        t0 = time.time()
        media = MediaFileUpload(p, chunksize=64 * 1024 * 1024, resumable=True)
        if ex:
            req = dapi.files().update(fileId=ex["id"], media_body=media, supportsAllDrives=True)
        else:
            req = dapi.files().create(body={"name": fn, "parents": [sub]}, media_body=media, supportsAllDrives=True)
        resp = None
        while resp is None:
            status, resp = req.next_chunk()
            if status and sz > 50 * 1024 * 1024:
                print(f"  [Lưu Drive] {folder_name}/{fn}: {int(status.progress() * 100)}%", flush=True)
        if sz > 10 * 1024 * 1024:
            print(f"  [Lưu Drive] xong {folder_name}/{fn} ({sz / 1e6:.1f} MB trong {time.time() - t0:.0f}s)", flush=True)
    print(f"[Checkpoint] Đã lưu {folder_name} -> https://drive.google.com/drive/folders/{sub}", flush=True)
    return sub

def restore_dir(parent_id, folder_name, local_dir, marker):
    """Khôi phục mốc đã lưu từ Drive nếu có đủ marker file."""
    if FORCE_REBUILD:
        return False
    if os.path.isfile(os.path.join(local_dir, marker)):
        print(f"[Khôi phục] Đã có sẵn trên máy ảo: {local_dir}/{marker} -> bỏ qua bước này.", flush=True)
        return True
    sub = child(parent_id, folder_name, must_exist=False)
    if not sub:
        return False
    files = ls(sub)
    if not any(f["name"] == marker for f in files):
        return False
    print(f"[Khôi phục] Tìm thấy mốc '{folder_name}' trên Drive ({len(files)} tệp) -> đang tải về...", flush=True)
    t0 = time.time()
    os.makedirs(local_dir, exist_ok=True)
    for f in files:
        if f["mimeType"] == "application/vnd.google-apps.folder":
            continue
        download(f["id"], os.path.join(local_dir, f["name"]),
                 expected_size=int(f["size"]) if f.get("size") else None)
    print(f"[Khôi phục] Xong '{folder_name}' trong {time.time() - t0:.0f}s!", flush=True)
    return True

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

TRAIN_ROOT_ID = mkdir(DATA_ROOT_ID, "Training_RGB2MS")
CKPT_ROOT_ID = mkdir(TRAIN_ROOT_ID, "Checkpoints")
import torch
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("Thư mục Checkpoint Drive: https://drive.google.com/drive/folders/" + CKPT_ROOT_ID)
""")

code("""
# ==== 3. TẢI MÃ NGUỒN & MODEL KHỞI TẠO TỪ DRIVE ====
CODE = "/content/code"
cid = child(TRAIN_ROOT_ID, "code")
for f in ls(cid):
    is_py = f["name"].endswith(".py")
    download(f["id"], os.path.join(CODE, f["name"]),
             expected_size=int(f["size"]) if f.get("size") else None,
             force=is_py)
INIT = os.path.join(CODE, "best_phenophys_rgb_to_m3m.pt")
assert os.path.isfile(INIT), f"Không thấy model khởi tạo: {INIT}"
print("CODE =", CODE, "| INIT =", INIT)
""")

code("""
# ==== 4. CHU KỲ 1 (24/10/2026): TẢI ẢNH THÔ → DỰNG CACHE PATCH → LƯU NGAY LÊN DRIVE ====
CACHE1 = "/content/cache_stage1"
if not restore_dir(CKPT_ROOT_ID, "cache_stage1", CACHE1, "cache_meta.json"):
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
        "--out_dir", CACHE1,
        "--patch", "256", "--stride", "256",
        "--max_patches_per_shot", str(MAX_PATCHES_PER_SHOT),
        "--workers", str(NW),
    ], cwd=CODE)

    # Lưu ngay cache lên Drive để nếu Colab ngắt kết nối thì không bao giờ phải tải/căn chỉnh Stage 1 lại!
    upload_dir(CACHE1, CKPT_ROOT_ID, "cache_stage1")

    if FREE_STAGE1_RAW_AFTER_CACHE:
        shutil.rmtree("/content/data/stage1", ignore_errors=True)
        print("Đã dọn ảnh thô Stage 1 để giải phóng ổ đĩa.")

meta1 = json.load(open(f"{CACHE1}/cache_meta.json"))
print("Cache Stage 1:", meta1["counts"], "| errors:", len(meta1["errors"]), "| band_mean:", meta1.get("train_band_mean"))
!df -h /content | tail -1
""")

code("""
# ==== 5. HUẤN LUYỆN (FINE-TUNE) TRÊN CHU KỲ 1 (GPU / TPU) → LƯU NGAY MODEL LÊN DRIVE ====
RUN1 = "/content/run_stage1"
if not restore_dir(CKPT_ROOT_ID, "run_stage1", RUN1, "training_report_stage1.json"):
    run_py([
        "train_m3m_field.py",
        "--cache_dir", CACHE1,
        "--out_dir", RUN1,
        "--init", INIT,
        "--epochs", str(EPOCHS),
        "--batch_size", str(BATCH),
        "--device", DEVICE,
        "--workers", "2",
    ], cwd=CODE)
    upload_dir(RUN1, CKPT_ROOT_ID, "run_stage1")
print(json.dumps(json.load(open(f"{RUN1}/training_report_stage1.json"))["best_val"], indent=2))
""")

code("""
# ==== 6. CHU KỲ 2 (28/11/2026): TẢI ẢNH → SO SÁNH VỚI MS BAY THẬT & HIỆU CHỈNH → LƯU LÊN DRIVE ====
CMP1 = "/content/stage2_compare_stage1model"
CACHE2 = "/content/cache_stage2_calib"
S2_DIRS = []
def ensure_stage2_raw():
    if S2_DIRS:
        return S2_DIRS
    s2 = child(child(DATA_ROOT_ID, "Stage2_28-11-2026"), "Raw_RGB_MS")
    for f in sorted(ls(s2), key=lambda x: x["name"]):
        if f["mimeType"] == "application/vnd.google-apps.folder":
            d = f"/content/data/stage2/{f['name']}"
            download_flight(f["id"], d, every_nth=STAGE2_EVERY_NTH)
            S2_DIRS.append(d)
    return S2_DIRS

has_cmp1 = restore_dir(CKPT_ROOT_ID, "stage2_compare_stage1model", CMP1, "report_stage2_comparison.json")
has_cache2 = restore_dir(CKPT_ROOT_ID, "cache_stage2_calib", CACHE2, "cache_meta.json")
if not (has_cmp1 and has_cache2):
    ensure_stage2_raw()
    run_py([
        "calibrate_stage2.py",
        "--folders", *S2_DIRS,
        "--ckpt", f"{RUN1}/best_m3m_field.pt",
        "--out_dir", CMP1,
        "--ms_scale", "0.5",
        "--calib_frac", "0.2",
        "--calib_mode", "per_band",
        "--export_calib_cache", CACHE2,
    ], cwd=CODE)
    upload_dir(CMP1, CKPT_ROOT_ID, "stage2_compare_stage1model")
    upload_dir(CACHE2, CKPT_ROOT_ID, "cache_stage2_calib")
""")

code("""
# ==== 7. (TUỲ CHỌN) FINE-TUNE NHANH TRÊN 20% ĐẦU CHU KỲ 2 → ĐÁNH GIÁ LẠI TRÊN 80% CÒN LẠI ====
RUN2 = "/content/run_stage2ft"
CMP2 = "/content/stage2_compare_ftmodel"
if STAGE2_FINETUNE_EPOCHS > 0:
    if not restore_dir(CKPT_ROOT_ID, "run_stage2ft", RUN2, "training_report_stage1.json"):
        run_py([
            "train_m3m_field.py",
            "--cache_dir", CACHE2,
            "--out_dir", RUN2,
            "--init", f"{RUN1}/best_m3m_field.pt",
            "--epochs", str(STAGE2_FINETUNE_EPOCHS),
            "--batch_size", str(BATCH),
            "--lr", "2e-4",
            "--min_scale", "1.0",
            "--device", DEVICE,
            "--workers", "2",
        ], cwd=CODE)
        upload_dir(RUN2, CKPT_ROOT_ID, "run_stage2ft")

    if not restore_dir(CKPT_ROOT_ID, "stage2_compare_ftmodel", CMP2, "report_stage2_comparison.json"):
        ensure_stage2_raw()
        run_py([
            "calibrate_stage2.py",
            "--folders", *S2_DIRS,
            "--ckpt", f"{RUN2}/best_m3m_field.pt",
            "--out_dir", CMP2,
            "--ms_scale", "0.5",
            "--calib_frac", "0.2",
            "--calib_mode", "per_band",
        ], cwd=CODE)
        upload_dir(CMP2, CKPT_ROOT_ID, "stage2_compare_ftmodel")
""")

code("""
# ==== 8. XEM BÁO CÁO & HÌNH SO SÁNH TRƯỚC / SAU HIỆU CHỈNH ====
from IPython.display import Image, display
for d in [CMP1, CMP2]:
    if not os.path.isdir(d) or not os.path.isfile(f"{d}/report_stage2_comparison.json"):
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
print("\\nToàn bộ model (.pt, .onnx), báo cáo và ảnh so sánh đã được lưu tại:")
print("https://drive.google.com/drive/folders/" + CKPT_ROOT_ID)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                    "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rgb_to_m3m_pipeline",
                   "Train_M3M_Field_Stage1_Calibrate_Stage2.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", os.path.normpath(out))
