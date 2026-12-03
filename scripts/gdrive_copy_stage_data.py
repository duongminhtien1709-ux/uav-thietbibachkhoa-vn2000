#!/usr/bin/env python3
"""Copy training-relevant UAV data (Mavic 3M RGB + MS bands, Stage-1 ortho) into
the shared 'DATA RAW+ XU LY 2/4 STAGE' Drive folder.

The source folders belong to another account (read-only for us), so files are
*copied* server-side with ``gdrive mutate cp`` (no download/upload).  The script
is idempotent: files that already exist (same name) in the destination are
skipped, so it can be re-run safely after interruptions.

Usage:
    python scripts/gdrive_copy_stage_data.py [--workers 8] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

DEST_ROOT = "1UdV4Yk3j60TUxz_gCTezM1zsDlMgrfQf"  # DATA RAW+ XU LY 2/4 STAGE

RAW_FILE_RE = re.compile(r"_(D\.JPG|MS_(G|R|RE|NIR)\.TIF)$", re.IGNORECASE)
FOLDER_MIME = "application/vnd.google-apps.folder"

# (source folder id, destination path relative to DEST_ROOT, filter)
JOBS = [
    ("1v0JqFsAhlJKzLKxqO_gx6l5t6CzIEl9C",
     ["Stage1_24-10-2026", "Raw_RGB_MS", "DJI_202610240906_015_SurveyBoundary"], "raw"),
    ("1NZz5b_GJIzpNPBG0np51HElLMa5i9C6h",
     ["Stage1_24-10-2026", "Raw_RGB_MS", "DJI_202610241018_001_SurveyBoundary"], "raw"),
    ("1eZpTTi3wdrDfseApSYpVyHuByp7598Ur",
     ["Stage2_28-11-2026", "Raw_RGB_MS", "DJI_202611280810_001_SurveyBoundary"], "raw"),
    ("1_zGo_X1kano-rw_lxJNMiwdjQzMBZo4U",
     ["Stage1_24-10-2026", "Results_Stage1_Ortho"], "ortho"),
]


def gd(*args: str, retries: int = 4) -> str:
    for attempt in range(retries):
        p = subprocess.run(["gdrive", *args], capture_output=True, text=True)
        if p.returncode == 0:
            return p.stdout
        time.sleep(2 ** attempt)
    raise RuntimeError(f"gdrive {' '.join(args)} failed: {p.stderr.strip()}")


def ls(folder_id: str) -> list[dict]:
    out = gd("readonly", "ls", folder_id, "--json")
    return json.loads(out) if out.strip() else []


def ensure_folder(parent: str, name: str, dry: bool) -> str:
    if parent.startswith("<new"):
        return f"<new:{name}>"
    for it in ls(parent):
        if it["name"] == name and it["mimeType"] == FOLDER_MIME:
            return it["id"]
    if dry:
        return f"<new:{name}>"
    out = gd("mutate", "mkdir", name, "--parent", parent)
    m = re.search(r"ID:\s*([\w-]+)", out)
    if not m:
        raise RuntimeError(f"cannot parse mkdir output: {out!r}")
    return m.group(1)


def wanted(item: dict, kind: str) -> bool:
    if item["mimeType"] == FOLDER_MIME:
        return False
    if kind == "raw":
        return bool(RAW_FILE_RE.search(item["name"]))
    return True  # ortho: every top-level file (AUTOCAD sub-folder skipped)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    tasks: list[tuple[str, str, str]] = []
    for src, path, kind in JOBS:
        parent = DEST_ROOT
        for part in path:
            parent = ensure_folder(parent, part, args.dry_run)
        existing = set() if parent.startswith("<new") else {i["name"] for i in ls(parent)}
        src_items = [i for i in ls(src) if wanted(i, kind)]
        todo = [i for i in src_items if i["name"] not in existing]
        print(f"[{'/'.join(path)}] source={len(src_items)} existing={len(existing)} todo={len(todo)}", flush=True)
        tasks += [(i["id"], i["name"], parent) for i in todo]

    if args.dry_run:
        print(f"DRY RUN: would copy {len(tasks)} files")
        return 0

    done = failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(gd, "mutate", "cp", fid, name, "--parent", parent): name
                for fid, name, parent in tasks}
        for f in as_completed(futs):
            try:
                f.result()
                done += 1
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAIL {futs[f]}: {e}", flush=True)
            if (done + failed) % 100 == 0:
                print(f"progress {done + failed}/{len(tasks)} (fail={failed})", flush=True)
    print(f"DONE copied={done} failed={failed} total={len(tasks)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
