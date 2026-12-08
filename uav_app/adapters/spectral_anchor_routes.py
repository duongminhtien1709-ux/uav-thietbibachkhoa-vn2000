"""Leaf REST adapter for Option 3 Sentinel-2 Smooth Anchor & 4-Cycle Schedule.

Architecture Drawing #23 (`ARCHITECTURE.md` Mục 32).
Zero import cycles: lazy-imports `rgb_to_m3m_pipeline.sentinel2_anchor` inside
request handlers only, and imports no sibling server or domain modules.
"""
from __future__ import annotations

import base64
import dataclasses
import datetime as _dt
import json
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_SOC_TRANG_BBOX: List[float] = [105.7640, 9.4038, 105.7698, 9.4102]
MAX_ORTHO_UPLOAD_BYTES: int = 512 * 1024 * 1024  # 512 MB raw upload guard
_CACHE_TTL_SECONDS: float = 6.0 * 3600.0
_CACHE_MAX_ENTRIES: int = 32

_JOB_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
_FILENAME_RE = re.compile(r"^[a-zA-Z0-9._-]{1,128}$")
_ORTHO_FILE_PREFIX = "/api/spectral/ortho-file/"

FLIGHT_SCHEDULE_CYCLES: List[Dict[str, Any]] = [
    {
        "id": "ck1_2026_10_25",
        "cycle": "CK1",
        "label": "CK1 · 25/10/2026 (Sạ / Đầu vụ)",
        "flight_date": "2026-10-25",
        "backup_date": "2026-10-24",
        "stage_preset": "none",
        "status": "completed",
        "s1d_note": "S1D 23/10 (+2 ngày)",
        "s2_note": "S2A 27/10 (+2d, sạch)",
        "default_bbox": list(DEFAULT_SOC_TRANG_BBOX),
    },
    {
        "id": "ck2_2026_11_28",
        "cycle": "CK2",
        "label": "CK2 · 28/11/2026 (Đẻ nhánh)",
        "flight_date": "2026-11-28",
        "backup_date": "2026-11-29",
        "stage_preset": "none",
        "status": "completed",
        "s1d_note": "S1D 28/11 (trùng 0 ngày)",
        "s2_note": "S2 22/11 (-6d, 98.6% sạch -> 30m mềm)",
        "default_bbox": list(DEFAULT_SOC_TRANG_BBOX),
    },
    {
        "id": "ck3_2026_12_20",
        "cycle": "CK3",
        "label": "CK3 · 20/12/2026 (Sắp trổ · S2C Δ=0d)",
        "flight_date": "2026-12-20",
        "backup_date": "",
        "stage_preset": "ck3_booting",
        "status": "upcoming",
        "s1d_note": "S1D 22/12 (-2 ngày)",
        "s2_note": "Trùng S2C 20/12 (Δ=0d) + S2A 22/12 (+2d)",
        "default_bbox": list(DEFAULT_SOC_TRANG_BBOX),
    },
    {
        "id": "ck4_2027_01_16",
        "cycle": "CK4",
        "label": "CK4 · 16/01/2027 (Chín rộ · S2B -2d)",
        "flight_date": "2027-01-16",
        "backup_date": "2027-01-17",
        "stage_preset": "ck4_ripening",
        "status": "upcoming",
        "s1d_note": "S1D 15/01 (+1 ngày)",
        "s2_note": "Kẹp giữa S2B 14/01 (-2d) & S2C 19/01 (+3d)",
        "default_bbox": list(DEFAULT_SOC_TRANG_BBOX),
    },
]

_CACHE_LOCK = threading.Lock()
_S2_ANCHOR_CACHE: Dict[Tuple[Any, ...], Tuple[float, Any]] = {}


def clear_s2_anchor_cache() -> None:
    """Clear the bounded in-memory Sentinel-2 anchor grid cache."""
    with _CACHE_LOCK:
        _S2_ANCHOR_CACHE.clear()


def _parse_utm_from_crs(crs_str: str) -> Tuple[int, str]:
    txt = str(crs_str or "").upper()
    m = re.search(r"EPSG:(326|327)(\d{2})", txt)
    if m:
        hemi = "N" if m.group(1) == "326" else "S"
        return int(m.group(2)), hemi
    return 48, "N"


def _query_first(query: Dict[str, List[str]], key: str, default: str = "") -> str:
    vals = query.get(key)
    if vals:
        return str(vals[0]).strip()
    return default


def _parse_bool(val: object, default: bool = False) -> bool:
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off"):
        return False
    return default


def _normalize_date(raw: object) -> str:
    txt = str(raw or "").strip()
    if not txt:
        return ""
    m = re.match(r"^(\d{4})[-:/](\d{2})[-:/](\d{2})", txt)
    if m:
        cand = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        try:
            _dt.date.fromisoformat(cand)
            return cand
        except ValueError:
            return ""
    return ""


def _resolve_bbox(body: Dict[str, Any]) -> Tuple[float, float, float, float]:
    raw_bbox = body.get("bbox")
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        lons = [float(raw_bbox[0]), float(raw_bbox[2])]
        lats = [float(raw_bbox[1]), float(raw_bbox[3])]
        return (min(lons), min(lats), max(lons), max(lats))
    if isinstance(raw_bbox, str) and raw_bbox.strip():
        parts = [float(p.strip()) for p in raw_bbox.split(",") if p.strip()]
        if len(parts) == 4:
            lons = [parts[0], parts[2]]
            lats = [parts[1], parts[3]]
            return (min(lons), min(lats), max(lons), max(lats))
    gps_lat = body.get("gps_lat")
    gps_lon = body.get("gps_lon")
    if gps_lat is not None and gps_lon is not None:
        lon = float(gps_lon)
        lat = float(gps_lat)
        return (lon, lat, lon, lat)
    b = DEFAULT_SOC_TRANG_BBOX
    return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))


def _serialize_anchor_grid(grid: Any) -> Dict[str, Any]:
    import numpy as np

    bands_le = np.ascontiguousarray(grid.bands, dtype="<f4")
    clear_u8 = np.ascontiguousarray(grid.clear, dtype=np.uint8)
    zone, hemi = _parse_utm_from_crs(str(grid.crs))
    return {
        "crs": str(grid.crs),
        "utm_zone": zone,
        "hemisphere": hemi,
        "x0": float(grid.x0),
        "y1": float(grid.y1),
        "res_m": float(grid.res_m),
        "width": int(bands_le.shape[1]),
        "height": int(bands_le.shape[0]),
        "bands_f32_b64": base64.b64encode(bands_le.tobytes()).decode("ascii"),
        "clear_u8_b64": base64.b64encode(clear_u8.tobytes()).decode("ascii"),
    }


def _stage_preset_target(stage_preset: str, scale_mode: str, m3m_scale: object, s2_mod: Any) -> Optional[List[float]]:
    key = (stage_preset or "none").strip().lower()
    raw = s2_mod.STAGE_PRESETS_M3M.get(key)
    if raw is None:
        return None
    if scale_mode == "boa":
        sc = s2_mod.parse_m3m_scale(m3m_scale)
        return [round(float(raw[i]) / float(sc[i]), 5) for i in range(4)]
    return [round(float(x), 5) for x in raw]


def _default_ortho_root(repo_root: Path, output_base_dir: Optional[Path]) -> Path:
    return Path(output_base_dir) if output_base_dir is not None else (Path(repo_root) / "outputs" / "spectral_ortho")


def _schedule_payload() -> Dict[str, Any]:
    import rgb_to_m3m_pipeline.sentinel2_anchor as s2_mod

    return {
        "status": "ok",
        "default_cycle_id": "ck3_2026_12_20",
        "default_bbox": list(DEFAULT_SOC_TRANG_BBOX),
        "stage_presets_m3m": {k: list(v) for k, v in s2_mod.STAGE_PRESETS_M3M.items()},
        "cycles": [dict(c) for c in FLIGHT_SCHEDULE_CYCLES],
    }


def _handle_s2_anchor(raw_body: bytes) -> Tuple[int, Dict[str, Any]]:
    import rgb_to_m3m_pipeline.sentinel2_anchor as s2_mod

    if not raw_body:
        body: Dict[str, Any] = {}
    else:
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            return 400, {"status": "error", "error": f"Invalid JSON body: {exc}"}
        if not isinstance(body, dict):
            return 400, {"status": "error", "error": "JSON payload must be an object"}

    scale_mode = str(body.get("scale_mode") or "m3m").strip().lower()
    if scale_mode not in ("m3m", "boa"):
        scale_mode = "m3m"
    stage_preset = str(body.get("stage_preset") or "none").strip().lower()
    force_mode = str(body.get("force_mode") or "auto").strip().lower()
    m3m_scale_raw = body.get("m3m_scale", s2_mod.DEFAULT_M3M_SCALE)
    search_days = max(1, min(30, int(body.get("max_days") or body.get("search_days") or 10)))

    flight_date = _normalize_date(body.get("flight_date"))
    cycle_id = str(body.get("cycle_id") or "").strip()
    if not flight_date and cycle_id:
        for cy in FLIGHT_SCHEDULE_CYCLES:
            if cy["id"] == cycle_id:
                flight_date = cy["flight_date"]
                if stage_preset == "none":
                    stage_preset = cy["stage_preset"]
                break

    try:
        bbox = _resolve_bbox(body)
    except Exception as exc:
        return 400, {"status": "error", "error": f"Invalid bbox/GPS coordinates: {exc}"}

    preset_target = _stage_preset_target(stage_preset, scale_mode, m3m_scale_raw, s2_mod)

    if force_mode in ("stage_preset_fallback", "none"):
        strategy = s2_mod.select_anchor_strategy(0.0, 999, stage_preset=stage_preset, force_mode=force_mode)
        return 200, {
            "status": "ok",
            "available": False,
            "cached": False,
            "strategy": dataclasses.asdict(strategy),
            "scene_date": "",
            "flight_date": flight_date,
            "day_diff": None,
            "clear_pct": 0.0,
            "scale_mode": scale_mode,
            "source_scene_ids": [],
            "stage_preset": stage_preset,
            "stage_preset_target": preset_target,
            "grid": None,
            "warning": None,
        }

    anchor = None
    cached = False
    warning: Optional[str] = None
    s2_npz = str(body.get("s2_anchor_npz") or body.get("s2_anchor_path") or "").strip()

    if s2_npz:
        p = Path(s2_npz)
        if not p.is_file():
            return 400, {"status": "error", "error": f"Missing local Sentinel-2 anchor file: {s2_npz}"}
        try:
            if p.suffix.lower() == ".npz":
                anchor = s2_mod.load_anchor_grid(str(p))
            else:
                anchor = s2_mod.load_s2_geotiff(
                    str(p),
                    flight_date=flight_date,
                    scale_mode=scale_mode,
                    m3m_scale=m3m_scale_raw,
                )
        except Exception as exc:
            warning = f"Local Sentinel-2 anchor load failed ({exc}); degraded cleanly."
    elif flight_date:
        sc_vec = s2_mod.parse_m3m_scale(m3m_scale_raw)
        sc_key = tuple(round(float(x), 4) for x in sc_vec)
        cache_key = (
            tuple(round(x, 4) for x in bbox),
            flight_date,
            scale_mode,
            sc_key,
            search_days,
        )
        now = time.time()
        with _CACHE_LOCK:
            hit = _S2_ANCHOR_CACHE.get(cache_key)
            if hit is not None and (now - hit[0]) <= _CACHE_TTL_SECONDS:
                anchor = hit[1]
                cached = True
        if anchor is None:
            try:
                anchor = s2_mod.fetch_s2_anchor_stac(
                    bbox_lonlat=bbox,
                    flight_date=flight_date,
                    search_days=search_days,
                    scale_mode=scale_mode,
                    m3m_scale=m3m_scale_raw,
                )
                if anchor is not None:
                    with _CACHE_LOCK:
                        if len(_S2_ANCHOR_CACHE) >= _CACHE_MAX_ENTRIES:
                            oldest = min(_S2_ANCHOR_CACHE.items(), key=lambda kv: kv[1][0])[0]
                            _S2_ANCHOR_CACHE.pop(oldest, None)
                        _S2_ANCHOR_CACHE[cache_key] = (time.time(), anchor)
            except Exception as exc:
                warning = f"Sentinel-2 STAC unavailable ({exc}); degraded to offline strategy."
                anchor = None
    else:
        warning = "Missing flight_date; degraded to offline strategy."

    if anchor is not None:
        strategy = s2_mod.select_anchor_strategy(
            anchor.clear_fraction,
            anchor.day_diff,
            stage_preset=stage_preset,
            force_mode=force_mode,
        )
        grid_payload = _serialize_anchor_grid(anchor)
        return 200, {
            "status": "ok",
            "available": True,
            "cached": cached,
            "strategy": dataclasses.asdict(strategy),
            "scene_date": str(anchor.scene_date),
            "flight_date": str(anchor.flight_date or flight_date),
            "day_diff": int(anchor.day_diff),
            "clear_pct": round(float(anchor.clear_fraction) * 100.0, 1),
            "scale_mode": scale_mode,
            "source_scene_ids": list(anchor.source_scene_ids),
            "stage_preset": stage_preset,
            "stage_preset_target": preset_target,
            "grid": grid_payload,
            "warning": warning,
        }

    strategy = s2_mod.select_anchor_strategy(0.0, 999, stage_preset=stage_preset, force_mode=force_mode)
    return 200, {
        "status": "ok",
        "available": False,
        "cached": False,
        "strategy": dataclasses.asdict(strategy),
        "scene_date": "",
        "flight_date": flight_date,
        "day_diff": None,
        "clear_pct": 0.0,
        "scale_mode": scale_mode,
        "source_scene_ids": [],
        "stage_preset": stage_preset,
        "stage_preset_target": preset_target,
        "grid": None,
        "warning": warning,
    }


def _handle_anchor_ortho(
    raw_body: bytes,
    content_type: str,
    query: Dict[str, List[str]],
    repo_root: Path,
    output_base_dir: Optional[Path] = None,
) -> Tuple[int, Dict[str, Any]]:
    import rgb_to_m3m_pipeline.sentinel2_anchor as s2_mod

    if len(raw_body) > MAX_ORTHO_UPLOAD_BYTES:
        return 413, {"status": "error", "error": f"Orthomosaic upload exceeds {MAX_ORTHO_UPLOAD_BYTES // (1024 * 1024)} MB limit."}

    opts: Dict[str, Any] = {
        "flight_date": _query_first(query, "flight_date"),
        "stage_preset": _query_first(query, "stage_preset", "none"),
        "scale_mode": _query_first(query, "scale_mode", "m3m"),
        "m3m_scale": _query_first(query, "m3m_scale", str(s2_mod.DEFAULT_M3M_SCALE)),
        "force_mode": _query_first(query, "force_mode", "auto"),
        "tile_size": _query_first(query, "tile_size", "2048"),
        "export_vis": _parse_bool(_query_first(query, "export_vis", "true"), True),
        "dn_divisor": _query_first(query, "dn_divisor", "0"),
        "s2_anchor_npz": _query_first(query, "s2_anchor_npz") or _query_first(query, "s2_anchor"),
        "ortho_path": _query_first(query, "ortho_path"),
    }

    ctype = (content_type or "").split(";", 1)[0].strip().lower()
    raw_tif_bytes: Optional[bytes] = None
    if ctype in ("", "application/json") and raw_body and raw_body.lstrip().startswith(b"{"):
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            return 400, {"status": "error", "error": f"Invalid JSON body: {exc}"}
        if not isinstance(body, dict):
            return 400, {"status": "error", "error": "JSON payload must be an object"}
        for k in (
            "flight_date",
            "stage_preset",
            "scale_mode",
            "m3m_scale",
            "force_mode",
            "tile_size",
            "export_vis",
            "dn_divisor",
            "s2_anchor_npz",
            "s2_anchor",
            "ortho_path",
        ):
            if k in body and body[k] is not None:
                dest = "s2_anchor_npz" if k == "s2_anchor" else k
                opts[dest] = body[k]
        if body.get("tiff_base64"):
            try:
                raw_tif_bytes = base64.b64decode(str(body["tiff_base64"]), validate=True)
            except Exception as exc:
                return 400, {"status": "error", "error": f"Invalid tiff_base64: {exc}"}
    elif raw_body:
        raw_tif_bytes = raw_body

    src_path_str = str(opts.get("ortho_path") or "").strip()
    if raw_tif_bytes is None and not src_path_str:
        return 400, {"status": "error", "error": "Missing 4-band GeoTIFF bytes or 'ortho_path'."}

    base_root = _default_ortho_root(repo_root, output_base_dir)
    job_id = "ortho_" + time.strftime("%Y%m%d_%H%M%S") + "_" + secrets.token_hex(4)
    job_dir = (base_root / job_id).resolve()
    job_dir.mkdir(parents=True, exist_ok=True)

    uploaded_tmp: Optional[Path] = None
    if raw_tif_bytes is not None:
        uploaded_tmp = job_dir / "input.tif"
        uploaded_tmp.write_bytes(raw_tif_bytes)
        in_tif = uploaded_tmp
    else:
        in_tif = Path(src_path_str)
        if not in_tif.is_file():
            return 400, {"status": "error", "error": f"Orthomosaic file not found: {src_path_str}"}

    s2_grid = None
    s2_path_str = str(opts.get("s2_anchor_npz") or "").strip()
    flight_date = _normalize_date(opts.get("flight_date"))
    scale_mode = str(opts.get("scale_mode") or "m3m").strip().lower()
    if scale_mode not in ("m3m", "boa"):
        scale_mode = "m3m"
    m3m_scale = opts.get("m3m_scale", s2_mod.DEFAULT_M3M_SCALE)
    stage_preset = str(opts.get("stage_preset") or "none").strip().lower()
    force_mode = str(opts.get("force_mode") or "auto").strip().lower()
    tile_size = max(256, int(opts.get("tile_size") or 2048))
    export_vis = _parse_bool(opts.get("export_vis"), True)
    dn_divisor = float(opts.get("dn_divisor") or 0.0)

    if s2_path_str:
        sp = Path(s2_path_str)
        if not sp.is_file():
            return 400, {"status": "error", "error": f"Sentinel-2 anchor file not found: {s2_path_str}"}
        s2_grid = (
            s2_mod.load_anchor_grid(str(sp))
            if sp.suffix.lower() == ".npz"
            else s2_mod.load_s2_geotiff(str(sp), flight_date=flight_date, scale_mode=scale_mode, m3m_scale=m3m_scale)
        )

    out_tif = job_dir / "anchored_4band.tif"
    try:
        try:
            report = s2_mod.anchor_orthomosaic(
                in_paths=[str(in_tif)],
                out_ortho_path=str(out_tif),
                anchor=s2_grid,
                flight_date=flight_date,
                scale_mode=scale_mode,
                m3m_scale=m3m_scale,
                stage_preset=stage_preset,
                force_mode=force_mode,
                tile_size=tile_size,
                export_vis=export_vis,
                out_dir_vis=str(job_dir),
                dn_divisor=dn_divisor,
            )
        except Exception as stac_exc:
            if s2_grid is not None or not flight_date:
                raise
            # Graceful fallback when offline / STAC fails during ortho anchoring
            report = s2_mod.anchor_orthomosaic(
                in_paths=[str(in_tif)],
                out_ortho_path=str(out_tif),
                anchor=None,
                flight_date="",
                scale_mode=scale_mode,
                m3m_scale=m3m_scale,
                stage_preset=stage_preset,
                force_mode=force_mode if force_mode != "auto" else "auto",
                tile_size=tile_size,
                export_vis=export_vis,
                out_dir_vis=str(job_dir),
                dn_divisor=dn_divisor,
            )
            report["warning"] = f"S2 STAC fallback ({stac_exc})"
    except Exception as exc:
        return 400, {"status": "error", "error": str(exc)}
    finally:
        if uploaded_tmp is not None and uploaded_tmp.exists():
            try:
                uploaded_tmp.unlink()
            except Exception:
                pass

    download_urls: Dict[str, str] = {
        "ortho": f"{_ORTHO_FILE_PREFIX}{job_id}/anchored_4band.tif",
        "report": f"{_ORTHO_FILE_PREFIX}{job_id}/anchored_4band_anchor_report.json",
    }
    vi_paths = report.get("vi_paths") or {}
    if isinstance(vi_paths, dict):
        for vn, p in vi_paths.items():
            fname = Path(str(p)).name
            if (job_dir / fname).is_file():
                download_urls[str(vn)] = f"{_ORTHO_FILE_PREFIX}{job_id}/{fname}"

    return 200, {
        "status": "ok",
        "job_id": job_id,
        "report": report,
        "download_urls": download_urls,
    }


def handle_spectral_get(
    path: str,
    query: Dict[str, List[str]],
    repo_root: Path,
    output_base_dir: Optional[Path] = None,
) -> Optional[Tuple[int, bytes, str, Optional[str]]]:
    """Handle spectral schedule and orthomosaic file download GET routes."""
    if path == "/api/spectral/schedule":
        raw = json.dumps(_schedule_payload(), ensure_ascii=False).encode("utf-8")
        return 200, raw, "application/json; charset=utf-8", None

    if path.startswith(_ORTHO_FILE_PREFIX):
        rel = path[len(_ORTHO_FILE_PREFIX):]
        parts = rel.split("/")
        if len(parts) != 2 or ".." in parts:
            raw = json.dumps({"status": "error", "error": "Invalid ortho file path"}, ensure_ascii=False).encode("utf-8")
            return 400, raw, "application/json; charset=utf-8", None
        job_id, filename = parts[0], parts[1]
        if not _JOB_ID_RE.match(job_id) or not _FILENAME_RE.match(filename):
            raw = json.dumps({"status": "error", "error": "Invalid job_id or filename"}, ensure_ascii=False).encode("utf-8")
            return 400, raw, "application/json; charset=utf-8", None

        base_root = _default_ortho_root(repo_root, output_base_dir).resolve()
        candidate = (base_root / job_id / filename).resolve()
        if not candidate.is_relative_to(base_root):
            raw = json.dumps({"status": "forbidden", "error": "Path escapes ortho storage root"}, ensure_ascii=False).encode("utf-8")
            return 403, raw, "application/json; charset=utf-8", None
        if not candidate.is_file():
            raw = json.dumps({"status": "not_found", "error": f"File not found: {filename}"}, ensure_ascii=False).encode("utf-8")
            return 404, raw, "application/json; charset=utf-8", None

        sfx = candidate.suffix.lower()
        if sfx in (".tif", ".tiff"):
            return 200, candidate.read_bytes(), "image/tiff", filename
        if sfx == ".json":
            return 200, candidate.read_bytes(), "application/json; charset=utf-8", None
        return 200, candidate.read_bytes(), "application/octet-stream", filename

    return None


def handle_spectral_post(
    path: str,
    raw_body: bytes,
    content_type: str,
    query: Dict[str, List[str]],
    repo_root: Path,
    output_base_dir: Optional[Path] = None,
) -> Optional[Tuple[int, Dict[str, Any]]]:
    """Handle spectral S2 anchor grid and orthomosaic anchoring POST routes."""
    if path == "/api/spectral/s2-anchor":
        return _handle_s2_anchor(raw_body)
    if path == "/api/spectral/anchor-ortho":
        return _handle_anchor_ortho(
            raw_body=raw_body,
            content_type=content_type,
            query=query,
            repo_root=repo_root,
            output_base_dir=output_base_dir,
        )
    return None
