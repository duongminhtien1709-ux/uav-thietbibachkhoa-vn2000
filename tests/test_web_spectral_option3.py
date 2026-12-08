"""Integration tests for Web Deployment of Model v2 + Option 3 Sentinel-2 Smooth Anchor (Drawing #23)."""
from __future__ import annotations

import base64
import json
import subprocess
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _start_public_srv(tmpdir: Path):
    from uav_app.adapters.webgpu_public_server import make_public_webgpu_server

    srv = make_public_webgpu_server(host="127.0.0.1", port=0)
    srv.workspace_store_dir = tmpdir / "ws"
    srv.spectral_ortho_dir = tmpdir / "spectral_ortho"  # type: ignore[attr-defined]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_public_server_spectral_schedule() -> None:
    with tempfile.TemporaryDirectory() as td:
        srv, base = _start_public_srv(Path(td))
        try:
            with urllib.request.urlopen(f"{base}/api/spectral/schedule", timeout=5) as resp:
                assert resp.status == 200
                data = json.loads(resp.read().decode("utf-8"))
            assert data["status"] == "ok"
            assert data["default_cycle_id"] == "ck3_2026_12_20"
            dates = [c["flight_date"] for c in data["cycles"]]
            assert dates == ["2026-10-25", "2026-11-28", "2026-12-20", "2027-01-16"]
            assert "ck3_booting" in data["stage_presets_m3m"]
            assert "ck4_ripening" in data["stage_presets_m3m"]
        finally:
            srv.shutdown()
            srv.server_close()


def test_public_server_s2_anchor_fallback_and_mocked_stac_cache() -> None:
    from rgb_to_m3m_pipeline.sentinel2_anchor import S2AnchorGrid
    from uav_app.adapters.spectral_anchor_routes import clear_s2_anchor_cache

    clear_s2_anchor_cache()
    with tempfile.TemporaryDirectory() as td:
        srv, base = _start_public_srv(Path(td))
        try:
            # 1. Offline / forced preset fallback
            req_fb = urllib.request.Request(
                f"{base}/api/spectral/s2-anchor",
                data=json.dumps({
                    "flight_date": "2026-12-20",
                    "stage_preset": "ck3_booting",
                    "force_mode": "stage_preset_fallback",
                    "scale_mode": "m3m",
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_fb, timeout=5) as resp:
                fb = json.loads(resp.read().decode("utf-8"))
            assert fb["status"] == "ok"
            assert fb["available"] is False
            assert fb["strategy"]["mode"] == "stage_preset_fallback"
            assert fb["stage_preset_target"] == pytest.approx([0.085, 0.055, 0.23, 0.48], abs=1e-4)

            # 2. Mocked live S2 grid + base64 decode verification + cache hit check
            bands = np.full((6, 6, 4), 0.20, dtype=np.float32)
            bands[..., 0] = 0.085
            bands[..., 1] = 0.055
            bands[..., 2] = 0.230
            bands[..., 3] = 0.480
            synth_grid = S2AnchorGrid(
                bands=bands,
                clear=np.ones((6, 6), dtype=bool),
                crs="EPSG:32648",
                x0=584000.0,
                y1=1040500.0,
                res_m=10.0,
                scene_date="2026-12-20",
                flight_date="2026-12-20",
                day_diff=0,
                clear_fraction=0.98,
                scale_mode="m3m",
                source_scene_ids=["S2C_MOCK_20261220"],
            )
            payload = json.dumps({
                "bbox": [105.7640, 9.4038, 105.7698, 9.4102],
                "flight_date": "2026-12-20",
                "scale_mode": "m3m",
                "stage_preset": "ck3_booting",
            }).encode("utf-8")

            with mock.patch("rgb_to_m3m_pipeline.sentinel2_anchor.fetch_s2_anchor_stac", return_value=synth_grid) as m_stac:
                req1 = urllib.request.Request(
                    f"{base}/api/spectral/s2-anchor",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req1, timeout=5) as r1:
                    d1 = json.loads(r1.read().decode("utf-8"))
                assert d1["available"] is True
                assert d1["cached"] is False
                assert d1["strategy"]["mode"] == "s2_10m_smooth"
                assert d1["grid"]["utm_zone"] == 48
                assert d1["grid"]["width"] == 6 and d1["grid"]["height"] == 6
                dec_bands = np.frombuffer(base64.b64decode(d1["grid"]["bands_f32_b64"]), dtype="<f4").reshape(6, 6, 4)
                assert np.allclose(dec_bands, bands, atol=1e-6)
                dec_clr = np.frombuffer(base64.b64decode(d1["grid"]["clear_u8_b64"]), dtype=np.uint8).reshape(6, 6)
                assert bool(dec_clr.all())

                req2 = urllib.request.Request(
                    f"{base}/api/spectral/s2-anchor",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req2, timeout=5) as r2:
                    d2 = json.loads(r2.read().decode("utf-8"))
                assert d2["cached"] is True
                assert m_stac.call_count == 1
        finally:
            clear_s2_anchor_cache()
            srv.shutdown()
            srv.server_close()


def test_public_server_anchor_ortho_upload_download_and_traversal_guard() -> None:
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    from rgb_to_m3m_pipeline.sentinel2_anchor import S2AnchorGrid, save_anchor_grid

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Create matching synthetic S2 10m grid + 4-band UAV orthomosaic at 0.25m/px (120x120 px = 30m x 30m)
        x0, y1 = 584000.0, 1040500.0
        s2_bands = np.zeros((5, 5, 4), dtype=np.float32)
        s2_bands[..., 0] = 0.085
        s2_bands[..., 1] = 0.055
        s2_bands[..., 2] = 0.230
        s2_bands[..., 3] = 0.480
        s2_npz = tmp / "s2_grid.npz"
        save_anchor_grid(
            S2AnchorGrid(
                bands=s2_bands,
                clear=np.ones((5, 5), dtype=bool),
                crs="EPSG:32648",
                x0=x0 - 10.0,
                y1=y1 + 10.0,
                res_m=10.0,
                scene_date="2026-12-20",
                flight_date="2026-12-20",
                day_diff=0,
                clear_fraction=1.0,
                scale_mode="m3m",
                source_scene_ids=["S2C_TEST"],
            ),
            str(s2_npz),
        )

        H, W = 120, 120
        ortho_in = tmp / "in_ortho.tif"
        yy, xx = np.mgrid[0:H, 0:W]
        rng = np.random.default_rng(7)
        arr = np.zeros((4, H, W), dtype=np.float32)
        arr[0] = 0.075 + 0.01 * np.sin(xx / 9.0) + rng.normal(0, 0.002, (H, W))
        arr[1] = 0.065 + 0.008 * np.cos(yy / 11.0) + rng.normal(0, 0.002, (H, W))
        arr[2] = 0.195 + 0.012 * np.sin((xx + yy) / 10.0)
        arr[3] = 0.370 + 0.020 * np.cos(xx / 12.0)
        arr = np.clip(arr, 0.01, 0.95).astype(np.float32)
        with rasterio.open(
            ortho_in,
            "w",
            driver="GTiff",
            height=H,
            width=W,
            count=4,
            dtype="float32",
            crs="EPSG:32648",
            transform=from_origin(x0, y1, 0.25, 0.25),
        ) as dst:
            dst.write(arr)

        srv, base = _start_public_srv(tmp)
        try:
            qs = urllib.parse.urlencode({
                "flight_date": "2026-12-20",
                "scale_mode": "m3m",
                "export_vis": "true",
                "s2_anchor_npz": str(s2_npz),
            })
            req = urllib.request.Request(
                f"{base}/api/spectral/anchor-ortho?{qs}",
                data=ortho_in.read_bytes(),
                headers={"Content-Type": "application/octet-stream"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                assert resp.status == 200
                res = json.loads(resp.read().decode("utf-8"))
            assert res["status"] == "ok"
            rep = res["report"]
            assert rep["anchor_mode"] == "s2_10m_smooth"
            assert rep["seam_ratio_10m"] < 1.15
            dl = res["download_urls"]
            for k in ("ortho", "NDVI", "NDRE", "GNDVI", "OSAVI", "report"):
                assert k in dl

            # Download every artifact and open GeoTIFFs
            for k in ("ortho", "NDVI", "NDRE", "GNDVI", "OSAVI"):
                with urllib.request.urlopen(f"{base}{dl[k]}", timeout=10) as fr:
                    assert fr.status == 200
                    tif_p = tmp / f"dl_{k}.tif"
                    tif_p.write_bytes(fr.read())
                with rasterio.open(tif_p) as src:
                    expected_bands = 4 if k == "ortho" else 1
                    assert src.count == expected_bands
                    data_out = src.read()
                    assert np.isfinite(data_out).all()

            with urllib.request.urlopen(f"{base}{dl['report']}", timeout=5) as rr:
                rep_dl = json.loads(rr.read().decode("utf-8"))
            assert rep_dl["anchor_mode"] == "s2_10m_smooth"

            # Path traversal guard checks
            for bad_url in (
                f"{base}/api/spectral/ortho-file/bad..id/anchored_4band.tif",
                f"{base}/api/spectral/ortho-file/{res['job_id']}/..%2f..%2fetc%2fpasswd",
            ):
                with pytest.raises(urllib.error.HTTPError) as exc_info:
                    urllib.request.urlopen(bad_url, timeout=5)
                assert exc_info.value.code in (400, 403, 404)
        finally:
            srv.shutdown()
            srv.server_close()


def test_legacy_server_spectral_schedule() -> None:
    import sys

    stubs = {}
    try:
        import ezdxf  # noqa: F401
    except ImportError:
        stubs["ezdxf"] = mock.MagicMock()

    with mock.patch.dict(sys.modules, stubs):
        from uav_app.adapters.server import make_server

        with tempfile.TemporaryDirectory() as td:
            proj_dir = Path(td)
            (proj_dir / "project_state.json").write_text(
                json.dumps({
                    "completed_modules": [],
                    "approved_optimizations": [],
                    "active_pipeline_config": {},
                    "next_milestones": [],
                }),
                encoding="utf-8",
            )
            srv = make_server(proj_dir, PROJECT_ROOT, 0)
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{srv.server_address[1]}"
                with urllib.request.urlopen(f"{base}/api/spectral/schedule", timeout=5) as resp:
                    assert resp.status == 200
                    data = json.loads(resp.read().decode("utf-8"))
                assert data["status"] == "ok"
                assert len(data["cycles"]) == 4
            finally:
                srv.service._lease.close()
                srv.shutdown()
                srv.server_close()


def test_html_worker_parity_zero_forbidden_emojis_and_node_syntax() -> None:
    ui_html = (PROJECT_ROOT / "ui" / "index.html").read_text(encoding="utf-8")
    mo_html = (PROJECT_ROOT / "MO_WEB_NHAN_DIEN_NGAY.html").read_text(encoding="utf-8")
    worker_js_path = PROJECT_ROOT / "deploy" / "cloudflare_worker_thietbibachkhoa.js"
    worker_js = worker_js_path.read_text(encoding="utf-8")

    assert ui_html == mo_html
    for emoji in ("🙈", "🔮", "✨", "❓", "💡"):
        assert emoji not in ui_html

    for token in (
        "m3m-s2-anchor-box",
        "m3m-cycle-select",
        "m3m-flight-date-input",
        "m3m-ortho-file-input",
        "function applySmoothRatioAnchorJS(",
        "function wgs84ToUtmJS(",
        "async function handleM3MAnchorOrthoUpload(",
        "/api/spectral/schedule",
        "/api/spectral/s2-anchor",
        "/api/spectral/anchor-ortho",
    ):
        assert token in ui_html
        assert token in worker_js

    chk = subprocess.run(["node", "--check", str(worker_js_path)], capture_output=True, text=True)
    assert chk.returncode == 0, chk.stderr


def test_v2_onnx_inference_smoke_and_notebook_default() -> None:
    ort = pytest.importorskip("onnxruntime")
    onnx_path = PROJECT_ROOT / "models" / "spectral" / "phenophys_rgb_to_m3m.onnx"
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = np.full((1, 3, 256, 256), 0.25, dtype=np.float32)
    y = sess.run(["m3m_4band_output"], {"rgb_input": x})[0]
    assert y.shape == (1, 4, 256, 256)
    assert np.isfinite(y).all()
    assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0

    nb = json.loads((PROJECT_ROOT / "rgb_to_m3m_pipeline" / "Virtual_MS_From_RGB.ipynb").read_text(encoding="utf-8"))
    cfg_src = "".join(nb["cells"][1]["source"])
    assert 'MODEL_CHOICE = "run_v2"' in cfg_src
