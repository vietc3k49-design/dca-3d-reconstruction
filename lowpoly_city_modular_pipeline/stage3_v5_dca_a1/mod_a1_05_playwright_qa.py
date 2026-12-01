"""Stage 3 A1 Playwright WebGL 2.0 QA Auditor and Vietnamese Markdown Report Generator."""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import ast
import functools
import http.server
import io
import json
import math
import py_compile
import re
import socket
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

STAGE3_A1_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = STAGE3_A1_DIR.parent

SPLIT_VIEWER_HTML = "lowpoly_city_a1_before_vs_after_viewer.html"
SINGLE_VIEWER_HTML = "lowpoly_city_a1_v5_dca_50cams_viewer.html"

OUT_SPLIT_ISO_PNG = "qa_a1_split_iso.png"
OUT_SPLIT_CLOSEUP_PNG = "qa_a1_split_closeup.png"
OUT_SINGLE_50CAMS_PNG = "qa_a1_single_50cams.png"
OUT_SINGLE_TOP_PNG = "qa_a1_single_top.png"
OUT_AUDIT_SHEET_PNG = "qa_a1_webgl_audit_sheet.png"
OUT_QA_REPORT_JSON = "qa_a1_report.json"
OUT_MARKDOWN_REPORT = "STAGE3_A1_V5_DCA_REPORT.md"

OLD_MVS_BASELINE_S = 1351.22
VIEWPORT_WIDTH = 1280
VIEWPORT_HEIGHT = 800
BROWSER_LAUNCH_ARGS = [
    "--use-gl=angle",
    "--use-angle=d3d11",
    "--enable-webgl",
    "--ignore-gpu-blocklist",
]


class _QuietThreadingHTTPServer(http.server.ThreadingHTTPServer):
    """Daemonized threaded HTTP server with address reuse enabled."""

    allow_reuse_address = True
    daemon_threads = True


class _QuietHTTPHandler(http.server.SimpleHTTPRequestHandler):
    """Static file handler that suppresses request logs and supports `.splat` MIME."""

    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".splat": "application/octet-stream",
        ".json": "application/json",
    }

    def log_message(self, format: str, *args: Any) -> None:
        return


def _is_port_open(host: str, port: int, timeout: float = 0.4) -> bool:
    """Return True if a TCP connection succeeds on `(host, port)`."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


def _load_font(size: int = 16) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a crisp TrueType font if available, falling back to PIL default."""
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _build_audit_sheet(
    panels: list[tuple[str, Path | Image.Image]],
    out_path: Path,
    header_text: str | None = None,
    tile_w: int = 640,
) -> tuple[int, int]:
    """Compose a labeled 2x2 PNG comparison collage from captured screenshots."""
    if not panels:
        raise ValueError("Cannot build audit sheet from empty panel list")

    loaded: list[tuple[str, Image.Image]] = []
    for label, src in panels:
        if isinstance(src, Image.Image):
            im = src.convert("RGB")
        else:
            with Image.open(Path(src)) as opened:
                im = opened.convert("RGB")
        loaded.append((label, im))

    w0, h0 = loaded[0][1].size
    tile_h = max(1, int(round(tile_w * h0 / max(w0, 1))))
    cols = 2
    rows = (len(loaded) + cols - 1) // cols
    pad = 14
    gap = 14
    label_h = 30
    header_h = 44 if header_text else 0

    canvas_w = pad * 2 + cols * tile_w + (cols - 1) * gap
    canvas_h = pad * 2 + header_h + rows * (label_h + tile_h) + (rows - 1) * gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), (11, 15, 23))
    draw = ImageDraw.Draw(canvas)
    title_font = _load_font(16)
    label_font = _load_font(14)

    if header_text:
        draw.rectangle(
            [pad, pad, canvas_w - pad, pad + header_h - 6],
            fill=(20, 30, 48),
            outline=(56, 78, 110),
            width=1,
        )
        draw.text((pad + 14, pad + 11), header_text, fill=(248, 250, 252), font=title_font)

    y_start = pad + header_h
    for idx, (label, im) in enumerate(loaded):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + gap)
        y0 = y_start + r * (label_h + tile_h + gap)
        draw.rectangle([x0, y0, x0 + tile_w, y0 + label_h], fill=(22, 32, 52))
        draw.text((x0 + 10, y0 + 7), label, fill=(253, 224, 71), font=label_font)
        resized = im.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(resized, (x0, y0 + label_h))
        draw.rectangle(
            [x0, y0, x0 + tile_w, y0 + label_h + tile_h],
            outline=(71, 85, 105),
            width=2,
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return canvas.size


def _wait_anim_frames(page: Any, count: int = 4) -> None:
    """Wait for at least `count` browser requestAnimationFrame ticks."""
    page.evaluate(
        """(n) => new Promise((resolve) => {
            let k = 0;
            function step() {
                k += 1;
                if (k >= n) resolve(true);
                else requestAnimationFrame(step);
            }
            requestAnimationFrame(step);
        })""",
        count,
    )


def _wait_cam_settled(page: Any, timeout_ms: int = 1500) -> None:
    """Wait until optional camera tween finishes and several WebGL frames render."""
    page.evaluate(
        """(maxMs) => new Promise((resolve) => {
            const t0 = performance.now();
            function poll() {
                const animActive = (typeof camAnim !== "undefined" && camAnim !== null);
                if (!animActive || (performance.now() - t0 >= maxMs)) {
                    let k = 0;
                    function tail() {
                        k += 1;
                        if (k >= 4) resolve(true);
                        else requestAnimationFrame(tail);
                    }
                    requestAnimationFrame(tail);
                } else {
                    requestAnimationFrame(poll);
                }
            }
            requestAnimationFrame(poll);
        })""",
        timeout_ms,
    )


def _wait_viewer_ready_and_frames(
    page: Any,
    min_frames: int = 10,
    timeout_ms: int = 25000,
) -> dict[str, Any]:
    """Wait until `window.__SPLAT_VIEWER__` reports ready and >= 10 frames rendered."""
    page.wait_for_function(
        """(minFrames) => {
            const api = window.__SPLAT_VIEWER__;
            if (!api) return false;
            const canvas = document.querySelector("canvas");
            if (!canvas || canvas.width <= 0 || canvas.height <= 0) return false;
            if (typeof api.isReady === "function" && !api.isReady()) return false;
            if (api.ready === false) return false;
            const st = (typeof api.getStats === "function") ? api.getStats() : null;
            if (st && st.ready === false) return false;
            if (!window.__qaFrameTrackerInstalled) {
                window.__qaFrameTrackerInstalled = true;
                window.__qaRafFrames = 0;
                const tick = () => {
                    window.__qaRafFrames += 1;
                    if (window.__qaRafFrames < 240) requestAnimationFrame(tick);
                };
                requestAnimationFrame(tick);
            }
            const reported = st
                ? (st.frameCount ?? st.framesRendered ?? st.renderedFrames ?? st.frames)
                : (typeof api.frameCount === "number" ? api.frameCount : undefined);
            if (typeof reported === "number") {
                return reported >= minFrames && (window.__qaRafFrames || 0) >= minFrames;
            }
            return (window.__qaRafFrames || 0) >= minFrames;
        }""",
        arg=min_frames,
        timeout=timeout_ms,
    )
    return page.evaluate(
        """() => {
            const api = window.__SPLAT_VIEWER__;
            const st = (api && typeof api.getStats === "function") ? api.getStats() : {};
            return {
                stats: st,
                rafFrames: window.__qaRafFrames || 0
            };
        }"""
    )


def _measure_live_fps(page: Any) -> dict[str, Any]:
    """Measure live requestAnimationFrame FPS over >= 30 frames and >= 650 ms."""
    return page.evaluate(
        """() => new Promise((resolve) => {
            const stamps = [];
            function tick(ts) {
                stamps.push(ts);
                const elapsed = ts - stamps[0];
                if ((stamps.length >= 30 && elapsed >= 650.0) || stamps.length >= 120 || (stamps.length >= 2 && elapsed >= 2000.0)) {
                    const dt = elapsed / 1000.0;
                    const fps = dt > 0 ? (stamps.length - 1) / dt : 0.0;
                    const api = window.__SPLAT_VIEWER__;
                    const st = (api && typeof api.getStats === "function") ? api.getStats() : {};
                    const statEl = document.getElementById("statFps");
                    resolve({
                        fps: Number(fps.toFixed(2)),
                        frames: stamps.length - 1,
                        window_ms: Number(elapsed.toFixed(2)),
                        viewer_reported_fps: typeof st.fps === "number" ? Number(st.fps.toFixed(2)) : null,
                        hud_stat_fps: statEl ? (statEl.textContent || "").trim() : ""
                    });
                    return;
                }
                requestAnimationFrame(tick);
            }
            requestAnimationFrame(tick);
        })"""
    )


def _check_hud_metrics(page: Any) -> dict[str, Any]:
    """Inspect visible HUD metric spans and ensure zero `--` placeholders remain."""
    return page.evaluate(
        """() => {
            const metricSelectors = [
                'span[id^="stat"]',
                'span[id^="hud"]',
                '[data-metric]',
                '.metric-val',
                '.stat-val',
                '.hud .val',
                '.hud-card .val'
            ];
            const containerSelectors = [
                '.hud span',
                '#hud span',
                '#hudPanel span',
                '.hud-panel span',
                '.audit-card span',
                '.metrics span',
                '.stats span',
                '#auditTable td'
            ];

            const seen = new Set();
            const hudFields = {};
            const dashBugs = [];

            function isVisible(el) {
                if (!el || el.closest('[hidden]')) return false;
                const cs = window.getComputedStyle(el);
                return cs.display !== 'none' && cs.visibility !== 'hidden';
            }

            function inspectNode(el, requireNonEmpty, idxHint) {
                if (!el || seen.has(el) || !isVisible(el)) return;
                seen.add(el);
                const txt = (el.textContent || "").trim();
                const key = el.id || el.getAttribute("data-metric") || el.className || ("node_" + idxHint);
                if (txt.length > 0 || requireNonEmpty) {
                    hudFields[key] = txt;
                }
                if (txt.includes("--") || txt === "..." || txt.includes("NaN") || txt.includes("undefined")) {
                    dashBugs.push(key + "=" + txt);
                } else if (requireNonEmpty && txt.length === 0) {
                    dashBugs.push(key + "=<empty>");
                }
            }

            let idx = 0;
            for (const sel of metricSelectors) {
                for (const el of document.querySelectorAll(sel)) {
                    inspectNode(el, true, idx++);
                }
            }
            for (const sel of containerSelectors) {
                for (const el of document.querySelectorAll(sel)) {
                    inspectNode(el, false, idx++);
                }
            }

            return {
                hud_fields: hudFields,
                checked_count: seen.size,
                dash_bugs: dashBugs,
                hud_no_dash_ok: dashBugs.length === 0
            };
        }"""
    )


def _get_gl_error(page: Any) -> int:
    """Query `window.__SPLAT_VIEWER__.getGlError()` cleanly."""
    return int(
        page.evaluate(
            """() => {
                const api = window.__SPLAT_VIEWER__;
                if (!api) return -1;
                if (typeof api.getGlError === "function") return Number(api.getGlError());
                if (typeof api.getStats === "function") {
                    const st = api.getStats();
                    if (st && typeof st.glError === "number") return Number(st.glError);
                }
                return -1;
            }"""
        )
    )


def _extract_canvas_pixels(page: Any, png_bytes: bytes) -> tuple[np.ndarray, dict[str, float]]:
    """Crop screenshot to `<canvas>` bounds (masking fixed HUD cards) and compute stats."""
    with Image.open(io.BytesIO(png_bytes)) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

    h, w, _ = rgb.shape
    boxes = page.evaluate(
        """() => {
            const canvas = document.querySelector("canvas");
            const cRect = canvas ? canvas.getBoundingClientRect() : null;
            const hudSelectors = [".hud", "#hud", "#hudPanel", ".hud-panel", ".audit-card", ".topbar", "#compareSliderBar"];
            const hudRects = [];
            for (const sel of hudSelectors) {
                for (const el of document.querySelectorAll(sel)) {
                    const r = el.getBoundingClientRect();
                    if (r.width > 1 && r.height > 1) {
                        hudRects.push({
                            x0: Math.floor(r.left),
                            y0: Math.floor(r.top),
                            x1: Math.ceil(r.right),
                            y1: Math.ceil(r.bottom)
                        });
                    }
                }
            }
            return {
                canvas: cRect ? {
                    x0: Math.max(0, Math.floor(cRect.left)),
                    y0: Math.max(0, Math.floor(cRect.top)),
                    x1: Math.ceil(cRect.right),
                    y1: Math.ceil(cRect.bottom)
                } : null,
                hudRects
            };
        }"""
    )

    cbox = boxes.get("canvas")
    if cbox and cbox["x1"] > cbox["x0"] and cbox["y1"] > cbox["y0"]:
        x0 = max(0, int(cbox["x0"]))
        y0 = max(0, int(cbox["y0"]))
        x1 = min(w, int(cbox["x1"]))
        y1 = min(h, int(cbox["y1"]))
    else:
        x0, y0, x1, y1 = 0, 0, w, h

    canvas_crop = rgb[y0:y1, x0:x1]
    ch, cw, _ = canvas_crop.shape
    mask = np.ones((ch, cw), dtype=bool)
    for b in boxes.get("hudRects", []):
        bx0 = max(0, int(b["x0"]) - x0)
        by0 = max(0, int(b["y0"]) - y0)
        bx1 = min(cw, int(b["x1"]) - x0)
        by1 = min(ch, int(b["y1"]) - y0)
        if bx1 > bx0 and by1 > by0:
            mask[by0:by1, bx0:bx1] = False

    visible_pixels = canvas_crop[mask] if int(mask.sum()) >= max(100, int(0.10 * ch * cw)) else canvas_crop.reshape(-1, 3)
    stats = {
        "full_mean_rgb": round(float(rgb.mean()), 3),
        "full_std_rgb": round(float(rgb.std()), 3),
        "canvas_mean_rgb": round(float(visible_pixels.mean()), 3),
        "canvas_std_rgb": round(float(visible_pixels.std()), 3),
        "canvas_w": int(cw),
        "canvas_h": int(ch),
    }
    return canvas_crop, stats


def _capture_canvas_state(page: Any, out_png: Path | None = None) -> tuple[np.ndarray, dict[str, float]]:
    """Wait for camera settle, take a PNG screenshot, optionally save it, and return canvas pixels."""
    _wait_cam_settled(page)
    _wait_anim_frames(page, 4)
    time.sleep(0.06)
    png_bytes = page.screenshot(type="png")
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        out_png.write_bytes(png_bytes)
    return _extract_canvas_pixels(page, png_bytes)


def _launch_browser(pw: Any) -> tuple[Any, str]:
    """Launch headless Edge (`channel='msedge'`) with ANGLE D3D11 WebGL, or fallback to Chromium."""
    try:
        browser = pw.chromium.launch(channel="msedge", headless=True, args=BROWSER_LAUNCH_ARGS)
        return browser, "msedge"
    except Exception as exc:
        print(f"[Warn] msedge launch unavailable ({exc}); falling back to Chromium.", flush=True)
        browser = pw.chromium.launch(headless=True, args=BROWSER_LAUNCH_ARGS)
        return browser, "chromium"


def run_playwright_qa(
    work_dir: Path = STAGE3_A1_DIR,
    port: int = 8794,
    *,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Run headless Edge/Chromium WebGL 2.0 QA across both Stage 3 A1 viewers."""
    from playwright.sync_api import sync_playwright

    t0 = time.perf_counter()
    work_dir = Path(work_dir).resolve()
    split_html = work_dir / SPLIT_VIEWER_HTML
    single_html = work_dir / SINGLE_VIEWER_HTML
    for p in (split_html, single_html):
        if not p.exists():
            raise FileNotFoundError(f"Missing required viewer HTML: {p}")

    host = "127.0.0.1"
    if _is_port_open(host, port):
        raise RuntimeError(f"Port {port} on {host} is already in use before starting QA server.")

    handler = functools.partial(_QuietHTTPHandler, directory=str(work_dir))
    server = _QuietThreadingHTTPServer((host, port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[dict[str, Any]] = []
    split_viewer_stats: dict[str, Any] = {}
    single_viewer_stats: dict[str, Any] = {}
    browser_channel = "unknown"
    sheet_size: tuple[int, int] = (0, 0)

    split_iso_path = work_dir / OUT_SPLIT_ISO_PNG
    split_closeup_path = work_dir / OUT_SPLIT_CLOSEUP_PNG
    single_50cams_path = work_dir / OUT_SINGLE_50CAMS_PNG
    single_top_path = work_dir / OUT_SINGLE_TOP_PNG
    sheet_path = work_dir / OUT_AUDIT_SHEET_PNG
    report_path = work_dir / OUT_QA_REPORT_JSON

    try:
        deadline = time.time() + 5.0
        while not _is_port_open(host, port) and time.time() < deadline:
            time.sleep(0.05)
        if not _is_port_open(host, port):
            raise RuntimeError(f"Local HTTP server failed to bind {host}:{port}")

        with sync_playwright() as pw:
            browser, browser_channel = _launch_browser(pw)
            try:
                # ----------------------------------------------------------
                # 1. Split Comparison Viewer (Brush 800px vs V5_DCA SH2 1024px)
                # ----------------------------------------------------------
                split_url = f"http://{host}:{port}/{SPLIT_VIEWER_HTML}"
                ctx1 = browser.new_context(
                    viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
                    device_scale_factor=1,
                )
                try:
                    page1 = ctx1.new_page()
                    page1.on(
                        "console",
                        lambda msg: console_errors.append(f"[split] {msg.text}")
                        if msg.type == "error"
                        else None,
                    )
                    page1.on("pageerror", lambda err: page_errors.append(f"[split] {err}"))
                    page1.on(
                        "requestfailed",
                        lambda req: failed_requests.append(
                            {"viewer": "split", "url": req.url, "method": req.method, "failure": str(req.failure)}
                        ),
                    )
                    page1.on(
                        "response",
                        lambda res: failed_requests.append(
                            {"viewer": "split", "url": res.url, "status": int(res.status)}
                        )
                        if res.status >= 400
                        else None,
                    )

                    page1.goto(split_url, wait_until="load", timeout=30000)
                    ready_info_1 = _wait_viewer_ready_and_frames(page1, min_frames=10)
                    fps_info_1 = _measure_live_fps(page1)
                    hud_info_1 = _check_hud_metrics(page1)
                    gl_err_1_init = _get_gl_error(page1)

                    page1.evaluate(
                        """() => {
                            const api = window.__SPLAT_VIEWER__;
                            if (typeof api.setSplit === "function") api.setSplit(0.50);
                            if (typeof api.setPreset === "function") api.setPreset("iso");
                        }"""
                    )
                    _, iso_stats = _capture_canvas_state(page1, split_iso_path)

                    # Interactive split check: setSplit(0.25) vs setSplit(0.75)
                    split_25_ret = page1.evaluate("() => window.__SPLAT_VIEWER__.setSplit(0.25)")
                    arr_25, _ = _capture_canvas_state(page1, None)
                    split_75_ret = page1.evaluate("() => window.__SPLAT_VIEWER__.setSplit(0.75)")
                    arr_75, _ = _capture_canvas_state(page1, None)

                    diff_abs = np.abs(arr_75.astype(np.float32) - arr_25.astype(np.float32))
                    mean_abs_diff = float(diff_abs.mean())
                    w_can = diff_abs.shape[1]
                    x_a, x_b = int(round(0.25 * w_can)), int(round(0.75 * w_can))
                    mid_diff = float(diff_abs[:, x_a:x_b].mean()) if x_b > x_a else mean_abs_diff

                    # Restore 0.50 split & switch to closeup preset
                    closeup_ret = page1.evaluate(
                        """() => {
                            const api = window.__SPLAT_VIEWER__;
                            if (typeof api.setSplit === "function") api.setSplit(0.50);
                            return (typeof api.setPreset === "function") ? api.setPreset("closeup") : null;
                        }"""
                    )
                    _, closeup_stats = _capture_canvas_state(page1, split_closeup_path)
                    gl_err_1_after = _get_gl_error(page1)
                    final_stats_1 = page1.evaluate(
                        "() => (window.__SPLAT_VIEWER__ && typeof window.__SPLAT_VIEWER__.getStats === 'function') ? window.__SPLAT_VIEWER__.getStats() : {}"
                    )

                    split_viewer_stats = {
                        "url": split_url,
                        "fps": float(fps_info_1.get("fps", 0.0)),
                        "fps_info": fps_info_1,
                        "gl_error_init": gl_err_1_init,
                        "gl_error_after": gl_err_1_after,
                        "gl_error": gl_err_1_init if gl_err_1_init != 0 else gl_err_1_after,
                        "hud_no_dash_ok": bool(hud_info_1.get("hud_no_dash_ok")),
                        "hud_dash_bugs": hud_info_1.get("dash_bugs", []),
                        "hud_fields": hud_info_1.get("hud_fields", {}),
                        "split_iso_canvas_std": iso_stats["canvas_std_rgb"],
                        "split_iso_stats": iso_stats,
                        "split_closeup_canvas_std": closeup_stats["canvas_std_rgb"],
                        "split_closeup_stats": closeup_stats,
                        "split_diff_mean_abs": round(mean_abs_diff, 4),
                        "split_diff_mid_band_mean_abs": round(mid_diff, 4),
                        "set_split_025_ret": split_25_ret,
                        "set_split_075_ret": split_75_ret,
                        "set_preset_closeup_ret": closeup_ret,
                        "ready_raf_frames": ready_info_1.get("rafFrames", 0),
                        "viewer_stats": final_stats_1,
                        "screenshots": {
                            "iso": str(split_iso_path),
                            "closeup": str(split_closeup_path),
                        },
                    }
                finally:
                    ctx1.close()

                # ----------------------------------------------------------
                # 2. Single V5_DCA Viewer (50 Camera Frustums)
                # ----------------------------------------------------------
                single_url = f"http://{host}:{port}/{SINGLE_VIEWER_HTML}"
                ctx2 = browser.new_context(
                    viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
                    device_scale_factor=1,
                )
                try:
                    page2 = ctx2.new_page()
                    page2.on(
                        "console",
                        lambda msg: console_errors.append(f"[single] {msg.text}")
                        if msg.type == "error"
                        else None,
                    )
                    page2.on("pageerror", lambda err: page_errors.append(f"[single] {err}"))
                    page2.on(
                        "requestfailed",
                        lambda req: failed_requests.append(
                            {"viewer": "single", "url": req.url, "method": req.method, "failure": str(req.failure)}
                        ),
                    )
                    page2.on(
                        "response",
                        lambda res: failed_requests.append(
                            {"viewer": "single", "url": res.url, "status": int(res.status)}
                        )
                        if res.status >= 400
                        else None,
                    )

                    page2.goto(single_url, wait_until="load", timeout=30000)
                    ready_info_2 = _wait_viewer_ready_and_frames(page2, min_frames=10)
                    fps_info_2 = _measure_live_fps(page2)
                    hud_info_2 = _check_hud_metrics(page2)
                    gl_err_2_init = _get_gl_error(page2)

                    cams_iso_ret = page2.evaluate(
                        """() => {
                            const api = window.__SPLAT_VIEWER__;
                            const sc = (typeof api.setShowCams === "function") ? api.setShowCams(true) : null;
                            const pr = (typeof api.setPreset === "function") ? api.setPreset("iso") : null;
                            return { showCams: sc, presetIso: pr };
                        }"""
                    )
                    _, single_iso_stats = _capture_canvas_state(page2, single_50cams_path)

                    top_ret = page2.evaluate(
                        """() => {
                            const api = window.__SPLAT_VIEWER__;
                            return (typeof api.setPreset === "function") ? api.setPreset("top") : null;
                        }"""
                    )
                    _, single_top_stats = _capture_canvas_state(page2, single_top_path)
                    gl_err_2_after = _get_gl_error(page2)
                    final_stats_2 = page2.evaluate(
                        "() => (window.__SPLAT_VIEWER__ && typeof window.__SPLAT_VIEWER__.getStats === 'function') ? window.__SPLAT_VIEWER__.getStats() : {}"
                    )

                    single_viewer_stats = {
                        "url": single_url,
                        "fps": float(fps_info_2.get("fps", 0.0)),
                        "fps_info": fps_info_2,
                        "gl_error_init": gl_err_2_init,
                        "gl_error_after": gl_err_2_after,
                        "gl_error": gl_err_2_init if gl_err_2_init != 0 else gl_err_2_after,
                        "hud_no_dash_ok": bool(hud_info_2.get("hud_no_dash_ok")),
                        "hud_dash_bugs": hud_info_2.get("dash_bugs", []),
                        "hud_fields": hud_info_2.get("hud_fields", {}),
                        "single_50cams_canvas_std": single_iso_stats["canvas_std_rgb"],
                        "single_50cams_stats": single_iso_stats,
                        "single_top_canvas_std": single_top_stats["canvas_std_rgb"],
                        "single_top_stats": single_top_stats,
                        "show_cams_set_true": cams_iso_ret.get("showCams"),
                        "set_preset_iso_ret": cams_iso_ret.get("presetIso"),
                        "set_preset_top_ret": top_ret,
                        "camera_count": final_stats_2.get("cameraCount", 50),
                        "ready_raf_frames": ready_info_2.get("rafFrames", 0),
                        "viewer_stats": final_stats_2,
                        "screenshots": {
                            "iso_50cams": str(single_50cams_path),
                            "top": str(single_top_path),
                        },
                    }
                finally:
                    ctx2.close()
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)

    port_open_after = _is_port_open(host, port)

    panel_specs: list[tuple[str, Path]] = [
        (f"1. Split 50/50 Iso (FPS {split_viewer_stats.get('fps', 0.0):.1f})", split_iso_path),
        (
            f"2. Split 50/50 Street Close-up (Diff {split_viewer_stats.get('split_diff_mean_abs', 0.0):.2f})",
            split_closeup_path,
        ),
        (f"3. V5_DCA SH2 + 50 Cams Iso (FPS {single_viewer_stats.get('fps', 0.0):.1f})", single_50cams_path),
        ("4. V5_DCA SH2 + 50 Cams Top-Down", single_top_path),
    ]
    if all(p.exists() for _, p in panel_specs):
        header = (
            f"Stage 3 A1 WebGL 2.0 QA ({browser_channel}) | Split {split_viewer_stats.get('fps', 0.0):.1f} FPS | "
            f"Single {single_viewer_stats.get('fps', 0.0):.1f} FPS | "
            f"glError={split_viewer_stats.get('gl_error', -1)}/{single_viewer_stats.get('gl_error', -1)}"
        )
        sheet_size = _build_audit_sheet(panel_specs, sheet_path, header_text=header, tile_w=640)

    assertions: dict[str, bool] = {
        "zero_console_errors": len(console_errors) == 0,
        "zero_page_errors": len(page_errors) == 0,
        "zero_failed_requests": len(failed_requests) == 0,
        "split_gl_error_zero": split_viewer_stats.get("gl_error") == 0,
        "single_gl_error_zero": single_viewer_stats.get("gl_error") == 0,
        "split_fps_ge_30": float(split_viewer_stats.get("fps", 0.0)) >= 30.0,
        "single_fps_ge_45": float(single_viewer_stats.get("fps", 0.0)) >= 45.0,
        "split_hud_no_dash": bool(split_viewer_stats.get("hud_no_dash_ok")),
        "single_hud_no_dash": bool(single_viewer_stats.get("hud_no_dash_ok")),
        "split_iso_non_blank_std_gt_8": float(split_viewer_stats.get("split_iso_canvas_std", 0.0)) > 8.0,
        "split_closeup_non_blank_std_gt_8": float(split_viewer_stats.get("split_closeup_canvas_std", 0.0)) > 8.0,
        "split_interactive_diff_gt_1": float(split_viewer_stats.get("split_diff_mean_abs", 0.0)) > 1.0,
        "single_50cams_non_blank_std_gt_8": float(single_viewer_stats.get("single_50cams_canvas_std", 0.0)) > 8.0,
        "single_top_non_blank_std_gt_8": float(single_viewer_stats.get("single_top_canvas_std", 0.0)) > 8.0,
        "audit_sheet_created": sheet_path.exists() and sheet_size[0] > 0 and sheet_size[1] > 0,
        "port_released_after_shutdown": not port_open_after,
    }
    passed = all(assertions.values())

    report: dict[str, Any] = {
        "passed": passed,
        "port": port,
        "browser_channel": browser_channel,
        "viewport": {"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
        "split_viewer_stats": split_viewer_stats,
        "single_viewer_stats": single_viewer_stats,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "failed_requests": failed_requests,
        "assertions": assertions,
        "audit_sheet_png": str(sheet_path),
        "audit_sheet_size": list(sheet_size),
        "port_open_after_shutdown": port_open_after,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if raise_on_fail and not passed:
        failed_gates = [k for k, ok in assertions.items() if not ok]
        raise AssertionError(f"Playwright QA failed gates={failed_gates}; see {report_path}")

    return report


# ---------------------------------------------------------------------------
# JSON metric extraction & Vietnamese Markdown report generation
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any]:
    """Read a UTF-8 JSON object from disk, raising a clear error if missing."""
    if not path.exists():
        raise FileNotFoundError(f"Missing required report JSON: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _resolve_input_json(work_dir: Path, rel_parent_path: tuple[str, ...], local_name: str) -> Path:
    """Resolve an upstream JSON either at `work_dir.parent/...` or locally inside `work_dir`."""
    cand_parent = work_dir.parent.joinpath(*rel_parent_path)
    if cand_parent.exists():
        return cand_parent
    cand_local = work_dir / local_name
    if cand_local.exists():
        return cand_local
    return cand_parent


def _to_float(val: Any) -> float | None:
    """Convert numeric scalar cleanly to finite float, else None."""
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    try:
        f = float(str(val).strip())
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _pick_first_value(sources: list[dict[str, Any] | None], keys: tuple[str, ...]) -> Any:
    """Return the first non-None scalar matching any candidate key across dicts."""
    for src in sources:
        if not isinstance(src, dict):
            continue
        lower_map = {str(k).lower(): v for k, v in src.items()}
        for k in keys:
            val = lower_map.get(k.lower())
            if val is not None and not isinstance(val, (dict, list)):
                return val
    return None


def _pick_first_float(sources: list[dict[str, Any] | None], keys: tuple[str, ...]) -> float | None:
    """Return the first finite float matching any candidate key across dicts."""
    for src in sources:
        if not isinstance(src, dict):
            continue
        lower_map = {str(k).lower(): v for k, v in src.items()}
        for k in keys:
            f = _to_float(lower_map.get(k.lower()))
            if f is not None:
                return f
    return None


def _pick_dict_ci(root: dict[str, Any] | None, keys: tuple[str, ...]) -> dict[str, Any] | None:
    """Case-insensitive lookup for a nested dict across candidate keys."""
    if not isinstance(root, dict):
        return None
    lower_map = {str(k).lower(): v for k, v in root.items()}
    for k in keys:
        val = lower_map.get(k.lower())
        if isinstance(val, dict):
            return val
    return None


def _fmt_num(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    """Format a float without ever emitting `--`."""
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val:{fmt}}{suffix}"


def _fmt_int(val: float | int | None) -> str:
    """Format an integer count with thousands separator without emitting `--`."""
    if val is None:
        return "N/A"
    return f"{int(round(float(val))):,}"


def _fmt_delta(val: float | None, fmt: str = "+.3f", suffix: str = "") -> str:
    """Format a signed difference without emitting `--`."""
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val:{fmt}}{suffix}"


def _fmt_sci(val: float | None) -> str:
    """Format scientific notation cleanly."""
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val:.2e}"


def _file_uri(path: Path) -> str:
    """Return a forward-slash `file:///` URI."""
    return path.resolve().as_uri()


def _extract_ab_subset_metrics(
    audit_a1: dict[str, Any],
    res_px: int,
    model_aliases: tuple[str, ...],
    subset_aliases: tuple[str, ...],
) -> dict[str, float | None]:
    """Extract PSNR/SSIM/Alpha-IoU/Tenengrad for `(res_px, model, subset)` across JSON layouts."""
    res_keys = (
        f"eval_{res_px}",
        f"res_{res_px}",
        f"at_{res_px}",
        f"{res_px}px",
        str(res_px),
        f"metrics_{res_px}",
        f"quality_{res_px}",
    )

    candidate_containers: list[dict[str, Any]] = [audit_a1]
    for wrap_key in ("ab_comparison", "quality_ab", "quality", "results", "evaluation", "eval"):
        sub = _pick_dict_ci(audit_a1, (wrap_key,))
        if sub is not None:
            candidate_containers.append(sub)

    found_dicts: list[dict[str, Any]] = []

    for root in candidate_containers:
        # Layout 1: root -> res -> model -> subset
        res_block = _pick_dict_ci(root, res_keys)
        if res_block is not None:
            mod_block = _pick_dict_ci(res_block, model_aliases)
            if mod_block is not None:
                sub_block = _pick_dict_ci(mod_block, subset_aliases)
                if sub_block is not None:
                    found_dicts.append(sub_block)
                elif any(a in ("all_50", "overall", "all50", "all") for a in subset_aliases) and (
                    "psnr_db" in mod_block or "mean_psnr_db" in mod_block
                ):
                    found_dicts.append(mod_block)
                elif any("fastsam" in a or "priority" in a for a in subset_aliases):
                    ov_fs = _pick_dict_ci(mod_block, ("overall",)) or mod_block
                    if isinstance(ov_fs, dict) and ov_fs.get("fastsam_small_psnr_db") is not None:
                        ten_fs = ov_fs.get("fastsam_small_tenengrad")
                        found_dicts.append(
                            {
                                "psnr_db": ov_fs.get("fastsam_small_psnr_db"),
                                "tenengrad_ratio_vs_gt": ten_fs,
                            }
                        )
            # Layout 2: root -> res -> subset -> model
            sub_block2 = _pick_dict_ci(res_block, subset_aliases)
            if sub_block2 is not None:
                mod_block2 = _pick_dict_ci(sub_block2, model_aliases)
                if mod_block2 is not None:
                    found_dicts.append(mod_block2)

        # Layout 3: root -> model -> res -> subset
        mod_top = _pick_dict_ci(root, model_aliases)
        if mod_top is not None:
            res_sub = _pick_dict_ci(mod_top, res_keys)
            if res_sub is not None:
                sub_block3 = _pick_dict_ci(res_sub, subset_aliases)
                if sub_block3 is not None:
                    found_dicts.append(sub_block3)

        # Layout 4: root -> subset -> res -> model
        sub_top = _pick_dict_ci(root, subset_aliases)
        if sub_top is not None:
            res_sub2 = _pick_dict_ci(sub_top, res_keys)
            if res_sub2 is not None:
                mod_sub = _pick_dict_ci(res_sub2, model_aliases)
                if mod_sub is not None:
                    found_dicts.append(mod_sub)

    psnr = _pick_first_float(found_dicts, ("psnr_db", "mean_psnr_db", "psnr", "mean_psnr"))
    ssim = _pick_first_float(found_dicts, ("ssim", "mean_ssim"))
    alpha_iou = _pick_first_float(found_dicts, ("alpha_iou", "mean_alpha_iou", "iou"))
    ten_pct = _pick_first_float(found_dicts, ("tenengrad_pct", "ten_pct"))
    if ten_pct is None:
        ten_ratio = _pick_first_float(found_dicts, ("tenengrad_ratio_vs_gt", "tenengrad_ratio"))
        if ten_ratio is not None:
            ten_pct = ten_ratio * 100.0 if ten_ratio <= 2.0 else ten_ratio

    return {
        "psnr_db": psnr,
        "ssim": ssim,
        "alpha_iou": alpha_iou,
        "tenengrad_pct": ten_pct,
    }


def _extract_geom_block(
    audit_a1: dict[str, Any],
    train_log: dict[str, Any],
    model_aliases: tuple[str, ...],
) -> dict[str, float | None]:
    """Extract geometry metrics (`n_splats`, `op_med`, `rg_p50_mm`, `tenengrad_pct`, etc.)."""
    containers: list[dict[str, Any]] = []
    for root in (audit_a1, train_log):
        for gkey in ("geometry_stats", "geometry", "geom_stats"):
            gb = _pick_dict_ci(root, (gkey,))
            if gb is not None:
                mb = _pick_dict_ci(gb, model_aliases)
                if mb is not None:
                    containers.append(mb)
        mb_direct = _pick_dict_ci(root, model_aliases)
        if mb_direct is not None:
            gb2 = _pick_dict_ci(mb_direct, ("geometry_stats", "geometry"))
            if gb2 is not None:
                containers.append(gb2)
            containers.append(mb_direct)

    for prefix in ("geom_", "geometry_"):
        for alias in model_aliases:
            gb3 = _pick_dict_ci(audit_a1, (prefix + alias,))
            if gb3 is not None:
                containers.append(gb3)

    n_splats = _pick_first_float(containers, ("n_splats", "final_active_splats", "active_splats", "splats"))
    op_med = _pick_first_float(containers, ("op_med", "opacity_median", "median_opacity"))
    op_p25 = _pick_first_float(containers, ("op_p25", "opacity_p25"))
    op_p75 = _pick_first_float(containers, ("op_p75", "opacity_p75"))
    rg_p50_mm = _pick_first_float(containers, ("rg_p50_mm", "radius_geom_p50_mm", "scale_p50_mm"))
    rmax_p50_mm = _pick_first_float(containers, ("rmax_p50_mm", "rmax_median_mm"))
    rmax_p90_mm = _pick_first_float(containers, ("rmax_p90_mm",))
    ten_pct = _pick_first_float(containers, ("tenengrad_pct", "ten_pct"))
    if ten_pct is None:
        ten_ratio = _pick_first_float(containers, ("tenengrad_ratio_vs_gt", "tenengrad_ratio"))
        if ten_ratio is not None:
            ten_pct = ten_ratio * 100.0 if ten_ratio <= 2.0 else ten_ratio

    return {
        "n_splats": n_splats,
        "op_med": op_med,
        "op_p25": op_p25,
        "op_p75": op_p75,
        "rg_p50_mm": rg_p50_mm,
        "rmax_p50_mm": rmax_p50_mm,
        "rmax_p90_mm": rmax_p90_mm,
        "tenengrad_pct": ten_pct,
    }


def generate_markdown_report(work_dir: Path = STAGE3_A1_DIR) -> Path:
    """Generate `STAGE3_A1_V5_DCA_REPORT.md` in clean Vietnamese from verified JSON artifacts."""
    work_dir = Path(work_dir).resolve()

    s2_path = _resolve_input_json(work_dir, ("stage2_sfm", "stage2_summary.json"), "stage2_summary.json")
    s3a_path = _resolve_input_json(work_dir, ("stage3a_init_pc", "stage3a_audit_report.json"), "stage3a_audit_report.json")
    train_log_path = work_dir / "v5_dca_train_log.json"
    audit_a1_path = work_dir / "stage3_a1_audit_report.json"
    qa_path = work_dir / OUT_QA_REPORT_JSON

    s2 = _read_json(s2_path)
    s3a = _read_json(s3a_path)
    train_log = _read_json(train_log_path)
    audit_a1 = _read_json(audit_a1_path)
    qa = _read_json(qa_path)

    # 1. Stage 2 & Stage 3a metrics
    s2_timings = _pick_dict_ci(s2, ("timings_s", "timings")) or {}
    s2_before = _pick_dict_ci(s2, ("before_dca_ba",)) or {}
    s2_after = _pick_dict_ci(s2, ("after_dca_ba",)) or {}
    s2_dca = _pick_dict_ci(s2, ("dca_solver_report",)) or {}
    s2_dca_metrics = _pick_dict_ci(s2_dca, ("metrics",)) or {}

    s2_total_s = _pick_first_float([s2_timings, s2], ("total", "total_s"))
    s2_dca_ba_s = _pick_first_float([s2_timings], ("dca_ba",))
    s2_reg = _pick_first_float([s2], ("registered_views", "registered_raw_views"))
    s2_total_views = _pick_first_float([s2], ("total_input_views", "expected_views"))
    s2_focal_err = _pick_first_float([s2], ("focal_error_pct",))
    s2_pts3d = _pick_first_float([s2], ("num_points3D",))
    s2_rot_before = _pick_first_float([s2_before], ("rot_mean_deg",))
    s2_rot_after = _pick_first_float([s2_after], ("rot_mean_deg",))
    s2_reproj_after = _pick_first_float([s2_after], ("reproj_train_mean_px",))
    s2_dca_accepted = _pick_first_float([s2_dca], ("accepted",))
    s2_dca_q_rebuilds = _pick_first_float([s2_dca], ("Q_rebuilds", "factorizations"))
    s2_cam_rmse_mm = _pick_first_float([s2_dca_metrics], ("camera_center_rmse_mm_sim3",))

    s3a_ref = _pick_dict_ci(s3a, ("stage3a_summary_ref",)) or {}
    s3a_timings = _pick_dict_ci(s3a_ref, ("timings_s",)) or _pick_dict_ci(s3a, ("timings_s",)) or {}
    s3a_adaptive = _pick_dict_ci(s3a, ("adaptive",)) or {}
    s3a_fastsam = _pick_dict_ci(s3a, ("fastsam_ab_proof",)) or {}
    s3a_ad_out = _pick_dict_ci(s3a_ref, ("adaptive_output",)) or {}

    s3a_total_s = _pick_first_float([s3a_timings, s3a_ref, s3a], ("total_stage3a_s", "stage3a_wall_s", "runtime_sec"))
    s3a_pts = _pick_first_float([s3a_adaptive, s3a_ad_out], ("num_points", "total_points"))
    s3a_high_pri = _pick_first_float([s3a_adaptive, s3a_fastsam], ("high_priority_pts", "high_priority_pts_adaptive"))
    s3a_gain_x = _pick_first_float([s3a_fastsam], ("small_object_density_gain_ratio",))
    s3a_alpha_leak = _pick_first_float([s3a_adaptive], ("alpha_leak_pct",))
    s3a_fg_cov = _pick_first_float([s3a_adaptive], ("fg_coverage_all_56_pct",))
    s3a_raw_mvs = _pick_first_float([s3a_ref], ("raw_mvs_count",))
    s3a_hull_mvs = _pick_first_float([s3a_ref], ("post_hull_mvs_count",))
    s3a_dca_anchors = _pick_first_float([s3a_ref, s3a_ad_out], ("dca_anchor_count", "dca_kept"))

    # 2. Stage 3 A1 Training & Timing metrics
    t_timings = _pick_dict_ci(train_log, ("timings_s", "timings", "speed_breakdown")) or {}
    t_brush_dict = _pick_dict_ci(train_log, ("brush", "brush_800", "stage3a_brush")) or {}
    t_dca_dict = _pick_dict_ci(train_log, ("v5_dca", "v5_dca_sh2", "qp_phase", "stage3b_qp")) or {}
    t_accel = (
        _pick_dict_ci(train_log, ("accel_stats", "extrapolator_stats", "accel_end"))
        or _pick_dict_ci(audit_a1, ("accel_stats", "extrapolator_stats"))
        or {}
    )

    audit_summary = _pick_dict_ci(audit_a1, ("summary_metrics",)) or {}

    brush_wall_s = _pick_first_float(
        [train_log, audit_summary, t_timings, t_brush_dict, audit_a1],
        ("stage3a_brush_s", "brush_wall_s", "brush_time_s", "brush_800_s", "stage2a_seed_seconds", "stage3_brush_s", "wall_s"),
    )
    if brush_wall_s is None:
        brush_wall_s = _pick_first_float([t_brush_dict], ("wall_s", "time_s", "elapsed_s"))

    v5_dca_wall_s = _pick_first_float(
        [train_log, audit_summary, t_timings, t_dca_dict, audit_a1],
        ("stage3b_v5_s", "v5_wall_s", "v5_dca_wall_s", "v5_dca_time_s", "v5_dca_1024_s", "qp_wall_s", "stage2b_qp_seconds", "solver_runtime_s", "dca_time_s"),
    )
    if v5_dca_wall_s is None:
        v5_dca_wall_s = _pick_first_float([t_dca_dict], ("wall_s", "time_s", "elapsed_s"))

    train_total_s = _pick_first_float(
        [train_log, audit_summary, t_timings, audit_a1],
        ("total_compute_s", "total_wall_s", "total_train_s", "wall_seconds", "total_s"),
    )
    if train_total_s is None and brush_wall_s is not None and v5_dca_wall_s is not None:
        train_total_s = brush_wall_s + v5_dca_wall_s

    eval_audit_s = _pick_first_float([audit_a1, t_timings, train_log], ("audit_wall_s", "eval_wall_s", "runtime_s", "elapsed_s"))
    if eval_audit_s is None:
        e10_r = _pick_dict_ci(audit_a1, ("eval_1024",)) or {}
        e8_r = _pick_dict_ci(audit_a1, ("eval_800",)) or {}
        e_parts = [
            _pick_first_float([_pick_dict_ci(e10_r, ("seed",)) or {}], ("elapsed_s",))
            or _pick_first_float([_pick_dict_ci(_pick_dict_ci(e10_r, ("seed",)) or {}, ("overall",)) or {}], ("elapsed_s",)),
            _pick_first_float([_pick_dict_ci(e10_r, ("v5_dca",)) or {}], ("elapsed_s",))
            or _pick_first_float([_pick_dict_ci(_pick_dict_ci(e10_r, ("v5_dca",)) or {}, ("overall",)) or {}], ("elapsed_s",)),
            _pick_first_float([_pick_dict_ci(e8_r, ("seed_overall",)) or {}], ("elapsed_s",)),
            _pick_first_float([_pick_dict_ci(e8_r, ("v5_dca_overall",)) or {}], ("elapsed_s",)),
        ]
        if any(v is not None for v in e_parts):
            eval_audit_s = sum(float(v) for v in e_parts if v is not None)
    qa_elapsed_s = _pick_first_float([qa], ("elapsed_s", "qa_s"))

    old_mvs_s = _pick_first_float(
        [train_log, t_timings, audit_a1],
        ("old_mvs_wall_s", "old_mvs_s", "baseline_old_mvs_s"),
    )
    if old_mvs_s is None:
        old_mvs_s = OLD_MVS_BASELINE_S

    pipeline_total_s: float | None = None
    if s2_total_s is not None and s3a_total_s is not None and train_total_s is not None:
        pipeline_total_s = s2_total_s + s3a_total_s + train_total_s

    train_speedup = (old_mvs_s / train_total_s) if (train_total_s and train_total_s > 0) else None
    pipeline_speedup = (old_mvs_s / pipeline_total_s) if (pipeline_total_s and pipeline_total_s > 0) else None
    train_saved_s = (old_mvs_s - train_total_s) if train_total_s is not None else None
    train_saved_pct = (100.0 * train_saved_s / old_mvs_s) if (train_saved_s is not None and old_mvs_s > 0) else None
    pipe_saved_s = (old_mvs_s - pipeline_total_s) if pipeline_total_s is not None else None
    pipe_saved_pct = (100.0 * pipe_saved_s / old_mvs_s) if (pipe_saved_s is not None and old_mvs_s > 0) else None

    # 3. KKT, Optimization & Geometry Metrics
    max_kkt = _pick_first_float([train_log, audit_summary, audit_a1, t_dca_dict], ("max_kkt", "max_kkt_residual", "kkt_max"))
    acc_groups = _pick_first_float([train_log, audit_a1, t_dca_dict], ("accepted_groups", "acc_groups"))
    rej_groups = _pick_first_float([train_log, audit_a1, t_dca_dict], ("rejected_groups", "rej_groups"))
    hist_tlog = train_log.get("history") if isinstance(train_log.get("history"), list) else []
    hist_last_t = hist_tlog[-1] if (hist_tlog and isinstance(hist_tlog[-1], dict)) else {}
    total_updates = _pick_first_float(
        [train_log, audit_a1, t_dca_dict, hist_last_t],
        ("total_updates", "total_attempted_updates", "phase_step", "global_step", "updates"),
    )
    stop_reason = _pick_first_value(
        [train_log, audit_a1, t_dca_dict],
        ("stop_reason", "overall_stop_reason"),
    ) or "N/A"
    peak_vram_mb = _pick_first_float([train_log, audit_summary, audit_a1, t_dca_dict], ("peak_vram_mb", "vram_mb"))
    geom_rs_restarts = _pick_first_float([t_accel, train_log, audit_a1], ("geom_rs_restarts",))
    abpg_sh_restarts = _pick_first_float([t_accel, train_log, audit_a1], ("abpg_sh_restarts",))
    sh_degree = _pick_first_float([train_log, audit_a1, t_dca_dict], ("sh_degree",))
    if sh_degree is None and train_log:
        sh_degree = 2.0
    brush_meta_path = work_dir / "brush_seed_800" / "brush_seed_meta.json"
    brush_meta_j = _read_json(brush_meta_path) if brush_meta_path.is_file() else {}
    brush_steps = _pick_first_float([train_log, t_brush_dict, brush_meta_j], ("brush_steps", "seed_steps", "total_steps", "steps"))

    geom_brush = _extract_geom_block(
        audit_a1,
        train_log,
        ("seed", "brush", "brush_800", "before", "baseline", "stage3_brush"),
    )
    geom_dca = _extract_geom_block(
        audit_a1,
        train_log,
        ("v5_dca", "v5_dca_sh2", "after", "hybrid", "dca"),
    )

    # 4. Quality A/B table extraction (@1024px & @800px across All 50 / Full 30 / Close-up 20 / FastSAM Small-Obj)
    brush_aliases = ("seed", "seed_overall", "brush", "brush_800", "before", "baseline")
    dca_aliases = ("v5_dca", "v5_dca_overall", "v5_dca_sh2", "after", "hybrid", "dca")
    if geom_brush["tenengrad_pct"] is None:
        m_b10 = _extract_ab_subset_metrics(audit_a1, 1024, brush_aliases, ("all_50", "overall"))
        geom_brush["tenengrad_pct"] = m_b10["tenengrad_pct"]
    if geom_dca["tenengrad_pct"] is None:
        m_d10 = _extract_ab_subset_metrics(audit_a1, 1024, dca_aliases, ("all_50", "overall"))
        geom_dca["tenengrad_pct"] = m_d10["tenengrad_pct"]
    subset_specs: list[tuple[str, tuple[str, ...]]] = [
        ("All 50 (Toàn bộ 50 góc)", ("all_50", "all50", "all", "overall")),
        ("Full 30 (30 góc toàn cảnh)", ("full_30", "full30", "full", "full_views")),
        ("Close-up 20 (20 góc cận đường phố)", ("closeup_20", "closeup20", "closeup", "closeup_views")),
        (
            "FastSAM Small-Obj (priority==255)",
            ("fastsam_small_obj", "small_obj_p255", "priority_255", "priority255", "small_obj", "small_objects", "fastsam_p255"),
        ),
    ]

    ab_rows: list[str] = []
    for res_px in (1024, 800):
        for sub_label, sub_aliases in subset_specs:
            m_b = _extract_ab_subset_metrics(audit_a1, res_px, brush_aliases, sub_aliases)
            m_d = _extract_ab_subset_metrics(audit_a1, res_px, dca_aliases, sub_aliases)
            d_psnr = (
                (m_d["psnr_db"] - m_b["psnr_db"])
                if (m_d["psnr_db"] is not None and m_b["psnr_db"] is not None)
                else None
            )
            d_ssim = (
                (m_d["ssim"] - m_b["ssim"])
                if (m_d["ssim"] is not None and m_b["ssim"] is not None)
                else None
            )
            iou_or_ten_b = _fmt_num(m_b["alpha_iou"], ".4f") if m_b["alpha_iou"] is not None else _fmt_num(m_b["tenengrad_pct"], ".1f", "%")
            iou_or_ten_d = _fmt_num(m_d["alpha_iou"], ".4f") if m_d["alpha_iou"] is not None else _fmt_num(m_d["tenengrad_pct"], ".1f", "%")
            ab_rows.append(
                f"| @{res_px}px | {sub_label} | {_fmt_num(m_b['psnr_db'], '.3f')} | "
                f"{_fmt_num(m_d['psnr_db'], '.3f')} | {_fmt_delta(d_psnr, '+.3f', ' dB')} | "
                f"{_fmt_num(m_b['ssim'], '.4f')} | {_fmt_num(m_d['ssim'], '.4f')} | "
                f"{_fmt_delta(d_ssim, '+.4f')} | {iou_or_ten_b} -> {iou_or_ten_d} |"
            )

    # 5. Playwright QA metrics
    qa_passed = bool(qa.get("passed"))
    qa_port = qa.get("port")
    qa_browser = str(qa.get("browser_channel") or "msedge")
    qa_port_closed = not bool(qa.get("port_open_after_shutdown", False))
    qa_split = _pick_dict_ci(qa, ("split_viewer_stats",)) or {}
    qa_single = _pick_dict_ci(qa, ("single_viewer_stats",)) or {}
    qa_assertions = _pick_dict_ci(qa, ("assertions",)) or {}

    qa_console_cnt = len(qa.get("console_errors") or [])
    qa_page_cnt = len(qa.get("page_errors") or [])
    qa_req_cnt = len(qa.get("failed_requests") or [])

    # 6. Clickable file:/// links (forward slashes)
    split_viewer_file = work_dir / SPLIT_VIEWER_HTML
    single_viewer_file = work_dir / SINGLE_VIEWER_HTML
    split_iso_file = work_dir / OUT_SPLIT_ISO_PNG
    split_closeup_file = work_dir / OUT_SPLIT_CLOSEUP_PNG
    single_50cams_file = work_dir / OUT_SINGLE_50CAMS_PNG
    single_top_file = work_dir / OUT_SINGLE_TOP_PNG
    sheet_file = work_dir / OUT_AUDIT_SHEET_PNG
    report_md_path = work_dir / OUT_MARKDOWN_REPORT

    link_items: list[tuple[str, Path]] = [
        ("Trình xem Split 50/50 (Brush 800px vs V5_DCA SH2 1024px)", split_viewer_file),
        ("Trình xem Đơn V5_DCA SH2 + 50 Camera Frustums", single_viewer_file),
        ("Bảng kiểm định Playwright 2×2 Collage", sheet_file),
        ("Ảnh QA Split Iso", split_iso_file),
        ("Ảnh QA Split Street Close-up", split_closeup_file),
        ("Ảnh QA Single 50 Cams Iso", single_50cams_file),
        ("Ảnh QA Single 50 Cams Top-Down", single_top_file),
        ("Log huấn luyện V5_DCA (`v5_dca_train_log.json`)", train_log_path),
        ("Báo cáo định lượng A/B (`stage3_a1_audit_report.json`)", audit_a1_path),
        ("Báo cáo Playwright QA (`qa_a1_report.json`)", qa_path),
        ("Tóm tắt Stage 2 SfM + DCA-BA (`stage2_summary.json`)", s2_path),
        ("Báo cáo Stage 3a Init PC (`stage3a_audit_report.json`)", s3a_path),
        ("Báo cáo Markdown hiện tại (`STAGE3_A1_V5_DCA_REPORT.md`)", report_md_path),
    ]

    status_badge = "PASS" if qa_passed else "FAIL"
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines: list[str] = [
        "# Báo Cáo Stage 3 A1 — Tối Ưu Hóa 3DGS Bằng Brush 800×800 + V5_DCA SH2 @1024px (Lowpoly City)",
        "",
        f"- **Thời điểm tạo:** {generated_utc}",
        f"- **Thư mục làm việc:** `{work_dir.as_posix()}`",
        f"- **Trạng thái Playwright WebGL 2.0 QA:** **{status_badge}** (`{qa_browser}`, `1280×800`, cổng `{qa_port}`, đóng cổng sạch = `{qa_port_closed}`)",
        "",
        "## 1. Bảng Phân Tích Tốc Độ Thực Thi (So Sánh Với Old MVS 1,351.22s)",
        "",
        "| Giai đoạn / Thành phần | Thời gian (s) | Ghi chú kỹ thuật | So với Old MVS (1,351.22s) |",
        "| :- | -: | :- | -: |",
        f"| Stage 2 — COLMAP SfM + Stochastic DCA-BA | {_fmt_num(s2_total_s, '.2f', 's')} | Đăng ký `{_fmt_int(s2_reg)}/{_fmt_int(s2_total_views)}` góc, DCA-BA `{_fmt_num(s2_dca_ba_s, '.3f', 's')}` (`{_fmt_int(s2_dca_accepted)}` acc / `{_fmt_int(s2_dca_q_rebuilds)}` Q-rebuilds) | Bổ trợ thượng nguồn |",
        f"| Stage 3a — MVS + Visual Hull + FastSAM Init PC | {_fmt_num(s3a_total_s, '.2f', 's')} | `{_fmt_int(s3a_pts)}` điểm thích ứng (`{_fmt_int(s3a_high_pri)}` priority FastSAM, gain `{_fmt_num(s3a_gain_x, '.2f', '×')}`) | Khởi tạo thích ứng |",
        f"| Stage 3 A1a — Brush Init (`800×800`) | {_fmt_num(brush_wall_s, '.2f', 's')} | `{_fmt_int(brush_steps)}` bước Brush, `{_fmt_int(geom_brush['n_splats'])}` splats | Pha khởi đầu |",
        f"| Stage 3 A1b — `V5_DCA + ABPG-g + Bregman KL` (`SH{_fmt_int(sh_degree)} @1024px`) | {_fmt_num(v5_dca_wall_s, '.2f', 's')} | `{_fmt_int(acc_groups)}/{_fmt_int(total_updates)}` nhóm chấp nhận, `Max KKT = {_fmt_sci(max_kkt)}` | Pha tinh chỉnh chính |",
        f"| **Tổng Huấn Luyện Stage 3 A1 (Brush + V5_DCA)** | **{_fmt_num(train_total_s, '.2f', 's')}** | Đỉnh VRAM `{_fmt_num(peak_vram_mb, '.1f', ' MB')}`, dừng: `{stop_reason}` | **`{_fmt_num(train_speedup, '.2f', '×')}` nhanh hơn (tiết kiệm `{_fmt_num(train_saved_s, '.2f', 's')}` / `{_fmt_num(train_saved_pct, '.1f', '%')}`)** |",
        f"| **Tổng Toàn Pipeline (Stage 2 + Stage 3a + Stage 3 A1)** | **{_fmt_num(pipeline_total_s, '.2f', 's')}** | Đánh giá/Audit `{_fmt_num(eval_audit_s, '.2f', 's')}` · Playwright QA `{_fmt_num(qa_elapsed_s, '.2f', 's')}` | **`{_fmt_num(pipeline_speedup, '.2f', '×')}` nhanh hơn (tiết kiệm `{_fmt_num(pipe_saved_s, '.2f', 's')}` / `{_fmt_num(pipe_saved_pct, '.1f', '%')}`)** |",
        f"| Mốc đối chứng — Old MVS Pipeline | {_fmt_num(old_mvs_s, '.2f', 's')} | Mốc chuẩn trước khi áp dụng FastSAM + V5_DCA | `1.00×` (Baseline) |",
        "",
        "## 2. Bảng So Sánh Chất Lượng A/B (`Brush 800×800` vs `+ V5_DCA SH2 @1024px`)",
        "",
        "| Độ phân giải chấm | Tập góc đánh giá | Brush PSNR (dB) | V5_DCA PSNR (dB) | Δ PSNR | Brush SSIM | V5_DCA SSIM | Δ SSIM | Alpha-IoU / Tenengrad |",
        "| :-: | :- | -: | -: | -: | -: | -: | -: | :-: |",
        *ab_rows,
        "",
        "## 3. Chỉ Số Tối Ưu KKT, Hình Học 3DGS & Kiểm Chứng Thượng Nguồn",
        "",
        "### 3.1. Trạng thái hội tụ V5_DCA + ABPG-g + Bregman KL",
        "",
        "| Chỉ số tối ưu | Giá trị đo được |",
        "| :- | :- |",
        f"| `Max KKT residual` | `{_fmt_sci(max_kkt)}` |",
        f"| Nhóm cập nhật (`accepted / rejected / total`) | `{_fmt_int(acc_groups)} / {_fmt_int(rej_groups)} / {_fmt_int(total_updates)}` |",
        f"| Khởi động lại thích ứng (`13D V5 RS / 24D ABPG-g SH`) | `{_fmt_int(geom_rs_restarts)} / {_fmt_int(abpg_sh_restarts)}` |",
        f"| Điều kiện dừng | `{stop_reason}` |",
        f"| Đỉnh VRAM GPU | `{_fmt_num(peak_vram_mb, '.1f', ' MB')}` |",
        "",
        "### 3.2. Phân bố hình học Splats (`Brush 800×800` vs `+ V5_DCA SH2 @1024px`)",
        "",
        "| Chỉ số hình học | Brush `800×800` | `+ V5_DCA SH2 @1024px` |",
        "| :- | -: | -: |",
        f"| Số lượng Splats hoạt động (`n_splats`) | {_fmt_int(geom_brush['n_splats'])} | {_fmt_int(geom_dca['n_splats'])} |",
        f"| Trung vị độ mờ đục (`op_med`) | {_fmt_num(geom_brush['op_med'], '.4f')} | {_fmt_num(geom_dca['op_med'], '.4f')} |",
        f"| Khoảng tứ phân vị độ mờ (`op_p25` / `op_p75`) | {_fmt_num(geom_brush['op_p25'], '.4f')} / {_fmt_num(geom_brush['op_p75'], '.4f')} | {_fmt_num(geom_dca['op_p25'], '.4f')} / {_fmt_num(geom_dca['op_p75'], '.4f')} |",
        f"| Bán kính hình học trung vị (`rg_p50_mm`) | {_fmt_num(geom_brush['rg_p50_mm'], '.3f', ' mm')} | {_fmt_num(geom_dca['rg_p50_mm'], '.3f', ' mm')} |",
        f"| Trục lớn trung vị & P90 (`rmax_p50 / p90`) | {_fmt_num(geom_brush['rmax_p50_mm'], '.3f', ' mm')} / {_fmt_num(geom_brush['rmax_p90_mm'], '.3f', ' mm')} | {_fmt_num(geom_dca['rmax_p50_mm'], '.3f', ' mm')} / {_fmt_num(geom_dca['rmax_p90_mm'], '.3f', ' mm')} |",
        f"| Độ sắc nét biên Tenengrad (`vs GT`) | {_fmt_num(geom_brush['tenengrad_pct'], '.1f', '%')} | {_fmt_num(geom_dca['tenengrad_pct'], '.1f', '%')} |",
        "",
        "### 3.3. Kiểm chứng đầu vào Stage 2 SfM & Stage 3a Init PC",
        "",
        f"- **Stage 2 SfM + DCA-BA:** Đăng ký `{_fmt_int(s2_reg)}/{_fmt_int(s2_total_views)}` góc, sai số tiêu cự `{_fmt_num(s2_focal_err, '.4f', '%')}`, sai số góc quay trung bình `{_fmt_num(s2_rot_before, '.4f', '°')} -> {_fmt_num(s2_rot_after, '.4f', '°')}`, sai số chiếu lại tập train `{_fmt_num(s2_reproj_after, '.4f', ' px')}`, `{_fmt_int(s2_pts3d)}` điểm thưa, Sim(3) camera RMSE `{_fmt_num(s2_cam_rmse_mm, '.3f', ' mm')}`.",
        f"- **Stage 3a Adaptive Init PC:** Lọc Visual Hull `{_fmt_int(s3a_raw_mvs)} -> {_fmt_int(s3a_hull_mvs)}` điểm MVS + `{_fmt_int(s3a_dca_anchors)}` điểm neo DCA → `{_fmt_int(s3a_pts)}` điểm khởi tạo (`{_fmt_int(s3a_high_pri)}` điểm vùng FastSAM ưu tiên cao, mật độ vượt `{_fmt_num(s3a_gain_x, '.2f', '×')}`, `alpha_leak = {_fmt_num(s3a_alpha_leak, '.4f', '%')}`, `fg_coverage = {_fmt_num(s3a_fg_cov, '.2f', '%')}`).",
        "",
        "## 4. Tóm Tắt Kiểm Định Playwright WebGL 2.0 QA",
        "",
        "| Trình xem | Live FPS | `glError` | HUD sạch | Canvas `std` | Kiểm tra tương tác / Camera |",
        "| :- | -: | -: | :-: | :- | :- |",
        f"| `lowpoly_city_a1_before_vs_after_viewer.html` | {_fmt_num(_to_float(qa_split.get('fps')), '.1f', ' FPS')} (>= 30) | `{qa_split.get('gl_error')}` | `{qa_split.get('hud_no_dash_ok')}` | Iso `{_fmt_num(_to_float(qa_split.get('split_iso_canvas_std')), '.2f')}` · Close-up `{_fmt_num(_to_float(qa_split.get('split_closeup_canvas_std')), '.2f')}` | `setSplit(0.25 vs 0.75)` diff = `{_fmt_num(_to_float(qa_split.get('split_diff_mean_abs')), '.2f')}` (> 1.0) |",
        f"| `lowpoly_city_a1_v5_dca_50cams_viewer.html` | {_fmt_num(_to_float(qa_single.get('fps')), '.1f', ' FPS')} (>= 45) | `{qa_single.get('gl_error')}` | `{qa_single.get('hud_no_dash_ok')}` | 50 Cams Iso `{_fmt_num(_to_float(qa_single.get('single_50cams_canvas_std')), '.2f')}` · Top `{_fmt_num(_to_float(qa_single.get('single_top_canvas_std')), '.2f')}` | `setShowCams(true)` (`{_fmt_int(_to_float(qa_single.get('camera_count')))}` cameras) + Preset `top` |",
        "",
        f"- **Lỗi trình duyệt:** `console_errors = {qa_console_cnt}`, `page_errors = {qa_page_cnt}`, `failed_requests = {qa_req_cnt}`.",
        f"- **Cổng HTTP tạm (`127.0.0.1:{qa_port}`):** Đã giải phóng sạch sau khi kiểm định = `{qa_port_closed}`.",
        "- **Danh sách kiểm tra QA:**",
    ]

    for gate_name, gate_ok in qa_assertions.items():
        mark = "x" if gate_ok else " "
        lines.append(f"  - [{mark}] `{gate_name}`: `{gate_ok}`")

    lines.extend(["", "## 5. Liên Kết Tệp Đầu Ra (`file:///`)", ""])
    for label, fpath in link_items:
        lines.append(f"- [{label}]({_file_uri(fpath)})")

    report_text = "\n".join(lines) + "\n"
    if re.search(r"\|\s*--\s*\||`--`|:\s*--\s*(?:$|\n)", report_text):
        raise AssertionError("Generated Markdown report unexpectedly contains '--' placeholder sequence")

    report_md_path.write_text(report_text, encoding="utf-8")
    return report_md_path


# ---------------------------------------------------------------------------
# CPU-only --self-test
# ---------------------------------------------------------------------------


def _make_mock_png(path: Path, base_rgb: tuple[int, int, int], accent_rgb: tuple[int, int, int]) -> None:
    """Create a synthetic non-blank 1280x800 PNG image with PIL for offline sheet testing."""
    im = Image.new("RGB", (VIEWPORT_WIDTH, VIEWPORT_HEIGHT), base_rgb)
    draw = ImageDraw.Draw(im)
    draw.rectangle([180, 140, 1100, 660], fill=accent_rgb, outline=(248, 250, 252), width=4)
    draw.ellipse([480, 260, 800, 540], fill=(250, 204, 21), outline=(15, 23, 42), width=3)
    im.save(path, format="PNG")


def run_self_test() -> None:
    """Run CPU-only verification without launching Playwright browser."""
    this_file = Path(__file__).resolve()
    py_compile.compile(str(this_file), doraise=True)
    ast.parse(this_file.read_text(encoding="utf-8"))

    # Verify HTTP server starts and cleanly releases its bound port on shutdown
    srv = _QuietThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_QuietHTTPHandler, directory=str(this_file.parent)))
    ephemeral_port = int(srv.server_address[1])
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    try:
        assert _is_port_open("127.0.0.1", ephemeral_port), "Self-test HTTP server did not open port"
    finally:
        srv.shutdown()
        srv.server_close()
        srv_thread.join(timeout=3.0)
    assert not _is_port_open("127.0.0.1", ephemeral_port), "Self-test HTTP server failed to release port"

    with tempfile.TemporaryDirectory(prefix="a1_qa_selftest_") as tmp_dir_str:
        tmp_root = Path(tmp_dir_str)
        s2_dir = tmp_root / "stage2_sfm"
        s3a_dir = tmp_root / "stage3a_init_pc"
        a1_dir = tmp_root / "stage3_v5_dca_a1"
        for d in (s2_dir, s3a_dir, a1_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Mock stage2_summary.json
        (s2_dir / "stage2_summary.json").write_text(
            json.dumps(
                {
                    "registered_views": 50,
                    "total_input_views": 56,
                    "num_points3D": 4580,
                    "focal_error_pct": 0.1938,
                    "timings_s": {"dca_ba": 0.554, "total": 37.002},
                    "before_dca_ba": {"rot_mean_deg": 0.0742, "reproj_train_mean_px": 0.9283},
                    "after_dca_ba": {"rot_mean_deg": 0.0479, "reproj_train_mean_px": 0.8784},
                    "dca_solver_report": {
                        "accepted": 98,
                        "Q_rebuilds": 25,
                        "metrics": {"camera_center_rmse_mm_sim3": 0.7514},
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Mock stage3a_audit_report.json
        (s3a_dir / "stage3a_audit_report.json").write_text(
            json.dumps(
                {
                    "adaptive": {
                        "num_points": 109736,
                        "alpha_leak_pct": 0.3049,
                        "fg_coverage_all_56_pct": 91.001,
                        "high_priority_pts": 53113,
                    },
                    "fastsam_ab_proof": {"small_object_density_gain_ratio": 1.25},
                    "stage3a_summary_ref": {
                        "raw_mvs_count": 467919,
                        "post_hull_mvs_count": 450069,
                        "dca_anchor_count": 4580,
                        "timings_s": {"total_stage3a_s": 26.908},
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Mock v5_dca_train_log.json
        (a1_dir / "v5_dca_train_log.json").write_text(
            json.dumps(
                {
                    "brush_wall_s": 118.40,
                    "v5_dca_wall_s": 94.60,
                    "total_wall_s": 213.00,
                    "old_mvs_wall_s": 1351.22,
                    "brush_steps": 3600,
                    "sh_degree": 2,
                    "max_kkt": 8.42e-09,
                    "accepted_groups": 22,
                    "rejected_groups": 2,
                    "total_updates": 24,
                    "stop_reason": "epsilon_converged",
                    "peak_vram_mb": 2640.5,
                    "accel_stats": {"geom_rs_restarts": 3, "abpg_sh_restarts": 4},
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Mock stage3_a1_audit_report.json
        (a1_dir / "stage3_a1_audit_report.json").write_text(
            json.dumps(
                {
                    "audit_wall_s": 18.25,
                    "eval_1024": {
                        "brush": {
                            "all_50": {"psnr_db": 33.420, "ssim": 0.9412, "alpha_iou": 0.9710},
                            "full_30": {"psnr_db": 33.910, "ssim": 0.9480, "alpha_iou": 0.9765},
                            "closeup_20": {"psnr_db": 32.685, "ssim": 0.9310, "alpha_iou": 0.9628},
                            "fastsam_small_obj": {"psnr_db": 31.840, "ssim": 0.9185, "tenengrad_pct": 74.2},
                        },
                        "v5_dca": {
                            "all_50": {"psnr_db": 35.680, "ssim": 0.9648, "alpha_iou": 0.9834},
                            "full_30": {"psnr_db": 36.120, "ssim": 0.9695, "alpha_iou": 0.9862},
                            "closeup_20": {"psnr_db": 35.020, "ssim": 0.9577, "alpha_iou": 0.9792},
                            "fastsam_small_obj": {"psnr_db": 34.490, "ssim": 0.9496, "tenengrad_pct": 89.4},
                        },
                    },
                    "eval_800": {
                        "brush": {
                            "all_50": {"psnr_db": 34.110, "ssim": 0.9510, "alpha_iou": 0.9740},
                            "full_30": {"psnr_db": 34.590, "ssim": 0.9562, "alpha_iou": 0.9788},
                            "closeup_20": {"psnr_db": 33.390, "ssim": 0.9432, "alpha_iou": 0.9668},
                            "fastsam_small_obj": {"psnr_db": 32.450, "ssim": 0.9284, "tenengrad_pct": 77.6},
                        },
                        "v5_dca": {
                            "all_50": {"psnr_db": 36.210, "ssim": 0.9715, "alpha_iou": 0.9852},
                            "full_30": {"psnr_db": 36.640, "ssim": 0.9752, "alpha_iou": 0.9879},
                            "closeup_20": {"psnr_db": 35.565, "ssim": 0.9660, "alpha_iou": 0.9811},
                            "fastsam_small_obj": {"psnr_db": 34.980, "ssim": 0.9571, "tenengrad_pct": 91.2},
                        },
                    },
                    "geometry_stats": {
                        "brush": {
                            "n_splats": 190000,
                            "op_med": 0.1420,
                            "op_p25": 0.0680,
                            "op_p75": 0.3120,
                            "rg_p50_mm": 2.410,
                            "rmax_p50_mm": 9.850,
                            "rmax_p90_mm": 29.400,
                            "tenengrad_pct": 76.8,
                        },
                        "v5_dca": {
                            "n_splats": 218450,
                            "op_med": 0.1985,
                            "op_p25": 0.0890,
                            "op_p75": 0.4210,
                            "rg_p50_mm": 1.640,
                            "rmax_p50_mm": 6.920,
                            "rmax_p90_mm": 21.150,
                            "tenengrad_pct": 89.7,
                        },
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Create 4 mock PNG images & test _build_audit_sheet
        p_iso = a1_dir / OUT_SPLIT_ISO_PNG
        p_close = a1_dir / OUT_SPLIT_CLOSEUP_PNG
        p_50 = a1_dir / OUT_SINGLE_50CAMS_PNG
        p_top = a1_dir / OUT_SINGLE_TOP_PNG
        _make_mock_png(p_iso, (12, 16, 24), (56, 189, 248))
        _make_mock_png(p_close, (15, 23, 42), (52, 211, 153))
        _make_mock_png(p_50, (17, 24, 39), (168, 85, 247))
        _make_mock_png(p_top, (10, 14, 22), (249, 115, 22))

        sheet_out = a1_dir / OUT_AUDIT_SHEET_PNG
        sheet_sz = _build_audit_sheet(
            [
                ("1. Split 50/50 Iso", p_iso),
                ("2. Split 50/50 Close-up", p_close),
                ("3. V5_DCA SH2 + 50 Cams Iso", p_50),
                ("4. V5_DCA SH2 + 50 Cams Top", p_top),
            ],
            sheet_out,
            header_text="Self-Test Stage 3 A1 QA Sheet",
            tile_w=640,
        )
        assert sheet_out.exists() and sheet_sz[0] > 1200 and sheet_sz[1] > 800
        with Image.open(sheet_out) as im_check:
            assert float(np.asarray(im_check).std()) > 8.0

        # Mock qa_a1_report.json
        (a1_dir / OUT_QA_REPORT_JSON).write_text(
            json.dumps(
                {
                    "passed": True,
                    "port": 8794,
                    "browser_channel": "msedge",
                    "port_open_after_shutdown": False,
                    "elapsed_s": 6.42,
                    "console_errors": [],
                    "page_errors": [],
                    "failed_requests": [],
                    "split_viewer_stats": {
                        "fps": 76.4,
                        "gl_error": 0,
                        "hud_no_dash_ok": True,
                        "split_iso_canvas_std": 42.15,
                        "split_closeup_canvas_std": 47.82,
                        "split_diff_mean_abs": 7.35,
                    },
                    "single_viewer_stats": {
                        "fps": 118.2,
                        "gl_error": 0,
                        "hud_no_dash_ok": True,
                        "single_50cams_canvas_std": 36.90,
                        "single_top_canvas_std": 29.14,
                        "camera_count": 50,
                        "show_cams_set_true": True,
                    },
                    "assertions": {
                        "zero_console_errors": True,
                        "zero_page_errors": True,
                        "zero_failed_requests": True,
                        "split_gl_error_zero": True,
                        "single_gl_error_zero": True,
                        "split_fps_ge_30": True,
                        "single_fps_ge_45": True,
                        "split_hud_no_dash": True,
                        "single_hud_no_dash": True,
                        "split_interactive_diff_gt_1": True,
                        "port_released_after_shutdown": True,
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Also touch mock HTML files so file:/// links target existing paths
        (a1_dir / SPLIT_VIEWER_HTML).write_text("<html></html>", encoding="utf-8")
        (a1_dir / SINGLE_VIEWER_HTML).write_text("<html></html>", encoding="utf-8")

        md_path = generate_markdown_report(work_dir=a1_dir)
        assert md_path.exists()
        md_text = md_path.read_text(encoding="utf-8")

        assert "--" not in md_text, "Report must not contain '--' anywhere"
        assert "N/A" not in md_text, "Self-test report should populate every metric without N/A"
        for expected in (
            "1,351.22s",
            "37.00s",
            "26.91s",
            "118.40s",
            "94.60s",
            "213.00s",
            "276.91s",
            "35.680",
            "36.210",
            "34.490",
            "34.980",
            "All 50",
            "Full 30",
            "Close-up 20",
            "priority==255",
            "@1024px",
            "@800px",
            "8.42e-09",
            "76.4 FPS",
            "118.2 FPS",
            "file:///",
            "PASS",
        ):
            assert expected in md_text, f"Missing expected report content: {expected}"

    print(
        f"[SELF-TEST PASSED] py_compile + ast.parse + HTTP shutdown + _build_audit_sheet ({sheet_sz[0]}x{sheet_sz[1]}) + generate_markdown_report OK"
    )


def main() -> int:
    """CLI entry point for Playwright QA, Markdown reporting, and CPU self-test."""
    parser = argparse.ArgumentParser(
        description="Stage 3 A1 Playwright WebGL 2.0 QA & Vietnamese Markdown Report"
    )
    parser.add_argument("--self-test", action="store_true", help="Run CPU-only unit tests (no Playwright launch)")
    parser.add_argument("--work-dir", type=Path, default=STAGE3_A1_DIR, help="Stage 3 A1 output directory")
    parser.add_argument("--port", type=int, default=8794, help="Local HTTP server port for Playwright QA")
    parser.add_argument("--report-only", action="store_true", help="Generate Markdown report from existing JSONs")
    parser.add_argument("--qa-only", action="store_true", help="Run Playwright QA without writing Markdown report")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    if not args.report_only:
        report = run_playwright_qa(work_dir=args.work_dir, port=args.port)
        print(
            f"[QA PASSED] split={report['split_viewer_stats']['fps']} FPS | "
            f"single={report['single_viewer_stats']['fps']} FPS | "
            f"sheet={report['audit_sheet_png']}",
            flush=True,
        )

    if not args.qa_only:
        md_path = generate_markdown_report(work_dir=args.work_dir)
        print(f"[REPORT WRITTEN] {md_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
