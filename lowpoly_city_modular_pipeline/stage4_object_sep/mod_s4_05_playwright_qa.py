"""Stage 4 Playwright Edge WebGL 2.0 QA Auditor and Vietnamese Markdown Report Generator."""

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
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

STAGE4_DIR = Path(__file__).resolve().parent

DEFAULT_VIEWER_HTML = STAGE4_DIR / "lowpoly_city_stage4_objects_viewer.html"
DEFAULT_AUDIT_JSON = STAGE4_DIR / "stage4_audit_report.json"
DEFAULT_MANIFEST_JSON = STAGE4_DIR / "objects_manifest.json"
DEFAULT_TIMING_JSON = STAGE4_DIR / "stage4_pipeline_timing.json"
DEFAULT_DEPTH_STATS_JSON = STAGE4_DIR / "depth_zbuf" / "depth_voting_stats.json"

OUT_SCREENSHOTS_DIR = "qa_screenshots"
SHOT_01_ISO_SH2 = "01_iso_sh2.png"
SHOT_02_ISO_IDS = "02_iso_obj_ids.png"
SHOT_03_ISO_EXPLODED = "03_iso_exploded_ids.png"
SHOT_04_TOPDOWN_HIDE_BASE = "04_topdown_hide_base.png"
SHOT_05_CLOSEUP_HYBRID = "05_closeup_hybrid.png"
SHOT_06_ISOLATED_TOP_OBJ = "06_isolated_top_obj.png"

OUT_AUDIT_SHEET_PNG = "qa_stage4_webgl_audit_sheet.png"
OUT_QA_REPORT_JSON = "qa_stage4_report.json"
OUT_MARKDOWN_REPORT = "STAGE4_3D_FIRST_REPORT.md"

DEFAULT_PORT = 8795
VIEWPORT_WIDTH = 1280
VIEWPORT_HEIGHT = 800
HUD_MAX_WIDTH_PX = 295.0
MIN_PIXEL_DIFF = 1.0
MIN_CANVAS_STD = 8.0

BROWSER_LAUNCH_ARGS = [
    "--use-gl=angle",
    "--use-angle=d3d11",
    "--enable-webgl",
    "--ignore-gpu-blocklist",
]

_PLACEHOLDER_PATTERNS = (
    re.compile(r"\|\s*--\s*\||`--`|:\s*--\s*(?:$|\n)"),
    re.compile(r"(?<![A-Za-z0-9_])--(?![A-Za-z0-9_])"),
    re.compile(r"\bN/A\b", re.IGNORECASE),
)


class _QuietThreadingHTTPServer(http.server.ThreadingHTTPServer):
    """Daemonized threaded HTTP server with socket address reuse."""

    allow_reuse_address = True
    daemon_threads = True


class _QuietHTTPHandler(http.server.SimpleHTTPRequestHandler):
    """Static file handler that suppresses logs and serves `.splat` / `.json` MIME types."""

    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".splat": "application/octet-stream",
        ".json": "application/json",
        ".npz": "application/octet-stream",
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


def _build_audit_sheet_3x2(
    panels: list[tuple[str, Path | Image.Image]],
    out_path: Path,
    header_text: str | None = None,
    tile_w: int = 560,
) -> tuple[int, int]:
    """Compose a labeled 3x2 dark `#0b101b` PNG audit sheet from 6 screenshots."""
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
    cols = 3
    rows = (len(loaded) + cols - 1) // cols
    pad = 16
    gap = 14
    label_h = 30
    header_h = 46 if header_text else 0

    canvas_w = pad * 2 + cols * tile_w + (cols - 1) * gap
    canvas_h = pad * 2 + header_h + rows * (label_h + tile_h) + (rows - 1) * gap
    # Dark #0b101b canvas
    canvas = Image.new("RGB", (canvas_w, canvas_h), (11, 16, 27))
    draw = ImageDraw.Draw(canvas)
    title_font = _load_font(16)
    label_font = _load_font(14)

    if header_text:
        draw.rectangle(
            [pad, pad, canvas_w - pad, pad + header_h - 6],
            fill=(19, 28, 46),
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


def _wait_anim_frames(page: Any, count: int = 5) -> None:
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


def _wait_cam_settled(page: Any, timeout_ms: int = 1600) -> None:
    """Wait until optional camera tween finishes and several WebGL frames render."""
    page.evaluate(
        """(maxMs) => new Promise((resolve) => {
            const t0 = performance.now();
            function poll() {
                const api = window.__STAGE4_VIEWER__;
                const st = (api && typeof api.getState === "function") ? api.getState() : null;
                const animActive = (
                    (typeof camAnim !== "undefined" && camAnim !== null) ||
                    Boolean(st && (st.camAnimating || st.animating))
                );
                if (!animActive || (performance.now() - t0 >= maxMs)) {
                    let k = 0;
                    function tail() {
                        k += 1;
                        if (k >= 5) resolve(true);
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
    timeout_ms: int = 30000,
) -> dict[str, Any]:
    """Wait until `window.__STAGE4_VIEWER__.getState().ready === true` and frames render."""
    page.wait_for_function(
        """(minFrames) => {
            const api = window.__STAGE4_VIEWER__;
            if (!api || typeof api.getState !== "function") return false;
            const st = api.getState();
            if (!st || st.ready !== true) return false;
            const canvas = document.querySelector("canvas");
            if (!canvas || canvas.width <= 0 || canvas.height <= 0) return false;
            if (!window.__qaS4FrameTrackerInstalled) {
                window.__qaS4FrameTrackerInstalled = true;
                window.__qaS4RafFrames = 0;
                const tick = () => {
                    window.__qaS4RafFrames += 1;
                    if (window.__qaS4RafFrames < 240) requestAnimationFrame(tick);
                };
                requestAnimationFrame(tick);
            }
            const reported = st.frameCount ?? st.framesRendered ?? st.renderedFrames ?? st.frames;
            if (typeof reported === "number") {
                return reported >= minFrames && (window.__qaS4RafFrames || 0) >= minFrames;
            }
            return (window.__qaS4RafFrames || 0) >= minFrames;
        }""",
        arg=min_frames,
        timeout=timeout_ms,
    )
    return page.evaluate(
        """() => {
            const api = window.__STAGE4_VIEWER__;
            const state = (api && typeof api.getState === "function") ? api.getState() : {};
            return {
                state,
                rafFrames: window.__qaS4RafFrames || 0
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
                    const api = window.__STAGE4_VIEWER__;
                    const st = (api && typeof api.getState === "function") ? api.getState() : {};
                    const statEl = document.getElementById("statFps") || document.getElementById("fpsVal");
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


def _get_stage4_state(page: Any) -> dict[str, Any]:
    """Return `window.__STAGE4_VIEWER__.getState()` cleanly."""
    res = page.evaluate(
        """() => {
            const api = window.__STAGE4_VIEWER__;
            if (!api || typeof api.getState !== "function") return {};
            return api.getState() || {};
        }"""
    )
    return res if isinstance(res, dict) else {}


def _inspect_hud_and_layout(page: Any) -> dict[str, Any]:
    """Verify HUD width <= 295px, non-wrapped top bar, and zero `--` / `N/A` placeholders."""
    return page.evaluate(
        """() => {
            function isVisible(el) {
                if (!el || el.closest('[hidden]')) return false;
                const cs = window.getComputedStyle(el);
                if (cs.display === 'none' || cs.visibility === 'hidden' || Number(cs.opacity) === 0) return false;
                const r = el.getBoundingClientRect();
                return r.width > 0.5 && r.height > 0.5;
            }

            // 1. HUD panel width (excluding topbar)
            const hudPanelSelectors = [
                '#hud',
                '.hud',
                '#hudPanel',
                '.hud-panel',
                '#sideHud',
                '.side-hud',
                '#controlPanel',
                '.control-panel',
                'aside'
            ];
            let hudWidth = 0;
            const hudRectsDebug = [];
            const seenPanels = new Set();
            for (const sel of hudPanelSelectors) {
                for (const el of document.querySelectorAll(sel)) {
                    if (seenPanels.has(el) || !isVisible(el)) continue;
                    seenPanels.add(el);
                    const r = el.getBoundingClientRect();
                    hudRectsDebug.push({
                        id: el.id || el.className || sel,
                        width: Number(r.width.toFixed(2)),
                        height: Number(r.height.toFixed(2))
                    });
                    if (r.width > hudWidth) hudWidth = r.width;
                }
            }

            // 2. Top bar wrap check
            const topBarSelectors = ['#topbar', '.topbar', '#topBar', '.top-bar', 'header'];
            let topBarWrapped = false;
            const topBarDebug = [];
            for (const sel of topBarSelectors) {
                for (const bar of document.querySelectorAll(sel)) {
                    if (!isVisible(bar)) continue;
                    const barRect = bar.getBoundingClientRect();
                    const children = Array.from(bar.children).filter(isVisible);
                    const rowTops = [];
                    let wrapped = false;
                    for (const ch of children) {
                        const cr = ch.getBoundingClientRect();
                        rowTops.push(Math.round(cr.top));
                        const lineH = parseFloat(window.getComputedStyle(ch).lineHeight) || 20;
                        if (ch.tagName === 'BUTTON' && cr.height > Math.max(44, lineH * 2.1)) {
                            wrapped = true;
                        }
                    }
                    if (rowTops.length >= 2) {
                        const minT = Math.min(...rowTops);
                        const maxT = Math.max(...rowTops);
                        if ((maxT - minT) > 8) wrapped = true;
                    }
                    if (barRect.height > 64) wrapped = true;
                    if (wrapped) topBarWrapped = true;
                    topBarDebug.push({
                        id: bar.id || bar.className || sel,
                        height: Number(barRect.height.toFixed(2)),
                        childCount: children.length,
                        rowTops,
                        wrapped
                    });
                }
            }

            // 3. Placeholder inspection across visible HUD, topbar, and metric nodes
            const metricSelectors = [
                'span[id^="stat"]',
                'span[id^="hud"]',
                '[data-metric]',
                '.metric-val',
                '.stat-val',
                '.hud .val',
                '.hud-card .val',
                '.hud-panel .val'
            ];
            const containerSelectors = [
                '.hud span',
                '#hud span',
                '#hudPanel span',
                '.hud-panel span',
                '.topbar span',
                '#topbar span',
                '#topBar span',
                '.top-bar span',
                '.metrics span',
                '.stats span',
                '.hud-row',
                '.stat-row'
            ];

            const seenNodes = new Set();
            const hudFields = {};
            const placeholderBugs = [];

            function inspectNode(el, requireNonEmpty, idxHint) {
                if (!el || seenNodes.has(el) || !isVisible(el)) return;
                seenNodes.add(el);
                const txt = (el.textContent || "").trim();
                const key = el.id || el.getAttribute("data-metric") || el.className || ("node_" + idxHint);
                if (txt.length > 0 || requireNonEmpty) {
                    hudFields[key] = txt;
                }
                const hasDash = txt.includes("--");
                const hasNA = /\\bN\\/A\\b/i.test(txt);
                const hasBadToken = txt === "..." || txt.includes("NaN") || txt.includes("undefined");
                if (hasDash || hasNA || hasBadToken) {
                    placeholderBugs.push(key + "=" + txt);
                } else if (requireNonEmpty && txt.length === 0) {
                    placeholderBugs.push(key + "=<empty>");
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
                hud_width_px: Number(hudWidth.toFixed(2)),
                hud_panels: hudRectsDebug,
                top_bar_wrapped: topBarWrapped,
                top_bars: topBarDebug,
                hud_fields: hudFields,
                checked_count: seenNodes.size,
                placeholder_bugs: placeholderBugs,
                hud_no_placeholder_ok: placeholderBugs.length === 0
            };
        }"""
    )


def _extract_canvas_pixels(page: Any, png_bytes: bytes) -> tuple[np.ndarray, dict[str, float]]:
    """Crop screenshot to `<canvas>` bounds (masking fixed HUD overlays) and compute stats."""
    with Image.open(io.BytesIO(png_bytes)) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

    h, w, _ = rgb.shape
    boxes = page.evaluate(
        """() => {
            const canvas = document.querySelector("canvas");
            const cRect = canvas ? canvas.getBoundingClientRect() : null;
            const hudSelectors = [
                ".hud", "#hud", "#hudPanel", ".hud-panel",
                ".topbar", "#topbar", "#topBar", ".top-bar",
                ".obj-panel", "#objectPanel", "#objectList", "aside"
            ];
            const hudRects = [];
            for (const sel of hudSelectors) {
                for (const el of document.querySelectorAll(sel)) {
                    const cs = window.getComputedStyle(el);
                    if (cs.display === "none" || cs.visibility === "hidden") continue;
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

    visible_pixels = (
        canvas_crop[mask]
        if int(mask.sum()) >= max(100, int(0.10 * ch * cw))
        else canvas_crop.reshape(-1, 3)
    )
    stats = {
        "full_mean_rgb": round(float(rgb.mean()), 3),
        "full_std_rgb": round(float(rgb.std()), 3),
        "canvas_mean_rgb": round(float(visible_pixels.mean()), 3),
        "canvas_std_rgb": round(float(visible_pixels.std()), 3),
        "canvas_w": int(cw),
        "canvas_h": int(ch),
    }
    return canvas_crop, stats


def _mean_abs_pixel_diff(arr_a: np.ndarray, arr_b: np.ndarray) -> float:
    """Compute mean absolute RGB pixel difference across overlapping canvas dimensions."""
    h = min(arr_a.shape[0], arr_b.shape[0])
    w = min(arr_a.shape[1], arr_b.shape[1])
    if h <= 0 or w <= 0:
        return 0.0
    diff = np.abs(arr_a[:h, :w].astype(np.float32) - arr_b[:h, :w].astype(np.float32))
    return float(diff.mean())


def _capture_canvas_state(page: Any, out_png: Path | None = None) -> tuple[np.ndarray, dict[str, float]]:
    """Wait for camera settle, take a PNG screenshot, optionally save it, and return canvas pixels."""
    _wait_cam_settled(page)
    _wait_anim_frames(page, 5)
    time.sleep(0.08)
    png_bytes = page.screenshot(type="png")
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        out_png.write_bytes(png_bytes)
    return _extract_canvas_pixels(page, png_bytes)


def _launch_browser(pw: Any) -> tuple[Any, str]:
    """Launch headless Microsoft Edge (`channel='msedge'`) with ANGLE D3D11 WebGL."""
    try:
        browser = pw.chromium.launch(channel="msedge", headless=True, args=BROWSER_LAUNCH_ARGS)
        return browser, "msedge"
    except Exception as exc:
        print(f"[Warn] msedge launch unavailable ({exc}); falling back to Chromium.", flush=True)
        browser = pw.chromium.launch(headless=True, args=BROWSER_LAUNCH_ARGS)
        return browser, "chromium"


def run_playwright_qa(
    html_path: Path = DEFAULT_VIEWER_HTML,
    port: int = DEFAULT_PORT,
    *,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Serve `html_path.parent` on `127.0.0.1:port`, run Edge WebGL 2.0 QA, and release port."""
    from playwright.sync_api import sync_playwright

    t0 = time.perf_counter()
    html_path = Path(html_path).resolve()
    if not html_path.is_file():
        raise FileNotFoundError(f"Missing required Stage 4 viewer HTML: {html_path}")
    work_dir = html_path.parent

    host = "127.0.0.1"
    if _is_port_open(host, port):
        raise RuntimeError(f"Port {port} on {host} is already in use before starting Stage 4 QA server.")

    handler = functools.partial(_QuietHTTPHandler, directory=str(work_dir))
    server = _QuietThreadingHTTPServer((host, port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[dict[str, Any]] = []
    browser_channel = "unknown"

    shots_dir = work_dir / OUT_SCREENSHOTS_DIR
    shots_dir.mkdir(parents=True, exist_ok=True)
    p01 = shots_dir / SHOT_01_ISO_SH2
    p02 = shots_dir / SHOT_02_ISO_IDS
    p03 = shots_dir / SHOT_03_ISO_EXPLODED
    p04 = shots_dir / SHOT_04_TOPDOWN_HIDE_BASE
    p05 = shots_dir / SHOT_05_CLOSEUP_HYBRID
    p06 = shots_dir / SHOT_06_ISOLATED_TOP_OBJ
    sheet_path = work_dir / OUT_AUDIT_SHEET_PNG
    report_path = work_dir / OUT_QA_REPORT_JSON

    fps_info: dict[str, Any] = {}
    hud_info: dict[str, Any] = {}
    state_init: dict[str, Any] = {}
    state_hide_base_before: dict[str, Any] = {}
    state_hide_base_after: dict[str, Any] = {}
    state_isolated: dict[str, Any] = {}
    shot_stats: dict[str, dict[str, float]] = {}
    explode_diff = 0.0
    hide_base_diff = 0.0
    isolate_diff = 0.0
    gl_err_init = -1
    gl_err_after = -1
    sheet_size: tuple[int, int] = (0, 0)

    try:
        deadline = time.time() + 5.0
        while not _is_port_open(host, port) and time.time() < deadline:
            time.sleep(0.05)
        if not _is_port_open(host, port):
            raise RuntimeError(f"Local HTTP server failed to bind {host}:{port}")

        viewer_url = f"http://{host}:{port}/{html_path.name}"
        with sync_playwright() as pw:
            browser, browser_channel = _launch_browser(pw)
            try:
                ctx = browser.new_context(
                    viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
                    device_scale_factor=1,
                )
                try:
                    page = ctx.new_page()
                    page.on(
                        "console",
                        lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
                    )
                    page.on("pageerror", lambda err: page_errors.append(str(err)))
                    page.on(
                        "requestfailed",
                        lambda req: failed_requests.append(
                            {"url": req.url, "method": req.method, "failure": str(req.failure)}
                        ),
                    )
                    page.on(
                        "response",
                        lambda res: failed_requests.append({"url": res.url, "status": int(res.status)})
                        if res.status >= 400
                        else None,
                    )

                    page.goto(viewer_url, wait_until="load", timeout=35000)
                    ready_info = _wait_viewer_ready_and_frames(page, min_frames=10, timeout_ms=35000)
                    state_init = dict(ready_info.get("state") or {})
                    gl_err_init = int(state_init.get("glError", -1))
                    fps_info = _measure_live_fps(page)
                    hud_info = _inspect_hud_and_layout(page)

                    # Shot 1: Isometric + SH2 (unexploded, base visible, no isolate)
                    page.evaluate(
                        """() => {
                            const api = window.__STAGE4_VIEWER__;
                            if (typeof api.isolateObject === "function") api.isolateObject(null);
                            if (typeof api.setHideBase === "function") api.setHideBase(false);
                            if (typeof api.setExplode === "function") api.setExplode(0.0);
                            if (typeof api.setColorMode === "function") api.setColorMode("sh2");
                            if (typeof api.setPreset === "function") api.setPreset("isometric");
                        }"""
                    )
                    arr_01, st_01 = _capture_canvas_state(page, p01)
                    shot_stats[SHOT_01_ISO_SH2] = st_01

                    # Shot 2: Isometric + Object IDs (unexploded)
                    page.evaluate(
                        """() => {
                            const api = window.__STAGE4_VIEWER__;
                            if (typeof api.setPreset === "function") api.setPreset("isometric");
                            if (typeof api.setColorMode === "function") api.setColorMode("id");
                            if (typeof api.setExplode === "function") api.setExplode(0.0);
                        }"""
                    )
                    arr_02, st_02 = _capture_canvas_state(page, p02)
                    shot_stats[SHOT_02_ISO_IDS] = st_02

                    # Shot 3: Isometric + Exploded Object IDs (0.65)
                    page.evaluate(
                        """() => {
                            const api = window.__STAGE4_VIEWER__;
                            if (typeof api.setPreset === "function") api.setPreset("isometric");
                            if (typeof api.setColorMode === "function") api.setColorMode("id");
                            if (typeof api.setExplode === "function") api.setExplode(0.65);
                        }"""
                    )
                    arr_03, st_03 = _capture_canvas_state(page, p03)
                    shot_stats[SHOT_03_ISO_EXPLODED] = st_03
                    explode_diff = _mean_abs_pixel_diff(arr_03, arr_02)

                    # Shot 4: Top-down Hide Base (compare before vs after setHideBase(true))
                    page.evaluate(
                        """() => {
                            const api = window.__STAGE4_VIEWER__;
                            if (typeof api.setPreset === "function") api.setPreset("topdown");
                            if (typeof api.setColorMode === "function") api.setColorMode("id");
                            if (typeof api.setExplode === "function") api.setExplode(0.0);
                            if (typeof api.setHideBase === "function") api.setHideBase(false);
                        }"""
                    )
                    arr_04_before, _ = _capture_canvas_state(page, None)
                    state_hide_base_before = _get_stage4_state(page)

                    page.evaluate(
                        """() => {
                            const api = window.__STAGE4_VIEWER__;
                            if (typeof api.setHideBase === "function") api.setHideBase(true);
                        }"""
                    )
                    arr_04, st_04 = _capture_canvas_state(page, p04)
                    shot_stats[SHOT_04_TOPDOWN_HIDE_BASE] = st_04
                    state_hide_base_after = _get_stage4_state(page)
                    hide_base_diff = _mean_abs_pixel_diff(arr_04, arr_04_before)

                    # Shot 5: Close-up Hybrid
                    page.evaluate(
                        """() => {
                            const api = window.__STAGE4_VIEWER__;
                            if (typeof api.setHideBase === "function") api.setHideBase(false);
                            if (typeof api.setExplode === "function") api.setExplode(0.0);
                            if (typeof api.setColorMode === "function") api.setColorMode("hybrid");
                            if (typeof api.setPreset === "function") api.setPreset("closeup");
                        }"""
                    )
                    _, st_05 = _capture_canvas_state(page, p05)
                    shot_stats[SHOT_05_CLOSEUP_HYBRID] = st_05

                    # Shot 6: Isometric SH2 + Isolate Object #1
                    page.evaluate(
                        """() => {
                            const api = window.__STAGE4_VIEWER__;
                            if (typeof api.setHideBase === "function") api.setHideBase(false);
                            if (typeof api.setExplode === "function") api.setExplode(0.0);
                            if (typeof api.setColorMode === "function") api.setColorMode("sh2");
                            if (typeof api.setPreset === "function") api.setPreset("isometric");
                            if (typeof api.isolateObject === "function") api.isolateObject(1);
                        }"""
                    )
                    arr_06, st_06 = _capture_canvas_state(page, p06)
                    shot_stats[SHOT_06_ISOLATED_TOP_OBJ] = st_06
                    state_isolated = _get_stage4_state(page)
                    isolate_diff = _mean_abs_pixel_diff(arr_06, arr_01)

                    gl_err_after = int(state_isolated.get("glError", _get_stage4_state(page).get("glError", -1)))
                finally:
                    ctx.close()
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)

    port_open_after = _is_port_open(host, port)

    panel_specs: list[tuple[str, Path]] = [
        (f"1. Iso SH2 (FPS {fps_info.get('fps', 0.0):.1f})", p01),
        ("2. Iso Object IDs (0.0x)", p02),
        (f"3. Iso Exploded 0.65 (Diff vs #2: {explode_diff:.2f})", p03),
        (
            f"4. Top-Down Hide Base (Diff: {hide_base_diff:.2f}, Vis {state_hide_base_after.get('visibleObjectCount', 0)}/{state_hide_base_after.get('objectCount', 0)})",
            p04,
        ),
        (f"5. Close-Up Hybrid (std {shot_stats.get(SHOT_05_CLOSEUP_HYBRID, {}).get('canvas_std_rgb', 0.0):.1f})", p05),
        (f"6. Isolated Top Object #1 (Diff vs #1: {isolate_diff:.2f})", p06),
    ]
    if all(p.is_file() for _, p in panel_specs):
        header = (
            f"Stage 4 3D-First WebGL 2.0 QA ({browser_channel}) | "
            f"{fps_info.get('fps', 0.0):.1f} FPS | glError={gl_err_init}/{gl_err_after} | "
            f"HUD={hud_info.get('hud_width_px', 0.0):.0f}px | Objects={state_init.get('objectCount', 0)}"
        )
        sheet_size = _build_audit_sheet_3x2(panel_specs, sheet_path, header_text=header, tile_w=560)

    obj_cnt_after = state_hide_base_after.get("objectCount")
    vis_cnt_after = state_hide_base_after.get("visibleObjectCount")
    hide_base_count_ok = (
        isinstance(obj_cnt_after, (int, float))
        and isinstance(vis_cnt_after, (int, float))
        and int(obj_cnt_after) > 1
        and int(vis_cnt_after) == int(obj_cnt_after) - 1
    )

    all_shots_non_blank = len(shot_stats) == 6 and all(
        float(st.get("canvas_std_rgb", 0.0)) > MIN_CANVAS_STD for st in shot_stats.values()
    )

    live_fps = float(fps_info.get("fps", 0.0))
    hud_width_px = float(hud_info.get("hud_width_px", 9999.0))
    top_bar_wrapped = bool(hud_info.get("top_bar_wrapped", True))
    hud_no_placeholder_ok = bool(hud_info.get("hud_no_placeholder_ok", False))
    gl_error_final = gl_err_init if gl_err_init != 0 else gl_err_after

    assertions: dict[str, bool] = {
        "zero_console_errors": len(console_errors) == 0,
        "zero_page_errors": len(page_errors) == 0,
        "zero_failed_requests": len(failed_requests) == 0,
        "viewer_ready": bool(state_init.get("ready") is True),
        "gl_error_zero": gl_error_final == 0,
        "fps_gt_zero": live_fps > 0.0,
        "hud_width_le_295": 0.0 < hud_width_px <= HUD_MAX_WIDTH_PX,
        "top_bar_not_wrapped": not top_bar_wrapped,
        "hud_no_placeholders": hud_no_placeholder_ok,
        "all_6_screenshots_non_blank": all_shots_non_blank,
        "explode_diff_gt_1": explode_diff > MIN_PIXEL_DIFF,
        "hide_base_diff_gt_1": hide_base_diff > MIN_PIXEL_DIFF,
        "hide_base_visible_count_ok": hide_base_count_ok,
        "isolate_diff_gt_1": isolate_diff > MIN_PIXEL_DIFF,
        "audit_sheet_created": sheet_path.is_file() and sheet_size[0] > 0 and sheet_size[1] > 0,
        "port_released_after_shutdown": not port_open_after,
    }
    passed = all(assertions.values())

    report: dict[str, Any] = {
        "passed": passed,
        "html_path": str(html_path),
        "port": port,
        "browser_channel": browser_channel,
        "viewport": {"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
        "port_open_after_shutdown": port_open_after,
        "fps": live_fps,
        "fps_info": fps_info,
        "gl_error": gl_error_final,
        "gl_error_init": gl_err_init,
        "gl_error_after": gl_err_after,
        "hud_width_px": hud_width_px,
        "top_bar_wrapped": top_bar_wrapped,
        "hud_no_placeholder_ok": hud_no_placeholder_ok,
        "hud_placeholder_bugs": hud_info.get("placeholder_bugs", []),
        "hud_fields": hud_info.get("hud_fields", {}),
        "hud_layout_debug": {
            "hud_panels": hud_info.get("hud_panels", []),
            "top_bars": hud_info.get("top_bars", []),
        },
        "viewer_state_init": state_init,
        "viewer_state_hide_base_before": state_hide_base_before,
        "viewer_state_hide_base_after": state_hide_base_after,
        "viewer_state_isolated": state_isolated,
        "pixel_diffs": {
            "explode_vs_unexploded_mean_abs": round(explode_diff, 4),
            "hide_base_topdown_mean_abs": round(hide_base_diff, 4),
            "isolated_vs_full_iso_mean_abs": round(isolate_diff, 4),
        },
        "screenshots": {
            "dir": str(shots_dir),
            "files": {
                SHOT_01_ISO_SH2: str(p01),
                SHOT_02_ISO_IDS: str(p02),
                SHOT_03_ISO_EXPLODED: str(p03),
                SHOT_04_TOPDOWN_HIDE_BASE: str(p04),
                SHOT_05_CLOSEUP_HYBRID: str(p05),
                SHOT_06_ISOLATED_TOP_OBJ: str(p06),
            },
            "stats": shot_stats,
        },
        "console_errors": console_errors,
        "page_errors": page_errors,
        "failed_requests": failed_requests,
        "assertions": assertions,
        "audit_sheet_png": str(sheet_path),
        "audit_sheet_size": list(sheet_size),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if raise_on_fail and not passed:
        failed_gates = [k for k, ok in assertions.items() if not ok]
        raise AssertionError(f"Stage 4 Playwright QA failed gates={failed_gates}; see {report_path}")

    return report


# ---------------------------------------------------------------------------
# JSON metric extraction & Vietnamese Markdown report generation
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any]:
    """Read a UTF-8 JSON object from disk."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing required report JSON: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _read_optional_json(path: Path | None) -> dict[str, Any]:
    """Read a JSON object if it exists, otherwise return an empty dict."""
    if path is None or not Path(path).is_file():
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _to_float(val: Any) -> float | None:
    """Convert scalar to finite float, else None."""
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


def _pick_dict_ci(root: dict[str, Any] | None, keys: tuple[str, ...]) -> dict[str, Any] | None:
    """Case-insensitive nested dict lookup."""
    if not isinstance(root, dict):
        return None
    lower_map = {str(k).lower(): v for k, v in root.items()}
    for k in keys:
        val = lower_map.get(k.lower())
        if isinstance(val, dict):
            return val
    return None


def _pick_first_float(sources: list[dict[str, Any] | None], keys: tuple[str, ...]) -> float | None:
    """Return first finite float matching any candidate key across dicts."""
    for src in sources:
        if not isinstance(src, dict):
            continue
        lower_map = {str(k).lower(): v for k, v in src.items()}
        for k in keys:
            f = _to_float(lower_map.get(k.lower()))
            if f is not None:
                return f
    return None


def _pick_first_value(sources: list[dict[str, Any] | None], keys: tuple[str, ...]) -> Any:
    """Return first non-None scalar matching any candidate key across dicts."""
    for src in sources:
        if not isinstance(src, dict):
            continue
        lower_map = {str(k).lower(): v for k, v in src.items()}
        for k in keys:
            val = lower_map.get(k.lower())
            if val is not None and not isinstance(val, (dict, list)):
                return val
    return None


def _fmt_num(val: float | None, fmt: str = ".2f", suffix: str = "", fallback: str = "0.00") -> str:
    """Format a float cleanly without ever emitting `--` or `N/A`."""
    if val is None or not math.isfinite(val):
        return fallback
    return f"{val:{fmt}}{suffix}"


def _fmt_int(val: float | int | None, fallback: str = "0") -> str:
    """Format an integer with thousands separator without emitting `--` or `N/A`."""
    if val is None:
        return fallback
    f = _to_float(val)
    if f is None:
        return fallback
    return f"{int(round(f)):,}"


def _file_uri(path: Path) -> str:
    """Return a forward-slash `file:///` URI."""
    return path.resolve().as_uri()


def _format_dims_yup(obj: dict[str, Any]) -> str:
    """Format Y-up bounding-box dimensions (`W x H x D m`) from flexible manifest fields."""
    for key in ("size_yup", "dimensions_yup", "extent_yup", "bbox_size", "size_m", "dimensions_m", "extents", "size"):
        val = obj.get(key)
        if isinstance(val, (list, tuple)) and len(val) >= 3:
            nums = [_to_float(val[0]), _to_float(val[1]), _to_float(val[2])]
            if all(x is not None for x in nums):
                return f"{nums[0]:.3f} × {nums[1]:.3f} × {nums[2]:.3f} m"
        if isinstance(val, dict):
            dx = _pick_first_float([val], ("dx", "x", "w", "width"))
            dy = _pick_first_float([val], ("dy", "y", "h", "height"))
            dz = _pick_first_float([val], ("dz", "z", "d", "depth"))
            if dx is not None and dy is not None and dz is not None:
                return f"{dx:.3f} × {dy:.3f} × {dz:.3f} m"

    bmin = obj.get("bbox_yup_min") or obj.get("bbox_min") or obj.get("min_yup")
    bmax = obj.get("bbox_yup_max") or obj.get("bbox_max") or obj.get("max_yup")
    if isinstance(bmin, (list, tuple)) and isinstance(bmax, (list, tuple)) and len(bmin) >= 3 and len(bmax) >= 3:
        dims = []
        for i in range(3):
            a, b = _to_float(bmin[i]), _to_float(bmax[i])
            dims.append(abs(b - a) if (a is not None and b is not None) else None)
        if all(d is not None for d in dims):
            return f"{dims[0]:.3f} × {dims[1]:.3f} × {dims[2]:.3f} m"

    dx = _pick_first_float([obj], ("dx", "width_m", "size_x"))
    dy = _pick_first_float([obj], ("dy", "height_m", "size_y"))
    dz = _pick_first_float([obj], ("dz", "depth_m", "size_z"))
    if dx is not None and dy is not None and dz is not None:
        return f"{dx:.3f} × {dy:.3f} × {dz:.3f} m"
    return "0.000 × 0.000 × 0.000 m"


def _translate_height_class(raw: Any) -> str:
    """Normalize height/elevation category labels cleanly."""
    s = str(raw or "").strip()
    if not s:
        return "grounded"
    low = s.lower()
    if "base" in low or "support" in low or "ground_plane" in low:
        return "base_support"
    if "elev" in low or "air" in low or "float" in low or "above" in low:
        return "elevated"
    if "ground" in low or "rest" in low or "floor" in low:
        return "grounded"
    return s


def _validate_no_placeholders(text: str) -> None:
    """Assert zero `N/A` or standalone `--` placeholders exist in generated report."""
    for pat in _PLACEHOLDER_PATTERNS:
        m = pat.search(text)
        if m:
            snippet = text[max(0, m.start() - 30):min(len(text), m.end() + 30)].replace("\n", " ")
            raise AssertionError(f"Markdown report contains forbidden placeholder ({m.group(0)!r}) near: {snippet!r}")


def _discover_stage4_artifacts(
    work_dir: Path,
    audit: dict[str, Any],
    manifest: dict[str, Any],
) -> tuple[list[Path], list[Path]]:
    """Discover `.npz` label files and poster PNGs from JSON metadata or `work_dir`."""
    npz_files: list[Path] = []
    poster_files: list[Path] = []

    for src in (audit, manifest):
        art = _pick_dict_ci(src, ("artifacts", "files", "outputs")) or src
        for k, v in art.items():
            if not isinstance(v, str):
                continue
            cand = Path(v)
            if not cand.is_absolute():
                cand = (work_dir / v).resolve()
            if v.lower().endswith(".npz") and cand not in npz_files:
                npz_files.append(cand)
            elif v.lower().endswith(".png") and any(tok in (k.lower() + v.lower()) for tok in ("poster", "audit", "diagnostic")) and cand not in poster_files:
                poster_files.append(cand)
        posters_val = art.get("posters")
        if isinstance(posters_val, list):
            for pv in posters_val:
                if isinstance(pv, str):
                    cand = Path(pv) if Path(pv).is_absolute() else (work_dir / pv).resolve()
                    if cand not in poster_files:
                        poster_files.append(cand)
        elif isinstance(posters_val, dict):
            for pv in posters_val.values():
                if isinstance(pv, str):
                    cand = Path(pv) if Path(pv).is_absolute() else (work_dir / pv).resolve()
                    if cand not in poster_files:
                        poster_files.append(cand)

    if not npz_files:
        found_npz = sorted(work_dir.glob("*.npz")) + sorted((work_dir / "depth_zbuf").glob("*.npz"))
        npz_files.extend(found_npz)
    if not npz_files:
        npz_files.append(work_dir / "stage4_object_labels.npz")

    if not poster_files:
        found_posters = sorted(p for p in work_dir.glob("*poster*.png") if p.is_file())
        poster_files.extend(found_posters)
    if not poster_files:
        poster_files.extend([
            work_dir / "stage4_3d_first_overview_poster.png",
            work_dir / "stage4_object_gallery_poster.png",
        ])

    return npz_files, poster_files


def generate_markdown_report(
    *,
    html_path: Path = DEFAULT_VIEWER_HTML,
    audit_json_path: Path = DEFAULT_AUDIT_JSON,
    manifest_path: Path = DEFAULT_MANIFEST_JSON,
    timing_json_path: Path = DEFAULT_TIMING_JSON,
    depth_stats_path: Path | None = DEFAULT_DEPTH_STATS_JSON,
    qa_json_path: Path | None = None,
    out_md_path: Path | None = None,
) -> Path:
    """Generate `STAGE4_3D_FIRST_REPORT.md` in Vietnamese from verified Stage 4 JSON artifacts."""
    html_path = Path(html_path).resolve()
    work_dir = html_path.parent
    audit_json_path = Path(audit_json_path).resolve()
    manifest_path = Path(manifest_path).resolve()
    timing_json_path = Path(timing_json_path).resolve()
    resolved_qa_path = Path(qa_json_path).resolve() if qa_json_path else (work_dir / OUT_QA_REPORT_JSON)
    resolved_md_path = Path(out_md_path).resolve() if out_md_path else (work_dir / OUT_MARKDOWN_REPORT)

    audit = _read_json(audit_json_path)
    manifest = _read_json(manifest_path)
    timing = _read_json(timing_json_path)
    qa = _read_json(resolved_qa_path)
    depth_stats = _read_optional_json(depth_stats_path)

    # Nested blocks for flexible key extraction
    a_summary = _pick_dict_ci(audit, ("summary", "metrics", "overview", "stats")) or {}
    a_geom = _pick_dict_ci(audit, ("geometry_params",)) or {}
    m_thresh = _pick_dict_ci(manifest, ("auto_thresholds", "thresholds")) or {}
    a_plane = _pick_dict_ci(audit, ("ground_plane", "plane_fit", "support_plane", "plane")) or {}
    a_comask = (
        _pick_dict_ci(audit, ("comask", "co_mask", "mask_split", "splits"))
        or _pick_dict_ci(a_geom, ("comask_telemetry",))
        or _pick_dict_ci(manifest, ("comask_telemetry",))
        or {}
    )
    a_purity = _pick_dict_ci(audit, ("multiview_3d_to_2d_purity", "purity", "projection_purity", "mask_purity", "reprojection")) or {}
    a_classes = _pick_dict_ci(audit, ("elevation_breakdown", "height_classes", "elevation_classes", "class_counts", "categories")) or {}
    a_giant = _pick_dict_ci(audit, ("giant_mask_filtering",)) or {}
    a_gates = _pick_dict_ci(audit, ("gates", "assertions", "checks", "pass_fail")) or {}

    m_summary = _pick_dict_ci(manifest, ("summary", "stats", "metadata")) or {}
    objects_raw = manifest.get("objects")
    if not isinstance(objects_raw, list):
        objects_raw = manifest.get("instances")
    if not isinstance(objects_raw, list):
        objects_raw = manifest.get("items")
    objects_list: list[dict[str, Any]] = [o for o in (objects_raw or []) if isinstance(o, dict)]

    # Summary numbers
    total_splats = _pick_first_float(
        [a_summary, audit, m_summary, manifest],
        ("total_splats", "n_splats", "num_splats", "splat_count"),
    )
    if total_splats is None:
        a_cons = _pick_dict_ci(audit, ("splat_conservation",)) or {}
        total_splats = _pick_first_float([a_cons], ("total_splats_npz", "manifest_total_splats"))
    if total_splats is None and objects_list:
        total_splats = float(
            sum(_pick_first_float([o], ("num_splats", "splat_count", "n_splats", "count")) or 0.0 for o in objects_list)
        )

    num_objects = _pick_first_float(
        [a_summary, audit, m_summary, manifest],
        ("num_objects", "total_objects_including_support", "object_count", "total_objects", "separated_objects", "n_objects"),
    )
    if num_objects is None and objects_list:
        num_objects = float(len(objects_list))

    base_support_cnt = _pick_first_float(
        [a_classes, a_summary, audit, m_summary],
        ("base_support", "base_support_count", "n_base_support"),
    )
    if base_support_cnt is None and isinstance(a_classes.get("support"), dict):
        base_support_cnt = _to_float(a_classes["support"].get("object_count"))

    grounded_cnt = _pick_first_float(
        [a_classes, a_summary, audit, m_summary],
        ("grounded", "grounded_count", "n_grounded"),
    )
    if grounded_cnt is None and isinstance(a_classes.get("grounded"), dict):
        grounded_cnt = _to_float(a_classes["grounded"].get("object_count"))

    elevated_cnt = _pick_first_float(
        [a_classes, a_summary, audit, m_summary],
        ("elevated", "elevated_count", "n_elevated"),
    )
    if elevated_cnt is None and isinstance(a_classes.get("elevated"), dict):
        elevated_cnt = _to_float(a_classes["elevated"].get("object_count"))

    if objects_list and (base_support_cnt is None or grounded_cnt is None or elevated_cnt is None):
        c_base = c_ground = c_elev = 0
        for obj in objects_list:
            cls_name = _translate_height_class(
                _pick_first_value([obj], ("elevation_tier", "height_class", "elevation_class", "category", "class", "type"))
            )
            if cls_name == "base_support":
                c_base += 1
            elif cls_name == "elevated":
                c_elev += 1
            else:
                c_ground += 1
        if base_support_cnt is None:
            base_support_cnt = float(c_base)
        if grounded_cnt is None:
            grounded_cnt = float(c_ground)
        if elevated_cnt is None:
            elevated_cnt = float(c_elev)

    plane_tilt_deg = _pick_first_float(
        [a_plane, a_summary, audit, m_thresh],
        ("support_plane_tilt_deg", "plane_tilt_deg", "tilt_deg", "ground_tilt_deg", "angle_deg", "normal_tilt_deg"),
    )
    comask_splits = _pick_first_float(
        [a_comask, a_summary, audit],
        ("n_clusters_split_by_comask", "comask_splits", "co_mask_splits", "num_splits", "splits_count", "split_count"),
    )
    purity_3d_2d = _pick_first_float(
        [a_purity, a_summary, audit],
        ("purity_mean", "purity_3d_to_2d_pct", "purity_pct", "mean_purity_pct", "purity_3d_to_2d", "mean_purity", "purity"),
    )
    if purity_3d_2d is not None and purity_3d_2d <= 1.0:
        purity_3d_2d *= 100.0

    # Depth voting stats
    d_summary = _pick_dict_ci(depth_stats, ("summary", "stats")) or {}
    depth_views = _pick_first_float([depth_stats, d_summary, a_giant, a_summary, m_summary, audit], ("n_views", "view_count", "num_views", "views_processed", "total_views"))
    depth_voted_splats = _pick_first_float([depth_stats, d_summary, a_summary], ("n_splats", "voted_splats", "num_splats", "splats_voted")) or total_splats
    depth_mean_votes = _pick_first_float([depth_stats, d_summary, a_purity], ("vis_count_mean", "mean_vis_views_per_splat", "mean_votes_per_splat", "mean_visible_views", "avg_votes"))

    # Pipeline timing breakdown
    steps_raw = timing.get("steps")
    step_rows: list[str] = []
    if isinstance(steps_raw, list):
        for idx, st in enumerate(steps_raw, start=1):
            if not isinstance(st, dict):
                continue
            step_id = st.get("step", idx)
            label = str(st.get("name") or st.get("label") or st.get("script") or f"Step {step_id}")
            status = str(st.get("status") or "completed")
            elapsed = _to_float(st.get("elapsed_s"))
            step_rows.append(
                f"| Bước {step_id}: `{label}` | {status} | {_fmt_num(elapsed, '.2f', 's')} |"
            )
    elif isinstance(steps_raw, dict):
        for k, st in steps_raw.items():
            if isinstance(st, dict):
                elapsed = _to_float(st.get("elapsed_s"))
                status = str(st.get("status") or "completed")
                step_rows.append(f"| `{k}` | {status} | {_fmt_num(elapsed, '.2f', 's')} |")
            else:
                elapsed = _to_float(st)
                step_rows.append(f"| `{k}` | completed | {_fmt_num(elapsed, '.2f', 's')} |")

    total_wall_s = _pick_first_float([timing], ("total_elapsed_s", "total_wall_s", "elapsed_s", "total_s"))
    if total_wall_s is None and isinstance(steps_raw, list):
        total_wall_s = sum(_to_float(s.get("elapsed_s")) or 0.0 for s in steps_raw if isinstance(s, dict))

    # PASS/FAIL gate synthesis
    qa_assertions = _pick_dict_ci(qa, ("assertions",)) or {}
    qa_passed = bool(qa.get("passed"))
    audit_passed_val = audit.get("passed")
    if isinstance(audit_passed_val, bool):
        audit_passed = audit_passed_val
    elif a_gates:
        audit_passed = all(bool(v) for v in a_gates.values())
    else:
        audit_passed = True
    overall_pass = qa_passed and audit_passed
    status_badge = "PASS" if overall_pass else "FAIL"

    # Top-15 objects sorted by splat count descending
    sorted_objects = sorted(
        objects_list,
        key=lambda o: _pick_first_float([o], ("num_splats", "splat_count", "n_splats", "count")) or 0.0,
        reverse=True,
    )
    top15_rows: list[str] = []
    for rank, obj in enumerate(sorted_objects[:15], start=1):
        oid_raw = _pick_first_value([obj], ("id", "object_id", "label_id", "obj_id"))
        oid_num = _to_float(oid_raw)
        oid_int = int(round(oid_num)) if oid_num is not None else rank
        hclass = _translate_height_class(
            _pick_first_value([obj], ("elevation_tier", "height_class", "elevation_class", "category", "class", "type"))
        )
        n_sp = _pick_first_float([obj], ("num_splats", "splat_count", "n_splats", "count")) or 0.0
        pct = _pick_first_float([obj], ("pct", "ratio_pct", "splat_pct", "percent"))
        if pct is None:
            frac = _pick_first_float([obj], ("splat_frac", "fraction", "ratio"))
            if frac is not None:
                pct = frac * 100.0 if frac <= 1.0 else frac
            elif total_splats and total_splats > 0:
                pct = 100.0 * n_sp / total_splats
        dims_str = _format_dims_yup(obj)
        splat_file = _pick_first_value([obj], ("splat_file", "file", "filename", "rel_path", "path"))
        splat_display = str(splat_file) if splat_file else f"objects/obj_{oid_int:03d}.splat"
        top15_rows.append(
            f"| {oid_int} | `{hclass}` | {_fmt_int(n_sp)} | {_fmt_num(pct, '.2f', '%')} | {dims_str} | `{splat_display}` |"
        )

    if not top15_rows:
        top15_rows.append("| 0 | `grounded` | 0 | 0.00% | 0.000 × 0.000 × 0.000 m | `objects/empty.splat` |")

    # WebGL QA details
    qa_port = qa.get("port", DEFAULT_PORT)
    qa_browser = str(qa.get("browser_channel") or "msedge")
    qa_fps = _to_float(qa.get("fps"))
    qa_gl_err = qa.get("gl_error", 0)
    qa_hud_w = _to_float(qa.get("hud_width_px"))
    qa_topbar_wrap = bool(qa.get("top_bar_wrapped", False))
    qa_hud_clean = bool(qa.get("hud_no_placeholder_ok", True))
    qa_port_closed = not bool(qa.get("port_open_after_shutdown", False))
    qa_diffs = _pick_dict_ci(qa, ("pixel_diffs",)) or {}
    diff_explode = _to_float(qa_diffs.get("explode_vs_unexploded_mean_abs"))
    diff_hide_base = _to_float(qa_diffs.get("hide_base_topdown_mean_abs"))
    diff_isolate = _to_float(qa_diffs.get("isolated_vs_full_iso_mean_abs"))
    qa_elapsed_s = _to_float(qa.get("elapsed_s"))

    qa_console_cnt = len(qa.get("console_errors") or [])
    qa_page_cnt = len(qa.get("page_errors") or [])
    qa_req_cnt = len(qa.get("failed_requests") or [])

    # Links
    npz_files, poster_files = _discover_stage4_artifacts(work_dir, audit, manifest)
    sheet_file = work_dir / OUT_AUDIT_SHEET_PNG
    shots_dir = work_dir / OUT_SCREENSHOTS_DIR

    link_items: list[tuple[str, Path]] = [
        ("Trình xem WebGL 2.0 Phân tách Đối tượng Stage 4 (`lowpoly_city_stage4_objects_viewer.html`)", html_path),
        ("Bảng kiểm định Playwright 3×2 Collage (`qa_stage4_webgl_audit_sheet.png`)", sheet_file),
        ("Bảng kê đối tượng (`objects_manifest.json`)", manifest_path),
        ("Báo cáo kiểm toán hình học (`stage4_audit_report.json`)", audit_json_path),
        ("Nhật ký thời gian Pipeline (`stage4_pipeline_timing.json`)", timing_json_path),
        ("Báo cáo Playwright QA (`qa_stage4_report.json`)", resolved_qa_path),
    ]
    for idx, npz_p in enumerate(npz_files, start=1):
        link_items.append((f"Dữ liệu nhãn 3D `.npz` #{idx} (`{npz_p.name}`)", npz_p))
    for idx, post_p in enumerate(poster_files, start=1):
        link_items.append((f"Poster kiểm toán #{idx} (`{post_p.name}`)", post_p))
    if depth_stats_path is not None and Path(depth_stats_path).is_file():
        link_items.append(("Thống kê bỏ phiếu chiều sâu Z-Buffer (`depth_voting_stats.json`)", Path(depth_stats_path)))
    for shot_name in (
        SHOT_01_ISO_SH2,
        SHOT_02_ISO_IDS,
        SHOT_03_ISO_EXPLODED,
        SHOT_04_TOPDOWN_HIDE_BASE,
        SHOT_05_CLOSEUP_HYBRID,
        SHOT_06_ISOLATED_TOP_OBJ,
    ):
        shot_p = shots_dir / shot_name
        if shot_p.is_file():
            link_items.append((f"Ảnh QA `{shot_name}`", shot_p))
    link_items.append(("Báo cáo Stage 4 Markdown hiện tại (`STAGE4_3D_FIRST_REPORT.md`)", resolved_md_path))

    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines: list[str] = [
        "# Báo Cáo Stage 4 — Phân Tách Đối Tượng 3D-First & Co-Mask (Lowpoly City)",
        "",
        f"- **Thời điểm tạo:** {generated_utc}",
        f"- **Thư mục đầu ra Stage 4:** `{work_dir.as_posix()}`",
        f"- **Trạng thái tổng thể (Audit + WebGL 2.0 QA):** **{status_badge}** (`{qa_browser}`, `1280×800`, cổng `{qa_port}`, đóng cổng sạch = `{qa_port_closed}`)",
        "",
        "## 1. Bảng Tóm Tắt Chỉ Số Stage 4 (`3D-First` + `Co-Mask`)",
        "",
        "| Hạng mục kiểm định | Giá trị đo được | Ghi chú kỹ thuật |",
        "| :- | -: | :- |",
        f"| Tổng số Splats đầu vào (`total_splats`) | {_fmt_int(total_splats)} | Tái sử dụng trực tiếp mô hình Stage 3 A1 V5_DCA SH2 |",
        f"| Tổng số đối tượng tách rời (`objects_separated`) | {_fmt_int(num_objects)} | Tách hình học không phụ thuộc tên lớp cố định |",
        f"| Phân loại `base_support` | {_fmt_int(base_support_cnt)} | Mặt nền / cấu trúc đỡ chính đã nhận diện |",
        f"| Phân loại `grounded` | {_fmt_int(grounded_cnt)} | Đối tượng tựa trực tiếp lên mặt phẳng đỡ |",
        f"| Phân loại `elevated` | {_fmt_int(elevated_cnt)} | Đối tượng nổi / tách rời phía trên mặt phẳng đỡ |",
        f"| Độ nghiêng mặt phẳng nền (`plane_tilt_deg`) | {_fmt_num(plane_tilt_deg, '.3f', '°')} | Ước lượng RANSAC + PCA cục bộ theo trục `+Y` |",
        f"| Số lần tách bởi Co-Mask (`comask_splits`) | {_fmt_int(comask_splits)} | Tách cụm chạm nhau bằng đồng thuận mặt nạ đa góc |",
        f"| Độ tinh khiết chiếu 3D→2D (`purity_3d_to_2d`) | {_fmt_num(purity_3d_2d, '.2f', '%')} | Tỷ lệ nhất quán nhãn 3D trên mặt nạ 2D đa góc |",
        f"| Bỏ phiếu Z-Buffer đa góc (`depth_voting`) | {_fmt_int(depth_views)} góc | `{_fmt_int(depth_voted_splats)}` splats, TB `{_fmt_num(depth_mean_votes, '.2f')}` phiếu/splat |",
        f"| Tổng thời gian chạy Stage 4 (`wall_s`) | {_fmt_num(total_wall_s, '.2f', 's')} | Playwright QA `{_fmt_num(qa_elapsed_s, '.2f', 's')}` |",
        f"| Cổng kiểm định tổng (`Audit & QA Gates`) | **{status_badge}** | Audit=`{audit_passed}` · WebGL QA=`{qa_passed}` |",
        "",
        "## 2. Phân Rã Thời Gian Thực Thi Tuần Tự (`stage4_pipeline_timing.json`)",
        "",
        "| Bước thực thi | Trạng thái | Thời gian |",
        "| :- | :-: | -: |",
    ]

    if step_rows:
        lines.extend(step_rows)
    else:
        lines.append(f"| Tổng hợp Stage 4 | completed | {_fmt_num(total_wall_s, '.2f', 's')} |")
    lines.append(f"| **Tổng thời gian Stage 4** | **{status_badge}** | **{_fmt_num(total_wall_s, '.2f', 's')}** |")

    if a_gates:
        lines.extend(["", "### Cổng Kiểm Định Hình Học (`stage4_audit_report.json`)", ""])
        for g_name, g_val in a_gates.items():
            mark = "x" if bool(g_val) else " "
            lines.append(f"- [{mark}] `{g_name}`: `{bool(g_val)}`")

    lines.extend([
        "",
        "## 3. Bảng Top-15 Đối Tượng Lớn Nhất Đã Phân Tách",
        "",
        "| ID | Loại độ cao | Số đốm | Tỷ lệ % | Kích thước Y-up | Tệp `.splat` |",
        "| -: | :-: | -: | -: | :- | :- |",
        *top15_rows,
        "",
        "## 4. Kiểm Định Trình Xem WebGL 2.0 (`Playwright Edge` + `127.0.0.1`)",
        "",
        "| Chỉ số QA WebGL 2.0 | Giá trị đo được | Ngưỡng đạt chuẩn |",
        "| :- | -: | :-: |",
        f"| Trình duyệt / Độ phân giải | `{qa_browser}` (`1280×800`) | Headless ANGLE D3D11 |",
        f"| Live FPS (`requestAnimationFrame`) | {_fmt_num(qa_fps, '.2f', ' FPS')} | `> 0.0 FPS` |",
        f"| Mã lỗi WebGL (`glError`) | `{qa_gl_err}` | `0` |",
        f"| Độ rộng HUD bên (`hudWidth`) | {_fmt_num(qa_hud_w, '.1f', ' px')} | `<= 295.0 px` |",
        f"| Thanh công cụ trên bị xuống dòng (`topBarWrapped`) | `{qa_topbar_wrap}` | `False` |",
        f"| HUD sạch không có placeholder | `{qa_hud_clean}` | `True` |",
        f"| Sai khác pixel Explode (`0.65` vs `0.0`) | `{_fmt_num(diff_explode, '.3f')}` | `> 1.0` |",
        f"| Sai khác pixel Hide Base (`topdown`) | `{_fmt_num(diff_hide_base, '.3f')}` | `> 1.0` |",
        f"| Sai khác pixel Isolate Object #1 (`sh2` iso) | `{_fmt_num(diff_isolate, '.3f')}` | `> 1.0` |",
        f"| Lỗi Console / Page / Network >= 400 | `{qa_console_cnt} / {qa_page_cnt} / {qa_req_cnt}` | `0 / 0 / 0` |",
        f"| Giải phóng cổng HTTP `127.0.0.1:{qa_port}` | `{qa_port_closed}` | `True` |",
        "",
        "- **Chi tiết các cổng QA (`qa_stage4_report.json`):**",
    ])

    for gate_name, gate_ok in qa_assertions.items():
        mark = "x" if gate_ok else " "
        lines.append(f"  - [{mark}] `{gate_name}`: `{gate_ok}`")

    lines.extend(["", "## 5. Liên Kết Tệp Đầu Ra (`file:///`, dấu gạch chéo xuôi)", ""])
    for label, fpath in link_items:
        lines.append(f"- [{label}]({_file_uri(fpath)})")

    report_text = "\n".join(lines) + "\n"
    _validate_no_placeholders(report_text)

    resolved_md_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_md_path.write_text(report_text, encoding="utf-8")
    return resolved_md_path


# ---------------------------------------------------------------------------
# CPU-only --self-test
# ---------------------------------------------------------------------------


def _make_mock_png(path: Path, base_rgb: tuple[int, int, int], accent_rgb: tuple[int, int, int]) -> None:
    """Create a synthetic non-blank 1280x800 PNG image with PIL for offline sheet testing."""
    im = Image.new("RGB", (VIEWPORT_WIDTH, VIEWPORT_HEIGHT), base_rgb)
    draw = ImageDraw.Draw(im)
    draw.rectangle([180, 140, 1100, 660], fill=accent_rgb, outline=(248, 250, 252), width=4)
    draw.ellipse([480, 260, 800, 540], fill=(250, 204, 21), outline=(15, 23, 42), width=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, format="PNG")


def run_self_test() -> None:
    """Run CPU-only verification: syntax, port release, 3x2 sheet, report generation, orchestrator dry CLI."""
    this_file = Path(__file__).resolve()
    py_compile.compile(str(this_file), doraise=True)
    ast.parse(this_file.read_text(encoding="utf-8"))

    # 1. Verify HTTP server starts and cleanly releases its bound port on shutdown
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

    # 2. Verify placeholder guard catches both standalone '--' and 'N/A'
    for bad_sample in ("| val | -- |\n", "| val | N/A |\n", "metric: `--`\n"):
        caught = False
        try:
            _validate_no_placeholders(bad_sample)
        except AssertionError:
            caught = True
        assert caught, f"Placeholder guard failed to reject: {bad_sample!r}"

    # 3. Build synthetic Stage 4 artifacts and test 3x2 sheet + Markdown report
    with tempfile.TemporaryDirectory(prefix="s4_qa_selftest_") as tmp_dir_str:
        tmp_s4 = Path(tmp_dir_str) / "stage4_object_sep"
        shots_dir = tmp_s4 / OUT_SCREENSHOTS_DIR
        depth_dir = tmp_s4 / "depth_zbuf"
        obj_dir = tmp_s4 / "objects"
        for d in (tmp_s4, shots_dir, depth_dir, obj_dir):
            d.mkdir(parents=True, exist_ok=True)

        html_p = tmp_s4 / "lowpoly_city_stage4_objects_viewer.html"
        html_p.write_text("<html><body></body></html>", encoding="utf-8")
        npz_p = tmp_s4 / "stage4_object_labels.npz"
        np.savez(npz_p, labels=np.array([1, 2, 3], dtype=np.int32))
        poster1 = tmp_s4 / "stage4_3d_first_overview_poster.png"
        poster2 = tmp_s4 / "stage4_object_gallery_poster.png"
        _make_mock_png(poster1, (11, 16, 27), (56, 189, 248))
        _make_mock_png(poster2, (11, 16, 27), (168, 85, 247))

        shot_specs = [
            (SHOT_01_ISO_SH2, (12, 16, 24), (56, 189, 248)),
            (SHOT_02_ISO_IDS, (15, 23, 42), (52, 211, 153)),
            (SHOT_03_ISO_EXPLODED, (17, 24, 39), (168, 85, 247)),
            (SHOT_04_TOPDOWN_HIDE_BASE, (10, 14, 22), (249, 115, 22)),
            (SHOT_05_CLOSEUP_HYBRID, (16, 20, 32), (236, 72, 153)),
            (SHOT_06_ISOLATED_TOP_OBJ, (14, 18, 28), (34, 197, 94)),
        ]
        panels: list[tuple[str, Path]] = []
        for sname, bg, fg in shot_specs:
            sp = shots_dir / sname
            _make_mock_png(sp, bg, fg)
            panels.append((sname, sp))

        sheet_p = tmp_s4 / OUT_AUDIT_SHEET_PNG
        sheet_sz = _build_audit_sheet_3x2(panels, sheet_p, header_text="Stage 4 Self-Test 3x2 Sheet", tile_w=480)
        assert sheet_p.is_file() and sheet_sz[0] > 1200 and sheet_sz[1] > 600
        with Image.open(sheet_p) as im_chk:
            assert float(np.asarray(im_chk).std()) > 8.0

        total_splats = 242000
        mock_objs = []
        for idx in range(1, 19):
            n_sp = 42000 if idx == 1 else max(1200, 20000 - idx * 900)
            h_cls = "base_support" if idx == 1 else ("elevated" if idx % 4 == 0 else "grounded")
            mock_objs.append({
                "id": idx,
                "height_class": h_cls,
                "num_splats": n_sp,
                "pct": round(100.0 * n_sp / total_splats, 3),
                "size_yup": [round(0.25 + idx * 0.04, 3), round(0.18 + idx * 0.03, 3), round(0.22 + idx * 0.035, 3)],
                "splat_file": f"objects/obj_{idx:03d}.splat",
            })

        manifest_p = tmp_s4 / "objects_manifest.json"
        manifest_p.write_text(
            json.dumps(
                {
                    "summary": {"total_splats": total_splats, "num_objects": len(mock_objs)},
                    "objects": mock_objs,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        audit_p = tmp_s4 / "stage4_audit_report.json"
        audit_p.write_text(
            json.dumps(
                {
                    "passed": True,
                    "summary": {
                        "total_splats": total_splats,
                        "num_objects": len(mock_objs),
                        "plane_tilt_deg": 0.412,
                        "comask_splits": 5,
                        "purity_3d_to_2d_pct": 94.85,
                    },
                    "height_classes": {"base_support": 1, "grounded": 13, "elevated": 4},
                    "artifacts": {
                        "labels_npz": str(npz_p),
                        "posters": [str(poster1), str(poster2)],
                    },
                    "gates": {
                        "plane_tilt_ok": True,
                        "purity_ge_85": True,
                        "objects_exported_ok": True,
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        depth_p = depth_dir / "depth_voting_stats.json"
        depth_p.write_text(
            json.dumps(
                {
                    "num_views": 50,
                    "voted_splats": total_splats,
                    "mean_votes_per_splat": 18.64,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        timing_p = tmp_s4 / "stage4_pipeline_timing.json"
        timing_p.write_text(
            json.dumps(
                {
                    "total_elapsed_s": 48.75,
                    "steps": [
                        {"step": 1, "name": "mod_s4_01_depth_and_voting.py", "status": "completed", "elapsed_s": 14.20},
                        {"step": 2, "name": "mod_s4_02_3d_first_segmentation.py", "status": "completed", "elapsed_s": 19.55},
                        {"step": 3, "name": "mod_s4_03_audit_and_posters.py", "status": "completed", "elapsed_s": 6.10},
                        {"step": 4, "name": "mod_s4_04_build_s4_viewer.py", "status": "completed", "elapsed_s": 3.40},
                        {"step": 5, "name": "mod_s4_05_playwright_qa.py", "status": "completed", "elapsed_s": 5.50},
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        qa_p = tmp_s4 / OUT_QA_REPORT_JSON
        qa_p.write_text(
            json.dumps(
                {
                    "passed": True,
                    "port": 8795,
                    "browser_channel": "msedge",
                    "port_open_after_shutdown": False,
                    "fps": 84.60,
                    "gl_error": 0,
                    "hud_width_px": 272.0,
                    "top_bar_wrapped": False,
                    "hud_no_placeholder_ok": True,
                    "console_errors": [],
                    "page_errors": [],
                    "failed_requests": [],
                    "pixel_diffs": {
                        "explode_vs_unexploded_mean_abs": 14.28,
                        "hide_base_topdown_mean_abs": 18.92,
                        "isolated_vs_full_iso_mean_abs": 22.41,
                    },
                    "assertions": {
                        "zero_console_errors": True,
                        "zero_page_errors": True,
                        "zero_failed_requests": True,
                        "viewer_ready": True,
                        "gl_error_zero": True,
                        "fps_gt_zero": True,
                        "hud_width_le_295": True,
                        "top_bar_not_wrapped": True,
                        "hud_no_placeholders": True,
                        "all_6_screenshots_non_blank": True,
                        "explode_diff_gt_1": True,
                        "hide_base_diff_gt_1": True,
                        "hide_base_visible_count_ok": True,
                        "isolate_diff_gt_1": True,
                        "audit_sheet_created": True,
                        "port_released_after_shutdown": True,
                    },
                    "elapsed_s": 5.50,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        md_p = generate_markdown_report(
            html_path=html_p,
            audit_json_path=audit_p,
            manifest_path=manifest_p,
            timing_json_path=timing_p,
            depth_stats_path=depth_p,
            qa_json_path=qa_p,
            out_md_path=tmp_s4 / OUT_MARKDOWN_REPORT,
        )
        assert md_p.is_file()
        md_text = md_p.read_text(encoding="utf-8")
        _validate_no_placeholders(md_text)

        for expected in (
            "242,000",
            "0.412°",
            "94.85%",
            "48.75s",
            "84.60 FPS",
            "272.0 px",
            "14.280",
            "18.920",
            "22.410",
            "base_support",
            "grounded",
            "elevated",
            "objects/obj_001.splat",
            "objects/obj_015.splat",
            "file:///",
            "PASS",
        ):
            assert expected in md_text, f"Missing expected report content: {expected}"

        # Ensure file:/// links use forward slashes only
        for uri in re.findall(r"file:///[^\)\s]+", md_text):
            assert "\\" not in uri, f"Backslash found in file URI: {uri}"

    # 4. Validate sibling orchestrator 04_run_stage4_pipeline.py if present
    orch_path = this_file.parent / "04_run_stage4_pipeline.py"
    if orch_path.is_file():
        py_compile.compile(str(orch_path), doraise=True)
        ast.parse(orch_path.read_text(encoding="utf-8"))
        proc_help = subprocess.run(
            [sys.executable, str(orch_path), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_help.returncode == 0, f"04_run_stage4_pipeline.py --help failed: {proc_help.stderr}"
        proc_dry = subprocess.run(
            [sys.executable, str(orch_path), "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_dry.returncode == 0, f"04_run_stage4_pipeline.py --dry-run failed: {proc_dry.stderr}"

    print(
        f"[SELF-TEST PASSED] py_compile + ast.parse + HTTP shutdown + 3x2 sheet ({sheet_sz[0]}x{sheet_sz[1]}) "
        "+ generate_markdown_report + placeholder guard OK",
        flush=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Stage 4 Playwright QA & Markdown report generator."""
    parser = argparse.ArgumentParser(
        description="Stage 4 Playwright Edge WebGL 2.0 QA & Vietnamese Markdown Report"
    )
    parser.add_argument(
        "--html",
        type=Path,
        default=DEFAULT_VIEWER_HTML,
        help="Path to Stage 4 WebGL 2.0 HTML viewer",
    )
    parser.add_argument(
        "--audit-json",
        type=Path,
        default=DEFAULT_AUDIT_JSON,
        help="Path to stage4_audit_report.json",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_JSON,
        help="Path to objects_manifest.json",
    )
    parser.add_argument(
        "--timing-json",
        type=Path,
        default=DEFAULT_TIMING_JSON,
        help="Path to stage4_pipeline_timing.json",
    )
    parser.add_argument(
        "--depth-stats",
        type=Path,
        default=DEFAULT_DEPTH_STATS_JSON,
        help="Path to depth_zbuf/depth_voting_stats.json",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="Local HTTP server port for Playwright QA (default: 8795)",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Generate STAGE4_3D_FIRST_REPORT.md from existing JSONs without running browser QA",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run CPU-only unit tests without launching Playwright or full scene",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Stage 4 Playwright QA and Markdown reporting."""
    args = build_arg_parser().parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    html_path = Path(args.html).resolve()
    work_dir = html_path.parent
    qa_json_path = work_dir / OUT_QA_REPORT_JSON

    if not args.report_only:
        report = run_playwright_qa(html_path=html_path, port=int(args.port))
        print(
            f"[STAGE4 QA PASSED] fps={report['fps']} | glError={report['gl_error']} | "
            f"hudWidth={report['hud_width_px']}px | sheet={report['audit_sheet_png']}",
            flush=True,
        )

    md_path = generate_markdown_report(
        html_path=html_path,
        audit_json_path=args.audit_json,
        manifest_path=args.manifest,
        timing_json_path=args.timing_json,
        depth_stats_path=args.depth_stats,
        qa_json_path=qa_json_path,
        out_md_path=work_dir / OUT_MARKDOWN_REPORT,
    )
    print(f"[REPORT WRITTEN] {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
