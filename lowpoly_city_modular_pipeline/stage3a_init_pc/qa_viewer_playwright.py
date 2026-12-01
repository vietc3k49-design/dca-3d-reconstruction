"""Playwright Microsoft Edge WebGL 2.0 QA Auditor for Stage 3a Init PC Viewer."""

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import functools
import http.server
import io
import json
import os
import socket
import socketserver
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

STAGE3A_DIR = Path(__file__).resolve().parent
HTML_NAME = "lowpoly_city_init_pc_viewer.html"
PORT = 8792
HOST = "127.0.0.1"


class QuietThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def is_port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        return sock.connect_ex((host, port)) == 0
    finally:
        sock.close()


def query_nvidia_smi() -> str:
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return res.stdout.strip() or res.stderr.strip()
    except Exception as exc:
        return f"error: {exc}"


def measure_canvas_non_bg(page, png_bytes: bytes, bg_rgb=(12, 16, 24), tol: int = 8) -> dict:
    """Measure non-background 3D canvas pixel fraction from screenshot, excluding HUD overlays."""
    im = np.array(Image.open(io.BytesIO(png_bytes)).convert("RGB"), dtype=np.int16)
    h, w, _ = im.shape
    valid_mask = np.ones((h, w), dtype=bool)
    hud_boxes = page.evaluate(
        """() => {
            const ids = ['.top-mode-bar', '#hudPanel'];
            return ids.map(sel => {
                const el = document.querySelector(sel);
                if (!el) return null;
                const r = el.getBoundingClientRect();
                return {x0: Math.floor(r.left), y0: Math.floor(r.top), x1: Math.ceil(r.right), y1: Math.ceil(r.bottom)};
            }).filter(Boolean);
        }"""
    )
    for b in hud_boxes:
        x0 = max(0, b["x0"] - 2)
        y0 = max(0, b["y0"] - 2)
        x1 = min(w, b["x1"] + 2)
        y1 = min(h, b["y1"] + 2)
        valid_mask[y0:y1, x0:x1] = False

    diff = np.abs(im - np.array(bg_rgb, dtype=np.int16).reshape(1, 1, 3)).max(axis=2)
    non_bg_mask = (diff > tol) & valid_mask
    total = int(valid_mask.sum())
    non_bg = int(non_bg_mask.sum())
    return {
        "width": w,
        "height": h,
        "canvas_pixels_excluding_hud": total,
        "non_bg_pixels": non_bg,
        "non_bg_fraction": (non_bg / total) if total > 0 else 0.0,
        "non_bg_pct": (100.0 * non_bg / total) if total > 0 else 0.0,
    }


def wait_anim_frames(page, count: int = 3) -> None:
    page.evaluate(
        """(n) => new Promise((resolve) => {
            let k = 0;
            function step() {
                k++;
                if (k >= n) resolve();
                else requestAnimationFrame(step);
            }
            requestAnimationFrame(step);
        })""",
        count,
    )


def make_side_by_side(left_bytes: bytes, right_bytes: bytes, left_label: str, right_label: str) -> Image.Image:
    im_l = Image.open(io.BytesIO(left_bytes)).convert("RGB")
    im_r = Image.open(io.BytesIO(right_bytes)).convert("RGB")
    w = im_l.width
    h = im_l.height
    gap = 12
    banner_h = 40
    canvas = Image.new("RGB", (w * 2 + gap, h + banner_h), (12, 16, 24))
    canvas.paste(im_l, (0, banner_h))
    canvas.paste(im_r, (w + gap, banner_h))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, w, banner_h - 2], fill=(20, 30, 48))
    draw.rectangle([w + gap, 0, w * 2 + gap, banner_h - 2], fill=(20, 30, 48))
    draw.text((16, 12), left_label, fill=(56, 189, 248))
    draw.text((w + gap + 16, 12), right_label, fill=(0, 245, 212))
    return canvas


def run_qa(debug_gl: bool = False) -> dict:
    if is_port_open(HOST, PORT):
        raise RuntimeError(f"Port {PORT} is already in use before starting server.")

    vram_before = query_nvidia_smi()
    handler = functools.partial(QuietHandler, directory=str(STAGE3A_DIR))
    server = QuietThreadingHTTPServer((HOST, PORT), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    console_errors = []
    console_warnings = []
    page_errors = []
    request_failures = []
    http_errors = []
    checks = []

    url = f"http://{HOST}:{PORT}/{HTML_NAME}"

    try:
        # Wait briefly until HTTP server accepts connections
        deadline = time.time() + 5.0
        while not is_port_open(HOST, PORT) and time.time() < deadline:
            time.sleep(0.05)
        if not is_port_open(HOST, PORT):
            raise RuntimeError(f"HTTP server failed to bind {HOST}:{PORT}")

        with sync_playwright() as p:
            browser = p.chromium.launch(
                channel="msedge",
                headless=True,
                args=[
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                ],
            )
            context = browser.new_context(viewport={"width": 1400, "height": 900})
            page = context.new_page()
            if debug_gl:
                page.add_init_script(
                    """
                    const origGC = HTMLCanvasElement.prototype.getContext;
                    HTMLCanvasElement.prototype.getContext = function(t, o) {
                        const ctx = origGC.call(this, t, o);
                        if (t === 'webgl2' && ctx && !ctx.__dbg) {
                            ctx.__dbg = true;
                            window.__glErrLog = [];
                            const origE = ctx.getError.bind(ctx);
                            for (const k of Object.getOwnPropertyNames(Object.getPrototypeOf(ctx))) {
                                if (k === 'getError') continue;
                                const fn = ctx[k];
                                if (typeof fn === 'function') {
                                    ctx[k] = function(...a) {
                                        const r = fn.apply(this, a);
                                        const e = origE();
                                        if (e !== 0) {
                                            window.__glErrLog.push({fn: k, err: e});
                                        }
                                        return r;
                                    };
                                }
                            }
                            ctx.getError = function() {
                                const e = origE();
                                if (e !== 0) return e;
                                if (window.__glErrLog.length > 0) {
                                    return window.__glErrLog[window.__glErrLog.length - 1].err;
                                }
                                return 0;
                            };
                        }
                        return ctx;
                    };
                    """
                )

            page.on(
                "console",
                lambda msg: (
                    console_errors.append(msg.text)
                    if msg.type == "error"
                    else (console_warnings.append(msg.text) if msg.type == "warning" else None)
                ),
            )
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on(
                "requestfailed",
                lambda req: request_failures.append(
                    {"url": req.url, "method": req.method, "failure": req.failure}
                ),
            )
            page.on(
                "response",
                lambda res: (
                    http_errors.append({"url": res.url, "status": res.status})
                    if res.status >= 400
                    else None
                ),
            )

            page.goto(url, wait_until="networkidle", timeout=30000)
            page.wait_for_function(
                "() => typeof window.__PC_VIEWER__ !== 'undefined' && document.getElementById('glCanvas').width > 0",
                timeout=15000,
            )
            wait_anim_frames(page, 4)

            def record_step(name: str, screenshot_path: Path | None = None, return_bytes: bool = False, min_cov_pct: float = 5.0):
                wait_anim_frames(page, 3)
                gl_err = page.evaluate("() => window.__PC_VIEWER__.getGlError()")
                stats = page.evaluate("() => window.__PC_VIEWER__.getStats()")
                bg_rgb = (226, 232, 240) if stats.get("background") == "light" else (12, 16, 24)
                err_banner_hidden = page.evaluate("() => document.getElementById('errBanner').hidden")
                png_bytes = page.screenshot()
                if screenshot_path is not None:
                    screenshot_path.write_bytes(png_bytes)
                cov = measure_canvas_non_bg(page, png_bytes, bg_rgb=bg_rgb)
                entry = {
                    "step": name,
                    "gl_error": gl_err,
                    "err_banner_hidden": err_banner_hidden,
                    "stats": stats,
                    "canvas_coverage": cov,
                    "screenshot": str(screenshot_path) if screenshot_path else None,
                }
                checks.append(entry)
                if gl_err != 0:
                    dbg = page.evaluate("() => window.__glErrLog || []")
                    raise AssertionError(f"WebGL error {gl_err} at step {name} (stats={stats['activeMode']}, dbg={dbg})")
                if not err_banner_hidden:
                    raise AssertionError(f"Error banner visible at step {name}")
                if cov["non_bg_pct"] <= min_cov_pct:
                    raise AssertionError(f"Non-bg coverage {cov['non_bg_pct']:.2f}% <= {min_cov_pct}% at step {name}")
                return entry, (png_bytes if return_bytes else None)

            # 1. Default adaptive_rgb (iso preset + camera frustums ON)
            record_step("default_adaptive_rgb_iso_cams_on", STAGE3A_DIR / "qa_pc_viewer_rgb.png")

            # 2. priority_tiers (via DOM button click)
            page.click('.mode-btn[data-mode="priority_tiers"]')
            record_step("priority_tiers_iso", STAGE3A_DIR / "qa_pc_viewer_priority.png")

            # 3. adaptive_rgb + closeup preset (via DOM clicks) + test street & top presets
            page.click('.mode-btn[data-mode="adaptive_rgb"]')
            page.click('[data-preset="closeup"]')
            record_step("adaptive_rgb_closeup", STAGE3A_DIR / "qa_pc_viewer_closeup.png")

            page.click('[data-preset="street"]')
            record_step("adaptive_rgb_street")

            page.click('[data-preset="top"]')
            record_step("adaptive_rgb_top")

            # Return to iso for uniform vs sparse comparison
            page.evaluate("() => window.__PC_VIEWER__.setPreset('iso')")

            # 4. uniform_rgb + sparse_dca
            page.evaluate("() => window.__PC_VIEWER__.setMode('uniform_rgb')")
            u_entry, u_bytes = record_step("uniform_rgb_iso", return_bytes=True)

            page.evaluate("() => window.__PC_VIEWER__.setMode('sparse_dca')")
            s_entry, s_bytes = record_step("sparse_dca_iso", return_bytes=True, min_cov_pct=1.0)

            composite = make_side_by_side(
                u_bytes,
                s_bytes,
                f"Uniform Baseline RGB ({u_entry['stats']['pointCount']:,} pts) — Iso + 50 Cams",
                f"Stage 2 Sparse DCA-BA ({s_entry['stats']['pointCount']:,} pts) — Iso + 50 Cams",
            )
            comp_path = STAGE3A_DIR / "qa_pc_viewer_uniform_vs_sparse.png"
            composite.save(comp_path)
            s_entry["screenshot"] = str(comp_path)
            u_entry["screenshot"] = str(comp_path)

            # 5. Interactive UI controls check: toggle cameras OFF/ON, background light/dark, point size
            page.evaluate("() => window.__PC_VIEWER__.setMode('adaptive_rgb')")
            page.click("#camToggleChk")
            record_step("adaptive_rgb_cams_off")
            page.click("#camToggleChk")
            record_step("adaptive_rgb_cams_back_on")
            page.click("#bgToggleBtn")
            record_step("adaptive_rgb_light_bg")
            page.click("#bgToggleBtn")
            page.evaluate("() => window.__PC_VIEWER__.setPointSize(4.5)")
            record_step("adaptive_rgb_pointsize_4_5")

            context.close()
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)

    port_open_after = is_port_open(HOST, PORT)
    vram_after = query_nvidia_smi()

    if console_errors or page_errors or request_failures or http_errors:
        raise AssertionError(
            f"Browser errors detected: console={console_errors}, page={page_errors}, "
            f"req_fail={request_failures}, http={http_errors}"
        )
    if port_open_after:
        raise RuntimeError(f"Port {PORT} remained open after server shutdown!")

    report = {
        "viewer_url": url,
        "browser": "Microsoft Edge (headless, ANGLE SwiftShader WebGL 2.0)",
        "viewport": {"width": 1400, "height": 900},
        "passed": True,
        "errors": {
            "console_errors": console_errors,
            "console_warnings": console_warnings,
            "page_errors": page_errors,
            "request_failures": request_failures,
            "http_errors": http_errors,
        },
        "server_shutdown": {
            "port": PORT,
            "port_open_after_shutdown": port_open_after,
            "socket_connect_closed_ok": not port_open_after,
        },
        "gpu_vram_check": {
            "before": vram_before,
            "after": vram_after,
        },
        "steps": checks,
    }
    report_path = STAGE3A_DIR / "qa_viewer_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def self_test() -> None:
    assert hasattr(http.server, "HTTPServer")
    im = make_side_by_side(
        Image.new("RGB", (100, 80), (12, 16, 24))._repr_png_(),
        Image.new("RGB", (100, 80), (20, 30, 40))._repr_png_(),
        "Left",
        "Right",
    )
    assert im.size == (212, 120)
    print("self_test passed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--debug-gl", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    report = run_qa(debug_gl=args.debug_gl)
    print(f"QA PASSED: {len(report['steps'])} steps verified, port_open_after={report['server_shutdown']['port_open_after_shutdown']}")
    print(f"GPU before: {report['gpu_vram_check']['before']} | after: {report['gpu_vram_check']['after']}")
    for st in report["steps"]:
        print(
            f"  - {st['step']}: pts={st['stats']['pointCount']} "
            f"gl_err={st['gl_error']} non_bg={st['canvas_coverage']['non_bg_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
