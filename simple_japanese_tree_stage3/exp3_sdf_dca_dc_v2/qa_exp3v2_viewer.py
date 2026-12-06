#!/usr/bin/env python3
"""
Playwright Headless Microsoft Edge QA for `exp3v2_ab_viewer.html`.

Verifies:
  - Viewport 1440x900 loaded via `file:///`
  - Zero console errors, zero page errors, zero failed requests, zero external URLs
  - All 3 models (`v31`, `exp3v1`, `exp3v2`) x all 4 render modes (`clay`, `normal`, `crease`, `wireframe`)
  - `glError === 0`, `fps > 0`, `canvasNonBlank === true`, `vertCount > 0`, `faceCount > 0`
Saves:
  - `qa_report.json`
  - `qa_exp3v2_v31_clay.png`
  - `qa_exp3v2_v1_clay.png`
  - `qa_exp3v2_clay.png`
  - `qa_exp3v2_normal.png`
  - `qa_exp3v2_crease.png`
  - `qa_exp3v2_wireframe.png`
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

EXP3V2_DIR = Path(__file__).resolve().parent
DEFAULT_HTML = EXP3V2_DIR / "exp3v2_ab_viewer.html"

MODELS = ("v31", "exp3v1", "exp3v2")
RENDER_MODES = ("clay", "normal", "crease", "wireframe")
EXTERNAL_URL_RE = re.compile(r"https?://[^\s\"'<>`]+", re.IGNORECASE)

SCREENSHOT_PLAN = (
    ("qa_exp3v2_v31_clay.png", "v31", "clay"),
    ("qa_exp3v2_v1_clay.png", "exp3v1", "clay"),
    ("qa_exp3v2_clay.png", "exp3v2", "clay"),
    ("qa_exp3v2_normal.png", "exp3v2", "normal"),
    ("qa_exp3v2_crease.png", "exp3v2", "crease"),
    ("qa_exp3v2_wireframe.png", "exp3v2", "wireframe"),
)


def _scan_static_external_urls(html_path: Path) -> List[str]:
    text = html_path.read_text(encoding="utf-8", errors="replace")
    return sorted(set(EXTERNAL_URL_RE.findall(text)))


def run_qa(html_path: Path, out_dir: Path) -> Dict[str, Any]:
    from playwright.sync_api import sync_playwright

    if not html_path.is_file():
        raise FileNotFoundError(f"Missing viewer HTML: {html_path}")

    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    static_external_urls = _scan_static_external_urls(html_path)

    console_errors: List[str] = []
    page_errors: List[str] = []
    failed_requests: List[Dict[str, str]] = []
    runtime_external_urls: List[str] = []
    matrix_results: List[Dict[str, Any]] = []
    screenshots_saved: Dict[str, str] = {}

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="msedge",
            headless=True,
            args=[
                "--enable-webgl",
                "--ignore-gpu-blocklist",
                "--allow-file-access-from-files",
            ],
        )
        try:
            ctx = browser.new_context(
                viewport={"width": 1440, "height": 900},
                device_scale_factor=1,
            )
            page = ctx.new_page()

            page.on(
                "console",
                lambda m: console_errors.append(m.text) if m.type == "error" else None,
            )
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.on(
                "requestfailed",
                lambda req: failed_requests.append(
                    {"url": req.url, "failure": str(req.failure)}
                ),
            )

            def _on_request(req: Any) -> None:
                url = str(req.url)
                lower = url.lower()
                if lower.startswith(("http://", "https://")) or not lower.startswith(
                    ("file://", "data:", "blob:")
                ):
                    runtime_external_urls.append(url)

            page.on("request", _on_request)

            file_uri = html_path.resolve().as_uri()
            page.goto(file_uri, wait_until="load", timeout=60000)
            page.wait_for_function(
                "() => window.__EXP3V2_VIEWER_READY__ === true && typeof window.__EXP3V2_VIEWER__ === 'object'",
                timeout=30000,
            )

            # Wait ~0.5s and a couple of animation frames so FPS settles
            page.wait_for_timeout(500)
            page.evaluate(
                """() => new Promise(resolve => {
                    let n = 0;
                    function step() {
                        if (++n >= 4) resolve();
                        else requestAnimationFrame(step);
                    }
                    requestAnimationFrame(step);
                })"""
            )

            # Exercise all 3 models x all 4 render modes
            for model in MODELS:
                for mode in RENDER_MODES:
                    page.evaluate(
                        "([m, r]) => { window.__EXP3V2_VIEWER__.setModel(m); window.__EXP3V2_VIEWER__.setRenderMode(r); }",
                        [model, mode],
                    )
                    page.evaluate(
                        "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"
                    )
                    stats = page.evaluate("() => window.__EXP3V2_VIEWER__.getStats()")
                    gl_err = int(stats.get("glError", -1))
                    fps = float(stats.get("fps", 0.0))
                    non_blank = bool(stats.get("canvasNonBlank", False))
                    vert_count = int(stats.get("vertCount", 0))
                    face_count = int(stats.get("faceCount", 0))
                    combo_ok = (
                        gl_err == 0
                        and fps > 0.0
                        and non_blank
                        and vert_count > 0
                        and face_count > 0
                        and stats.get("model", model) == model
                        and stats.get("renderMode", mode) == mode
                    )
                    matrix_results.append(
                        {
                            "model": model,
                            "renderMode": mode,
                            "passed": combo_ok,
                            "stats": stats,
                        }
                    )

            # Capture required screenshots
            for filename, model, mode in SCREENSHOT_PLAN:
                page.evaluate(
                    "([m, r]) => { window.__EXP3V2_VIEWER__.setModel(m); window.__EXP3V2_VIEWER__.setRenderMode(r); }",
                    [model, mode],
                )
                page.evaluate(
                    "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"
                )
                shot_path = out_dir / filename
                page.screenshot(path=str(shot_path), type="png")
                screenshots_saved[filename] = str(shot_path)
        finally:
            browser.close()

    all_combos_passed = all(r["passed"] for r in matrix_results) and len(matrix_results) == (
        len(MODELS) * len(RENDER_MODES)
    )
    external_urls = sorted(set(static_external_urls + runtime_external_urls))
    qa_passed = (
        len(console_errors) == 0
        and len(page_errors) == 0
        and len(failed_requests) == 0
        and len(external_urls) == 0
        and all_combos_passed
    )

    report = {
        "qa_passed": qa_passed,
        "viewer_html": str(html_path),
        "viewport": {"width": 1440, "height": 900},
        "combinations_tested": len(matrix_results),
        "all_combinations_passed": all_combos_passed,
        "matrix_results": matrix_results,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "failed_requests": failed_requests,
        "external_urls": external_urls,
        "static_external_urls": static_external_urls,
        "runtime_external_urls": sorted(set(runtime_external_urls)),
        "screenshots": screenshots_saved,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }

    report_path = out_dir / "qa_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Playwright Edge QA for exp3v2_ab_viewer.html")
    parser.add_argument(
        "--html",
        type=Path,
        default=DEFAULT_HTML,
        help="Path to exp3v2_ab_viewer.html",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=EXP3V2_DIR,
        help="Output directory for qa_report.json and PNG screenshots",
    )
    args = parser.parse_args()

    report = run_qa(args.html, args.out_dir)
    print(
        f"[QA_EXP3V2] qa_passed={report['qa_passed']} | "
        f"combos={sum(1 for r in report['matrix_results'] if r['passed'])}/{report['combinations_tested']} | "
        f"console_err={len(report['console_errors'])} page_err={len(report['page_errors'])} "
        f"failed_req={len(report['failed_requests'])} ext_url={len(report['external_urls'])} | "
        f"{report['elapsed_s']}s",
        flush=True,
    )
    if not report["qa_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
