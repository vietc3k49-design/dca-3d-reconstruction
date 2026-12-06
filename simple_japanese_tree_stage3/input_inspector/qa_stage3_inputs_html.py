#!/usr/bin/env python3
"""Automated headless Microsoft Edge (WebGL 2.0) QA for Stage 3 Inputs Inspector HTML."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

from playwright.sync_api import Browser, Page, Playwright, sync_playwright


DEFAULT_SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_HTML_NAME = "simple_japanese_tree_stage3_inputs.html"

VIEWPORT = {"width": 1440, "height": 900}

MODES_3D: list[tuple[str, int | None]] = [
    ("come_clay", 18970),
    ("come_opacity", 19211),
    ("come_normal", 19211),
    ("come_conf", 19211),
]

GALLERY_CHANNELS: list[str] = ["split", "alpha", "pred_alpha", "depth"]

GALLERY_FILTERS: list[tuple[str, int]] = [
    ("all", 18),
    ("whole", 12),
    ("closeup_train", 6),
]

STATIC_EXTERNAL_RE = re.compile(
    r"""(?:<(?:script|img|iframe|source|video|audio)\b[^>]*\bsrc\s*=\s*["']|"""
    r"""<link\b[^>]*\bhref\s*=\s*["']|"""
    r"""\burl\(\s*["']?|"""
    r"""\bfetch\(\s*["'])(https?://[^"'()\s>]+)""",
    re.IGNORECASE,
)


def _find_static_external_urls(html_path: Path) -> list[str]:
    text = html_path.read_text(encoding="utf-8", errors="replace")
    urls: list[str] = []
    for match in STATIC_EXTERNAL_RE.finditer(text):
        url = match.group(1)
        if url.startswith(("http://www.w3.org/", "https://www.w3.org/")):
            continue
        if url not in urls:
            urls.append(url)
    return urls


def _launch_edge(pw: Playwright) -> tuple[Browser, list[str]]:
    arg_sets: list[list[str]] = [
        [
            "--use-gl=angle",
            "--use-angle=d3d11",
            "--enable-webgl",
            "--ignore-gpu-blocklist",
            "--allow-file-access-from-files",
        ],
        [
            "--enable-webgl",
            "--ignore-gpu-blocklist",
            "--allow-file-access-from-files",
        ],
        [],
    ]
    last_exc: Exception | None = None
    for args in arg_sets:
        try:
            browser = pw.chromium.launch(
                channel="msedge",
                headless=True,
                args=args,
            )
            return browser, args
        except Exception as exc:  # pragma: no cover - fallback path
            last_exc = exc
    raise RuntimeError(f"Failed to launch headless Microsoft Edge: {last_exc}")


def _wait_frames(page: Page, n_frames: int = 3, sleep_sec: float = 0.12) -> None:
    page.evaluate(
        """(n) => new Promise((resolve) => {
            let i = 0;
            function step() {
                if (++i >= n) resolve();
                else requestAnimationFrame(step);
            }
            requestAnimationFrame(step);
        })""",
        n_frames,
    )
    if sleep_sec > 0:
        time.sleep(sleep_sec)


def _get_stats(page: Page) -> dict[str, Any]:
    return page.evaluate("() => window.__INPUT_INSPECTOR__.getStats()")


def _is_canvas_non_blank(page: Page, stats: dict[str, Any]) -> bool:
    if "canvasNonBlank" in stats and isinstance(stats["canvasNonBlank"], bool):
        return bool(stats["canvasNonBlank"])
    # Fallback: sample pixels via element screenshot if stats omits canvasNonBlank
    try:
        from io import BytesIO
        import numpy as np
        from PIL import Image

        png = page.locator("#glcanvas").screenshot(type="png")
        arr = np.asarray(Image.open(BytesIO(png)).convert("RGB"))
        return bool(arr.size > 0 and float(arr.std()) > 1.0)
    except Exception:
        return False


def _count_visible_gallery_cards(page: Page) -> int:
    return int(
        page.evaluate(
            """() => {
                const g = document.getElementById('viewGallery');
                if (!g) return 0;
                const selectors = [
                    '[data-view-index]',
                    '[data-index]',
                    '.view-card',
                    '.gallery-card',
                ];
                let cards = [];
                for (const sel of selectors) {
                    const found = Array.from(g.querySelectorAll(sel));
                    if (found.length > 0) {
                        cards = found;
                        break;
                    }
                }
                if (cards.length === 0) {
                    cards = Array.from(g.children);
                }
                // Deduplicate any nested matches
                const cardSet = new Set(cards);
                cards = cards.filter((el) => {
                    let p = el.parentElement;
                    while (p && p !== g) {
                        if (cardSet.has(p)) return false;
                        p = p.parentElement;
                    }
                    return true;
                });
                return cards.filter((el) => {
                    if (el.hidden) return false;
                    const cs = getComputedStyle(el);
                    if (
                        cs.display === 'none' ||
                        cs.visibility === 'hidden' ||
                        parseFloat(cs.opacity) === 0
                    ) {
                        return false;
                    }
                    const r = el.getBoundingClientRect();
                    return r.width > 0 && r.height > 0;
                }).length;
            }"""
        )
    )


def _get_bool_stat(stats: dict[str, Any], *keys: str) -> bool | None:
    for k in keys:
        if k in stats and isinstance(stats[k], bool):
            return bool(stats[k])
    return None


def _write_report(out_path: Path, report: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def run_qa(html_path: Path, out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    html_path = html_path.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    checks: dict[str, bool] = {}
    stats_snapshots: dict[str, Any] = {}
    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[dict[str, str]] = []
    external_requests: list[str] = []

    if not html_path.is_file():
        checks["html_file_exists"] = False
        report = {
            "passed": False,
            "html_path": str(html_path),
            "out_dir": str(out_dir),
            "checks": checks,
            "stats_snapshots": stats_snapshots,
            "console_errors": console_errors,
            "page_errors": page_errors,
            "failed_requests": failed_requests,
            "external_requests": external_requests,
            "error": f"HTML file not found: {html_path}",
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
        _write_report(out_dir / "qa_report.json", report)
        return report

    checks["html_file_exists"] = True
    static_external_urls = _find_static_external_urls(html_path)
    checks["zero_static_external_urls"] = len(static_external_urls) == 0

    overview_path = out_dir / "qa_overview.png"
    gallery_path = out_dir / "qa_gallery.png"
    launch_args: list[str] = []

    with sync_playwright() as pw:
        browser, launch_args = _launch_edge(pw)
        try:
            ctx = browser.new_context(viewport=VIEWPORT, device_scale_factor=1)
            page = ctx.new_page()

            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text)
                if msg.type == "error"
                else None,
            )
            page.on(
                "requestfailed",
                lambda req: failed_requests.append(
                    {
                        "url": req.url,
                        "method": req.method,
                        "failure": str(req.failure or "unknown"),
                    }
                ),
            )
            page.on(
                "request",
                lambda req: external_requests.append(req.url)
                if req.url.lower().startswith(("http://", "https://"))
                else None,
            )

            page.goto(html_path.as_uri(), wait_until="load", timeout=60000)

            # Verify required DOM elements
            for elem_id in ("glcanvas", "viewGallery", "polarPlot", "inputMatrix"):
                loc = page.locator(f"#{elem_id}")
                checks[f"dom_visible_{elem_id}"] = (
                    loc.count() == 1 and loc.is_visible()
                )
            checks["dom_exists_viewLightbox"] = (
                page.locator("#viewLightbox").count() == 1
            )

            # Verify window.__INPUT_INSPECTOR__ exists and get initial stats
            inspector_ok = False
            try:
                page.wait_for_function(
                    "() => Boolean(window.__INPUT_INSPECTOR__ && typeof window.__INPUT_INSPECTOR__.getStats === 'function')",
                    timeout=30000,
                )
                inspector_ok = True
            except Exception:
                inspector_ok = False
            checks["inspector_api_exists"] = inspector_ok

            if inspector_ok:
                # Wait >= 0.5s after load for FPS measurement (poll up to ~2.5s if fps == 0)
                time.sleep(0.6)
                _wait_frames(page, n_frames=3, sleep_sec=0.05)
                initial_stats = _get_stats(page)
                fps_deadline = time.perf_counter() + 2.0
                while (
                    float(initial_stats.get("fps", 0) or 0) <= 0.0
                    and time.perf_counter() < fps_deadline
                ):
                    time.sleep(0.2)
                    initial_stats = _get_stats(page)

                stats_snapshots["initial"] = initial_stats
                checks["initial_viewCount_18"] = initial_stats.get("viewCount") == 18
                checks["initial_trainCount_18"] = initial_stats.get("trainCount") == 18
                checks["initial_holdoutCount_0"] = (
                    initial_stats.get("holdoutCount") == 0
                )
                checks["initial_glError_0"] = initial_stats.get("glError") == 0
                checks["initial_fps_gt_0"] = (
                    float(initial_stats.get("fps", 0) or 0) > 0.0
                )
                checks["initial_canvasNonBlank"] = _is_canvas_non_blank(
                    page, initial_stats
                )

                # Test all 4 geometry-only 3D modes
                for mode_name, expected_splats in MODES_3D:
                    page.evaluate(
                        "(m) => window.__INPUT_INSPECTOR__.setMode(m)",
                        mode_name,
                    )
                    _wait_frames(page, n_frames=4, sleep_sec=0.15)
                    st = _get_stats(page)
                    stats_snapshots[f"mode_{mode_name}"] = st
                    checks[f"mode_{mode_name}_glError_0"] = st.get("glError") == 0
                    checks[f"mode_{mode_name}_canvasNonBlank"] = _is_canvas_non_blank(
                        page, st
                    )
                    if expected_splats is not None:
                        checks[f"mode_{mode_name}_splatCount_{expected_splats}"] = (
                            st.get("splatCount") == expected_splats
                        )

                # Test setShowCameras(false/true) and setShowBasePlane(false/true)
                for flag_val in (False, True):
                    page.evaluate(
                        "(v) => window.__INPUT_INSPECTOR__.setShowCameras(v)",
                        flag_val,
                    )
                    _wait_frames(page, n_frames=3, sleep_sec=0.1)
                    st = _get_stats(page)
                    stats_snapshots[f"showCameras_{flag_val}"] = st
                    actual = _get_bool_stat(st, "showCameras", "camerasVisible")
                    checks[f"setShowCameras_{flag_val}"] = (
                        actual is flag_val and st.get("glError") == 0
                    )

                for flag_val in (False, True):
                    page.evaluate(
                        "(v) => window.__INPUT_INSPECTOR__.setShowBasePlane(v)",
                        flag_val,
                    )
                    _wait_frames(page, n_frames=3, sleep_sec=0.1)
                    st = _get_stats(page)
                    stats_snapshots[f"showBasePlane_{flag_val}"] = st
                    actual = _get_bool_stat(st, "showBasePlane", "basePlaneVisible")
                    checks[f"setShowBasePlane_{flag_val}"] = (
                        actual is flag_val and st.get("glError") == 0
                    )

                # Test focusView(0) and focusView(17)
                for view_idx in (0, 17):
                    page.evaluate(
                        "(idx) => window.__INPUT_INSPECTOR__.focusView(idx)",
                        view_idx,
                    )
                    _wait_frames(page, n_frames=3, sleep_sec=0.12)
                    st = _get_stats(page)
                    stats_snapshots[f"focusView_{view_idx}"] = st
                    checks[f"focusView_{view_idx}"] = (
                        st.get("activeViewIndex") == view_idx
                        and st.get("glError") == 0
                    )

                # Capture overview screenshot in come_clay with cameras + base plane visible
                page.evaluate(
                    """() => {
                        window.__INPUT_INSPECTOR__.setMode('come_clay');
                        window.__INPUT_INSPECTOR__.setShowCameras(true);
                        window.__INPUT_INSPECTOR__.setShowBasePlane(true);
                        window.scrollTo(0, 0);
                    }"""
                )
                _wait_frames(page, n_frames=5, sleep_sec=0.2)
                st_overview = _get_stats(page)
                stats_snapshots["overview"] = st_overview
                page.screenshot(path=str(overview_path), full_page=False)
                checks["overview_screenshot_saved"] = (
                    overview_path.is_file() and overview_path.stat().st_size > 0
                )

                # Test all 4 gallery channels
                for channel in GALLERY_CHANNELS:
                    page.evaluate(
                        "(ch) => window.__INPUT_INSPECTOR__.setGalleryChannel(ch)",
                        channel,
                    )
                    _wait_frames(page, n_frames=2, sleep_sec=0.1)
                    st = _get_stats(page)
                    stats_snapshots[f"gallery_channel_{channel}"] = st
                    ch_actual = st.get("galleryChannel")
                    ch_match = True if ch_actual is None else (ch_actual == channel)
                    checks[f"gallery_channel_{channel}"] = (
                        ch_match and st.get("glError") == 0
                    )

                # Test all 4 gallery filters and verify visible card counts
                filter_counts: dict[str, int] = {}
                for filt, expected_count in GALLERY_FILTERS:
                    page.evaluate(
                        "(f) => window.__INPUT_INSPECTOR__.setGalleryFilter(f)",
                        filt,
                    )
                    _wait_frames(page, n_frames=2, sleep_sec=0.1)
                    count = _count_visible_gallery_cards(page)
                    filter_counts[filt] = count
                    st = _get_stats(page)
                    checks[f"gallery_filter_{filt}_count_{expected_count}"] = (
                        count == expected_count and st.get("glError") == 0
                    )
                stats_snapshots["gallery_filter_counts"] = filter_counts

                # Scroll to #viewGallery, set all + split, capture qa_gallery.png
                page.evaluate(
                    """() => {
                        window.__INPUT_INSPECTOR__.setGalleryFilter('all');
                        window.__INPUT_INSPECTOR__.setGalleryChannel('split');
                        const g = document.getElementById('viewGallery');
                        if (g) g.scrollIntoView({ behavior: 'instant', block: 'start' });
                    }"""
                )
                _wait_frames(page, n_frames=4, sleep_sec=0.25)
                page.screenshot(path=str(gallery_path), full_page=False)
                checks["gallery_screenshot_saved"] = (
                    gallery_path.is_file() and gallery_path.stat().st_size > 0
                )

                # Test openLightbox(17) and closeLightbox()
                page.evaluate("() => window.__INPUT_INSPECTOR__.openLightbox(17)")
                _wait_frames(page, n_frames=3, sleep_sec=0.15)
                lb = page.locator("#viewLightbox")
                lb_visible_open = lb.is_visible()
                lb_text = (lb.inner_text() or "").strip() if lb_visible_open else ""
                lb_text_lower = lb_text.lower()
                has_metadata = bool(
                    lb_text
                    and (
                        "17" in lb_text_lower
                        or "closeup" in lb_text_lower
                        or "0.05" in lb_text_lower
                    )
                )
                stats_snapshots["lightbox_open"] = {
                    "visible": lb_visible_open,
                    "text_preview": lb_text[:300],
                }
                checks["lightbox_open_visible"] = lb_visible_open
                checks["lightbox_open_metadata"] = has_metadata

                page.evaluate("() => window.__INPUT_INSPECTOR__.closeLightbox()")
                _wait_frames(page, n_frames=3, sleep_sec=0.15)
                lb_visible_closed = lb.is_visible()
                stats_snapshots["lightbox_closed"] = {"visible": lb_visible_closed}
                checks["lightbox_closed_hidden"] = not lb_visible_closed

                final_stats = _get_stats(page)
                stats_snapshots["final"] = final_stats
                checks["final_glError_0"] = final_stats.get("glError") == 0
        finally:
            browser.close()

    checks["zero_console_errors"] = len(console_errors) == 0
    checks["zero_page_errors"] = len(page_errors) == 0
    checks["zero_failed_requests"] = len(failed_requests) == 0
    checks["zero_external_requests"] = len(external_requests) == 0

    passed = all(checks.values())
    report = {
        "passed": passed,
        "html_path": str(html_path),
        "out_dir": str(out_dir),
        "launch_args": launch_args,
        "screenshots": {
            "overview": str(overview_path),
            "gallery": str(gallery_path),
        },
        "checks": checks,
        "stats_snapshots": stats_snapshots,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "failed_requests": failed_requests,
        "external_requests": external_requests,
        "static_external_urls": static_external_urls,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    _write_report(out_dir / "qa_report.json", report)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Headless Microsoft Edge WebGL QA for Stage 3 Inputs Inspector HTML."
    )
    parser.add_argument(
        "--html",
        type=Path,
        default=DEFAULT_SCRIPT_DIR / DEFAULT_HTML_NAME,
        help="Path to simple_japanese_tree_stage3_inputs.html",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_SCRIPT_DIR,
        help="Output directory for qa_report.json and screenshots",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_qa(args.html, args.out_dir)
    failed = [k for k, v in report["checks"].items() if not v]
    status = "PASS" if report["passed"] else "FAIL"
    print(
        f"[QA {status}] {len(report['checks']) - len(failed)}/{len(report['checks'])} checks passed "
        f"({report['elapsed_sec']}s) -> {Path(report['out_dir']) / 'qa_report.json'}"
    )
    if failed:
        print(f"Failed checks: {', '.join(failed)}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
