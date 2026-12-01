#!/usr/bin/env python3
"""
56-View Anti-Occlusion Multi-Scale RGBA Capture for Sketchfab Lowpoly City.

Captures 36 full-overview island views (Tiers A-D) and 20 close-up district views
(Tier E) using Sketchfab Viewer API dual-background matting in a persistent
headless Edge/Chrome Playwright context.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from PIL import Image
from playwright.sync_api import Page, sync_playwright

SCRIPT_DIR = Path(__file__).resolve().parent
SKETCHFAB_CAPTURE_DIR = Path(r"c:\doan\colmap_sift\sketchfab_capture")
if not SKETCHFAB_CAPTURE_DIR.exists():
    SKETCHFAB_CAPTURE_DIR = SCRIPT_DIR.parents[1] / "sketchfab_capture"

for _p in (str(SCRIPT_DIR), str(SKETCHFAB_CAPTURE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from capture_sketchfab import (  # noqa: E402
    LocalHTMLServer,
    alpha_bbox,
    build_preview_grid,
    build_viewer_html,
    calibrate_fullbody,
    compute_camera_matrices,
    dual_background_matte,
    enter_matte_mode,
    extract_model_info,
    sf_call,
    sf_grab_rgb,
    sf_set_bg_color,
    sf_set_camera,
)
from mod_01_city_camera_plan import (  # noqa: E402
    build_lowpoly_city_56_plan,
    calibrate_city_deck,
)

DEFAULT_URL = "https://sketchfab.com/3d-models/lowpoly-city-605a0998c55c47fc932821611c6a09f3"
DEFAULT_OUT_DIR = r"c:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline"


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy arrays/scalars and Paths to JSON-serializable Python types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def _approx_equal(a: Any, b: Any, tol: float = 1e-5) -> bool:
    """Compare nested numeric structures (scalars, lists, dicts) within tolerance."""
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        return abs(float(a) - float(b)) <= tol
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_approx_equal(x, y, tol=tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(_approx_equal(a[k], b[k], tol=tol) for k in a)
    return a == b


def _calibration_matches(cur: dict[str, Any], cached: dict[str, Any], tol: float = 1e-5) -> bool:
    """Verify core calibration numbers match the cached values within tolerance."""
    keys = (
        "full_target",
        "full_radius",
        "deck_target",
        "island_radius",
        "closeup_radius",
        "q_off",
        "base_az_rad",
        "fov_deg",
    )
    for k in keys:
        if k not in cur or k not in cached:
            return False
        if not _approx_equal(cur[k], cached[k], tol=tol):
            return False
    return True


def _is_valid_rgba_png(path: Path, expected_res: int) -> bool:
    """Return True if path exists and decodes cleanly as an (expected_res, expected_res) RGBA PNG."""
    if not path.is_file():
        return False
    try:
        with Image.open(path) as im:
            if im.size != (expected_res, expected_res) or im.mode != "RGBA":
                return False
            im.load()
        return True
    except Exception:
        return False


def sf_get_camera(page: Page) -> dict[str, Any]:
    """Read current Sketchfab camera look-at dictionary with timeout protection."""
    res = sf_call(
        page,
        "window.sfApi.getCameraLookAt((e, c) => e ? done({__error: String(e)}) : done(c));",
        timeout_ms=10000,
    )
    if not isinstance(res, dict) or "__error" in res or "__timeout" in res or "position" not in res:
        raise RuntimeError(f"getCameraLookAt failed: {res}")
    return res


def sf_get_fov(page: Page) -> float:
    """Read current Sketchfab vertical FOV (degrees) with timeout protection."""
    res = sf_call(
        page,
        "window.sfApi.getFov((e, f) => e ? done({__error: String(e)}) : done(f));",
        timeout_ms=10000,
    )
    if not isinstance(res, (int, float)):
        raise RuntimeError(f"getFov failed: {res}")
    return float(res)


def launch_persistent_viewer_context(pw: Any, cache_dir: Path):
    """Launch Playwright persistent Chromium/Edge context with WebGL GPU flags."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    browser_args = [
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        "--disable-background-timer-throttling",
        "--disable-renderer-backgrounding",
    ]
    last_err: Exception | None = None
    for ch in ("msedge", "chrome", None):
        try:
            kw: dict[str, Any] = {
                "headless": True,
                "args": browser_args,
                "viewport": {"width": 960, "height": 960},
                "device_scale_factor": 1,
            }
            if ch:
                kw["channel"] = ch
            context = pw.chromium.launch_persistent_context(str(cache_dir), **kw)
            print(f"[Browser] Persistent context launched ({ch or 'chromium'}, headless=True)", flush=True)
            return context
        except Exception as e:
            last_err = e
            print(f"[Browser] Channel {ch} failed: {e}", flush=True)
    raise RuntimeError(f"Could not launch Edge/Chrome/Chromium persistent context: {last_err}")


def setup_sketchfab_scene(page: Page, server_port: int) -> None:
    """Navigate to local viewer HTML, wait for ready, disable constraints, hide annotations, load HD textures, pause."""
    page.set_viewport_size({"width": 960, "height": 960})
    page.goto(f"http://127.0.0.1:{server_port}/", wait_until="domcontentloaded", timeout=60000)

    t_load0 = time.time()
    while True:
        st = page.evaluate(
            "() => ({ready: !!window.sfReady, err: window.sfError, "
            "mp: window.modelProgress || 0, tp: window.textureProgress || 0})"
        )
        elapsed_load = time.time() - t_load0
        print(
            f"  [Load +{elapsed_load:5.1f}s] ready={st['ready']} model={st['mp']*100:5.1f}% tex={st['tp']*100:5.1f}%",
            flush=True,
        )
        if st["err"]:
            raise RuntimeError(f"Sketchfab Viewer error: {st['err']}")
        if st["ready"]:
            break
        if elapsed_load > 360.0:
            raise TimeoutError("Timed out (>360s) waiting for Sketchfab viewerready")
        time.sleep(5.0)

    setup_res = sf_call(
        page,
        """
        const api = window.sfApi;
        api.setEnableCameraConstraints(false, { preventCameraConstraintsFocus: true }, () => {
            api.hideAnnotationTooltips(() => {
                api.setTextureQuality('hd', () => {
                    api.pause(() => done({ok: true}));
                });
            });
        });
        """,
        timeout_ms=30000,
    )
    if not isinstance(setup_res, dict) or not setup_res.get("ok"):
        raise RuntimeError(f"Sketchfab viewer API setup failed: {setup_res}")

    t_wait = time.time()
    while time.time() - t_wait < 90.0:
        tp = float(page.evaluate("window.textureProgress || 0"))
        if tp >= 0.99:
            break
        print(f"  [HD Tex +{time.time() - t_wait:4.1f}s] tex={tp * 100:5.1f}%", flush=True)
        time.sleep(2.5)
    time.sleep(1.2)


def _unpack_city_deck_result(
    deck_res: Any,
) -> tuple[list[float], float, float, Any, dict[str, Any]]:
    """Normalize return value from calibrate_city_deck into components plus deck_report."""
    if isinstance(deck_res, dict):
        deck_target = [float(x) for x in deck_res["deck_target"]]
        island_radius = float(deck_res["island_radius"])
        closeup_radius = float(deck_res["closeup_radius"])
        q_off = _to_jsonable(deck_res["q_off"])
        deck_report = _to_jsonable(deck_res)
        return deck_target, island_radius, closeup_radius, q_off, deck_report
    if isinstance(deck_res, (tuple, list)) and len(deck_res) >= 4:
        deck_target = [float(x) for x in deck_res[0]]
        island_radius = float(deck_res[1])
        closeup_radius = float(deck_res[2])
        q_off = _to_jsonable(deck_res[3])
        deck_report = (
            _to_jsonable(deck_res[4])
            if len(deck_res) >= 5 and isinstance(deck_res[4], dict)
            else {
                "deck_target": deck_target,
                "island_radius": island_radius,
                "closeup_radius": closeup_radius,
                "q_off": q_off,
            }
        )
        return deck_target, island_radius, closeup_radius, q_off, deck_report
    raise TypeError(f"Unexpected calibrate_city_deck return type: {type(deck_res).__name__}")


def _load_resumable_frames(
    cache_path: Path,
    meta_path: Path,
    uid: str,
    res: int,
    calibration: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Load cached frame dicts if calibration_cache.json and cameras_meta.json match current calibration and res."""
    if not cache_path.is_file() or not meta_path.is_file():
        return {}
    try:
        cache_obj = json.loads(cache_path.read_text(encoding="utf-8"))
        meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[Resume] Cache JSON unreadable ({exc}); re-capturing cleanly.", flush=True)
        return {}

    if cache_obj.get("res") != res or meta_obj.get("resolution") != [res, res]:
        print("[Resume] Resolution mismatch; re-capturing cleanly.", flush=True)
        return {}
    if cache_obj.get("model_uid") not in (None, uid) or meta_obj.get("model_uid") not in (None, uid):
        print("[Resume] Model UID mismatch; re-capturing cleanly.", flush=True)
        return {}

    cached_cal = cache_obj.get("calibration")
    if not isinstance(cached_cal, dict) or not _calibration_matches(calibration, cached_cal, tol=1e-5):
        print("[Resume] Calibration mismatch (>1e-5); re-capturing cleanly.", flush=True)
        return {}

    by_fname: dict[str, dict[str, Any]] = {}
    for fr in meta_obj.get("frames", []):
        if isinstance(fr, dict) and isinstance(fr.get("file"), str):
            by_fname[fr["file"]] = fr
    return by_fname


def capture_lowpoly_city_56(url: str, out_dir: Path, res: int, resume: bool = True) -> int:
    """Run auto-calibrated 56-view Lowpoly City RGBA capture and save metadata + contact sheets."""
    if res < 64:
        raise ValueError(f"--res must be >= 64, got {res}")

    t0 = time.perf_counter()
    cap_dir = out_dir / f"capture_{res}"
    img_dir = cap_dir / "images"
    gt_dir = out_dir / "gt_eval"
    cache_dir = out_dir / "_browser_cache"
    for d in (out_dir, cap_dir, img_dir, gt_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    uid, slug = extract_model_info(url)
    html = build_viewer_html(uid=uid, transparent=False)

    print("=" * 72, flush=True)
    print(f"[Capture] Lowpoly City 56-View Anti-Occlusion RGBA ({res}x{res}) -> {img_dir}", flush=True)
    print(f"  Model  : {slug} ({uid})", flush=True)
    print(f"  URL    : {url}", flush=True)
    print(f"  Resume : {resume}", flush=True)
    print("=" * 72, flush=True)

    with LocalHTMLServer(html) as srv:
        with sync_playwright() as pw:
            context = launch_persistent_viewer_context(pw, cache_dir)
            try:
                page = context.pages[0] if context.pages else context.new_page()
                setup_sketchfab_scene(page, srv.port)

                cam_init = sf_get_camera(page)
                fov_deg = sf_get_fov(page)
                pos0 = np.asarray(cam_init["position"], dtype=np.float64)
                target0 = np.asarray(cam_init["target"], dtype=np.float64)
                rel0 = pos0 - target0
                radius0 = max(float(np.linalg.norm(rel0)), 1e-3)
                base_az_rad = math.atan2(float(rel0[1]), float(rel0[0]))
                print(
                    f"[Init] base_az={math.degrees(base_az_rad):.2f} deg, fov_y={fov_deg:.4f} deg, "
                    f"radius0={radius0:.4f}, target0={np.round(target0, 4).tolist()}",
                    flush=True,
                )

                matte_env = enter_matte_mode(page)
                corner_diff_max = matte_env.get("corner_diff_max")
                assert corner_diff_max is not None and float(corner_diff_max) >= 245.0, (
                    f"Dual-background matte failed verification (corner_diff_max={corner_diff_max}): {matte_env}"
                )

                fullbody_report = calibrate_fullbody(
                    page,
                    target0,
                    radius0,
                    base_az_rad,
                    fov_deg,
                    elevations=[52.0, 28.0, 14.0, -12.0],
                    resolutions=[(res, res)],
                    margin=0.05,
                    settle=0.22,
                )
                full_target = [float(x) for x in fullbody_report["target"]]
                full_radius = float(fullbody_report["base_radius"])
                print(
                    f"[Fullbody] full_target={np.round(full_target, 4).tolist()}, "
                    f"full_radius={full_radius:.4f}, fit_ratio={fullbody_report.get('final_fit_ratio', 0.0):.4f}",
                    flush=True,
                )

                deck_res = calibrate_city_deck(
                    page,
                    np.asarray(full_target, dtype=np.float64),
                    full_radius,
                    base_az_rad,
                    fov_deg,
                    settle=0.22,
                    probe_w=384,
                )
                deck_target, island_radius, closeup_radius, q_off, deck_report = _unpack_city_deck_result(deck_res)
                print(
                    f"[DeckCal] deck_target={np.round(deck_target, 4).tolist()}, "
                    f"island_radius={island_radius:.4f}, closeup_radius={closeup_radius:.4f}, q_off={q_off}",
                    flush=True,
                )

                calibration: dict[str, Any] = _to_jsonable(
                    {
                        "full_target": full_target,
                        "full_radius": full_radius,
                        "deck_target": deck_target,
                        "island_radius": island_radius,
                        "closeup_radius": closeup_radius,
                        "q_off": q_off,
                        "base_az_rad": float(base_az_rad),
                        "fov_deg": float(fov_deg),
                        "fullbody_report": fullbody_report,
                        "deck_report": deck_report,
                    }
                )

                specs = build_lowpoly_city_56_plan(
                    full_target=full_target,
                    full_radius=full_radius,
                    deck_target=deck_target,
                    island_radius=island_radius,
                    closeup_radius=closeup_radius,
                    base_az_rad=float(base_az_rad),
                )
                assert len(specs) == 56, f"Expected 56 camera views from plan, got {len(specs)}"

                cal_cache_path = cap_dir / "calibration_cache.json"
                cap_meta_path = cap_dir / "cameras_meta.json"
                gt_meta_path = gt_dir / "cameras_meta.json"

                resumable_frames: dict[str, dict[str, Any]] = {}
                if resume:
                    resumable_frames = _load_resumable_frames(
                        cal_cache_path, cap_meta_path, uid=uid, res=res, calibration=calibration
                    )
                    if resumable_frames:
                        print(f"[Resume] Cache matched; found {len(resumable_frames)} recorded frames.", flush=True)

                cal_cache_payload = {
                    "model_uid": uid,
                    "source_url": url,
                    "res": res,
                    "calibration": calibration,
                }
                cal_cache_path.write_text(json.dumps(cal_cache_payload, indent=2), encoding="utf-8")

                sf_set_bg_color(page, [1.0, 1.0, 1.0])
                time.sleep(0.22)
                cur_bg = "w"

                frames: list[dict[str, Any]] = []
                img_paths: list[Path] = []
                skipped_count = 0
                captured_count = 0

                fovy_init_rad = math.radians(fov_deg)
                fl_init = (res * 0.5) / math.tan(fovy_init_rad * 0.5)

                def _build_meta_obj(cur_frames: list[dict[str, Any]]) -> dict[str, Any]:
                    return {
                        "model_uid": uid,
                        "source_url": url,
                        "method": "lowpoly_city_56_anti_occlusion",
                        "resolution": [res, res],
                        "res_w": res,
                        "res_h": res,
                        "fov_y_deg": fov_deg,
                        "fl_x": fl_init,
                        "fl_y": fl_init,
                        "cx": res * 0.5,
                        "cy": res * 0.5,
                        "initial_camera": cam_init,
                        "alpha_matte": True,
                        "matte_env": matte_env,
                        "calibration": calibration,
                        "frames": cur_frames,
                    }

                for idx, sp in enumerate(specs):
                    fname = str(sp["fname"])
                    out_p = img_dir / fname
                    view_index = int(sp.get("view_index", idx))

                    cached_fr = resumable_frames.get(fname) if resume else None
                    if cached_fr is not None and _is_valid_rgba_png(out_p, res):
                        fr = dict(cached_fr)
                        fr["view_index"] = view_index
                        fr["file"] = fname
                        fr["file_path"] = f"images/{fname}"
                        frames.append(fr)
                        img_paths.append(out_p)
                        skipped_count += 1
                        print(
                            f"  [{idx + 1:02d}/56] SKIP {fname:44s} fg={fr.get('alpha_fg_pct', 0.0):5.2f}%",
                            flush=True,
                        )
                        continue

                    eye_req = [float(x) for x in sp["eye"]]
                    tgt_req = [float(x) for x in sp["target"]]
                    sf_set_camera(page, eye_req, tgt_req, 0.0)
                    time.sleep(0.28)

                    cam_now = sf_get_camera(page)
                    fov_now = sf_get_fov(page)
                    mats = compute_camera_matrices(cam_now["position"], cam_now["target"])

                    if cur_bg == "w":
                        img_w = sf_grab_rgb(page, res, res)
                        sf_set_bg_color(page, [0.0, 0.0, 0.0])
                        time.sleep(0.26)
                        img_b = sf_grab_rgb(page, res, res)
                        cur_bg = "b"
                    else:
                        img_b = sf_grab_rgb(page, res, res)
                        sf_set_bg_color(page, [1.0, 1.0, 1.0])
                        time.sleep(0.26)
                        img_w = sf_grab_rgb(page, res, res)
                        cur_bg = "w"

                    rgba = dual_background_matte(img_b, img_w, shadow_alpha_cutoff=0.22)
                    Image.fromarray(rgba, "RGBA").save(out_p, compress_level=1)
                    img_paths.append(out_p)
                    captured_count += 1

                    a01 = rgba[..., 3].astype(np.float32) * (1.0 / 255.0)
                    bb = alpha_bbox(a01)
                    margins = (
                        [
                            round(bb[0] / res, 4),
                            round(1.0 - bb[2] / res, 4),
                            round(bb[1] / res, 4),
                            round(1.0 - bb[3] / res, 4),
                        ]
                        if bb is not None
                        else None
                    )
                    alpha_fg_pct = round(float((a01 > 0.1).mean()) * 100.0, 3)

                    fovy_rad = math.radians(fov_now)
                    fl_y = (res * 0.5) / math.tan(fovy_rad * 0.5)
                    fovx_rad = 2.0 * math.atan((res * 0.5) / fl_y)

                    fr = {
                        "view_index": view_index,
                        "file": fname,
                        "file_path": f"images/{fname}",
                        "group": str(sp["group"]),
                        "tier_label": str(sp["tier_label"]),
                        "is_full_view": bool(sp["is_full_view"]),
                        "zone": str(sp["zone"]),
                        "elev_deg": round(float(sp["elev_deg"]), 3),
                        "az_deg": round(float(sp["az_deg"]), 3),
                        "radius": round(float(sp["radius"]), 6),
                        "width": res,
                        "height": res,
                        "fovy_deg": fov_now,
                        "fovx_deg": math.degrees(fovx_rad),
                        "fl_x": fl_y,
                        "fl_y": fl_y,
                        "cx": res * 0.5,
                        "cy": res * 0.5,
                        "eye": cam_now["position"],
                        "target": cam_now["target"],
                        "c2w_opengl": mats["c2w_opengl"],
                        "transform_matrix": mats["c2w_opengl"],
                        "c2w_colmap": mats["c2w_colmap"],
                        "w2c_colmap_R": mats["w2c_colmap_R"],
                        "w2c_colmap_t": mats["w2c_colmap_t"],
                        "alpha_fg_pct": alpha_fg_pct,
                        "alpha_margins_lrtb": margins,
                    }
                    frames.append(fr)
                    cap_meta_path.write_text(
                        json.dumps(_to_jsonable(_build_meta_obj(frames)), indent=2),
                        encoding="utf-8",
                    )

                    print(
                        f"  [{idx + 1:02d}/56] {fname:44s} r={float(sp['radius']):.3f}m "
                        f"fg={alpha_fg_pct:5.2f}% margins={margins}",
                        flush=True,
                    )

                meta_obj = _build_meta_obj(frames)
                meta_text = json.dumps(_to_jsonable(meta_obj), indent=2)
                cap_meta_path.write_text(meta_text, encoding="utf-8")
                gt_meta_path.write_text(meta_text, encoding="utf-8")

                full_paths = [p for fr, p in zip(frames, img_paths) if fr.get("is_full_view")]
                closeup_paths = [p for fr, p in zip(frames, img_paths) if not fr.get("is_full_view")]
                if len(full_paths) != 36 or len(closeup_paths) != 20:
                    full_paths = img_paths[:36]
                    closeup_paths = img_paths[36:]

                p_full = cap_dir / "preview_full_overview_36.png"
                p_close = cap_dir / "preview_closeup_20.png"
                p_all = cap_dir / "preview_all_56.png"
                build_preview_grid(full_paths, p_full, cols=6, thumb_w=320)
                build_preview_grid(closeup_paths, p_close, cols=5, thumb_w=360)
                build_preview_grid(img_paths, p_all, cols=8, thumb_w=260)
            finally:
                context.close()

    elapsed = time.perf_counter() - t0
    print("=" * 72, flush=True)
    print(
        f"[DONE] 56-view {res}x{res} RGBA capture finished in {elapsed:.1f}s "
        f"(captured={captured_count}, resumed={skipped_count})",
        flush=True,
    )
    print(f"  Images dir         : {img_dir}", flush=True)
    print(f"  Capture meta       : {cap_dir / 'cameras_meta.json'}", flush=True)
    print(f"  GT eval meta       : {gt_dir / 'cameras_meta.json'}", flush=True)
    print(f"  Preview full (36)  : {cap_dir / 'preview_full_overview_36.png'}", flush=True)
    print(f"  Preview close (20) : {cap_dir / 'preview_closeup_20.png'}", flush=True)
    print(f"  Preview all (56)   : {cap_dir / 'preview_all_56.png'}", flush=True)
    print("=" * 72, flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="56-View Anti-Occlusion Multi-Scale RGBA Capture for Sketchfab Lowpoly City."
    )
    parser.add_argument(
        "--url",
        type=str,
        default=DEFAULT_URL,
        help="Sketchfab model URL or 32-char UID.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=DEFAULT_OUT_DIR,
        help="Output pipeline directory.",
    )
    parser.add_argument(
        "--res",
        type=int,
        default=1536,
        help="Square output image resolution in pixels (default: 1536).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable resume cache and re-capture all 56 views cleanly.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return capture_lowpoly_city_56(
        url=args.url,
        out_dir=Path(args.out_dir).resolve(),
        res=args.res,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    raise SystemExit(main())
