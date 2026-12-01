#!/usr/bin/env python3
"""
Targeted Under-Cloud Recapture for the 6 cloud-occluded Tier E close-up views
(view_index: 37, 42, 46, 47, 48, 55) of Lowpoly City.

For each target view:
  1. Keeps the exact zone `target` and `base_az_rad` from `cameras_meta.json`.
  2. Probes fast 256x256 black-background renders at under-cloud elevations
     (19-25 deg) and small azimuth nudges (+/-14, +/-24 deg) to find a pose
     with minimal cloud occlusion and strong city-deck coverage.
  3. Re-captures the winning pose at full 1536x1536 RGBA via dual-background
     matting, replaces the old PNG if filename changed, updates both
     `capture_1536/cameras_meta.json` and `gt_eval/cameras_meta.json`, and
     regenerates `preview_closeup_20.png` and `preview_all_56.png`.
"""

from __future__ import annotations

import argparse
import importlib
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

import cv2
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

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
    compute_camera_matrices,
    dual_background_matte,
    enter_matte_mode,
    orbit_eye,
    sf_grab_rgb,
    sf_set_bg_color,
    sf_set_camera,
)

_cap_mod = importlib.import_module("00_capture_lowpoly_city_56")
_to_jsonable = _cap_mod._to_jsonable
launch_persistent_viewer_context = _cap_mod.launch_persistent_viewer_context
setup_sketchfab_scene = _cap_mod.setup_sketchfab_scene
sf_get_camera = _cap_mod.sf_get_camera
sf_get_fov = _cap_mod.sf_get_fov

DEFAULT_OUT_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline")
TARGET_INDICES = [37, 42, 46, 47, 48, 55]


def measure_cloud_and_fg_on_black(img_rgb: np.ndarray, min_blob_px: int) -> tuple[float, float]:
    """Return (cloud_frame_pct, fg_pct) from an RGB float32 image rendered on [0,0,0] black."""
    mx = img_rgb.max(axis=-1)
    mn = img_rgb.min(axis=-1)
    sat = (mx - mn) / np.maximum(mx, 1.0)
    fg_mask = mx > 12.0
    cloud_cand = fg_mask & (mx > 170.0) & (sat < 0.07)

    num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(cloud_cand.astype(np.uint8), connectivity=8)
    big_cloud_px = sum(
        int(stats[i, cv2.CC_STAT_AREA])
        for i in range(1, num_lbl)
        if stats[i, cv2.CC_STAT_AREA] >= min_blob_px
    )
    total_px = float(img_rgb.shape[0] * img_rgb.shape[1])
    return (100.0 * big_cloud_px / total_px), (100.0 * float(fg_mask.sum()) / total_px)


def measure_cloud_and_fg_rgba(rgba: np.ndarray, min_blob_px: int = 4000) -> tuple[float, float]:
    """Return (cloud_frame_pct, fg_pct) from a full-res RGBA uint8 array."""
    rgb = rgba[..., :3].astype(np.float32)
    a = rgba[..., 3] > 200
    mx = rgb.max(axis=-1)
    mn = rgb.min(axis=-1)
    sat = (mx - mn) / np.maximum(mx, 1.0)
    cloud_cand = a & (mx > 170.0) & (sat < 0.07)

    num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(cloud_cand.astype(np.uint8), connectivity=8)
    big_cloud_px = sum(
        int(stats[i, cv2.CC_STAT_AREA])
        for i in range(1, num_lbl)
        if stats[i, cv2.CC_STAT_AREA] >= min_blob_px
    )
    total_px = float(rgba.shape[0] * rgba.shape[1])
    return (100.0 * big_cloud_px / total_px), (100.0 * float(a.sum()) / total_px)


def build_candidate_poses(base_elev: float, base_az: float, base_radius: float) -> list[tuple[float, float, float]]:
    """Ordered list of (elev_deg, az_deg, radius) candidates dropping underneath the cloud layer."""
    cands: list[tuple[float, float, float]] = []
    for elev in (21.5, 19.0, 24.5):
        for d_az in (0.0, -14.0, 14.0, -24.0, 24.0):
            cands.append((elev, (base_az + d_az) % 360.0, base_radius))
    # Closer under-cloud fallback if all outer poses see edge clouds
    for elev in (19.0, 22.0):
        for d_az in (0.0, -18.0, 18.0):
            cands.append((elev, (base_az + d_az) % 360.0, base_radius * 0.88))
    return cands


def main() -> int:
    parser = argparse.ArgumentParser(description="Re-capture 6 cloud-occluded close-up views under the cloud ceiling.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--res", type=int, default=1536)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    res: int = args.res
    cap_dir = out_dir / f"capture_{res}"
    img_dir = cap_dir / "images"
    cap_meta_path = cap_dir / "cameras_meta.json"
    gt_meta_path = out_dir / "gt_eval" / "cameras_meta.json"
    cache_dir = out_dir / "_browser_cache"

    meta = json.loads(cap_meta_path.read_text(encoding="utf-8"))
    frames: list[dict[str, Any]] = meta["frames"]
    cal = meta["calibration"]
    uid = str(meta["model_uid"])
    base_az_rad = float(cal["base_az_rad"])
    closeup_radius = float(cal["closeup_radius"])

    t0 = time.perf_counter()
    html = build_viewer_html(uid=uid, transparent=False)

    print("=" * 72, flush=True)
    print(f"[Recapture-6] Probing & recapturing views {TARGET_INDICES} ({res}x{res} RGBA)", flush=True)
    print("=" * 72, flush=True)

    probe_w = 256
    # Scale 4000 px at 1536x1536 -> ~111 px at 256x256
    probe_min_blob = max(90, int(round(4000.0 * (probe_w / float(res)) ** 2)))

    before_after: list[dict[str, Any]] = []

    with LocalHTMLServer(html) as srv:
        with sync_playwright() as pw:
            context = launch_persistent_viewer_context(pw, cache_dir)
            try:
                page = context.pages[0] if context.pages else context.new_page()
                setup_sketchfab_scene(page, srv.port)
                matte_env = enter_matte_mode(page)
                if float(matte_env.get("corner_diff_max") or 0.0) < 245.0:
                    raise RuntimeError(f"enter_matte_mode failed: {matte_env}")

                for idx in TARGET_INDICES:
                    fr_old = frames[idx]
                    old_file = str(fr_old["file"])
                    old_path = img_dir / old_file
                    old_cloud_pct, _ = measure_cloud_and_fg_rgba(np.asarray(Image.open(old_path)))

                    zone = str(fr_old["zone"])
                    target = np.asarray(fr_old["target"], dtype=np.float64)
                    orig_elev = float(fr_old["elev_deg"])
                    orig_az = float(fr_old["az_deg"])
                    orig_r = float(fr_old.get("radius", closeup_radius))

                    print(f"\n[View {idx:03d}] zone={zone} old=(el={orig_elev:+.1f}, az={orig_az:.1f}, cloud={old_cloud_pct:.2f}%)", flush=True)

                    # Fast probe on pure black background [0,0,0]
                    sf_set_bg_color(page, [0.0, 0.0, 0.0])
                    time.sleep(0.22)

                    cands = build_candidate_poses(orig_elev, orig_az, orig_r)
                    best: tuple[float, float, float, float, float] | None = None  # (score, cloud_pct, fg_pct, el, az, r)
                    best_tuple: tuple[float, float, float, float, float] | None = None

                    for ci, (el_c, az_c, r_c) in enumerate(cands):
                        phi = base_az_rad + math.radians(az_c)
                        eye = orbit_eye(target, r_c, phi, el_c)
                        sf_set_camera(page, eye, target.tolist(), 0.0)
                        time.sleep(0.18)
                        rgb_probe = sf_grab_rgb(page, probe_w, probe_w)
                        c_pct, fg_pct = measure_cloud_and_fg_on_black(rgb_probe, probe_min_blob)
                        # Penalize low fg_pct below 52%, otherwise minimize cloud_pct
                        penalty = max(0.0, 52.0 - fg_pct) * 2.0
                        score = c_pct + penalty
                        print(f"  probe {ci+1:02d}: el={el_c:+5.1f} az={az_c:5.1f} r={r_c:7.1f} -> cloud={c_pct:5.2f}% fg={fg_pct:5.1f}%", flush=True)
                        if best_tuple is None or score < best_tuple[0]:
                            best_tuple = (score, c_pct, fg_pct, el_c, az_c, r_c)
                        if c_pct <= 0.35 and fg_pct >= 56.0:
                            print("  -> Early-stop: clean under-cloud view found!", flush=True)
                            break

                    assert best_tuple is not None
                    _, best_probe_cloud, best_probe_fg, el_new, az_new, r_new = best_tuple
                    phi_new = base_az_rad + math.radians(az_new)
                    eye_new = orbit_eye(target, r_new, phi_new, el_new)

                    # Full 1536x1536 dual-background capture (currently on black bg)
                    sf_set_camera(page, eye_new, target.tolist(), 0.0)
                    time.sleep(0.28)
                    cam_now = sf_get_camera(page)
                    fov_now = sf_get_fov(page)
                    mats = compute_camera_matrices(cam_now["position"], cam_now["target"])

                    img_b = sf_grab_rgb(page, res, res)
                    sf_set_bg_color(page, [1.0, 1.0, 1.0])
                    time.sleep(0.26)
                    img_w = sf_grab_rgb(page, res, res)

                    rgba = dual_background_matte(img_b, img_w, shadow_alpha_cutoff=0.22)
                    new_cloud_pct, _ = measure_cloud_and_fg_rgba(rgba)

                    fname_new = f"view_{idx:03d}_tierE_closeup_{zone}_el{int(round(el_new)):+03d}_az{int(round(az_new)) % 360:03d}.png"
                    out_p = img_dir / fname_new
                    Image.fromarray(rgba, "RGBA").save(out_p, compress_level=1)
                    if old_file != fname_new and old_path.is_file():
                        old_path.unlink()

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

                    frames[idx] = {
                        "view_index": idx,
                        "file": fname_new,
                        "file_path": f"images/{fname_new}",
                        "group": "tierE_closeup",
                        "tier_label": "Tier E Close-Up",
                        "is_full_view": False,
                        "zone": zone,
                        "elev_deg": round(float(el_new), 3),
                        "az_deg": round(float(az_new), 3),
                        "radius": round(float(r_new), 6),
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

                    before_after.append(
                        {
                            "view_index": idx,
                            "zone": zone,
                            "old_file": old_file,
                            "old_elev_deg": orig_elev,
                            "old_az_deg": orig_az,
                            "old_cloud_pct": round(old_cloud_pct, 2),
                            "new_file": fname_new,
                            "new_elev_deg": round(float(el_new), 2),
                            "new_az_deg": round(float(az_new), 2),
                            "new_radius": round(float(r_new), 2),
                            "new_cloud_pct": round(new_cloud_pct, 2),
                            "new_fg_pct": alpha_fg_pct,
                        }
                    )
                    print(
                        f"  [SAVED] {fname_new} | cloud: {old_cloud_pct:.2f}% -> {new_cloud_pct:.2f}% | fg={alpha_fg_pct:.2f}%",
                        flush=True,
                    )
            finally:
                context.close()

    meta["frames"] = frames
    meta_text = json.dumps(_to_jsonable(meta), indent=2)
    cap_meta_path.write_text(meta_text, encoding="utf-8")
    gt_meta_path.write_text(meta_text, encoding="utf-8")
    (out_dir / "recapture_6_summary.json").write_text(
        json.dumps({"replaced": before_after}, indent=2), encoding="utf-8"
    )

    all_paths = [img_dir / str(fr["file"]) for fr in frames]
    closeup_paths = [img_dir / str(fr["file"]) for fr in frames if not fr.get("is_full_view")]
    build_preview_grid(closeup_paths, cap_dir / "preview_closeup_20.png", cols=5, thumb_w=360)
    build_preview_grid(all_paths, cap_dir / "preview_all_56.png", cols=8, thumb_w=260)

    elapsed = time.perf_counter() - t0
    print("=" * 72, flush=True)
    print(f"[DONE] Recaptured 6 views cleanly in {elapsed:.1f}s!", flush=True)
    print("=" * 72, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
