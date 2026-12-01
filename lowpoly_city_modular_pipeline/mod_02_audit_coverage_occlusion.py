"""
Module 02: Capture Integrity, Anti-Occlusion & 3D Deck Coverage Audit.

Reads `capture_{res}/cameras_meta.json` and verifies all 56 RGBA PNG captures,
clean alpha matting, zero full-view clipping, 3D city-deck point coverage,
4-quadrant compass anti-occlusion, elevation span, and close-up pixel density
boost. Writes `capture_audit_report.json` and renders a 2x2 high-DPI Matplotlib
figure `coverage_and_camera_rig_report.png`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image


EXPECTED_NUM_FRAMES = 56
STANDARD_TIERS = (
    "tierA_mid",
    "tierB_low",
    "tierC_high",
    "tierD_rim",
    "tierE_closeup",
)
TIER_DISPLAY = {
    "tierA_mid": "A: Mid",
    "tierB_low": "B: Low",
    "tierC_high": "C: High",
    "tierD_rim": "D: Rim",
    "tierE_closeup": "E: Close-Up",
}
TIER_COLORS = {
    "tierA_mid": "#3fb950",
    "tierB_low": "#f0883e",
    "tierC_high": "#58a6ff",
    "tierD_rim": "#bc8cff",
    "tierE_closeup": "#ff7b72",
}
TIER_MARKERS = {
    "tierA_mid": "o",
    "tierB_low": "^",
    "tierC_high": "D",
    "tierD_rim": "s",
    "tierE_closeup": "*",
}


def load_cameras_meta(meta_path: Path) -> dict[str, Any]:
    """Load and validate cameras_meta.json."""
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing cameras_meta.json: {meta_path}")
    with meta_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("frames"), list):
        raise ValueError(f"Invalid cameras_meta.json schema in {meta_path}")
    return data


def _find_nested_key(mapping: dict[str, Any], key: str) -> Any:
    if key in mapping and mapping[key] is not None:
        return mapping[key]
    for container_key in (
        "deck_geometry",
        "scene_geometry",
        "rig_config",
        "rig_meta",
        "calibration",
        "auto_fullbody",
        "initial_camera",
    ):
        sub = mapping.get(container_key)
        if isinstance(sub, dict) and key in sub and sub[key] is not None:
            return sub[key]
    return None


def frame_eye_world(frame: dict[str, Any]) -> np.ndarray:
    """Return camera center in world coordinates, reconstructing from R, t if needed."""
    if "eye" in frame and frame["eye"] is not None:
        return np.asarray(frame["eye"], dtype=np.float64)
    R = np.asarray(frame["w2c_colmap_R"], dtype=np.float64)
    t = np.asarray(frame["w2c_colmap_t"], dtype=np.float64)
    return -R.T @ t


def extract_deck_geometry(
    meta: dict[str, Any], frames: list[dict[str, Any]]
) -> tuple[np.ndarray, float]:
    """Extract (deck_target[3], island_radius) from cameras_meta.json with safe fallback."""
    raw_target = _find_nested_key(meta, "deck_target")
    raw_radius = _find_nested_key(meta, "island_radius")

    if raw_target is not None:
        deck_target = np.asarray(raw_target, dtype=np.float64).reshape(3)
    else:
        targets = [
            np.asarray(fr["target"], dtype=np.float64)
            for fr in frames
            if "target" in fr and fr["target"] is not None
        ]
        deck_target = (
            np.median(np.stack(targets, axis=0), axis=0)
            if targets
            else np.zeros(3, dtype=np.float64)
        )

    if raw_radius is not None:
        island_radius = float(raw_radius)
    else:
        eyes = np.stack([frame_eye_world(fr) for fr in frames], axis=0)
        dists = np.linalg.norm(eyes[:, :2] - deck_target[:2], axis=1)
        island_radius = float(np.median(dists) * 0.35) if len(dists) else 1.0

    if island_radius <= 0.0:
        raise ValueError(f"island_radius must be positive, got {island_radius}")
    return deck_target, island_radius


def infer_tier_and_full_flag(frame: dict[str, Any]) -> tuple[str, bool]:
    """Resolve frame tier name and is_full_view boolean."""
    tier = str(frame.get("group") or frame.get("tier") or "unknown")
    if "is_full_view" in frame and frame["is_full_view"] is not None:
        is_full = bool(frame["is_full_view"])
    else:
        is_full = not tier.lower().startswith("tiere") and "closeup" not in tier.lower()
    return tier, is_full


def _resolve_frame_image_path(capture_dir: Path, file_path_str: str) -> Path:
    rel = Path(file_path_str)
    if rel.is_absolute():
        return rel
    candidate = capture_dir / rel
    if candidate.exists():
        return candidate
    return capture_dir / "images" / rel.name


def _compute_alpha_margins_lrtb(alpha: np.ndarray, thr: int = 25) -> list[float] | None:
    """Compute [left, right, top, bottom] normalized margins of foreground alpha bbox."""
    h, w = alpha.shape
    mask = alpha > thr
    if not mask.any():
        mask = alpha > 0
        if not mask.any():
            return None
    ys = np.where(mask.any(axis=1))[0]
    xs = np.where(mask.any(axis=0))[0]
    return [
        float(xs[0] / w),
        float(1.0 - (xs[-1] + 1) / w),
        float(ys[0] / h),
        float(1.0 - (ys[-1] + 1) / h),
    ]


def audit_images(
    frames: list[dict[str, Any]], capture_dir: Path, res: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verify 56 PNG frames: presence, size, RGBA mode, non-blank, corner alpha=0, margins."""
    images_dir = capture_dir / "images"
    issues: list[str] = []

    if len(frames) != EXPECTED_NUM_FRAMES:
        issues.append(
            f"Expected {EXPECTED_NUM_FRAMES} frames in cameras_meta.json, found {len(frames)}"
        )

    if not images_dir.is_dir():
        issues.append(f"Images directory not found: {images_dir}")

    missing_images = 0
    bad_size_count = 0
    bad_mode_count = 0
    blank_count = 0
    clipped_full_views = 0
    corner_alpha_max = 0
    full_corner_alpha_max = 0
    frames_audit: list[dict[str, Any]] = []

    for idx, fr in enumerate(frames):
        tier, is_full = infer_tier_and_full_flag(fr)
        file_rel = str(fr.get("file_path") or f"images/view_{idx:03d}.png")
        img_path = _resolve_frame_image_path(capture_dir, file_rel)

        rec: dict[str, Any] = {
            "view_index": int(fr.get("view_index", idx)),
            "file_path": file_rel,
            "resolved_path": str(img_path),
            "tier": tier,
            "is_full_view": is_full,
            "exists": False,
            "size": None,
            "mode": None,
            "alpha_fg_pct": 0.0,
            "corner_alpha_max": None,
            "alpha_margins_lrtb": None,
            "min_margin_lrtb": None,
            "clipped": False,
        }

        if not img_path.is_file():
            missing_images += 1
            issues.append(f"Missing image [{idx}]: {img_path}")
            frames_audit.append(rec)
            continue

        rec["exists"] = True
        try:
            with Image.open(img_path) as im:
                rec["size"] = [int(im.size[0]), int(im.size[1])]
                rec["mode"] = str(im.mode)
                if im.size != (res, res):
                    bad_size_count += 1
                    issues.append(
                        f"Wrong size [{file_rel}]: got {im.size}, expected {(res, res)}"
                    )
                if im.mode != "RGBA":
                    bad_mode_count += 1
                    issues.append(f"Wrong mode [{file_rel}]: got {im.mode}, expected RGBA")
                    frames_audit.append(rec)
                    continue
                arr = np.asarray(im)
        except Exception as exc:
            bad_mode_count += 1
            issues.append(f"Failed reading image [{file_rel}]: {exc}")
            frames_audit.append(rec)
            continue

        alpha = arr[..., 3]
        fg_pct = float(np.mean(alpha > 0) * 100.0)
        rec["alpha_fg_pct"] = round(fg_pct, 4)
        if fg_pct <= 1.0:
            blank_count += 1
            issues.append(f"Blank/low-fg image [{file_rel}]: fg_pct={fg_pct:.3f}%")

        patch = min(16, alpha.shape[0], alpha.shape[1])
        c_max = int(
            max(
                alpha[:patch, :patch].max(),
                alpha[:patch, -patch:].max(),
                alpha[-patch:, :patch].max(),
                alpha[-patch:, -patch:].max(),
            )
        )
        rec["corner_alpha_max"] = c_max
        corner_alpha_max = max(corner_alpha_max, c_max)
        if is_full:
            full_corner_alpha_max = max(full_corner_alpha_max, c_max)
            if c_max > 0:
                issues.append(
                    f"Non-zero corner alpha in full view [{file_rel}]: 16x16 corner max_alpha={c_max}"
                )

        margins = _compute_alpha_margins_lrtb(alpha, thr=25)
        if margins is not None:
            rec["alpha_margins_lrtb"] = [round(m, 5) for m in margins]
            min_m = float(min(margins))
            rec["min_margin_lrtb"] = round(min_m, 5)
            if is_full and min_m <= 0.0:
                clipped_full_views += 1
                rec["clipped"] = True
                issues.append(
                    f"Clipped full view [{file_rel}]: min_margin_lrtb={min_m:.5f}"
                )
        else:
            if is_full:
                clipped_full_views += 1
                rec["clipped"] = True
                issues.append(f"Empty foreground in full view [{file_rel}]")

        frames_audit.append(rec)

    passed = (
        len(frames) == EXPECTED_NUM_FRAMES
        and missing_images == 0
        and bad_size_count == 0
        and bad_mode_count == 0
        and blank_count == 0
        and clipped_full_views == 0
        and full_corner_alpha_max == 0
    )

    integrity = {
        "passed": bool(passed),
        "expected_frames": EXPECTED_NUM_FRAMES,
        "actual_frames": len(frames),
        "exact_56_frames": len(frames) == EXPECTED_NUM_FRAMES,
        "missing_images": missing_images,
        "bad_size_count": bad_size_count,
        "bad_mode_count": bad_mode_count,
        "blank_count": blank_count,
        "clipped_full_views": clipped_full_views,
        "corner_alpha_max": full_corner_alpha_max,
        "closeup_corner_alpha_max": corner_alpha_max,
        "issues": issues,
    }
    return frames_audit, integrity


def sample_city_deck_grid(
    deck_target: np.ndarray,
    island_radius: float,
    grid_n: int = 39,
    radius_frac: float = 0.95,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Sample ~1,200 uniform points inside r <= 0.95 * island_radius at z = deck_target[2]."""
    sample_r = radius_frac * island_radius
    offsets = (((np.arange(grid_n, dtype=np.float64) + 0.5) / grid_n) * 2.0 - 1.0) * sample_r
    xs = deck_target[0] + offsets
    ys = deck_target[1] + offsets
    gx, gy = np.meshgrid(xs, ys)
    dx = gx - deck_target[0]
    dy = gy - deck_target[1]
    circle_mask = (dx * dx + dy * dy) <= (sample_r * sample_r + 1e-12)

    pts_x = gx[circle_mask]
    pts_y = gy[circle_mask]
    pts_z = np.full_like(pts_x, deck_target[2])
    points_world = np.stack([pts_x, pts_y, pts_z], axis=1)

    cell_half = sample_r / grid_n
    extent = [
        float(xs[0] - cell_half),
        float(xs[-1] + cell_half),
        float(ys[0] - cell_half),
        float(ys[-1] + cell_half),
    ]
    grid_meta = {
        "grid_n": grid_n,
        "circle_mask": circle_mask,
        "extent": extent,
        "sample_radius": float(sample_r),
    }
    return points_world, grid_meta


def _project_points_to_camera(
    points_world: np.ndarray, frame: dict[str, Any], meta: dict[str, Any], res: int
) -> dict[str, np.ndarray]:
    """Project (N, 3) world points into a COLMAP camera frame."""
    R = np.asarray(frame["w2c_colmap_R"], dtype=np.float64)
    t = np.asarray(frame["w2c_colmap_t"], dtype=np.float64)
    eye = frame_eye_world(frame)

    w = float(frame.get("width") or res)
    h = float(frame.get("height") or res)
    fl_x = float(frame.get("fl_x") or meta.get("fl_x"))
    fl_y = float(frame.get("fl_y") or meta.get("fl_y") or fl_x)
    cx = float(frame.get("cx") if frame.get("cx") is not None else w * 0.5)
    cy = float(frame.get("cy") if frame.get("cy") is not None else h * 0.5)

    p_cam = points_world @ R.T + t[None, :]
    z_cam = p_cam[:, 2]
    safe_z = np.where(z_cam > 1e-6, z_cam, 1e-6)
    u = fl_x * (p_cam[:, 0] / safe_z) + cx
    v = fl_y * (p_cam[:, 1] / safe_z) + cy

    in_frame = (
        (z_cam > 0.1)
        & (u >= 8.0)
        & (u <= w - 8.0)
        & (v >= 8.0)
        & (v <= h - 8.0)
    )

    vec_p2c = eye[None, :] - points_world
    horiz = np.hypot(vec_p2c[:, 0], vec_p2c[:, 1])
    elev_deg = np.degrees(np.arctan2(vec_p2c[:, 2], horiz))
    az_deg = np.degrees(np.arctan2(vec_p2c[:, 1], vec_p2c[:, 0])) % 360.0
    px_per_unit = fl_x / safe_z

    return {
        "in_frame": in_frame,
        "obs_elev5": in_frame & (elev_deg > 5.0),
        "elev_deg": elev_deg,
        "az_deg": az_deg,
        "px_per_unit": px_per_unit,
    }


def compute_deck_coverage(
    points_world: np.ndarray,
    grid_meta: dict[str, Any],
    frames: list[dict[str, Any]],
    meta: dict[str, Any],
    deck_target: np.ndarray,
    res: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Compute per-point 3D coverage, compass quadrant anti-occlusion, and px density boost."""
    n_pts = points_world.shape[0]
    n_cams = len(frames)

    obs_elev5 = np.zeros((n_cams, n_pts), dtype=bool)
    obs_all = np.zeros((n_cams, n_pts), dtype=bool)
    elev_mat = np.zeros((n_cams, n_pts), dtype=np.float64)
    az_mat = np.zeros((n_cams, n_pts), dtype=np.float64)
    px_mat = np.zeros((n_cams, n_pts), dtype=np.float64)

    is_full_arr = np.zeros(n_cams, dtype=bool)
    is_rim_arr = np.zeros(n_cams, dtype=bool)
    cam_tiers: list[str] = []

    target_pt = deck_target.reshape(1, 3)
    target_obs_elev5 = np.zeros(n_cams, dtype=bool)
    target_elev = np.zeros(n_cams, dtype=np.float64)
    target_az = np.zeros(n_cams, dtype=np.float64)
    target_px = np.zeros(n_cams, dtype=np.float64)

    for c_idx, fr in enumerate(frames):
        tier, is_full = infer_tier_and_full_flag(fr)
        cam_tiers.append(tier)
        is_full_arr[c_idx] = is_full
        is_rim_arr[c_idx] = tier == "tierD_rim"

        proj = _project_points_to_camera(points_world, fr, meta, res)
        obs_elev5[c_idx] = proj["obs_elev5"]
        obs_all[c_idx] = proj["in_frame"]
        elev_mat[c_idx] = proj["elev_deg"]
        az_mat[c_idx] = proj["az_deg"]
        px_mat[c_idx] = proj["px_per_unit"]

        t_proj = _project_points_to_camera(target_pt, fr, meta, res)
        target_obs_elev5[c_idx] = bool(t_proj["obs_elev5"][0])
        target_elev[c_idx] = float(t_proj["elev_deg"][0])
        target_az[c_idx] = float(t_proj["az_deg"][0])
        target_px[c_idx] = float(t_proj["px_per_unit"][0])

    # Per-point view counts
    total_views = obs_elev5.sum(axis=0).astype(int)
    full_views = (obs_elev5 & is_full_arr[:, None]).sum(axis=0).astype(int)
    closeup_views = (obs_elev5 & (~is_full_arr)[:, None]).sum(axis=0).astype(int)
    total_views_all_incl_rim = obs_all.sum(axis=0).astype(int)
    rim_views_visible = (obs_all & is_rim_arr[:, None]).sum(axis=0).astype(int)

    # Compass quadrants covered (0..90, 90..180, 180..270, 270..360)
    quad_idx = np.clip((az_mat // 90.0).astype(int), 0, 3)
    quad_covered = np.zeros((4, n_pts), dtype=bool)
    for q in range(4):
        quad_covered[q] = (obs_elev5 & (quad_idx == q)).any(axis=0)
    compass_quads = quad_covered.sum(axis=0).astype(int)

    # Elevation span (max_elev - min_elev across observing cameras)
    elev_masked_hi = np.where(obs_elev5, elev_mat, -np.inf)
    elev_masked_lo = np.where(obs_elev5, elev_mat, np.inf)
    elev_span = np.where(
        total_views >= 2,
        elev_masked_hi.max(axis=0) - elev_masked_lo.min(axis=0),
        0.0,
    )

    # Pixel density (px / world_unit)
    full_obs = obs_elev5 & is_full_arr[:, None]
    close_obs = obs_elev5 & (~is_full_arr)[:, None]

    full_px_sum = np.where(full_obs, px_mat, 0.0).sum(axis=0)
    full_mean_px = np.where(full_views > 0, full_px_sum / np.maximum(full_views, 1), np.nan)
    full_peak_px = np.where(
        full_views > 0, np.where(full_obs, px_mat, 0.0).max(axis=0), np.nan
    )
    closeup_peak_px = np.where(
        closeup_views > 0, np.where(close_obs, px_mat, 0.0).max(axis=0), np.nan
    )
    peak_px_per_unit = np.where(
        total_views > 0, np.where(obs_elev5, px_mat, 0.0).max(axis=0), 0.0
    )

    valid_boost = (full_views > 0) & (closeup_views > 0) & (full_mean_px > 0)
    point_boost = np.where(valid_boost, closeup_peak_px / full_mean_px, np.nan)

    if np.any(valid_boost):
        boost_mean = float(np.nanmean(point_boost))
        boost_peak = float(np.nanmax(point_boost))
    else:
        boost_mean = 1.0
        boost_peak = 1.0

    # Deck target metrics
    t_tot = int(target_obs_elev5.sum())
    t_full_mask = target_obs_elev5 & is_full_arr
    t_close_mask = target_obs_elev5 & (~is_full_arr)
    t_quads = len(set(int(min(3, az // 90.0)) for az in target_az[target_obs_elev5]))
    t_elev_span = (
        float(target_elev[target_obs_elev5].max() - target_elev[target_obs_elev5].min())
        if t_tot >= 2
        else 0.0
    )
    t_full_mean_px = float(target_px[t_full_mask].mean()) if t_full_mask.any() else 0.0
    t_close_peak_px = float(target_px[t_close_mask].max()) if t_close_mask.any() else 0.0
    t_peak_px = float(target_px[target_obs_elev5].max()) if t_tot > 0 else 0.0
    t_boost = (
        float(t_close_peak_px / t_full_mean_px)
        if (t_full_mean_px > 0 and t_close_peak_px > 0)
        else 1.0
    )

    # Per-tier pixel density stats across observed deck points
    tier_px_stats: dict[str, dict[str, float]] = {}
    all_tiers = list(STANDARD_TIERS) + [
        t for t in dict.fromkeys(cam_tiers) if t not in STANDARD_TIERS
    ]
    for tier in all_tiers:
        t_mask = np.array([ct == tier for ct in cam_tiers], dtype=bool)
        if not t_mask.any():
            continue
        vis = obs_all[t_mask] if tier == "tierD_rim" else obs_elev5[t_mask]
        vals = px_mat[t_mask][vis]
        if vals.size > 0:
            tier_px_stats[tier] = {
                "mean_px_per_unit": round(float(vals.mean()), 2),
                "peak_px_per_unit": round(float(vals.max()), 2),
            }
        else:
            tier_px_stats[tier] = {
                "mean_px_per_unit": 0.0,
                "peak_px_per_unit": 0.0,
            }

    deck_coverage = {
        "num_deck_points": int(n_pts),
        "min_total_views": int(total_views.min()),
        "mean_total_views": round(float(total_views.mean()), 3),
        "max_total_views": int(total_views.max()),
        "min_full_views": int(full_views.min()),
        "mean_full_views": round(float(full_views.mean()), 3),
        "min_closeup_views": int(closeup_views.min()),
        "mean_closeup_views": round(float(closeup_views.mean()), 3),
        "max_closeup_views": int(closeup_views.max()),
        "pct_points_ge_1_closeup": round(float(np.mean(closeup_views >= 1) * 100.0), 2),
        "min_total_views_incl_rim_all_elev": int(total_views_all_incl_rim.min()),
        "mean_total_views_incl_rim_all_elev": round(
            float(total_views_all_incl_rim.mean()), 3
        ),
        "mean_rim_views_visible": round(float(rim_views_visible.mean()), 3),
        "pct_points_4_compass_quads": round(
            float(np.mean(compass_quads == 4) * 100.0), 2
        ),
        "pct_points_ge_3_compass_quads": round(
            float(np.mean(compass_quads >= 3) * 100.0), 2
        ),
        "min_compass_quads": int(compass_quads.min()),
        "mean_compass_quads": round(float(compass_quads.mean()), 3),
        "mean_elev_span_deg": round(float(elev_span.mean()), 2),
        "min_elev_span_deg": round(float(elev_span.min()), 2),
        "max_elev_span_deg": round(float(elev_span.max()), 2),
        "mean_full_px_per_unit": round(float(np.nanmean(full_mean_px)), 2)
        if np.any(~np.isnan(full_mean_px))
        else 0.0,
        "peak_full_px_per_unit": round(float(np.nanmax(full_peak_px)), 2)
        if np.any(~np.isnan(full_peak_px))
        else 0.0,
        "peak_closeup_px_per_unit": round(float(np.nanmax(closeup_peak_px)), 2)
        if np.any(~np.isnan(closeup_peak_px))
        else 0.0,
        "mean_peak_px_per_unit": round(float(peak_px_per_unit.mean()), 2),
        "pixel_density_boost_mean": round(boost_mean, 3),
        "pixel_density_boost_peak": round(boost_peak, 3),
        "deck_target_metrics": {
            "total_views": t_tot,
            "full_views": int(t_full_mask.sum()),
            "closeup_views": int(t_close_mask.sum()),
            "compass_quadrants_covered": t_quads,
            "elev_span_deg": round(t_elev_span, 2),
            "full_mean_px_per_unit": round(t_full_mean_px, 2),
            "closeup_peak_px_per_unit": round(t_close_peak_px, 2),
            "peak_px_per_unit": round(t_peak_px, 2),
            "pixel_density_boost": round(t_boost, 3),
        },
    }

    # Pack 2D grids for plotting
    grid_n = grid_meta["grid_n"]
    cmask = grid_meta["circle_mask"]

    def _to_grid(vec: np.ndarray) -> np.ndarray:
        arr = np.full((grid_n, grid_n), np.nan, dtype=np.float64)
        arr[cmask] = vec.astype(np.float64)
        return arr

    grid_arrays = {
        "total_views": _to_grid(total_views),
        "closeup_views": _to_grid(closeup_views),
        "compass_quads": _to_grid(compass_quads),
        "elev_span": _to_grid(elev_span),
        "peak_px_per_unit": _to_grid(peak_px_per_unit),
        "points_x": points_world[:, 0],
        "points_y": points_world[:, 1],
        "compass_quads_pts": compass_quads,
    }
    return deck_coverage, grid_arrays, tier_px_stats


def summarize_per_tier(
    frames_audit: list[dict[str, Any]],
    tier_px_stats: dict[str, dict[str, float]],
) -> dict[str, dict[str, Any]]:
    """Aggregate per-tier alpha foreground %, min full-view margin, and pixel density."""
    present_tiers = [r["tier"] for r in frames_audit]
    ordered_tiers = list(STANDARD_TIERS) + [
        t for t in dict.fromkeys(present_tiers) if t not in STANDARD_TIERS
    ]

    summary: dict[str, dict[str, Any]] = {}
    for tier in ordered_tiers:
        recs = [r for r in frames_audit if r["tier"] == tier]
        if not recs:
            summary[tier] = {
                "count": 0,
                "is_full_view": tier != "tierE_closeup",
                "min_alpha_fg_pct": None,
                "mean_alpha_fg_pct": None,
                "max_alpha_fg_pct": None,
                "min_margin_lrtb": None,
                "mean_px_per_unit": 0.0,
                "peak_px_per_unit": 0.0,
            }
            continue

        fg_vals = [float(r["alpha_fg_pct"]) for r in recs if r["exists"]]
        full_margins = [
            float(r["min_margin_lrtb"])
            for r in recs
            if r["is_full_view"] and r["min_margin_lrtb"] is not None
        ]
        is_full_tier = any(bool(r["is_full_view"]) for r in recs)
        px_info = tier_px_stats.get(tier, {})

        summary[tier] = {
            "count": len(recs),
            "is_full_view": is_full_tier,
            "min_alpha_fg_pct": round(min(fg_vals), 3) if fg_vals else None,
            "mean_alpha_fg_pct": round(float(np.mean(fg_vals)), 3) if fg_vals else None,
            "max_alpha_fg_pct": round(max(fg_vals), 3) if fg_vals else None,
            "min_margin_lrtb": round(min(full_margins), 4) if full_margins else None,
            "mean_px_per_unit": px_info.get("mean_px_per_unit", 0.0),
            "peak_px_per_unit": px_info.get("peak_px_per_unit", 0.0),
        }
    return summary


def render_coverage_report_figure(
    out_png: Path,
    res: int,
    deck_target: np.ndarray,
    island_radius: float,
    frames: list[dict[str, Any]],
    per_tier_summary: dict[str, dict[str, Any]],
    deck_cov: dict[str, Any],
    grid_meta: dict[str, Any],
    grid_arrays: dict[str, np.ndarray],
    integrity: dict[str, Any],
) -> None:
    """Render 2x2 high-DPI scientific coverage & camera rig figure."""
    bg_fig = "#0d1117"
    bg_ax = "#161b22"
    fg_txt = "#e6edf3"
    muted_txt = "#8b949e"
    grid_col = "#30363d"

    plt.rcParams.update(
        {
            "figure.facecolor": bg_fig,
            "axes.facecolor": bg_ax,
            "axes.edgecolor": "#484f58",
            "axes.labelcolor": fg_txt,
            "text.color": fg_txt,
            "xtick.color": fg_txt,
            "ytick.color": fg_txt,
            "font.size": 10,
        }
    )

    fig = plt.figure(figsize=(16.5, 12.2), dpi=180, facecolor=bg_fig)
    gs = fig.add_gridspec(2, 2, wspace=0.25, hspace=0.28, top=0.90, bottom=0.07, left=0.06, right=0.95)

    # ------------------------------------------------------------------
    # Top-Left: 3D Camera Rig & Circular City Deck
    # ------------------------------------------------------------------
    ax3d = fig.add_subplot(gs[0, 0], projection="3d", facecolor=bg_ax)
    for pane in (ax3d.xaxis.pane, ax3d.yaxis.pane, ax3d.zaxis.pane):
        pane.set_facecolor((0.086, 0.106, 0.133, 0.95))
        pane.set_edgecolor(grid_col)
    ax3d.grid(True, color=grid_col, linestyle=":", linewidth=0.6)

    theta = np.linspace(0.0, 2.0 * np.pi, 96)
    cx_d, cy_d, cz_d = float(deck_target[0]), float(deck_target[1]), float(deck_target[2])
    deck_x = cx_d + island_radius * np.cos(theta)
    deck_y = cy_d + island_radius * np.sin(theta)
    deck_z = np.full_like(theta, cz_d)

    verts = [list(zip(deck_x, deck_y, deck_z))]
    poly = Poly3DCollection(verts, alpha=0.20, facecolor="#58a6ff", edgecolor="#58a6ff", linewidths=1.5)
    ax3d.add_collection3d(poly)
    ax3d.plot(deck_x, deck_y, deck_z, color="#79c0ff", linewidth=1.8, label="City Deck (R_island)")

    sample_r = grid_meta["sample_radius"]
    ax3d.plot(
        cx_d + sample_r * np.cos(theta),
        cy_d + sample_r * np.sin(theta),
        np.full_like(theta, cz_d),
        color="#8b949e",
        linestyle="--",
        linewidth=1.0,
    )
    ax3d.scatter([cx_d], [cy_d], [cz_d], color="#ffd33d", s=90, marker="*", zorder=10, label="deck_target")

    eyes_all = np.stack([frame_eye_world(fr) for fr in frames], axis=0)
    tiers_all = [infer_tier_and_full_flag(fr)[0] for fr in frames]

    for tier in STANDARD_TIERS:
        idxs = [i for i, t in enumerate(tiers_all) if t == tier]
        if not idxs:
            continue
        pts = eyes_all[idxs]
        col = TIER_COLORS.get(tier, "#ffffff")
        mk = TIER_MARKERS.get(tier, "o")
        sz = 70 if tier == "tierE_closeup" else 42
        ax3d.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],
            c=col,
            marker=mk,
            s=sz,
            edgecolors="#0d1117",
            linewidths=0.5,
            label=f"{TIER_DISPLAY.get(tier, tier)} ({len(idxs)})",
            depthshade=False,
        )
        if tier == "tierE_closeup":
            for i in idxs:
                tgt = np.asarray(frames[i].get("target", deck_target), dtype=np.float64)
                ax3d.plot(
                    [eyes_all[i, 0], tgt[0]],
                    [eyes_all[i, 1], tgt[1]],
                    [eyes_all[i, 2], tgt[2]],
                    color=col,
                    alpha=0.28,
                    linewidth=0.8,
                    linestyle="--",
                )

    max_xy = max(
        island_radius * 1.15,
        float(np.max(np.abs(eyes_all[:, 0] - cx_d))),
        float(np.max(np.abs(eyes_all[:, 1] - cy_d))),
    )
    z_min = min(cz_d - 0.1 * max_xy, float(eyes_all[:, 2].min()) - 0.1 * max_xy)
    z_max = max(cz_d + 1.2 * max_xy, float(eyes_all[:, 2].max()) + 0.1 * max_xy)
    ax3d.set_xlim(cx_d - max_xy * 1.05, cx_d + max_xy * 1.05)
    ax3d.set_ylim(cy_d - max_xy * 1.05, cy_d + max_xy * 1.05)
    ax3d.set_zlim(z_min, z_max)
    ax3d.set_box_aspect((1.0, 1.0, 0.78))
    ax3d.view_init(elev=24, azim=-55)
    ax3d.set_xlabel("X (world)", labelpad=6)
    ax3d.set_ylabel("Y (world)", labelpad=6)
    ax3d.set_zlabel("Z (up)", labelpad=6)
    ax3d.set_title("3D Camera Rig & City Deck (56 Views / 5 Tiers)", fontsize=12, fontweight="bold", pad=10)
    ax3d.legend(
        loc="upper left",
        fontsize=7.5,
        framealpha=0.85,
        facecolor=bg_fig,
        edgecolor=grid_col,
        ncol=2,
    )

    # ------------------------------------------------------------------
    # Top-Right: 2D Heatmap of Total Observing Views per City Deck Point
    # ------------------------------------------------------------------
    ax_tot = fig.add_subplot(gs[0, 1], facecolor=bg_ax)
    extent = grid_meta["extent"]
    cmap_tot = plt.get_cmap("viridis").copy()
    cmap_tot.set_bad(bg_ax, alpha=0.0)

    im_tot = ax_tot.imshow(
        grid_arrays["total_views"],
        origin="lower",
        extent=extent,
        cmap=cmap_tot,
        interpolation="nearest",
        aspect="equal",
    )
    ax_tot.axvline(cx_d, color="#e6edf3", linestyle="--", linewidth=0.9, alpha=0.55)
    ax_tot.axhline(cy_d, color="#e6edf3", linestyle="--", linewidth=0.9, alpha=0.55)
    ax_tot.add_patch(
        Circle((cx_d, cy_d), sample_r, fill=False, edgecolor="#e6edf3", linewidth=1.6, linestyle="-")
    )
    ax_tot.add_patch(
        Circle((cx_d, cy_d), island_radius, fill=False, edgecolor=muted_txt, linewidth=1.0, linestyle=":")
    )
    ax_tot.scatter([cx_d], [cy_d], c="#ffd33d", marker="*", s=110, edgecolors="#0d1117", linewidths=0.6, zorder=6)

    lim_r = island_radius * 1.04
    ax_tot.set_xlim(cx_d - lim_r, cx_d + lim_r)
    ax_tot.set_ylim(cy_d - lim_r, cy_d + lim_r)
    ax_tot.set_xlabel("X (world)")
    ax_tot.set_ylabel("Y (world)")
    ax_tot.set_title("Total Observing Views per City Deck Point (elev > 5 deg)", fontsize=12, fontweight="bold", pad=10)
    cb_tot = fig.colorbar(im_tot, ax=ax_tot, fraction=0.046, pad=0.03)
    cb_tot.set_label("Observing Cameras (count)")
    ax_tot.text(
        0.02,
        0.98,
        f"Points: {deck_cov['num_deck_points']}\n"
        f"Min / Mean / Max: {deck_cov['min_total_views']} / {deck_cov['mean_total_views']:.1f} / {deck_cov['max_total_views']}\n"
        f"Incl. Rim (all elev): {deck_cov['mean_total_views_incl_rim_all_elev']:.1f} mean",
        transform=ax_tot.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=bg_fig, edgecolor=grid_col, alpha=0.88),
    )

    # ------------------------------------------------------------------
    # Bottom-Left: Close-Up Views & Compass Quadrants Covered (1-4)
    # ------------------------------------------------------------------
    ax_cu = fig.add_subplot(gs[1, 0], facecolor=bg_ax)
    cmap_cu = plt.get_cmap("magma").copy()
    cmap_cu.set_bad(bg_ax, alpha=0.0)

    im_cu = ax_cu.imshow(
        grid_arrays["closeup_views"],
        origin="lower",
        extent=extent,
        cmap=cmap_cu,
        interpolation="nearest",
        aspect="equal",
    )
    ax_cu.axvline(cx_d, color="#e6edf3", linestyle="--", linewidth=0.9, alpha=0.55)
    ax_cu.axhline(cy_d, color="#e6edf3", linestyle="--", linewidth=0.9, alpha=0.55)
    ax_cu.add_patch(
        Circle((cx_d, cy_d), sample_r, fill=False, edgecolor="#e6edf3", linewidth=1.6)
    )
    ax_cu.add_patch(
        Circle((cx_d, cy_d), island_radius, fill=False, edgecolor=muted_txt, linewidth=1.0, linestyle=":")
    )

    px = grid_arrays["points_x"]
    py = grid_arrays["points_y"]
    pq = grid_arrays["compass_quads_pts"]
    legend_handles: list[Line2D] = []

    m_q3 = pq == 3
    m_q2 = pq <= 2
    if m_q3.any():
        ax_cu.scatter(
            px[m_q3], py[m_q3], s=18, facecolors="none", edgecolors="#58a6ff", linewidths=1.0, zorder=5
        )
        legend_handles.append(
            Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#58a6ff", markersize=6, lw=0, label=f"3 Quads ({int(m_q3.sum())} pts)")
        )
    if m_q2.any():
        ax_cu.scatter(
            px[m_q2], py[m_q2], s=26, c="#ffd33d", marker="x", linewidths=1.2, zorder=6
        )
        legend_handles.append(
            Line2D([0], [0], marker="x", color="#ffd33d", markersize=6, lw=0, label=f"<=2 Quads ({int(m_q2.sum())} pts)")
        )

    # Contour around 4/4 compass quadrant coverage boundary if variation exists
    q_grid = grid_arrays["compass_quads"]
    valid_q = q_grid[~np.isnan(q_grid)]
    if valid_q.size > 0 and valid_q.min() < 4.0 <= valid_q.max():
        xs_lin = np.linspace(
            extent[0] + (extent[1] - extent[0]) / (2.0 * grid_meta["grid_n"]),
            extent[1] - (extent[1] - extent[0]) / (2.0 * grid_meta["grid_n"]),
            grid_meta["grid_n"],
        )
        ys_lin = np.linspace(
            extent[2] + (extent[3] - extent[2]) / (2.0 * grid_meta["grid_n"]),
            extent[3] - (extent[3] - extent[2]) / (2.0 * grid_meta["grid_n"]),
            grid_meta["grid_n"],
        )
        ax_cu.contour(
            xs_lin,
            ys_lin,
            q_grid,
            levels=[3.5],
            colors=["#3fb950"],
            linewidths=1.8,
            linestyles="-",
        )
        legend_handles.append(
            Line2D([0], [0], color="#3fb950", lw=2.0, label="4/4 Quads Boundary")
        )

    ax_cu.scatter([cx_d], [cy_d], c="#3fb950", marker="*", s=110, edgecolors="#0d1117", linewidths=0.6, zorder=7)
    ax_cu.set_xlim(cx_d - lim_r, cx_d + lim_r)
    ax_cu.set_ylim(cy_d - lim_r, cy_d + lim_r)
    ax_cu.set_xlabel("X (world)")
    ax_cu.set_ylabel("Y (world)")
    ax_cu.set_title("Close-Up Views & Compass Quadrants Covered (1-4)", fontsize=12, fontweight="bold", pad=10)
    cb_cu = fig.colorbar(im_cu, ax=ax_cu, fraction=0.046, pad=0.03)
    cb_cu.set_label("Close-Up Views (tierE)")

    ax_cu.text(
        0.02,
        0.98,
        f"4/4 Compass Quads: {deck_cov['pct_points_4_compass_quads']:.1f}%\n"
        f">=3/4 Compass Quads: {deck_cov['pct_points_ge_3_compass_quads']:.1f}%\n"
        f"Close-Up Min / Mean: {deck_cov['min_closeup_views']} / {deck_cov['mean_closeup_views']:.1f}\n"
        f"Mean Elev Span: {deck_cov['mean_elev_span_deg']:.1f} deg",
        transform=ax_cu.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=bg_fig, edgecolor=grid_col, alpha=0.88),
    )
    if legend_handles:
        ax_cu.legend(
            handles=legend_handles,
            loc="lower right",
            fontsize=8.0,
            framealpha=0.88,
            facecolor=bg_fig,
            edgecolor=grid_col,
        )

    # ------------------------------------------------------------------
    # Bottom-Right: Grouped Bar Chart per Tier
    # ------------------------------------------------------------------
    ax_bar = fig.add_subplot(gs[1, 1], facecolor=bg_ax)
    tiers_plot = [t for t in STANDARD_TIERS if t in per_tier_summary]
    x_idx = np.arange(len(tiers_plot), dtype=np.float64)
    bar_w = 0.25

    fg_means = [
        float(per_tier_summary[t]["mean_alpha_fg_pct"] or 0.0) for t in tiers_plot
    ]
    min_margins = [
        float(per_tier_summary[t]["min_margin_lrtb"]) * 100.0
        if per_tier_summary[t]["min_margin_lrtb"] is not None
        else 0.0
        for t in tiers_plot
    ]
    px_means = [float(per_tier_summary[t]["mean_px_per_unit"] or 0.0) for t in tiers_plot]
    px_peaks = [float(per_tier_summary[t]["peak_px_per_unit"] or 0.0) for t in tiers_plot]

    b1 = ax_bar.bar(
        x_idx - bar_w,
        fg_means,
        width=bar_w,
        color="#3fb950",
        alpha=0.90,
        edgecolor="#0d1117",
        label="Mean Foreground (%)",
    )
    b2 = ax_bar.bar(
        x_idx,
        min_margins,
        width=bar_w,
        color="#f0883e",
        alpha=0.90,
        edgecolor="#0d1117",
        label="Min Framing Margin (Full Views, %)",
    )

    ax_bar.set_ylabel("Foreground / Margin (%)", color=fg_txt)
    ax_bar.set_ylim(0, max(105.0, max(fg_means + [20.0]) * 1.24))
    ax_bar.set_xticks(x_idx)
    ax_bar.set_xticklabels(
        [f"{TIER_DISPLAY.get(t, t)}\n(n={per_tier_summary[t]['count']})" for t in tiers_plot],
        fontsize=9,
    )
    ax_bar.grid(axis="y", color=grid_col, linestyle=":", linewidth=0.7, alpha=0.8)

    ax_px = ax_bar.twinx()
    ax_px.spines["top"].set_visible(False)
    ax_px.spines["right"].set_color("#58a6ff")
    ax_px.spines["left"].set_color("#484f58")
    ax_px.spines["bottom"].set_color("#484f58")
    px_colors = ["#ff7b72" if t == "tierE_closeup" else "#58a6ff" for t in tiers_plot]
    b3 = ax_px.bar(
        x_idx + bar_w,
        px_means,
        width=bar_w,
        color=px_colors,
        alpha=0.92,
        edgecolor="#0d1117",
        label="Eff. Pixel Density (px/unit: Full vs Close-Up)",
    )
    sc_pk = ax_px.scatter(
        x_idx + bar_w,
        px_peaks,
        color="#ffd33d",
        marker="D",
        s=34,
        zorder=6,
        label="Peak Pixel Density (px/unit)",
    )
    max_px_val = max(px_peaks + px_means + [1.0])
    ax_px.set_ylabel("Effective Pixel Density (px / world_unit)", color="#79c0ff")
    ax_px.tick_params(axis="y", colors="#79c0ff")
    ax_px.set_ylim(0, max_px_val * 1.28)

    for rect, val in zip(b1, fg_means):
        ax_bar.text(
            rect.get_x() + rect.get_width() / 2.0,
            val + 1.4,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#aff5b4",
        )
    for idx_t, (rect, t, val) in enumerate(zip(b2, tiers_plot, min_margins)):
        lbl = f"{val:.1f}%" if per_tier_summary[t]["min_margin_lrtb"] is not None else "N/A"
        ax_bar.text(
            rect.get_x() + rect.get_width() / 2.0,
            val + 1.4,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#ffd199",
        )
    for rect, val in zip(b3, px_means):
        ax_px.text(
            rect.get_x() + rect.get_width() / 2.0,
            val + max_px_val * 0.015,
            f"{val:.0f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#a5d6ff",
        )

    ax_bar.set_title(
        "Per-Tier FG%, Min Full Margin & Pixel Density (Full vs Close-Up)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    h1, l1 = ax_bar.get_legend_handles_labels()
    h2, l2 = ax_px.get_legend_handles_labels()
    ax_bar.legend(
        h1 + h2,
        l1 + l2,
        loc="upper left",
        fontsize=7.6,
        framealpha=0.88,
        facecolor=bg_fig,
        edgecolor=grid_col,
    )
    ax_bar.text(
        0.98,
        0.97,
        f"Close-Up Boost: {deck_cov['pixel_density_boost_mean']:.2f}x mean | "
        f"{deck_cov['pixel_density_boost_peak']:.2f}x peak",
        transform=ax_bar.transAxes,
        ha="right",
        va="top",
        fontsize=8.3,
        color="#ffd33d",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=bg_fig, edgecolor=grid_col, alpha=0.90),
    )

    status_str = "PASS" if integrity["passed"] else "FAIL"
    status_col = "#3fb950" if integrity["passed"] else "#ff7b72"
    fig.suptitle(
        f"Lowpoly City Capture Audit ({res}x{res}, {integrity['actual_frames']} views)  |  "
        f"Integrity: {status_str} (Corner Alpha={integrity['corner_alpha_max']}, "
        f"Clipped Full={integrity['clipped_full_views']})  |  "
        f"4-Quad Anti-Occlusion: {deck_cov['pct_points_4_compass_quads']:.1f}%  |  "
        f"Close-Up Boost: {deck_cov['pixel_density_boost_mean']:.2f}x",
        fontsize=13,
        fontweight="bold",
        color=fg_txt,
        y=0.965,
    )
    fig.text(
        0.5,
        0.933,
        f"deck_target=({cx_d:.3f}, {cy_d:.3f}, {cz_d:.3f}) | island_radius={island_radius:.3f} | "
        f"sample_r={sample_r:.3f} ({deck_cov['num_deck_points']} pts) | status={status_str}",
        ha="center",
        va="center",
        fontsize=9.5,
        color=status_col,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor=bg_fig)
    plt.close(fig)


def run_audit(out_dir: Path, res: int, strict: bool = False) -> dict[str, Any]:
    """Run full image integrity, anti-occlusion, and 3D deck coverage audit."""
    capture_dir = out_dir / f"capture_{res}"
    meta_path = capture_dir / "cameras_meta.json"

    meta = load_cameras_meta(meta_path)
    frames: list[dict[str, Any]] = meta["frames"]
    deck_target, island_radius = extract_deck_geometry(meta, frames)

    frames_audit, integrity = audit_images(frames, capture_dir, res)
    points_world, grid_meta = sample_city_deck_grid(deck_target, island_radius)
    deck_cov, grid_arrays, tier_px_stats = compute_deck_coverage(
        points_world, grid_meta, frames, meta, deck_target, res
    )
    per_tier_summary = summarize_per_tier(frames_audit, tier_px_stats)

    report = {
        "resolution": int(res),
        "capture_dir": str(capture_dir),
        "cameras_meta_path": str(meta_path),
        "deck_geometry": {
            "deck_target": [round(float(v), 6) for v in deck_target],
            "island_radius": round(float(island_radius), 6),
            "sample_radius": round(float(grid_meta["sample_radius"]), 6),
        },
        "integrity": integrity,
        "per_tier_summary": per_tier_summary,
        "deck_coverage": deck_cov,
        "frames_audit": frames_audit,
    }

    report_path = out_dir / "capture_audit_report.json"
    fig_path = out_dir / "coverage_and_camera_rig_report.png"

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    render_coverage_report_figure(
        out_png=fig_path,
        res=res,
        deck_target=deck_target,
        island_radius=island_radius,
        frames=frames,
        per_tier_summary=per_tier_summary,
        deck_cov=deck_cov,
        grid_meta=grid_meta,
        grid_arrays=grid_arrays,
        integrity=integrity,
    )

    print(f"[mod_02] Audit saved: {report_path}")
    print(f"[mod_02] Plot saved : {fig_path}")
    print(
        f"[mod_02] Integrity passed={integrity['passed']} | "
        f"frames={integrity['actual_frames']}/{integrity['expected_frames']} | "
        f"clipped_full={integrity['clipped_full_views']} | "
        f"corner_alpha_max={integrity['corner_alpha_max']}"
    )
    print(
        f"[mod_02] Deck coverage ({deck_cov['num_deck_points']} pts): "
        f"total_views min/mean={deck_cov['min_total_views']}/{deck_cov['mean_total_views']:.1f} | "
        f"closeup min/mean={deck_cov['min_closeup_views']}/{deck_cov['mean_closeup_views']:.1f} | "
        f"4-quad={deck_cov['pct_points_4_compass_quads']:.1f}% | "
        f"elev_span_mean={deck_cov['mean_elev_span_deg']:.1f} deg | "
        f"boost mean/peak={deck_cov['pixel_density_boost_mean']:.2f}x/{deck_cov['pixel_density_boost_peak']:.2f}x"
    )
    if integrity["issues"]:
        for issue in integrity["issues"][:10]:
            print(f"  [ISSUE] {issue}")

    if strict and not integrity["passed"]:
        raise SystemExit(1)
    return report


def _look_at_colmap(eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute (R_w2c, t_w2c) in Z-up world -> OpenCV/COLMAP camera coords."""
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    fwd = target - eye
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    right = right / np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    cam_up = cam_up / np.linalg.norm(cam_up)
    c2w_R = np.stack([right, -cam_up, fwd], axis=1)
    R_w2c = c2w_R.T
    t_w2c = -R_w2c @ eye
    return R_w2c, t_w2c


def run_self_test() -> None:
    """Synthesize a 56-view dataset in a temp dir and verify all audit invariants."""
    res = 256
    deck_target = np.array([1.0, -0.5, 0.25], dtype=np.float64)
    island_radius = 2.0
    fov_deg = 45.0
    fl = (res * 0.5) / math.tan(math.radians(fov_deg) * 0.5)

    specs: list[tuple[str, bool, int, float, float, float]] = [
        ("tierA_mid", True, 16, 26.0, 8.2, 0.0),
        ("tierB_low", True, 12, 12.0, 8.2, 0.0),
        ("tierC_high", True, 8, 52.0, 8.2, 0.0),
        ("tierD_rim", True, 8, 4.0, 8.5, 0.0),
        ("tierE_closeup", False, 12, 34.0, 3.0, 0.8),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        cap_dir = out_dir / f"capture_{res}"
        img_dir = cap_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)

        frames: list[dict[str, Any]] = []
        v_idx = 0
        for tier, is_full, count, elev_deg, radius_cam, tgt_rad in specs:
            for k in range(count):
                az = 2.0 * math.pi * (k / count)
                tgt = deck_target.copy()
                if tgt_rad > 0.0:
                    tgt[0] += tgt_rad * math.cos(az)
                    tgt[1] += tgt_rad * math.sin(az)
                el_rad = math.radians(elev_deg)
                eye = tgt + np.array(
                    [
                        radius_cam * math.cos(el_rad) * math.cos(az),
                        radius_cam * math.cos(el_rad) * math.sin(az),
                        radius_cam * math.sin(el_rad),
                    ],
                    dtype=np.float64,
                )
                R, t = _look_at_colmap(eye, tgt)
                fname = f"view_{v_idx:03d}.png"

                arr = np.zeros((res, res, 4), dtype=np.uint8)
                if is_full:
                    pad = int(res * 0.14)
                    arr[pad : res - pad, pad : res - pad, :3] = 160
                    arr[pad : res - pad, pad : res - pad, 3] = 255
                else:
                    # Close-up fills center-to-edges horizontally while leaving corners zero
                    pad_c = 24
                    arr[pad_c : res - pad_c, pad_c : res - pad_c, :3] = 180
                    arr[pad_c : res - pad_c, pad_c : res - pad_c, 3] = 255
                Image.fromarray(arr, "RGBA").save(img_dir / fname)

                frames.append(
                    {
                        "view_index": v_idx,
                        "file_path": f"images/{fname}",
                        "tier": tier,
                        "is_full_view": is_full,
                        "width": res,
                        "height": res,
                        "fl_x": fl,
                        "fl_y": fl,
                        "cx": res * 0.5,
                        "cy": res * 0.5,
                        "eye": eye.tolist(),
                        "target": tgt.tolist(),
                        "w2c_colmap_R": R.tolist(),
                        "w2c_colmap_t": t.tolist(),
                    }
                )
                v_idx += 1

        meta = {
            "resolution": [res, res],
            "deck_target": deck_target.tolist(),
            "island_radius": island_radius,
            "frames": frames,
        }
        (cap_dir / "cameras_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        report = run_audit(out_dir=out_dir, res=res, strict=True)
        assert report["integrity"]["passed"] is True
        assert report["integrity"]["actual_frames"] == 56
        assert report["integrity"]["clipped_full_views"] == 0
        assert report["integrity"]["corner_alpha_max"] == 0
        assert 1150 <= report["deck_coverage"]["num_deck_points"] <= 1250
        assert report["deck_coverage"]["pct_points_4_compass_quads"] == 100.0
        assert report["deck_coverage"]["pixel_density_boost_peak"] > 2.0
        assert (out_dir / "capture_audit_report.json").is_file()
        assert (out_dir / "coverage_and_camera_rig_report.png").stat().st_size > 10_000
        print("[self-test] ALL ASSERTIONS PASSED")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit 56-view Sketchfab RGBA captures, anti-occlusion, and 3D deck coverage."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(
            r"c:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline"
        ),
        help="Pipeline output directory containing capture_{res}/",
    )
    parser.add_argument("--res", type=int, default=1536, help="Capture resolution (square)")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any integrity check fails",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic 56-view self-test in a temporary directory",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    run_audit(out_dir=args.out_dir, res=args.res, strict=args.strict)


if __name__ == "__main__":
    main()
