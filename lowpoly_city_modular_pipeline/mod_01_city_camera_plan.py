#!/usr/bin/env python3
"""
Modular Step 01: Lowpoly City Deck Calibration & 56-View Multi-Tier Camera Plan.

Provides:
  - find_lowest_wide_band(mask, width_ratio=0.55): isolates the lowest contiguous
    wide horizontal band (island slab / street deck) while ignoring floating clouds above.
  - calibrate_city_deck(page, full_target, full_radius, base_az_rad, fov_deg, ...):
    captures 4 cardinal dual-background silhouettes to estimate deck Z target,
    island radius, and close-up radius.
  - build_lowpoly_city_56_plan(full_target, full_radius, deck_target, island_radius,
    closeup_radius, base_az_rad): generates the exact 56-view 5-tier camera plan
    (Tier A Mid, Tier B Low, Tier C High, Tier D Rim, Tier E Close-Up across 5 zones).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SKETCHFAB_CAPTURE_DIR = Path(r"c:\doan\colmap_sift\sketchfab_capture")
if str(SKETCHFAB_CAPTURE_DIR) not in sys.path:
    sys.path.insert(0, str(SKETCHFAB_CAPTURE_DIR))

from capture_sketchfab import (  # noqa: E402
    compute_camera_matrices,
    orbit_eye,
    sf_call,
    sf_grab_rgb,
    sf_set_bg_color,
    sf_set_camera,
)


def compute_row_spans(mask: np.ndarray) -> np.ndarray:
    """Compute per-row horizontal span x_max(y) - x_min(y) (0.0 if row is empty)."""
    h = mask.shape[0]
    row_w = np.zeros(h, dtype=np.float64)
    for y in range(h):
        xs = np.where(mask[y])[0]
        if len(xs) > 0:
            row_w[y] = float(xs[-1] - xs[0])
    return row_w


def find_lowest_wide_band(
    mask: np.ndarray,
    width_ratio: float = 0.55,
) -> tuple[int, int, float, bool]:
    """
    Find the lowest contiguous vertical band [y_top, y_bot] (inclusive) of rows
    where row_w[y] >= width_ratio * max_row_w, scanning from bottom (H - 1) upwards
    to isolate the island slab & street deck while ignoring floating clouds above.

    Returns (y_top, y_bot, max_row_w, used_fallback).
    """
    h = int(mask.shape[0])
    if h == 0:
        return 0, 0, 0.0, True

    row_w = compute_row_spans(mask)
    max_row_w = float(np.max(row_w)) if len(row_w) > 0 else 0.0

    non_empty = np.where(mask.any(axis=1))[0]
    if len(non_empty) == 0 or max_row_w <= 0.0:
        y_top = int(round(0.35 * max(0, h - 1)))
        y_bot = int(round(0.65 * max(0, h - 1)))
        return y_top, y_bot, max_row_w, True

    thr = float(width_ratio) * max_row_w
    y_bot = -1
    y_top = -1
    for y in range(h - 1, -1, -1):
        if row_w[y] >= thr:
            if y_bot < 0:
                y_bot = y
            y_top = y
        elif y_bot >= 0:
            break

    if y_bot < 0 or y_top < 0:
        return int(non_empty[0]), int(non_empty[-1]), max_row_w, True

    return int(y_top), int(y_bot), max_row_w, False


def calibrate_city_deck(
    page: Any,
    full_target: list[float] | np.ndarray,
    full_radius: float,
    base_az_rad: float,
    fov_deg: float,
    settle: float = 0.22,
    probe_w: int = 384,
) -> dict[str, Any]:
    """
    Calibrate the lowpoly city street-deck plane and island horizontal extent
    using 4 cardinal dual-background silhouettes (az = 0, 90, 180, 270 deg @ elev = 0 deg).
    """
    tgt = [float(full_target[0]), float(full_target[1]), float(full_target[2])]
    r = float(full_radius)
    w = int(probe_w)
    scale = 2.0 * r * math.tan(math.radians(float(fov_deg)) * 0.5) / float(w)
    cardinal_az_deg = (0.0, 90.0, 180.0, 270.0)
    poses = [
        orbit_eye(np.asarray(tgt, dtype=np.float64), r, float(base_az_rad) + math.radians(az), 0.0)
        for az in cardinal_az_deg
    ]

    imgs_b: list[np.ndarray] = []
    imgs_w: list[np.ndarray] = []

    sf_set_bg_color(page, [0.0, 0.0, 0.0])
    time.sleep(settle)
    for eye in poses:
        sf_set_camera(page, eye, tgt, 0.0)
        time.sleep(settle)
        imgs_b.append(sf_grab_rgb(page, w, w))

    sf_set_bg_color(page, [1.0, 1.0, 1.0])
    time.sleep(settle)
    for eye in poses:
        sf_set_camera(page, eye, tgt, 0.0)
        time.sleep(settle)
        imgs_w.append(sf_grab_rgb(page, w, w))

    dz_list: list[float] = []
    max_row_w_list: list[float] = []
    cardinal_band_y: list[dict[str, Any]] = []

    for az, img_b, img_w in zip(cardinal_az_deg, imgs_b, imgs_w):
        alpha = np.clip(1.0 - (img_w - img_b).mean(axis=-1) / 255.0, 0.0, 1.0)
        mask = alpha > 0.1
        y_top, y_bot, max_row_w, used_fallback = find_lowest_wide_band(mask, width_ratio=0.55)
        y_deck_px = float(y_top) + 0.35 * float(y_bot - y_top)
        dz_deck = -(y_deck_px - 0.5 * float(w)) * scale

        dz_list.append(float(dz_deck))
        if max_row_w > 0.0:
            max_row_w_list.append(float(max_row_w))
        cardinal_band_y.append(
            {
                "az_deg": float(az),
                "y_top": int(y_top),
                "y_bot": int(y_bot),
                "y_deck_px": float(round(y_deck_px, 3)),
                "max_row_w": float(round(max_row_w, 3)),
                "dz_deck": float(round(dz_deck, 6)),
                "fallback": bool(used_fallback),
            }
        )

    mean_dz_deck = float(np.mean(dz_list)) if dz_list else 0.0
    deck_target = [tgt[0], tgt[1], tgt[2] + mean_dz_deck]

    if max_row_w_list:
        island_radius = 0.5 * float(np.median(max_row_w_list)) * scale
    else:
        island_radius = 0.0

    if not math.isfinite(island_radius) or island_radius <= 1e-6:
        island_radius = 0.35 * r

    closeup_radius = float(np.clip(1.32 * island_radius, 0.46 * r, 0.62 * r))
    q_off = 0.34 * island_radius

    print(
        f"[CityDeckCal] dz_deck={mean_dz_deck:+.4f} -> deck_target={[round(v, 4) for v in deck_target]}, "
        f"island_r={island_radius:.4f}, closeup_r={closeup_radius:.4f}, q_off={q_off:.4f}"
    )

    return {
        "deck_target": [float(v) for v in deck_target],
        "island_radius": float(island_radius),
        "closeup_radius": float(closeup_radius),
        "q_off": float(q_off),
        "dz_deck": float(mean_dz_deck),
        "probe_w": int(w),
        "cardinal_band_y": cardinal_band_y,
    }


def build_lowpoly_city_56_plan(
    full_target: list[float] | np.ndarray,
    full_radius: float,
    deck_target: list[float] | np.ndarray,
    island_radius: float,
    closeup_radius: float,
    base_az_rad: float,
) -> list[dict[str, Any]]:
    """
    Construct the exact 56-view multi-tier camera plan for a lowpoly floating island city:
      - Tier A (12): Mid +28 deg full orbit
      - Tier B (8):  Low +14 deg full orbit
      - Tier C (10): High +52 deg (8 views) + +76 deg (2 views)
      - Tier D (6):  Rim -12 deg full orbit
      - Tier E (20): Close-Up across 5 deck zones (quad_NE, quad_NW, quad_SW, quad_SE, center)
    """
    ft = [float(full_target[0]), float(full_target[1]), float(full_target[2])]
    dt = [float(deck_target[0]), float(deck_target[1]), float(deck_target[2])]
    fr = float(full_radius)
    cr = float(closeup_radius)
    q_off = 0.34 * float(island_radius)
    base_az = float(base_az_rad)

    specs: list[tuple[str, str, bool, str, list[float], float, float, float]] = []

    # Tier A: 12 views @ +28 deg
    for k in range(12):
        az = 30.0 * k
        specs.append(("tierA_mid", "Tier A Mid +28deg", True, "full", ft, fr, 28.0, az))

    # Tier B: 8 views @ +14 deg
    for k in range(8):
        az = 15.0 + 45.0 * k
        specs.append(("tierB_low", "Tier B Low +14deg", True, "full", ft, fr, 14.0, az))

    # Tier C: 8 views @ +52 deg + 2 views @ +76 deg
    for k in range(8):
        az = 22.5 + 45.0 * k
        specs.append(("tierC_high", "Tier C High +52/+76deg", True, "full", ft, fr, 52.0, az))
    for az in (0.0, 180.0):
        specs.append(("tierC_high", "Tier C High +52/+76deg", True, "full", ft, fr, 76.0, az))

    # Tier D: 6 views @ -12 deg
    for k in range(6):
        az = 30.0 + 60.0 * k
        specs.append(("tierD_rim", "Tier D Rim -12deg", True, "full", ft, fr, -12.0, az))

    # Tier E: 5 zones x 4 views = 20 views
    closeup_zones: list[tuple[str, list[float], list[tuple[float, float]]]] = [
        ("quad_NE", [dt[0] + q_off, dt[1] + q_off, dt[2]], [(25.0, 34.0), (115.0, 50.0), (205.0, 34.0), (295.0, 50.0)]),
        ("quad_NW", [dt[0] - q_off, dt[1] + q_off, dt[2]], [(45.0, 34.0), (135.0, 50.0), (225.0, 34.0), (315.0, 50.0)]),
        ("quad_SW", [dt[0] - q_off, dt[1] - q_off, dt[2]], [(65.0, 34.0), (155.0, 50.0), (245.0, 34.0), (335.0, 50.0)]),
        ("quad_SE", [dt[0] + q_off, dt[1] - q_off, dt[2]], [(10.0, 34.0), (100.0, 50.0), (190.0, 34.0), (280.0, 50.0)]),
        ("center", [dt[0], dt[1], dt[2]], [(0.0, 38.0), (90.0, 56.0), (180.0, 38.0), (270.0, 56.0)]),
    ]
    for zone_name, zone_tgt, az_el_pairs in closeup_zones:
        for az, el in az_el_pairs:
            specs.append(("tierE_closeup", "Tier E Close-Up", False, zone_name, zone_tgt, cr, el, az))

    plan: list[dict[str, Any]] = []
    for view_index, (group, tier_label, is_full_view, zone, tgt, rad, elev_deg, az_deg) in enumerate(specs):
        phi = base_az + math.radians(az_deg)
        eye = orbit_eye(np.asarray(tgt, dtype=np.float64), float(rad), phi, float(elev_deg))
        fname = (
            f"view_{view_index:03d}_{group}_{zone}"
            f"_el{int(round(elev_deg)):+03d}_az{int(round(az_deg)) % 360:03d}.png"
        )
        plan.append(
            {
                "view_index": int(view_index),
                "group": group,
                "tier_label": tier_label,
                "is_full_view": bool(is_full_view),
                "zone": zone,
                "target": [float(v) for v in tgt],
                "radius": float(rad),
                "elev_deg": float(elev_deg),
                "az_deg": float(az_deg),
                "eye": [float(v) for v in eye],
                "fname": fname,
            }
        )

    return plan


def _run_self_test() -> None:
    """Validate 56-view plan invariants, camera matrices, and lowest-band cloud rejection."""
    # 1. Test 56-view plan generation
    full_target = [0.0, 0.0, 0.0]
    full_radius = 10.0
    deck_target = [0.0, 0.0, -0.4]
    island_radius = 4.2
    closeup_radius = 5.5
    base_az_rad = 0.25

    plan = build_lowpoly_city_56_plan(
        full_target=full_target,
        full_radius=full_radius,
        deck_target=deck_target,
        island_radius=island_radius,
        closeup_radius=closeup_radius,
        base_az_rad=base_az_rad,
    )

    assert len(plan) == 56, f"Expected 56 views, got {len(plan)}"
    assert [v["view_index"] for v in plan] == list(range(56)), "view_index must be 0..55"

    fnames = [v["fname"] for v in plan]
    assert len(set(fnames)) == 56, "fname values must be unique"

    expected_counts = {
        "tierA_mid": 12,
        "tierB_low": 8,
        "tierC_high": 10,
        "tierD_rim": 6,
        "tierE_closeup": 20,
    }
    actual_counts = dict(Counter(v["group"] for v in plan))
    assert actual_counts == expected_counts, f"Tier counts mismatch: {actual_counts} != {expected_counts}"

    for v in plan:
        eye = np.asarray(v["eye"], dtype=np.float64)
        tgt = np.asarray(v["target"], dtype=np.float64)
        dist = float(np.linalg.norm(eye - tgt))
        assert dist > 1e-6, f"eye == target at view {v['view_index']}"
        assert math.isclose(dist, v["radius"], rel_tol=1e-6, abs_tol=1e-6), (
            f"Radius mismatch at view {v['view_index']}: {dist} vs {v['radius']}"
        )
        mats = compute_camera_matrices(v["eye"], v["target"])
        assert np.isfinite(np.asarray(mats["c2w_colmap"])).all()

    # Balanced 360-deg quadrant distribution (global & per-tier)
    quad_counts = Counter(int(v["az_deg"] % 360.0) // 90 for v in plan)
    assert len(quad_counts) == 4 and all(quad_counts[q] >= 12 for q in range(4)), (
        f"Unbalanced 360 quadrant distribution: {dict(quad_counts)}"
    )
    for zone in ("quad_NE", "quad_NW", "quad_SW", "quad_SE", "center"):
        z_views = [v for v in plan if v["zone"] == zone]
        assert len(z_views) == 4, f"Expected 4 views in zone {zone}, got {len(z_views)}"
        z_quads = {int(v["az_deg"] % 360.0) // 90 for v in z_views}
        assert len(z_quads) == 4, f"Zone {zone} does not span all 4 quadrants: {z_quads}"

    # 2. Test lowest-band silhouette helper with floating clouds above island slab
    h, w = 256, 256
    mask = np.zeros((h, w), dtype=bool)
    # Floating cloud at top (y=24..46, width=160) -> wider than 55% of island, must be ignored!
    mask[24:46, 48:208] = True
    # Narrow city towers in middle (y=90..150, width=70 < 0.55 * 200)
    mask[90:150, 93:163] = True
    # Wide circular island slab & street deck near bottom (y=151..210, width=200)
    mask[151:211, 28:228] = True
    # Tapered underside rock below island (y=211..235, width=60 < 0.55 * 200)
    mask[211:236, 98:158] = True

    y_top, y_bot, max_row_w, used_fallback = find_lowest_wide_band(mask, width_ratio=0.55)
    assert not used_fallback, "Expected valid lowest wide band without fallback"
    assert y_top == 151 and y_bot == 210, f"Expected island band [151, 210], got [{y_top}, {y_bot}]"
    assert abs(max_row_w - 199.0) < 1e-6, f"Expected max_row_w=199.0, got {max_row_w}"

    # Also verify empty-mask graceful fallback
    empty_mask = np.zeros((128, 128), dtype=bool)
    e_top, e_bot, e_max, e_fb = find_lowest_wide_band(empty_mask)
    assert e_fb and e_max == 0.0 and e_top < e_bot

    print(
        f"[SELF-TEST PASS] views={len(plan)}, tiers={actual_counts}, "
        f"quadrants={dict(sorted(quad_counts.items()))}, band=[{y_top}, {y_bot}] (clouds rejected)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Lowpoly City Deck Calibration & 56-View Camera Plan")
    parser.add_argument("--self-test", action="store_true", help="Run unit self-tests and exit")
    args = parser.parse_args()
    if args.self_test:
        _run_self_test()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
