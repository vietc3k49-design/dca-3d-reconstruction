#!/usr/bin/env python3
"""
Module A1-01: Lowpoly City Stage 2 Scene Loader, CPU/GPU uint8 View Packer,
Brush 800px Seed Builder, and PLY / 32-byte `.splat` Serialization Utilities.

Strictly isolated to `stage3_v5_dca_a1/` (never modifies `stage2_sfm/` or `engine/`).
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import json
import math
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


STAGE3_A1_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = STAGE3_A1_DIR.parent
CLEAN_COLMAP_SCENE = PIPELINE_DIR / "stage2_sfm" / "clean_colmap_scene"
SPARSE_TXT_DIR = PIPELINE_DIR / "stage2_sfm" / "sparse_txt" / "0"
IMAGES_DIR = CLEAN_COLMAP_SCENE / "images"
PRIORITY_MAPS_DIR = PIPELINE_DIR / "stage1_detect_v2_fastsam" / "priority_maps"
BRUSH_EXE = Path(r"C:\doan\tools\brush\brush_app.exe")

C0 = 0.28209479177387814

# Rotate Sketchfab Z-up -> glTF Y-up: (x, y, z) -> (x, z, -y)
R_YUP_DEFAULT = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

GROUP_ORDER: tuple[str, ...] = (
    "tierA_mid_full",
    "tierB_low_full",
    "tierC_high_full",
    "tierE_closeup",
)
GROUP_LABELS: dict[str, str] = {
    "tierA_mid_full": "Tier A Mid (+28°)",
    "tierB_low_full": "Tier B Low (+14°)",
    "tierC_high_full": "Tier C High (+52..+76°)",
    "tierE_closeup": "Tier E Close-up",
}


# ---------------------------------------------------------------------------
# COLMAP Sparse Parsing & View Grouping
# ---------------------------------------------------------------------------
def parse_cameras_txt(cameras_path: Path) -> dict[int, dict[str, Any]]:
    """Parse COLMAP `cameras.txt` into `{camera_id: {model, width, height, fx, fy, cx, cy}}`."""
    cams: dict[int, dict[str, Any]] = {}
    for raw in Path(cameras_path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        cam_id = int(toks[0])
        model = toks[1]
        width, height = int(toks[2]), int(toks[3])
        params = [float(x) for x in toks[4:]]
        if model == "PINHOLE":
            fx, fy, cx, cy = params[0], params[1], params[2], params[3]
        elif model == "SIMPLE_PINHOLE":
            fx = fy = params[0]
            cx, cy = params[1], params[2]
        else:
            raise ValueError(f"Unsupported COLMAP camera model '{model}' in {cameras_path}")
        cams[cam_id] = {
            "model": model,
            "width": width,
            "height": height,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
        }
    if not cams:
        raise RuntimeError(f"No cameras parsed from {cameras_path}")
    return cams


def _qvec_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """Convert COLMAP unit quaternion `(qw, qx, qy, qz)` to 3x3 world-to-camera matrix `R`."""
    nrm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if nrm <= 1e-12:
        raise ValueError("Zero-norm quaternion in images.txt")
    qw, qx, qy, qz = qw / nrm, qx / nrm, qy / nrm, qz / nrm
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)],
            [2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)],
            [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def parse_images_txt(images_path: Path) -> list[dict[str, Any]]:
    """Parse COLMAP `images.txt` into filename-sorted view records with `R`, `t`, `C = -R.T @ t`."""
    raw_lines = Path(images_path).read_text(encoding="utf-8").splitlines()
    records: list[dict[str, Any]] = []
    expect_pts2d = False

    for raw in raw_lines:
        stripped = raw.strip()
        if stripped.startswith("#"):
            continue
        if not expect_pts2d:
            if not stripped:
                continue
            toks = stripped.split()
            if len(toks) < 10:
                raise ValueError(f"Malformed pose line in {images_path}: {stripped}")
            img_id = int(toks[0])
            qw, qx, qy, qz = (float(x) for x in toks[1:5])
            tx, ty, tz = (float(x) for x in toks[5:8])
            cam_id = int(toks[8])
            name = " ".join(toks[9:])

            R = _qvec_to_rotmat(qw, qx, qy, qz)
            t = np.array([tx, ty, tz], dtype=np.float64)
            C = -(R.T @ t)
            res = float(np.max(np.abs(R @ C + t)))
            if res > 1e-6:
                raise AssertionError(f"Extrinsics check failed for {name}: max(|R@C+t|)={res:.3e}")

            records.append(
                {
                    "image_id": img_id,
                    "camera_id": cam_id,
                    "name": name,
                    "R": R,
                    "t": t,
                    "C": C,
                }
            )
            expect_pts2d = True
        else:
            expect_pts2d = False

    if not records:
        raise RuntimeError(f"No images parsed from {images_path}")
    records.sort(key=lambda r: r["name"])
    return records


def parse_points3d_txt(points_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse COLMAP `points3D.txt` into `(xyz [M, 3] float32, rgb [M, 3] float32 in [0, 1])`."""
    xyz_list: list[list[float]] = []
    rgb_list: list[list[float]] = []
    for raw in Path(points_path).read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        t = s.split()
        xyz_list.append([float(t[1]), float(t[2]), float(t[3])])
        rgb_list.append([int(t[4]) / 255.0, int(t[5]) / 255.0, int(t[6]) / 255.0])
    if not xyz_list:
        raise RuntimeError(f"No 3D points parsed from {points_path}")
    return np.array(xyz_list, dtype=np.float32), np.array(rgb_list, dtype=np.float32)


def _classify_city_view(
    name: str,
    C_world: np.ndarray,
    scene_center: np.ndarray,
    target_center: np.ndarray | None = None,
    full_radius_ref: float | None = None,
) -> tuple[str, float, float]:
    """Classify a lowpoly city view into `GROUP_ORDER` and extract `(el_deg, az_deg)`."""
    el_match = re.search(r"_el([+-]?\d+(?:\.\d+)?)", name)
    az_match = re.search(r"_az(\d+(?:\.\d+)?)", name)

    anchor = np.asarray(target_center if target_center is not None else scene_center, dtype=np.float64)
    rel = np.asarray(C_world, dtype=np.float64) - anchor
    horiz = math.hypot(float(rel[0]), float(rel[1]))
    el_geom = math.degrees(math.atan2(float(rel[2]), max(horiz, 1e-8)))
    az_geom = math.degrees(math.atan2(float(rel[1]), float(rel[0]))) % 360.0

    el_deg = float(el_match.group(1)) if el_match else el_geom
    az_deg = float(az_match.group(1)) if az_match else az_geom

    low_name = name.lower()
    if "_tiera_" in low_name or low_name.startswith("tiera_"):
        return "tierA_mid_full", el_deg, az_deg
    if "_tierb_" in low_name or low_name.startswith("tierb_"):
        return "tierB_low_full", el_deg, az_deg
    if "_tierc_" in low_name or low_name.startswith("tierc_"):
        return "tierC_high_full", el_deg, az_deg
    if "_tiere_" in low_name or low_name.startswith("tiere_") or "closeup" in low_name:
        return "tierE_closeup", el_deg, az_deg

    # Geometry & elevation fallback when filename tags are absent
    dist_anchor = float(np.linalg.norm(rel))
    if full_radius_ref is not None and full_radius_ref > 1e-6 and dist_anchor < 0.78 * full_radius_ref:
        return "tierE_closeup", el_deg, az_deg
    if el_deg >= 40.0:
        return "tierC_high_full", el_deg, az_deg
    if el_deg >= 20.0:
        return "tierA_mid_full", el_deg, az_deg
    if el_deg >= 0.0:
        return "tierB_low_full", el_deg, az_deg
    return "tierE_closeup", el_deg, az_deg


def _ang_dist_deg(a: float, b: float) -> float:
    """Return shortest unsigned angular distance in degrees on `[0, 180]`."""
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


def _pick_pair_evenly(idxs: list[int]) -> list[int]:
    """Deterministically pick up to 2 well-spaced views from `idxs`."""
    if len(idxs) <= 2:
        return list(idxs)
    return [idxs[0], idxs[len(idxs) // 2]]


def _select_monitor_and_live_views(
    records: list[dict[str, Any]],
) -> tuple[list[int], list[int], dict[str, list[int]]]:
    """
    Select 10 stratified `monitor_ids` (2 tierA, 2 tierB, 2 tierC, 4 tierE_closeup:
    ideally 1 NE, 1 NW, 1 SW/SE, 1 center) and 2 `live_view_ids` (`[tierA, tierE center]`).
    """
    group_indices: dict[str, list[int]] = {grp: [] for grp in GROUP_ORDER}
    for idx, rec in enumerate(records):
        grp = rec["group"]
        if grp not in group_indices:
            raise KeyError(f"Unknown view group '{grp}' for '{rec['name']}'")
        group_indices[grp].append(idx)

    monitor_ids: list[int] = []

    # Tier A (2 views, spread in azimuth)
    ta = group_indices["tierA_mid_full"]
    if len(ta) >= 2:
        a0 = min(ta, key=lambda i: (_ang_dist_deg(records[i]["az_deg"], 0.0), i))
        ta_rest = [i for i in ta if i != a0]
        a1 = min(ta_rest, key=lambda i: (_ang_dist_deg(records[i]["az_deg"], (records[a0]["az_deg"] + 180.0) % 360.0), i))
        monitor_ids.extend([a0, a1])
    else:
        monitor_ids.extend(ta)

    # Tier B (2 views, opposite azimuths)
    tb = group_indices["tierB_low_full"]
    if len(tb) >= 2:
        b0 = tb[0]
        tb_rest = [i for i in tb if i != b0]
        b1 = min(tb_rest, key=lambda i: (_ang_dist_deg(records[i]["az_deg"], (records[b0]["az_deg"] + 180.0) % 360.0), i))
        monitor_ids.extend([b0, b1])
    else:
        monitor_ids.extend(tb)

    # Tier C (2 views: prefer 1 mid-high +52 deg and 1 overhead +76 deg)
    tc = group_indices["tierC_high_full"]
    if len(tc) >= 2:
        c_mid = [i for i in tc if records[i]["el_deg"] < 65.0]
        c_top = [i for i in tc if records[i]["el_deg"] >= 65.0]
        if c_mid and c_top:
            c0 = c_mid[0]
            c1 = max(c_top, key=lambda i: (_ang_dist_deg(records[i]["az_deg"], records[c0]["az_deg"]), -i))
            monitor_ids.extend([c0, c1])
        else:
            monitor_ids.extend(_pick_pair_evenly(tc))
    else:
        monitor_ids.extend(tc)

    # Tier E Close-up (4 views: 1 NE, 1 NW, 1 SW/SE, 1 center)
    te = group_indices["tierE_closeup"]
    te_picked: list[int] = []
    ne_cands = [i for i in te if "_quad_ne" in records[i]["name"].lower()]
    nw_cands = [i for i in te if "_quad_nw" in records[i]["name"].lower()]
    swse_cands = [
        i
        for i in te
        if ("_quad_sw" in records[i]["name"].lower() or "_quad_se" in records[i]["name"].lower())
    ]
    ctr_cands = [i for i in te if "_center" in records[i]["name"].lower()]

    for pool in (ne_cands, nw_cands, swse_cands, ctr_cands):
        for cand in pool:
            if cand not in te_picked:
                te_picked.append(cand)
                break

    if len(te_picked) < min(4, len(te)):
        for cand in te:
            if cand not in te_picked:
                te_picked.append(cand)
                if len(te_picked) >= min(4, len(te)):
                    break

    monitor_ids.extend(te_picked[:4])

    if not ta or not te:
        raise RuntimeError("Need non-empty tierA_mid_full and tierE_closeup to choose live_view_ids")

    live_tier_a = next((i for i in monitor_ids if records[i]["group"] == "tierA_mid_full"), ta[0])
    live_tier_e_ctr = (
        ctr_cands[0]
        if ctr_cands
        else next((i for i in reversed(monitor_ids) if records[i]["group"] == "tierE_closeup"), te[-1])
    )
    if live_tier_e_ctr == live_tier_a:
        live_tier_e_ctr = next(i for i in te if i != live_tier_a)

    return monitor_ids, [int(live_tier_a), int(live_tier_e_ctr)], group_indices


def load_city_stage2_scene(
    sparse_txt_dir: Path | str = SPARSE_TXT_DIR,
    images_dir: Path | str = IMAGES_DIR,
    clean_colmap_scene: Path | str = CLEAN_COLMAP_SCENE,
    priority_maps_dir: Path | str = PRIORITY_MAPS_DIR,
) -> dict[str, Any]:
    """Load Stage 2 lowpoly city COLMAP poses, intrinsics, SIFT points, groups, and priority map paths."""
    t_start = time.perf_counter()
    sparse_dir = Path(sparse_txt_dir)
    img_dir = Path(images_dir)
    clean_dir = Path(clean_colmap_scene)
    prio_dir = Path(priority_maps_dir)

    cams = parse_cameras_txt(sparse_dir / "cameras.txt")
    records = parse_images_txt(sparse_dir / "images.txt")
    sift_xyz_world, sift_rgb = parse_points3d_txt(sparse_dir / "points3D.txt")

    first_cam = cams[records[0]["camera_id"]]
    W = int(first_cam["width"])
    H = int(first_cam["height"])
    n_views = len(records)

    C_all = np.stack([r["C"] for r in records], axis=0)
    scene_center = np.mean(C_all, axis=0).astype(np.float32)
    sc64 = scene_center.astype(np.float64)
    cam_extent = max(float(np.max(np.linalg.norm(C_all - sc64[None, :], axis=1))), 1e-6)

    sift_center = np.mean(sift_xyz_world.astype(np.float64), axis=0)
    full_radius_ref = float(np.percentile(np.linalg.norm(C_all - sift_center[None, :], axis=1), 90))

    R_arr = np.empty((n_views, 9), dtype=np.float32)
    C_world_f32 = np.empty((n_views, 3), dtype=np.float32)
    C_norm = np.empty((n_views, 3), dtype=np.float32)
    K_1536 = np.empty((n_views, 4), dtype=np.float32)
    el_degs = np.empty((n_views,), dtype=np.float32)
    az_degs = np.empty((n_views,), dtype=np.float32)
    priority_paths: list[str] = []

    for i, rec in enumerate(records):
        cam = cams[rec["camera_id"]]
        if cam["width"] != W or cam["height"] != H:
            raise ValueError(f"Mixed camera resolution for {rec['name']}")
        if not (img_dir / rec["name"]).is_file():
            raise FileNotFoundError(f"Missing registered view PNG: {img_dir / rec['name']}")

        group, el_deg, az_deg = _classify_city_view(
            rec["name"],
            rec["C"],
            scene_center,
            target_center=sift_center,
            full_radius_ref=full_radius_ref,
        )
        rec["group"] = group
        rec["tier"] = group
        rec["el_deg"] = el_deg
        rec["az_deg"] = az_deg

        R_arr[i] = rec["R"].reshape(9).astype(np.float32)
        C_world_f32[i] = rec["C"].astype(np.float32)
        C_norm[i] = ((rec["C"] - sc64) / cam_extent).astype(np.float32)
        K_1536[i] = np.array([cam["fx"], cam["fy"], cam["cx"], cam["cy"]], dtype=np.float32)
        el_degs[i] = float(el_deg)
        az_degs[i] = float(az_deg)

        m_vid = re.match(r"^(view_\d{3})", Path(rec["name"]).stem)
        if m_vid is None:
            raise ValueError(f"View filename does not begin with 'view_XXX': {rec['name']}")
        prio_path = prio_dir / f"{m_vid.group(1)}.png"
        if not prio_path.is_file():
            raise FileNotFoundError(f"Missing priority map for {rec['name']}: {prio_path}")
        priority_paths.append(str(prio_path))

    K_768 = (0.5 * K_1536).astype(np.float32)
    names = [r["name"] for r in records]
    groups = [r["group"] for r in records]
    monitor_ids, live_view_ids, group_indices = _select_monitor_and_live_views(records)

    return {
        "dataset": "lowpoly_city",
        "W": W,
        "H": H,
        "scene_center": scene_center,
        "cam_extent": cam_extent,
        "names": names,
        "groups": groups,
        "tiers": list(groups),
        "group_order": GROUP_ORDER,
        "group_labels": dict(GROUP_LABELS),
        "group_indices": group_indices,
        "R": R_arr,
        "C": C_norm,
        "C_world": C_world_f32,
        "K_1536": K_1536,
        "K_768": K_768,
        "monitor_ids": monitor_ids,
        "live_view_ids": live_view_ids,
        "n_sift_points": int(sift_xyz_world.shape[0]),
        "sift_xyz_world": sift_xyz_world,
        "sift_rgb": sift_rgb,
        "images_dir": str(img_dir),
        "sparse_txt_dir": str(sparse_dir),
        "clean_colmap_scene": str(clean_dir),
        "priority_maps_dir": str(prio_dir),
        "priority_paths": priority_paths,
        "el_degs": el_degs,
        "az_degs": az_degs,
        "elapsed_s": time.perf_counter() - t_start,
    }


# ---------------------------------------------------------------------------
# Streaming RGBA Packer & Priority Mask Loader
# ---------------------------------------------------------------------------
def _bbox_from_alpha(alpha_u8: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    """Compute tight foreground `(xmin, xmax, ymin, ymax)` from pixels with `alpha > 2`."""
    ys, xs = np.nonzero(alpha_u8 > 2)
    if len(xs) == 0:
        return (0, width - 1, 0, height - 1)
    return (int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max()))


def _tile_roi_for_bbox(
    bbox_px: tuple[int, int, int, int],
    width: int,
    height: int,
    pad_tiles: int,
) -> tuple[int, int, int, int]:
    """Compute uncropped 16x16 tile ROI `[tx0, ty0, tx1, ty1]` padded by `pad_tiles`."""
    n_tx = width // 16
    n_ty = height // 16
    xmin, xmax, ymin, ymax = bbox_px
    tx0 = max(0, (xmin // 16) - pad_tiles)
    ty0 = max(0, (ymin // 16) - pad_tiles)
    tx1 = min(n_tx, (xmax // 16) + 1 + pad_tiles)
    ty1 = min(n_ty, (ymax // 16) + 1 + pad_tiles)
    if tx1 <= tx0 or ty1 <= ty0:
        return (0, 0, n_tx, n_ty)
    return (tx0, ty0, tx1, ty1)


def _mean_roi_fraction(rois_np: np.ndarray, width: int, height: int) -> float:
    """Compute mean foreground tile ROI fraction over all views."""
    total_tiles = float(max(1, (width // 16) * (height // 16)))
    areas = (rois_np[:, 2] - rois_np[:, 0]).astype(np.float64) * (
        rois_np[:, 3] - rois_np[:, 1]
    ).astype(np.float64)
    return float(np.mean(areas / total_tiles))


def _resize_straight_rgba_area(
    rgb_u8: np.ndarray,
    alpha_u8: np.ndarray,
    target_w: int,
    target_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Premultiply, area-resize to `(target_h, target_w)`, and unpremultiply back to straight `uint8`."""
    a_f = alpha_u8.astype(np.float32) * (1.0 / 255.0)
    premult_f = rgb_u8.astype(np.float32) * a_f[:, :, None]
    premult_res = cv2.resize(premult_f, (target_w, target_h), interpolation=cv2.INTER_AREA)
    a_res = np.clip(cv2.resize(a_f, (target_w, target_h), interpolation=cv2.INTER_AREA), 0.0, 1.0)
    rgb_res = np.zeros_like(premult_res)
    fg = a_res > 1e-4
    rgb_res[fg] = premult_res[fg] / a_res[fg, None]
    rgb_out = np.clip(np.rint(rgb_res), 0.0, 255.0).astype(np.uint8)
    alpha_out = np.clip(np.rint(a_res * 255.0), 0.0, 255.0).astype(np.uint8)
    return rgb_out, alpha_out


def _read_rgba_png(img_path: Path, full_w: int, full_h: int) -> np.ndarray:
    """Read and validate `(full_h, full_w, 4)` BGRA uint8 image from disk."""
    bgra = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if bgra is None:
        raise FileNotFoundError(f"Missing image: {img_path}")
    if bgra.ndim != 3 or bgra.shape != (full_h, full_w, 4):
        raise ValueError(f"Expected ({full_h}, {full_w}, 4) RGBA PNG at {img_path}, got {bgra.shape}")
    return bgra


def build_city_gpu_views(
    scene: dict[str, Any],
    res: int = 1024,
    device: str | torch.device = "cuda",
    pad_tiles: int = 2,
) -> dict[str, dict[str, Any]]:
    """
    Stream RGBA PNGs 1-by-1 (< 30 MB CPU RAM peak) into exact straight `uint8` tensors
    at square resolution `res x res` with uncropped 16x16 foreground tile ROIs.
    """
    res_int = int(res)
    if res_int <= 0 or res_int % 16 != 0:
        raise ValueError(f"Resolution `res` must be a positive multiple of 16, got {res}")

    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU requested for build_city_gpu_views, but CUDA is unavailable")

    images_dir = Path(scene["images_dir"])
    names = list(scene["names"])
    n_views = len(names)
    full_w = int(scene["W"])
    full_h = int(scene["H"])
    pad = max(0, int(pad_tiles))

    R_gpu = torch.from_numpy(np.ascontiguousarray(scene["R"], dtype=np.float32)).to(device=dev)
    C_gpu = torch.from_numpy(np.ascontiguousarray(scene["C"], dtype=np.float32)).to(device=dev)

    K_scaled = np.asarray(scene["K_1536"], dtype=np.float32).copy()
    scale_x = float(res_int) / float(full_w)
    scale_y = float(res_int) / float(full_h)
    K_scaled[:, 0] *= scale_x
    K_scaled[:, 2] *= scale_x
    K_scaled[:, 1] *= scale_y
    K_scaled[:, 3] *= scale_y
    K_gpu = torch.from_numpy(np.ascontiguousarray(K_scaled)).to(device=dev, dtype=torch.float32)

    gt_rgb_u8 = torch.empty((n_views, res_int, res_int, 3), dtype=torch.uint8, device=dev)
    gt_alpha_u8 = torch.empty((n_views, res_int, res_int), dtype=torch.uint8, device=dev)
    rois_np = np.empty((n_views, 4), dtype=np.int32)
    bboxes_np = np.empty((n_views, 4), dtype=np.int32)

    same_res = (res_int == full_w) and (res_int == full_h)
    for v, name in enumerate(names):
        bgra = _read_rgba_png(images_dir / name, full_w, full_h)
        rgb_u8 = np.ascontiguousarray(cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2RGB))
        alpha_u8 = np.ascontiguousarray(bgra[:, :, 3])
        del bgra

        if same_res:
            rgb_res, alpha_res = rgb_u8, alpha_u8
        else:
            rgb_res, alpha_res = _resize_straight_rgba_area(rgb_u8, alpha_u8, res_int, res_int)
            del rgb_u8, alpha_u8

        bbox = _bbox_from_alpha(alpha_res, res_int, res_int)
        bboxes_np[v] = bbox
        rois_np[v] = _tile_roi_for_bbox(bbox, res_int, res_int, pad)
        gt_rgb_u8[v].copy_(torch.from_numpy(np.ascontiguousarray(rgb_res)).to(device=dev, dtype=torch.uint8))
        gt_alpha_u8[v].copy_(torch.from_numpy(np.ascontiguousarray(alpha_res)).to(device=dev, dtype=torch.uint8))
        del rgb_res, alpha_res

    rois_gpu = torch.from_numpy(np.ascontiguousarray(rois_np)).to(device=dev, dtype=torch.int32)
    return {
        str(res_int): {
            "W": res_int,
            "H": res_int,
            "full_W": res_int,
            "full_H": res_int,
            "area_scale": 1.0,
            "area_scale_base": 1.0,
            "R": R_gpu,
            "C": C_gpu,
            "K": K_gpu,
            "rois": rois_gpu,
            "rois_cpu": rois_np,
            "bboxes_px": bboxes_np,
            "mean_roi_frac": _mean_roi_fraction(rois_np, res_int, res_int),
            "gt_rgb_u8": gt_rgb_u8,
            "gt_alpha_u8": gt_alpha_u8,
        }
    }


def load_priority_masks_u8(scene: dict[str, Any], res: int) -> np.ndarray:
    """Load `[N, res, res]` uint8 priority masks resized with `cv2.INTER_NEAREST`."""
    res_int = int(res)
    if res_int <= 0:
        raise ValueError(f"Resolution `res` must be positive, got {res}")
    prio_paths = [Path(p) for p in scene["priority_paths"]]
    out = np.empty((len(prio_paths), res_int, res_int), dtype=np.uint8)
    for i, p_path in enumerate(prio_paths):
        mask = cv2.imread(str(p_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise FileNotFoundError(f"Missing priority mask: {p_path}")
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        if mask.shape != (res_int, res_int):
            mask = cv2.resize(mask, (res_int, res_int), interpolation=cv2.INTER_NEAREST)
        out[i] = mask.astype(np.uint8, copy=False)
    return np.ascontiguousarray(out)


# ---------------------------------------------------------------------------
# Brush 800px Seed Builder (Read-Only Stage 2 Scene Check + Caching)
# ---------------------------------------------------------------------------
def _assert_clean_colmap_scene(clean_scene: Path) -> None:
    """Verify `clean_colmap_scene` exists and contains NO `transforms*.json` files without altering it."""
    if not clean_scene.is_dir():
        raise FileNotFoundError(f"Missing clean_colmap_scene directory: {clean_scene}")
    if not (clean_scene / "images").is_dir() or not (clean_scene / "sparse" / "0").is_dir():
        raise FileNotFoundError(f"Incomplete clean_colmap_scene structure in {clean_scene}")
    bad = sorted(clean_scene.glob("transforms*.json"))
    if bad:
        raise RuntimeError(
            f"Found forbidden transforms*.json files in read-only clean_colmap_scene ({clean_scene}): "
            f"{[p.name for p in bad]}. Refusing to modify stage2_sfm."
        )


def _read_ply_vertex_count(ply_path: Path) -> int:
    """Read vertex count from a binary PLY header without loading payload."""
    with ply_path.open("rb") as f:
        while True:
            raw = f.readline()
            if not raw:
                raise EOFError(f"Unexpected EOF in PLY header: {ply_path}")
            ln = raw.decode("ascii", errors="replace").strip()
            if ln.startswith("element vertex "):
                return int(ln.split()[2])
            if ln == "end_header":
                break
    raise ValueError(f"Missing 'element vertex' header in {ply_path}")


def run_brush_800_seed(
    scene: dict[str, Any],
    work_dir: Path | str = STAGE3_A1_DIR,
    force_rebuild: bool = False,
    seed_steps: int = 3500,
    growth_stop_iter: int = 2400,
    max_splats: int = 265000,
    seed_res: int = 800,
) -> tuple[Path, dict[str, Any]]:
    """
    Build or reuse cached 800px Brush SH2 topological warm-start under `<work_dir>/brush_seed_800/`.
    Asserts read-only `clean_colmap_scene` has zero `transforms*.json` files.
    """
    clean_scene = Path(scene["clean_colmap_scene"])
    _assert_clean_colmap_scene(clean_scene)

    steps = int(seed_steps)
    g_stop = int(growth_stop_iter)
    cap_splats = int(max_splats)
    res_seed = int(seed_res)

    seed_dir = Path(work_dir) / "brush_seed_800"
    seed_ply = seed_dir / f"seed_{steps}.ply"
    meta_json = seed_dir / "brush_seed_meta.json"
    log_path = seed_dir / "brush_stage3a.log"

    if (
        not force_rebuild
        and seed_ply.is_file()
        and seed_ply.stat().st_size > 1_000_000
        and meta_json.is_file()
    ):
        try:
            meta = json.loads(meta_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {}
        if (
            int(meta.get("seed_steps", -1)) == steps
            and int(meta.get("growth_stop_iter", -1)) == g_stop
            and int(meta.get("max_splats", -1)) == cap_splats
            and int(meta.get("seed_res", -1)) == res_seed
            and int(meta.get("sh_degree", -1)) == 2
        ):
            print(
                f"[Stage 3a Brush800] Reusing cached seed {seed_ply} "
                f"(wall_s={float(meta.get('wall_s', 0.0)):.2f}s, "
                f"splats={int(meta.get('n_seed_splats', 0)):,})",
                flush=True,
            )
            return seed_ply, meta

    if not BRUSH_EXE.is_file():
        raise FileNotFoundError(f"Missing Brush CLI executable: {BRUSH_EXE}")

    seed_dir.mkdir(parents=True, exist_ok=True)
    for stale_ply in seed_dir.glob("seed_*.ply"):
        stale_ply.unlink()

    cmd = [
        str(BRUSH_EXE),
        str(clean_scene),
        "--total-steps", str(steps),
        "--growth-stop-iter", str(g_stop),
        "--refine-every", "45",
        "--growth-grad-threshold", "0.0000065",
        "--growth-select-fraction", "0.36",
        "--lr-mean", "3.0e-5",
        "--lr-mean-end", "6.0e-7",
        "--lr-scale", "1.6e-2",
        "--lr-scale-end", "2.2e-3",
        "--lr-opac", "2.2e-2",
        "--lr-rotation", "2.0e-3",
        "--lr-coeffs-dc", "3.6e-3",
        "--lr-coeffs-sh-scale", "10.0",
        "--aux-loss-time", "0.72",
        "--mean-noise-weight", "18.0",
        "--sh-degree", "2",
        "--max-splats", str(cap_splats),
        "--max-resolution", str(res_seed),
        "--match-alpha-weight", "0.25",
        "--export-every", str(steps),
        "--export-path", str(seed_dir),
        "--export-name", "seed_{iter}.ply",
    ]
    print(
        f"[Stage 3a Brush800] Running Brush CLI ({res_seed}px, {steps} steps, "
        f"growth_stop={g_stop}, max_splats={cap_splats:,})...",
        flush=True,
    )

    t0 = time.perf_counter()
    with log_path.open("wb") as log_f:
        proc = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, check=False)
    wall_s = time.perf_counter() - t0

    if proc.returncode != 0 or not seed_ply.is_file():
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:] if log_path.is_file() else ""
        raise RuntimeError(f"Brush 800px seed failed (rc={proc.returncode}): {tail}")

    for extra_ply in seed_dir.glob("seed_*.ply"):
        if extra_ply.name != seed_ply.name:
            try:
                extra_ply.unlink()
            except OSError:
                pass

    n_seed_splats = _read_ply_vertex_count(seed_ply)
    meta_payload: dict[str, Any] = {
        "dataset": str(scene.get("dataset", "lowpoly_city")),
        "seed_ply": str(seed_ply),
        "log_path": str(log_path),
        "seed_steps": steps,
        "growth_stop_iter": g_stop,
        "refine_every": 45,
        "max_splats": cap_splats,
        "seed_res": res_seed,
        "sh_degree": 2,
        "n_seed_splats": int(n_seed_splats),
        "ply_size_mb": round(seed_ply.stat().st_size / 1e6, 3),
        "wall_s": round(wall_s, 3),
        "cmd": cmd,
    }
    meta_json.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Stage 3a Brush800] Done in {wall_s:.2f}s -> {seed_ply.name} "
        f"({n_seed_splats:,} splats, {meta_payload['ply_size_mb']:.2f} MB)",
        flush=True,
    )
    return seed_ply, meta_payload


# ---------------------------------------------------------------------------
# PLY Reader, Normalization, Denormalization, Pruning & `.splat` Export
# ---------------------------------------------------------------------------
def _rodrigues_batch_np(w: np.ndarray) -> np.ndarray:
    """Convert axis-angle vectors `[N, 3]` to rotation matrices `[N, 3, 3]` in NumPy."""
    n = len(w)
    if n == 0:
        return np.empty((0, 3, 3), dtype=np.float32)
    w64 = np.asarray(w, dtype=np.float64)
    th2 = np.sum(w64 * w64, axis=1)
    th = np.sqrt(np.maximum(th2, 1e-24))
    small = th2 < 1e-10
    k = w64 / th[:, None]
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    s = np.sin(th)
    c = np.cos(th)
    omc = 1.0 - c
    R = np.empty((n, 3, 3), dtype=np.float32)
    R[:, 0, 0] = c + kx * kx * omc
    R[:, 0, 1] = kx * ky * omc - kz * s
    R[:, 0, 2] = kx * kz * omc + ky * s
    R[:, 1, 0] = ky * kx * omc + kz * s
    R[:, 1, 1] = c + ky * ky * omc
    R[:, 1, 2] = ky * kz * omc - kx * s
    R[:, 2, 0] = kz * kx * omc - ky * s
    R[:, 2, 1] = kz * ky * omc + kx * s
    R[:, 2, 2] = c + kz * kz * omc
    if np.any(small):
        ws = w64[small]
        Rs = np.zeros((len(ws), 3, 3), dtype=np.float32)
        Rs[:, 0, 0] = 1.0
        Rs[:, 1, 1] = 1.0
        Rs[:, 2, 2] = 1.0
        Rs[:, 0, 1] = -ws[:, 2]
        Rs[:, 0, 2] = ws[:, 1]
        Rs[:, 1, 0] = ws[:, 2]
        Rs[:, 1, 2] = -ws[:, 0]
        Rs[:, 2, 0] = -ws[:, 1]
        Rs[:, 2, 1] = ws[:, 0]
        R[small] = Rs
    return R


def _quat_wxyz_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    """Convert `[N, 4]` `wxyz` quaternions to `[N, 3, 3]` rotation matrices."""
    n = len(q)
    if n == 0:
        return np.empty((0, 3, 3), dtype=np.float32)
    q64 = np.asarray(q, dtype=np.float64)
    q64 = q64 / np.maximum(np.linalg.norm(q64, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q64[:, 0], q64[:, 1], q64[:, 2], q64[:, 3]
    R = np.empty((n, 3, 3), dtype=np.float32)
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - w * z)
    R[:, 0, 2] = 2.0 * (x * z + w * y)
    R[:, 1, 0] = 2.0 * (x * y + w * z)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - w * x)
    R[:, 2, 0] = 2.0 * (x * z - w * y)
    R[:, 2, 1] = 2.0 * (y * z + w * x)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def _rotmat_to_quat_wxyz_np(R: np.ndarray) -> np.ndarray:
    """Convert `[N, 3, 3]` rotation matrices to canonical (`w >= 0`) `[N, 4]` `wxyz` quaternions."""
    n = len(R)
    q = np.empty((n, 4), dtype=np.float32)
    if n == 0:
        return q
    R64 = np.asarray(R, dtype=np.float64)
    q64 = np.empty((n, 4), dtype=np.float64)
    tr = R64[:, 0, 0] + R64[:, 1, 1] + R64[:, 2, 2]

    m0 = tr > 0.0
    if np.any(m0):
        s = np.sqrt(np.maximum(tr[m0] + 1.0, 1e-12)) * 2.0
        q64[m0, 0] = 0.25 * s
        q64[m0, 1] = (R64[m0, 2, 1] - R64[m0, 1, 2]) / s
        q64[m0, 2] = (R64[m0, 0, 2] - R64[m0, 2, 0]) / s
        q64[m0, 3] = (R64[m0, 1, 0] - R64[m0, 0, 1]) / s

    m1 = (~m0) & (R64[:, 0, 0] > R64[:, 1, 1]) & (R64[:, 0, 0] > R64[:, 2, 2])
    if np.any(m1):
        s = np.sqrt(np.maximum(1.0 + R64[m1, 0, 0] - R64[m1, 1, 1] - R64[m1, 2, 2], 1e-12)) * 2.0
        q64[m1, 0] = (R64[m1, 2, 1] - R64[m1, 1, 2]) / s
        q64[m1, 1] = 0.25 * s
        q64[m1, 2] = (R64[m1, 0, 1] + R64[m1, 1, 0]) / s
        q64[m1, 3] = (R64[m1, 0, 2] + R64[m1, 2, 0]) / s

    m2 = (~m0) & (~m1) & (R64[:, 1, 1] > R64[:, 2, 2])
    if np.any(m2):
        s = np.sqrt(np.maximum(1.0 + R64[m2, 1, 1] - R64[m2, 0, 0] - R64[m2, 2, 2], 1e-12)) * 2.0
        q64[m2, 0] = (R64[m2, 0, 2] - R64[m2, 2, 0]) / s
        q64[m2, 1] = (R64[m2, 0, 1] + R64[m2, 1, 0]) / s
        q64[m2, 2] = 0.25 * s
        q64[m2, 3] = (R64[m2, 1, 2] + R64[m2, 2, 1]) / s

    m3 = (~m0) & (~m1) & (~m2)
    if np.any(m3):
        s = np.sqrt(np.maximum(1.0 + R64[m3, 2, 2] - R64[m3, 0, 0] - R64[m3, 1, 1], 1e-12)) * 2.0
        q64[m3, 0] = (R64[m3, 1, 0] - R64[m3, 0, 1]) / s
        q64[m3, 1] = (R64[m3, 0, 2] + R64[m3, 2, 0]) / s
        q64[m3, 2] = (R64[m3, 1, 2] + R64[m3, 2, 1]) / s
        q64[m3, 3] = 0.25 * s

    q64 /= np.maximum(np.linalg.norm(q64, axis=1, keepdims=True), 1e-12)
    q64 *= np.where(q64[:, 0:1] < 0.0, -1.0, 1.0)
    q[:] = q64.astype(np.float32)
    return q


def _load_ply_structured(ply_path: Path | str) -> tuple[np.ndarray, list[str]]:
    """Read a binary little-endian 3DGS PLY file into a structured NumPy array and property list."""
    type_map = {
        "float": "<f4",
        "float32": "<f4",
        "double": "<f8",
        "float64": "<f8",
        "uchar": "u1",
        "uint8": "u1",
        "int": "<i4",
        "int32": "<i4",
        "uint": "<u4",
        "uint32": "<u4",
        "short": "<i2",
        "int16": "<i2",
        "ushort": "<u2",
        "uint16": "<u2",
    }
    p = Path(ply_path)
    with p.open("rb") as f:
        props: list[str] = []
        dtypes: list[tuple[str, str]] = []
        n_verts = 0
        fmt = "binary_little_endian"
        while True:
            raw = f.readline()
            if not raw:
                raise EOFError(f"Unexpected EOF reading PLY header: {p}")
            ln = raw.decode("ascii", errors="replace").strip()
            if ln.startswith("format "):
                fmt = ln.split()[1]
            elif ln.startswith("element vertex "):
                n_verts = int(ln.split()[2])
            elif ln.startswith("property "):
                toks = ln.split()
                if len(toks) >= 3 and toks[1] != "list":
                    ptype, pname = toks[1], toks[2]
                    if ptype not in type_map:
                        raise ValueError(f"Unsupported PLY property type '{ptype}' in {p}")
                    props.append(pname)
                    dtypes.append((pname, type_map[ptype]))
            elif ln == "end_header":
                break
        if fmt != "binary_little_endian":
            raise ValueError(f"Unsupported PLY format '{fmt}' in {p}")
        arr = np.fromfile(f, dtype=np.dtype(dtypes), count=n_verts).copy()
    return arr, props


def load_ply_to_norm_tensors(
    ply_path: Path | str,
    scene: dict[str, Any],
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Load world-space 3DGS PLY into normalized `(params [N, 13], sh_rest [N, 8, 3])`
    matching `mod_04_stage2_v3_ab_runner.py` normalization conventions.
    """
    arr, props = _load_ply_structured(ply_path)
    n = int(len(arr))
    sc = np.asarray(scene["scene_center"], dtype=np.float32).reshape(1, 3)
    ext = float(scene["cam_extent"])

    p_np = np.zeros((n, 13), dtype=np.float32)
    sh_np = np.zeros((n, 8, 3), dtype=np.float32)
    dev = torch.device(device)
    if n == 0:
        return torch.from_numpy(p_np).to(dev), torch.from_numpy(sh_np).to(dev)

    p_np[:, 0:3] = (np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32) - sc) / ext
    p_np[:, 3:6] = np.column_stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]]).astype(np.float32) - math.log(ext)

    q = np.column_stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]]).astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    q *= np.where(q[:, 0:1] < 0.0, -1.0, 1.0)
    sin_half = np.linalg.norm(q[:, 1:4], axis=1, keepdims=True)
    ang = 2.0 * np.arctan2(sin_half, np.clip(q[:, 0:1], -1.0, 1.0))
    axis = q[:, 1:4] / np.maximum(sin_half, 1e-12)
    p_np[:, 6:9] = np.where(sin_half > 1e-8, axis * ang, 2.0 * q[:, 1:4]).astype(np.float32)

    p_np[:, 9] = np.clip(arr["opacity"].astype(np.float32), -11.0, 11.0)
    f_dc_np = np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).astype(np.float32)
    p_np[:, 10:13] = np.clip(0.5 + C0 * f_dc_np, -2.5, 3.5)

    n_rest = sum(1 for pr in props if pr.startswith("f_rest_"))
    if n_rest >= 3:
        n_coeffs = n_rest // 3
        k_max = min(8, n_coeffs)
        for ch in range(3):
            for k in range(k_max):
                sh_np[:, k, ch] = arr[f"f_rest_{ch * n_coeffs + k}"].astype(np.float32)

    return torch.from_numpy(p_np).to(dev), torch.from_numpy(sh_np).to(dev)


def denorm_to_world_dict(
    params: torch.Tensor | np.ndarray,
    sh_rest: torch.Tensor | np.ndarray | None,
    scene: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Convert normalized `(params [N, 13], sh_rest [N, 8, 3])` back into world-space arrays."""
    p = (
        params.detach().cpu().numpy().astype(np.float32)
        if isinstance(params, torch.Tensor)
        else np.asarray(params, dtype=np.float32)
    )
    if p.ndim != 2 or p.shape[1] < 13:
        raise ValueError(f"Expected params shape [N, >=13], got {p.shape}")

    n = int(p.shape[0])
    sc = np.asarray(scene["scene_center"], dtype=np.float32).reshape(1, 3)
    ext = float(scene["cam_extent"])

    xyz_world = (p[:, 0:3] * ext + sc).astype(np.float32)
    scale_log_world = (p[:, 3:6] + math.log(ext)).astype(np.float32)
    scale_world = np.exp(np.clip(scale_log_world, -30.0, 20.0)).astype(np.float32)
    rot_mats = _rodrigues_batch_np(p[:, 6:9])
    quat_wxyz = _rotmat_to_quat_wxyz_np(rot_mats)
    opacity_logit = p[:, 9].astype(np.float32)
    opacity = (1.0 / (1.0 + np.exp(-np.clip(opacity_logit, -60.0, 60.0)))).astype(np.float32)
    rgb_dc = p[:, 10:13].astype(np.float32)
    f_dc = ((rgb_dc - 0.5) / C0).astype(np.float32)

    if sh_rest is not None:
        sh_arr = (
            sh_rest.detach().cpu().numpy().astype(np.float32)
            if isinstance(sh_rest, torch.Tensor)
            else np.asarray(sh_rest, dtype=np.float32)
        )
        sh_n83 = sh_arr.reshape(n, 8, 3) if n > 0 else np.zeros((0, 8, 3), dtype=np.float32)
    else:
        sh_n83 = np.zeros((n, 8, 3), dtype=np.float32)

    f_rest = np.transpose(sh_n83, (0, 2, 1)).reshape(n, 24).astype(np.float32)

    return {
        "xyz_world": xyz_world,
        "scale_log_world": scale_log_world,
        "scale_world": scale_world,
        "rot_mats": rot_mats,
        "quat_wxyz": quat_wxyz,
        "opacity_logit": opacity_logit,
        "opacity": opacity,
        "rgb_dc": rgb_dc,
        "f_dc": f_dc,
        "sh_rest": sh_n83,
        "f_rest": f_rest,
    }


def prune_seed_tensors(
    params: torch.Tensor,
    sh_rest: torch.Tensor,
    min_op: float = 0.020,
    min_keep: int = 50000,
    return_stats: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """
    Prune transparent ghost splats (`sigmoid(opacity) < min_op`) only if total > `min_keep`
    and at least `min_keep` alive splats remain.
    """
    n_raw = int(params.shape[0])
    n_kept = n_raw
    if n_raw > int(min_keep):
        alive = torch.sigmoid(params[:, 9]) >= float(min_op)
        n_alive = int(alive.sum().item())
        if n_alive >= int(min_keep):
            params = params[alive].contiguous()
            sh_rest = sh_rest[alive].contiguous()
            n_kept = n_alive
    if return_stats:
        return params, sh_rest, {"before": n_raw, "after": n_kept, "pruned": n_raw - n_kept}
    return params, sh_rest


def write_world_ply_sh2(
    ply_path: Path | str,
    xyz_world: np.ndarray,
    scale_log_world: np.ndarray,
    quat_wxyz: np.ndarray,
    opacity_logit: np.ndarray,
    f_dc: np.ndarray,
    f_rest: np.ndarray | None = None,
) -> Path:
    """Write a binary little-endian SH2 3DGS PLY file (`f_rest_0..23` channel-major)."""
    n = int(len(xyz_world))
    if f_rest is None:
        f_rest_arr = np.zeros((n, 24), dtype=np.float32)
    else:
        f_rest_arr = np.asarray(f_rest, dtype=np.float32).reshape(n, 24)

    props = (
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{k}" for k in range(24)]
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    )
    arr = np.zeros((n, len(props)), dtype="<f4")
    if n > 0:
        arr[:, 0:3] = np.asarray(xyz_world, dtype=np.float32)
        arr[:, 6:9] = np.asarray(f_dc, dtype=np.float32)
        arr[:, 9:33] = f_rest_arr
        arr[:, 33] = np.asarray(opacity_logit, dtype=np.float32).reshape(n)
        arr[:, 34:37] = np.asarray(scale_log_world, dtype=np.float32)
        arr[:, 37:41] = np.asarray(quat_wxyz, dtype=np.float32)

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        + "".join(f"property float {nm}\n" for nm in props)
        + "end_header\n"
    ).encode("ascii")

    out_p = Path(ply_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as f:
        f.write(header)
        f.write(arr.tobytes())
    return out_p


def export_splat_32b(
    out_path: Path | str,
    xyz: np.ndarray,
    scale: np.ndarray,
    rgba_u8: np.ndarray,
    quat_wxyz: np.ndarray,
    opacity_f32: np.ndarray,
) -> int:
    """Write standard 32-byte/splat `.splat` binary sorted descending by `opacity * prod(scale)`."""
    rec_dtype = np.dtype(
        [
            ("pos", "<f4", (3,)),
            ("scale", "<f4", (3,)),
            ("rgba", "u1", (4,)),
            ("rot", "u1", (4,)),
        ]
    )
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    n = int(len(xyz))
    if n == 0:
        np.empty((0,), dtype=rec_dtype).tofile(str(out_p))
        return 0

    importance = opacity_f32 * np.prod(scale, axis=1)
    order = np.argsort(-importance)

    buf = np.empty(n, dtype=rec_dtype)
    buf["pos"] = xyz[order].astype(np.float32)
    buf["scale"] = scale[order].astype(np.float32)
    buf["rgba"] = rgba_u8[order]
    buf["rot"] = np.clip(np.round(quat_wxyz[order] * 128.0 + 128.0), 0, 255).astype(np.uint8)
    buf.tofile(str(out_p))
    return n


def export_splat_32b_from_ply_or_tensors(
    out_splat_path: Path | str,
    ply_path: Path | str | None = None,
    params: torch.Tensor | np.ndarray | None = None,
    scene: dict[str, Any] | None = None,
    min_opacity: float = 0.015,
    y_up: bool = True,
) -> dict[str, Any]:
    """
    Export standard 32-byte/splat `.splat` binary from either a world-space PLY
    or normalized `params [N, 13]` + `scene`, with optional Z-up -> Y-up transform.
    """
    if (ply_path is None) == (params is None):
        raise ValueError("Provide exactly one of `ply_path` or `params`.")

    if ply_path is not None:
        arr, _ = _load_ply_structured(ply_path)
        n_total = int(len(arr))
        if n_total == 0:
            export_splat_32b(out_splat_path, np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 4), dtype=np.uint8), np.empty((0, 4)), np.empty((0,)))
            return {"splat_path": str(out_splat_path), "n_total": 0, "n_exported": 0, "size_bytes": 0, "y_up": bool(y_up)}
        op_logit = np.clip(arr["opacity"].astype(np.float64), -60.0, 60.0)
        opac_all = (1.0 / (1.0 + np.exp(-op_logit))).astype(np.float32)
        keep = opac_all >= float(min_opacity)
        arr = arr[keep]
        opac = opac_all[keep]
        xyz_zup = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
        scale_world = np.exp(
            np.clip(np.column_stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]]).astype(np.float64), -30.0, 20.0)
        ).astype(np.float32)
        rot_q = np.column_stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]]).astype(np.float64)
        rot_q /= np.maximum(np.linalg.norm(rot_q, axis=1, keepdims=True), 1e-12)
        f_dc = np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).astype(np.float32)
        rgb_dc = np.clip(0.5 + C0 * f_dc, 0.0, 1.0)
    else:
        if scene is None:
            raise ValueError("`scene` is required when exporting `.splat` from normalized `params`.")
        w = denorm_to_world_dict(params, None, scene)
        n_total = int(len(w["opacity"]))
        keep = w["opacity"] >= float(min_opacity)
        opac = w["opacity"][keep]
        xyz_zup = w["xyz_world"][keep].astype(np.float64)
        scale_world = w["scale_world"][keep]
        rot_q = w["quat_wxyz"][keep].astype(np.float64)
        rgb_dc = np.clip(w["rgb_dc"][keep], 0.0, 1.0)

    n_kept = int(len(opac))
    if n_kept == 0:
        export_splat_32b(out_splat_path, np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 4), dtype=np.uint8), np.empty((0, 4)), np.empty((0,)))
        return {"splat_path": str(out_splat_path), "n_total": n_total, "n_exported": 0, "size_bytes": 0, "y_up": bool(y_up)}

    if y_up:
        xyz_out = (xyz_zup @ R_YUP_DEFAULT.T).astype(np.float32)
        R_g = _quat_wxyz_to_rotmat_np(rot_q).astype(np.float64)
        R_g_up = np.einsum("ij,njk->nik", R_YUP_DEFAULT, R_g).astype(np.float32)
        quat_out = _rotmat_to_quat_wxyz_np(R_g_up)
    else:
        xyz_out = xyz_zup.astype(np.float32)
        quat_out = (rot_q * np.where(rot_q[:, 0:1] < 0.0, -1.0, 1.0)).astype(np.float32)

    rgba_u8 = np.empty((n_kept, 4), dtype=np.uint8)
    rgba_u8[:, :3] = np.clip(np.rint(rgb_dc * 255.0), 0.0, 255.0).astype(np.uint8)
    rgba_u8[:, 3] = np.clip(np.rint(opac * 255.0), 0.0, 255.0).astype(np.uint8)

    n_exported = export_splat_32b(out_splat_path, xyz_out, scale_world, rgba_u8, quat_out, opac)
    out_p = Path(out_splat_path)
    return {
        "splat_path": str(out_p),
        "n_total": n_total,
        "n_exported": int(n_exported),
        "size_bytes": int(out_p.stat().st_size),
        "y_up": bool(y_up),
    }


# ---------------------------------------------------------------------------
# CPU-Only Self-Test
# ---------------------------------------------------------------------------
def _run_self_test() -> dict[str, Any]:
    """Fast CPU-only self-test (no CUDA, no Brush CLI): scene load, 256px CPU pack, PLY & `.splat` roundtrip."""
    t0 = time.perf_counter()
    scene = load_city_stage2_scene()

    assert scene["dataset"] == "lowpoly_city"
    assert len(scene["names"]) == 50, f"Expected 50 views, got {len(scene['names'])}"
    assert scene["n_sift_points"] == 4580, f"Expected 4580 SIFT points, got {scene['n_sift_points']}"
    assert scene["sift_xyz_world"].shape == (4580, 3)
    assert scene["sift_rgb"].shape == (4580, 3)
    assert len(scene["priority_paths"]) == 50, f"Expected 50 priority paths, got {len(scene['priority_paths'])}"
    assert len(scene["el_degs"]) == 50 and len(scene["az_degs"]) == 50

    clean_scene = Path(scene["clean_colmap_scene"])
    _assert_clean_colmap_scene(clean_scene)
    assert len(list(clean_scene.glob("transforms*.json"))) == 0

    mon = scene["monitor_ids"]
    live = scene["live_view_ids"]
    assert len(mon) == 10 and len(set(mon)) == 10, f"Expected 10 unique monitor_ids, got {mon}"
    expected_mon_counts = {
        "tierA_mid_full": 2,
        "tierB_low_full": 2,
        "tierC_high_full": 2,
        "tierE_closeup": 4,
    }
    for grp, exp_cnt in expected_mon_counts.items():
        got_cnt = sum(1 for idx in mon if scene["groups"][idx] == grp)
        assert got_cnt == exp_cnt, f"Expected {exp_cnt} monitor views for {grp}, got {got_cnt}"
    assert len(live) == 2 and len(set(live)) == 2
    assert scene["groups"][live[0]] == "tierA_mid_full"
    assert scene["groups"][live[1]] == "tierE_closeup" and "center" in scene["names"][live[1]].lower()

    # CPU-only 256px view packing & priority mask loading
    views = build_city_gpu_views(scene, res=256, device="cpu", pad_tiles=2)
    v256 = views["256"]
    assert v256["W"] == 256 and v256["H"] == 256
    assert v256["full_W"] == 256 and v256["full_H"] == 256
    assert v256["area_scale"] == 1.0 and v256["area_scale_base"] == 1.0
    assert v256["gt_rgb_u8"].device.type == "cpu" and v256["gt_rgb_u8"].dtype == torch.uint8
    assert v256["gt_rgb_u8"].shape == (50, 256, 256, 3)
    assert v256["gt_alpha_u8"].dtype == torch.uint8 and v256["gt_alpha_u8"].shape == (50, 256, 256)
    assert v256["rois"].shape == (50, 4) and v256["rois"].dtype == torch.int32
    assert v256["bboxes_px"].shape == (50, 4) and v256["bboxes_px"].dtype == np.int32
    rois_np = v256["rois_cpu"]
    assert np.all(rois_np[:, 0] >= 0) and np.all(rois_np[:, 1] >= 0)
    assert np.all(rois_np[:, 2] <= 16) and np.all(rois_np[:, 3] <= 16)
    assert np.all(rois_np[:, 2] > rois_np[:, 0]) and np.all(rois_np[:, 3] > rois_np[:, 1])

    prio_u8 = load_priority_masks_u8(scene, res=256)
    assert prio_u8.shape == (50, 256, 256) and prio_u8.dtype == np.uint8
    assert int(prio_u8.max()) > 0

    # Synthetic binary PLY roundtrip, pruning, and 32-byte .splat export in temp dir
    rng = np.random.default_rng(2026)
    n_syn = 64
    xyz_gt = rng.uniform(-0.35, 0.35, size=(n_syn, 3)).astype(np.float32)
    scale_log_gt = rng.uniform(-7.0, -3.5, size=(n_syn, 3)).astype(np.float32)
    q_raw = rng.normal(size=(n_syn, 4)).astype(np.float64)
    q_raw[0] = np.array([1.0, 1e-10, -2e-10, 1.5e-10])  # Near-identity edge case
    q_raw /= np.linalg.norm(q_raw, axis=1, keepdims=True)
    q_raw *= np.where(q_raw[:, 0:1] < 0.0, -1.0, 1.0)
    quat_gt = q_raw.astype(np.float32)
    op_logit_gt = rng.uniform(-3.0, 3.0, size=(n_syn,)).astype(np.float32)
    rgb_dc_gt = rng.uniform(0.05, 0.95, size=(n_syn, 3)).astype(np.float32)
    f_dc_gt = ((rgb_dc_gt - 0.5) / C0).astype(np.float32)
    f_rest_gt = rng.normal(0.0, 0.15, size=(n_syn, 24)).astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        syn_ply = tmp_dir / "synthetic_seed.ply"
        write_world_ply_sh2(syn_ply, xyz_gt, scale_log_gt, quat_gt, op_logit_gt, f_dc_gt, f_rest_gt)

        params_t, sh_rest_t = load_ply_to_norm_tensors(syn_ply, scene, device="cpu")
        assert params_t.shape == (n_syn, 13) and params_t.device.type == "cpu"
        assert sh_rest_t.shape == (n_syn, 8, 3) and sh_rest_t.device.type == "cpu"

        denorm = denorm_to_world_dict(params_t, sh_rest_t, scene)
        err_xyz = float(np.max(np.abs(denorm["xyz_world"] - xyz_gt)))
        err_scl = float(np.max(np.abs(denorm["scale_log_world"] - scale_log_gt)))
        err_op = float(np.max(np.abs(denorm["opacity_logit"] - op_logit_gt)))
        err_fdc = float(np.max(np.abs(denorm["f_dc"] - f_dc_gt)))
        err_frest = float(np.max(np.abs(denorm["f_rest"] - f_rest_gt)))
        R_gt = _quat_wxyz_to_rotmat_np(quat_gt)
        err_rot = float(np.max(np.abs(denorm["rot_mats"] - R_gt)))
        max_rt_err = max(err_xyz, err_scl, err_op, err_fdc, err_frest, err_rot)
        assert max_rt_err < 1e-5, f"PLY roundtrip error too high: {max_rt_err:.3e}"

        # Prune guard check: min_keep=50000 keeps all 64, while min_keep=10 prunes low opacity
        p_keep_all, sh_keep_all = prune_seed_tensors(params_t, sh_rest_t, min_op=0.020, min_keep=50000)
        assert int(p_keep_all.shape[0]) == n_syn and int(sh_keep_all.shape[0]) == n_syn
        p_pruned, sh_pruned, prune_stats = prune_seed_tensors(
            params_t, sh_rest_t, min_op=0.50, min_keep=10, return_stats=True
        )
        assert int(p_pruned.shape[0]) == prune_stats["after"] and prune_stats["after"] <= n_syn
        assert int(sh_pruned.shape[0]) == prune_stats["after"]

        # .splat 32-byte export from both PLY and normalized tensors
        splat_ply_info = export_splat_32b_from_ply_or_tensors(tmp_dir / "from_ply.splat", ply_path=syn_ply)
        splat_ten_info = export_splat_32b_from_ply_or_tensors(
            tmp_dir / "from_ten.splat", params=params_t, scene=scene
        )
        assert splat_ply_info["size_bytes"] == 32 * splat_ply_info["n_exported"]
        assert splat_ten_info["size_bytes"] == 32 * splat_ten_info["n_exported"]
        assert splat_ply_info["n_exported"] == splat_ten_info["n_exported"] > 0

        # Verify transforms*.json refusal on a synthetic temp scene dir (never touching real stage2_sfm)
        bad_scene_dir = tmp_dir / "bad_scene"
        (bad_scene_dir / "images").mkdir(parents=True)
        (bad_scene_dir / "sparse" / "0").mkdir(parents=True)
        (bad_scene_dir / "transforms.json").write_text("{}", encoding="utf-8")
        raised = False
        try:
            run_brush_800_seed({"clean_colmap_scene": str(bad_scene_dir)}, work_dir=tmp_dir)
        except RuntimeError:
            raised = True
        assert raised, "Expected RuntimeError when transforms.json exists in clean_colmap_scene"

    elapsed_s = time.perf_counter() - t0
    summary = {
        "status": "PASS",
        "dataset": scene["dataset"],
        "n_views": len(scene["names"]),
        "full_res": [scene["W"], scene["H"]],
        "n_sift_points": scene["n_sift_points"],
        "n_priority_paths": len(scene["priority_paths"]),
        "group_counts": {g: len(scene["group_indices"][g]) for g in GROUP_ORDER},
        "monitor_ids": mon,
        "live_view_ids": live,
        "pack_256_shape": list(v256["gt_rgb_u8"].shape),
        "pack_256_mean_roi_frac": round(v256["mean_roi_frac"], 4),
        "priority_u8_shape": list(prio_u8.shape),
        "ply_roundtrip_max_err": float(f"{max_rt_err:.3e}"),
        "splat_32b_exported": splat_ply_info["n_exported"],
        "elapsed_s": round(elapsed_s, 3),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    """CLI entrypoint for inspecting Stage 2 lowpoly city scene or running CPU-only self-test."""
    parser = argparse.ArgumentParser(
        description="Module A1-01: Lowpoly City Stage 2 Scene Loader, Packer & Brush 800px Seed Utilities"
    )
    parser.add_argument("--self-test", action="store_true", help="Run CPU-only self-test and exit")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
    else:
        scene = load_city_stage2_scene()
        print(
            f"Loaded '{scene['dataset']}': views={len(scene['names'])}, "
            f"res={scene['W']}x{scene['H']}, sift_pts={scene['n_sift_points']}, "
            f"priority_maps={len(scene['priority_paths'])}, "
            f"monitor_ids={scene['monitor_ids']}, live_view_ids={scene['live_view_ids']} "
            f"({scene['elapsed_s']:.4f}s)"
        )


if __name__ == "__main__":
    main()
