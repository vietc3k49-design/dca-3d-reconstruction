#!/usr/bin/env python3
"""
Module 1 (v3): Multi-Dataset Scene Loader, GPU uint8 VRAM Packer, and Stage 2a Brush Seed Builder.

Supports both `"multiscale36"` (default) and `"uniform36"` COLMAP sparse reconstructions:
  1. Fast COLMAP `cameras.txt`, `images.txt`, and `points3D.txt` ingestion (< 0.1s).
  2. Dataset-aware view grouping (`full_mid`, `full_low_hi`, `close_face`, `close_plum_table`
     for `multiscale36`; `tier1_top`..`tier4_bot` for `uniform36`) and stratified 8-view
     monitor + 2-view live preview selection.
  3. Streaming single-image PNG ingestion (< 30 MB CPU RAM peak) into exact lossless
     `uint8` GPU tensors (`gt_rgb_u8` + `gt_alpha_u8`, ~324 MiB / ~340 MB at 1536px)
     with per-view 16x16 foreground tile ROIs (`rois [N, 4] int32`).
  4. Headless Stage 2a native-resolution Brush SH2 topological warm-start (`brush_app.exe`)
     with clean `transforms*.json` removal, caching, and optional live dashboard updates.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


WORK_DIR = Path(__file__).resolve().parent
BRUSH_EXE = Path(r"C:\doan\tools\brush\brush_app.exe")

DATASET_CONFIGS: dict[str, dict[str, Any]] = {
    "multiscale36": {
        "clean_colmap_scene": Path(
            r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\clean_colmap_scene"
        ),
        "sparse_txt_dir": Path(
            r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\sparse_txt\0"
        ),
        "images_dir": Path(
            r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\clean_colmap_scene\images"
        ),
        "gt_meta_json": Path(
            r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_multiscale36_dca\capture_1536\cameras_meta.json"
        ),
        "old36_ply_path": Path(
            r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\gs_out\s3_dca_splats_4400.ply"
        ),
        "group_order": ("full_mid", "full_low_hi", "close_face", "close_plum_table"),
        "group_labels": {
            "full_mid": "Toàn thân +12°",
            "full_low_hi": "Thấp/Cao -6°/+36°",
            "close_face": "Cận Mặt/Lưng",
            "close_plum_table": "Hoa Mai/Bàn",
        },
    },
    "uniform36": {
        "clean_colmap_scene": Path(
            r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_uniform36_4tier\clean_colmap_scene"
        ),
        "sparse_txt_dir": Path(
            r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_uniform36_4tier\sparse_txt\0"
        ),
        "images_dir": Path(
            r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_uniform36_4tier\clean_colmap_scene\images"
        ),
        "gt_meta_json": Path(
            r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_uniform36_4tier\gt_eval\cameras_meta.json"
        ),
        "old36_ply_path": Path(
            r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\gs_out\s3_dca_splats_4400.ply"
        ),
        "group_order": ("tier1_top", "tier2_mid", "tier3_low", "tier4_bot"),
        "group_labels": {
            "tier1_top": "T1 (+38 deg)",
            "tier2_mid": "T2 (+10 deg)",
            "tier3_low": "T3 (-16 deg)",
            "tier4_bot": "T4 (-38 deg)",
        },
    },
}


def _get_dataset_cfg(dataset: str) -> dict[str, Any]:
    """Return dataset configuration or raise ValueError for unknown dataset names."""
    if dataset not in DATASET_CONFIGS:
        raise ValueError(
            f"Unsupported dataset '{dataset}'. Expected one of {sorted(DATASET_CONFIGS.keys())}."
        )
    return DATASET_CONFIGS[dataset]


def get_group_order(dataset: str = "multiscale36") -> tuple[str, ...]:
    """Return ordered view-group identifiers for the requested dataset."""
    return tuple(_get_dataset_cfg(dataset)["group_order"])


def get_group_labels(dataset: str = "multiscale36") -> dict[str, str]:
    """Return human-readable display labels keyed by group id for the dataset."""
    return dict(_get_dataset_cfg(dataset)["group_labels"])


TIER_ORDER = get_group_order("uniform36")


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
    """Parse COLMAP `points3D.txt` into `(xyz [M, 3] float64, rgb [M, 3] float32 in [0, 1])`."""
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
    return np.array(xyz_list, dtype=np.float64), np.array(rgb_list, dtype=np.float32)


def classify_view_group(
    name: str,
    C_world: np.ndarray,
    scene_center: np.ndarray,
    dataset: str = "multiscale36",
) -> tuple[str, float, float]:
    """Assign view group id for `dataset` and extract `(el_deg, az_deg)` from name or geometry."""
    _get_dataset_cfg(dataset)
    el_match = re.search(r"_el([+-]?\d+(?:\.\d+)?)", name)
    az_match = re.search(r"_az(\d+(?:\.\d+)?)", name)

    rel = np.asarray(C_world, dtype=np.float64) - np.asarray(scene_center, dtype=np.float64)
    horiz = math.hypot(float(rel[0]), float(rel[1]))
    el_geom = math.degrees(math.atan2(float(rel[2]), max(horiz, 1e-8)))
    az_geom = math.degrees(math.atan2(float(rel[1]), float(rel[0]))) % 360.0

    el_deg = float(el_match.group(1)) if el_match else el_geom
    az_deg = float(az_match.group(1)) if az_match else az_geom

    if dataset == "multiscale36":
        if "_full_mid_" in name:
            return "full_mid", el_deg, az_deg
        if "_full_low_" in name or "_full_hi_" in name:
            return "full_low_hi", el_deg, az_deg
        if "_close_face_" in name:
            return "close_face", el_deg, az_deg
        if "_close_plum_" in name or "_close_table_" in name:
            return "close_plum_table", el_deg, az_deg
        # Fallback if naming tags are missing
        if el_deg >= 25.0 or el_deg < 0.0:
            return "full_low_hi", el_deg, az_deg
        if el_deg >= 15.0:
            return "close_plum_table", el_deg, az_deg
        if el_deg >= 10.0:
            return "full_mid", el_deg, az_deg
        return "close_face", el_deg, az_deg

    for tier_name in get_group_order("uniform36"):
        if tier_name in name:
            return tier_name, el_deg, az_deg
    if el_deg >= 25.0:
        return "tier1_top", el_deg, az_deg
    if el_deg >= 0.0:
        return "tier2_mid", el_deg, az_deg
    if el_deg >= -25.0:
        return "tier3_low", el_deg, az_deg
    return "tier4_bot", el_deg, az_deg


def _ang_dist_deg(a: float, b: float) -> float:
    """Return shortest unsigned angular distance in degrees on `[0, 180]`."""
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


def _pick_pair_by_subtags(
    records: list[dict[str, Any]],
    idxs: list[int],
    tag_a: str,
    tag_b: str,
) -> list[int]:
    """Deterministically pick 2 views from `idxs`, preferring one from `tag_a` and one from `tag_b`."""
    if len(idxs) < 2:
        return list(idxs)
    sub_a = [i for i in idxs if tag_a in records[i]["name"]]
    first = sub_a[0] if sub_a else idxs[0]
    sub_b = [i for i in idxs if i != first and tag_b in records[i]["name"]]
    if sub_b:
        return [first, sub_b[0]]
    remaining = [i for i in idxs if i != first]
    return [first, remaining[len(remaining) // 2]]


def select_monitor_and_live_views_v3(
    records: list[dict[str, Any]],
    dataset: str = "multiscale36",
) -> tuple[list[int], list[int], dict[str, list[int]]]:
    """Select 8 stratified `monitor_ids` (2 per group) and 2 `live_view_ids` for `dataset`."""
    group_order = get_group_order(dataset)
    group_indices: dict[str, list[int]] = {grp: [] for grp in group_order}
    for idx, rec in enumerate(records):
        grp = rec.get("group") or rec.get("tier")
        if grp not in group_indices:
            raise KeyError(f"View '{rec.get('name', idx)}' has unknown group '{grp}' for '{dataset}'")
        group_indices[grp].append(idx)

    if dataset == "multiscale36":
        cf_idxs = group_indices["close_face"]
        if not cf_idxs:
            raise RuntimeError("No 'close_face' views found for multiscale36 live_view_ids selection")

        front_macro = min(
            cf_idxs,
            key=lambda i: (
                _ang_dist_deg(records[i]["az_deg"], 275.0),
                0 if "view_022_close_face" in records[i]["name"] else 1,
                i,
            ),
        )
        back_pool = [i for i in cf_idxs if i != front_macro] or cf_idxs
        back_macro = min(
            back_pool,
            key=lambda i: (
                _ang_dist_deg(records[i]["az_deg"], 145.0),
                0 if "view_027_close_face" in records[i]["name"] else 1,
                i,
            ),
        )

        monitor_ids: list[int] = []
        # 1) full_mid: view_000 (or az~0) + az~150
        fm_idxs = group_indices["full_mid"]
        if len(fm_idxs) >= 2:
            v0_matches = [i for i in fm_idxs if "view_000" in records[i]["name"]]
            fm_first = (
                v0_matches[0]
                if v0_matches
                else min(fm_idxs, key=lambda i: (_ang_dist_deg(records[i]["az_deg"], 0.0), i))
            )
            fm_rest = [i for i in fm_idxs if i != fm_first]
            fm_second = min(fm_rest, key=lambda i: (_ang_dist_deg(records[i]["az_deg"], 150.0), i))
            monitor_ids.extend([fm_first, fm_second])
        else:
            monitor_ids.extend(fm_idxs)

        # 2) full_low_hi: 1 full_low + 1 full_hi
        monitor_ids.extend(
            _pick_pair_by_subtags(records, group_indices["full_low_hi"], "_full_low_", "_full_hi_")
        )

        # 3) close_face: ensure front_macro & back_macro are included
        if len(cf_idxs) >= 2 and front_macro != back_macro:
            monitor_ids.extend([front_macro, back_macro])
        else:
            monitor_ids.extend(cf_idxs[:2])

        # 4) close_plum_table: 1 close_plum + 1 close_table
        monitor_ids.extend(
            _pick_pair_by_subtags(records, group_indices["close_plum_table"], "_close_plum_", "_close_table_")
        )

        return monitor_ids, [int(front_macro), int(back_macro)], group_indices

    # uniform36
    monitor_ids = []
    for tier in group_order:
        idxs = group_indices[tier]
        if len(idxs) >= 2:
            monitor_ids.extend([idxs[0], idxs[len(idxs) // 2]])
        else:
            monitor_ids.extend(idxs)

    t2_idxs = group_indices["tier2_mid"]
    if not t2_idxs:
        raise RuntimeError("No tier2_mid views found for live_view_ids selection")
    mon_set = set(monitor_ids)
    front_t2_idx = min(
        t2_idxs,
        key=lambda i: (
            min(_ang_dist_deg(records[i]["az_deg"], 0.0), _ang_dist_deg(records[i]["az_deg"], 30.0)),
            0 if i in mon_set else 1,
            _ang_dist_deg(records[i]["az_deg"], 0.0),
        ),
    )

    t4_idxs = group_indices["tier4_bot"]
    if not t4_idxs:
        raise RuntimeError("No tier4_bot views found for live_view_ids selection")
    t4_mon = [i for i in monitor_ids if (records[i].get("group") or records[i].get("tier")) == "tier4_bot"]
    bot_t4_idx = min(
        t4_mon if t4_mon else t4_idxs,
        key=lambda i: _ang_dist_deg(records[i]["az_deg"], 0.0),
    )

    return monitor_ids, [int(front_t2_idx), int(bot_t4_idx)], group_indices


def load_v3_scene(dataset: str = "multiscale36") -> dict[str, Any]:
    """Load COLMAP poses, intrinsics, groups, and monitor/live view splits (< 0.1s)."""
    t_start = time.perf_counter()
    cfg = _get_dataset_cfg(dataset)
    sparse_txt_dir = Path(cfg["sparse_txt_dir"])
    images_dir = Path(cfg["images_dir"])
    clean_colmap_scene = Path(cfg["clean_colmap_scene"])
    gt_meta_json = Path(cfg["gt_meta_json"])
    old36_ply_path = Path(cfg["old36_ply_path"])

    cams = parse_cameras_txt(sparse_txt_dir / "cameras.txt")
    records = parse_images_txt(sparse_txt_dir / "images.txt")
    sift_xyz_world, _ = parse_points3d_txt(sparse_txt_dir / "points3D.txt")

    first_cam = cams[records[0]["camera_id"]]
    W = int(first_cam["width"])
    H = int(first_cam["height"])
    n_views = len(records)

    C_all = np.stack([r["C"] for r in records], axis=0)
    scene_center = np.mean(C_all, axis=0).astype(np.float32)
    sc64 = scene_center.astype(np.float64)
    cam_extent = max(float(np.max(np.linalg.norm(C_all - sc64[None, :], axis=1))), 1e-6)

    R_arr = np.empty((n_views, 9), dtype=np.float32)
    C_world_f32 = np.empty((n_views, 3), dtype=np.float32)
    C_norm = np.empty((n_views, 3), dtype=np.float32)
    K_1536 = np.empty((n_views, 4), dtype=np.float32)

    for i, rec in enumerate(records):
        cam = cams[rec["camera_id"]]
        if cam["width"] != W or cam["height"] != H:
            raise ValueError(f"Mixed camera resolution for {rec['name']}")
        group, el_deg, az_deg = classify_view_group(rec["name"], rec["C"], scene_center, dataset=dataset)
        rec["group"] = group
        rec["tier"] = group
        rec["el_deg"] = el_deg
        rec["az_deg"] = az_deg
        R_arr[i] = rec["R"].reshape(9).astype(np.float32)
        C_world_f32[i] = rec["C"].astype(np.float32)
        C_norm[i] = ((rec["C"] - sc64) / cam_extent).astype(np.float32)
        K_1536[i] = np.array([cam["fx"], cam["fy"], cam["cx"], cam["cy"]], dtype=np.float32)

    K_768 = (0.5 * K_1536).astype(np.float32)
    names = [r["name"] for r in records]
    groups = [r["group"] for r in records]
    group_order = get_group_order(dataset)
    group_labels = get_group_labels(dataset)
    monitor_ids, live_view_ids, group_indices = select_monitor_and_live_views_v3(records, dataset=dataset)

    return {
        "dataset": dataset,
        "W": W,
        "H": H,
        "scene_center": scene_center,
        "cam_extent": cam_extent,
        "names": names,
        "groups": groups,
        "tiers": groups,
        "group_order": group_order,
        "group_labels": group_labels,
        "group_indices": group_indices,
        "R": R_arr,
        "C": C_norm,
        "C_world": C_world_f32,
        "K_1536": K_1536,
        "K_768": K_768,
        "monitor_ids": monitor_ids,
        "live_view_ids": live_view_ids,
        "n_sift_points": int(sift_xyz_world.shape[0]),
        "images_dir": str(images_dir),
        "sparse_txt_dir": str(sparse_txt_dir),
        "clean_colmap_scene": str(clean_colmap_scene),
        "gt_meta_json": str(gt_meta_json),
        "old36_ply_path": str(old36_ply_path),
        "elapsed_s": time.perf_counter() - t_start,
    }


def _compute_uniform_crops(
    bboxes_px: list[tuple[int, int, int, int]],
    full_w: int,
    full_h: int,
    pad_px: int,
    snap_to_tiles: bool,
    pad_tiles: int = 0,
) -> tuple[int, int, np.ndarray]:
    """
    Compute uniform multiple-of-16 `(W_crop, H_crop)` and per-view `(px0, py0)` `[N, 2]`
    centered on each view's foreground bbox and snapped to multiples of 16.
    """
    n_views = len(bboxes_px)
    widths: list[int] = []
    heights: list[int] = []
    for xmin, xmax, ymin, ymax in bboxes_px:
        if snap_to_tiles:
            tx0 = max(0, (xmin // 16) - pad_tiles)
            ty0 = max(0, (ymin // 16) - pad_tiles)
            tx1 = min(full_w // 16, (xmax // 16) + 1 + pad_tiles)
            ty1 = min(full_h // 16, (ymax // 16) + 1 + pad_tiles)
            widths.append((tx1 - tx0) * 16)
            heights.append((ty1 - ty0) * 16)
        else:
            x0 = max(0, xmin - pad_px)
            y0 = max(0, ymin - pad_px)
            x1 = min(full_w, xmax + 1 + pad_px)
            y1 = min(full_h, ymax + 1 + pad_px)
            widths.append(((x1 - x0 + 15) // 16) * 16)
            heights.append(((y1 - y0 + 15) // 16) * 16)

    w_crop = min(full_w, ((max(widths) + 15) // 16) * 16)
    h_crop = min(full_h, ((max(heights) + 15) // 16) * 16)

    crop_xy = np.empty((n_views, 2), dtype=np.int32)
    max_x0 = full_w - w_crop
    max_y0 = full_h - h_crop
    for v, (xmin, xmax, ymin, ymax) in enumerate(bboxes_px):
        cx = 0.5 * float(xmin + xmax)
        cy = 0.5 * float(ymin + ymax)
        px0 = int(round((cx - 0.5 * float(w_crop)) / 16.0)) * 16
        py0 = int(round((cy - 0.5 * float(h_crop)) / 16.0)) * 16
        px0 = max(0, min(max_x0, px0))
        py0 = max(0, min(max_y0, py0))

        # Guarantee padded foreground stays inside crop window while preserving 16px tile alignment
        lo_x = max(0, min(max_x0, ((min(full_w, xmax + 1 + pad_px) - w_crop + 15) // 16) * 16))
        hi_x = min(max_x0, max(0, (max(0, xmin - pad_px) // 16) * 16))
        if lo_x <= hi_x:
            px0 = max(lo_x, min(hi_x, px0))

        lo_y = max(0, min(max_y0, ((min(full_h, ymax + 1 + pad_px) - h_crop + 15) // 16) * 16))
        hi_y = min(max_y0, max(0, (max(0, ymin - pad_px) // 16) * 16))
        if lo_y <= hi_y:
            py0 = max(lo_y, min(hi_y, py0))

        crop_xy[v, 0] = px0
        crop_xy[v, 1] = py0

    return int(w_crop), int(h_crop), crop_xy


def _bbox_from_alpha(alpha_u8: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    """Compute tight foreground `(xmin, xmax, ymin, ymax)` from pixels with `alpha > 2`."""
    ys, xs = np.nonzero(alpha_u8 > 2)
    if len(xs) == 0:
        return (0, width - 1, 0, height - 1)
    return (int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max()))


def _tile_roi_for_bbox(
    bbox_px: tuple[int, int, int, int],
    px0: int,
    py0: int,
    crop_w: int,
    crop_h: int,
    pad_tiles: int,
) -> tuple[int, int, int, int]:
    """Compute 16x16 tile ROI `[tx0, ty0, tx1, ty1]` clamped to `[0, crop_w//16] x [0, crop_h//16]`."""
    n_tx = crop_w // 16
    n_ty = crop_h // 16
    xmin, xmax, ymin, ymax = bbox_px
    c_xmin = max(0, xmin - px0)
    c_xmax = min(crop_w - 1, xmax - px0)
    c_ymin = max(0, ymin - py0)
    c_ymax = min(crop_h - 1, ymax - py0)
    if c_xmax < c_xmin or c_ymax < c_ymin:
        return (0, 0, n_tx, n_ty)
    tx0 = max(0, (c_xmin // 16) - pad_tiles)
    ty0 = max(0, (c_ymin // 16) - pad_tiles)
    tx1 = min(n_tx, (c_xmax // 16) + 1 + pad_tiles)
    ty1 = min(n_ty, (c_ymax // 16) + 1 + pad_tiles)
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


def _downsample_straight_rgba_half(
    rgb_u8: np.ndarray,
    alpha_u8: np.ndarray,
    half_w: int,
    half_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Premultiply, area-downsample to `(half_h, half_w)`, and unpremultiply back to straight `uint8`."""
    a_f = alpha_u8.astype(np.float32) * (1.0 / 255.0)
    premult_f = rgb_u8.astype(np.float32) * a_f[:, :, None]
    premult_half = cv2.resize(premult_f, (half_w, half_h), interpolation=cv2.INTER_AREA)
    a_half = np.clip(cv2.resize(a_f, (half_w, half_h), interpolation=cv2.INTER_AREA), 0.0, 1.0)
    rgb_half = np.zeros_like(premult_half)
    fg = a_half > 1e-4
    rgb_half[fg] = premult_half[fg] / a_half[fg, None]
    rgb_half_u8 = np.clip(np.rint(rgb_half), 0.0, 255.0).astype(np.uint8)
    alpha_half_u8 = np.clip(np.rint(a_half * 255.0), 0.0, 255.0).astype(np.uint8)
    return rgb_half_u8, alpha_half_u8


def _read_rgba_png(img_path: Path, full_w: int, full_h: int) -> np.ndarray:
    """Read and validate `(full_h, full_w, 4)` BGRA uint8 image from disk."""
    bgra = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if bgra is None:
        raise FileNotFoundError(f"Missing image: {img_path}")
    if bgra.ndim != 3 or bgra.shape != (full_h, full_w, 4):
        raise ValueError(f"Expected ({full_h}, {full_w}, 4) RGBA PNG at {img_path}, got {bgra.shape}")
    return bgra


def build_gpu_vram_views_v3(
    scene: dict[str, Any],
    device: torch.device | str = "cuda",
    pad_tiles_1536: int = 3,
    include_768: bool = False,
    include_1024: bool = False,
    include_1536: bool = True,
) -> dict[str, dict[str, Any]]:
    """
    Stream RGBA PNGs 1-by-1 (< 30 MB CPU RAM peak) into exact lossless `uint8` GPU tensors
    (`gt_rgb_u8`, `gt_alpha_u8`) with per-view 16x16 foreground tile `rois [N, 4] int32`.
    Supports packing `"1536"`, `"1024"` (~144 MB VRAM), and/or `"768"`.
    """
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU requested for build_gpu_vram_views_v3, but CUDA is unavailable")

    dataset = str(scene.get("dataset", "multiscale36"))
    images_dir = Path(scene["images_dir"])
    names = list(scene["names"])
    n_views = len(names)
    full_w = int(scene["W"])
    full_h = int(scene["H"])
    res10_w = int(round(full_w * (1024.0 / max(full_w, 1))))
    res10_h = int(round(full_h * (1024.0 / max(full_h, 1))))
    half_w = full_w // 2
    half_h = full_h // 2
    pad_tiles = max(0, int(pad_tiles_1536))
    pad_tiles_1024 = max(1, (pad_tiles * 2) // 3) if pad_tiles > 0 else 0
    pad_tiles_768 = max(1, (pad_tiles + 1) // 2) if pad_tiles > 0 else 0

    R_gpu = torch.from_numpy(np.ascontiguousarray(scene["R"], dtype=np.float32)).to(device=dev)
    C_gpu = torch.from_numpy(np.ascontiguousarray(scene["C"], dtype=np.float32)).to(device=dev)

    if dataset == "multiscale36":
        if include_1536:
            w15, h15 = full_w, full_h
            crop_xy_15 = np.zeros((n_views, 2), dtype=np.int32)
            K_crop_15 = np.asarray(scene["K_1536"], dtype=np.float32).copy()
            area_scale_15 = 1.0
            rois_15_np = np.empty((n_views, 4), dtype=np.int32)
            bboxes_15: list[tuple[int, int, int, int]] = []
            gt_rgb_15 = torch.empty((n_views, h15, w15, 3), dtype=torch.uint8, device=dev)
            gt_alpha_15 = torch.empty((n_views, h15, w15), dtype=torch.uint8, device=dev)

        if include_1024:
            w10, h10 = res10_w, res10_h
            crop_xy_10 = np.zeros((n_views, 2), dtype=np.int32)
            K_crop_10 = (np.asarray(scene["K_1536"], dtype=np.float32) * (float(w10) / float(full_w))).copy()
            area_scale_10 = 1.0
            rois_10_np = np.empty((n_views, 4), dtype=np.int32)
            bboxes_10: list[tuple[int, int, int, int]] = []
            gt_rgb_10 = torch.empty((n_views, h10, w10, 3), dtype=torch.uint8, device=dev)
            gt_alpha_10 = torch.empty((n_views, h10, w10), dtype=torch.uint8, device=dev)

        if include_768:
            w7, h7 = half_w, half_h
            crop_xy_7 = np.zeros((n_views, 2), dtype=np.int32)
            K_crop_7 = np.asarray(scene["K_768"], dtype=np.float32).copy()
            area_scale_7 = 1.0
            rois_7_np = np.empty((n_views, 4), dtype=np.int32)
            gt_rgb_7 = torch.empty((n_views, h7, w7, 3), dtype=torch.uint8, device=dev)
            gt_alpha_7 = torch.empty((n_views, h7, w7), dtype=torch.uint8, device=dev)

        for v, name in enumerate(names):
            bgra = _read_rgba_png(images_dir / name, full_w, full_h)
            rgb_u8 = np.ascontiguousarray(cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2RGB))
            alpha_u8 = np.ascontiguousarray(bgra[:, :, 3])
            del bgra

            if include_1536:
                bbox15 = _bbox_from_alpha(alpha_u8, full_w, full_h)
                bboxes_15.append(bbox15)
                rois_15_np[v] = _tile_roi_for_bbox(bbox15, 0, 0, w15, h15, pad_tiles)
                gt_rgb_15[v].copy_(torch.from_numpy(rgb_u8).to(device=dev, dtype=torch.uint8))
                gt_alpha_15[v].copy_(torch.from_numpy(alpha_u8).to(device=dev, dtype=torch.uint8))

            if include_1024:
                rgb_10, alpha_10 = _downsample_straight_rgba_half(rgb_u8, alpha_u8, w10, h10)
                bbox10 = _bbox_from_alpha(alpha_10, w10, h10)
                bboxes_10.append(bbox10)
                rois_10_np[v] = _tile_roi_for_bbox(bbox10, 0, 0, w10, h10, pad_tiles_1024)
                gt_rgb_10[v].copy_(torch.from_numpy(np.ascontiguousarray(rgb_10)).to(device=dev, dtype=torch.uint8))
                gt_alpha_10[v].copy_(torch.from_numpy(np.ascontiguousarray(alpha_10)).to(device=dev, dtype=torch.uint8))
                del rgb_10, alpha_10

            if include_768:
                rgb_7, alpha_7 = _downsample_straight_rgba_half(rgb_u8, alpha_u8, half_w, half_h)
                bbox7 = _bbox_from_alpha(alpha_7, half_w, half_h)
                rois_7_np[v] = _tile_roi_for_bbox(bbox7, 0, 0, w7, h7, pad_tiles_768)
                gt_rgb_7[v].copy_(torch.from_numpy(np.ascontiguousarray(rgb_7)).to(device=dev, dtype=torch.uint8))
                gt_alpha_7[v].copy_(torch.from_numpy(np.ascontiguousarray(alpha_7)).to(device=dev, dtype=torch.uint8))
                del rgb_7, alpha_7

            del rgb_u8, alpha_u8
    else:
        # Uniform crop path (e.g. uniform36): Pass 1 scans foreground bboxes one PNG at a time
        bboxes_15 = []
        bboxes_10 = []
        bboxes_7 = []
        for name in names:
            bgra = _read_rgba_png(images_dir / name, full_w, full_h)
            a15 = bgra[:, :, 3]
            del bgra
            if include_1536:
                bboxes_15.append(_bbox_from_alpha(a15, full_w, full_h))
            if include_1024:
                a10 = cv2.resize(a15, (res10_w, res10_h), interpolation=cv2.INTER_AREA)
                bboxes_10.append(_bbox_from_alpha(a10, res10_w, res10_h))
                del a10
            if include_768:
                a7 = cv2.resize(a15, (half_w, half_h), interpolation=cv2.INTER_AREA)
                bboxes_7.append(_bbox_from_alpha(a7, half_w, half_h))
                del a7
            del a15

        if include_1536:
            w15, h15, crop_xy_15 = _compute_uniform_crops(
                bboxes_px=bboxes_15,
                full_w=full_w,
                full_h=full_h,
                pad_px=pad_tiles * 16,
                snap_to_tiles=True,
                pad_tiles=pad_tiles,
            )
            area_scale_15 = float(w15 * h15) / float(full_w * full_h)
            K_crop_15 = np.asarray(scene["K_1536"], dtype=np.float32).copy()
            K_crop_15[:, 2] -= crop_xy_15[:, 0].astype(np.float32)
            K_crop_15[:, 3] -= crop_xy_15[:, 1].astype(np.float32)
            rois_15_np = np.array(
                [
                    _tile_roi_for_bbox(
                        bboxes_15[v], int(crop_xy_15[v, 0]), int(crop_xy_15[v, 1]), w15, h15, pad_tiles
                    )
                    for v in range(n_views)
                ],
                dtype=np.int32,
            )
            gt_rgb_15 = torch.empty((n_views, h15, w15, 3), dtype=torch.uint8, device=dev)
            gt_alpha_15 = torch.empty((n_views, h15, w15), dtype=torch.uint8, device=dev)

        if include_1024:
            w10, h10, crop_xy_10 = _compute_uniform_crops(
                bboxes_px=bboxes_10,
                full_w=res10_w,
                full_h=res10_h,
                pad_px=pad_tiles_1024 * 16,
                snap_to_tiles=True,
                pad_tiles=pad_tiles_1024,
            )
            area_scale_10 = float(w10 * h10) / float(res10_w * res10_h)
            K_crop_10 = (np.asarray(scene["K_1536"], dtype=np.float32) * (float(res10_w) / float(full_w))).copy()
            K_crop_10[:, 2] -= crop_xy_10[:, 0].astype(np.float32)
            K_crop_10[:, 3] -= crop_xy_10[:, 1].astype(np.float32)
            rois_10_np = np.array(
                [
                    _tile_roi_for_bbox(
                        bboxes_10[v], int(crop_xy_10[v, 0]), int(crop_xy_10[v, 1]), w10, h10, pad_tiles_1024
                    )
                    for v in range(n_views)
                ],
                dtype=np.int32,
            )
            gt_rgb_10 = torch.empty((n_views, h10, w10, 3), dtype=torch.uint8, device=dev)
            gt_alpha_10 = torch.empty((n_views, h10, w10), dtype=torch.uint8, device=dev)

        if include_768:
            w7, h7, crop_xy_7 = _compute_uniform_crops(
                bboxes_px=bboxes_7,
                full_w=half_w,
                full_h=half_h,
                pad_px=pad_tiles_768 * 16,
                snap_to_tiles=True,
                pad_tiles=pad_tiles_768,
            )
            area_scale_7 = float(w7 * h7) / float(half_w * half_h)
            K_crop_7 = np.asarray(scene["K_768"], dtype=np.float32).copy()
            K_crop_7[:, 2] -= crop_xy_7[:, 0].astype(np.float32)
            K_crop_7[:, 3] -= crop_xy_7[:, 1].astype(np.float32)
            rois_7_np = np.array(
                [
                    _tile_roi_for_bbox(
                        bboxes_7[v], int(crop_xy_7[v, 0]), int(crop_xy_7[v, 1]), w7, h7, pad_tiles_768
                    )
                    for v in range(n_views)
                ],
                dtype=np.int32,
            )
            gt_rgb_7 = torch.empty((n_views, h7, w7, 3), dtype=torch.uint8, device=dev)
            gt_alpha_7 = torch.empty((n_views, h7, w7), dtype=torch.uint8, device=dev)

        # Pass 2: stream cropped uint8 slices straight to GPU
        for v, name in enumerate(names):
            bgra = _read_rgba_png(images_dir / name, full_w, full_h)
            rgb_u8 = np.ascontiguousarray(cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2RGB))
            alpha_u8 = np.ascontiguousarray(bgra[:, :, 3])
            del bgra

            if include_1536:
                px15, py15 = int(crop_xy_15[v, 0]), int(crop_xy_15[v, 1])
                gt_rgb_15[v].copy_(
                    torch.from_numpy(np.ascontiguousarray(rgb_u8[py15 : py15 + h15, px15 : px15 + w15])).to(
                        device=dev, dtype=torch.uint8
                    )
                )
                gt_alpha_15[v].copy_(
                    torch.from_numpy(np.ascontiguousarray(alpha_u8[py15 : py15 + h15, px15 : px15 + w15])).to(
                        device=dev, dtype=torch.uint8
                    )
                )

            if include_1024:
                rgb_10, alpha_10 = _downsample_straight_rgba_half(rgb_u8, alpha_u8, res10_w, res10_h)
                px10, py10 = int(crop_xy_10[v, 0]), int(crop_xy_10[v, 1])
                gt_rgb_10[v].copy_(
                    torch.from_numpy(np.ascontiguousarray(rgb_10[py10 : py10 + h10, px10 : px10 + w10])).to(
                        device=dev, dtype=torch.uint8
                    )
                )
                gt_alpha_10[v].copy_(
                    torch.from_numpy(np.ascontiguousarray(alpha_10[py10 : py10 + h10, px10 : px10 + w10])).to(
                        device=dev, dtype=torch.uint8
                    )
                )
                del rgb_10, alpha_10

            if include_768:
                rgb_7, alpha_7 = _downsample_straight_rgba_half(rgb_u8, alpha_u8, half_w, half_h)
                px7, py7 = int(crop_xy_7[v, 0]), int(crop_xy_7[v, 1])
                gt_rgb_7[v].copy_(
                    torch.from_numpy(np.ascontiguousarray(rgb_7[py7 : py7 + h7, px7 : px7 + w7])).to(
                        device=dev, dtype=torch.uint8
                    )
                )
                gt_alpha_7[v].copy_(
                    torch.from_numpy(np.ascontiguousarray(alpha_7[py7 : py7 + h7, px7 : px7 + w7])).to(
                        device=dev, dtype=torch.uint8
                    )
                )
                del rgb_7, alpha_7

            del rgb_u8, alpha_u8

    out: dict[str, dict[str, Any]] = {}
    if include_1536:
        rois_15_gpu = torch.from_numpy(np.ascontiguousarray(rois_15_np)).to(device=dev, dtype=torch.int32)
        out["1536"] = {
            "W": w15,
            "H": h15,
            "full_W": full_w,
            "full_H": full_h,
            "area_scale": area_scale_15,
            "R": R_gpu,
            "C": C_gpu,
            "K": torch.from_numpy(np.ascontiguousarray(K_crop_15)).to(device=dev, dtype=torch.float32),
            "crop_xy": crop_xy_15,
            "bboxes_px": np.asarray(bboxes_15, dtype=np.int32),
            "rois": rois_15_gpu,
            "rois_cpu": rois_15_np,
            "mean_roi_frac": _mean_roi_fraction(rois_15_np, w15, h15),
            "gt_rgb_u8": gt_rgb_15,
            "gt_alpha_u8": gt_alpha_15,
        }

    if include_1024:
        rois_10_gpu = torch.from_numpy(np.ascontiguousarray(rois_10_np)).to(device=dev, dtype=torch.int32)
        out["1024"] = {
            "W": w10,
            "H": h10,
            "full_W": res10_w,
            "full_H": res10_h,
            "area_scale": area_scale_10,
            "R": R_gpu,
            "C": C_gpu,
            "K": torch.from_numpy(np.ascontiguousarray(K_crop_10)).to(device=dev, dtype=torch.float32),
            "crop_xy": crop_xy_10,
            "bboxes_px": np.asarray(bboxes_10, dtype=np.int32),
            "rois": rois_10_gpu,
            "rois_cpu": rois_10_np,
            "mean_roi_frac": _mean_roi_fraction(rois_10_np, w10, h10),
            "gt_rgb_u8": gt_rgb_10,
            "gt_alpha_u8": gt_alpha_10,
        }

    if include_768:
        rois_7_gpu = torch.from_numpy(np.ascontiguousarray(rois_7_np)).to(device=dev, dtype=torch.int32)
        out["768"] = {
            "W": w7,
            "H": h7,
            "full_W": half_w,
            "full_H": half_h,
            "area_scale": area_scale_7,
            "R": R_gpu,
            "C": C_gpu,
            "K": torch.from_numpy(np.ascontiguousarray(K_crop_7)).to(device=dev, dtype=torch.float32),
            "crop_xy": crop_xy_7,
            "rois": rois_7_gpu,
            "rois_cpu": rois_7_np,
            "mean_roi_frac": _mean_roi_fraction(rois_7_np, w7, h7),
            "gt_rgb_u8": gt_rgb_7,
            "gt_alpha_u8": gt_alpha_7,
        }

    return out


def _publish_seed_progress(writer: Any, payload: dict[str, Any]) -> None:
    """Publish Stage 2a progress safely to a writer object or callable."""
    if writer is None:
        return
    if hasattr(writer, "publish"):
        writer.publish(payload)
    elif callable(writer):
        writer(payload)


def ensure_stage2a_v3_seed(
    scene: dict[str, Any],
    work_dir: Path,
    writer: Any = None,
    force_rebuild: bool = False,
    smoke_test: bool = False,
    seed_steps: int = 3000,
    growth_stop_iter: int = 2000,
    max_splats: int = 275000,
    lr_scale_end: float = 2.2e-3,
    refine_every: int = 45,
    seed_res: int = 1280,
    aux_loss_time: float = 0.72,
    mean_noise_weight: float = 18.0,
    lr_opac: float = 2.2e-2,
    lr_scale: float = 1.6e-2,
    lr_rotation: float = 2.0e-3,
    lr_coeffs_dc: float = 3.6e-3,
    lr_coeffs_sh_scale: float = 10.0,
) -> tuple[Path, float]:
    """Run or reuse headless Stage 2a tuned Brush SH2 topological warm-start for `scene`."""
    dataset = str(scene.get("dataset", "multiscale36"))
    cap_splats = max(50000, int(max_splats))
    ref_every = max(10, int(refine_every))
    if smoke_test:
        actual_steps = 600
        growth_stop = 400
        actual_seed_res = 1280
    else:
        actual_steps = int(seed_steps)
        growth_stop = int(growth_stop_iter)
        actual_seed_res = int(seed_res)

    seed_dir = (
        Path(work_dir)
        / f"coarse_seed_{dataset}_{actual_steps}_{actual_seed_res}_cap{cap_splats // 1000}k_v3tuned"
    )
    seed_ply = seed_dir / f"seed_{actual_steps}.ply"
    meta_json = seed_dir / "stage2a_meta.json"
    clean_scene = Path(scene["clean_colmap_scene"])

    if not force_rebuild and seed_ply.is_file() and seed_ply.stat().st_size > 1_000_000 and meta_json.is_file():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        cached_lr_scale_end = float(meta.get("lr_scale_end", lr_scale_end))
        cached_growth_stop = int(meta.get("growth_stop_iter", growth_stop))
        cached_refine_every = int(meta.get("refine_every", ref_every))
        cached_seed_res = int(meta.get("seed_res", actual_seed_res))
        cached_aux = float(meta.get("aux_loss_time", -1.0))
        cached_noise = float(meta.get("mean_noise_weight", -1.0))
        cached_lr_opac = float(meta.get("lr_opac", -1.0))
        cached_lr_sh_sc = float(meta.get("lr_coeffs_sh_scale", -1.0))
        if (
            abs(cached_lr_scale_end - float(lr_scale_end)) < 1e-9
            and cached_growth_stop == growth_stop
            and cached_refine_every == ref_every
            and cached_seed_res == actual_seed_res
            and abs(cached_aux - float(aux_loss_time)) < 1e-6
            and abs(cached_noise - float(mean_noise_weight)) < 1e-6
            and abs(cached_lr_opac - float(lr_opac)) < 1e-9
            and abs(cached_lr_sh_sc - float(lr_coeffs_sh_scale)) < 1e-6
        ):
            t_cached = float(meta.get("stage2a_wall_s", 0.0))
            print(
                f"[Stage 2a:{dataset}] Reusing cached tuned seed {seed_ply.name} "
                f"(stage2a_wall_s={t_cached:.2f}s)",
                flush=True,
            )
            return seed_ply, t_cached

    if not BRUSH_EXE.is_file():
        raise FileNotFoundError(f"Missing Brush CLI executable: {BRUSH_EXE}")

    # Brush must read COLMAP images/ + sparse/0/ without stale transforms*.json files
    for bad in clean_scene.glob("transforms*.json"):
        bad.unlink()

    if seed_dir.exists():
        shutil.rmtree(seed_dir)
    seed_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(BRUSH_EXE),
        str(clean_scene),
        "--total-steps", str(actual_steps),
        "--growth-stop-iter", str(growth_stop),
        "--refine-every", str(ref_every),
        "--growth-grad-threshold", "0.0000065",
        "--growth-select-fraction", "0.36",
        "--lr-mean", "3.0e-5",
        "--lr-mean-end", "6.0e-7",
        "--lr-scale", f"{float(lr_scale):.6g}",
        "--lr-scale-end", f"{float(lr_scale_end):.6g}",
        "--lr-opac", f"{float(lr_opac):.6g}",
        "--lr-rotation", f"{float(lr_rotation):.6g}",
        "--lr-coeffs-dc", f"{float(lr_coeffs_dc):.6g}",
        "--lr-coeffs-sh-scale", f"{float(lr_coeffs_sh_scale):.6g}",
        "--aux-loss-time", f"{float(aux_loss_time):.6g}",
        "--mean-noise-weight", f"{float(mean_noise_weight):.6g}",
        "--sh-degree", "2",
        "--max-splats", str(cap_splats),
        "--max-resolution", str(actual_seed_res),
        "--match-alpha-weight", "0.25",
        "--export-every", str(actual_steps),
        "--export-path", str(seed_dir),
        "--export-name", "seed_{iter}.ply",
    ]
    print(
        f"[Stage 2a:{dataset}] Running tuned {actual_seed_res}px topological warm-start "
        f"({actual_steps} steps, growth_stop={growth_stop}, aux_loss_time={aux_loss_time:.2f}, "
        f"noise={mean_noise_weight:.1f}, SH2, cap {cap_splats:,} splats)...",
        flush=True,
    )

    n_init_pts = max(1000, int(scene.get("n_sift_points", 2352)))
    log_path = seed_dir / "brush_stage2a.log"
    t0 = time.perf_counter()
    with log_path.open("wb") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
        while True:
            rc = proc.poll()
            el = time.perf_counter() - t0
            done_plys = sorted(seed_dir.glob("seed_*.ply"))
            est_step = 0
            est_splats = n_init_pts
            if done_plys:
                try:
                    est_step = max(int(p.stem.split("_")[1]) for p in done_plys)
                    est_splats = max(n_init_pts, int(done_plys[-1].stat().st_size // 168))
                except Exception:
                    pass
            else:
                est_step = min(actual_steps - 1, int(el * 11.5))
                n_ref = min(growth_stop // 60, est_step // 60)
                est_splats = min(cap_splats, int(n_init_pts * (1.28 ** n_ref)))

            _publish_seed_progress(
                writer,
                {
                    "run_state": "training",
                    "active_branch": "stage2a_seed",
                    "active_branch_label": f"Stage 2a ({dataset}): Khởi tạo Topo ({est_step}/{actual_steps} bước)",
                    "phase_name": "Stage2a_Topo_WarmStart",
                    "global_step": est_step,
                    "phase_step": est_step,
                    "max_phase_updates": actual_steps,
                    "wall_s": round(el, 2),
                    "step_per_s": round(est_step / max(el, 1e-6), 1),
                    "n_splats": est_splats,
                    "vram_mb": 1850.0,
                    "max_kkt": 0.0,
                    "acc_groups": 0,
                    "rej_groups": 0,
                    "monitor_psnr": None,
                    "monitor_loss": None,
                    "ema_loss": None,
                    "rel_delta_ema": None,
                    "eps": 0.0,
                    "consec_eps": 0,
                    "patience": 2,
                    "stop_info": f"Đang dựng topo thô ({int(100 * est_step / max(actual_steps, 1))}%)...",
                    "baseline_history": [],
                    "hybrid_history": [],
                    "phase_stop_rows": [],
                    "final_summary": None,
                },
            )
            if rc is not None:
                break
            time.sleep(1.5)

    t_seed = time.perf_counter() - t0
    if proc.returncode != 0 or not seed_ply.is_file():
        err_txt = log_path.read_text(encoding="utf-8", errors="replace")[-1000:] if log_path.is_file() else ""
        raise RuntimeError(f"Stage 2a warm-start failed (rc={proc.returncode}): {err_txt}")

    for extra_ply in seed_dir.glob("seed_*.ply"):
        if extra_ply.name != seed_ply.name:
            try:
                extra_ply.unlink()
            except OSError:
                pass

    meta_payload = {
        "dataset": dataset,
        "stage2a_wall_s": round(t_seed, 3),
        "seed_steps": actual_steps,
        "growth_stop_iter": growth_stop,
        "refine_every": ref_every,
        "seed_res": actual_seed_res,
        "max_splats": cap_splats,
        "lr_scale": float(lr_scale),
        "lr_scale_end": float(lr_scale_end),
        "lr_opac": float(lr_opac),
        "lr_rotation": float(lr_rotation),
        "lr_coeffs_dc": float(lr_coeffs_dc),
        "lr_coeffs_sh_scale": float(lr_coeffs_sh_scale),
        "aux_loss_time": float(aux_loss_time),
        "mean_noise_weight": float(mean_noise_weight),
    }
    meta_json.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    print(
        f"[Stage 2a:{dataset}] Done in {t_seed:.2f}s -> {seed_ply.name} "
        f"({seed_ply.stat().st_size / 1e6:.2f} MB)",
        flush=True,
    )
    return seed_ply, t_seed


def _unique_tensor_vram_bytes(views: dict[str, dict[str, Any]]) -> int:
    """Sum unique CUDA tensor storage sizes across resolution packs in `views`."""
    seen: set[int] = set()
    total = 0
    for pack in views.values():
        for val in pack.values():
            if isinstance(val, torch.Tensor):
                ptr_id = int(val.data_ptr())
                if ptr_id not in seen:
                    seen.add(ptr_id)
                    total += int(val.numel() * val.element_size())
    return total


def _run_self_test(dataset: str, pad_tiles_1536: int, include_768: bool) -> None:
    """Load scene, pack VRAM views, verify assertions (< 450 MB, rois, groups, monitor_ids), and print JSON."""
    t0 = time.perf_counter()
    scene = load_v3_scene(dataset=dataset)
    t_scene = time.perf_counter() - t0

    t1 = time.perf_counter()
    views = build_gpu_vram_views_v3(
        scene,
        device="cuda",
        pad_tiles_1536=pad_tiles_1536,
        include_768=include_768,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_pack = time.perf_counter() - t1

    n_views = len(scene["names"])
    group_order = scene["group_order"]
    groups = scene["groups"]
    monitor_ids = scene["monitor_ids"]
    live_view_ids = scene["live_view_ids"]

    assert n_views == 36, f"Expected 36 views, got {n_views}"
    assert len(groups) == n_views and scene["tiers"] == groups
    assert all(g in group_order for g in groups), "Found group outside group_order"
    assert len(monitor_ids) == 8 and len(set(monitor_ids)) == 8, f"Invalid monitor_ids: {monitor_ids}"
    assert all(0 <= idx < n_views for idx in monitor_ids), "monitor_ids out of range"
    for grp in group_order:
        grp_mon = [idx for idx in monitor_ids if groups[idx] == grp]
        assert len(grp_mon) == 2, f"Expected 2 monitor views in '{grp}', got {grp_mon}"
    assert len(live_view_ids) == 2 and len(set(live_view_ids)) == 2, f"Invalid live_view_ids: {live_view_ids}"
    assert all(0 <= idx < n_views for idx in live_view_ids), "live_view_ids out of range"
    if dataset == "multiscale36":
        assert all(groups[idx] == "close_face" for idx in live_view_ids), (
            f"Expected multiscale36 live_view_ids in close_face, got {[groups[i] for i in live_view_ids]}"
        )

    v15 = views["1536"]
    assert v15["W"] % 16 == 0 and v15["H"] % 16 == 0
    assert v15["gt_rgb_u8"].dtype == torch.uint8 and v15["gt_rgb_u8"].shape == (n_views, v15["H"], v15["W"], 3)
    assert v15["gt_alpha_u8"].dtype == torch.uint8 and v15["gt_alpha_u8"].shape == (n_views, v15["H"], v15["W"])
    assert v15["rois"].shape == (n_views, 4), f"Unexpected rois shape {v15['rois'].shape}"
    rois_np = v15["rois_cpu"]
    assert np.all(rois_np[:, 0] >= 0) and np.all(rois_np[:, 1] >= 0)
    assert np.all(rois_np[:, 2] <= v15["W"] // 16) and np.all(rois_np[:, 3] <= v15["H"] // 16)
    assert np.all(rois_np[:, 2] > rois_np[:, 0]) and np.all(rois_np[:, 3] > rois_np[:, 1])
    assert v15["mean_roi_frac"] < 0.72, f"Expected mean_roi_frac < 0.72, got {v15['mean_roi_frac']:.4f}"

    vram_mb = _unique_tensor_vram_bytes(views) / (1024.0 * 1024.0)
    assert vram_mb < 450.0, f"Expected VRAM < 450 MB, got {vram_mb:.2f} MB"

    summary: dict[str, Any] = {
        "status": "PASS",
        "dataset": dataset,
        "n_views": n_views,
        "W": v15["W"],
        "H": v15["H"],
        "area_scale_1536": round(v15["area_scale"], 4),
        "rois_shape": list(v15["rois"].shape),
        "mean_roi_frac": round(v15["mean_roi_frac"], 4),
        "vram_mb": round(vram_mb, 2),
        "torch_cuda_allocated_mb": round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2),
        "group_counts": {g: len(scene["group_indices"][g]) for g in group_order},
        "monitor_ids": monitor_ids,
        "monitor_names": [scene["names"][i] for i in monitor_ids],
        "live_view_ids": live_view_ids,
        "live_view_names": [scene["names"][i] for i in live_view_ids],
        "scene_load_s": round(t_scene, 4),
        "vram_pack_s": round(t_pack, 4),
    }
    if include_768 and "768" in views:
        v7 = views["768"]
        summary["pack_768"] = {
            "W": v7["W"],
            "H": v7["H"],
            "area_scale": round(v7["area_scale"], 4),
            "mean_roi_frac": round(v7["mean_roi_frac"], 4),
        }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    """CLI entrypoint for scene inspection and VRAM packing self-tests."""
    parser = argparse.ArgumentParser(
        description="Module 1 (v3): Multi-Dataset Scene Loader, GPU uint8 Packer & Stage 2a Seed Builder"
    )
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASET_CONFIGS.keys()),
        default="multiscale36",
        help="Dataset preset to load (default: multiscale36)",
    )
    parser.add_argument("--self-test", action="store_true", help="Load scene, pack VRAM views, and run assertions")
    parser.add_argument("--pad-tiles-1536", type=int, default=3, help="16x16 tile padding around foreground ROI")
    parser.add_argument("--include-768", action="store_true", help="Also pack 768px uint8 tensors in VRAM")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test(
            dataset=args.dataset,
            pad_tiles_1536=args.pad_tiles_1536,
            include_768=args.include_768,
        )
    else:
        scene = load_v3_scene(dataset=args.dataset)
        print(
            f"Loaded v3 scene '{scene['dataset']}': views={len(scene['names'])}, "
            f"res={scene['W']}x{scene['H']}, sift_pts={scene['n_sift_points']}, "
            f"monitor_ids={scene['monitor_ids']}, live_view_ids={scene['live_view_ids']} "
            f"({scene['elapsed_s']:.4f}s)"
        )


if __name__ == "__main__":
    main()
