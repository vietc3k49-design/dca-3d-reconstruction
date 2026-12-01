#!/usr/bin/env python3
"""mod_s3a_03_build_pc_viewer.py

Offline WebGL 2.0 (`#version 300 es`) Point Cloud & Camera Frustum Viewer Builder
for the Lowpoly City Stage 3a Initialization Point Cloud Pipeline.

Features:
  - 100% offline, self-contained HTML (`lowpoly_city_init_pc_viewer.html`) with
    zero external CDN dependencies and Edge ANGLE D3D11 safe shaders.
  - Int16 quantized XYZ (`u_bbox_min`, `u_bbox_scale` float32 uniforms) + Uint8 RGB
    + Uint8 `tier_and_flag` (0=base, 1=mid, 2=fastsam_high, 3=dca_anchor) packed
    into compact base64 buffers for 3 clouds:
      1. `adaptive_rgb`: Adaptive Init PC (RGB)
      2. `priority_tiers`: FastSAM Priority Tiers (tier-colored view of Adaptive PC)
      3. `uniform_rgb`: Uniform Baseline (Same N)
      4. `sparse_dca`: Stage 2 Sparse (DCA-BA)
  - 56 toggleable COLMAP + DCA-BA camera frustums (`GL_LINES`: 36 full views in Teal,
    20 close-up views in Amber) aligned consistently with scene `+Y` up-axis.
  - Collapsible HUD (`width <= 290px`), `flex-wrap: nowrap` top mode bar, point size
    slider (1.5..8.0 px), Dark Studio / Light Slate background toggle, 4 camera
    presets (`iso`, `top`, `closeup`, `street`), live pipeline metrics card, and
    deterministic QA API on `window.__PC_VIEWER__`.
  - `--self-test` mode builds a synthetic 500-point + 6-camera HTML in a temporary
    directory, validates shader/HTML invariants, and runs `node --check` on all
    extracted `<script>` blocks.
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import base64
import html as html_lib
import json
import math
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

STAGE3A_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = STAGE3A_DIR.parent
STAGE2_DIR = PIPELINE_DIR / "stage2_sfm"
STAGE1_DIR = PIPELINE_DIR / "stage1_detect_v2_fastsam"

DEFAULT_OUTPUT_HTML = STAGE3A_DIR / "lowpoly_city_init_pc_viewer.html"

# COLMAP camera model parameter counts: model_id -> (name, num_params)
_COLMAP_MODELS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}

_PLY_TYPE_MAP: dict[str, tuple[str, int]] = {
    "char": ("i1", 1),
    "int8": ("i1", 1),
    "uchar": ("u1", 1),
    "uint8": ("u1", 1),
    "short": ("i2", 2),
    "int16": ("i2", 2),
    "ushort": ("u2", 2),
    "uint16": ("u2", 2),
    "int": ("i4", 4),
    "int32": ("i4", 4),
    "uint": ("u4", 4),
    "uint32": ("u4", 4),
    "float": ("f4", 4),
    "float32": ("f4", 4),
    "double": ("f8", 8),
    "float64": ("f8", 8),
}


def qvec_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """Convert COLMAP unit quaternion (qw, qx, qy, qz) to 3x3 world-to-camera matrix."""
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        raise ValueError(f"Near-zero quaternion: {(qw, qx, qy, qz)}")
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _extract_focal_from_params(model_name: str, params: list[float], width: int, height: int) -> tuple[float, float]:
    """Extract (fx, fy) in pixels from COLMAP camera model parameters."""
    m = model_name.upper()
    if m in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "FOV", "THIN_PRISM_FISHEYE"):
        if len(params) >= 2:
            return float(params[0]), float(params[1])
    if len(params) >= 1:
        f = float(params[0])
        return f, f
    fallback = 1.2 * max(width, height, 1)
    return fallback, fallback


def _read_c_string(buf: bytes, offset: int) -> tuple[str, int]:
    """Read a null-terminated UTF-8 string from a binary buffer."""
    end = buf.find(b"\x00", offset)
    if end < 0:
        raise ValueError("Unterminated string in COLMAP binary file")
    return buf[offset:end].decode("utf-8", errors="replace"), end + 1


def _parse_cameras_bin(path: Path) -> dict[int, dict[str, Any]]:
    data = path.read_bytes()
    off = 0
    (num_cams,) = struct.unpack_from("<Q", data, off)
    off += 8
    cams: dict[int, dict[str, Any]] = {}
    for _ in range(num_cams):
        cam_id, model_id, width, height = struct.unpack_from("<IiQQ", data, off)
        off += 24
        model_name, num_params = _COLMAP_MODELS.get(model_id, ("UNKNOWN", 4))
        params = list(struct.unpack_from(f"<{num_params}d", data, off))
        off += 8 * num_params
        fx, fy = _extract_focal_from_params(model_name, params, int(width), int(height))
        cams[int(cam_id)] = {
            "id": int(cam_id),
            "model": model_name,
            "width": int(width),
            "height": int(height),
            "fx": fx,
            "fy": fy,
        }
    return cams


def _parse_images_bin(path: Path, cameras: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    data = path.read_bytes()
    off = 0
    (num_images,) = struct.unpack_from("<Q", data, off)
    off += 8
    images: list[dict[str, Any]] = []
    for _ in range(num_images):
        image_id = struct.unpack_from("<I", data, off)[0]
        off += 4
        qw, qx, qy, qz, tx, ty, tz = struct.unpack_from("<7d", data, off)
        off += 56
        cam_id = struct.unpack_from("<I", data, off)[0]
        off += 4
        name, off = _read_c_string(data, off)
        (num_pts2d,) = struct.unpack_from("<Q", data, off)
        off += 8 + num_pts2d * 24

        R = qvec_to_rotmat(qw, qx, qy, qz)
        t = np.array([tx, ty, tz], dtype=np.float64)
        C = -R.T @ t
        cam = cameras.get(int(cam_id), {"width": 1536, "height": 1536, "fx": 1854.0, "fy": 1854.0})
        images.append(
            {
                "id": int(image_id),
                "name": name,
                "camera_id": int(cam_id),
                "R": R,
                "t": t,
                "C": C,
                "width": int(cam["width"]),
                "height": int(cam["height"]),
                "fx": float(cam["fx"]),
                "fy": float(cam["fy"]),
            }
        )
    images.sort(key=lambda item: (item["name"], item["id"]))
    return images


def _parse_points3d_bin(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    data = path.read_bytes()
    off = 0
    (num_pts,) = struct.unpack_from("<Q", data, off)
    off += 8
    xyz = np.zeros((num_pts, 3), dtype=np.float32)
    rgb = np.zeros((num_pts, 3), dtype=np.uint8)
    for i in range(num_pts):
        _, x, y, z, r, g, b, _ = struct.unpack_from("<Q3d3Bd", data, off)
        off += 43
        (track_len,) = struct.unpack_from("<Q", data, off)
        off += 8 + track_len * 8
        xyz[i] = (x, y, z)
        rgb[i] = (r, g, b)
    return xyz, rgb


def _parse_cameras_txt(path: Path) -> dict[int, dict[str, Any]]:
    cams: dict[int, dict[str, Any]] = {}
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cam_id = int(parts[0])
        model_name = parts[1]
        width = int(parts[2])
        height = int(parts[3])
        params = [float(v) for v in parts[4:]]
        fx, fy = _extract_focal_from_params(model_name, params, width, height)
        cams[cam_id] = {
            "id": cam_id,
            "model": model_name,
            "width": width,
            "height": height,
            "fx": fx,
            "fy": fy,
        }
    return cams


def _parse_images_txt(path: Path, cameras: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    lines = [
        ln.strip()
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    images: list[dict[str, Any]] = []
    for idx in range(0, len(lines), 2):
        parts = lines[idx].split()
        if len(parts) < 10:
            continue
        image_id = int(parts[0])
        qw, qx, qy, qz = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        tx, ty, tz = (float(parts[5]), float(parts[6]), float(parts[7]))
        cam_id = int(parts[8])
        name = " ".join(parts[9:])
        R = qvec_to_rotmat(qw, qx, qy, qz)
        t = np.array([tx, ty, tz], dtype=np.float64)
        C = -R.T @ t
        cam = cameras.get(cam_id, {"width": 1536, "height": 1536, "fx": 1854.0, "fy": 1854.0})
        images.append(
            {
                "id": image_id,
                "name": name,
                "camera_id": cam_id,
                "R": R,
                "t": t,
                "C": C,
                "width": int(cam["width"]),
                "height": int(cam["height"]),
                "fx": float(cam["fx"]),
                "fy": float(cam["fy"]),
            }
        )
    images.sort(key=lambda item: (item["name"], item["id"]))
    return images


def _parse_points3d_txt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    xyz_list: list[tuple[float, float, float]] = []
    rgb_list: list[tuple[int, int, int]] = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        xyz_list.append((float(parts[1]), float(parts[2]), float(parts[3])))
        rgb_list.append((int(parts[4]), int(parts[5]), int(parts[6])))
    if not xyz_list:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    return np.asarray(xyz_list, dtype=np.float32), np.clip(np.asarray(rgb_list, dtype=np.int32), 0, 255).astype(np.uint8)


def parse_colmap_sparse(sparse_dir: Path) -> dict[str, Any]:
    """Load COLMAP sparse model from `.bin` or `.txt` files."""
    if not sparse_dir.exists():
        raise FileNotFoundError(f"COLMAP sparse directory not found: {sparse_dir}")

    if (sparse_dir / "cameras.bin").exists() and (sparse_dir / "images.bin").exists():
        cameras = _parse_cameras_bin(sparse_dir / "cameras.bin")
        images = _parse_images_bin(sparse_dir / "images.bin", cameras)
        pts_xyz, pts_rgb = _parse_points3d_bin(sparse_dir / "points3D.bin")
        fmt = "bin"
    elif (sparse_dir / "cameras.txt").exists() and (sparse_dir / "images.txt").exists():
        cameras = _parse_cameras_txt(sparse_dir / "cameras.txt")
        images = _parse_images_txt(sparse_dir / "images.txt", cameras)
        pts_xyz, pts_rgb = _parse_points3d_txt(sparse_dir / "points3D.txt")
        fmt = "txt"
    else:
        raise FileNotFoundError(
            f"Neither COLMAP .bin nor .txt files found in {sparse_dir}"
        )

    return {
        "format": fmt,
        "cameras": cameras,
        "images": images,
        "points_xyz": pts_xyz,
        "points_rgb": pts_rgb,
    }


def load_ply_point_cloud(path: Path, default_tier: int = 0) -> dict[str, np.ndarray]:
    """Load an ASCII or binary PLY point cloud with XYZ, RGB, and tier_and_flag."""
    if not path.exists():
        raise FileNotFoundError(f"PLY file not found: {path}")

    raw = path.read_bytes()
    marker = b"end_header\n"
    header_end = raw.find(marker)
    if header_end < 0:
        marker = b"end_header\r\n"
        header_end = raw.find(marker)
    if header_end < 0:
        raise ValueError(f"Invalid PLY header (missing end_header): {path}")

    header_text = raw[:header_end].decode("ascii", errors="replace")
    body = raw[header_end + len(marker):]

    fmt = ""
    vertex_count = 0
    current_element = ""
    vertex_props: list[tuple[str, str]] = []

    for raw_line in header_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("comment") or line.startswith("obj_info"):
            continue
        tokens = line.split()
        if tokens[0] == "format":
            fmt = tokens[1].lower()
        elif tokens[0] == "element":
            current_element = tokens[1]
            if current_element == "vertex":
                vertex_count = int(tokens[2])
        elif tokens[0] == "property" and current_element == "vertex":
            if tokens[1] == "list":
                raise ValueError(f"Unsupported list property in vertex element: {line}")
            ptype = tokens[1].lower()
            pname = tokens[2]
            if ptype not in _PLY_TYPE_MAP:
                raise ValueError(f"Unsupported PLY property type '{ptype}' in {path}")
            vertex_props.append((pname, ptype))

    if vertex_count == 0:
        return {
            "xyz": np.zeros((0, 3), dtype=np.float32),
            "rgb": np.zeros((0, 3), dtype=np.uint8),
            "tier": np.zeros((0,), dtype=np.uint8),
        }

    prop_names = [name for name, _ in vertex_props]
    if fmt == "ascii":
        text_lines = body.decode("ascii", errors="replace").splitlines()
        rows: list[list[float]] = []
        for ln in text_lines:
            s = ln.strip()
            if not s:
                continue
            rows.append([float(v) for v in s.split()[: len(vertex_props)]])
            if len(rows) >= vertex_count:
                break
        arr = np.asarray(rows, dtype=np.float64)
        cols = {name: arr[:, idx] for idx, name in enumerate(prop_names)}
    elif fmt in ("binary_little_endian", "binary_big_endian"):
        endian = "<" if fmt == "binary_little_endian" else ">"
        dt = np.dtype([(name, endian + _PLY_TYPE_MAP[ptype][0]) for name, ptype in vertex_props])
        expected_bytes = vertex_count * dt.itemsize
        if len(body) < expected_bytes:
            raise ValueError(f"Truncated PLY body in {path}: expected {expected_bytes}, got {len(body)}")
        rec = np.frombuffer(body, dtype=dt, count=vertex_count)
        cols = {name: rec[name] for name in prop_names}
    else:
        raise ValueError(f"Unsupported PLY format '{fmt}' in {path}")

    xyz = np.stack(
        [
            np.asarray(cols["x"], dtype=np.float32),
            np.asarray(cols["y"], dtype=np.float32),
            np.asarray(cols["z"], dtype=np.float32),
        ],
        axis=1,
    )

    # Extract RGB robustly from uint8/float RGB or SH0 DC coefficients
    rgb_keys = None
    for cand in (("red", "green", "blue"), ("r", "g", "b"), ("diffuse_red", "diffuse_green", "diffuse_blue")):
        if all(k in cols for k in cand):
            rgb_keys = cand
            break

    if rgb_keys is not None:
        r_arr = np.asarray(cols[rgb_keys[0]], dtype=np.float32)
        g_arr = np.asarray(cols[rgb_keys[1]], dtype=np.float32)
        b_arr = np.asarray(cols[rgb_keys[2]], dtype=np.float32)
        rgb_f = np.stack([r_arr, g_arr, b_arr], axis=1)
        if np.issubdtype(np.asarray(cols[rgb_keys[0]]).dtype, np.floating) and float(np.nanmax(rgb_f)) <= 1.01:
            rgb_f = rgb_f * 255.0
        rgb = np.clip(np.rint(np.nan_to_num(rgb_f, nan=180.0)), 0, 255).astype(np.uint8)
    elif all(k in cols for k in ("f_dc_0", "f_dc_1", "f_dc_2")):
        sh_c0 = 0.28209479177387814
        dc = np.stack(
            [
                np.asarray(cols["f_dc_0"], dtype=np.float32),
                np.asarray(cols["f_dc_1"], dtype=np.float32),
                np.asarray(cols["f_dc_2"], dtype=np.float32),
            ],
            axis=1,
        )
        rgb = np.clip(np.rint((0.5 + sh_c0 * dc) * 255.0), 0, 255).astype(np.uint8)
    else:
        rgb = np.full((len(xyz), 3), 200, dtype=np.uint8)

    # Extract tier_and_flag (0=base, 1=mid, 2=fastsam_high, 3=dca_anchor)
    tier_col = None
    for cand in ("tier_and_flag", "tier", "priority_tier", "tier_flag", "tier_id", "source_flag", "flag", "label", "class"):
        if cand in cols:
            tier_col = np.asarray(cols[cand])
            break

    if tier_col is not None:
        if np.issubdtype(tier_col.dtype, np.floating) and float(np.nanmax(tier_col)) <= 1.0001 and "priority" in prop_names:
            # Continuous priority fallback -> discrete tier
            tier = np.zeros(len(xyz), dtype=np.uint8)
            tier[tier_col >= 0.35] = 1
            tier[tier_col >= 0.70] = 2
        else:
            tier = np.clip(np.rint(np.nan_to_num(tier_col.astype(np.float32), nan=float(default_tier))), 0, 3).astype(np.uint8)
    else:
        tier = np.full((len(xyz),), int(default_tier), dtype=np.uint8)

    # Filter non-finite points if any
    valid = np.isfinite(xyz).all(axis=1)
    if not bool(np.all(valid)):
        xyz = xyz[valid]
        rgb = rgb[valid]
        tier = tier[valid]

    return {"xyz": xyz, "rgb": rgb, "tier": tier}


def _rotation_matrix_from_a_to_b(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return 3x3 proper rotation matrix (det=+1) rotating unit vector `a` onto `b`."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    va /= max(float(np.linalg.norm(va)), 1e-12)
    vb /= max(float(np.linalg.norm(vb)), 1e-12)
    c = float(np.clip(np.dot(va, vb), -1.0, 1.0))
    if c > 0.9999995:
        return np.eye(3, dtype=np.float64)
    if c < -0.9999995:
        # 180 deg rotation around an axis orthogonal to `va`
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(va, ortho))) > 0.9:
            ortho = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        axis = np.cross(va, ortho)
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        ux, uy, uz = axis
        K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + 2.0 * (K @ K)

    v = np.cross(va, vb)
    vx, vy, vz = v
    K = np.array([[0.0, -vz, vy], [vz, 0.0, -vx], [-vy, vx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + K + (K @ K) / (1.0 + c)


def compute_alignment_and_scale(
    images: list[dict[str, Any]],
    ref_xyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Estimate scene true up-axis from camera poses, robust center, and WebGL display scale."""
    if images:
        # Prefer full-overview cameras (symmetric 360 deg rings) to avoid close-up bias
        full_imgs = [
            img for img in images
            if not any(tok in img["name"].lower() for tok in ("tiere", "tier_e", "closeup", "close_up", "close-", "zone_"))
        ]
        use_imgs = full_imgs if len(full_imgs) >= 3 else images
        # Camera local up in COLMAP world coords is -R[1, :] (since +Y is image down)
        ups = np.array([-img["R"][1, :] for img in use_imgs], dtype=np.float64)
        mean_up = np.mean(ups, axis=0)
        up_norm = float(np.linalg.norm(mean_up))
        if up_norm > 1e-6:
            u_up = mean_up / up_norm
        else:
            u_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        u_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    R_align = _rotation_matrix_from_a_to_b(u_up, np.array([0.0, 1.0, 0.0], dtype=np.float64))

    if len(ref_xyz) > 0:
        p05 = np.percentile(ref_xyz, 5.0, axis=0)
        p95 = np.percentile(ref_xyz, 95.0, axis=0)
        center_world = (0.5 * (p05 + p95)).astype(np.float64)
        dists = np.linalg.norm(ref_xyz.astype(np.float64) - center_world[None, :], axis=1)
        scene_radius = float(np.percentile(dists, 95.0))
    elif images:
        cam_centers = np.array([img["C"] for img in images], dtype=np.float64)
        center_world = np.mean(cam_centers, axis=0)
        scene_radius = float(np.max(np.linalg.norm(cam_centers - center_world[None, :], axis=1)))
    else:
        center_world = np.zeros(3, dtype=np.float64)
        scene_radius = 5.0

    norm_scale = 5.0 / max(scene_radius, 1e-6)
    return R_align, center_world, norm_scale


def transform_points(
    xyz: np.ndarray,
    R_align: np.ndarray,
    center_world: np.ndarray,
    norm_scale: float,
) -> np.ndarray:
    """Apply similarity transform (R_align, -center_world, norm_scale) to Nx3 points."""
    if len(xyz) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    shifted = xyz.astype(np.float64) - center_world[None, :]
    aligned = (shifted @ R_align.T) * float(norm_scale)
    return aligned.astype(np.float32)


def is_closeup_view(name: str, dist_from_center: float, median_cam_dist: float) -> bool:
    """Classify camera as Close-up (Amber, 20 views) vs Full View (Teal, 36 views)."""
    low = name.lower()
    if any(tok in low for tok in ("tiere", "tier_e", "closeup", "close_up", "close-", "zone_")):
        return True
    if any(tok in low for tok in ("tiera", "tierb", "tierc", "tierd", "tier_a", "tier_b", "tier_c", "tier_d", "_full_")):
        return False
    return dist_from_center < 0.72 * max(median_cam_dist, 1e-6)


def transform_cameras(
    images: list[dict[str, Any]],
    R_align: np.ndarray,
    center_world: np.ndarray,
    norm_scale: float,
) -> list[dict[str, Any]]:
    """Transform COLMAP camera poses into the exact same aligned WebGL Y-up coordinate space."""
    if not images:
        return []

    raw_centers = np.array(
        [((img["C"] - center_world) @ R_align.T) * norm_scale for img in images],
        dtype=np.float64,
    )
    dists = np.linalg.norm(raw_centers, axis=1)
    median_dist = float(np.median(dists)) if len(dists) > 0 else 1.0

    out_cams: list[dict[str, Any]] = []
    for idx, img in enumerate(images):
        eye = raw_centers[idx]
        R_up = img["R"] @ R_align.T
        right = R_up[0, :].copy()
        right /= max(float(np.linalg.norm(right)), 1e-12)
        up = -R_up[1, :].copy()
        up /= max(float(np.linalg.norm(up)), 1e-12)
        fwd = R_up[2, :].copy()
        fwd /= max(float(np.linalg.norm(fwd)), 1e-12)

        fov_y = 2.0 * math.degrees(math.atan(0.5 * img["height"] / max(img["fy"], 1.0)))
        aspect = float(img["width"]) / max(float(img["height"]), 1.0)
        closeup = is_closeup_view(img["name"], float(dists[idx]), median_dist)

        out_cams.append(
            {
                "idx": idx,
                "name": img["name"],
                "isClose": bool(closeup),
                "eye": [round(float(v), 5) for v in eye],
                "right": [round(float(v), 5) for v in right],
                "up": [round(float(v), 5) for v in up],
                "fwd": [round(float(v), 5) for v in fwd],
                "fovY": round(float(fov_y), 2),
                "aspect": round(float(aspect), 4),
            }
        )
    return out_cams


def quantize_and_pack_cloud(
    xyz: np.ndarray,
    rgb: np.ndarray,
    tier: np.ndarray,
) -> dict[str, Any]:
    """Quantize XYZ to Int16 [-32767, 32767] with float32 bbox_min/bbox_scale and base64-encode."""
    n = int(len(xyz))
    if n == 0:
        return {
            "count": 0,
            "bbox_min": [0.0, 0.0, 0.0],
            "bbox_scale": [1.0, 1.0, 1.0],
            "qpos_b64": "",
            "rgb_b64": "",
            "tier_b64": "",
        }

    xyz_f32 = np.ascontiguousarray(xyz, dtype=np.float32)
    bmin = np.min(xyz_f32, axis=0).astype(np.float32)
    bmax = np.max(xyz_f32, axis=0).astype(np.float32)
    bscale = np.maximum(bmax - bmin, 1e-5).astype(np.float32)

    norm = (xyz_f32 - bmin[None, :]) / bscale[None, :]
    qpos = np.clip(np.rint(norm * 65534.0 - 32767.0), -32767, 32767).astype("<i2")
    rgb_u8 = np.ascontiguousarray(np.clip(rgb, 0, 255), dtype=np.uint8)
    tier_u8 = np.ascontiguousarray(np.clip(tier, 0, 3), dtype=np.uint8)

    return {
        "count": n,
        "bbox_min": [float(v) for v in bmin],
        "bbox_scale": [float(v) for v in bscale],
        "qpos_b64": base64.b64encode(qpos.tobytes()).decode("ascii"),
        "rgb_b64": base64.b64encode(rgb_u8.tobytes()).decode("ascii"),
        "tier_b64": base64.b64encode(tier_u8.tobytes()).decode("ascii"),
    }


def _load_json_if_exists(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _find_first_file(directory: Path, candidates: list[str], glob_patterns: list[str]) -> Path | None:
    if not directory.exists():
        return None
    for name in candidates:
        p = directory / name
        if p.exists():
            return p
    for pat in glob_patterns:
        matches = sorted(directory.glob(pat))
        if matches:
            return matches[0]
    return None


def _pick_num(d: dict[str, Any], *keys: str) -> float | None:
    for k in keys:
        if k in d and d[k] is not None and not isinstance(d[k], bool):
            try:
                v = float(d[k])
                if math.isfinite(v):
                    return v
            except (TypeError, ValueError):
                pass
    for sub in d.values():
        if isinstance(sub, dict):
            val = _pick_num(sub, *keys)
            if val is not None:
                return val
    return None


def collect_pipeline_stats(
    stage2_json: dict[str, Any],
    stage3a_json: dict[str, Any],
    stage1_json: dict[str, Any],
    n_adaptive: int,
    n_uniform: int,
    n_sparse: int,
    adaptive_tiers: np.ndarray,
    uniform_tiers: np.ndarray,
    cameras: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate Stage 2 + Stage 3a metrics for the HUD metrics card."""
    reg_cams = _pick_num(stage2_json, "registered", "registered_images", "num_registered", "registered_views", "num_images")
    total_cams = _pick_num(stage2_json, "total_views", "total_images", "expected_views", "num_input_images")
    if reg_cams is None:
        reg_cams = float(len(cameras))
    if total_cams is None:
        total_cams = float(max(len(cameras), 56 if len(cameras) >= 40 else len(cameras)))

    s2_post = stage2_json.get("after_dca_ba") if isinstance(stage2_json.get("after_dca_ba"), dict) else stage2_json
    rot_err = _pick_num(
        s2_post,
        "rot_mean_deg",
        "mean_rot_err_deg",
        "rot_err_deg",
        "rotation_error_deg",
        "median_rot_err_deg",
        "dca_mean_rot_err_deg",
    )

    tier_counts = {
        "base": int(np.sum(adaptive_tiers == 0)),
        "mid": int(np.sum(adaptive_tiers == 1)),
        "fastsam_high": int(np.sum(adaptive_tiers == 2)),
        "dca_anchor": int(np.sum(adaptive_tiers == 3)),
    }

    fastsam_gain = _pick_num(
        stage3a_json,
        "small_object_density_gain_ratio",
        "fastsam_high_gain_x",
        "high_priority_gain_x",
        "priority_gain_x",
        "fastsam_gain_x",
    )
    if fastsam_gain is None:
        uni_high = int(np.sum(uniform_tiers == 2))
        if uni_high > 0 and tier_counts["fastsam_high"] > 0:
            fastsam_gain = float(tier_counts["fastsam_high"]) / float(uni_high)

    # Prefer `adaptive` sub-dict in stage3a_audit_report.json over `uniform` sub-dict
    adp_sub = stage3a_json.get("adaptive") if isinstance(stage3a_json.get("adaptive"), dict) else stage3a_json
    alpha_leak = _pick_num(
        adp_sub,
        "alpha_leak_pct",
        "bg_leak_pct",
        "alpha_leakage_pct",
    )
    fg_cov = _pick_num(
        adp_sub,
        "fg_coverage_all_56_pct",
        "fg_coverage_pct",
        "foreground_coverage_pct",
        "coverage_pct",
    )
    if fg_cov is None:
        fg_cov = _pick_num(stage1_json, "avg_fg_coverage_pct", "fg_coverage_pct")

    n_full = sum(1 for c in cameras if not c["isClose"])
    n_close = sum(1 for c in cameras if c["isClose"])

    return {
        "stage2_reg": f"{int(round(reg_cams))}/{int(round(total_cams))}",
        "rot_err_deg": round(rot_err, 3) if rot_err is not None else None,
        "n_adaptive": int(n_adaptive),
        "n_uniform": int(n_uniform),
        "n_sparse": int(n_sparse),
        "tier_counts": tier_counts,
        "fastsam_gain_x": round(fastsam_gain, 2) if fastsam_gain is not None else None,
        "alpha_leak_pct": round(alpha_leak, 2) if alpha_leak is not None else None,
        "fg_coverage_pct": round(fg_cov, 2) if fg_cov is not None else None,
        "n_cameras": len(cameras),
        "n_full_cameras": n_full,
        "n_closeup_cameras": n_close,
    }


def _safe_json_for_html(obj: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML `<script>` block."""
    return json.dumps(obj, separators=(",", ":")).replace("</", "<\\/")


def build_viewer_html(
    adaptive_pack: dict[str, Any],
    uniform_pack: dict[str, Any],
    sparse_pack: dict[str, Any],
    cameras: list[dict[str, Any]],
    stats: dict[str, Any],
    scene_bounds: dict[str, Any],
    title: str = "Lowpoly City Stage 3a — Init Point Cloud & 56-Camera WebGL 2.0 Viewer",
) -> str:
    """Build the 100% offline, self-contained WebGL 2.0 point cloud viewer HTML."""
    payload = {
        "clouds": {
            "adaptive_rgb": adaptive_pack,
            "uniform_rgb": uniform_pack,
            "sparse_dca": sparse_pack,
        },
        "cameras": cameras,
        "stats": stats,
        "bounds": scene_bounds,
    }
    payload_json = _safe_json_for_html(payload)
    escaped_title = html_lib.escape(title)

    # Pre-format static display strings for initial DOM paint
    reg_str = html_lib.escape(str(stats.get("stage2_reg", "56/56")))
    rot_val = stats.get("rot_err_deg")
    rot_str = f"{rot_val:.3f}°" if isinstance(rot_val, (int, float)) else "N/A"
    gain_val = stats.get("fastsam_gain_x")
    gain_str = f"{gain_val:.2f}×" if isinstance(gain_val, (int, float)) else "N/A"
    leak_val = stats.get("alpha_leak_pct")
    leak_str = f"{leak_val:.2f}%" if isinstance(leak_val, (int, float)) else "N/A"
    cov_val = stats.get("fg_coverage_pct")
    cov_str = f"{cov_val:.1f}%" if isinstance(cov_val, (int, float)) else "N/A"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{escaped_title}</title>
<link rel="icon" href="data:,">
<style>
  :root {{
    --hud-bg: rgba(11, 16, 26, 0.86);
    --hud-border: rgba(148, 163, 184, 0.24);
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --btn-bg: rgba(30, 41, 59, 0.82);
    --btn-hover: rgba(51, 65, 85, 0.94);
    --card-bg: rgba(15, 23, 42, 0.68);
  }}
  body.light-slate {{
    --hud-bg: rgba(248, 250, 252, 0.90);
    --hud-border: rgba(71, 85, 105, 0.28);
    --text: #0f172a;
    --muted: #475569;
    --accent: #0284c7;
    --btn-bg: rgba(226, 232, 240, 0.90);
    --btn-hover: rgba(203, 213, 225, 0.96);
    --card-bg: rgba(241, 245, 249, 0.86);
  }}
  [hidden] {{ display: none !important; }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: #0c1018;
    color: var(--text);
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    font-size: 12px;
    user-select: none;
  }}
  #glCanvas {{
    position: fixed;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
  }}
  #glCanvas:active {{
    cursor: grabbing;
  }}
  .top-mode-bar {{
    position: fixed;
    top: 10px;
    left: 50%;
    transform: translateX(-50%);
    z-index: 20;
    display: flex;
    flex-wrap: nowrap;
    align-items: center;
    gap: 5px;
    padding: 5px 6px;
    background: var(--hud-bg);
    border: 1px solid var(--hud-border);
    border-radius: 10px;
    backdrop-filter: blur(8px);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    max-width: calc(100vw - 24px);
    overflow-x: auto;
  }}
  .mode-btn {{
    appearance: none;
    border: 1px solid var(--hud-border);
    background: var(--btn-bg);
    color: var(--text);
    padding: 5px 10px;
    border-radius: 7px;
    font-size: 11px;
    font-weight: 600;
    white-space: nowrap;
    cursor: pointer;
    transition: background 0.14s ease, border-color 0.14s ease, color 0.14s ease;
  }}
  .mode-btn:hover {{
    background: var(--btn-hover);
  }}
  .mode-btn.active {{
    background: #0284c7;
    border-color: #38bdf8;
    color: #ffffff;
  }}
  .hud-panel {{
    position: fixed;
    top: 56px;
    left: 10px;
    z-index: 15;
    width: 276px;
    max-width: 290px;
    background: var(--hud-bg);
    border: 1px solid var(--hud-border);
    border-radius: 10px;
    backdrop-filter: blur(8px);
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.36);
    overflow: hidden;
  }}
  .hud-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 7px 10px;
    border-bottom: 1px solid var(--hud-border);
  }}
  .hud-title {{
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.02em;
  }}
  .hud-collapse-btn {{
    appearance: none;
    border: 1px solid var(--hud-border);
    background: var(--btn-bg);
    color: var(--text);
    border-radius: 6px;
    padding: 2px 7px;
    font-size: 10.5px;
    font-weight: 600;
    cursor: pointer;
  }}
  .hud-body {{
    padding: 8px 10px 10px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    max-height: calc(100vh - 110px);
    overflow-y: auto;
  }}
  .ctrl-block {{
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}
  .ctrl-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
  }}
  .ctrl-label {{
    font-size: 11px;
    color: var(--muted);
    font-weight: 600;
  }}
  .ctrl-val {{
    font-size: 11px;
    font-variant-numeric: tabular-nums;
    font-weight: 700;
  }}
  input[type="range"] {{
    width: 100%;
    accent-color: var(--accent);
    cursor: pointer;
    margin: 0;
  }}
  .chk-row {{
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
  }}
  .cam-dot {{
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    vertical-align: middle;
  }}
  .preset-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 4px;
  }}
  .mini-btn {{
    appearance: none;
    border: 1px solid var(--hud-border);
    background: var(--btn-bg);
    color: var(--text);
    border-radius: 6px;
    padding: 5px 6px;
    font-size: 10.5px;
    font-weight: 600;
    cursor: pointer;
    text-align: center;
  }}
  .mini-btn:hover {{
    background: var(--btn-hover);
  }}
  .mini-btn.active {{
    border-color: var(--accent);
    color: var(--accent);
  }}
  .tier-legend {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 4px 6px;
    padding: 6px 7px;
    background: var(--card-bg);
    border: 1px solid var(--hud-border);
    border-radius: 7px;
    font-size: 10px;
  }}
  .legend-item {{
    display: flex;
    align-items: center;
    gap: 5px;
    white-space: nowrap;
  }}
  .swatch {{
    width: 8px;
    height: 8px;
    border-radius: 2px;
    flex-shrink: 0;
  }}
  .metrics-card {{
    background: var(--card-bg);
    border: 1px solid var(--hud-border);
    border-radius: 7px;
    padding: 7px 8px;
    display: flex;
    flex-direction: column;
    gap: 3px;
    font-size: 10.5px;
  }}
  .metric-line {{
    display: flex;
    justify-content: space-between;
    gap: 6px;
    font-variant-numeric: tabular-nums;
  }}
  .metric-k {{
    color: var(--muted);
  }}
  .metric-v {{
    font-weight: 700;
  }}
  .hud-foot {{
    font-size: 10px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    padding-top: 2px;
  }}
  .err-banner {{
    position: fixed;
    bottom: 12px;
    left: 50%;
    transform: translateX(-50%);
    z-index: 30;
    background: rgba(185, 28, 28, 0.92);
    color: #fff;
    padding: 8px 14px;
    border-radius: 8px;
    font-weight: 600;
  }}
</style>
</head>
<body>
  <canvas id="glCanvas"></canvas>

  <div class="top-mode-bar" role="toolbar" aria-label="Point cloud view modes">
    <button class="mode-btn active" data-mode="adaptive_rgb">Adaptive Init PC (RGB)</button>
    <button class="mode-btn" data-mode="priority_tiers">FastSAM Priority Tiers</button>
    <button class="mode-btn" data-mode="uniform_rgb">Uniform Baseline (Same N)</button>
    <button class="mode-btn" data-mode="sparse_dca">Stage 2 Sparse (DCA-BA)</button>
  </div>

  <aside class="hud-panel" id="hudPanel">
    <div class="hud-header">
      <span class="hud-title">Stage 3a Init PC Inspector</span>
      <button class="hud-collapse-btn" id="collapseBtn" type="button" title="Collapse/Expand HUD">Hide</button>
    </div>
    <div class="hud-body" id="hudBody">
      <div class="ctrl-block">
        <div class="ctrl-row">
          <span class="ctrl-label">Point Size</span>
          <span class="ctrl-val" id="ptSizeVal">3.2 px</span>
        </div>
        <input id="ptSizeSlider" type="range" min="1.5" max="8.0" step="0.1" value="3.2" />
      </div>

      <div class="ctrl-block">
        <label class="chk-row">
          <input id="camToggleChk" type="checkbox" checked />
          <span>{stats["n_cameras"]} Camera Frustums</span>
        </label>
        <div class="ctrl-row" style="font-size:10px;color:var(--muted);padding-left:18px;">
          <span><span class="cam-dot" style="background:#14b8a6"></span> {stats["n_full_cameras"]} Full</span>
          <span><span class="cam-dot" style="background:#f59e0b"></span> {stats["n_closeup_cameras"]} Close-up</span>
        </div>
      </div>

      <div class="ctrl-row">
        <span class="ctrl-label">Background</span>
        <button class="mini-btn" id="bgToggleBtn" type="button" style="min-width:118px;">Dark Studio</button>
      </div>

      <div class="ctrl-block">
        <span class="ctrl-label">Camera Presets</span>
        <div class="preset-grid">
          <button class="mini-btn active" data-preset="iso" type="button">Isometric</button>
          <button class="mini-btn" data-preset="top" type="button">Top-Down</button>
          <button class="mini-btn" data-preset="closeup" type="button">Close-up Deck</button>
          <button class="mini-btn" data-preset="street" type="button">Low Street</button>
        </div>
        <button class="mini-btn" id="resetViewBtn" type="button">Reset View</button>
      </div>

      <div class="tier-legend">
        <div class="legend-item"><span class="swatch" style="background:#ffb703"></span>T2 FastSAM High</div>
        <div class="legend-item"><span class="swatch" style="background:#2ec4b6"></span>T1 Mid Detail</div>
        <div class="legend-item"><span class="swatch" style="background:#00f5d4"></span>T3 DCA Anchor</div>
        <div class="legend-item"><span class="swatch" style="background:#4b6484"></span>T0 Base Surface</div>
      </div>

      <div class="metrics-card">
        <div class="metric-line"><span class="metric-k">Stage 2 Reg / Rot</span><span class="metric-v">{reg_str} · {rot_str}</span></div>
        <div class="metric-line"><span class="metric-k">Adaptive / Uniform</span><span class="metric-v">{stats["n_adaptive"]:,} / {stats["n_uniform"]:,}</span></div>
        <div class="metric-line"><span class="metric-k">Sparse (DCA-BA)</span><span class="metric-v">{stats["n_sparse"]:,} pts</span></div>
        <div class="metric-line"><span class="metric-k">FastSAM Gain</span><span class="metric-v">{gain_str}</span></div>
        <div class="metric-line"><span class="metric-k">Alpha Leak / FG Cov</span><span class="metric-v">{leak_str} / {cov_str}</span></div>
      </div>

      <div class="hud-foot">
        <span id="livePts">-- pts</span>
        <span id="liveFps">-- fps</span>
      </div>
      <div style="font-size:9.5px;color:var(--muted);line-height:1.3;">
        L-Drag: Orbit · R-Drag: Pan · Wheel: Zoom
      </div>
    </div>
  </aside>

  <div class="err-banner" id="errBanner" hidden></div>

<script id="viewer-payload" type="application/json">{payload_json}</script>
<script>
(() => {{
  "use strict";

  const payloadRaw = document.getElementById("viewer-payload").textContent;
  const PAYLOAD = JSON.parse(payloadRaw);
  const canvas = document.getElementById("glCanvas");
  const errBanner = document.getElementById("errBanner");

  function showError(msg) {{
    errBanner.textContent = msg;
    errBanner.hidden = false;
  }}

  const gl = canvas.getContext("webgl2", {{
    antialias: true,
    alpha: false,
    preserveDrawingBuffer: true
  }});
  if (!gl) {{
    showError("WebGL 2.0 is unavailable in this browser.");
    return;
  }}

  function decodeBase64Bytes(b64) {{
    if (!b64) return new Uint8Array(0);
    const bin = atob(b64);
    const len = bin.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) {{
      bytes[i] = bin.charCodeAt(i);
    }}
    return bytes;
  }}

  function unpackCloud(spec) {{
    const count = spec.count | 0;
    const qBytes = decodeBase64Bytes(spec.qpos_b64);
    const qpos = new Int16Array(qBytes.buffer, qBytes.byteOffset, count * 3);
    const rgb = decodeBase64Bytes(spec.rgb_b64);
    const tier = decodeBase64Bytes(spec.tier_b64);
    return {{
      count: count,
      bboxMin: new Float32Array(spec.bbox_min),
      bboxScale: new Float32Array(spec.bbox_scale),
      qpos: qpos,
      rgb: rgb,
      tier: tier,
      vao: null
    }};
  }}

  const clouds = {{
    adaptive_rgb: unpackCloud(PAYLOAD.clouds.adaptive_rgb),
    uniform_rgb: unpackCloud(PAYLOAD.clouds.uniform_rgb),
    sparse_dca: unpackCloud(PAYLOAD.clouds.sparse_dca)
  }};

  const POINT_VS = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec3 a_qpos;
layout(location = 1) in vec3 a_rgb;
layout(location = 2) in float a_tier;

uniform mat4 u_mvp;
uniform mat4 u_mv;
uniform vec3 u_bbox_min;
uniform vec3 u_bbox_scale;
uniform float u_point_size;
uniform float u_dpr;
uniform int u_color_mode;
uniform int u_sparse_boost;

out vec3 v_color;
out float v_depth_weight;

void main() {{
  vec3 norm_pos = (a_qpos + 32767.0) / 65534.0;
  vec3 world_pos = u_bbox_min + norm_pos * u_bbox_scale;
  vec4 view_pos = u_mv * vec4(world_pos, 1.0);
  gl_Position = u_mvp * vec4(world_pos, 1.0);

  float cam_dist = max(abs(view_pos.z), 0.75);
  float dist_scale = clamp(7.2 / cam_dist, 0.72, 1.55);
  int tier_id = int(a_tier + 0.5);

  float tier_scale = 1.0;
  if (u_color_mode == 1 && (tier_id == 2 || tier_id == 3)) {{
    tier_scale = 1.15;
  }} else if (u_sparse_boost == 1) {{
    tier_scale = 1.28;
  }}
  gl_PointSize = clamp(u_point_size * u_dpr * dist_scale * tier_scale, 1.0, 26.0);

  v_depth_weight = clamp(1.06 - 0.016 * cam_dist, 0.80, 1.08);

  if (u_color_mode == 1) {{
    if (tier_id == 2) {{
      v_color = vec3(1.000, 0.718, 0.012);
    }} else if (tier_id == 1) {{
      v_color = vec3(0.180, 0.769, 0.714);
    }} else if (tier_id == 3) {{
      v_color = vec3(0.000, 0.961, 0.831);
    }} else {{
      v_color = vec3(0.294, 0.392, 0.518);
    }}
  }} else {{
    v_color = a_rgb;
  }}
}}
`;

  const POINT_FS = `#version 300 es
precision highp float;
precision highp int;

in vec3 v_color;
in float v_depth_weight;
out vec4 out_color;

void main() {{
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(p, p);
  if (r2 > 0.96) discard;
  float r = sqrt(r2);
  float shade = mix(1.04, 0.85, r2);
  float rim = smoothstep(0.58, 0.95, r) * 0.07;
  vec3 col = clamp(v_color * shade * v_depth_weight + vec3(rim), 0.0, 1.0);
  out_color = vec4(col, 1.0);
}}
`;

  const CAM_VS = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_col;

uniform mat4 u_mvp;
out vec3 v_col;

void main() {{
  gl_Position = u_mvp * vec4(a_pos, 1.0);
  v_col = a_col;
}}
`;

  const CAM_FS = `#version 300 es
precision highp float;
precision highp int;

in vec3 v_col;
out vec4 out_color;

void main() {{
  out_color = vec4(v_col, 1.0);
}}
`;

  function compileShader(type, src) {{
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {{
      throw new Error("Shader compile error: " + gl.getShaderInfoLog(sh));
    }}
    return sh;
  }}

  function linkProgram(vsSrc, fsSrc) {{
    const prog = gl.createProgram();
    const vs = compileShader(gl.VERTEX_SHADER, vsSrc);
    const fs = compileShader(gl.FRAGMENT_SHADER, fsSrc);
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {{
      throw new Error("Program link error: " + gl.getProgramInfoLog(prog));
    }}
    return prog;
  }}

  let pointProg;
  let camProg;
  try {{
    pointProg = linkProgram(POINT_VS, POINT_FS);
    camProg = linkProgram(CAM_VS, CAM_FS);
  }} catch (err) {{
    showError(String(err));
    return;
  }}

  const ptLoc = {{
    u_mvp: gl.getUniformLocation(pointProg, "u_mvp"),
    u_mv: gl.getUniformLocation(pointProg, "u_mv"),
    u_bbox_min: gl.getUniformLocation(pointProg, "u_bbox_min"),
    u_bbox_scale: gl.getUniformLocation(pointProg, "u_bbox_scale"),
    u_point_size: gl.getUniformLocation(pointProg, "u_point_size"),
    u_dpr: gl.getUniformLocation(pointProg, "u_dpr"),
    u_color_mode: gl.getUniformLocation(pointProg, "u_color_mode"),
    u_sparse_boost: gl.getUniformLocation(pointProg, "u_sparse_boost")
  }};
  const camLoc = {{
    u_mvp: gl.getUniformLocation(camProg, "u_mvp")
  }};

  function uploadCloudVAO(cloud) {{
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);

    const bufPos = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, bufPos);
    gl.bufferData(gl.ARRAY_BUFFER, cloud.qpos, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.SHORT, false, 0, 0);

    const bufRgb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, bufRgb);
    gl.bufferData(gl.ARRAY_BUFFER, cloud.rgb, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.UNSIGNED_BYTE, true, 0, 0);

    const bufTier = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, bufTier);
    gl.bufferData(gl.ARRAY_BUFFER, cloud.tier, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.UNSIGNED_BYTE, false, 0, 0);

    gl.bindVertexArray(null);
    cloud.vao = vao;
  }}

  uploadCloudVAO(clouds.adaptive_rgb);
  uploadCloudVAO(clouds.uniform_rgb);
  uploadCloudVAO(clouds.sparse_dca);

  function buildCameraFrustumBuffers(cameras) {{
    const posList = [];
    const colList = [];
    const teal = [0.078, 0.722, 0.651];
    const amber = [0.961, 0.620, 0.043];

    function pushSeg(a, b, col) {{
      posList.push(a[0], a[1], a[2], b[0], b[1], b[2]);
      colList.push(col[0], col[1], col[2], col[0], col[1], col[2]);
    }}

    for (let i = 0; i < cameras.length; i++) {{
      const cam = cameras[i];
      const c = cam.eye;
      const r = cam.right;
      const u = cam.up;
      const f = cam.fwd;
      const col = cam.isClose ? amber : teal;

      const d = cam.isClose ? 0.58 : 0.90;
      const fovRad = (cam.fovY * Math.PI) / 180.0;
      const halfH = d * Math.tan(0.5 * fovRad);
      const halfW = halfH * cam.aspect;

      const fc = [c[0] + f[0] * d, c[1] + f[1] * d, c[2] + f[2] * d];
      const tl = [fc[0] - r[0] * halfW + u[0] * halfH, fc[1] - r[1] * halfW + u[1] * halfH, fc[2] - r[2] * halfW + u[2] * halfH];
      const tr = [fc[0] + r[0] * halfW + u[0] * halfH, fc[1] + r[1] * halfW + u[1] * halfH, fc[2] + r[2] * halfW + u[2] * halfH];
      const br = [fc[0] + r[0] * halfW - u[0] * halfH, fc[1] + r[1] * halfW - u[1] * halfH, fc[2] + r[2] * halfW - u[2] * halfH];
      const bl = [fc[0] - r[0] * halfW - u[0] * halfH, fc[1] - r[1] * halfW - u[1] * halfH, fc[2] - r[2] * halfW - u[2] * halfH];
      const upTip = [
        fc[0] + u[0] * (halfH * 1.42),
        fc[1] + u[1] * (halfH * 1.42),
        fc[2] + u[2] * (halfH * 1.42)
      ];

      // 4 rays from camera eye
      pushSeg(c, tl, col);
      pushSeg(c, tr, col);
      pushSeg(c, br, col);
      pushSeg(c, bl, col);
      // 4 far-plane edges
      pushSeg(tl, tr, col);
      pushSeg(tr, br, col);
      pushSeg(br, bl, col);
      pushSeg(bl, tl, col);
      // Up-orientation triangle
      pushSeg(tl, upTip, col);
      pushSeg(tr, upTip, col);
    }}

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);

    const posArr = new Float32Array(posList);
    const colArr = new Float32Array(colList);

    const bPos = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, bPos);
    gl.bufferData(gl.ARRAY_BUFFER, posArr, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    const bCol = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, bCol);
    gl.bufferData(gl.ARRAY_BUFFER, colArr, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    gl.bindVertexArray(null);
    return {{ vao: vao, vertexCount: posList.length / 3 }};
  }}

  const camLines = buildCameraFrustumBuffers(PAYLOAD.cameras || []);

  // Matrix math helpers
  function norm3(v) {{
    const l = Math.hypot(v[0], v[1], v[2]) || 1e-8;
    return [v[0] / l, v[1] / l, v[2] / l];
  }}
  function cross3(a, b) {{
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0]
    ];
  }}
  function dot3(a, b) {{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }}
  function mulMat4(a, b) {{
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) {{
      for (let r = 0; r < 4; r++) {{
        o[c * 4 + r] =
          a[r] * b[c * 4] +
          a[4 + r] * b[c * 4 + 1] +
          a[8 + r] * b[c * 4 + 2] +
          a[12 + r] * b[c * 4 + 3];
      }}
    }}
    return o;
  }}
  function perspective(fovRad, aspect, near, far) {{
    const f = 1.0 / Math.tan(0.5 * fovRad);
    const nf = 1.0 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0
    ]);
  }}
  function lookAt(eye, target, up) {{
    const z = norm3([eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]]);
    const x = norm3(cross3(up, z));
    const y = cross3(z, x);
    return new Float32Array([
      x[0], y[0], z[0], 0,
      x[1], y[1], z[1], 0,
      x[2], y[2], z[2], 0,
      -dot3(x, eye), -dot3(y, eye), -dot3(z, eye), 1
    ]);
  }}

  const sceneRadius = Math.max(Number((PAYLOAD.bounds && PAYLOAD.bounds.radius) || 5.0), 1.0);
  const sceneCenter = (PAYLOAD.bounds && PAYLOAD.bounds.center) || [0, 0, 0];

  const PRESETS = {{
    iso: {{ yaw: 0.74, pitch: 0.54, dist: sceneRadius * 1.85, target: [sceneCenter[0], sceneCenter[1], sceneCenter[2]] }},
    top: {{ yaw: 0.0, pitch: 1.50, dist: sceneRadius * 2.00, target: [sceneCenter[0], sceneCenter[1], sceneCenter[2]] }},
    closeup: {{ yaw: 0.62, pitch: 0.36, dist: sceneRadius * 0.72, target: [sceneCenter[0], sceneCenter[1] + 0.06 * sceneRadius, sceneCenter[2]] }},
    street: {{ yaw: -0.96, pitch: 0.14, dist: sceneRadius * 0.96, target: [sceneCenter[0], sceneCenter[1] + 0.02 * sceneRadius, sceneCenter[2]] }}
  }};

  const state = {{
    mode: "adaptive_rgb",
    preset: "iso",
    pointSize: 3.2,
    showCameras: true,
    bgMode: "dark",
    yaw: PRESETS.iso.yaw,
    pitch: PRESETS.iso.pitch,
    dist: PRESETS.iso.dist,
    target: PRESETS.iso.target.slice(),
    fps: 60.0,
    dpr: 1.0
  }};

  // UI elements
  const modeBtns = Array.from(document.querySelectorAll(".mode-btn"));
  const presetBtns = Array.from(document.querySelectorAll("[data-preset]"));
  const ptSizeSlider = document.getElementById("ptSizeSlider");
  const ptSizeVal = document.getElementById("ptSizeVal");
  const camToggleChk = document.getElementById("camToggleChk");
  const bgToggleBtn = document.getElementById("bgToggleBtn");
  const resetViewBtn = document.getElementById("resetViewBtn");
  const collapseBtn = document.getElementById("collapseBtn");
  const hudBody = document.getElementById("hudBody");
  const livePts = document.getElementById("livePts");
  const liveFps = document.getElementById("liveFps");

  function getActiveCloud() {{
    if (state.mode === "uniform_rgb") return clouds.uniform_rgb;
    if (state.mode === "sparse_dca") return clouds.sparse_dca;
    return clouds.adaptive_rgb;
  }}

  function setMode(name) {{
    if (!["adaptive_rgb", "priority_tiers", "uniform_rgb", "sparse_dca"].includes(name)) {{
      return false;
    }}
    state.mode = name;
    for (const btn of modeBtns) {{
      btn.classList.toggle("active", btn.dataset.mode === name);
    }}
    livePts.textContent = getActiveCloud().count.toLocaleString() + " pts";
    return true;
  }}

  function setPreset(name) {{
    const p = PRESETS[name];
    if (!p) return false;
    state.preset = name;
    state.yaw = p.yaw;
    state.pitch = p.pitch;
    state.dist = p.dist;
    state.target = p.target.slice();
    for (const btn of presetBtns) {{
      btn.classList.toggle("active", btn.dataset.preset === name);
    }}
    return true;
  }}

  function toggleCameras(flag) {{
    state.showCameras = Boolean(flag);
    camToggleChk.checked = state.showCameras;
    return state.showCameras;
  }}

  function setPointSize(v) {{
    const val = Math.min(8.0, Math.max(1.5, Number(v) || 3.2));
    state.pointSize = val;
    ptSizeSlider.value = val.toFixed(1);
    ptSizeVal.textContent = val.toFixed(1) + " px";
    return val;
  }}

  function setBackground(mode) {{
    state.bgMode = mode === "light" ? "light" : "dark";
    document.body.classList.toggle("light-slate", state.bgMode === "light");
    bgToggleBtn.textContent = state.bgMode === "light" ? "Light Slate" : "Dark Studio";
  }}

  for (const btn of modeBtns) {{
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  }}
  for (const btn of presetBtns) {{
    btn.addEventListener("click", () => setPreset(btn.dataset.preset));
  }}
  ptSizeSlider.addEventListener("input", (e) => setPointSize(e.target.value));
  camToggleChk.addEventListener("change", (e) => toggleCameras(e.target.checked));
  bgToggleBtn.addEventListener("click", () => setBackground(state.bgMode === "dark" ? "light" : "dark"));
  resetViewBtn.addEventListener("click", () => setPreset("iso"));
  collapseBtn.addEventListener("click", () => {{
    const hidden = !hudBody.hidden;
    hudBody.hidden = hidden;
    collapseBtn.textContent = hidden ? "Show" : "Hide";
  }});

  // Smooth orbit / pan / zoom mouse controls
  let dragMode = null;
  let lastX = 0;
  let lastY = 0;

  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("mousedown", (e) => {{
    lastX = e.clientX;
    lastY = e.clientY;
    if (e.button === 2 || e.button === 1 || e.shiftKey) {{
      dragMode = "pan";
    }} else if (e.button === 0) {{
      dragMode = "orbit";
    }}
  }});
  window.addEventListener("mouseup", () => {{
    dragMode = null;
  }});
  window.addEventListener("mousemove", (e) => {{
    if (!dragMode) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;

    if (dragMode === "orbit") {{
      state.yaw -= dx * 0.0065;
      state.pitch = Math.max(-1.53, Math.min(1.53, state.pitch + dy * 0.0065));
    }} else if (dragMode === "pan") {{
      const cp = Math.cos(state.pitch);
      const sp = Math.sin(state.pitch);
      const sy = Math.sin(state.yaw);
      const cy = Math.cos(state.yaw);
      const eye = [
        state.target[0] + state.dist * cp * sy,
        state.target[1] + state.dist * sp,
        state.target[2] + state.dist * cp * cy
      ];
      const fwd = norm3([state.target[0] - eye[0], state.target[1] - eye[1], state.target[2] - eye[2]]);
      const right = norm3(cross3(fwd, [0, 1, 0]));
      const up = cross3(right, fwd);
      const panScale = state.dist * 0.0014;
      state.target[0] -= (right[0] * dx - up[0] * dy) * panScale;
      state.target[1] -= (right[1] * dx - up[1] * dy) * panScale;
      state.target[2] -= (right[2] * dx - up[2] * dy) * panScale;
    }}
  }});
  canvas.addEventListener("wheel", (e) => {{
    e.preventDefault();
    const factor = Math.exp(e.deltaY * 0.0011);
    state.dist = Math.max(0.35, Math.min(sceneRadius * 12.0, state.dist * factor));
  }}, {{ passive: false }});

  function resizeCanvas() {{
    const dpr = Math.min(window.devicePixelRatio || 1, 2.0);
    state.dpr = dpr;
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {{
      canvas.width = w;
      canvas.height = h;
    }}
    gl.viewport(0, 0, canvas.width, canvas.height);
  }}

  function renderFrame() {{
    resizeCanvas();
    if (state.bgMode === "light") {{
      gl.clearColor(0.886, 0.910, 0.941, 1.0);
    }} else {{
      gl.clearColor(0.047, 0.063, 0.094, 1.0);
    }}
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);

    const cp = Math.cos(state.pitch);
    const sp = Math.sin(state.pitch);
    const sy = Math.sin(state.yaw);
    const cy = Math.cos(state.yaw);
    const eye = [
      state.target[0] + state.dist * cp * sy,
      state.target[1] + state.dist * sp,
      state.target[2] + state.dist * cp * cy
    ];

    const aspect = canvas.width / Math.max(1, canvas.height);
    const proj = perspective((45.0 * Math.PI) / 180.0, aspect, 0.04, sceneRadius * 40.0);
    const view = lookAt(eye, state.target, [0, 1, 0]);
    const mvp = mulMat4(proj, view);

    const cloud = getActiveCloud();
    if (cloud.count > 0) {{
      gl.useProgram(pointProg);
      gl.bindVertexArray(cloud.vao);
      gl.uniformMatrix4fv(ptLoc.u_mvp, false, mvp);
      gl.uniformMatrix4fv(ptLoc.u_mv, false, view);
      gl.uniform3fv(ptLoc.u_bbox_min, cloud.bboxMin);
      gl.uniform3fv(ptLoc.u_bbox_scale, cloud.bboxScale);
      gl.uniform1f(ptLoc.u_point_size, state.pointSize);
      gl.uniform1f(ptLoc.u_dpr, state.dpr);
      gl.uniform1i(ptLoc.u_color_mode, state.mode === "priority_tiers" ? 1 : 0);
      gl.uniform1i(ptLoc.u_sparse_boost, state.mode === "sparse_dca" ? 1 : 0);
      gl.drawArrays(gl.POINTS, 0, cloud.count);
    }}

    if (state.showCameras && camLines.vertexCount > 0) {{
      gl.useProgram(camProg);
      gl.bindVertexArray(camLines.vao);
      gl.uniformMatrix4fv(camLoc.u_mvp, false, mvp);
      gl.drawArrays(gl.LINES, 0, camLines.vertexCount);
    }}

    gl.bindVertexArray(null);
  }}

  let frameCounter = 0;
  let lastFpsStamp = performance.now();

  function tick(now) {{
    renderFrame();
    frameCounter += 1;
    const elapsed = now - lastFpsStamp;
    if (elapsed >= 450) {{
      state.fps = (frameCounter * 1000.0) / elapsed;
      liveFps.textContent = state.fps.toFixed(0) + " fps";
      frameCounter = 0;
      lastFpsStamp = now;
    }}
    requestAnimationFrame(tick);
  }}

  setMode("adaptive_rgb");
  setPreset("iso");
  setPointSize(3.2);
  toggleCameras(true);
  setBackground("dark");
  renderFrame();
  requestAnimationFrame(tick);

  window.__PC_VIEWER__ = {{
    setMode: function(name) {{
      const ok = setMode(name);
      renderFrame();
      return ok;
    }},
    setPreset: function(name) {{
      const ok = setPreset(name);
      renderFrame();
      return ok;
    }},
    toggleCameras: function(flag) {{
      const res = toggleCameras(flag);
      renderFrame();
      return res;
    }},
    setPointSize: function(v) {{
      const res = setPointSize(v);
      renderFrame();
      return res;
    }},
    getStats: function() {{
      const cloud = getActiveCloud();
      return {{
        activeMode: state.mode,
        pointCount: cloud.count,
        fps: Number(state.fps.toFixed(1)),
        canvasSize: {{ width: canvas.width, height: canvas.height }},
        cameraPresets: Object.keys(PRESETS),
        pointSize: state.pointSize,
        showCameras: state.showCameras,
        background: state.bgMode,
        cameraCount: (PAYLOAD.cameras || []).length,
        embeddedStats: PAYLOAD.stats
      }};
    }},
    getGlError: function() {{
      return gl.getError();
    }}
  }};
}})();
</script>
</body>
</html>
"""


def verify_html_and_js(html_text: str) -> dict[str, Any]:
    """Validate WebGL 2.0 compliance, offline invariants, and JS syntax via `node --check`."""
    assertions: list[str] = []

    if '<link rel="icon" href="data:,">' not in html_text:
        raise AssertionError("Missing <link rel=\"icon\" href=\"data:,\">")
    assertions.append("favicon data:, present")

    if "[hidden] { display: none !important; }" not in html_text:
        raise AssertionError("Missing CSS rule [hidden] { display: none !important; }")
    assertions.append("[hidden] CSS rule present")

    if "bitfieldExtract" in html_text:
        raise AssertionError("Forbidden GLSL call bitfieldExtract found")
    assertions.append("zero bitfieldExtract")

    if re.search(r"https?://", html_text):
        raise AssertionError("External http(s) URL found in offline HTML")
    assertions.append("zero external http/https URLs")

    if html_text.count("#version 300 es") < 4:
        raise AssertionError("Expected #version 300 es in all 4 shaders (Point VS/FS + Cam VS/FS)")
    if html_text.count("precision highp float;") < 4:
        raise AssertionError("Expected precision highp float; in all 4 shaders")
    if html_text.count("precision highp int;") < 4:
        raise AssertionError("Expected precision highp int; in all 4 shaders")
    assertions.append("4x WebGL2 shaders with highp float + highp int")

    for req_api in ("window.__PC_VIEWER__", "setMode", "setPreset", "toggleCameras", "setPointSize", "getStats", "getGlError"):
        if req_api not in html_text:
            raise AssertionError(f"Missing required QA API symbol: {req_api}")
    assertions.append("window.__PC_VIEWER__ API symbols present")

    # Extract executable <script> blocks (skip type="application/json")
    scripts = re.findall(r"<script(?![^>]*type=[\"']application/json[\"'])[^>]*>(.*?)</script>", html_text, flags=re.DOTALL | re.IGNORECASE)
    if not scripts:
        raise AssertionError("No executable <script> blocks found in HTML")

    node_bin = shutil.which("node")
    if not node_bin:
        raise RuntimeError("Node.js executable not found in PATH; cannot run `node --check`")

    with tempfile.TemporaryDirectory(prefix="pc_viewer_js_check_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for idx, js_code in enumerate(scripts):
            js_file = tmp_path / f"script_{idx}.js"
            js_file.write_text(js_code, encoding="utf-8")
            proc = subprocess.run(
                [node_bin, "--check", str(js_file)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode != 0:
                raise AssertionError(
                    f"node --check failed on script_{idx}.js:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
                )
    assertions.append(f"node --check passed on {len(scripts)} script block(s)")

    # Validate JSON payload round-trip
    m_json = re.search(r'<script id="viewer-payload" type="application/json">(.*?)</script>', html_text, flags=re.DOTALL)
    if not m_json:
        raise AssertionError("Missing viewer-payload JSON block")
    payload = json.loads(m_json.group(1).replace("<\\/", "</"))
    for key in ("adaptive_rgb", "uniform_rgb", "sparse_dca"):
        c = payload["clouds"][key]
        n = c["count"]
        assert len(base64.b64decode(c["qpos_b64"])) == n * 6, f"{key} qpos byte mismatch"
        assert len(base64.b64decode(c["rgb_b64"])) == n * 3, f"{key} rgb byte mismatch"
        assert len(base64.b64decode(c["tier_b64"])) == n * 1, f"{key} tier byte mismatch"
    assertions.append("base64 buffer byte-length verification passed")

    return {"ok": True, "assertions": assertions}


def _rotmat_to_qvec(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert 3x3 rotation matrix to COLMAP unit quaternion (qw, qx, qy, qz)."""
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    return float(qw), float(qx), float(qy), float(qz)


def _write_synthetic_colmap_txt(sparse_dir: Path, n_cams: int = 6, n_sparse: int = 120) -> None:
    """Write synthetic COLMAP text files (cameras.txt, images.txt, points3D.txt) for --self-test."""
    sparse_dir.mkdir(parents=True, exist_ok=True)
    cameras_lines = [
        "# Camera list with one line of data per camera:",
        "1 PINHOLE 1536 1536 1854.0 1854.0 768.0 768.0",
    ]
    (sparse_dir / "cameras.txt").write_text("\n".join(cameras_lines) + "\n", encoding="utf-8")

    # Build 4 full views symmetrically around Z-up + 2 close-up views
    img_lines = ["# Image list with two lines of data per image:"]
    n_full = max(4, n_cams - 2)
    for i in range(n_cams):
        is_close = i >= n_full
        az = 2.0 * math.pi * (i if not is_close else (i - n_full)) / float(n_full if not is_close else max(1, n_cams - n_full))
        el = math.radians(28.0 if not is_close else 15.0)
        r = 12.0 if not is_close else 7.0
        C = np.array([r * math.cos(el) * math.cos(az), r * math.cos(el) * math.sin(az), r * math.sin(el)], dtype=np.float64)
        fwd = -C / np.linalg.norm(C)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(fwd, world_up)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        down /= np.linalg.norm(down)
        R = np.vstack([right, down, fwd])
        t = -R @ C
        qw, qx, qy, qz = _rotmat_to_qvec(R)
        prefix = f"view_{i:03d}" + ("_tierA_mid_full_el28.png" if not is_close else "_tierE_closeup_zone_0.png")
        img_lines.append(f"{i + 1} {qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} 1 {prefix}")
        img_lines.append("768.0 768.0 -1")
    (sparse_dir / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")

    rng = np.random.default_rng(123)
    pts_lines = ["# 3D point list:"]
    for pid in range(1, n_sparse + 1):
        p = rng.uniform(-3.0, 3.0, size=3)
        c = rng.integers(40, 240, size=3)
        pts_lines.append(f"{pid} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]} 0.25 1 0")
    (sparse_dir / "points3D.txt").write_text("\n".join(pts_lines) + "\n", encoding="utf-8")


def _write_synthetic_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray, tier: np.ndarray, binary: bool = True) -> None:
    """Write a synthetic ASCII or binary_little_endian PLY for --self-test."""
    n = len(xyz)
    if binary:
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "property uchar tier_and_flag\n"
            "end_header\n"
        ).encode("ascii")
        dt = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("tier_and_flag", "u1"),
        ])
        rec = np.empty(n, dtype=dt)
        rec["x"] = xyz[:, 0]
        rec["y"] = xyz[:, 1]
        rec["z"] = xyz[:, 2]
        rec["red"] = rgb[:, 0]
        rec["green"] = rgb[:, 1]
        rec["blue"] = rgb[:, 2]
        rec["tier_and_flag"] = tier
        path.write_bytes(header + rec.tobytes())
    else:
        lines = [
            "ply",
            "format ascii 1.0",
            f"element vertex {n}",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "property uchar tier_and_flag",
            "end_header",
        ]
        for i in range(n):
            lines.append(
                f"{xyz[i, 0]:.5f} {xyz[i, 1]:.5f} {xyz[i, 2]:.5f} "
                f"{int(rgb[i, 0])} {int(rgb[i, 1])} {int(rgb[i, 2])} {int(tier[i])}"
            )
        path.write_text("\n".join(lines) + "\n", encoding="ascii")


def _apply_meta_npz_tiers(
    adaptive: dict[str, np.ndarray],
    meta_npz_path: Path | None,
) -> None:
    """Populate `tier` (0=base, 1=mid, 2=fastsam_high, 3=dca_anchor) from sidecar `.npz` if present."""
    if meta_npz_path is None or not meta_npz_path.exists():
        return
    n_pts = len(adaptive["xyz"])
    if n_pts == 0:
        return
    try:
        with np.load(meta_npz_path, allow_pickle=True) as npz:
            keys = set(npz.files)
            tiers = adaptive["tier"].copy()
            updated = False
            for k in ("priority_tier", "tier_and_flag", "tier", "tiers", "point_tier"):
                if k in keys and len(npz[k]) == n_pts:
                    arr = np.asarray(npz[k])
                    if np.issubdtype(arr.dtype, np.number):
                        tiers = np.clip(np.rint(arr.astype(np.float32)), 0, 3).astype(np.uint8)
                        updated = True
                        break
            for k in ("source_flag", "is_anchor", "is_dca_anchor", "anchor_mask"):
                if k in keys and len(npz[k]) == n_pts:
                    anc = np.asarray(npz[k]).astype(bool)
                    tiers[anc] = 3
                    updated = True
                    break
            if updated:
                adaptive["tier"] = tiers
    except (OSError, ValueError):
        pass


def build_viewer_from_inputs(
    sparse_dir: Path,
    adaptive_ply: Path,
    uniform_ply: Path,
    output_html: Path,
    sparse_ply: Path | None = None,
    meta_npz_path: Path | None = None,
    stage2_metrics_path: Path | None = None,
    stage3a_metrics_path: Path | None = None,
    stage1_metrics_path: Path | None = None,
) -> dict[str, Any]:
    """Load real or synthetic Stage 2 + Stage 3a artifacts, build viewer HTML, and verify JS."""
    sparse_data = parse_colmap_sparse(sparse_dir)
    adaptive = load_ply_point_cloud(adaptive_ply, default_tier=0)
    _apply_meta_npz_tiers(adaptive, meta_npz_path)
    uniform = load_ply_point_cloud(uniform_ply, default_tier=0)

    if sparse_ply is not None and sparse_ply.exists():
        sparse_pc = load_ply_point_cloud(sparse_ply, default_tier=3)
    else:
        n_sp = len(sparse_data["points_xyz"])
        sparse_pc = {
            "xyz": sparse_data["points_xyz"],
            "rgb": sparse_data["points_rgb"],
            "tier": np.full((n_sp,), 3, dtype=np.uint8),
        }

    ref_xyz = adaptive["xyz"] if len(adaptive["xyz"]) > 0 else sparse_pc["xyz"]
    R_align, center_world, norm_scale = compute_alignment_and_scale(sparse_data["images"], ref_xyz)

    adaptive_xyz_wgl = transform_points(adaptive["xyz"], R_align, center_world, norm_scale)
    uniform_xyz_wgl = transform_points(uniform["xyz"], R_align, center_world, norm_scale)
    sparse_xyz_wgl = transform_points(sparse_pc["xyz"], R_align, center_world, norm_scale)
    cameras_wgl = transform_cameras(sparse_data["images"], R_align, center_world, norm_scale)

    adaptive_pack = quantize_and_pack_cloud(adaptive_xyz_wgl, adaptive["rgb"], adaptive["tier"])
    uniform_pack = quantize_and_pack_cloud(uniform_xyz_wgl, uniform["rgb"], uniform["tier"])
    sparse_pack = quantize_and_pack_cloud(sparse_xyz_wgl, sparse_pc["rgb"], sparse_pc["tier"])

    if len(adaptive_xyz_wgl) > 0:
        bmin = np.min(adaptive_xyz_wgl, axis=0)
        bmax = np.max(adaptive_xyz_wgl, axis=0)
        bcenter = (0.5 * (bmin + bmax)).tolist()
        bradius = float(max(np.linalg.norm(bmax - bmin) * 0.5, 1.0))
    else:
        bcenter = [0.0, 0.0, 0.0]
        bradius = 5.0

    stage2_json = _load_json_if_exists(stage2_metrics_path)
    stage3a_json = _load_json_if_exists(stage3a_metrics_path)
    stage1_json = _load_json_if_exists(stage1_metrics_path)

    stats = collect_pipeline_stats(
        stage2_json=stage2_json,
        stage3a_json=stage3a_json,
        stage1_json=stage1_json,
        n_adaptive=adaptive_pack["count"],
        n_uniform=uniform_pack["count"],
        n_sparse=sparse_pack["count"],
        adaptive_tiers=adaptive["tier"],
        uniform_tiers=uniform["tier"],
        cameras=cameras_wgl,
    )

    html_text = build_viewer_html(
        adaptive_pack=adaptive_pack,
        uniform_pack=uniform_pack,
        sparse_pack=sparse_pack,
        cameras=cameras_wgl,
        stats=stats,
        scene_bounds={"center": [round(float(v), 5) for v in bcenter], "radius": round(bradius, 4)},
    )

    qa = verify_html_and_js(html_text)
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(html_text, encoding="utf-8")

    return {
        "output_html": str(output_html),
        "html_bytes": len(html_text.encode("utf-8")),
        "stats": stats,
        "qa": qa,
    }


def run_self_test() -> None:
    """Build a synthetic 500-point + 6-camera viewer in temp dir and run all checks."""
    print("[self-test] Creating temporary synthetic dataset (500 points, 6 cameras)...")
    rng = np.random.default_rng(42)

    with tempfile.TemporaryDirectory(prefix="mod_s3a_03_selftest_") as tmp_dir:
        tmp = Path(tmp_dir)
        sparse_dir = tmp / "sparse" / "0"
        _write_synthetic_colmap_txt(sparse_dir, n_cams=6, n_sparse=120)

        n_pts = 500
        xyz_a = rng.uniform(-3.5, 3.5, size=(n_pts, 3)).astype(np.float32)
        rgb_a = rng.integers(30, 245, size=(n_pts, 3), dtype=np.uint8)
        tier_a = rng.choice([0, 1, 2, 3], size=n_pts, p=[0.35, 0.25, 0.30, 0.10]).astype(np.uint8)

        xyz_u = rng.uniform(-3.5, 3.5, size=(n_pts, 3)).astype(np.float32)
        rgb_u = rng.integers(30, 245, size=(n_pts, 3), dtype=np.uint8)
        tier_u = np.zeros((n_pts,), dtype=np.uint8)

        adaptive_ply = tmp / "adaptive_init.ply"
        uniform_ply = tmp / "uniform_init.ply"
        _write_synthetic_ply(adaptive_ply, xyz_a, rgb_a, tier_a, binary=True)
        _write_synthetic_ply(uniform_ply, xyz_u, rgb_u, tier_u, binary=False)

        # Verify Int16 quantization roundtrip precision
        pack = quantize_and_pack_cloud(xyz_a, rgb_a, tier_a)
        q_arr = np.frombuffer(base64.b64decode(pack["qpos_b64"]), dtype="<i2").reshape(n_pts, 3).astype(np.float32)
        bmin = np.asarray(pack["bbox_min"], dtype=np.float32)
        bscale = np.asarray(pack["bbox_scale"], dtype=np.float32)
        recon = bmin[None, :] + ((q_arr + 32767.0) / 65534.0) * bscale[None, :]
        max_err = float(np.max(np.abs(recon - xyz_a)))
        assert max_err < 1e-3, f"Int16 quantization error too high: {max_err}"

        s2_json = tmp / "stage2_metrics.json"
        s2_json.write_text(json.dumps({"registered_images": 6, "total_images": 6, "mean_rot_err_deg": 0.142}), encoding="utf-8")
        s3a_json = tmp / "stage3a_metrics.json"
        s3a_json.write_text(json.dumps({"fastsam_high_gain_x": 3.45, "alpha_leak_pct": 0.42, "fg_coverage_pct": 98.7}), encoding="utf-8")

        out_html = tmp / "synthetic_viewer.html"
        result = build_viewer_from_inputs(
            sparse_dir=sparse_dir,
            adaptive_ply=adaptive_ply,
            uniform_ply=uniform_ply,
            output_html=out_html,
            stage2_metrics_path=s2_json,
            stage3a_metrics_path=s3a_json,
        )

        # Also test COLMAP .bin parser roundtrip in temp dir
        bin_dir = tmp / "sparse_bin" / "0"
        bin_dir.mkdir(parents=True, exist_ok=True)
        # Write 1 PINHOLE camera (model_id=1)
        cam_bytes = struct.pack("<Q", 1) + struct.pack("<IiQQ4d", 1, 1, 1536, 1536, 1854.0, 1854.0, 768.0, 768.0)
        (bin_dir / "cameras.bin").write_bytes(cam_bytes)
        # Write 1 image with 1 2D point
        img_bytes = (
            struct.pack("<Q", 1)
            + struct.pack("<I7dI", 1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 1)
            + b"view_000_tierA_mid_full_el28.png\x00"
            + struct.pack("<Qddq", 1, 768.0, 768.0, 1)
        )
        (bin_dir / "images.bin").write_bytes(img_bytes)
        # Write 1 3D point with track_length=1
        pts_bytes = struct.pack("<Q", 1) + struct.pack("<Q3d3BdQII", 1, 1.2, -0.5, 0.3, 100, 150, 200, 0.1, 1, 1, 0)
        (bin_dir / "points3D.bin").write_bytes(pts_bytes)
        parsed_bin = parse_colmap_sparse(bin_dir)
        assert parsed_bin["format"] == "bin"
        assert len(parsed_bin["images"]) == 1 and len(parsed_bin["points_xyz"]) == 1

        # Confirm camera alignment maps Z-up synthetic world to +Y in WebGL
        sparse_data = parse_colmap_sparse(sparse_dir)
        R_align, _, _ = compute_alignment_and_scale(sparse_data["images"], xyz_a)
        aligned_z = R_align @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        assert aligned_z[1] > 0.90, f"Expected synthetic Z-up to align toward +Y, got {aligned_z}"

        print(f"[self-test] Int16 max roundtrip err: {max_err:.6f}")
        print(f"[self-test] Synthetic HTML bytes   : {result['html_bytes']:,}")
        for item in result["qa"]["assertions"]:
            print(f"[self-test] OK: {item}")
        print("[self-test] OK: COLMAP .bin and .txt parsers verified")
    print("[self-test] ALL CHECKS PASSED (temp files cleaned up).")


def _resolve_real_inputs(args: argparse.Namespace) -> dict[str, Path | None]:
    sparse_dir = Path(args.sparse_dir) if args.sparse_dir else None
    if sparse_dir is None:
        for cand in (
            STAGE2_DIR / "clean_colmap_scene" / "sparse" / "0",
            STAGE2_DIR / "sparse_txt" / "0",
            STAGE2_DIR / "sparse" / "0",
        ):
            if cand.exists():
                sparse_dir = cand
                break
        if sparse_dir is None:
            sparse_dir = STAGE2_DIR / "clean_colmap_scene" / "sparse" / "0"

    adaptive_ply = Path(args.adaptive_ply) if args.adaptive_ply else _find_first_file(
        STAGE3A_DIR,
        [
            "init_point_cloud.ply",
            "adaptive_init_pc.ply",
            "init_pc_adaptive.ply",
            "lowpoly_city_adaptive_init.ply",
            "lowpoly_city_init_adaptive.ply",
        ],
        ["*adaptive*.ply", "init_point_cloud*.ply"],
    )
    uniform_ply = Path(args.uniform_ply) if args.uniform_ply else _find_first_file(
        STAGE3A_DIR,
        [
            "init_pc_uniform_baseline.ply",
            "uniform_baseline_pc.ply",
            "uniform_init_pc.ply",
            "init_pc_uniform.ply",
            "lowpoly_city_uniform_init.ply",
            "lowpoly_city_init_uniform.ply",
        ],
        ["*uniform*.ply"],
    )
    sparse_ply = Path(args.sparse_ply) if args.sparse_ply else _find_first_file(
        STAGE3A_DIR,
        ["sparse_dca.ply", "stage2_sparse.ply"],
        ["*sparse*.ply"],
    )
    meta_npz = Path(args.meta_npz) if args.meta_npz else _find_first_file(
        STAGE3A_DIR,
        ["init_point_cloud_meta.npz", "adaptive_meta.npz"],
        ["*meta*.npz"],
    )

    stage2_metrics = Path(args.stage2_metrics) if args.stage2_metrics else _find_first_file(
        STAGE2_DIR,
        ["stage2_summary.json", "stage2_metrics.json", "stage2_sfm_summary.json", "sfm_summary.json", "dca_ba_metrics.json"],
        ["*summary*.json", "*metrics*.json"],
    )
    stage3a_metrics = Path(args.stage3a_metrics) if args.stage3a_metrics else _find_first_file(
        STAGE3A_DIR,
        ["stage3a_audit_report.json", "stage3a_summary.json", "stage3a_metrics.json", "init_pc_metrics.json", "init_pc_summary.json"],
        ["*audit_report*.json", "*summary*.json", "*metrics*.json"],
    )
    stage1_metrics = Path(args.stage1_metrics) if args.stage1_metrics else _find_first_file(
        STAGE1_DIR,
        ["v1_vs_v2_metrics.json", "stage1_summary.json"],
        ["*metrics*.json"],
    )

    if adaptive_ply is None or not adaptive_ply.exists():
        raise FileNotFoundError(f"Adaptive Init PC PLY not found in {STAGE3A_DIR}; pass --adaptive-ply")
    if uniform_ply is None or not uniform_ply.exists():
        raise FileNotFoundError(f"Uniform Baseline PLY not found in {STAGE3A_DIR}; pass --uniform-ply")

    return {
        "sparse_dir": sparse_dir,
        "adaptive_ply": adaptive_ply,
        "uniform_ply": uniform_ply,
        "sparse_ply": sparse_ply,
        "meta_npz": meta_npz,
        "stage2_metrics": stage2_metrics,
        "stage3a_metrics": stage3a_metrics,
        "stage1_metrics": stage1_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline WebGL 2.0 Stage 3a Init Point Cloud Viewer.")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic 500-pt + 6-cam HTML build and node --check.")
    parser.add_argument("--sparse-dir", type=str, default=None, help="COLMAP sparse/0 directory (.bin or .txt).")
    parser.add_argument("--adaptive-ply", type=str, default=None, help="Adaptive Init PC PLY path.")
    parser.add_argument("--uniform-ply", type=str, default=None, help="Uniform Baseline PC PLY path.")
    parser.add_argument("--sparse-ply", type=str, default=None, help="Optional sparse DCA-BA PLY override.")
    parser.add_argument("--meta-npz", type=str, default=None, help="Optional init_point_cloud_meta.npz path.")
    parser.add_argument("--stage2-metrics", type=str, default=None, help="Stage 2 metrics JSON path.")
    parser.add_argument("--stage3a-metrics", type=str, default=None, help="Stage 3a metrics JSON path.")
    parser.add_argument("--stage1-metrics", type=str, default=None, help="Stage 1 metrics JSON path.")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_HTML), help="Output HTML path.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    paths = _resolve_real_inputs(args)
    res = build_viewer_from_inputs(
        sparse_dir=paths["sparse_dir"],  # type: ignore[arg-type]
        adaptive_ply=paths["adaptive_ply"],  # type: ignore[arg-type]
        uniform_ply=paths["uniform_ply"],  # type: ignore[arg-type]
        output_html=Path(args.output),
        sparse_ply=paths["sparse_ply"],
        meta_npz_path=paths["meta_npz"],
        stage2_metrics_path=paths["stage2_metrics"],
        stage3a_metrics_path=paths["stage3a_metrics"],
        stage1_metrics_path=paths["stage1_metrics"],
    )
    print(f"[build] Wrote {res['output_html']} ({res['html_bytes']:,} bytes)")
    print(f"[build] Stats: {json.dumps(res['stats'])}")
    print(f"[build] QA: {', '.join(res['qa']['assertions'])}")


if __name__ == "__main__":
    main()
