"""Stage 2 (COLMAP + C++ DCA-BA) & Stage 3a (FastSAM-Adaptive Init PC) Auditor.

Self-contained quantitative and visual auditor for:
  1. Stage 2 SfM verification (56/56 registration, focal error, COLMAP vs DCA-BA
     rotation/reprojection improvements, and clean_colmap_scene hygiene).
  2. Stage 3a projection quality at eval_size=384x384 with depth-aware 2px splat
     dilation (alpha leak, foreground coverage across all/full/close-up views,
     color MAE, and projected PSNR) for both Adaptive Init PC and Uniform Baseline.
  3. Direct A/B proof of FastSAM priority densification via Z-buffer projection
     onto FastSAM priority_maps and 3D nearest-neighbor spacing (cKDTree).
  4. Two 300-DPI visual audit sheets:
       - audit_stage2_sfm_dca.png
       - audit_stage3a_init_pc_ab.png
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
import os
import re
import struct
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


# ---------------------------------------------------------------------------
# COLMAP binary model specification (self-contained)
# ---------------------------------------------------------------------------

CAMERA_MODELS: dict[int, tuple[str, int]] = {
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

DIVERSE_VIEW_INDICES: list[int] = [0, 8, 37, 42, 52, 55]

TIER_ANCHOR = 1
TIER_FASTSAM = 2
TIER_BASE = 0

TIER_COLORS_RGB = {
    TIER_FASTSAM: np.array([251, 191, 36], dtype=np.uint8),   # Gold
    TIER_ANCHOR: np.array([34, 211, 238], dtype=np.uint8),    # Cyan
    TIER_BASE: np.array([100, 116, 139], dtype=np.uint8),     # Slate
}


@dataclass
class ColmapCamera:
    camera_id: int
    model_name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    params: np.ndarray


@dataclass
class ColmapImage:
    image_id: int
    qvec: np.ndarray  # (4,) wxyz
    tvec: np.ndarray  # (3,)
    R: np.ndarray     # (3, 3) w2c rotation
    center: np.ndarray  # (3,) world camera center
    camera_id: int
    name: str
    view_index: int


@dataclass
class PointCloudData:
    xyz: np.ndarray       # (N, 3) float32
    rgb: np.ndarray       # (N, 3) uint8
    props: dict[str, np.ndarray]


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert COLMAP (qw, qx, qy, qz) quaternion to 3x3 rotation matrix."""
    qw, qx, qy, qz = [float(v) for v in qvec]
    return np.array(
        [
            [1.0 - 2.0 * qy * qy - 2.0 * qz * qz, 2.0 * qx * qy - 2.0 * qz * qw, 2.0 * qx * qz + 2.0 * qy * qw],
            [2.0 * qx * qy + 2.0 * qz * qw, 1.0 - 2.0 * qx * qx - 2.0 * qz * qz, 2.0 * qy * qz - 2.0 * qx * qw],
            [2.0 * qx * qz - 2.0 * qy * qw, 2.0 * qy * qz + 2.0 * qx * qw, 1.0 - 2.0 * qx * qx - 2.0 * qy * qy],
        ],
        dtype=np.float64,
    )


def rotmat2qvec(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to (qw, qx, qy, qz) quaternion."""
    R = np.asarray(R, dtype=np.float64)
    trace = np.trace(R)
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (R[2, 1] - R[1, 2]) * s
        qy = (R[0, 2] - R[2, 0]) * s
        qz = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    return q / max(1e-12, float(np.linalg.norm(q)))


def parse_view_index(name: str, fallback: int = -1) -> int:
    """Extract integer view index from filename like view_037_tierE_...png."""
    m = re.search(r"view_(\d+)", name)
    if m:
        return int(m.group(1))
    m2 = re.search(r"(\d+)", Path(name).stem)
    if m2:
        return int(m2.group(1))
    return fallback


def _extract_intrinsics(model_name: str, params: np.ndarray, width: int, height: int) -> tuple[float, float, float, float]:
    if model_name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        fx = fy = float(params[0])
        cx = float(params[1])
        cy = float(params[2])
    elif len(params) >= 4:
        fx = float(params[0])
        fy = float(params[1])
        cx = float(params[2])
        cy = float(params[3])
    else:
        fx = fy = float(params[0]) if len(params) > 0 else float(width)
        cx = width * 0.5
        cy = height * 0.5
    return fx, fy, cx, cy


def read_colmap_cameras_bin(path: Path) -> dict[int, ColmapCamera]:
    """Read COLMAP cameras.bin file."""
    cameras: dict[int, ColmapCamera] = {}
    with open(path, "rb") as f:
        num_cameras = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cameras):
            cam_id, model_id, width, height = struct.unpack("<IiQQ", f.read(24))
            model_name, num_params = CAMERA_MODELS[model_id]
            params = np.array(struct.unpack(f"<{num_params}d", f.read(8 * num_params)), dtype=np.float64)
            fx, fy, cx, cy = _extract_intrinsics(model_name, params, int(width), int(height))
            cameras[int(cam_id)] = ColmapCamera(
                camera_id=int(cam_id),
                model_name=model_name,
                width=int(width),
                height=int(height),
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                params=params,
            )
    return cameras


def read_colmap_images_bin(path: Path) -> dict[int, ColmapImage]:
    """Read COLMAP images.bin file."""
    images: dict[int, ColmapImage] = {}
    with open(path, "rb") as f:
        num_images = struct.unpack("<Q", f.read(8))[0]
        for idx in range(num_images):
            img_id = struct.unpack("<I", f.read(4))[0]
            qvec = np.array(struct.unpack("<4d", f.read(32)), dtype=np.float64)
            tvec = np.array(struct.unpack("<3d", f.read(24)), dtype=np.float64)
            cam_id = struct.unpack("<I", f.read(4))[0]
            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if not ch or ch == b"\x00":
                    break
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8", errors="replace")
            num_pts2d = struct.unpack("<Q", f.read(8))[0]
            # Skip 2D points (double x, double y, int64 point3D_id -> 24 bytes each)
            f.seek(int(num_pts2d) * 24, os.SEEK_CUR)
            R = qvec2rotmat(qvec)
            center = -R.T @ tvec
            images[int(img_id)] = ColmapImage(
                image_id=int(img_id),
                qvec=qvec,
                tvec=tvec,
                R=R,
                center=center,
                camera_id=int(cam_id),
                name=name,
                view_index=parse_view_index(name, fallback=idx),
            )
    return images


def read_colmap_points3d_bin(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read COLMAP points3D.bin returning (xyz, rgb, errors)."""
    with open(path, "rb") as f:
        num_pts = struct.unpack("<Q", f.read(8))[0]
        xyz = np.zeros((num_pts, 3), dtype=np.float32)
        rgb = np.zeros((num_pts, 3), dtype=np.uint8)
        errors = np.zeros((num_pts,), dtype=np.float32)
        for i in range(num_pts):
            _pt_id = struct.unpack("<Q", f.read(8))[0]
            xyz[i] = struct.unpack("<3d", f.read(24))
            rgb[i] = struct.unpack("<3B", f.read(3))
            errors[i] = struct.unpack("<d", f.read(8))[0]
            track_len = struct.unpack("<Q", f.read(8))[0]
            f.seek(int(track_len) * 8, os.SEEK_CUR)
    return xyz, rgb, errors


def read_colmap_sparse_model(sparse_dir: Path) -> tuple[dict[int, ColmapCamera], dict[int, ColmapImage], np.ndarray, np.ndarray]:
    """Load COLMAP sparse/0 binary (or text fallback) model."""
    cam_bin = sparse_dir / "cameras.bin"
    img_bin = sparse_dir / "images.bin"
    pts_bin = sparse_dir / "points3D.bin"
    if cam_bin.exists() and img_bin.exists() and pts_bin.exists():
        cams = read_colmap_cameras_bin(cam_bin)
        imgs = read_colmap_images_bin(img_bin)
        xyz, rgb, _ = read_colmap_points3d_bin(pts_bin)
        return cams, imgs, xyz, rgb

    # Text fallback
    cams: dict[int, ColmapCamera] = {}
    with open(sparse_dir / "cameras.txt", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            toks = line.split()
            cam_id = int(toks[0])
            model_name = toks[1]
            width, height = int(toks[2]), int(toks[3])
            params = np.array([float(x) for x in toks[4:]], dtype=np.float64)
            fx, fy, cx, cy = _extract_intrinsics(model_name, params, width, height)
            cams[cam_id] = ColmapCamera(cam_id, model_name, width, height, fx, fy, cx, cy, params)

    imgs: dict[int, ColmapImage] = {}
    with open(sparse_dir / "images.txt", "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
    for idx, line in enumerate(lines[::2]):
        toks = line.split()
        img_id = int(toks[0])
        qvec = np.array([float(x) for x in toks[1:5]], dtype=np.float64)
        tvec = np.array([float(x) for x in toks[5:8]], dtype=np.float64)
        cam_id = int(toks[8])
        name = " ".join(toks[9:])
        R = qvec2rotmat(qvec)
        center = -R.T @ tvec
        imgs[img_id] = ColmapImage(img_id, qvec, tvec, R, center, cam_id, name, parse_view_index(name, fallback=idx))

    xyz_list, rgb_list = [], []
    with open(sparse_dir / "points3D.txt", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            toks = line.split()
            xyz_list.append([float(toks[1]), float(toks[2]), float(toks[3])])
            rgb_list.append([int(toks[4]), int(toks[5]), int(toks[6])])
    xyz = np.array(xyz_list, dtype=np.float32) if xyz_list else np.zeros((0, 3), dtype=np.float32)
    rgb = np.array(rgb_list, dtype=np.uint8) if rgb_list else np.zeros((0, 3), dtype=np.uint8)
    return cams, imgs, xyz, rgb


# ---------------------------------------------------------------------------
# Self-contained PLY reader (ASCII & binary_little_endian)
# ---------------------------------------------------------------------------

_PLY_DTYPE_MAP: dict[str, str] = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def read_ply_point_cloud(path: Path) -> PointCloudData:
    """Read an ASCII or binary_little_endian PLY vertex cloud into numpy arrays."""
    header_lines: list[str] = []
    with open(path, "rb") as f:
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"Unexpected EOF reading PLY header: {path}")
            line = raw.decode("ascii", errors="replace").strip()
            header_lines.append(line)
            if line == "end_header":
                data_offset = f.tell()
                break

        fmt = "ascii"
        num_vertices = 0
        in_vertex = False
        vertex_props: list[tuple[str, str]] = []
        for line in header_lines:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    num_vertices = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    raise ValueError(f"List properties not supported on vertex element in {path}")
                vertex_props.append((parts[2], parts[1]))

        if fmt == "binary_little_endian":
            dtype = np.dtype([(name, "<" + _PLY_DTYPE_MAP[ptype]) for name, ptype in vertex_props])
            f.seek(data_offset)
            arr = np.fromfile(f, dtype=dtype, count=num_vertices)
            props = {name: arr[name] for name, _ in vertex_props}
        elif fmt == "ascii":
            f.seek(data_offset)
            text_data = np.loadtxt(f, max_rows=num_vertices, dtype=np.float64)
            if text_data.ndim == 1 and num_vertices == 1:
                text_data = text_data[None, :]
            props = {}
            for col_idx, (name, ptype) in enumerate(vertex_props):
                dt = np.dtype(_PLY_DTYPE_MAP[ptype])
                props[name] = text_data[:, col_idx].astype(dt)
        else:
            raise ValueError(f"Unsupported PLY format '{fmt}' in {path}")

    xyz = np.stack([props["x"], props["y"], props["z"]], axis=1).astype(np.float32)

    if all(k in props for k in ("red", "green", "blue")):
        rgb_raw = np.stack([props["red"], props["green"], props["blue"]], axis=1)
        if np.issubdtype(rgb_raw.dtype, np.floating) and float(np.max(rgb_raw)) <= 1.0 + 1e-5:
            rgb = np.clip(rgb_raw * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            rgb = np.clip(rgb_raw, 0, 255).astype(np.uint8)
    elif all(k in props for k in ("r", "g", "b")):
        rgb_raw = np.stack([props["r"], props["g"], props["b"]], axis=1)
        if np.issubdtype(rgb_raw.dtype, np.floating) and float(np.max(rgb_raw)) <= 1.0 + 1e-5:
            rgb = np.clip(rgb_raw * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            rgb = np.clip(rgb_raw, 0, 255).astype(np.uint8)
    elif all(k in props for k in ("f_dc_0", "f_dc_1", "f_dc_2")):
        C0 = 0.28209479177387814
        fdc = np.stack([props["f_dc_0"], props["f_dc_1"], props["f_dc_2"]], axis=1).astype(np.float32)
        rgb = np.clip((0.5 + C0 * fdc) * 255.0, 0.0, 255.0).astype(np.uint8)
    else:
        rgb = np.full((len(xyz), 3), 180, dtype=np.uint8)

    return PointCloudData(xyz=xyz, rgb=rgb, props=props)


# ---------------------------------------------------------------------------
# Geometry alignment & projection helpers
# ---------------------------------------------------------------------------

def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute Sim(3) transform dst ~ s * R @ src + t minimizing SSE."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    cov = (xd.T @ xs) / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = float(np.mean(np.sum(xs * xs, axis=1)))
    scale = float(np.sum(D * np.diag(S)) / max(1e-12, var_s))
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


def rotation_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    """Geodesic angle in degrees between two 3x3 rotation matrices."""
    dR = R1 @ R2.T
    cos_val = float(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))
    return float(math.degrees(math.acos(cos_val)))


def make_disk_offsets(radius: int = 2) -> list[tuple[int, int]]:
    """Offsets (dy, dx) inside a Euclidean disk of given pixel radius."""
    return [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1) if dy * dy + dx * dx <= radius * radius]


DISK_OFFSETS_R2 = make_disk_offsets(2)
DISK_KERNEL_R2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def render_point_cloud_view(
    xyz: np.ndarray,
    rgb: np.ndarray,
    cam: ColmapCamera,
    img: ColmapImage,
    eval_size: int = 384,
    splat_radius_px: int = 2,
    tier_ids: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Project 3D point cloud to eval_size x eval_size with exact Z-buffer and depth-aware splat dilation."""
    H = W = int(eval_size)
    sx = float(W) / float(cam.width)
    sy = float(H) / float(cam.height)
    fx = cam.fx * sx
    fy = cam.fy * sy
    cx = cam.cx * sx
    cy = cam.cy * sy

    pts_cam = xyz @ img.R.T + img.tvec[None, :]
    z = pts_cam[:, 2]
    in_front = z > 1e-5
    if not np.any(in_front):
        empty_rgb = np.zeros((H, W, 3), dtype=np.uint8)
        empty_mask = np.zeros((H, W), dtype=bool)
        empty_z = np.full((H, W), np.inf, dtype=np.float32)
        empty_idx = np.full((H, W), -1, dtype=np.int32)
        return {
            "rgb": empty_rgb,
            "mask": empty_mask,
            "zbuf": empty_z,
            "pt_idx": empty_idx,
            "tier_rgb": empty_rgb,
            "exact_zbuf": empty_z,
            "u_all": np.zeros((0,), dtype=np.int32),
            "v_all": np.zeros((0,), dtype=np.int32),
            "z_all": np.zeros((0,), dtype=np.float32),
            "idx_all": np.zeros((0,), dtype=np.int32),
        }

    idx_front = np.flatnonzero(in_front)
    z_f = z[idx_front]
    inv_z = 1.0 / z_f
    u_f = np.round(fx * pts_cam[idx_front, 0] * inv_z + cx).astype(np.int32)
    v_f = np.round(fy * pts_cam[idx_front, 1] * inv_z + cy).astype(np.int32)

    in_bounds = (u_f >= 0) & (u_f < W) & (v_f >= 0) & (v_f < H)
    u_v = u_f[in_bounds]
    v_v = v_f[in_bounds]
    z_v = z_f[in_bounds].astype(np.float32)
    idx_v = idx_front[in_bounds].astype(np.int32)

    # Exact 1px Z-buffer: paint farthest-to-nearest
    order = np.argsort(-z_v, kind="mergesort")
    u_o = u_v[order]
    v_o = v_v[order]
    z_o = z_v[order]
    idx_o = idx_v[order]

    exact_zbuf = np.full((H, W), np.inf, dtype=np.float32)
    exact_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    exact_idx = np.full((H, W), -1, dtype=np.int32)

    exact_zbuf[v_o, u_o] = z_o
    exact_rgb[v_o, u_o] = rgb[idx_o]
    exact_idx[v_o, u_o] = idx_o

    if splat_radius_px <= 0:
        best_z = exact_zbuf
        best_rgb = exact_rgb
        best_idx = exact_idx
    else:
        offsets = DISK_OFFSETS_R2 if splat_radius_px == 2 else make_disk_offsets(splat_radius_px)
        best_z = exact_zbuf.copy()
        best_rgb = exact_rgb.copy()
        best_idx = exact_idx.copy()
        for dy, dx in offsets:
            if dy == 0 and dx == 0:
                continue
            src_y0 = max(0, -dy)
            src_y1 = H - max(0, dy)
            dst_y0 = max(0, dy)
            dst_y1 = H - max(0, -dy)
            src_x0 = max(0, -dx)
            src_x1 = W - max(0, dx)
            dst_x0 = max(0, dx)
            dst_x1 = W - max(0, -dx)

            z_src = exact_zbuf[src_y0:src_y1, src_x0:src_x1]
            z_dst = best_z[dst_y0:dst_y1, dst_x0:dst_x1]
            better = z_src < z_dst
            if np.any(better):
                z_dst[better] = z_src[better]
                best_rgb[dst_y0:dst_y1, dst_x0:dst_x1][better] = exact_rgb[src_y0:src_y1, src_x0:src_x1][better]
                best_idx[dst_y0:dst_y1, dst_x0:dst_x1][better] = exact_idx[src_y0:src_y1, src_x0:src_x1][better]

    mask = np.isfinite(best_z)
    tier_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    if tier_ids is not None and np.any(mask):
        t_img = np.full((H, W), -1, dtype=np.int32)
        t_img[mask] = tier_ids[best_idx[mask]]
        for t_val, col in TIER_COLORS_RGB.items():
            sel = t_img == t_val
            if np.any(sel):
                tier_rgb[sel] = col

    return {
        "rgb": best_rgb,
        "mask": mask,
        "zbuf": best_z,
        "pt_idx": best_idx,
        "tier_rgb": tier_rgb,
        "exact_zbuf": exact_zbuf,
        "u_all": u_v,
        "v_all": v_v,
        "z_all": z_v,
        "idx_all": idx_v,
    }


# ---------------------------------------------------------------------------
# Flexible metadata / summary extractors
# ---------------------------------------------------------------------------

def _pick_first(d: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def load_stage2_metrics(
    stage2_dir: Path,
    cameras_meta_path: Path | None,
    sparse_cams: dict[int, ColmapCamera],
    sparse_imgs: dict[int, ColmapImage],
) -> dict[str, Any]:
    """Load and verify Stage 2 metrics from stage2_summary.json + clean_colmap_scene."""
    summary_path = stage2_dir / "stage2_summary.json"
    summary: dict[str, Any] = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

    clean_scene_dir = stage2_dir / "clean_colmap_scene"
    transforms_hits = sorted(
        str(p.relative_to(clean_scene_dir))
        for p in clean_scene_dir.rglob("transforms*.json")
    ) if clean_scene_dir.exists() else []
    clean_no_transforms = clean_scene_dir.exists() and len(transforms_hits) == 0

    registered = int(_pick_first(summary, ["registered_views", "registered", "num_registered"], len(sparse_imgs)))
    if len(sparse_imgs) != registered and len(sparse_imgs) > 0:
        registered = len(sparse_imgs)
    total_views = int(_pick_first(summary, ["expected_views", "total_views", "num_views"], 56))

    # Focal error from sparse/0 vs cameras_meta.json GT fl_x
    gt_fl_x = None
    gt_imgs_by_view: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if cameras_meta_path is not None and cameras_meta_path.exists():
        with open(cameras_meta_path, "r", encoding="utf-8") as f:
            cmeta = json.load(f)
        gt_fl_x = float(cmeta.get("fl_x", 0.0)) or None
        for fr in cmeta.get("frames", []):
            vidx = int(fr["view_index"])
            if "w2c_colmap_R" in fr and "w2c_colmap_t" in fr:
                R_gt = np.array(fr["w2c_colmap_R"], dtype=np.float64)
                t_gt = np.array(fr["w2c_colmap_t"], dtype=np.float64)
                C_gt = -R_gt.T @ t_gt
                gt_imgs_by_view[vidx] = (R_gt, C_gt)

    focal_errs = []
    if gt_fl_x and gt_fl_x > 0:
        for cam in sparse_cams.values():
            focal_errs.append(abs(cam.fx - gt_fl_x) / gt_fl_x * 100.0)
    computed_focal_err_pct = float(np.mean(focal_errs)) if focal_errs else None

    colmap_block = _pick_first(summary, ["before_dca_ba", "colmap", "before_dca", "before"], {})
    dca_block = _pick_first(summary, ["after_dca_ba", "dca_ba", "after_dca", "after"], {})
    if not isinstance(colmap_block, dict):
        colmap_block = {}
    if not isinstance(dca_block, dict):
        dca_block = {}

    focal_error_pct = float(
        _pick_first(
            summary,
            ["focal_error_pct", "dca_focal_error_pct", "after_focal_error_pct"],
            _pick_first(dca_block, ["focal_error_pct"], computed_focal_err_pct if computed_focal_err_pct is not None else 0.0),
        )
    )
    focal_error_before_pct = float(
        _pick_first(
            summary,
            ["colmap_focal_error_pct", "before_focal_error_pct", "focal_error_before_pct"],
            _pick_first(colmap_block, ["focal_error_pct"], focal_error_pct),
        )
    )

    rot_mean_deg = float(
        _pick_first(
            summary,
            ["rot_mean_deg", "colmap_vs_dca_rot_mean_deg", "dca_rot_mean_deg"],
            _pick_first(dca_block, ["rot_mean_deg"], 0.0),
        )
    )
    rot_before_deg = float(
        _pick_first(
            summary,
            ["colmap_rot_mean_deg", "before_rot_mean_deg", "rot_before_deg"],
            _pick_first(colmap_block, ["rot_mean_deg"], rot_mean_deg),
        )
    )

    reproj_train_before = float(
        _pick_first(
            summary,
            ["reproj_train_before_px", "colmap_reproj_train_px", "reproj_mean_px_before"],
            _pick_first(colmap_block, ["reproj_train_mean_px", "reproj_train_px", "reproj_mean_px"], 0.0),
        )
    )
    reproj_train_after = float(
        _pick_first(
            summary,
            ["reproj_train_after_px", "dca_reproj_train_px", "reproj_mean_px_after", "reproj_mean_px"],
            _pick_first(dca_block, ["reproj_train_mean_px", "reproj_train_px", "reproj_mean_px"], 0.0),
        )
    )
    reproj_test_before = float(
        _pick_first(
            summary,
            ["reproj_test_before_px", "colmap_reproj_test_px"],
            _pick_first(colmap_block, ["reproj_test_mean_px", "reproj_test_px", "reproj_heldout_px"], reproj_train_before),
        )
    )
    reproj_test_after = float(
        _pick_first(
            summary,
            ["reproj_test_after_px", "dca_reproj_test_px"],
            _pick_first(dca_block, ["reproj_test_mean_px", "reproj_test_px", "reproj_heldout_px"], reproj_train_after),
        )
    )

    # Try discovering an unrefined COLMAP sparse model in stage2_sfm for direct COLMAP vs DCA-BA diff
    pre_dca_imgs: dict[int, ColmapImage] | None = None
    for pattern in ("images.bin", "images.txt"):
        for cand in sorted(stage2_dir.rglob(pattern)):
            if "clean_colmap_scene" in cand.parts:
                continue
            try:
                _, pre_dca_imgs, _, _ = read_colmap_sparse_model(cand.parent)
                break
            except Exception:
                pass
        if pre_dca_imgs is not None:
            break

    # Build per-view rotation & camera center residual profile across view_000..055
    post_by_view = {im.view_index: im for im in sparse_imgs.values()}
    per_view_rot_deg = np.zeros((total_views,), dtype=np.float64)
    per_view_center_res = np.zeros((total_views,), dtype=np.float64)
    profile_source = "summary_json"

    colmap_vs_dca_rot_mean_deg = None
    if pre_dca_imgs is not None and len(pre_dca_imgs) == len(post_by_view) and len(post_by_view) >= 3:
        pre_by_view = {im.view_index: im for im in pre_dca_imgs.values()}
        common_views = sorted(set(pre_by_view.keys()) & set(post_by_view.keys()))
        if len(common_views) >= 3:
            c_pre = np.array([pre_by_view[v].center for v in common_views], dtype=np.float64)
            c_post = np.array([post_by_view[v].center for v in common_views], dtype=np.float64)
            s_cd, R_cd, _ = umeyama_sim3(c_pre, c_post)
            diffs_cd = [rotation_angle_deg(pre_by_view[v].R @ R_cd.T, post_by_view[v].R) for v in common_views]
            colmap_vs_dca_rot_mean_deg = float(np.mean(diffs_cd))

    pv_list = _pick_first(summary, ["per_view_errors", "per_view", "per_view_residuals", "views"], None)
    if isinstance(pv_list, list) and len(pv_list) >= total_views:
        for idx, item in enumerate(pv_list[:total_views]):
            vname = str(item.get("name", ""))
            vidx = parse_view_index(vname, fallback=int(_pick_first(item, ["view_index", "view_idx"], idx)))
            if 0 <= vidx < total_views:
                per_view_rot_deg[vidx] = float(_pick_first(item, ["rot_deg_after", "rot_deg", "rot_diff_deg", "rot_err_deg"], 0.0))
                per_view_center_res[vidx] = float(_pick_first(item, ["center_err_rel_pct_after", "center_residual", "center_err", "trans_diff", "center_diff_pct"], 0.0))
    elif pre_dca_imgs is not None and len(pre_dca_imgs) == len(post_by_view) and len(post_by_view) >= 3:
        profile_source = "colmap_vs_dca_sim3"
        pre_by_view = {im.view_index: im for im in pre_dca_imgs.values()}
        common_views = sorted(set(pre_by_view.keys()) & set(post_by_view.keys()))
        c_pre = np.array([pre_by_view[v].center for v in common_views], dtype=np.float64)
        c_post = np.array([post_by_view[v].center for v in common_views], dtype=np.float64)
        s, R_align, t_align = umeyama_sim3(c_pre, c_post)
        scene_rad = max(1e-6, float(np.median(np.linalg.norm(c_post - c_post.mean(axis=0), axis=1))))
        for v in common_views:
            if 0 <= v < total_views:
                R_pre_aligned = pre_by_view[v].R @ R_align.T
                per_view_rot_deg[v] = rotation_angle_deg(R_pre_aligned, post_by_view[v].R)
                c_aligned = s * (R_align @ pre_by_view[v].center) + t_align
                per_view_center_res[v] = float(np.linalg.norm(c_aligned - post_by_view[v].center) / scene_rad * 100.0)
        if rot_mean_deg == 0.0:
            rot_mean_deg = float(np.mean(per_view_rot_deg))
    elif len(gt_imgs_by_view) >= 3 and len(post_by_view) >= 3:
        profile_source = "gt_vs_dca_sim3"
        common_views = sorted(set(gt_imgs_by_view.keys()) & set(post_by_view.keys()))
        c_post = np.array([post_by_view[v].center for v in common_views], dtype=np.float64)
        c_gt = np.array([gt_imgs_by_view[v][1] for v in common_views], dtype=np.float64)
        s, R_align, t_align = umeyama_sim3(c_post, c_gt)
        scene_rad = max(1e-6, float(np.median(np.linalg.norm(c_gt - c_gt.mean(axis=0), axis=1))))
        for v in common_views:
            if 0 <= v < total_views:
                R_post_aligned = post_by_view[v].R @ R_align.T
                per_view_rot_deg[v] = rotation_angle_deg(R_post_aligned, gt_imgs_by_view[v][0])
                c_aligned = s * (R_align @ post_by_view[v].center) + t_align
                per_view_center_res[v] = float(np.linalg.norm(c_aligned - gt_imgs_by_view[v][1]) / scene_rad * 100.0)
        if rot_mean_deg == 0.0:
            rot_mean_deg = float(np.mean(per_view_rot_deg))

    return {
        "registered": registered,
        "total_views": total_views,
        "registered_str": f"{registered}/{total_views}",
        "focal_error_pct": round(focal_error_pct, 4),
        "focal_error_before_pct": round(focal_error_before_pct, 4),
        "computed_focal_error_pct": round(computed_focal_err_pct, 4) if computed_focal_err_pct is not None else None,
        "rot_mean_deg": round(rot_mean_deg, 4),
        "rot_before_deg": round(rot_before_deg, 4),
        "colmap_vs_dca_rot_mean_deg": round(colmap_vs_dca_rot_mean_deg, 4) if colmap_vs_dca_rot_mean_deg is not None else None,
        "reproj_train_before_px": round(reproj_train_before, 4),
        "reproj_train_after_px": round(reproj_train_after, 4),
        "reproj_test_before_px": round(reproj_test_before, 4),
        "reproj_test_after_px": round(reproj_test_after, 4),
        "reproj_mean_px": {
            "train_before": round(reproj_train_before, 4),
            "train_after": round(reproj_train_after, 4),
            "test_before": round(reproj_test_before, 4),
            "test_after": round(reproj_test_after, 4),
        },
        "clean_scene_no_transforms_json": bool(clean_no_transforms),
        "transforms_json_found": transforms_hits,
        "profile_source": profile_source,
        "per_view_rot_deg": [round(float(x), 5) for x in per_view_rot_deg],
        "per_view_center_res_pct": [round(float(x), 5) for x in per_view_center_res],
    }


def load_tier_ids(
    adaptive_cloud: PointCloudData,
    meta_npz_path: Path,
    dca_sparse_xyz: np.ndarray,
    view_cams: list[tuple[int, ColmapCamera, ColmapImage]],
    priority_paths: dict[int, Path],
    eval_size: int = 384,
) -> np.ndarray:
    """Resolve per-point tier IDs (Anchor / FastSAM Detail / Base) from meta.npz or geometry."""
    n_pts = len(adaptive_cloud.xyz)
    tiers = np.full((n_pts,), TIER_BASE, dtype=np.int32)

    if meta_npz_path.exists():
        npz = np.load(meta_npz_path, allow_pickle=True)
        keys = set(npz.files)

        # Case 0: Stage 3a standard schema (source_flag: 1=DCA-BA Anchor, 0=MVS; priority_tier: 2=HIGH, 1=MID, 0=BASE)
        if "source_flag" in keys and "priority_tier" in keys and len(npz["source_flag"]) == n_pts and len(npz["priority_tier"]) == n_pts:
            src_flag = np.asarray(npz["source_flag"], dtype=np.int32)
            prio_tier = np.asarray(npz["priority_tier"], dtype=np.int32)
            tiers[(src_flag == 0) & (prio_tier == 2)] = TIER_FASTSAM
            tiers[src_flag == 1] = TIER_ANCHOR
            return tiers

        # Case 1: explicit boolean masks
        anchor_mask = None
        fastsam_mask = None
        for k in ("is_anchor", "is_dca_anchor", "anchor_mask", "is_sparse"):
            if k in keys and len(npz[k]) == n_pts:
                anchor_mask = np.asarray(npz[k], dtype=bool)
                break
        for k in ("is_fastsam", "is_small_detail", "is_high_priority", "fastsam_mask", "detail_mask"):
            if k in keys and len(npz[k]) == n_pts:
                fastsam_mask = np.asarray(npz[k], dtype=bool)
                break
        if anchor_mask is not None or fastsam_mask is not None:
            if fastsam_mask is not None:
                tiers[fastsam_mask] = TIER_FASTSAM
            if anchor_mask is not None:
                tiers[anchor_mask] = TIER_ANCHOR
            return tiers

        # Case 2: categorical tier / source array
        for k in ("tier", "tiers", "point_tier", "source", "sources", "labels", "priority_tier"):
            if k in keys and len(npz[k]) == n_pts:
                arr = npz[k]
                if arr.dtype.kind in ("U", "S", "O"):
                    s_arr = np.char.lower(arr.astype(str))
                    is_anc = np.char.find(s_arr, "anchor") >= 0
                    is_dca = np.char.find(s_arr, "dca") >= 0
                    is_fs = (np.char.find(s_arr, "fastsam") >= 0) | (np.char.find(s_arr, "small") >= 0) | (np.char.find(s_arr, "detail") >= 0) | (np.char.find(s_arr, "high") >= 0)
                    tiers[is_fs] = TIER_FASTSAM
                    tiers[is_anc | is_dca] = TIER_ANCHOR
                    return tiers
                else:
                    vals = arr.astype(np.int32)
                    if np.any(vals == 2):
                        tiers[vals == 2] = TIER_FASTSAM
                        if k != "priority_tier":
                            tiers[vals == 1] = TIER_ANCHOR
                        return tiers

    # Fallback: identify DCA-BA anchors by KDTree match and FastSAM detail via priority maps
    if len(dca_sparse_xyz) > 0:
        tree_dca = cKDTree(dca_sparse_xyz)
        dists, _ = tree_dca.query(adaptive_cloud.xyz, k=1, workers=-1)
        span = float(np.linalg.norm(adaptive_cloud.xyz.max(axis=0) - adaptive_cloud.xyz.min(axis=0)))
        tiers[dists < max(1e-5, span * 1e-4)] = TIER_ANCHOR

    high_pri_hits = np.zeros((n_pts,), dtype=bool)
    for vidx, cam, im in view_cams:
        ppath = priority_paths.get(vidx)
        if ppath is None or not ppath.exists():
            continue
        pm = np.array(Image.open(ppath).convert("L").resize((eval_size, eval_size), Image.Resampling.NEAREST))
        proj = render_point_cloud_view(adaptive_cloud.xyz, adaptive_cloud.rgb, cam, im, eval_size=eval_size, splat_radius_px=0)
        u, v, z, idx = proj["u_all"], proj["v_all"], proj["z_all"], proj["idx_all"]
        if len(idx) == 0:
            continue
        vis = z <= proj["exact_zbuf"][v, u] * 1.02
        hp = pm[v, u] >= 220
        high_pri_hits[idx[vis & hp]] = True

    tiers[high_pri_hits & (tiers != TIER_ANCHOR)] = TIER_FASTSAM
    return tiers


# ---------------------------------------------------------------------------
# Core evaluation routines
# ---------------------------------------------------------------------------

def evaluate_cloud_and_priority(
    cloud: PointCloudData,
    view_items: list[dict[str, Any]],
    eval_size: int = 384,
    tier_ids: np.ndarray | None = None,
    sample_views_to_keep: set[int] | None = None,
) -> tuple[dict[str, Any], dict[int, dict[str, np.ndarray]]]:
    """Evaluate projection quality and priority-map hits across all 56 views."""
    leak_num = 0
    leak_den = 0

    cov_num_all = cov_den_all = 0
    cov_num_full = cov_den_full = 0
    cov_num_close = cov_den_close = 0

    abs_err_sum = 0.0
    sq_err_sum = 0.0
    color_px_count = 0

    n_pts = len(cloud.xyz)
    vis_hits = np.zeros((n_pts,), dtype=np.int32)
    high_pri_hits = np.zeros((n_pts,), dtype=np.int32)
    base_hits = np.zeros((n_pts,), dtype=np.int32)
    saved_renders: dict[int, dict[str, np.ndarray]] = {}

    for item in view_items:
        vidx: int = item["view_index"]
        is_full: bool = item["is_full"]
        cam: ColmapCamera = item["cam"]
        im: ColmapImage = item["im"]
        gt_rgb: np.ndarray = item["gt_rgb"]
        fg_mask: np.ndarray = item["fg_mask"]
        fg_dilated: np.ndarray = item["fg_dilated"]
        pmap: np.ndarray = item["pmap"]

        res = render_point_cloud_view(
            cloud.xyz,
            cloud.rgb,
            cam,
            im,
            eval_size=eval_size,
            splat_radius_px=2,
            tier_ids=tier_ids,
        )

        rmask = res["mask"]
        r_count = int(np.count_nonzero(rmask))
        leak_den += r_count
        leak_num += int(np.count_nonzero(rmask & (~fg_dilated)))

        fg_count = int(np.count_nonzero(fg_mask))
        cov_count = int(np.count_nonzero(fg_mask & rmask))
        cov_den_all += fg_count
        cov_num_all += cov_count
        if is_full:
            cov_den_full += fg_count
            cov_num_full += cov_count
        else:
            cov_den_close += fg_count
            cov_num_close += cov_count

        eval_mask = fg_mask & rmask
        n_eval = int(np.count_nonzero(eval_mask))
        view_psnr = 0.0
        if n_eval > 0:
            diff = res["rgb"][eval_mask].astype(np.float64) - gt_rgb[eval_mask].astype(np.float64)
            abs_err_sum += float(np.sum(np.abs(diff)))
            mse_v = float(np.mean((diff / 255.0) ** 2))
            sq_err_sum += float(np.sum((diff / 255.0) ** 2))
            color_px_count += n_eval * 3
            view_psnr = 10.0 * math.log10(1.0 / max(mse_v, 1e-12))

        # Front-surface visibility check onto FastSAM priority_map using 2px Z-buffer
        # to prevent occluded background points from leaking through 1px gaps.
        u, v, z, idx = res["u_all"], res["v_all"], res["z_all"], res["idx_all"]
        if len(idx) > 0:
            z_surface = res["zbuf"][v, u]
            vis = np.isfinite(z_surface) & (z <= z_surface * 1.02)
            idx_vis = idx[vis]
            pvals = pmap[v[vis], u[vis]]
            in_fg = fg_mask[v[vis], u[vis]]
            np.add.at(vis_hits, idx_vis, 1)
            np.add.at(high_pri_hits, idx_vis[pvals >= 220], 1)
            np.add.at(base_hits, idx_vis[in_fg & (pvals < 140)], 1)

        if sample_views_to_keep and vidx in sample_views_to_keep:
            view_cov = 100.0 * cov_count / max(1, fg_count)
            saved_renders[vidx] = {
                "rgb": res["rgb"],
                "mask": rmask,
                "tier_rgb": res["tier_rgb"],
                "cov_pct": np.array([view_cov], dtype=np.float32),
                "psnr_db": np.array([view_psnr], dtype=np.float32),
            }

    alpha_leak_pct = 100.0 * leak_num / max(1, leak_den)
    cov_all_pct = 100.0 * cov_num_all / max(1, cov_den_all)
    cov_full_pct = 100.0 * cov_num_full / max(1, cov_den_full)
    cov_close_pct = 100.0 * cov_num_close / max(1, cov_den_close)
    color_mae_255 = abs_err_sum / max(1, color_px_count)
    mse_01 = sq_err_sum / max(1, color_px_count)
    projected_psnr_db = 10.0 * math.log10(1.0 / max(mse_01, 1e-12))

    # Majority-voted 3D point membership across visible views eliminates grazing contamination
    visible = vis_hits > 0
    high_pri_pt_mask = visible & (high_pri_hits * 2 >= vis_hits) & (high_pri_hits >= 1)
    base_only_mask = visible & (~high_pri_pt_mask) & (base_hits * 2 >= vis_hits) & (base_hits >= 1)

    metrics = {
        "num_points": int(len(cloud.xyz)),
        "alpha_leak_pct": round(alpha_leak_pct, 4),
        "fg_coverage_all_56_pct": round(cov_all_pct, 3),
        "fg_coverage_full_36_pct": round(cov_full_pct, 3),
        "fg_coverage_closeup_20_pct": round(cov_close_pct, 3),
        "color_mae_255": round(color_mae_255, 3),
        "projected_psnr_db": round(projected_psnr_db, 3),
        "high_priority_pts": int(np.count_nonzero(high_pri_pt_mask)),
        "base_region_pts": int(np.count_nonzero(base_only_mask)),
        "_high_pri_mask": high_pri_pt_mask,
        "_base_only_mask": base_only_mask,
    }
    return metrics, saved_renders


def compute_3d_nn_spacing(cloud_xyz: np.ndarray, high_mask: np.ndarray, base_mask: np.ndarray) -> dict[str, float]:
    """Compute median 3D nearest-neighbor spacing in high-priority vs base regions via cKDTree."""
    if len(cloud_xyz) < 4:
        return {"nn_p50_high_pri": 0.0, "nn_p50_base": 0.0, "spacing_ratio_base_over_high": 1.0}

    tree = cKDTree(cloud_xyz.astype(np.float64))

    def _median_nn(mask: np.ndarray) -> float:
        pts = cloud_xyz[mask]
        if len(pts) < 2:
            return 0.0
        # Subsample symmetrically if huge to keep CPU audit snappy while statistically exact
        if len(pts) > 80000:
            step = max(1, len(pts) // 80000)
            pts = pts[::step]
        dists, _ = tree.query(pts.astype(np.float64), k=2, workers=-1)
        return float(np.median(dists[:, 1]))

    nn_high = _median_nn(high_mask)
    nn_base = _median_nn(base_mask)
    ratio = nn_base / max(1e-12, nn_high) if nn_high > 0 else 1.0
    return {
        "nn_p50_high_pri": round(nn_high, 6),
        "nn_p50_base": round(nn_base, 6),
        "spacing_ratio_base_over_high": round(ratio, 4),
    }


# ---------------------------------------------------------------------------
# Visual Audit Sheets (300 DPI)
# ---------------------------------------------------------------------------

def render_stage2_audit_sheet(
    out_png: Path,
    stage2_metrics: dict[str, Any],
    sparse_imgs: dict[int, ColmapImage],
    sparse_xyz: np.ndarray,
    sparse_rgb: np.ndarray,
    is_full_map: dict[int, bool],
) -> None:
    """Render 300-DPI audit_stage2_sfm_dca.png (Panels A, B, C)."""
    fig = plt.figure(figsize=(18.5, 6.4), dpi=300, facecolor="#ffffff")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.15], wspace=0.28, left=0.04, right=0.97, top=0.84, bottom=0.12)

    # Panel A: 3D Camera Rig + DCA-BA Sparse Cloud
    ax_a = fig.add_subplot(gs[0, 0], projection="3d")
    if len(sparse_xyz) > 0:
        max_pts = 10000
        step = max(1, len(sparse_xyz) // max_pts)
        pts_s = sparse_xyz[::step]
        rgb_s = sparse_rgb[::step].astype(np.float32) / 255.0
        # Filter extreme outliers for clean framing
        med = np.median(pts_s, axis=0)
        dist = np.linalg.norm(pts_s - med, axis=1)
        keep = dist <= np.percentile(dist, 98.5) * 1.3
        ax_a.scatter(pts_s[keep, 0], pts_s[keep, 1], pts_s[keep, 2], c=rgb_s[keep], s=1.4, alpha=0.55, depthshade=False)

    full_centers = np.array([im.center for im in sparse_imgs.values() if is_full_map.get(im.view_index, im.view_index < 36)])
    close_centers = np.array([im.center for im in sparse_imgs.values() if not is_full_map.get(im.view_index, im.view_index < 36)])

    if len(full_centers) > 0:
        ax_a.scatter(full_centers[:, 0], full_centers[:, 1], full_centers[:, 2], c="#0f766e", s=34, edgecolors="#ffffff", linewidths=0.5, label=f"Full Views ({len(full_centers)})", depthshade=False)
    if len(close_centers) > 0:
        ax_a.scatter(close_centers[:, 0], close_centers[:, 1], close_centers[:, 2], c="#d97706", s=40, marker="^", edgecolors="#ffffff", linewidths=0.5, label=f"Close-up Views ({len(close_centers)})", depthshade=False)

    # Draw subtle viewing-direction rays
    all_c = np.vstack([c for c in (full_centers, close_centers) if len(c) > 0])
    if len(all_c) > 0:
        ray_len = float(np.median(np.linalg.norm(all_c - all_c.mean(axis=0), axis=1))) * 0.14
        for im in sparse_imgs.values():
            fwd = im.R[2, :]  # COLMAP +Z forward in world coords
            col = "#14b8a6" if is_full_map.get(im.view_index, im.view_index < 36) else "#f59e0b"
            p0 = im.center
            p1 = p0 + fwd * ray_len
            ax_a.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color=col, alpha=0.45, linewidth=0.7)

        # Equal-aspect bounding box
        mn = all_c.min(axis=0)
        mx = all_c.max(axis=0)
        mid = 0.5 * (mn + mx)
        half = 0.55 * float(np.max(mx - mn))
        ax_a.set_xlim(mid[0] - half, mid[0] + half)
        ax_a.set_ylim(mid[1] - half, mid[1] + half)
        ax_a.set_zlim(mid[2] - half, mid[2] + half)

    ax_a.set_title(f"A. Reconstructed {len(sparse_imgs)} Cameras + DCA-BA Sparse PC ({len(sparse_xyz):,} pts)", fontsize=10.5, fontweight="bold", pad=10)
    ax_a.set_xlabel("X", fontsize=8)
    ax_a.set_ylabel("Y", fontsize=8)
    ax_a.set_zlabel("Z", fontsize=8)
    ax_a.tick_params(labelsize=7)
    ax_a.legend(loc="upper left", fontsize=8, frameon=True, framealpha=0.9)

    # Panel B: Before vs After C++ DCA-BA Bar Comparison
    ax_b = fig.add_subplot(gs[0, 1])
    labels = ["Focal Err\n(%)", "Mean Rot\n(deg)", "Train Reproj\n(px)", "Test Reproj\n(px)"]
    before_vals = [
        stage2_metrics["focal_error_before_pct"],
        stage2_metrics["rot_before_deg"],
        stage2_metrics["reproj_train_before_px"],
        stage2_metrics["reproj_test_before_px"],
    ]
    after_vals = [
        stage2_metrics["focal_error_pct"],
        stage2_metrics["rot_mean_deg"],
        stage2_metrics["reproj_train_after_px"],
        stage2_metrics["reproj_test_after_px"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax_b.bar(x - w / 2, before_vals, width=w, color="#e11d48", alpha=0.85, label="Before (COLMAP)")
    b2 = ax_b.bar(x + w / 2, after_vals, width=w, color="#0d9488", alpha=0.92, label="After (C++ DCA-BA)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_b.text(bar.get_x() + bar.get_width() / 2.0, h + max(0.02, 0.02 * max(before_vals + after_vals + [0.1])), f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels, fontsize=8.5)
    ax_b.set_ylim(0.0, max(0.2, max(before_vals + after_vals) * 1.25))
    ax_b.grid(axis="y", linestyle="--", alpha=0.35)
    ax_b.set_title("B. Before vs After C++ DCA-BA Metrics", fontsize=10.5, fontweight="bold", pad=10)
    ax_b.legend(loc="upper right", fontsize=8, frameon=True)

    # Panel C: Per-view Rotation & Camera Center Residual Profile
    ax_c = fig.add_subplot(gs[0, 2])
    n_views = stage2_metrics["total_views"]
    v_idx = np.arange(n_views)
    rot_prof = np.array(stage2_metrics["per_view_rot_deg"], dtype=np.float64)
    ctr_prof = np.array(stage2_metrics["per_view_center_res_pct"], dtype=np.float64)

    ax_c.axvspan(-0.5, 35.5, color="#ccfbf1", alpha=0.45, label="Full Views (0..35)")
    ax_c.axvspan(35.5, n_views - 0.5, color="#fef3c7", alpha=0.55, label="Close-ups (36..55)")
    l1 = ax_c.plot(v_idx, rot_prof, color="#0f766e", linewidth=1.6, marker="o", markersize=2.8, label="Rotation Residual (deg)")
    ax_c.set_xlabel("View Index (view_000 .. view_055)", fontsize=8.5)
    ax_c.set_ylabel("Rotation Residual (deg)", color="#0f766e", fontsize=8.5, fontweight="bold")
    ax_c.tick_params(axis="y", labelcolor="#0f766e", labelsize=8)
    ax_c.tick_params(axis="x", labelsize=8)
    ax_c.grid(True, linestyle="--", alpha=0.35)

    ax_c2 = ax_c.twinx()
    l2 = ax_c2.plot(v_idx, ctr_prof, color="#d97706", linewidth=1.5, linestyle="--", marker="s", markersize=2.5, label="Center Residual (% rad)")
    ax_c2.set_ylabel("Camera Center Residual (% rad)", color="#b45309", fontsize=8.5, fontweight="bold")
    ax_c2.tick_params(axis="y", labelcolor="#b45309", labelsize=8)

    lines = l1 + l2
    labs = [ln.get_label() for ln in lines]
    ax_c.legend(lines, labs, loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)
    ax_c.set_title(f"C. Per-View Residual Profile ({stage2_metrics['profile_source']})", fontsize=10.5, fontweight="bold", pad=10)

    clean_tag = "PASS" if stage2_metrics["clean_scene_no_transforms_json"] else "FAIL"
    fig.suptitle(
        f"Stage 2 SfM + C++ DCA-BA Quantitative Audit  |  Registered: {stage2_metrics['registered_str']}  |  "
        f"Focal Err: {stage2_metrics['focal_error_pct']:.3f}%  |  Rot Mean: {stage2_metrics['rot_mean_deg']:.3f} deg  |  "
        f"Clean Scene (No transforms.json): {clean_tag}",
        fontsize=12,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def _composite_dark(rgb: np.ndarray, mask: np.ndarray, bg_val: tuple[int, int, int] = (17, 24, 39)) -> np.ndarray:
    canvas = np.empty_like(rgb, dtype=np.uint8)
    canvas[:, :, 0] = bg_val[0]
    canvas[:, :, 1] = bg_val[1]
    canvas[:, :, 2] = bg_val[2]
    canvas[mask] = rgb[mask]
    return canvas


def render_stage3a_ab_sheet(
    out_png: Path,
    view_items_by_idx: dict[int, dict[str, Any]],
    uniform_renders: dict[int, dict[str, np.ndarray]],
    adaptive_renders: dict[int, dict[str, np.ndarray]],
    ab_summary: dict[str, Any],
    view_indices: list[int] | None = None,
) -> None:
    """Render 300-DPI audit_stage3a_init_pc_ab.png (6 diverse views x 4 columns)."""
    if view_indices is None:
        view_indices = [v for v in DIVERSE_VIEW_INDICES if v in view_items_by_idx]
    if not view_indices:
        view_indices = sorted(view_items_by_idx.keys())[:6]

    n_rows = len(view_indices)
    fig, axes = plt.subplots(n_rows, 4, figsize=(15.5, 3.35 * n_rows + 1.3), dpi=300, facecolor="#0f172a")
    if n_rows == 1:
        axes = axes[None, :]

    col_titles = [
        "[1] Ground Truth RGBA",
        "[2] Uniform Baseline Projected (Same N)",
        "[3] FastSAM-Adaptive Init PC Projected",
        "[4] Priority Tier Map",
    ]

    for row_i, vidx in enumerate(view_indices):
        item = view_items_by_idx[vidx]
        uni = uniform_renders[vidx]
        adp = adaptive_renders[vidx]

        gt_vis = _composite_dark(item["gt_rgb"], item["fg_mask"], (17, 24, 39))
        uni_vis = _composite_dark(uni["rgb"], uni["mask"], (17, 24, 39))
        adp_vis = _composite_dark(adp["rgb"], adp["mask"], (17, 24, 39))
        tier_vis = _composite_dark(adp["tier_rgb"], adp["mask"], (15, 23, 42))

        panels = [gt_vis, uni_vis, adp_vis, tier_vis]
        for col_j, img_arr in enumerate(panels):
            ax = axes[row_i, col_j]
            ax.imshow(img_arr)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")
                sp.set_linewidth(0.8)
            if row_i == 0:
                ax.set_title(col_titles[col_j], fontsize=10.5, fontweight="bold", color="#f8fafc", pad=8)

        tag = "Full" if item["is_full"] else "Close-up"
        axes[row_i, 0].set_ylabel(f"view_{vidx:03d}\n({tag})", fontsize=9.5, fontweight="bold", color="#e2e8f0", rotation=90, labelpad=8)

        axes[row_i, 1].text(
            0.03, 0.96,
            f"Cov: {float(uni['cov_pct'][0]):.1f}%  |  PSNR: {float(uni['psnr_db'][0]):.2f} dB",
            transform=axes[row_i, 1].transAxes, va="top", ha="left", fontsize=7.5, color="#f8fafc",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0f172a", edgecolor="#475569", alpha=0.82),
        )
        axes[row_i, 2].text(
            0.03, 0.96,
            f"Cov: {float(adp['cov_pct'][0]):.1f}%  |  PSNR: {float(adp['psnr_db'][0]):.2f} dB",
            transform=axes[row_i, 2].transAxes, va="top", ha="left", fontsize=7.5, color="#fef08a",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0f172a", edgecolor="#eab308", alpha=0.85),
        )

    legend_handles = [
        Patch(facecolor="#fbbf24", edgecolor="#ffffff", label="Gold = FastSAM Small Detail"),
        Patch(facecolor="#22d3ee", edgecolor="#ffffff", label="Cyan = DCA-BA Anchor"),
        Patch(facecolor="#64748b", edgecolor="#ffffff", label="Slate = Base"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=3, frameon=True, facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc", fontsize=9)

    adp_m = ab_summary["adaptive"]
    uni_m = ab_summary["uniform"]
    ab_p = ab_summary["fastsam_ab_proof"]
    fig.suptitle(
        f"Stage 3a Init Point Cloud A/B Audit (N={adp_m['num_points']:,} pts, eval=384x384 + 2px splat)\n"
        f"FG Cov: {adp_m['fg_coverage_all_56_pct']:.2f}% vs {uni_m['fg_coverage_all_56_pct']:.2f}%  |  "
        f"Alpha Leak: {adp_m['alpha_leak_pct']:.3f}%  |  "
        f"Small-Obj Gain: {ab_p['small_object_density_gain_ratio']:.2f}x  |  "
        f"NN p50 (High-Pri vs Base): {ab_p['nn_p50_high_pri']:.4f} vs {ab_p['nn_p50_base']:.4f}",
        fontsize=11.5, fontweight="bold", color="#f8fafc", y=0.985,
    )
    plt.subplots_adjust(left=0.055, right=0.985, top=0.89, bottom=0.02, wspace=0.04, hspace=0.06)
    fig.savefig(out_png, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# End-to-end Audit Runner
# ---------------------------------------------------------------------------

def run_audit(
    stage2_dir: Path,
    stage3a_dir: Path,
    capture_dir: Path,
    priority_dir: Path,
    eval_size: int = 384,
) -> dict[str, Any]:
    """Run complete Stage 2 & Stage 3a quantitative + visual audit."""
    t0 = time.perf_counter()

    sparse_dir = stage2_dir / "clean_colmap_scene" / "sparse" / "0"
    if not sparse_dir.exists():
        raise FileNotFoundError(f"Missing COLMAP sparse model dir: {sparse_dir}")

    sparse_cams, sparse_imgs, sparse_xyz, sparse_rgb = read_colmap_sparse_model(sparse_dir)
    cameras_meta_path = capture_dir / "cameras_meta.json"

    is_full_map: dict[int, bool] = {}
    if cameras_meta_path.exists():
        with open(cameras_meta_path, "r", encoding="utf-8") as f:
            cmeta = json.load(f)
        for fr in cmeta.get("frames", []):
            is_full_map[int(fr["view_index"])] = bool(fr.get("is_full_view", int(fr["view_index"]) < 36))

    stage2_metrics = load_stage2_metrics(stage2_dir, cameras_meta_path, sparse_cams, sparse_imgs)

    # Load Adaptive & Uniform point clouds
    adaptive_ply = stage3a_dir / "init_point_cloud.ply"
    uniform_ply = stage3a_dir / "init_pc_uniform_baseline.ply"
    meta_npz_path = stage3a_dir / "init_point_cloud_meta.npz"
    stage3a_summary_path = stage3a_dir / "stage3a_summary.json"

    adaptive_cloud = read_ply_point_cloud(adaptive_ply)
    uniform_cloud = read_ply_point_cloud(uniform_ply)
    stage3a_summary: dict[str, Any] = {}
    if stage3a_summary_path.exists():
        with open(stage3a_summary_path, "r", encoding="utf-8") as f:
            stage3a_summary = json.load(f)

    # Map GT RGBA images & priority maps by view index
    img_dir = capture_dir / "images"
    gt_paths: dict[int, Path] = {}
    for p in sorted(img_dir.glob("*.png")):
        vidx = parse_view_index(p.name)
        if vidx >= 0:
            gt_paths[vidx] = p

    priority_paths: dict[int, Path] = {}
    for p in sorted(priority_dir.glob("*.png")):
        vidx = parse_view_index(p.name)
        if vidx >= 0:
            priority_paths[vidx] = p

    imgs_by_view = sorted(sparse_imgs.values(), key=lambda im: im.view_index)
    view_items: list[dict[str, Any]] = []
    view_cams_for_tier: list[tuple[int, ColmapCamera, ColmapImage]] = []

    for im in imgs_by_view:
        vidx = im.view_index
        cam = sparse_cams[im.camera_id]
        gt_p = gt_paths.get(vidx)
        pm_p = priority_paths.get(vidx)
        if gt_p is None or pm_p is None:
            raise FileNotFoundError(f"Missing GT image or priority map for view_{vidx:03d}")

        rgba = np.array(Image.open(gt_p).convert("RGBA").resize((eval_size, eval_size), Image.Resampling.BILINEAR))
        gt_rgb = rgba[:, :, :3]
        fg_mask = rgba[:, :, 3] > 16
        fg_dilated = cv2.dilate(fg_mask.astype(np.uint8), DISK_KERNEL_R2) > 0
        pmap = np.array(Image.open(pm_p).convert("L").resize((eval_size, eval_size), Image.Resampling.NEAREST))

        is_full = is_full_map.get(vidx, vidx < 36)
        view_items.append(
            {
                "view_index": vidx,
                "is_full": is_full,
                "cam": cam,
                "im": im,
                "gt_rgb": gt_rgb,
                "fg_mask": fg_mask,
                "fg_dilated": fg_dilated,
                "pmap": pmap,
            }
        )
        view_cams_for_tier.append((vidx, cam, im))

    tier_ids = load_tier_ids(adaptive_cloud, meta_npz_path, sparse_xyz, view_cams_for_tier, priority_paths, eval_size=eval_size)
    reg_vset = {it["view_index"] for it in view_items}
    sample_set = set(DIVERSE_VIEW_INDICES) if all(v in reg_vset for v in DIVERSE_VIEW_INDICES) else {it["view_index"] for it in view_items[:6]}

    adp_raw, adp_renders = evaluate_cloud_and_priority(adaptive_cloud, view_items, eval_size=eval_size, tier_ids=tier_ids, sample_views_to_keep=sample_set)
    uni_raw, uni_renders = evaluate_cloud_and_priority(uniform_cloud, view_items, eval_size=eval_size, tier_ids=None, sample_views_to_keep=sample_set)

    adp_nn = compute_3d_nn_spacing(adaptive_cloud.xyz, adp_raw.pop("_high_pri_mask"), adp_raw.pop("_base_only_mask"))
    uni_nn = compute_3d_nn_spacing(uniform_cloud.xyz, uni_raw.pop("_high_pri_mask"), uni_raw.pop("_base_only_mask"))

    hp_adp = adp_raw["high_priority_pts"]
    hp_uni = uni_raw["high_priority_pts"]
    gain_ratio = float(hp_adp) / float(max(1, hp_uni))

    fastsam_ab_proof = {
        "high_priority_pts_adaptive": hp_adp,
        "high_priority_pts_uniform": hp_uni,
        "small_object_density_gain_ratio": round(gain_ratio, 4),
        "nn_p50_high_pri": adp_nn["nn_p50_high_pri"],
        "nn_p50_base": adp_nn["nn_p50_base"],
        "nn_spacing_ratio_base_over_high": adp_nn["spacing_ratio_base_over_high"],
        "uniform_nn_p50_high_pri": uni_nn["nn_p50_high_pri"],
        "uniform_nn_p50_base": uni_nn["nn_p50_base"],
    }

    # Checks & verdict
    n_adp = adp_raw["num_points"]
    n_uni = uni_raw["num_points"]
    budget_diff_pct = abs(n_adp - n_uni) / max(1, n_uni) * 100.0

    min_req_views = int(np.ceil(0.85 * max(1, stage2_metrics["total_views"])))
    checks = {
        "stage2_registered_ge_85_pct": stage2_metrics["registered"] >= min_req_views and len(view_items) == stage2_metrics["registered"],
        "stage2_focal_error_lt_1_5_pct": stage2_metrics["focal_error_pct"] < 1.5,
        "stage2_rot_mean_lt_0_2_deg": stage2_metrics["rot_mean_deg"] < 0.2,
        "stage2_clean_scene_no_transforms_json": stage2_metrics["clean_scene_no_transforms_json"],
        "stage3a_equal_budget_N": budget_diff_pct <= 1.0,
        "stage3a_adaptive_alpha_leak_lt_1_pct": adp_raw["alpha_leak_pct"] < 1.0,
        "stage3a_adaptive_fg_cov_all_ge_80_pct": adp_raw["fg_coverage_all_56_pct"] >= 80.0,
        "stage3a_small_object_density_gain_gt_1_2x": gain_ratio > 1.2,
        "stage3a_nn_p50_high_pri_lt_base": adp_nn["nn_p50_high_pri"] < adp_nn["nn_p50_base"] if adp_nn["nn_p50_base"] > 0 else False,
    }
    warnings: list[str] = []
    if stage2_metrics["focal_error_pct"] >= 1.1:
        warnings.append(f"Stage 2 focal_error_pct={stage2_metrics['focal_error_pct']:.3f}% exceeds 1.1% target.")
    if uni_raw["alpha_leak_pct"] >= 1.0:
        warnings.append(f"Uniform baseline alpha_leak_pct={uni_raw['alpha_leak_pct']:.3f}% >= 1.0%.")
    if adp_raw["fg_coverage_all_56_pct"] < uni_raw["fg_coverage_all_56_pct"] - 1.0:
        warnings.append("Adaptive overall FG coverage is >1% lower than Uniform baseline.")

    passed = bool(all(checks.values()))

    stage2_png = stage3a_dir / "audit_stage2_sfm_dca.png"
    stage3a_png = stage3a_dir / "audit_stage3a_init_pc_ab.png"

    view_items_by_idx = {it["view_index"]: it for it in view_items}
    render_stage2_audit_sheet(stage2_png, stage2_metrics, sparse_imgs, sparse_xyz, sparse_rgb, is_full_map)

    report = {
        "passed": passed,
        "eval_size": eval_size,
        "splat_radius_px": 2,
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "stage2_verification": stage2_metrics,
        "adaptive": adp_raw,
        "uniform": uni_raw,
        "fastsam_ab_proof": fastsam_ab_proof,
        "stage3a_summary_ref": stage3a_summary,
        "checks": checks,
        "warnings": warnings,
        "outputs": {
            "stage2_audit_png": str(stage2_png),
            "stage3a_ab_png": str(stage3a_png),
        },
    }

    render_stage3a_ab_sheet(stage3a_png, view_items_by_idx, uni_renders, adp_renders, report)

    report_path = stage3a_dir / "stage3a_audit_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


# ---------------------------------------------------------------------------
# Synthetic Self-Test (CPU-only, isolated inside TemporaryDirectory)
# ---------------------------------------------------------------------------

def _write_colmap_cameras_bin(path: Path, cameras: list[ColmapCamera]) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(cameras)))
        for cam in cameras:
            f.write(struct.pack("<IiQQ", cam.camera_id, 1, cam.width, cam.height))  # PINHOLE = 1
            f.write(struct.pack("<4d", cam.fx, cam.fy, cam.cx, cam.cy))


def _write_colmap_images_bin(path: Path, images: list[ColmapImage]) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(images)))
        for im in images:
            f.write(struct.pack("<I", im.image_id))
            f.write(struct.pack("<4d", *im.qvec))
            f.write(struct.pack("<3d", *im.tvec))
            f.write(struct.pack("<I", im.camera_id))
            f.write(im.name.encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", 0))


def _write_colmap_points3d_bin(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(xyz)))
        for i in range(len(xyz)):
            f.write(struct.pack("<Q", i + 1))
            f.write(struct.pack("<3d", float(xyz[i, 0]), float(xyz[i, 1]), float(xyz[i, 2])))
            f.write(struct.pack("<3B", int(rgb[i, 0]), int(rgb[i, 1]), int(rgb[i, 2])))
            f.write(struct.pack("<d", 0.35))
            f.write(struct.pack("<Q", 0))


def _write_binary_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(xyz)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    arr = np.empty((len(xyz),), dtype=dt)
    arr["x"] = xyz[:, 0]
    arr["y"] = xyz[:, 1]
    arr["z"] = xyz[:, 2]
    arr["red"] = rgb[:, 0]
    arr["green"] = rgb[:, 1]
    arr["blue"] = rgb[:, 2]
    with open(path, "wb") as f:
        f.write(header)
        arr.tofile(f)


def _look_at_w2c(eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return COLMAP w2c (R, t) looking from eye toward target with world +Z up."""
    fwd = target - eye
    fwd = fwd / max(1e-12, float(np.linalg.norm(fwd)))
    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_ref)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right = right / float(np.linalg.norm(right))
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    t = -R @ eye
    return R, t


def _sample_cube_surface(rng: np.random.Generator, n: int, half: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    pts = rng.uniform(-half, half, size=(n, 3)).astype(np.float32)
    face = rng.integers(0, 6, size=n)
    axis = face // 2
    sign = np.where((face % 2) == 0, -half, half).astype(np.float32)
    pts[np.arange(n), axis] = sign
    rgb = np.tile(np.array([115, 130, 150], dtype=np.uint8), (n, 1))
    return pts, rgb


def _sample_sphere_surface(rng: np.random.Generator, n: int, center: np.ndarray, radius: float, color: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    dirs = rng.normal(size=(n, 3)).astype(np.float32)
    dirs /= np.maximum(1e-8, np.linalg.norm(dirs, axis=1, keepdims=True))
    pts = center[None, :].astype(np.float32) + dirs * float(radius)
    rgb = np.tile(np.array(color, dtype=np.uint8), (n, 1))
    return pts, rgb


def run_self_test() -> None:
    """Synthesize fake 56-view cube+spheres scene, run full audit + PNG export, verify PASS."""
    print("[SELF-TEST] Synthesizing 56-view scene in temp directory...")
    rng = np.random.default_rng(42)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        stage2_dir = root / "stage2_sfm"
        sparse_dir = stage2_dir / "clean_colmap_scene" / "sparse" / "0"
        stage3a_dir = root / "stage3a_init_pc"
        capture_dir = root / "capture_1536"
        img_dir = capture_dir / "images"
        prio_dir = root / "priority_maps"
        for d in (sparse_dir, stage3a_dir, img_dir, prio_dir):
            d.mkdir(parents=True, exist_ok=True)

        W = H = 384
        fx = fy = 460.0
        cx = cy = 192.0
        cam = ColmapCamera(1, "PINHOLE", W, H, fx, fy, cx, cy, np.array([fx, fy, cx, cy]))
        _write_colmap_cameras_bin(sparse_dir / "cameras.bin", [cam])

        # Dense ground-truth surface for synthetic GT RGBA + priority maps
        gt_cube_xyz, gt_cube_rgb = _sample_cube_surface(rng, 22000, half=1.0)
        sphere_specs = [
            (np.array([0.0, 0.0, 1.25], dtype=np.float32), 0.25, (245, 180, 45)),
            (np.array([1.25, 0.0, 0.2], dtype=np.float32), 0.22, (235, 95, 70)),
            (np.array([-1.25, 0.3, 0.2], dtype=np.float32), 0.22, (70, 200, 180)),
            (np.array([0.2, -1.25, 0.2], dtype=np.float32), 0.22, (165, 130, 245)),
        ]
        gt_sph_xyz_list, gt_sph_rgb_list = [], []
        for c, r, col in sphere_specs:
            sx, sr = _sample_sphere_surface(rng, 4500, c, r, col)
            gt_sph_xyz_list.append(sx)
            gt_sph_rgb_list.append(sr)
        gt_sph_xyz = np.vstack(gt_sph_xyz_list)
        gt_sph_rgb = np.vstack(gt_sph_rgb_list)

        gt_all_xyz = np.vstack([gt_cube_xyz, gt_sph_xyz])
        gt_all_rgb = np.vstack([gt_cube_rgb, gt_sph_rgb])
        gt_is_small = np.concatenate([np.zeros(len(gt_cube_xyz), dtype=bool), np.ones(len(gt_sph_xyz), dtype=bool)])

        # 56 cameras: 36 full + 20 close-ups
        images: list[ColmapImage] = []
        frames_meta: list[dict[str, Any]] = []
        per_view_res: list[dict[str, Any]] = []

        for v in range(56):
            is_full = v < 36
            az = (v % 36) * (2.0 * math.pi / 36.0) if is_full else (v - 36) * (2.0 * math.pi / 20.0)
            elev = math.radians(24.0 if v < 18 else 42.0) if is_full else math.radians(28.0)
            rad = 4.6 if is_full else 3.2
            target = np.array([0.0, 0.0, 0.15], dtype=np.float64) if is_full else np.array([0.0, 0.0, 0.55], dtype=np.float64)
            eye = target + rad * np.array([math.cos(elev) * math.cos(az), math.cos(elev) * math.sin(az), math.sin(elev)])
            R, t = _look_at_w2c(eye, target)
            q = rotmat2qvec(R)
            fname = f"view_{v:03d}_{'tierA_mid_full' if is_full else 'tierE_closeup'}.png"
            im = ColmapImage(v + 1, q, t, R, eye, 1, fname, v)
            images.append(im)
            frames_meta.append({"view_index": v, "file": fname, "is_full_view": is_full, "w2c_colmap_R": R.tolist(), "w2c_colmap_t": t.tolist()})
            per_view_res.append({"view_index": v, "rot_deg": float(0.12 + 0.04 * math.sin(v)), "center_residual": float(0.08 + 0.03 * math.cos(v))})

            # Render synthetic GT RGBA & priority map
            proj = render_point_cloud_view(gt_all_xyz, gt_all_rgb, cam, im, eval_size=W, splat_radius_px=2)
            rgba = np.zeros((H, W, 4), dtype=np.uint8)
            rgba[:, :, :3] = proj["rgb"]
            rgba[proj["mask"], 3] = 255
            Image.fromarray(rgba, mode="RGBA").save(img_dir / fname)

            pmap = np.zeros((H, W), dtype=np.uint8)
            pmap[proj["mask"]] = 100
            small_mask = np.zeros((H, W), dtype=bool)
            idx_m = proj["pt_idx"][proj["mask"]]
            small_mask[proj["mask"]] = gt_is_small[idx_m]
            pmap[small_mask] = 255
            Image.fromarray(pmap, mode="L").save(prio_dir / f"view_{v:03d}.png")

        _write_colmap_images_bin(sparse_dir / "images.bin", images)
        # Sparse DCA-BA anchor cloud (1200 pts)
        anc_idx = rng.choice(len(gt_all_xyz), size=1200, replace=False)
        _write_colmap_points3d_bin(sparse_dir / "points3D.bin", gt_all_xyz[anc_idx], gt_all_rgb[anc_idx])

        with open(capture_dir / "cameras_meta.json", "w", encoding="utf-8") as f:
            json.dump({"fl_x": fx, "fl_y": fy, "frames": frames_meta}, f)

        with open(stage2_dir / "stage2_summary.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "registered": 56,
                    "total_views": 56,
                    "focal_error_before_pct": 1.85,
                    "focal_error_pct": 0.42,
                    "rot_before_deg": 0.65,
                    "rot_mean_deg": 0.12,
                    "reproj_train_before_px": 0.92,
                    "reproj_train_after_px": 0.41,
                    "reproj_test_before_px": 1.18,
                    "reproj_test_after_px": 0.49,
                    "per_view": per_view_res,
                },
                f,
            )

        # Build Adaptive (dense on spheres, balanced on cube) vs Uniform (proportional to area) at exact budget N=40000
        N_budget = 40000
        # Adaptive: 1200 anchors + 24800 cube base + 14000 small-sphere detail
        adp_cube_xyz, adp_cube_rgb = _sample_cube_surface(rng, 24800, half=1.0)
        adp_sph_xyz_l, adp_sph_rgb_l = [], []
        for c, r, col in sphere_specs:
            sx, sr = _sample_sphere_surface(rng, 3500, c, r, col)
            adp_sph_xyz_l.append(sx)
            adp_sph_rgb_l.append(sr)
        adp_xyz = np.vstack([gt_all_xyz[anc_idx], adp_cube_xyz, np.vstack(adp_sph_xyz_l)])
        adp_rgb = np.vstack([gt_all_rgb[anc_idx], adp_cube_rgb, np.vstack(adp_sph_rgb_l)])
        adp_tiers = np.concatenate(
            [
                np.full(len(anc_idx), TIER_ANCHOR, dtype=np.int32),
                np.full(len(adp_cube_xyz), TIER_BASE, dtype=np.int32),
                np.full(14000, TIER_FASTSAM, dtype=np.int32),
            ]
        )
        _write_binary_ply(stage3a_dir / "init_point_cloud.ply", adp_xyz, adp_rgb)
        np.savez_compressed(stage3a_dir / "init_point_cloud_meta.npz", tier=adp_tiers)

        # Uniform baseline: same N=40000, mostly on cube (36000 cube + 4000 spheres)
        uni_cube_xyz, uni_cube_rgb = _sample_cube_surface(rng, 36000, half=1.0)
        uni_sph_xyz_l, uni_sph_rgb_l = [], []
        for c, r, col in sphere_specs:
            sx, sr = _sample_sphere_surface(rng, 1000, c, r, col)
            uni_sph_xyz_l.append(sx)
            uni_sph_rgb_l.append(sr)
        uni_xyz = np.vstack([uni_cube_xyz, np.vstack(uni_sph_xyz_l)])
        uni_rgb = np.vstack([uni_cube_rgb, np.vstack(uni_sph_rgb_l)])
        assert len(adp_xyz) == len(uni_xyz) == N_budget
        _write_binary_ply(stage3a_dir / "init_pc_uniform_baseline.ply", uni_xyz, uni_rgb)

        with open(stage3a_dir / "stage3a_summary.json", "w", encoding="utf-8") as f:
            json.dump({"num_points": N_budget}, f)

        report = run_audit(stage2_dir, stage3a_dir, capture_dir, prio_dir, eval_size=384)

        assert report["passed"] is True, f"Self-test failed checks: {report['checks']}"
        assert report["fastsam_ab_proof"]["small_object_density_gain_ratio"] > 1.2
        assert report["fastsam_ab_proof"]["nn_p50_high_pri"] < report["fastsam_ab_proof"]["nn_p50_base"]
        assert report["adaptive"]["alpha_leak_pct"] < 1.0
        assert report["adaptive"]["fg_coverage_all_56_pct"] >= 80.0
        for p_key in ("stage2_audit_png", "stage3a_ab_png"):
            p = Path(report["outputs"][p_key])
            assert p.exists() and p.stat().st_size > 10000, f"Missing/empty PNG: {p}"
        assert (stage3a_dir / "stage3a_audit_report.json").exists()

        print(
            f"[SELF-TEST] PASS  "
            f"(N={N_budget}, cov={report['adaptive']['fg_coverage_all_56_pct']:.1f}%, "
            f"leak={report['adaptive']['alpha_leak_pct']:.3f}%, "
            f"gain={report['fastsam_ab_proof']['small_object_density_gain_ratio']:.2f}x, "
            f"nn_hp={report['fastsam_ab_proof']['nn_p50_high_pri']:.4f} < nn_base={report['fastsam_ab_proof']['nn_p50_base']:.4f})"
        )


def main() -> None:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Audit Stage 2 SfM + DCA-BA and Stage 3a Adaptive Init Point Cloud.")
    parser.add_argument("--self-test", action="store_true", help="Run CPU-only synthetic self-test in temp dir.")
    parser.add_argument("--pipeline-root", type=Path, default=default_root)
    parser.add_argument("--stage2-dir", type=Path, default=None)
    parser.add_argument("--stage3a-dir", type=Path, default=None)
    parser.add_argument("--capture-dir", type=Path, default=None)
    parser.add_argument("--priority-dir", type=Path, default=None)
    parser.add_argument("--eval-size", type=int, default=384)
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    root = args.pipeline_root
    stage2_dir = args.stage2_dir or (root / "stage2_sfm")
    stage3a_dir = args.stage3a_dir or (root / "stage3a_init_pc")
    capture_dir = args.capture_dir or (root / "capture_1536")
    priority_dir = args.priority_dir or (root / "stage1_detect_v2_fastsam" / "priority_maps")

    report = run_audit(stage2_dir, stage3a_dir, capture_dir, priority_dir, eval_size=args.eval_size)
    verdict = "PASS" if report["passed"] else "FAIL"
    print(f"[AUDIT] Verdict: {verdict}")
    print(f"[AUDIT] Stage 2: reg={report['stage2_verification']['registered_str']}, focal_err={report['stage2_verification']['focal_error_pct']:.3f}%, rot_mean={report['stage2_verification']['rot_mean_deg']:.3f} deg")
    print(f"[AUDIT] Adaptive: cov={report['adaptive']['fg_coverage_all_56_pct']:.2f}%, leak={report['adaptive']['alpha_leak_pct']:.3f}%, psnr={report['adaptive']['projected_psnr_db']:.2f} dB")
    print(f"[AUDIT] Uniform : cov={report['uniform']['fg_coverage_all_56_pct']:.2f}%, leak={report['uniform']['alpha_leak_pct']:.3f}%, psnr={report['uniform']['projected_psnr_db']:.2f} dB")
    print(f"[AUDIT] FastSAM A/B: gain={report['fastsam_ab_proof']['small_object_density_gain_ratio']:.2f}x, nn_hp={report['fastsam_ab_proof']['nn_p50_high_pri']:.5f} vs nn_base={report['fastsam_ab_proof']['nn_p50_base']:.5f}")
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
