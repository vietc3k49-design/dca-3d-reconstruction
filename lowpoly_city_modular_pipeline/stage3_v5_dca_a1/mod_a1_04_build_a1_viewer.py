#!/usr/bin/env python3
"""mod_a1_04_build_a1_viewer.py

Offline WebGL 2.0 (`#version 300 es`) 3D Gaussian Splatting Viewers for
Lowpoly City Stage 3 Track A1 (`Brush 800x800 Seed` -> `V5_DCA SH2` Refinement).

Builds TWO 100% self-contained, zero-CDN offline HTML viewers:
  1. `lowpoly_city_a1_before_vs_after_viewer.html`
       - Interactive 50/50 split-screen comparison (`gl.SCISSOR_TEST`):
         Left = Brush 800x800 Seed, Right = Brush 800 + V5_DCA SH2.
       - Split range slider (`0.0..1.0`, default `0.50`) + draggable vertical curtain.
       - Compact collapsible HUD (`width <= 290px`) with real metrics from
         `stage3_a1_audit_report.json`, `v5_dca_train_log.json`, and `stage2_summary.json`
         (ZERO `--` placeholders).
       - `flex-wrap: nowrap` top preset bar (`Isometric`, `Top-Down`, `Street Close-up`,
         `Parking Macro`), Dark Studio / Light Slate background toggle, live FPS counter,
         and `window.__SPLAT_VIEWER__` QA API.
  2. `lowpoly_city_a1_v5_dca_50cams_viewer.html`
       - Standalone `Brush 800 + V5_DCA SH2` viewer with toggleable 50 COLMAP + DCA-BA
         camera frustums (30 Full views in Teal, 20 Close-up views in Amber) transformed
         by the exact same `(R_align, center_world, norm_scale)` `+Y`-up alignment.
       - Same 4 presets, Dark/Light background toggle, compact collapsible HUD, live FPS
         counter, and `window.__SPLAT_VIEWER__` QA API.

Strict WebGL 2.0 `#version 300 es` compliance:
  - Both `precision highp float;` and `precision highp int;` in every shader.
  - ZERO `bitfieldExtract`.
  - Adaptive FP16 covariance packing (`cov_scale = min(1048576.0, max(1.0, 32000.0 / max_abs_cov))`)
    uploaded into `RGBA16F` (`HALF_FLOAT`) textures and divided by `u_cov_scale` in the vertex shader.
  - World-space SH1 + SH2 evaluation via `u_align_inv` (`R_align.T` column-major) in the vertex shader.
  - Automated HTML/shader invariants and `node --check` validation on every generated `<script>`.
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
import time
from pathlib import Path
from typing import Any

import numpy as np

STAGE3_A1_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = STAGE3_A1_DIR.parent
STAGE2_DIR = PIPELINE_DIR / "stage2_sfm"

DEFAULT_SEED_PLY = STAGE3_A1_DIR / "city_brush800_seed_pruned.ply"
DEFAULT_REFINED_PLY = STAGE3_A1_DIR / "city_v5_dca_a1_refined.ply"
DEFAULT_AUDIT_JSON = STAGE3_A1_DIR / "stage3_a1_audit_report.json"
DEFAULT_TRAIN_LOG = STAGE3_A1_DIR / "v5_dca_train_log.json"
DEFAULT_STAGE2_SUMMARY = STAGE2_DIR / "stage2_summary.json"

OUT_SPLIT_HTML = STAGE3_A1_DIR / "lowpoly_city_a1_before_vs_after_viewer.html"
OUT_50CAM_HTML = STAGE3_A1_DIR / "lowpoly_city_a1_v5_dca_50cams_viewer.html"

C0 = 0.28209479177387814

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
    """Convert unit quaternion `(qw, qx, qy, qz)` to a 3x3 world-to-camera rotation matrix."""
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


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Vectorized conversion of `(N, 4)` `wxyz` quaternions to `(N, 3, 3)` rotation matrices."""
    if len(q) == 0:
        return np.zeros((0, 3, 3), dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    norms = np.maximum(np.linalg.norm(q64, axis=1, keepdims=True), 1e-12)
    q64 = q64 / norms
    w, x, y, z = q64[:, 0], q64[:, 1], q64[:, 2], q64[:, 3]
    R = np.empty((len(q64), 3, 3), dtype=np.float64)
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


def _extract_focal_from_params(model_name: str, params: list[float], width: int, height: int) -> tuple[float, float]:
    """Extract `(fx, fy)` in pixels from COLMAP camera parameters."""
    m = model_name.upper()
    if m in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "FOV", "THIN_PRISM_FISHEYE"):
        if len(params) >= 2:
            return float(params[0]), float(params[1])
    if params:
        f = float(params[0])
        return f, f
    fallback = 1.2 * max(width, height, 1)
    return fallback, fallback


def _read_c_string(buf: bytes, offset: int) -> tuple[str, int]:
    """Read a null-terminated UTF-8 string from a COLMAP binary buffer."""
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


def resolve_sparse_dir(sparse_override: Path | None = None) -> Path:
    """Resolve Stage 2 COLMAP sparse directory (`clean_colmap_scene/sparse/0` or `sparse_txt/0`)."""
    candidates: list[Path] = []
    if sparse_override is not None:
        candidates.extend(
            [
                sparse_override,
                sparse_override / "clean_colmap_scene" / "sparse" / "0",
                sparse_override / "sparse" / "0",
                sparse_override / "sparse_txt" / "0",
            ]
        )
    candidates.extend(
        [
            STAGE2_DIR / "clean_colmap_scene" / "sparse" / "0",
            STAGE2_DIR / "sparse_txt" / "0",
            STAGE2_DIR / "sparse" / "0",
        ]
    )
    for cand in candidates:
        if cand.exists() and (
            ((cand / "cameras.bin").exists() and (cand / "images.bin").exists())
            or ((cand / "cameras.txt").exists() and (cand / "images.txt").exists())
        ):
            return cand
    raise FileNotFoundError(f"Could not find COLMAP sparse cameras/images in {candidates[0]}")


def parse_colmap_sparse(sparse_dir: Path) -> dict[str, Any]:
    """Load COLMAP sparse cameras and registered image poses from `.bin` or `.txt` files."""
    resolved = resolve_sparse_dir(sparse_dir)
    if (resolved / "cameras.bin").exists() and (resolved / "images.bin").exists():
        cameras = _parse_cameras_bin(resolved / "cameras.bin")
        images = _parse_images_bin(resolved / "images.bin", cameras)
        fmt = "bin"
    elif (resolved / "cameras.txt").exists() and (resolved / "images.txt").exists():
        cameras = _parse_cameras_txt(resolved / "cameras.txt")
        images = _parse_images_txt(resolved / "images.txt", cameras)
        fmt = "txt"
    else:
        raise FileNotFoundError(f"Neither COLMAP .bin nor .txt files found in {resolved}")

    return {"format": fmt, "sparse_dir": str(resolved), "cameras": cameras, "images": images}


def load_3dgs_ply(path: Path) -> tuple[np.ndarray, list[str]]:
    """Read an ASCII or binary 3DGS PLY respecting exact header property order."""
    if not path.exists():
        raise FileNotFoundError(f"3DGS PLY file not found: {path}")

    with path.open("rb") as f:
        fmt = ""
        vertex_count = 0
        current_element = ""
        vertex_props: list[tuple[str, str]] = []
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"Invalid PLY header (missing end_header): {path}")
            line = raw.decode("ascii", errors="replace").strip()
            if line == "end_header":
                break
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
                if ptype not in _PLY_TYPE_MAP:
                    raise ValueError(f"Unsupported PLY property type '{ptype}' in {path}")
                vertex_props.append((tokens[2], ptype))

        prop_names = [nm for nm, _ in vertex_props]
        if vertex_count == 0:
            dt_empty = np.dtype([(nm, "<f4") for nm in prop_names]) if prop_names else np.dtype([("x", "<f4")])
            return np.zeros((0,), dtype=dt_empty), prop_names

        if fmt in ("binary_little_endian", "binary_big_endian"):
            endian = "<" if fmt == "binary_little_endian" else ">"
            dt = np.dtype([(nm, endian + _PLY_TYPE_MAP[pt][0]) for nm, pt in vertex_props])
            arr = np.fromfile(f, dtype=dt, count=vertex_count)
            if len(arr) != vertex_count:
                raise ValueError(f"Truncated PLY body in {path}: expected {vertex_count}, got {len(arr)}")
            return arr, prop_names

        if fmt == "ascii":
            text_lines = f.read().decode("ascii", errors="replace").splitlines()
            rows: list[list[float]] = []
            for ln in text_lines:
                s = ln.strip()
                if not s:
                    continue
                rows.append([float(v) for v in s.split()[: len(vertex_props)]])
                if len(rows) >= vertex_count:
                    break
            mat = np.asarray(rows, dtype=np.float32)
            dt = np.dtype([(nm, "<f4") for nm in prop_names])
            arr = np.empty((len(mat),), dtype=dt)
            for idx, nm in enumerate(prop_names):
                arr[nm] = mat[:, idx]
            return arr, prop_names

        raise ValueError(f"Unsupported PLY format '{fmt}' in {path}")


def _rotation_matrix_from_a_to_b(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return a proper 3x3 rotation matrix (`det = +1`) rotating unit vector `a` onto `b`."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    va /= max(float(np.linalg.norm(va)), 1e-12)
    vb /= max(float(np.linalg.norm(vb)), 1e-12)
    c = float(np.clip(np.dot(va, vb), -1.0, 1.0))
    if c > 0.9999995:
        return np.eye(3, dtype=np.float64)
    if c < -0.9999995:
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
    """Compute `(R_align, center_world, norm_scale)` aligning Stage 2 camera-up to `+Y`."""
    if images:
        full_imgs = [
            img
            for img in images
            if not any(
                tok in img["name"].lower()
                for tok in ("tiere", "tier_e", "closeup", "close_up", "close-", "zone_")
            )
        ]
        use_imgs = full_imgs if len(full_imgs) >= 3 else images
        ups = np.array([-img["R"][1, :] for img in use_imgs], dtype=np.float64)
        mean_up = np.mean(ups, axis=0)
        up_norm = float(np.linalg.norm(mean_up))
        u_up = (mean_up / up_norm) if up_norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        u_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    R_align = _rotation_matrix_from_a_to_b(u_up, np.array([0.0, 1.0, 0.0], dtype=np.float64))

    if len(ref_xyz) > 0:
        ref64 = np.asarray(ref_xyz, dtype=np.float64)
        p05 = np.percentile(ref64, 5.0, axis=0)
        p95 = np.percentile(ref64, 95.0, axis=0)
        center_world = (0.5 * (p05 + p95)).astype(np.float64)
        dists = np.linalg.norm(ref64 - center_world[None, :], axis=1)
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


def is_closeup_view(name: str, dist_from_center: float, median_cam_dist: float) -> bool:
    """Classify camera as Close-up (Amber, 20 views) vs Full View (Teal, 30 views)."""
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
    """Transform Stage 2 COLMAP cameras into the aligned `+Y`-up viewer space."""
    if not images:
        return []

    raw_centers = np.array(
        [((img["C"] - center_world) @ R_align.T) * float(norm_scale) for img in images],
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
                "code": f"C{idx:02d}",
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


def _extract_active_xyz(ply_path: Path, min_opacity: float = 0.015) -> np.ndarray:
    """Return world XYZ positions of finite active splats (`opacity >= min_opacity`)."""
    arr, _ = load_3dgs_ply(ply_path)
    if len(arr) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    names = set(arr.dtype.names or ())
    if "opacity" in names:
        op = 1.0 / (1.0 + np.exp(-np.clip(arr["opacity"].astype(np.float32), -20.0, 20.0)))
        mask = (
            np.isfinite(arr["x"])
            & np.isfinite(arr["y"])
            & np.isfinite(arr["z"])
            & np.isfinite(op)
            & (op >= min_opacity)
        )
        sub = arr[mask] if np.any(mask) else arr
    else:
        sub = arr
    return np.column_stack([sub["x"], sub["y"], sub["z"]]).astype(np.float64)


def pack_3dgs_model(
    ply_path: Path,
    R_align: np.ndarray,
    center_world: np.ndarray,
    norm_scale: float,
    min_opacity: float = 0.015,
    max_splats_cap: int = 280_000,
    want_sh_deg: int = 2,
) -> tuple[dict[str, Any], np.ndarray]:
    """Load, align, filter (`op >= 0.015`), cap/sort (`<= 280k`), and Base64-pack a 3DGS PLY.

    Transforms centers via `(xyz - center_world) @ R_align.T * norm_scale` and 3D covariances
    via `Sigma_view = R_align @ (R_splat @ diag(s^2) @ R_splat.T) @ R_align.T * norm_scale^2`.
    Covariances are quantized to FP16 using adaptive scaling
    `cov_scale = min(1048576.0, max(1.0, 32000.0 / max_abs_cov))` so the vertex shader
    recovers micro-splats cleanly by dividing by `u_cov_scale`.
    """
    arr, props = load_3dgs_ply(ply_path)
    total_ply_splats = int(len(arr))
    prop_set = set(props)
    if total_ply_splats == 0:
        raise ValueError(f"Empty 3DGS PLY: {ply_path}")

    op_all = 1.0 / (1.0 + np.exp(-np.clip(arr["opacity"].astype(np.float32), -20.0, 20.0)))
    finite_mask = (
        np.isfinite(arr["x"])
        & np.isfinite(arr["y"])
        & np.isfinite(arr["z"])
        & np.isfinite(arr["scale_0"])
        & np.isfinite(arr["scale_1"])
        & np.isfinite(arr["scale_2"])
        & np.isfinite(arr["rot_0"])
        & np.isfinite(arr["rot_1"])
        & np.isfinite(arr["rot_2"])
        & np.isfinite(arr["rot_3"])
        & np.isfinite(op_all)
    )
    keep = finite_mask & (op_all >= min_opacity)
    if not np.any(keep):
        keep = finite_mask
    arr = arr[keep]
    opacity = op_all[keep].astype(np.float32)
    raw_active_splats = int(len(arr))

    op_med = float(np.median(opacity)) if len(opacity) else 0.0
    scale_world = np.exp(
        np.clip(
            np.column_stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]]).astype(np.float64),
            -20.0,
            10.0,
        )
    )
    rg_world = np.cbrt(np.maximum(scale_world[:, 0] * scale_world[:, 1] * scale_world[:, 2], 1e-36))
    rg_p50_mm = float(np.median(rg_world) * 1000.0) if len(rg_world) else 0.0
    median_scale_mm = float(np.median(scale_world.mean(axis=1)) * 1000.0) if len(scale_world) else 0.0

    # Sort all kept splats by visual importance descending, and cap at max_splats_cap
    area_proxy = (
        scale_world[:, 0] * scale_world[:, 1]
        + scale_world[:, 1] * scale_world[:, 2]
        + scale_world[:, 2] * scale_world[:, 0]
    )
    importance = opacity.astype(np.float64) * np.power(np.maximum(area_proxy, 1e-18), 0.35)
    order = np.argsort(-importance)
    if len(order) > max_splats_cap:
        order = order[:max_splats_cap]

    arr = arr[order]
    opacity = opacity[order]
    scale_world = scale_world[order]
    n_packed = int(len(arr))

    xyz_world = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
    R_align64 = np.asarray(R_align, dtype=np.float64)
    pos_view = ((xyz_world - center_world[None, :]) @ R_align64.T * float(norm_scale)).astype(np.float32)

    rot_q = np.column_stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]]).astype(np.float64)
    R_splat = quat_wxyz_to_rotmat(rot_q)  # (N, 3, 3)

    # Sigma_world = R_splat @ diag(s^2) @ R_splat.T
    s2 = np.square(scale_world)
    R_scaled = R_splat * s2[:, None, :]
    Sigma_world = np.einsum("nij,nkj->nik", R_scaled, R_splat)

    # Sigma_view = R_align @ Sigma_world @ R_align.T * (norm_scale^2)
    tmp_cov = np.einsum("ij,njk->nik", R_align64, Sigma_world)
    Sigma_view = np.einsum("nij,kj->nik", tmp_cov, R_align64) * (float(norm_scale) ** 2)
    Sigma_view = 0.5 * (Sigma_view + np.swapaxes(Sigma_view, 1, 2))

    c6 = np.column_stack(
        [
            Sigma_view[:, 0, 0],
            Sigma_view[:, 0, 1],
            Sigma_view[:, 0, 2],
            Sigma_view[:, 1, 1],
            Sigma_view[:, 1, 2],
            Sigma_view[:, 2, 2],
        ]
    ).astype(np.float64)
    max_abs_cov = float(np.max(np.abs(c6))) if len(c6) else 1.0
    cov_scale = float(min(1048576.0, max(1.0, 32000.0 / max(max_abs_cov, 1e-12))))
    c6_fp16 = np.clip(c6 * cov_scale, -65000.0, 65000.0).astype("<f2")

    if {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(prop_set):
        f_dc = np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).astype(np.float32)
        rgb_dc = np.clip(0.5 + C0 * f_dc, 0.0, 1.0)
    elif {"red", "green", "blue"}.issubset(prop_set):
        rgb_dc = np.clip(
            np.column_stack([arr["red"], arr["green"], arr["blue"]]).astype(np.float32) / 255.0,
            0.0,
            1.0,
        )
    else:
        rgb_dc = np.full((n_packed, 3), 0.75, dtype=np.float32)

    rgba_u8 = np.empty((n_packed, 4), dtype=np.uint8)
    rgba_u8[:, :3] = np.clip(np.rint(rgb_dc * 255.0), 0, 255).astype(np.uint8)
    rgba_u8[:, 3] = np.clip(np.rint(opacity * 255.0), 0, 255).astype(np.uint8)

    # Channel-major f_rest: [ch * n_coeffs + k], where ch=0..2, k=0..2 (SH1), k=3..7 (SH2)
    rest_indices: list[int] = []
    for nm in props:
        if nm.startswith("f_rest_"):
            suffix = nm[7:]
            if suffix.isdigit():
                rest_indices.append(int(suffix))
    n_rest_props = len(rest_indices)
    sh_deg = 0
    sh1_scale = 0.0
    sh2_scale = 0.0
    b64_sh1 = ""
    b64_sh2 = ""

    if n_rest_props >= 9 and want_sh_deg >= 1:
        n_coeffs = n_rest_props // 3
        has_all_sh1 = all(f"f_rest_{ch * n_coeffs + k}" in prop_set for k in range(3) for ch in range(3))
        if has_all_sh1:
            sh1_cols = [arr[f"f_rest_{ch * n_coeffs + k}"] for k in range(3) for ch in range(3)]
            sh1 = np.column_stack(sh1_cols).astype(np.float32)
            sh1_scale = float(np.percentile(np.abs(sh1), 99.95)) if len(sh1) else 0.0
            if sh1_scale > 1e-6:
                sh1_i8 = np.clip(np.rint(sh1 / sh1_scale * 127.0), -127, 127).astype(np.int8)
                b64_sh1 = base64.b64encode(sh1_i8.tobytes()).decode("ascii")
                sh_deg = 1

            if want_sh_deg >= 2 and n_coeffs >= 8:
                has_all_sh2 = all(
                    f"f_rest_{ch * n_coeffs + k}" in prop_set for k in range(3, 8) for ch in range(3)
                )
                if has_all_sh2:
                    sh2_cols = [arr[f"f_rest_{ch * n_coeffs + k}"] for k in range(3, 8) for ch in range(3)]
                    sh2 = np.column_stack(sh2_cols).astype(np.float32)
                    sh2_scale = float(np.percentile(np.abs(sh2), 99.95)) if len(sh2) else 0.0
                    if sh2_scale > 1e-6:
                        sh2_i8 = np.clip(np.rint(sh2 / sh2_scale * 127.0), -127, 127).astype(np.int8)
                        b64_sh2 = base64.b64encode(sh2_i8.tobytes()).decode("ascii")
                        sh_deg = 2

    # Column-major array for mat3(R_align.T) in WebGL uniformMatrix3fv(..., false, arr):
    # Column c of R_align.T equals row c of R_align, so R_align.T.flatten(order="F") == R_align.flatten(order="C").
    align_inv_col_major = np.ascontiguousarray(R_align64.T.flatten(order="F"), dtype=np.float32)

    hi_op = opacity > 0.25
    pts_core = pos_view[hi_op] if np.any(hi_op) else pos_view

    pack = {
        "meta": {
            "plyName": ply_path.name,
            "totalPlySplats": total_ply_splats,
            "rawActiveSplats": raw_active_splats,
            "packedSplats": n_packed,
            "opMed": round(op_med, 4),
            "rgP50Mm": round(rg_p50_mm, 3),
            "medianScaleMm": round(median_scale_mm, 3),
            "covScale": round(cov_scale, 4),
            "shDegree": sh_deg,
            "sh1Scale": round(sh1_scale, 6),
            "sh2Scale": round(sh2_scale, 6),
            "alignInvColMajor": [round(float(v), 7) for v in align_inv_col_major.tolist()],
        },
        "b64Pos": base64.b64encode(np.ascontiguousarray(pos_view, dtype="<f4").tobytes()).decode("ascii"),
        "b64Cov": base64.b64encode(np.ascontiguousarray(c6_fp16).tobytes()).decode("ascii"),
        "b64Rgba": base64.b64encode(np.ascontiguousarray(rgba_u8).tobytes()).decode("ascii"),
        "b64Sh1": b64_sh1,
        "b64Sh2": b64_sh2,
    }
    return pack, pts_core


def compute_city_presets(
    pts_view: np.ndarray,
    cameras_view: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute calibrated `+Y`-up viewer bounds and the 4 city presets (`iso`, `top`, `street`, `parking`)."""
    if len(pts_view) > 0:
        pts64 = np.asarray(pts_view, dtype=np.float64)
        lo = np.percentile(pts64, 2.0, axis=0)
        hi = np.percentile(pts64, 98.0, axis=0)
        full_center = 0.5 * (lo + hi)
        radius = float(max(np.linalg.norm(hi - lo) * 0.5, 1.0))
        deck_y = float(np.median(pts64[:, 1]))
        deck_center = np.array([float(np.median(pts64[:, 0])), deck_y, float(np.median(pts64[:, 2]))], dtype=np.float64)
    else:
        full_center = np.zeros(3, dtype=np.float64)
        deck_center = np.zeros(3, dtype=np.float64)
        radius = 5.0

    # Derive street / parking azimuths from close-up cameras when present
    close_cams = [c for c in cameras_view if c.get("isClose")]
    street_azim = -0.96
    parking_azim = 0.58
    parking_target = deck_center.copy()

    if close_cams:
        # Pick lowest-elevation close-up camera for street view
        low_cam = min(close_cams, key=lambda c: abs(c["fwd"][1]))
        eye_l = np.array(low_cam["eye"], dtype=np.float64)
        rel_l = eye_l - deck_center
        street_azim = float(math.atan2(rel_l[0], rel_l[2]))

        # Pick a mid-elevation close-up camera for parking macro & ray-hit target on city deck
        mid_cam = next(
            (c for c in close_cams if "quad_ne" in c["name"].lower() or "center" in c["name"].lower()),
            close_cams[-1],
        )
        eye_p = np.array(mid_cam["eye"], dtype=np.float64)
        fwd_p = np.array(mid_cam["fwd"], dtype=np.float64)
        fwd_p /= max(float(np.linalg.norm(fwd_p)), 1e-12)
        if len(pts_view) > 0:
            rel_pts = pts64 - eye_p[None, :]
            t_proj = rel_pts @ fwd_p
            perp = np.linalg.norm(rel_pts - t_proj[:, None] * fwd_p[None, :], axis=1)
            hit = (t_proj > 0.5) & (perp < 0.75)
            if int(np.sum(hit)) >= 30:
                parking_target = np.median(pts64[hit], axis=0)
        rel_p = eye_p - parking_target
        parking_azim = float(math.atan2(rel_p[0], rel_p[2]))

    presets = {
        "iso": {
            "label": "Isometric",
            "target": [round(float(v), 4) for v in full_center],
            "azim": 0.74,
            "elev": 0.54,
            "dist": round(radius * 1.65, 4),
            "fovY": 42.0,
        },
        "top": {
            "label": "Top-Down",
            "target": [round(float(v), 4) for v in full_center],
            "azim": 0.0,
            "elev": 1.50,
            "dist": round(radius * 1.75, 4),
            "fovY": 42.0,
        },
        "street": {
            "label": "Street Close-up",
            "target": [round(float(v), 4) for v in deck_center],
            "azim": round(street_azim, 4),
            "elev": 0.24,
            "dist": round(radius * 0.58, 4),
            "fovY": 36.0,
        },
        "parking": {
            "label": "Parking Macro",
            "target": [round(float(v), 4) for v in parking_target],
            "azim": round(parking_azim, 4),
            "elev": 0.42,
            "dist": round(radius * 0.46, 4),
            "fovY": 32.0,
        },
    }
    bounds = {
        "center": [round(float(v), 4) for v in full_center],
        "radius": round(float(radius), 4),
    }
    return presets, bounds


def _load_json_if_exists(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _to_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    try:
        f = float(str(val).strip())
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _to_int(val: Any) -> int | None:
    f = _to_float(val)
    return int(round(f)) if f is not None else None


def _pick_first_scalar(containers: list[dict[str, Any]], keys: tuple[str, ...]) -> Any:
    """Lookup scalar across ordered dicts without picking nested dicts/lists."""
    for d in containers:
        if not isinstance(d, dict):
            continue
        lower_map = {str(k).lower(): v for k, v in d.items()}
        for k in keys:
            val = lower_map.get(k.lower())
            if val is not None and not isinstance(val, (dict, list)):
                return val
    return None


def _pick_subdict(d: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(d, dict):
        return {}
    lower_map = {str(k).lower(): v for k, v in d.items()}
    for k in keys:
        val = lower_map.get(k.lower())
        if isinstance(val, dict):
            return val
    return {}


def extract_a1_metrics(
    audit_json: dict[str, Any],
    train_log: dict[str, Any],
    stage2_summary: dict[str, Any],
    seed_meta: dict[str, Any],
    ref_meta: dict[str, Any],
    cameras: list[dict[str, Any]],
) -> dict[str, Any]:
    """Extract normalized real metrics for Seed, V5_DCA SH2, Stage 2, and camera counts."""
    eval1024_root = _pick_subdict(audit_json, ("eval_1024", "eval_800"))
    geom_root = _pick_subdict(audit_json, ("geometry",))
    summary_root = _pick_subdict(audit_json, ("summary_metrics",))
    hist_list = train_log.get("history") if isinstance(train_log.get("history"), list) else []
    hist_last = hist_list[-1] if (hist_list and isinstance(hist_list[-1], dict)) else {}

    seed_sec = _pick_subdict(
        audit_json,
        ("seed", "brush800_seed", "brush_seed", "before", "stage3a_seed", "seed_pruned"),
    )
    if not seed_sec:
        seed_sec = _pick_subdict(train_log, ("seed", "brush800_seed", "before"))
    seed_eval_top = _pick_subdict(_pick_subdict(eval1024_root, ("seed", "brush800_seed")), ("overall",))
    if not seed_eval_top:
        seed_eval_top = _pick_subdict(eval1024_root, ("seed", "brush800_seed"))
    seed_eval = _pick_subdict(seed_sec, ("eval_800", "eval_1024", "eval", "overall"))
    seed_geo = _pick_subdict(seed_sec, ("geometry_stats", "splat_stats", "geometry")) or _pick_subdict(geom_root, ("seed",))
    seed_time_override = _to_float(_pick_first_scalar([train_log, summary_root], ("stage3a_brush_s", "brush_wall_s")))
    seed_meta_path = STAGE3_A1_DIR / "brush_seed_800" / "brush_seed_meta.json"
    seed_meta_disk = json.loads(seed_meta_path.read_text(encoding="utf-8")) if seed_meta_path.is_file() else {}
    seed_extra = {
        **({"stage3a_brush_s": seed_time_override} if seed_time_override is not None else {}),
        **({"seed_steps": seed_meta_disk["seed_steps"]} if "seed_steps" in seed_meta_disk else {}),
    }
    seed_cands = [seed_extra, seed_eval, seed_eval_top, seed_geo, seed_sec]

    ref_sec = _pick_subdict(
        audit_json,
        ("refined", "v5_dca", "v5_dca_a1", "after", "a1_refined", "hybrid"),
    )
    if not ref_sec:
        ref_sec = _pick_subdict(train_log, ("refined", "v5_dca", "v5_dca_a1", "final", "summary"))
    ref_eval_top = _pick_subdict(_pick_subdict(eval1024_root, ("v5_dca", "refined")), ("overall",))
    if not ref_eval_top:
        ref_eval_top = _pick_subdict(eval1024_root, ("v5_dca", "refined"))
    ref_eval = _pick_subdict(ref_sec, ("eval_800", "eval_1024", "eval", "overall"))
    ref_geo = _pick_subdict(ref_sec, ("geometry_stats", "splat_stats", "geometry")) or _pick_subdict(geom_root, ("v5_dca", "refined"))
    ref_time_override = _to_float(_pick_first_scalar([train_log, summary_root], ("stage3b_v5_s", "v5_wall_s")))
    ref_extra = {
        **({"stage3b_v5_s": ref_time_override} if ref_time_override is not None else {}),
        **({"executed_updates": hist_last["phase_step"]} if "phase_step" in hist_last else {}),
    }
    ref_cands = [ref_extra, ref_eval, ref_eval_top, ref_geo, ref_sec, summary_root, train_log, audit_json]

    delta_sec = _pick_subdict(audit_json, ("deltas", "comparison", "gain", "improvement"))
    s2_post = _pick_subdict(stage2_summary, ("after_dca_ba",))
    s2_ver = _pick_subdict(audit_json, ("stage2_verification", "stage2_summary", "stage2"))

    def _extract_branch(
        cands: list[dict[str, Any]],
        meta: dict[str, Any],
        prefix_psnr_keys: tuple[str, ...],
        prefix_time_keys: tuple[str, ...],
        prefix_step_keys: tuple[str, ...],
        default_stop: str,
    ) -> dict[str, Any]:
        psnr = _to_float(_pick_first_scalar(cands, prefix_psnr_keys))
        bbox_psnr = _to_float(
            _pick_first_scalar(cands, ("mean_bbox_psnr_db", "bbox_psnr_db", "bbox_psnr"))
        )
        ssim = _to_float(_pick_first_scalar(cands, ("mean_ssim", "ssim", "ssim_mean", "final_ssim")))
        aiou = _to_float(_pick_first_scalar(cands, ("mean_alpha_iou", "alpha_iou", "iou")))
        ten = _to_float(
            _pick_first_scalar(cands, ("tenengrad_ratio_vs_gt", "tenengrad_ratio", "tenengrad_pct"))
        )
        if ten is not None and ten > 2.5:
            ten = ten / 100.0
        time_s = _to_float(_pick_first_scalar(cands, prefix_time_keys))
        steps = _to_int(_pick_first_scalar(cands, prefix_step_keys))
        n_splats = _to_int(
            _pick_first_scalar(cands, ("active_op015", "n_splats", "final_active_splats", "raw_active_splats"))
        )
        if n_splats is None or n_splats <= 0:
            n_splats = int(meta.get("rawActiveSplats") or meta.get("packedSplats") or 0)
        op_med = _to_float(_pick_first_scalar(cands, ("op_med", "median_opacity", "opacity_median")))
        if op_med is None:
            op_med = float(meta.get("opMed") or 0.0)
        rg_p50_mm = _to_float(_pick_first_scalar(cands, ("rg_p50_mm", "median_scale_mm", "rg_med_mm")))
        if rg_p50_mm is None:
            rg_p50_mm = float(meta.get("rgP50Mm") or meta.get("medianScaleMm") or 0.0)
        stop_reason = _pick_first_scalar(cands, ("stop_reason", "termination_reason")) or default_stop
        eval_res = _to_int(_pick_first_scalar(cands, ("eval_res", "eval_resolution", "resolution"))) or 800

        return {
            "n_splats": int(n_splats),
            "packed_splats": int(meta.get("packedSplats") or n_splats),
            "sh_degree": int(meta.get("shDegree") or 0),
            "psnr_db": round(psnr, 3) if psnr is not None else None,
            "bbox_psnr_db": round(bbox_psnr, 3) if bbox_psnr is not None else None,
            "ssim": round(ssim, 5) if ssim is not None else None,
            "alpha_iou": round(aiou, 5) if aiou is not None else None,
            "tenengrad_pct": round(ten * 100.0, 2) if ten is not None else None,
            "time_s": round(time_s, 2) if time_s is not None else None,
            "steps": steps,
            "op_med": round(op_med, 4),
            "rg_p50_mm": round(rg_p50_mm, 3),
            "cov_scale": float(meta.get("covScale") or 1.0),
            "stop_reason": str(stop_reason),
            "eval_res": int(eval_res),
        }

    seed_m = _extract_branch(
        seed_cands,
        seed_meta,
        ("mean_psnr_db", "psnr_db", "seed_psnr_db", "before_psnr_db", "psnr"),
        ("stage3a_brush_s", "brush_wall_s", "wall_seconds", "seed_wall_s", "brush_seconds", "stage2a_seed_seconds", "elapsed_s", "wall_s"),
        ("total_steps", "seed_steps", "steps", "iters"),
        "brush_800px",
    )
    ref_m = _extract_branch(
        ref_cands,
        ref_meta,
        ("mean_psnr_db", "final_psnr_db", "best_psnr_db", "refined_psnr_db", "psnr_db", "psnr"),
        ("stage3b_v5_s", "v5_wall_s", "wall_seconds", "v5_dca_seconds", "stage2b_qp_seconds", "train_time_s", "elapsed_s", "wall_s"),
        ("total_attempted_updates", "total_updates", "executed_updates", "qp2_steps", "total_steps", "steps"),
        "v5_dca_sh2",
    )

    psnr_delta = _to_float(_pick_first_scalar([delta_sec, audit_json], ("psnr_delta_db", "psnr_gain_db")))
    if psnr_delta is None and seed_m["psnr_db"] is not None and ref_m["psnr_db"] is not None:
        psnr_delta = round(ref_m["psnr_db"] - seed_m["psnr_db"], 3)

    ssim_delta = _to_float(_pick_first_scalar([delta_sec, audit_json], ("ssim_delta", "ssim_gain")))
    if ssim_delta is None and seed_m["ssim"] is not None and ref_m["ssim"] is not None:
        ssim_delta = round(ref_m["ssim"] - seed_m["ssim"], 5)

    ten_delta = _to_float(_pick_first_scalar([delta_sec, audit_json], ("tenengrad_delta_pct",)))
    if ten_delta is None and seed_m["tenengrad_pct"] is not None and ref_m["tenengrad_pct"] is not None:
        ten_delta = round(ref_m["tenengrad_pct"] - seed_m["tenengrad_pct"], 2)

    reg_cams = _to_int(
        _pick_first_scalar([stage2_summary, s2_ver], ("registered_views", "registered", "num_registered"))
    )
    tot_cams = _to_int(
        _pick_first_scalar([stage2_summary, s2_ver], ("total_input_views", "expected_views", "total_views"))
    )
    if reg_cams is None:
        reg_cams = len(cameras)
    if tot_cams is None:
        tot_cams = max(len(cameras), 56 if len(cameras) >= 45 else len(cameras))

    rot_deg = _to_float(
        _pick_first_scalar([s2_post, stage2_summary, s2_ver], ("rot_mean_deg", "mean_rot_err_deg", "rot_deg"))
    )
    focal_err_pct = _to_float(
        _pick_first_scalar([stage2_summary, s2_ver], ("focal_error_pct", "focal_err_pct"))
    )

    n_full = sum(1 for c in cameras if not c.get("isClose"))
    n_close = sum(1 for c in cameras if c.get("isClose"))

    return {
        "seed": seed_m,
        "refined": ref_m,
        "deltas": {
            "psnr_delta_db": round(psnr_delta, 3) if psnr_delta is not None else None,
            "ssim_delta": round(ssim_delta, 5) if ssim_delta is not None else None,
            "tenengrad_delta_pct": round(ten_delta, 2) if ten_delta is not None else None,
        },
        "stage2": {
            "registered": int(reg_cams),
            "total_views": int(tot_cams),
            "reg_str": f"{int(reg_cams)}/{int(tot_cams)}",
            "rot_mean_deg": round(rot_deg, 4) if rot_deg is not None else None,
            "focal_error_pct": round(focal_err_pct, 4) if focal_err_pct is not None else None,
        },
        "n_cameras": len(cameras),
        "n_full_cameras": int(n_full),
        "n_closeup_cameras": int(n_close),
    }


def _safe_json_for_html(obj: Any) -> str:
    """Serialize JSON safely for embedding inside `<script type='application/json'>`."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<meta name="color-scheme" content="dark" />
<title>__PAGE_TITLE__</title>
<link rel="icon" href="data:,">
<style>
  :root {
    color-scheme: light dark;
    --bg-light: #e2e8f0;
    --bg-dark: #0c1018;
    --hud-light: rgba(248, 250, 252, 0.92);
    --hud-dark: rgba(11, 16, 26, 0.90);
    --card-light: rgba(241, 245, 249, 0.88);
    --card-dark: rgba(18, 26, 42, 0.72);
    --border-light: rgba(71, 85, 105, 0.28);
    --border-dark: rgba(148, 163, 184, 0.26);
    --text-light: #0f172a;
    --text-dark: #e8eef8;
    --muted-light: #475569;
    --muted-dark: #94a3b8;
    --btn-light: rgba(226, 232, 240, 0.92);
    --btn-dark: rgba(30, 41, 59, 0.85);
    --btn-hover-light: rgba(203, 213, 225, 0.98);
    --btn-hover-dark: rgba(51, 65, 85, 0.96);

    --bg: light-dark(var(--bg-light), var(--bg-dark));
    --hud-bg: light-dark(var(--hud-light), var(--hud-dark));
    --card-bg: light-dark(var(--card-light), var(--card-dark));
    --border: light-dark(var(--border-light), var(--border-dark));
    --text: light-dark(var(--text-light), var(--text-dark));
    --muted: light-dark(var(--muted-light), var(--muted-dark));
    --btn-bg: light-dark(var(--btn-light), var(--btn-dark));
    --btn-hover: light-dark(var(--btn-hover-light), var(--btn-hover-dark));
    --accent: #f5b700;
    --accent-hi: light-dark(#b45309, #ffd447);
    --cyan: light-dark(#0284c7, #38bdf8);
    --green: light-dark(#047857, #34d399);
    --scrollbar-thumb: light-dark(#64748b, #6b7f9e);
    --scrollbar-track: light-dark(#e2e8f0, #0f172a);
    accent-color: var(--accent);
    scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);
  }
  :root:has(> head > meta[name="color-scheme"][content="dark"]) {
    color-scheme: dark;
  }
  :root:has(> head > meta[name="color-scheme"][content="light"]) {
    color-scheme: light;
  }
  body.light-slate {
    color-scheme: light;
    --bg: var(--bg-light);
    --hud-bg: var(--hud-light);
    --card-bg: var(--card-light);
    --border: var(--border-light);
    --text: var(--text-light);
    --muted: var(--muted-light);
    --btn-bg: var(--btn-light);
    --btn-hover: var(--btn-hover-light);
    --accent-hi: #b45309;
    --cyan: #0284c7;
    --green: #047857;
  }
  [hidden] { display: none !important; }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: var(--bg);
    color: var(--text);
    font-family: "Segoe UI", system-ui, -apple-system, Roboto, sans-serif;
    font-size: 12px;
  }
  #glCanvas {
    position: fixed;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
    touch-action: none;
    user-select: none;
  }
  #glCanvas:active { cursor: grabbing; }
  #labelCanvas {
    position: fixed;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
    pointer-events: none;
    z-index: 6;
  }

  .top-bar {
    position: fixed;
    top: 10px;
    left: 50%;
    transform: translateX(-50%);
    z-index: 20;
    display: flex;
    flex-wrap: nowrap;
    align-items: center;
    gap: 5px;
    padding: 5px 8px;
    background: var(--hud-bg);
    backdrop-filter: blur(12px);
    border: 1px solid var(--border);
    border-radius: 999px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.36);
    max-width: calc(100dvw - 20px);
    overflow-x: auto;
    user-select: none;
  }
  .bar-sep {
    width: 1px;
    height: 18px;
    background: var(--border);
    flex-shrink: 0;
    margin: 0 2px;
  }
  .top-pill {
    appearance: none;
    border: 1px solid var(--border);
    background: var(--btn-bg);
    color: var(--text);
    border-radius: 999px;
    padding: 5px 11px;
    font-size: 11px;
    font-weight: 600;
    white-space: nowrap;
    flex-shrink: 0;
    cursor: pointer;
    transition: background 0.14s ease, border-color 0.14s ease, color 0.14s ease;
  }
  .top-pill:hover {
    background: var(--btn-hover);
    border-color: var(--accent);
  }
  .top-pill.active {
    background: rgba(245, 183, 0, 0.22);
    border-color: var(--accent);
    color: var(--accent-hi);
  }
  .top-pill.active[data-view="A"] {
    background: rgba(56, 189, 248, 0.24);
    border-color: var(--cyan);
    color: var(--cyan);
  }
  .top-pill.active[data-view="B"] {
    background: rgba(52, 211, 153, 0.24);
    border-color: var(--green);
    color: var(--green);
  }
  .top-pill:focus-visible,
  .ctrl-btn:focus-visible,
  .hud-collapse-btn:focus-visible,
  #splitHandle:focus-visible {
    outline: 2px solid var(--cyan);
    outline-offset: 2px;
  }

  .hud-panel {
    position: fixed;
    top: 56px;
    left: 10px;
    z-index: 15;
    width: 280px;
    max-width: min(280px, calc(100dvw - 20px));
    background: var(--hud-bg);
    backdrop-filter: blur(12px);
    border: 1px solid var(--border);
    border-radius: 11px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.42);
    overflow: hidden;
  }
  .hud-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    user-select: none;
  }
  .hud-title {
    font-size: 11.6px;
    font-weight: 700;
    color: var(--accent-hi);
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .hud-collapse-btn {
    appearance: none;
    border: 1px solid var(--border);
    background: var(--btn-bg);
    color: var(--text);
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 10.2px;
    font-weight: 600;
    cursor: pointer;
    flex-shrink: 0;
  }
  .hud-body {
    padding: 8px 10px 10px;
    display: flex;
    flex-direction: column;
    gap: 7px;
    max-height: calc(100dvh - 118px);
    overflow-y: auto;
    scrollbar-gutter: stable;
    overscroll-behavior: contain;
    scrollbar-width: auto;
    scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);
  }
  .hud-sub {
    font-size: 10px;
    color: var(--muted);
    line-height: 1.35;
  }
  .stats-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 5px;
  }
  .stat-box {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 5px 7px;
  }
  .stat-k {
    font-size: 8.5px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
  }
  .stat-v {
    margin-top: 2px;
    font-size: 10.4px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .stat-v.gold { color: var(--accent-hi); }
  .stat-v.hi { color: var(--green); }
  .stat-v.cyan { color: var(--cyan); }

  .metrics-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 8px;
    display: flex;
    flex-direction: column;
    gap: 3px;
    font-size: 9.8px;
  }
  .metric-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 6px;
    border-bottom: 1px dashed rgba(148, 163, 184, 0.16);
    padding-bottom: 2px;
  }
  .metric-row:last-child { border-bottom: none; padding-bottom: 0; }
  .metric-k { color: var(--muted); white-space: nowrap; }
  .metric-v {
    font-weight: 650;
    text-align: right;
    font-variant-numeric: tabular-nums;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .metric-v.hi { color: var(--green); }
  .metric-v.gold { color: var(--accent-hi); }
  .metric-v.cyan { color: var(--cyan); }

  .sec-lbl {
    font-size: 9.2px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    margin-top: 1px;
  }
  .btn-row {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
  }
  .ctrl-btn {
    appearance: none;
    flex: 1 1 auto;
    border: 1px solid var(--border);
    background: var(--btn-bg);
    color: var(--text);
    border-radius: 6px;
    padding: 4px 7px;
    font-size: 10.2px;
    font-weight: 600;
    cursor: pointer;
    text-align: center;
    white-space: nowrap;
  }
  .ctrl-btn:hover { background: var(--btn-hover); border-color: var(--accent); }
  .ctrl-btn.active {
    background: rgba(245, 183, 0, 0.22);
    border-color: var(--accent);
    color: var(--accent-hi);
  }

  .slider-block {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 5px 8px;
    display: flex;
    flex-direction: column;
    gap: 3px;
  }
  .slider-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 10.2px;
  }
  .slider-val {
    font-weight: 700;
    color: var(--accent-hi);
    font-variant-numeric: tabular-nums;
  }
  input[type="range"].styled-range {
    --slider-track-size: 5px;
    --slider-thumb-size: 14px;
    --slider-track-color: rgba(148, 163, 184, 0.35);
    --slider-fill-color: var(--accent);
    --slider-thumb-color: var(--accent);
    --attr-min: 0;
    --attr-max: 100;
    --control-value: 50;
    --slider-progress: calc(progress(var(--control-value), var(--attr-min), var(--attr-max)) * 100%);
    appearance: none;
    width: 100%;
    height: 20px;
    margin: 0;
    padding: 0;
    border: 0;
    background: transparent;
    cursor: pointer;
  }
  @supports not (opacity: progress(1, 0, 100)) {
    input[type="range"].styled-range {
      --slider-progress: calc(
        (var(--control-value) - var(--attr-min)) /
        max(0.0001, (var(--attr-max) - var(--attr-min))) * 100%
      );
    }
  }
  input[type="range"].styled-range::-webkit-slider-runnable-track {
    height: var(--slider-track-size);
    border-radius: 999px;
    background: linear-gradient(
      to right,
      var(--slider-fill-color) var(--slider-progress),
      var(--slider-track-color) var(--slider-progress)
    );
  }
  input[type="range"].styled-range::-webkit-slider-thumb {
    -webkit-appearance: none;
    appearance: none;
    width: var(--slider-thumb-size);
    height: var(--slider-thumb-size);
    margin-top: calc((var(--slider-track-size) - var(--slider-thumb-size)) / 2);
    border-radius: 50%;
    border: 1.5px solid #0b0f17;
    background: var(--slider-thumb-color);
  }
  input[type="range"].styled-range::-moz-range-track {
    height: var(--slider-track-size);
    border-radius: 999px;
    background: var(--slider-track-color);
  }
  input[type="range"].styled-range::-moz-range-progress {
    height: var(--slider-track-size);
    border-radius: 999px;
    background: var(--slider-fill-color);
  }
  input[type="range"].styled-range::-moz-range-thumb {
    width: var(--slider-thumb-size);
    height: var(--slider-thumb-size);
    border: 1.5px solid #0b0f17;
    border-radius: 50%;
    background: var(--slider-thumb-color);
  }
  input[type="range"].styled-range:focus-visible {
    outline: 2px solid var(--cyan);
    outline-offset: 2px;
  }

  .cam-block {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 8px;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .chk-row {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 10.6px;
    font-weight: 650;
    cursor: pointer;
  }
  .cam-legend {
    display: flex;
    justify-content: space-between;
    font-size: 9.8px;
    color: var(--muted);
    padding-left: 2px;
  }
  .cam-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    vertical-align: middle;
    margin-right: 4px;
  }
  .cam-nav-row {
    display: flex;
    gap: 4px;
    align-items: center;
  }
  .cam-select {
    flex: 1;
    min-width: 0;
    background: var(--btn-bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 3px 5px;
    font-size: 10px;
    font-family: inherit;
    cursor: pointer;
  }
  .hud-foot {
    display: flex;
    justify-content: space-between;
    font-size: 9.6px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .hint {
    font-size: 9.4px;
    color: var(--muted);
    line-height: 1.35;
  }

  /* Split-Screen Overlay + Bottom Range Slider Bar */
  #splitOverlay {
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 12;
  }
  #splitLine {
    position: absolute;
    top: 0;
    bottom: 0;
    left: 50%;
    width: 2px;
    transform: translateX(-1px);
    background: linear-gradient(to bottom, rgba(56, 189, 248, 0.92), rgba(255, 212, 71, 0.98), rgba(52, 211, 153, 0.92));
    box-shadow: 0 0 12px rgba(245, 183, 0, 0.6);
  }
  #splitHandle {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    pointer-events: auto;
    appearance: none;
    background: #0f172a;
    border: 2px solid var(--accent);
    color: #fff6d6;
    border-radius: 999px;
    padding: 6px 11px;
    font-size: 10.6px;
    font-weight: 700;
    white-space: nowrap;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.68);
    cursor: grab;
    touch-action: none;
    user-select: none;
  }
  #splitHandle.dragging { cursor: grabbing; background: #1e293b; }
  .split-badge {
    position: fixed;
    top: 56px;
    padding: 5px 10px;
    border-radius: 8px;
    font-size: 10.4px;
    font-weight: 700;
    background: var(--hud-bg);
    backdrop-filter: blur(8px);
    z-index: 13;
    pointer-events: none;
    border: 1px solid var(--border);
  }
  #splitBadgeLeft {
    left: 302px;
    border-color: rgba(56, 189, 248, 0.55);
    color: var(--cyan);
  }
  #splitBadgeRight {
    right: 14px;
    border-color: rgba(52, 211, 153, 0.55);
    color: var(--green);
  }

  #compareSliderBar {
    position: fixed;
    bottom: 12px;
    left: 50%;
    transform: translateX(-50%);
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 7px 14px;
    min-width: 420px;
    max-width: calc(100dvw - 24px);
    background: var(--hud-bg);
    backdrop-filter: blur(12px);
    border: 1px solid var(--border);
    border-radius: 999px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    z-index: 20;
  }
  #compareSliderBar .lbl-a { font-size: 10.4px; font-weight: 700; color: var(--cyan); white-space: nowrap; }
  #compareSliderBar .lbl-b { font-size: 10.4px; font-weight: 700; color: var(--green); white-space: nowrap; }
  #splitRangeSlider { flex: 1; }
  #splitRangeVal {
    font-size: 10.6px;
    font-weight: 700;
    color: var(--accent-hi);
    min-width: 62px;
    text-align: center;
    font-variant-numeric: tabular-nums;
  }

  .err-banner {
    position: fixed;
    bottom: 58px;
    left: 50%;
    transform: translateX(-50%);
    z-index: 30;
    background: rgba(185, 28, 28, 0.94);
    color: #ffffff;
    padding: 8px 14px;
    border-radius: 8px;
    font-weight: 600;
  }

  @media (max-width: 980px) {
    #splitBadgeLeft { left: 12px; top: auto; bottom: 58px; }
    #splitBadgeRight { right: 12px; top: auto; bottom: 58px; }
    #compareSliderBar { min-width: 290px; }
  }
  @media (forced-colors: active) {
    .top-bar, .hud-panel, .ctrl-btn, .top-pill, .stat-box, .metrics-card, #compareSliderBar {
      border: 1px solid CanvasText;
    }
    .top-pill.active, .ctrl-btn.active {
      outline: 2px solid Highlight;
    }
  }
</style>
</head>
<body>
<canvas id="glCanvas"></canvas>
<canvas id="labelCanvas" __LABEL_CANVAS_HIDDEN__></canvas>

<div class="top-bar" role="toolbar" aria-label="Viewer Controls and Camera Presets">
  __TOPBAR_HTML__
</div>

<div id="splitOverlay" __SPLIT_HIDDEN__>
  <div id="splitLine"></div>
  <button type="button" id="splitHandle" aria-label="Drag split screen divider">&harr; 50% | 50%</button>
  <div class="split-badge" id="splitBadgeLeft">&#9668; Brush 800&times;800 Seed</div>
  <div class="split-badge" id="splitBadgeRight">Brush 800 + V5_DCA SH2 &#9658;</div>
</div>

<div id="compareSliderBar" __SPLIT_HIDDEN__>
  <label for="splitRangeSlider" class="lbl-a">Seed (800px)</label>
  <input type="range" class="styled-range" id="splitRangeSlider" min="0" max="100" step="1" value="50" aria-label="Split comparison slider">
  <span id="splitRangeVal">50% | 50%</span>
  <span class="lbl-b">V5_DCA SH2</span>
</div>

<aside class="hud-panel" id="hudPanel">
  <div class="hud-header">
    <span class="hud-title" id="hudTitle">__HUD_TITLE__</span>
    <button class="hud-collapse-btn" id="collapseBtn" type="button" aria-expanded="true">Hide</button>
  </div>
  <div class="hud-body" id="hudBody">
    <div class="hud-sub" id="hudSub">__HUD_SUB__</div>

    <div class="stats-grid">
      <div class="stat-box"><div class="stat-k" id="kSplats">__STAT_SPLATS_LBL__</div><div class="stat-v gold" id="statSplats">0</div></div>
      <div class="stat-box"><div class="stat-k" id="kOpt">__STAT_OPT_LBL__</div><div class="stat-v hi" id="statSteps">0</div></div>
      <div class="stat-box"><div class="stat-k">PSNR (@800px)</div><div class="stat-v cyan" id="statPsnr">0.00 dB</div></div>
      <div class="stat-box"><div class="stat-k">FPS / Sort</div><div class="stat-v" id="statFps">60 FPS</div></div>
    </div>

    <div class="metrics-card" id="metricsCard"></div>

    <div id="splitQuickRow" class="btn-row" __SPLIT_HIDDEN__>
      <button type="button" class="ctrl-btn" data-split="0.25">25% | 75%</button>
      <button type="button" class="ctrl-btn active" data-split="0.50">50% | 50%</button>
      <button type="button" class="ctrl-btn" data-split="0.75">75% | 25%</button>
    </div>

    <div id="camControlBlock" class="cam-block" __CAM_HIDDEN__>
      <label class="chk-row">
        <input id="camToggleChk" type="checkbox" checked />
        <span id="camCountLbl">50 Camera Frustums</span>
      </label>
      <div class="cam-legend">
        <span><span class="cam-dot" style="background:#14b8a6"></span><span id="fullCamLbl">30 Full</span></span>
        <span><span class="cam-dot" style="background:#f59e0b"></span><span id="closeCamLbl">20 Close-up</span></span>
      </div>
      <div class="btn-row">
        <button type="button" class="ctrl-btn" id="btnCamRays">Rays</button>
        <button type="button" class="ctrl-btn" id="btnCamLabels">Labels</button>
      </div>
      <div class="slider-block" style="padding:4px 6px;">
        <div class="slider-head">
          <label for="camSizeSlider">Cam Frustum Scale</label>
          <span class="slider-val" id="camSizeVal">1.00&times;</span>
        </div>
        <input type="range" class="styled-range" id="camSizeSlider" min="0.30" max="2.00" step="0.05" value="1.00">
      </div>
      <div class="cam-nav-row">
        <button type="button" class="ctrl-btn" id="btnPrevCam" style="flex:0 0 auto;">&#9664;</button>
        <select id="camSelect" class="cam-select" aria-label="Jump to registered camera">
          <option value="-1">Jump to Camera...</option>
        </select>
        <button type="button" class="ctrl-btn" id="btnNextCam" style="flex:0 0 auto;">&#9654;</button>
      </div>
    </div>

    <div class="sec-lbl">Render Mode &amp; Splat Scale</div>
    <div class="btn-row">
      <button type="button" class="ctrl-btn active" id="modeEwa">3DGS EWA</button>
      <button type="button" class="ctrl-btn" id="modePoints">Centers</button>
      <button type="button" class="ctrl-btn" id="modeRings">Rings</button>
    </div>
    <div class="slider-block">
      <div class="slider-head">
        <label for="splatScaleSlider">Splat Scale</label>
        <span class="slider-val" id="splatScaleVal">1.00&times;</span>
      </div>
      <input type="range" class="styled-range" id="splatScaleSlider" min="0.15" max="1.50" step="0.05" value="1.00">
    </div>

    <div class="sec-lbl">SH Lighting &amp; Background</div>
    <div class="btn-row">
      <button type="button" class="ctrl-btn active" id="btnShToggle">SH2 View-Dep</button>
      <button type="button" class="ctrl-btn" id="btnSpin">Auto Spin</button>
      <button type="button" class="ctrl-btn" id="bgToggleBtn">Dark Studio</button>
    </div>

    <div class="hud-foot">
      <span id="liveSplats">0 splats</span>
      <span id="liveGl">GL OK</span>
    </div>
    <div class="hint">
      L-Drag: Orbit &middot; R-Drag / Shift: Pan &middot; Wheel: Zoom
    </div>
  </div>
</aside>

<div class="err-banner" id="errBanner" hidden></div>

<script id="viewer-payload" type="application/json">__PAYLOAD_JSON__</script>
<script>
(() => {
  "use strict";

  const PAYLOAD = JSON.parse(document.getElementById("viewer-payload").textContent);
  const SINGLE_MODE_ONLY = Boolean(PAYLOAD.singleMode);
  const MODEL_A_META = PAYLOAD.modelA.meta;
  const MODEL_B_META = PAYLOAD.modelB.meta;
  const COMPARISON_METRICS = PAYLOAD.metrics;
  const PRESETS = PAYLOAD.presets;
  const BOUNDS = PAYLOAD.bounds;
  const CAPTURE_CAMERAS = PAYLOAD.cameras || [];

  const canvas = document.getElementById("glCanvas");
  const labelCanvas = document.getElementById("labelCanvas");
  const labelCtx = labelCanvas ? labelCanvas.getContext("2d") : null;
  const errBanner = document.getElementById("errBanner");

  function showError(msg) {
    errBanner.textContent = msg;
    errBanner.hidden = false;
  }

  const gl = canvas.getContext("webgl2", {
    antialias: false,
    alpha: false,
    premultipliedAlpha: true,
    preserveDrawingBuffer: true,
    powerPreference: "high-performance"
  });
  if (!gl) {
    showError("WebGL 2.0 is unavailable in this browser.");
    return;
  }
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

  function b64ToUint8(b64) {
    if (!b64) return new Uint8Array(0);
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  const SPLAT_VS = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec2 aCorner;
layout(location = 1) in uint aSplatId;

uniform sampler2D uTexPos;
uniform sampler2D uTexCovA;
uniform sampler2D uTexCovB;
uniform sampler2D uTexColor;
uniform sampler2D uTexSh;

uniform mat4 uView;
uniform mat4 uProj;
uniform vec3 uEye;
uniform vec2 uViewport;
uniform vec2 uFocal;
uniform mat3 u_align_inv;
uniform float u_cov_scale;
uniform float uSplatScale;
uniform int uRenderMode;
uniform int uUseSh;
uniform int uShDegree;
uniform int uShShift;
uniform float uSh1Scale;
uniform float uSh2Scale;
uniform float uDpr;

out vec4 vColor;
out vec2 vUvStd;

const float C1 = 0.4886025119029199;
const float C2_0 = 1.0925484305920792;
const float C2_1 = -1.0925484305920792;
const float C2_2 = 0.31539156525252005;
const float C2_3 = -1.0925484305920792;
const float C2_4 = 0.5462742152960396;

vec4 fetchSh4(int id, int k) {
  int idx = (id << uShShift) + k;
  ivec2 stc = ivec2(idx & 2047, idx >> 11);
  return (texelFetch(uTexSh, stc, 0) * 255.0 - 128.0) / 127.0;
}

void main() {
  int id = int(aSplatId);
  ivec2 tc = ivec2(id & 2047, id >> 11);

  vec4 posData = texelFetch(uTexPos, tc, 0);
  vec3 pos = posData.xyz;
  vec4 pCamGl = uView * vec4(pos, 1.0);
  float z = -pCamGl.z;
  if (z <= 0.12) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  vec4 baseCol = texelFetch(uTexColor, tc, 0);
  if (baseCol.a < (1.0 / 255.0)) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  vec4 clipCenter = uProj * pCamGl;
  vec2 ndcCenter = clipCenter.xy / clipCenter.w;

  vec2 uvStd = 3.0 * aCorner;
  vUvStd = uvStd;

  vec3 rgb = baseCol.rgb;
  if (uUseSh == 1 && uShDegree >= 1) {
    vec3 dir = normalize(u_align_inv * normalize(pos - uEye));
    vec4 b0 = fetchSh4(id, 0);
    vec4 b1 = fetchSh4(id, 1);
    vec4 b2 = fetchSh4(id, 2);
    vec3 k0 = vec3(b0.x, b0.y, b0.z) * uSh1Scale;
    vec3 k1 = vec3(b0.w, b1.x, b1.y) * uSh1Scale;
    vec3 k2 = vec3(b1.z, b1.w, b2.x) * uSh1Scale;
    rgb += C1 * (-dir.y * k0 + dir.z * k1 - dir.x * k2);

    if (uShDegree >= 2) {
      vec4 b3 = fetchSh4(id, 3);
      vec4 b4 = fetchSh4(id, 4);
      vec4 b5 = fetchSh4(id, 5);
      vec3 c0 = vec3(b2.y, b2.z, b2.w) * uSh2Scale;
      vec3 c1 = vec3(b3.x, b3.y, b3.z) * uSh2Scale;
      vec3 c2 = vec3(b3.w, b4.x, b4.y) * uSh2Scale;
      vec3 c3 = vec3(b4.z, b4.w, b5.x) * uSh2Scale;
      vec3 c4 = vec3(b5.y, b5.z, b5.w) * uSh2Scale;
      float xx = dir.x * dir.x;
      float yy = dir.y * dir.y;
      float zz = dir.z * dir.z;
      rgb += C2_0 * (dir.x * dir.y) * c0
           + C2_1 * (dir.y * dir.z) * c1
           + C2_2 * (2.0 * zz - xx - yy) * c2
           + C2_3 * (dir.x * dir.z) * c3
           + C2_4 * (xx - yy) * c4;
    }
    rgb = max(rgb, vec3(0.0));
  }
  vColor = vec4(rgb, baseCol.a);

  if (uRenderMode == 1) {
    float rPx = max(1.4, 2.5 * uSplatScale) * uDpr;
    vec2 ndcOff = (aCorner * rPx) * (2.0 / uViewport);
    if (abs(ndcCenter.x) > 1.05 || abs(ndcCenter.y) > 1.05) {
      gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
      return;
    }
    gl_Position = vec4(ndcCenter + ndcOff, 0.0, 1.0);
    return;
  }

  float invCovScale = 1.0 / max(u_cov_scale, 1.0);
  vec4 covA = texelFetch(uTexCovA, tc, 0) * invCovScale;
  vec4 covB = texelFetch(uTexCovB, tc, 0) * invCovScale;
  float s2 = uSplatScale * uSplatScale;
  mat3 cov3d = mat3(
    covA.x, covA.y, covA.z,
    covA.y, covA.w, covB.x,
    covA.z, covB.x, covB.y
  ) * s2;

  float invZ = 1.0 / z;
  float invZ2 = invZ * invZ;
  float limX = 1.3 * (0.5 * uViewport.x / uFocal.x);
  float limY = 1.3 * (0.5 * uViewport.y / uFocal.y);
  float tx = clamp(pCamGl.x * invZ, -limX, limX) * z;
  float ty = clamp(pCamGl.y * invZ, -limY, limY) * z;

  mat3 J = mat3(
    uFocal.x * invZ, 0.0, 0.0,
    0.0, uFocal.y * invZ, 0.0,
    uFocal.x * tx * invZ2, uFocal.y * ty * invZ2, 0.0
  );
  mat3 W = mat3(uView);
  mat3 T = J * W;
  mat3 cov2d = T * cov3d * transpose(T);

  float a = cov2d[0][0] + 0.3;
  float b = cov2d[0][1];
  float c = cov2d[1][1] + 0.3;
  float det = a * c - b * b;
  if (det <= 1e-6) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  float mid = 0.5 * (a + c);
  float halfDiff = 0.5 * (a - c);
  float disc = sqrt(max(0.0, halfDiff * halfDiff + b * b));
  float lambda1 = mid + disc;
  float lambda2 = max(0.1, mid - disc);

  vec2 v1;
  if (abs(b) < 1e-7 && abs(a - c) < 1e-7) {
    v1 = vec2(1.0, 0.0);
  } else if (a >= c) {
    v1 = normalize(vec2(lambda1 - c, b));
  } else {
    v1 = normalize(vec2(b, lambda1 - a));
  }
  vec2 v2 = vec2(-v1.y, v1.x);

  float maxSigma = 1024.0 * uDpr / 3.0;
  float sig1 = min(sqrt(lambda1), maxSigma);
  float sig2 = min(sqrt(lambda2), maxSigma);

  vec2 pxOffset = v1 * (uvStd.x * sig1) + v2 * (uvStd.y * sig2);
  vec2 ndcOff = pxOffset * (2.0 / uViewport);

  vec2 maxExtentNdc = (abs(v1) * (3.0 * sig1) + abs(v2) * (3.0 * sig2)) * (2.0 / uViewport);
  if (ndcCenter.x + maxExtentNdc.x < -1.05 || ndcCenter.x - maxExtentNdc.x > 1.05 ||
      ndcCenter.y + maxExtentNdc.y < -1.05 || ndcCenter.y - maxExtentNdc.y > 1.05) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  gl_Position = vec4(ndcCenter + ndcOff, 0.0, 1.0);
}
`;

  const SPLAT_FS = `#version 300 es
precision highp float;
precision highp int;

uniform int uRenderMode;
in vec4 vColor;
in vec2 vUvStd;
out vec4 outColor;

void main() {
  if (uRenderMode == 1) {
    float r2 = dot(vUvStd, vUvStd);
    if (r2 > 9.0) discard;
    float alpha = min(0.98, max(0.38, vColor.a));
    outColor = vec4(vColor.rgb * alpha, alpha);
    return;
  }

  if (uRenderMode == 2) {
    float r = length(vUvStd);
    if (r > 3.0) discard;
    float ring = smoothstep(0.34, 0.0, abs(r - 1.85));
    float fill = 0.20 * exp(-0.5 * r * r);
    float alpha = min(0.98, max(vColor.a * fill, 0.88 * ring));
    if (alpha < (1.0 / 255.0)) discard;
    vec3 col = mix(vColor.rgb, vec3(1.0, 0.86, 0.30), ring * 0.55);
    outColor = vec4(col * alpha, alpha);
    return;
  }

  float A = -0.5 * dot(vUvStd, vUvStd);
  if (A < -4.5) discard;
  float alpha = min(0.99, vColor.a * exp(A));
  if (alpha < (1.0 / 255.0)) discard;
  outColor = vec4(vColor.rgb * alpha, alpha);
}
`;

  const CAM_VS = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aCol;

uniform mat4 uView;
uniform mat4 uProj;
uniform float uPointSize;

out vec4 vCol;

void main() {
  gl_Position = uProj * (uView * vec4(aPos, 1.0));
  gl_PointSize = uPointSize;
  vCol = aCol;
}
`;

  const CAM_FS = `#version 300 es
precision highp float;
precision highp int;

in vec4 vCol;
out vec4 outColor;

void main() {
  outColor = vCol;
}
`;

  function compileShader(type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      throw new Error("Shader compile error: " + gl.getShaderInfoLog(sh));
    }
    return sh;
  }

  function linkProgram(vsSrc, fsSrc) {
    const p = gl.createProgram();
    gl.attachShader(p, compileShader(gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(p, compileShader(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      throw new Error("Program link error: " + gl.getProgramInfoLog(p));
    }
    return p;
  }

  let splatProg;
  let camProg = null;
  try {
    splatProg = linkProgram(SPLAT_VS, SPLAT_FS);
    if (SINGLE_MODE_ONLY) {
      camProg = linkProgram(CAM_VS, CAM_FS);
    }
  } catch (err) {
    showError(String(err));
    return;
  }

  const uLoc = {
    uTexPos: gl.getUniformLocation(splatProg, "uTexPos"),
    uTexCovA: gl.getUniformLocation(splatProg, "uTexCovA"),
    uTexCovB: gl.getUniformLocation(splatProg, "uTexCovB"),
    uTexColor: gl.getUniformLocation(splatProg, "uTexColor"),
    uTexSh: gl.getUniformLocation(splatProg, "uTexSh"),
    uView: gl.getUniformLocation(splatProg, "uView"),
    uProj: gl.getUniformLocation(splatProg, "uProj"),
    uEye: gl.getUniformLocation(splatProg, "uEye"),
    uViewport: gl.getUniformLocation(splatProg, "uViewport"),
    uFocal: gl.getUniformLocation(splatProg, "uFocal"),
    u_align_inv: gl.getUniformLocation(splatProg, "u_align_inv"),
    u_cov_scale: gl.getUniformLocation(splatProg, "u_cov_scale"),
    uSplatScale: gl.getUniformLocation(splatProg, "uSplatScale"),
    uRenderMode: gl.getUniformLocation(splatProg, "uRenderMode"),
    uUseSh: gl.getUniformLocation(splatProg, "uUseSh"),
    uShDegree: gl.getUniformLocation(splatProg, "uShDegree"),
    uShShift: gl.getUniformLocation(splatProg, "uShShift"),
    uSh1Scale: gl.getUniformLocation(splatProg, "uSh1Scale"),
    uSh2Scale: gl.getUniformLocation(splatProg, "uSh2Scale"),
    uDpr: gl.getUniformLocation(splatProg, "uDpr")
  };

  const camLoc = camProg ? {
    uView: gl.getUniformLocation(camProg, "uView"),
    uProj: gl.getUniformLocation(camProg, "uProj"),
    uPointSize: gl.getUniformLocation(camProg, "uPointSize")
  } : null;

  const TEX_W = 2048;
  const sharedCornerBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, sharedCornerBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);

  function makeTex2D(internalFmt, w, h, fmt, type, data) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, w, h, 0, fmt, type, data);
    return tex;
  }

  function createGpuModel(pack) {
    const meta = pack.meta;
    const posBytes = b64ToUint8(pack.b64Pos);
    const posF32 = new Float32Array(posBytes.buffer, posBytes.byteOffset, posBytes.byteLength / 4);
    const n = (posF32.length / 3) | 0;

    const covBytes = b64ToUint8(pack.b64Cov);
    const covU16 = new Uint16Array(covBytes.buffer, covBytes.byteOffset, covBytes.byteLength / 2);
    const rgbaU8 = b64ToUint8(pack.b64Rgba);
    const sh1U8 = b64ToUint8(pack.b64Sh1);
    const sh2U8 = b64ToUint8(pack.b64Sh2);

    const hasSh1 = sh1U8.length >= n * 9 && (meta.shDegree || 0) >= 1;
    const hasSh2 = hasSh1 && sh2U8.length >= n * 15 && (meta.shDegree || 0) >= 2;
    const shDegree = hasSh2 ? 2 : (hasSh1 ? 1 : 0);
    const shShift = shDegree === 2 ? 3 : (shDegree === 1 ? 2 : 0);
    const texelsPerSplat = 1 << shShift;

    const texH = Math.max(1, Math.ceil(Math.max(1, n) / TEX_W));
    const texelTotal = TEX_W * texH;
    const shTexW = shDegree > 0 ? TEX_W : 4;
    const shTexH = shDegree > 0 ? Math.max(1, Math.ceil((Math.max(1, n) * texelsPerSplat) / TEX_W)) : 1;

    const tPos = new Float32Array(texelTotal * 4);
    const tCovA = new Uint16Array(texelTotal * 4);
    const tCovB = new Uint16Array(texelTotal * 4);
    const tCol = new Uint8Array(texelTotal * 4);
    const tSh = new Uint8Array(shTexW * shTexH * 4);
    tSh.fill(128);

    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const i4 = i * 4;
      const i6 = i * 6;
      tPos[i4] = posF32[i3];
      tPos[i4 + 1] = posF32[i3 + 1];
      tPos[i4 + 2] = posF32[i3 + 2];
      tPos[i4 + 3] = 1.0;

      tCovA[i4] = covU16[i6];
      tCovA[i4 + 1] = covU16[i6 + 1];
      tCovA[i4 + 2] = covU16[i6 + 2];
      tCovA[i4 + 3] = covU16[i6 + 3];
      tCovB[i4] = covU16[i6 + 4];
      tCovB[i4 + 1] = covU16[i6 + 5];

      tCol[i4] = rgbaU8[i4];
      tCol[i4 + 1] = rgbaU8[i4 + 1];
      tCol[i4 + 2] = rgbaU8[i4 + 2];
      tCol[i4 + 3] = rgbaU8[i4 + 3];
    }

    if (shDegree >= 1) {
      const sh1I8 = new Int8Array(sh1U8.buffer, sh1U8.byteOffset, sh1U8.byteLength);
      const sh2I8 = hasSh2 ? new Int8Array(sh2U8.buffer, sh2U8.byteOffset, sh2U8.byteLength) : null;
      const byteStride = texelsPerSplat * 4;
      for (let i = 0; i < n; i++) {
        const base = i * byteStride;
        const s1 = i * 9;
        for (let k = 0; k < 9; k++) tSh[base + k] = (sh1I8[s1 + k] + 128) & 0xff;
        if (sh2I8) {
          const s2 = i * 15;
          for (let k = 0; k < 15; k++) tSh[base + 9 + k] = (sh2I8[s2 + k] + 128) & 0xff;
        }
      }
    }

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, sharedCornerBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    const idBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, idBuf);
    gl.bufferData(gl.ARRAY_BUFFER, Math.max(4, n * 4), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.bindVertexArray(null);

    const depthBuf = new ArrayBuffer(Math.max(4, n * 4));
    return {
      meta: meta,
      splatCount: n,
      vao: vao,
      idBuf: idBuf,
      texPos: makeTex2D(gl.RGBA32F, TEX_W, texH, gl.RGBA, gl.FLOAT, tPos),
      texCovA: makeTex2D(gl.RGBA16F, TEX_W, texH, gl.RGBA, gl.HALF_FLOAT, tCovA),
      texCovB: makeTex2D(gl.RGBA16F, TEX_W, texH, gl.RGBA, gl.HALF_FLOAT, tCovB),
      texCol: makeTex2D(gl.RGBA8, TEX_W, texH, gl.RGBA, gl.UNSIGNED_BYTE, tCol),
      texSh: makeTex2D(gl.RGBA8, shTexW, shTexH, gl.RGBA, gl.UNSIGNED_BYTE, tSh),
      covScale: meta.covScale || 1.0,
      alignInv: new Float32Array(meta.alignInvColMajor || [1, 0, 0, 0, 1, 0, 0, 0, 1]),
      shDegree: shDegree,
      shShift: shShift,
      sh1Scale: meta.sh1Scale || 0.0,
      sh2Scale: meta.sh2Scale || 0.0,
      posCpu: posF32,
      sortDepthF32: new Float32Array(depthBuf),
      sortDepthU32: new Uint32Array(depthBuf),
      sortKeysA: new Uint32Array(n),
      sortKeysB: new Uint32Array(n),
      sortIdxA: new Uint32Array(n),
      sortIdxB: new Uint32Array(n),
      activeCount: 0,
      dirtySort: true
    };
  }

  const radixCounts = new Int32Array(65536);

  function sortModelBackToFront(model, viewMat) {
    const t0 = performance.now();
    const n = model.splatCount;
    if (n <= 0) {
      model.activeCount = 0;
      model.dirtySort = false;
      return 0;
    }
    const pos = model.posCpu;
    const depthF32 = model.sortDepthF32;
    const depthU32 = model.sortDepthU32;
    const keysA = model.sortKeysA;
    const keysB = model.sortKeysB;
    const idxA = model.sortIdxA;
    const idxB = model.sortIdxB;

    const vx = -viewMat[2];
    const vy = -viewMat[6];
    const vz = -viewMat[10];
    const vw = -viewMat[14];

    let m = 0;
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const d = vx * pos[i3] + vy * pos[i3 + 1] + vz * pos[i3 + 2] + vw;
      if (d > 0.10) {
        depthF32[m] = d;
        idxA[m] = i;
        m++;
      }
    }
    model.activeCount = m;
    model.dirtySort = false;
    if (m === 0) return performance.now() - t0;

    for (let i = 0; i < m; i++) keysA[i] = (~depthU32[i]) >>> 0;

    radixCounts.fill(0);
    for (let i = 0; i < m; i++) radixCounts[keysA[i] & 0xffff]++;
    let sum = 0;
    for (let b = 0; b < 65536; b++) {
      const c = radixCounts[b];
      radixCounts[b] = sum;
      sum += c;
    }
    for (let i = 0; i < m; i++) {
      const k = keysA[i];
      const dst = radixCounts[k & 0xffff]++;
      keysB[dst] = k;
      idxB[dst] = idxA[i];
    }

    radixCounts.fill(0);
    for (let i = 0; i < m; i++) radixCounts[(keysB[i] >>> 16) & 0xffff]++;
    sum = 0;
    for (let b = 0; b < 65536; b++) {
      const c = radixCounts[b];
      radixCounts[b] = sum;
      sum += c;
    }
    for (let i = 0; i < m; i++) {
      const k = keysB[i];
      const dst = radixCounts[(k >>> 16) & 0xffff]++;
      idxA[dst] = idxB[i];
    }

    gl.bindBuffer(gl.ARRAY_BUFFER, model.idBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, idxA.subarray(0, m));
    return performance.now() - t0;
  }

  const modelB = createGpuModel(PAYLOAD.modelB);
  const modelA = SINGLE_MODE_ONLY ? modelB : createGpuModel(PAYLOAD.modelA);

  // Camera frustums state (used in standalone 50-camera viewer)
  let showCamOverlay = SINGLE_MODE_ONLY;
  let showCamRays = false;
  let showCamLabels = false;
  let camFrustumScale = 1.0;
  let selectedCamIdx = -1;
  let camLineVertCount = 0;
  let camPtVertCount = 0;
  let camGeomDirty = SINGLE_MODE_ONLY;

  const camLineVao = camProg ? gl.createVertexArray() : null;
  const camLinePosBuf = camProg ? gl.createBuffer() : null;
  const camLineColBuf = camProg ? gl.createBuffer() : null;
  const camPtVao = camProg ? gl.createVertexArray() : null;
  const camPtPosBuf = camProg ? gl.createBuffer() : null;
  const camPtColBuf = camProg ? gl.createBuffer() : null;

  if (camProg) {
    gl.bindVertexArray(camLineVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, camLinePosBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, camLineColBuf);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);

    gl.bindVertexArray(camPtVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, camPtPosBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, camPtColBuf);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
  }

  function rebuildCameraBuffers() {
    if (!camProg) return;
    camGeomDirty = false;
    const linePos = [];
    const lineCol = [];
    const ptPos = [];
    const ptCol = [];
    const teal = [0.078, 0.722, 0.651];
    const amber = [0.961, 0.620, 0.043];
    const tgt = BOUNDS.center || [0, 0, 0];

    function pushSeg(a, b, r, g, bl, al) {
      linePos.push(a[0], a[1], a[2], b[0], b[1], b[2]);
      lineCol.push(r, g, bl, al, r, g, bl, al);
    }

    for (let i = 0; i < CAPTURE_CAMERAS.length; i++) {
      const c = CAPTURE_CAMERAS[i];
      const isSel = (i === selectedCamIdx);
      const baseRgb = c.isClose ? amber : teal;
      const cr = isSel ? 1.0 : baseRgb[0];
      const cg = isSel ? 0.94 : baseRgb[1];
      const cb = isSel ? 0.62 : baseRgb[2];
      const ca = isSel ? 1.0 : 0.92;

      const e = c.eye;
      ptPos.push(e[0], e[1], e[2]);
      ptCol.push(cr, cg, cb, ca);

      const depth = (c.isClose ? 0.58 : 0.90) * camFrustumScale;
      const halfH = depth * Math.tan((c.fovY * 0.5) * Math.PI / 180.0);
      const halfW = halfH * (c.aspect || 1.0);

      const cx = e[0] + c.fwd[0] * depth;
      const cy = e[1] + c.fwd[1] * depth;
      const cz = e[2] + c.fwd[2] * depth;

      const rx = c.right[0] * halfW, ry = c.right[1] * halfW, rz = c.right[2] * halfW;
      const ux = c.up[0] * halfH,    uy = c.up[1] * halfH,    uz = c.up[2] * halfH;

      const tl = [cx - rx + ux, cy - ry + uy, cz - rz + uz];
      const tr = [cx + rx + ux, cy + ry + uy, cz + rz + uz];
      const br = [cx + rx - ux, cy + ry - uy, cz + rz - uz];
      const bl = [cx - rx - ux, cy - ry - uy, cz - rz - uz];

      pushSeg(e, tl, cr, cg, cb, ca);
      pushSeg(e, tr, cr, cg, cb, ca);
      pushSeg(e, br, cr, cg, cb, ca);
      pushSeg(e, bl, cr, cg, cb, ca);
      pushSeg(tl, tr, cr, cg, cb, ca);
      pushSeg(tr, br, cr, cg, cb, ca);
      pushSeg(br, bl, cr, cg, cb, ca);
      pushSeg(bl, tl, cr, cg, cb, ca);

      const upTip = [
        cx + c.up[0] * (halfH * 1.42),
        cy + c.up[1] * (halfH * 1.42),
        cz + c.up[2] * (halfH * 1.42)
      ];
      pushSeg(tl, upTip, cr, cg, cb, ca);
      pushSeg(tr, upTip, cr, cg, cb, ca);

      if (showCamRays) {
        const distToCtr = Math.hypot(tgt[0] - e[0], tgt[1] - e[1], tgt[2] - e[2]);
        const rayLen = isSel ? distToCtr : Math.min(distToCtr * 0.78, depth + 2.5);
        pushSeg(
          e,
          [e[0] + c.fwd[0] * rayLen, e[1] + c.fwd[1] * rayLen, e[2] + c.fwd[2] * rayLen],
          cr, cg, cb, isSel ? 0.90 : 0.24
        );
      }
    }

    camLineVertCount = (linePos.length / 3) | 0;
    camPtVertCount = (ptPos.length / 3) | 0;

    gl.bindBuffer(gl.ARRAY_BUFFER, camLinePosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(linePos), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, camLineColBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lineCol), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, camPtPosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(ptPos), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, camPtColBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(ptCol), gl.STATIC_DRAW);
  }

  function drawCameraOverlay(view, proj, dpr) {
    if (!camProg || !showCamOverlay) return;
    if (camGeomDirty) rebuildCameraBuffers();
    if (camLineVertCount <= 0 && camPtVertCount <= 0) return;

    gl.useProgram(camProg);
    gl.uniformMatrix4fv(camLoc.uView, false, view);
    gl.uniformMatrix4fv(camLoc.uProj, false, proj);
    gl.uniform1f(camLoc.uPointSize, 6.5 * dpr);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    if (camLineVertCount > 0) {
      gl.bindVertexArray(camLineVao);
      gl.drawArrays(gl.LINES, 0, camLineVertCount);
    }
    if (camPtVertCount > 0) {
      gl.bindVertexArray(camPtVao);
      gl.drawArrays(gl.POINTS, 0, camPtVertCount);
    }
    gl.bindVertexArray(null);
    gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  function drawCameraLabels(view, proj, cssW, cssH, dpr) {
    if (!labelCanvas || !labelCtx) return;
    const pxW = Math.max(1, Math.round(cssW * dpr));
    const pxH = Math.max(1, Math.round(cssH * dpr));
    if (labelCanvas.width !== pxW || labelCanvas.height !== pxH) {
      labelCanvas.width = pxW;
      labelCanvas.height = pxH;
    }
    labelCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    labelCtx.clearRect(0, 0, cssW, cssH);
    if (!SINGLE_MODE_ONLY || !showCamOverlay || !showCamLabels) return;

    labelCtx.font = "600 9.5px 'Segoe UI', sans-serif";
    labelCtx.textAlign = "center";
    labelCtx.textBaseline = "middle";

    for (let i = 0; i < CAPTURE_CAMERAS.length; i++) {
      const c = CAPTURE_CAMERAS[i];
      const ex = c.eye[0], ey = c.eye[1], ez = c.eye[2];
      const vx = view[0] * ex + view[4] * ey + view[8] * ez + view[12];
      const vy = view[1] * ex + view[5] * ey + view[9] * ez + view[13];
      const vz = view[2] * ex + view[6] * ey + view[10] * ez + view[14];
      if (-vz <= 0.25) continue;

      const cx = proj[0] * vx + proj[4] * vy + proj[8] * vz + proj[12];
      const cy = proj[1] * vx + proj[5] * vy + proj[9] * vz + proj[13];
      const cw = proj[3] * vx + proj[7] * vy + proj[11] * vz + proj[15];
      if (cw <= 1e-4) continue;

      const ndcX = cx / cw;
      const ndcY = cy / cw;
      if (ndcX < -1.0 || ndcX > 1.0 || ndcY < -1.0 || ndcY > 1.0) continue;

      const sx = (ndcX * 0.5 + 0.5) * cssW;
      const sy = (-ndcY * 0.5 + 0.5) * cssH - 11;
      const isSel = (i === selectedCamIdx);
      labelCtx.fillStyle = isSel ? "rgba(245, 183, 0, 0.92)" : "rgba(11, 15, 23, 0.78)";
      labelCtx.fillRect(sx - 14, sy - 6.5, 28, 13);
      labelCtx.strokeStyle = isSel ? "#fff6d6" : (c.isClose ? "#f59e0b" : "#14b8a6");
      labelCtx.lineWidth = isSel ? 1.4 : 0.9;
      labelCtx.strokeRect(sx - 14, sy - 6.5, 28, 13);
      labelCtx.fillStyle = isSel ? "#0b0f17" : "#f1f5f9";
      labelCtx.fillText(c.code, sx, sy + 0.5);
    }
  }

  function mat4Perspective(fovYRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovYRad * 0.5);
    const nf = 1.0 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0
    ]);
  }

  function mat4LookAt(eye, target, up) {
    let fx = target[0] - eye[0];
    let fy = target[1] - eye[1];
    let fz = target[2] - eye[2];
    const fl = Math.hypot(fx, fy, fz) || 1;
    fx /= fl; fy /= fl; fz /= fl;

    let sx = fy * up[2] - fz * up[1];
    let sy = fz * up[0] - fx * up[2];
    let sz = fx * up[1] - fy * up[0];
    const sl = Math.hypot(sx, sy, sz);
    if (sl < 1e-5) { sx = 1; sy = 0; sz = 0; }
    else { sx /= sl; sy /= sl; sz /= sl; }

    const ux = sy * fz - sz * fy;
    const uy = sz * fx - sx * fz;
    const uz = sx * fy - sy * fx;

    return new Float32Array([
      sx, ux, -fx, 0,
      sy, uy, -fy, 0,
      sz, uz, -fz, 0,
      -(sx * eye[0] + sy * eye[1] + sz * eye[2]),
      -(ux * eye[0] + uy * eye[1] + uz * eye[2]),
      (fx * eye[0] + fy * eye[1] + fz * eye[2]),
      1
    ]);
  }

  const state = {
    viewMode: SINGLE_MODE_ONLY ? "B" : "split",
    splitRatio: 0.50,
    preset: "iso",
    renderMode: 0,
    splatScale: 1.0,
    useSh: true,
    autoSpin: false,
    bgMode: "dark",
    clearBg: [0.047, 0.063, 0.094],
    dpr: 1.0,
    fps: 60.0,
    lastSortMs: 0.0,
    camTarget: PRESETS.iso.target.slice(),
    camAzim: PRESETS.iso.azim,
    camElev: PRESETS.iso.elev,
    camDist: PRESETS.iso.dist,
    camFovDeg: PRESETS.iso.fovY
  };

  function markBothDirty() {
    modelA.dirtySort = true;
    modelB.dirtySort = true;
  }

  function drawModel(model, view, proj, eye, fx, fy) {
    if (model.activeCount <= 0) return;
    gl.useProgram(splatProg);

    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, model.texPos);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, model.texCovA);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, model.texCovB);
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, model.texCol);
    gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, model.texSh);

    gl.uniform1i(uLoc.uTexPos, 0);
    gl.uniform1i(uLoc.uTexCovA, 1);
    gl.uniform1i(uLoc.uTexCovB, 2);
    gl.uniform1i(uLoc.uTexColor, 3);
    gl.uniform1i(uLoc.uTexSh, 4);

    gl.uniformMatrix4fv(uLoc.uView, false, view);
    gl.uniformMatrix4fv(uLoc.uProj, false, proj);
    gl.uniform3fv(uLoc.uEye, eye);
    gl.uniform2f(uLoc.uViewport, canvas.width, canvas.height);
    gl.uniform2f(uLoc.uFocal, fx, fy);
    gl.uniformMatrix3fv(uLoc.u_align_inv, false, model.alignInv);
    gl.uniform1f(uLoc.u_cov_scale, model.covScale);
    gl.uniform1f(uLoc.uSplatScale, state.splatScale);
    gl.uniform1i(uLoc.uRenderMode, state.renderMode);
    gl.uniform1i(uLoc.uUseSh, state.useSh ? 1 : 0);
    gl.uniform1i(uLoc.uShDegree, model.shDegree);
    gl.uniform1i(uLoc.uShShift, model.shShift);
    gl.uniform1f(uLoc.uSh1Scale, model.sh1Scale);
    gl.uniform1f(uLoc.uSh2Scale, model.sh2Scale);
    gl.uniform1f(uLoc.uDpr, state.dpr);

    gl.bindVertexArray(model.vao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, model.activeCount);
  }

  function resizeCanvas() {
    state.dpr = Math.min(window.devicePixelRatio || 1, 2.0);
    const w = Math.max(1, Math.round(canvas.clientWidth * state.dpr));
    const h = Math.max(1, Math.round(canvas.clientHeight * state.dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
  }

  function renderFrame() {
    resizeCanvas();
    const W = canvas.width;
    const H = canvas.height;
    gl.viewport(0, 0, W, H);

    const cp = Math.cos(state.camElev);
    const eye = [
      state.camTarget[0] + state.camDist * cp * Math.sin(state.camAzim),
      state.camTarget[1] + state.camDist * Math.sin(state.camElev),
      state.camTarget[2] + state.camDist * cp * Math.cos(state.camAzim)
    ];
    const view = mat4LookAt(eye, state.camTarget, [0, 1, 0]);
    const fovRad = state.camFovDeg * Math.PI / 180.0;
    const proj = mat4Perspective(fovRad, W / Math.max(H, 1), 0.04, 160.0);
    const fx = 0.5 * W * proj[0];
    const fy = 0.5 * H * proj[5];

    let sortMs = 0.0;
    if (state.viewMode === "A") {
      if (modelA.dirtySort) sortMs += sortModelBackToFront(modelA, view);
    } else if (state.viewMode === "B") {
      if (modelB.dirtySort) sortMs += sortModelBackToFront(modelB, view);
    } else {
      if (modelA.dirtySort) sortMs += sortModelBackToFront(modelA, view);
      if (modelB.dirtySort) sortMs += sortModelBackToFront(modelB, view);
    }
    if (sortMs > 0.0) state.lastSortMs = sortMs;

    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.clearColor(state.clearBg[0], state.clearBg[1], state.clearBg[2], 1.0);

    if (state.viewMode === "split" && !SINGLE_MODE_ONLY) {
      const splitX = Math.max(0, Math.min(W, Math.round(state.splitRatio * W)));
      gl.enable(gl.SCISSOR_TEST);
      if (splitX > 0) {
        gl.scissor(0, 0, splitX, H);
        gl.clear(gl.COLOR_BUFFER_BIT);
        drawModel(modelA, view, proj, eye, fx, fy);
      }
      const rightW = W - splitX;
      if (rightW > 0) {
        gl.scissor(splitX, 0, rightW, H);
        gl.clear(gl.COLOR_BUFFER_BIT);
        drawModel(modelB, view, proj, eye, fx, fy);
      }
      gl.disable(gl.SCISSOR_TEST);
    } else {
      gl.disable(gl.SCISSOR_TEST);
      gl.clear(gl.COLOR_BUFFER_BIT);
      drawModel(state.viewMode === "A" ? modelA : modelB, view, proj, eye, fx, fy);
    }

    if (SINGLE_MODE_ONLY) {
      drawCameraOverlay(view, proj, state.dpr);
      drawCameraLabels(view, proj, canvas.clientWidth || W, canvas.clientHeight || H, state.dpr);
    }
    gl.bindVertexArray(null);
  }

  // Formatting & Metrics Population (Zero `--` placeholders)
  function fmtK(n) {
    return n >= 1000 ? (n / 1000).toFixed(1) + "k" : String(n);
  }
  function fmtOptNum(v, digits, suffix) {
    if (typeof v !== "number" || !isFinite(v)) return "N/A";
    return v.toFixed(digits) + (suffix || "");
  }
  function fmtSigned(v, digits, suffix) {
    if (typeof v !== "number" || !isFinite(v)) return "N/A";
    return (v >= 0 ? "+" : "") + v.toFixed(digits) + (suffix || "");
  }
  function syncSliderCss(el) {
    if (!el) return;
    el.style.setProperty("--attr-min", el.min || "0");
    el.style.setProperty("--attr-max", el.max || "100");
    el.style.setProperty("--control-value", el.value);
  }

  function populateMetricsHud() {
    const seed = COMPARISON_METRICS.seed || {};
    const ref = COMPARISON_METRICS.refined || {};
    const deltas = COMPARISON_METRICS.deltas || {};
    const s2 = COMPARISON_METRICS.stage2 || {};

    const nA = seed.n_splats || MODEL_A_META.rawActiveSplats || MODEL_A_META.packedSplats || 0;
    const nB = ref.n_splats || MODEL_B_META.rawActiveSplats || MODEL_B_META.packedSplats || 0;

    const elSplats = document.getElementById("statSplats");
    const elSteps = document.getElementById("statSteps");
    const elPsnr = document.getElementById("statPsnr");
    const elLive = document.getElementById("liveSplats");

    if (SINGLE_MODE_ONLY) {
      elSplats.textContent = nB.toLocaleString() + " (SH" + modelB.shDegree + ")";
      elSteps.textContent = ref.steps
        ? (ref.steps.toLocaleString() + (ref.time_s ? " (" + ref.time_s.toFixed(1) + "s)" : ""))
        : (ref.time_s ? ref.time_s.toFixed(1) + "s" : ref.stop_reason);
      elPsnr.textContent = fmtOptNum(ref.psnr_db, 2, " dB");
      elLive.textContent = modelB.splatCount.toLocaleString() + " packed splats";
    } else if (state.viewMode === "A") {
      elSplats.textContent = nA.toLocaleString() + " (SH" + modelA.shDegree + ")";
      elSteps.textContent = seed.steps ? seed.steps.toLocaleString() : fmtOptNum(seed.time_s, 1, "s");
      elPsnr.textContent = fmtOptNum(seed.psnr_db, 2, " dB");
      elLive.textContent = modelA.splatCount.toLocaleString() + " Seed splats";
    } else if (state.viewMode === "B") {
      elSplats.textContent = nB.toLocaleString() + " (SH" + modelB.shDegree + ")";
      elSteps.textContent = ref.steps ? ref.steps.toLocaleString() : fmtOptNum(ref.time_s, 1, "s");
      elPsnr.textContent = fmtOptNum(ref.psnr_db, 2, " dB");
      elLive.textContent = modelB.splatCount.toLocaleString() + " V5_DCA splats";
    } else {
      elSplats.textContent = fmtK(nA) + " \u2192 " + fmtK(nB);
      elSteps.textContent = (seed.time_s && ref.time_s)
        ? (seed.time_s.toFixed(1) + "s + " + ref.time_s.toFixed(1) + "s")
        : (ref.steps ? ref.steps.toLocaleString() + " upd" : fmtK(nB));
      elPsnr.textContent = (typeof seed.psnr_db === "number" && typeof ref.psnr_db === "number")
        ? (seed.psnr_db.toFixed(2) + " \u2192 " + ref.psnr_db.toFixed(2) + " dB")
        : fmtOptNum(ref.psnr_db, 2, " dB");
      elLive.textContent = fmtK(modelA.splatCount) + " | " + fmtK(modelB.splatCount) + " packed";
    }

    const rows = [];
    if (!SINGLE_MODE_ONLY) {
      rows.push(["PSNR Gain (Seed \u2192 V5)", fmtSigned(deltas.psnr_delta_db, 3, " dB"), "gold"]);
      rows.push(["SSIM (Seed \u2192 V5)", fmtOptNum(seed.ssim, 4, "") + " \u2192 " + fmtOptNum(ref.ssim, 4, ""), "hi"]);
      rows.push(["Tenengrad (Seed \u2192 V5)", fmtOptNum(seed.tenengrad_pct, 1, "%") + " \u2192 " + fmtOptNum(ref.tenengrad_pct, 1, "%"), "hi"]);
      rows.push(["Alpha-IoU (Seed \u2192 V5)", fmtOptNum(seed.alpha_iou, 4, "") + " \u2192 " + fmtOptNum(ref.alpha_iou, 4, ""), ""]);
      rows.push(["op_med (Seed \u2192 V5)", seed.op_med.toFixed(3) + " \u2192 " + ref.op_med.toFixed(3), "cyan"]);
      rows.push(["rg_p50 (Seed \u2192 V5)", seed.rg_p50_mm.toFixed(2) + " \u2192 " + ref.rg_p50_mm.toFixed(2) + " mm", "cyan"]);
    } else {
      rows.push(["Refined PSNR (@" + (ref.eval_res || 800) + "px)", fmtOptNum(ref.psnr_db, 3, " dB") + " (" + fmtSigned(deltas.psnr_delta_db, 2, "") + ")", "gold"]);
      rows.push(["SSIM | Alpha-IoU", fmtOptNum(ref.ssim, 4, "") + " | " + fmtOptNum(ref.alpha_iou, 4, ""), "hi"]);
      rows.push(["Tenengrad Sharpness", fmtOptNum(ref.tenengrad_pct, 1, "%"), "hi"]);
      rows.push(["op_med | rg_p50", ref.op_med.toFixed(3) + " | " + ref.rg_p50_mm.toFixed(2) + " mm", "cyan"]);
    }
    rows.push(["Stage 2 Reg | Rot", (s2.reg_str || "50/56") + " | " + fmtOptNum(s2.rot_mean_deg, 4, "\u00b0"), ""]);
    rows.push(["V5 Stop | covScale", (ref.stop_reason || "converged") + " | " + Math.round(modelB.covScale) + "\u00d7", ""]);

    const card = document.getElementById("metricsCard");
    card.innerHTML = rows.map(r =>
      "<div class='metric-row'><span class='metric-k'>" + r[0] + "</span><span class='metric-v " + r[2] + "'>" + r[1] + "</span></div>"
    ).join("");
  }

  // Interactive State Setters
  const PRESET_ALIASES = {
    "iso": "iso",
    "isometric": "iso",
    "top": "top",
    "top-down": "top",
    "topdown": "top",
    "top_down": "top",
    "street": "street",
    "street close-up": "street",
    "street-closeup": "street",
    "street_closeup": "street",
    "closeup": "street",
    "parking": "parking",
    "parking macro": "parking",
    "parking-macro": "parking",
    "parking_macro": "parking",
    "macro": "parking"
  };

  function setPreset(name) {
    const key = PRESET_ALIASES[String(name || "").trim().toLowerCase()];
    const p = key ? PRESETS[key] : null;
    if (!p) return false;
    state.preset = key;
    state.camTarget = p.target.slice();
    state.camAzim = p.azim;
    state.camElev = p.elev;
    state.camDist = p.dist;
    state.camFovDeg = p.fovY || 40.0;
    document.querySelectorAll("[data-preset]").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.preset === key);
    });
    markBothDirty();
    renderFrame();
    return true;
  }

  function setViewMode(mode) {
    if (SINGLE_MODE_ONLY) mode = "B";
    if (!["A", "B", "split"].includes(mode)) return false;
    state.viewMode = mode;
    document.querySelectorAll("[data-view]").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.view === mode);
    });
    const splitEl = document.getElementById("splitOverlay");
    const barEl = document.getElementById("compareSliderBar");
    if (splitEl) splitEl.hidden = (mode !== "split");
    if (barEl) barEl.hidden = (mode !== "split");
    populateMetricsHud();
    markBothDirty();
    renderFrame();
    return true;
  }

  const splitLine = document.getElementById("splitLine");
  const splitHandle = document.getElementById("splitHandle");
  const splitRangeSlider = document.getElementById("splitRangeSlider");
  const splitRangeVal = document.getElementById("splitRangeVal");

  function setSplit(v) {
    const num = Number(v);
    if (!isFinite(num)) return state.splitRatio;
    if (!SINGLE_MODE_ONLY && state.viewMode !== "split") {
      setViewMode("split");
    }
    state.splitRatio = Math.max(0.0, Math.min(1.0, num));
    const pctLeft = Math.round(state.splitRatio * 100);
    const pctRight = 100 - pctLeft;
    const clampedCss = Math.max(2.0, Math.min(98.0, state.splitRatio * 100.0)).toFixed(2) + "%";
    if (splitLine) splitLine.style.left = (state.splitRatio * 100.0).toFixed(2) + "%";
    if (splitHandle) {
      splitHandle.style.left = clampedCss;
      splitHandle.innerHTML = "&harr; " + pctLeft + "% | " + pctRight + "%";
    }
    if (splitRangeSlider) {
      splitRangeSlider.value = String(pctLeft);
      splitRangeSlider.setAttribute("aria-valuetext", pctLeft + " percent Seed, " + pctRight + " percent V5_DCA");
      syncSliderCss(splitRangeSlider);
    }
    if (splitRangeVal) splitRangeVal.textContent = pctLeft + "% | " + pctRight + "%";
    document.querySelectorAll("[data-split]").forEach(btn => {
      btn.classList.toggle("active", Math.abs(parseFloat(btn.dataset.split) - state.splitRatio) < 0.02);
    });
    renderFrame();
    return state.splitRatio;
  }

  const bgToggleBtn = document.getElementById("bgToggleBtn");
  function setBgMode(mode) {
    const m = String(mode || "").trim().toLowerCase();
    const isLight = (m === "light" || m === "light_slate" || m === "slate");
    state.bgMode = isLight ? "light" : "dark";
    state.clearBg = isLight ? [0.886, 0.910, 0.941] : [0.047, 0.063, 0.094];
    const metaScheme = document.querySelector('meta[name="color-scheme"]');
    if (metaScheme) metaScheme.content = state.bgMode;
    document.body.classList.toggle("light-slate", isLight);
    if (bgToggleBtn) bgToggleBtn.textContent = isLight ? "Light Slate" : "Dark Studio";
    renderFrame();
    return state.bgMode;
  }

  const camToggleChk = document.getElementById("camToggleChk");
  const topCamToggle = document.getElementById("topCamToggle");
  function setShowCams(flag) {
    showCamOverlay = Boolean(flag);
    if (camToggleChk) camToggleChk.checked = showCamOverlay;
    if (topCamToggle) topCamToggle.classList.toggle("active", showCamOverlay);
    renderFrame();
    return showCamOverlay;
  }

  // UI Event Bindings
  document.querySelectorAll("[data-preset]").forEach(btn => {
    btn.addEventListener("click", () => setPreset(btn.dataset.preset));
  });
  document.querySelectorAll("[data-view]").forEach(btn => {
    btn.addEventListener("click", () => setViewMode(btn.dataset.view));
  });
  document.querySelectorAll("[data-split]").forEach(btn => {
    btn.addEventListener("click", () => setSplit(parseFloat(btn.dataset.split)));
  });

  if (splitRangeSlider) {
    syncSliderCss(splitRangeSlider);
    splitRangeSlider.addEventListener("input", () => setSplit(parseFloat(splitRangeSlider.value) / 100.0));
  }
  if (splitHandle) {
    let handleGrabOffsetX = 0;
    splitHandle.addEventListener("pointerdown", e => {
      if (e.button !== 0) return;
      e.stopPropagation();
      const rect = splitHandle.getBoundingClientRect();
      handleGrabOffsetX = e.clientX - (rect.left + rect.width * 0.5);
      splitHandle.setPointerCapture(e.pointerId);
      splitHandle.classList.add("dragging");
    });
    splitHandle.addEventListener("pointermove", e => {
      if (!splitHandle.hasPointerCapture(e.pointerId)) return;
      setSplit((e.clientX - handleGrabOffsetX) / Math.max(window.innerWidth, 1));
    });
    splitHandle.addEventListener("lostpointercapture", () => splitHandle.classList.remove("dragging"));
    splitHandle.addEventListener("keydown", e => {
      const step = e.shiftKey ? 0.08 : 0.03;
      if (e.key === "ArrowLeft") { e.preventDefault(); setSplit(state.splitRatio - step); }
      else if (e.key === "ArrowRight") { e.preventDefault(); setSplit(state.splitRatio + step); }
    });
  }

  function setRenderMode(m) {
    state.renderMode = m;
    document.getElementById("modeEwa").classList.toggle("active", m === 0);
    document.getElementById("modePoints").classList.toggle("active", m === 1);
    document.getElementById("modeRings").classList.toggle("active", m === 2);
    renderFrame();
  }
  document.getElementById("modeEwa").onclick = () => setRenderMode(0);
  document.getElementById("modePoints").onclick = () => setRenderMode(1);
  document.getElementById("modeRings").onclick = () => setRenderMode(2);

  const splatScaleSlider = document.getElementById("splatScaleSlider");
  const splatScaleVal = document.getElementById("splatScaleVal");
  syncSliderCss(splatScaleSlider);
  splatScaleSlider.addEventListener("input", () => {
    state.splatScale = parseFloat(splatScaleSlider.value);
    splatScaleVal.textContent = state.splatScale.toFixed(2) + "\u00d7";
    syncSliderCss(splatScaleSlider);
    renderFrame();
  });

  const btnSh = document.getElementById("btnShToggle");
  btnSh.onclick = () => {
    state.useSh = !state.useSh;
    btnSh.classList.toggle("active", state.useSh);
    renderFrame();
  };

  const btnSpin = document.getElementById("btnSpin");
  btnSpin.onclick = () => {
    state.autoSpin = !state.autoSpin;
    btnSpin.classList.toggle("active", state.autoSpin);
  };

  if (bgToggleBtn) {
    bgToggleBtn.onclick = () => setBgMode(state.bgMode === "dark" ? "light" : "dark");
  }

  const collapseBtn = document.getElementById("collapseBtn");
  const hudBody = document.getElementById("hudBody");
  collapseBtn.onclick = () => {
    const nextHidden = !hudBody.hidden;
    hudBody.hidden = nextHidden;
    collapseBtn.textContent = nextHidden ? "Show" : "Hide";
    collapseBtn.setAttribute("aria-expanded", String(!nextHidden));
  };

  if (SINGLE_MODE_ONLY) {
    document.getElementById("camCountLbl").textContent = CAPTURE_CAMERAS.length + " Camera Frustums";
    document.getElementById("fullCamLbl").textContent = (COMPARISON_METRICS.n_full_cameras || 0) + " Full";
    document.getElementById("closeCamLbl").textContent = (COMPARISON_METRICS.n_closeup_cameras || 0) + " Close-up";

    if (camToggleChk) camToggleChk.addEventListener("change", e => setShowCams(e.target.checked));
    if (topCamToggle) topCamToggle.addEventListener("click", () => setShowCams(!showCamOverlay));

    const btnCamRays = document.getElementById("btnCamRays");
    btnCamRays.onclick = () => {
      showCamRays = !showCamRays;
      btnCamRays.classList.toggle("active", showCamRays);
      camGeomDirty = true;
      renderFrame();
    };
    const btnCamLabels = document.getElementById("btnCamLabels");
    btnCamLabels.onclick = () => {
      showCamLabels = !showCamLabels;
      btnCamLabels.classList.toggle("active", showCamLabels);
      renderFrame();
    };
    const camSizeSlider = document.getElementById("camSizeSlider");
    const camSizeVal = document.getElementById("camSizeVal");
    syncSliderCss(camSizeSlider);
    camSizeSlider.addEventListener("input", () => {
      camFrustumScale = parseFloat(camSizeSlider.value);
      camSizeVal.textContent = camFrustumScale.toFixed(2) + "\u00d7";
      camGeomDirty = true;
      syncSliderCss(camSizeSlider);
      renderFrame();
    });

    const camSelect = document.getElementById("camSelect");
    CAPTURE_CAMERAS.forEach((c, idx) => {
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = c.code + (c.isClose ? " [Close] " : " [Full] ") + c.name;
      camSelect.appendChild(opt);
    });

    function jumpToCamera(idx) {
      if (idx < 0 || idx >= CAPTURE_CAMERAS.length) return;
      selectedCamIdx = idx;
      camSelect.value = String(idx);
      camGeomDirty = true;
      const c = CAPTURE_CAMERAS[idx];
      const ctr = BOUNDS.center || [0, 0, 0];
      const d = Math.max(1.5, Math.hypot(ctr[0] - c.eye[0], ctr[1] - c.eye[1], ctr[2] - c.eye[2]));
      const tgt = [c.eye[0] + c.fwd[0] * d, c.eye[1] + c.fwd[1] * d, c.eye[2] + c.fwd[2] * d];
      const dx = c.eye[0] - tgt[0];
      const dy = c.eye[1] - tgt[1];
      const dz = c.eye[2] - tgt[2];
      const dist = Math.hypot(dx, dy, dz);
      state.camTarget = tgt;
      state.camDist = dist;
      state.camElev = Math.max(-1.50, Math.min(1.50, Math.asin(Math.max(-1, Math.min(1, dy / Math.max(dist, 1e-6))))));
      state.camAzim = Math.atan2(dx, dz);
      state.camFovDeg = c.fovY || 42.0;
      markBothDirty();
      renderFrame();
    }

    camSelect.addEventListener("change", () => {
      const idx = parseInt(camSelect.value, 10);
      if (!isNaN(idx) && idx >= 0) jumpToCamera(idx);
      else { selectedCamIdx = -1; camGeomDirty = true; renderFrame(); }
    });
    document.getElementById("btnPrevCam").onclick = () => {
      if (!CAPTURE_CAMERAS.length) return;
      jumpToCamera(selectedCamIdx <= 0 ? (CAPTURE_CAMERAS.length - 1) : (selectedCamIdx - 1));
    };
    document.getElementById("btnNextCam").onclick = () => {
      if (!CAPTURE_CAMERAS.length) return;
      jumpToCamera(selectedCamIdx < 0 ? 0 : ((selectedCamIdx + 1) % CAPTURE_CAMERAS.length));
    };
  }

  // Pointer orbit / pan / zoom controls
  let dragMode = 0;
  let lastX = 0;
  let lastY = 0;
  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener("pointerdown", e => {
    dragMode = (e.button === 2 || e.button === 1 || e.shiftKey) ? 2 : 1;
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", e => {
    if (!dragMode || !canvas.hasPointerCapture(e.pointerId)) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    if (dragMode === 1) {
      state.camAzim -= dx * 0.0062;
      state.camElev = Math.max(-1.52, Math.min(1.52, state.camElev + dy * 0.0062));
    } else {
      const cp = Math.cos(state.camElev);
      const sp = Math.sin(state.camElev);
      const sy = Math.sin(state.camAzim);
      const cy = Math.cos(state.camAzim);
      const fx = -cp * sy, fy = -sp, fz = -cp * cy;
      let rx = -fz, ry = 0, rz = fx;
      const rl = Math.hypot(rx, ry, rz) || 1.0;
      rx /= rl; rz /= rl;
      const ux = ry * fz - rz * fy;
      const uy = rz * fx - rx * fz;
      const uz = rx * fy - ry * fx;
      const panScale = state.camDist * 0.0014;
      state.camTarget[0] += (-rx * dx + ux * dy) * panScale;
      state.camTarget[1] += (-ry * dx + uy * dy) * panScale;
      state.camTarget[2] += (-rz * dx + uz * dy) * panScale;
    }
    markBothDirty();
  });
  canvas.addEventListener("lostpointercapture", () => { dragMode = 0; });
  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    state.camDist = Math.max(0.25, Math.min(45.0, state.camDist * Math.exp(e.deltaY * 0.001)));
    markBothDirty();
  }, { passive: false });

  window.addEventListener("keydown", e => {
    if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT")) return;
    if (!SINGLE_MODE_ONLY) {
      if (e.key === "1") setViewMode("A");
      else if (e.key === "2") setViewMode("B");
      else if (e.key === "3") setViewMode("split");
    } else if (e.key === "c" || e.key === "C") {
      setShowCams(!showCamOverlay);
    }
  });

  // Initial state & animation loop
  populateMetricsHud();
  setBgMode("dark");
  setPreset("iso");
  if (!SINGLE_MODE_ONLY) {
    setSplit(0.50);
    setViewMode("split");
  } else {
    setShowCams(true);
  }

  let lastTs = performance.now();
  let fpsAccum = 0;
  let fpsFrames = 0;
  let lastFpsUpdate = lastTs;
  const statFpsEl = document.getElementById("statFps");

  function tick(ts) {
    const dt = Math.min((ts - lastTs) * 0.001, 0.1);
    lastTs = ts;
    if (state.autoSpin && dragMode === 0) {
      state.camAzim += dt * 0.35;
      markBothDirty();
    }
    renderFrame();
    fpsAccum += dt;
    fpsFrames++;
    if (ts - lastFpsUpdate >= 400) {
      state.fps = fpsFrames / Math.max(fpsAccum, 1e-4);
      statFpsEl.textContent = Math.round(state.fps) + " FPS (" + state.lastSortMs.toFixed(1) + "ms)";
      fpsAccum = 0;
      fpsFrames = 0;
      lastFpsUpdate = ts;
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);

  const api = {
    getStats: function () {
      return {
        viewerKind: SINGLE_MODE_ONLY ? "v5_dca_50cams" : "before_vs_after_split",
        viewMode: state.viewMode,
        splitRatio: state.splitRatio,
        preset: state.preset,
        presets: Object.keys(PRESETS),
        bgMode: state.bgMode,
        renderMode: state.renderMode,
        splatScale: state.splatScale,
        useSh: state.useSh,
        shDegreeA: modelA.shDegree,
        shDegreeB: modelB.shDegree,
        splatsA: modelA.splatCount,
        splatsB: modelB.splatCount,
        activeSplatsA: modelA.activeCount,
        activeSplatsB: modelB.activeCount,
        covScaleA: modelA.covScale,
        covScaleB: modelB.covScale,
        fps: Number(state.fps.toFixed(1)),
        lastSortMs: Number(state.lastSortMs.toFixed(2)),
        canvasSize: { width: canvas.width, height: canvas.height },
        hudWidthPx: Math.round(document.getElementById("hudPanel").getBoundingClientRect().width),
        showCams: SINGLE_MODE_ONLY ? showCamOverlay : false,
        cameraCount: CAPTURE_CAMERAS.length,
        fullCameraCount: COMPARISON_METRICS.n_full_cameras || 0,
        closeupCameraCount: COMPARISON_METRICS.n_closeup_cameras || 0,
        metrics: COMPARISON_METRICS
      };
    },
    setPreset: setPreset,
    setBgMode: setBgMode,
    getGlError: function () {
      const err = gl.getError();
      const glEl = document.getElementById("liveGl");
      if (glEl) glEl.textContent = err === 0 ? "GL OK" : ("GL ERR " + err);
      return err;
    }
  };
  if (!SINGLE_MODE_ONLY) {
    api.setSplit = setSplit;
    api.setViewMode = setViewMode;
  } else {
    api.setShowCams = setShowCams;
  }
  window.__SPLAT_VIEWER__ = api;
})();
</script>
</body>
</html>
"""


def build_a1_viewer_html(
    viewer_kind: str,
    pack_seed: dict[str, Any],
    pack_refined: dict[str, Any],
    metrics: dict[str, Any],
    presets: dict[str, Any],
    bounds: dict[str, Any],
    cameras: list[dict[str, Any]],
) -> str:
    """Render either the `'split'` Before-vs-After viewer or `'50cams'` standalone viewer HTML."""
    is_split = viewer_kind == "split"
    if is_split:
        title = "Lowpoly City A1 — Brush 800x800 Seed vs V5_DCA SH2 (50/50 Split)"
        hud_title = "Stage 3 A1: Seed vs V5_DCA"
        hud_sub = "Left: <b>Brush 800&times;800 Seed</b> &middot; Right: <b>Brush 800 + V5_DCA SH2</b>."
        stat_splats_lbl = "Splats (Seed &rarr; V5)"
        stat_opt_lbl = "Time (Seed + V5)"
        topbar_html = (
            '<button type="button" class="top-pill" data-view="A">1. Seed (800px)</button>\n'
            '  <button type="button" class="top-pill" data-view="B">2. V5_DCA SH2</button>\n'
            '  <button type="button" class="top-pill active" data-view="split">3. Split 50/50</button>\n'
            '  <span class="bar-sep" aria-hidden="true"></span>\n'
            '  <button type="button" class="top-pill active" data-preset="iso">Isometric</button>\n'
            '  <button type="button" class="top-pill" data-preset="top">Top-Down</button>\n'
            '  <button type="button" class="top-pill" data-preset="street">Street Close-up</button>\n'
            '  <button type="button" class="top-pill" data-preset="parking">Parking Macro</button>'
        )
        empty_pack = {
            "meta": pack_refined["meta"],
            "b64Pos": "",
            "b64Cov": "",
            "b64Rgba": "",
            "b64Sh1": "",
            "b64Sh2": "",
        }
        payload = {
            "singleMode": False,
            "modelA": pack_seed,
            "modelB": pack_refined,
            "metrics": metrics,
            "presets": presets,
            "bounds": bounds,
            "cameras": [],
        }
        _ = empty_pack
    else:
        title = "Lowpoly City A1 — V5_DCA SH2 + 50 Camera Frustums"
        hud_title = "Stage 3 A1: V5_DCA (50 Cams)"
        hud_sub = "<b>Brush 800 + V5_DCA SH2</b> &middot; Adaptive FP16 Cov + COLMAP DCA-BA Frustums."
        stat_splats_lbl = "Active Splats (SH2)"
        stat_opt_lbl = "QP2 Updates / Time"
        topbar_html = (
            '<button type="button" class="top-pill active" data-preset="iso">Isometric</button>\n'
            '  <button type="button" class="top-pill" data-preset="top">Top-Down</button>\n'
            '  <button type="button" class="top-pill" data-preset="street">Street Close-up</button>\n'
            '  <button type="button" class="top-pill" data-preset="parking">Parking Macro</button>\n'
            '  <span class="bar-sep" aria-hidden="true"></span>\n'
            f'  <button type="button" class="top-pill active" id="topCamToggle">{len(cameras)} Cams</button>'
        )
        empty_pack = {
            "meta": pack_refined["meta"],
            "b64Pos": "",
            "b64Cov": "",
            "b64Rgba": "",
            "b64Sh1": "",
            "b64Sh2": "",
        }
        payload = {
            "singleMode": True,
            "modelA": empty_pack,
            "modelB": pack_refined,
            "metrics": metrics,
            "presets": presets,
            "bounds": bounds,
            "cameras": cameras,
        }

    return (
        _HTML_TEMPLATE.replace("__PAGE_TITLE__", html_lib.escape(title))
        .replace("__TOPBAR_HTML__", topbar_html)
        .replace("__HUD_TITLE__", hud_title)
        .replace("__HUD_SUB__", hud_sub)
        .replace("__STAT_SPLATS_LBL__", stat_splats_lbl)
        .replace("__STAT_OPT_LBL__", stat_opt_lbl)
        .replace("__SPLIT_HIDDEN__", "" if is_split else "hidden")
        .replace("__CAM_HIDDEN__", "hidden" if is_split else "")
        .replace("__LABEL_CANVAS_HIDDEN__", "hidden" if is_split else "")
        .replace("__PAYLOAD_JSON__", _safe_json_for_html(payload))
    )


def verify_html_and_js(html_text: str, viewer_kind: str) -> dict[str, Any]:
    """Verify strict WebGL 2.0 shaders, offline invariants, API presence, and `node --check`."""
    assertions: list[str] = []

    if '<link rel="icon" href="data:,">' not in html_text:
        raise AssertionError("Missing <link rel=\"icon\" href=\"data:,\">")
    assertions.append("favicon data:, present")

    if "[hidden] { display: none !important; }" not in html_text:
        raise AssertionError("Missing CSS rule [hidden] { display: none !important; }")
    assertions.append("[hidden] CSS rule present")

    if "flex-wrap: nowrap;" not in html_text:
        raise AssertionError("Missing flex-wrap: nowrap on top preset bar")
    assertions.append("top bar flex-wrap: nowrap present")

    if "bitfieldExtract" in html_text:
        raise AssertionError("Forbidden GLSL call bitfieldExtract found")
    assertions.append("zero bitfieldExtract")

    if re.search(r"https?://", html_text):
        raise AssertionError("External http(s) URL found in offline HTML")
    assertions.append("zero external http/https URLs")

    shaders = re.findall(r"`(#version 300 es.*?)`", html_text, flags=re.DOTALL)
    if len(shaders) < 4:
        raise AssertionError(f"Expected 4 embedded GLSL #version 300 es shaders, got {len(shaders)}")
    for idx, src in enumerate(shaders):
        if "precision highp float;" not in src or "precision highp int;" not in src:
            raise AssertionError(f"Shader #{idx} missing highp float or highp int precision")
    assertions.append(f"{len(shaders)}x #version 300 es shaders with highp float + highp int")

    for req_sym in ("u_cov_scale", "u_align_inv", "RGBA16F", "HALF_FLOAT", "texelFetch"):
        if req_sym not in html_text:
            raise AssertionError(f"Missing required WebGL2 shader/buffer symbol: {req_sym}")
    assertions.append("adaptive FP16 u_cov_scale + u_align_inv SH2 shader symbols present")

    # Verify zero "--" placeholder strings in visible HTML/JS text
    html_no_payload = re.sub(
        r'<script id="viewer-payload" type="application/json">.*?</script>',
        "",
        html_text,
        flags=re.DOTALL,
    )
    if re.search(r'"--"|>\s*--\s*<|--\s+FPS|--\s+pts', html_no_payload):
        raise AssertionError("Forbidden '--' placeholder found in HTML/JS")
    assertions.append("zero '--' placeholders in HUD/JS")

    req_api = ["window.__SPLAT_VIEWER__", "getStats", "setPreset", "setBgMode", "getGlError"]
    req_api.append("setSplit" if viewer_kind == "split" else "setShowCams")
    for sym in req_api:
        if sym not in html_no_payload:
            raise AssertionError(f"Missing required QA API symbol: {sym}")
    assertions.append("window.__SPLAT_VIEWER__ QA API symbols present")

    scripts = re.findall(
        r"<script(?![^>]*type=[\"']application/json[\"'])[^>]*>(.*?)</script>",
        html_text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not scripts:
        raise AssertionError("No executable <script> blocks found")

    node_bin = shutil.which("node")
    if not node_bin:
        raise RuntimeError("Node.js executable not found in PATH; cannot run `node --check`")

    with tempfile.TemporaryDirectory(prefix="a1_js_check_") as tmp_dir:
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
    assertions.append(f"node --check PASSED ({len(scripts)} script block)")

    # Validate JSON payload & packed base64 buffer byte sizes
    m_json = re.search(
        r'<script id="viewer-payload" type="application/json">(.*?)</script>',
        html_text,
        flags=re.DOTALL,
    )
    if not m_json:
        raise AssertionError("Missing viewer-payload JSON block")
    payload = json.loads(m_json.group(1).replace("<\\/", "</"))
    models_to_check = ["modelB"] if viewer_kind == "50cams" else ["modelA", "modelB"]
    for mk in models_to_check:
        mod = payload[mk]
        n = int(mod["meta"]["packedSplats"])
        assert len(base64.b64decode(mod["b64Pos"])) == n * 12, f"{mk} pos byte mismatch"
        assert len(base64.b64decode(mod["b64Cov"])) == n * 12, f"{mk} cov FP16 byte mismatch"
        assert len(base64.b64decode(mod["b64Rgba"])) == n * 4, f"{mk} rgba byte mismatch"
        if mod["meta"]["shDegree"] >= 1:
            assert len(base64.b64decode(mod["b64Sh1"])) == n * 9, f"{mk} sh1 byte mismatch"
        if mod["meta"]["shDegree"] >= 2:
            assert len(base64.b64decode(mod["b64Sh2"])) == n * 15, f"{mk} sh2 byte mismatch"
    assertions.append("base64 buffer byte-length roundtrip verified")

    return {"ok": True, "assertions": assertions}


def build_all_viewers(
    seed_ply: Path = DEFAULT_SEED_PLY,
    refined_ply: Path = DEFAULT_REFINED_PLY,
    sparse_dir: Path = STAGE2_DIR,
    audit_json_path: Path = DEFAULT_AUDIT_JSON,
    train_log_path: Path = DEFAULT_TRAIN_LOG,
    stage2_summary_path: Path = DEFAULT_STAGE2_SUMMARY,
    out_split_html: Path = OUT_SPLIT_HTML,
    out_50cam_html: Path = OUT_50CAM_HTML,
    min_opacity: float = 0.015,
    max_splats_cap: int = 280_000,
) -> dict[str, Any]:
    """Build and validate both offline WebGL 2.0 HTML viewers from A1 artifacts."""
    t0 = time.perf_counter()
    sparse_data = parse_colmap_sparse(sparse_dir)
    images = sparse_data["images"]

    ref_xyz_world = _extract_active_xyz(refined_ply, min_opacity=min_opacity)
    R_align, center_world, norm_scale = compute_alignment_and_scale(images, ref_xyz_world)

    pack_seed, _ = pack_3dgs_model(
        seed_ply,
        R_align=R_align,
        center_world=center_world,
        norm_scale=norm_scale,
        min_opacity=min_opacity,
        max_splats_cap=max_splats_cap,
        want_sh_deg=2,
    )
    pack_refined, pts_ref_core = pack_3dgs_model(
        refined_ply,
        R_align=R_align,
        center_world=center_world,
        norm_scale=norm_scale,
        min_opacity=min_opacity,
        max_splats_cap=max_splats_cap,
        want_sh_deg=2,
    )

    cameras_view = transform_cameras(images, R_align, center_world, norm_scale)
    presets, bounds = compute_city_presets(pts_ref_core, cameras_view)

    audit_json = _load_json_if_exists(audit_json_path)
    train_log = _load_json_if_exists(train_log_path)
    stage2_summary = _load_json_if_exists(stage2_summary_path)

    metrics = extract_a1_metrics(
        audit_json=audit_json,
        train_log=train_log,
        stage2_summary=stage2_summary,
        seed_meta=pack_seed["meta"],
        ref_meta=pack_refined["meta"],
        cameras=cameras_view,
    )

    split_html = build_a1_viewer_html(
        viewer_kind="split",
        pack_seed=pack_seed,
        pack_refined=pack_refined,
        metrics=metrics,
        presets=presets,
        bounds=bounds,
        cameras=[],
    )
    qa_split = verify_html_and_js(split_html, viewer_kind="split")
    out_split_html.parent.mkdir(parents=True, exist_ok=True)
    out_split_html.write_text(split_html, encoding="utf-8")

    cam_html = build_a1_viewer_html(
        viewer_kind="50cams",
        pack_seed=pack_seed,
        pack_refined=pack_refined,
        metrics=metrics,
        presets=presets,
        bounds=bounds,
        cameras=cameras_view,
    )
    qa_50cam = verify_html_and_js(cam_html, viewer_kind="50cams")
    out_50cam_html.parent.mkdir(parents=True, exist_ok=True)
    out_50cam_html.write_text(cam_html, encoding="utf-8")

    return {
        "split_viewer_html": str(out_split_html),
        "split_viewer_mb": round(out_split_html.stat().st_size / 1e6, 3),
        "cam50_viewer_html": str(out_50cam_html),
        "cam50_viewer_mb": round(out_50cam_html.stat().st_size / 1e6, 3),
        "sparse_dir": sparse_data["sparse_dir"],
        "n_cameras": len(cameras_view),
        "n_full_cameras": metrics["n_full_cameras"],
        "n_closeup_cameras": metrics["n_closeup_cameras"],
        "seed_meta": pack_seed["meta"],
        "refined_meta": pack_refined["meta"],
        "metrics": metrics,
        "qa_split": qa_split,
        "qa_50cam": qa_50cam,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _rotmat_to_qvec(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert 3x3 rotation matrix to COLMAP quaternion `(qw, qx, qy, qz)`."""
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


def _write_synthetic_colmap_txt(sparse_dir: Path, n_cams: int = 8) -> None:
    """Write a synthetic Z-up COLMAP sparse text dataset with Full + Close-up cameras."""
    sparse_dir.mkdir(parents=True, exist_ok=True)
    (sparse_dir / "cameras.txt").write_text(
        "# Camera list:\n1 PINHOLE 800 800 960.0 960.0 400.0 400.0\n",
        encoding="utf-8",
    )
    img_lines = ["# Image list:"]
    n_full = max(4, n_cams - 3)
    for i in range(n_cams):
        is_close = i >= n_full
        az = 2.0 * math.pi * (i if not is_close else (i - n_full)) / float(n_full if not is_close else max(1, n_cams - n_full))
        el = math.radians(28.0 if not is_close else 19.0)
        r = 1.2 if not is_close else 0.7
        C = np.array(
            [r * math.cos(el) * math.cos(az), r * math.cos(el) * math.sin(az), r * math.sin(el)],
            dtype=np.float64,
        )
        fwd = -C / np.linalg.norm(C)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(fwd, world_up)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        down /= np.linalg.norm(down)
        R = np.vstack([right, down, fwd])
        t = -R @ C
        qw, qx, qy, qz = _rotmat_to_qvec(R)
        name = f"view_{i:03d}" + (
            "_tierA_mid_full_el+28.png" if not is_close else "_tierE_closeup_quad_NE_el+19.png"
        )
        img_lines.append(f"{i + 1} {qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} 1 {name}")
        img_lines.append("400.0 400.0 -1")
    (sparse_dir / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")


def _write_synthetic_3dgs_ply(path: Path, n_splats: int = 400, sh_deg: int = 2, seed: int = 17) -> None:
    """Write a synthetic binary little-endian 3DGS PLY with channel-major `f_rest`."""
    rng = np.random.default_rng(seed)
    n_coeffs = 8 if sh_deg >= 2 else (3 if sh_deg == 1 else 0)
    props = (
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{k}" for k in range(3 * n_coeffs)]
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    )
    arr = np.zeros((n_splats, len(props)), dtype="<f4")
    arr[:, 0:3] = rng.uniform(-0.35, 0.35, size=(n_splats, 3)).astype(np.float32)
    arr[:, 6:9] = rng.uniform(-1.0, 1.0, size=(n_splats, 3)).astype(np.float32)
    if n_coeffs > 0:
        arr[:, 9 : 9 + 3 * n_coeffs] = rng.normal(0.0, 0.08, size=(n_splats, 3 * n_coeffs)).astype(np.float32)
    op_idx = 9 + 3 * n_coeffs
    # Include both normal and micro-splat scales to verify adaptive cov_scale > 256
    arr[:, op_idx] = rng.uniform(-1.0, 3.0, size=(n_splats,)).astype(np.float32)
    arr[:, op_idx + 1 : op_idx + 4] = rng.uniform(math.log(0.0003), math.log(0.004), size=(n_splats, 3)).astype(np.float32)
    q = rng.normal(0.0, 1.0, size=(n_splats, 4)).astype(np.float32)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    arr[:, op_idx + 4 : op_idx + 8] = q

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n_splats}\n"
        + "".join(f"property float {nm}\n" for nm in props)
        + "end_header\n"
    ).encode("ascii")
    path.write_bytes(header + arr.tobytes())


def run_self_test() -> None:
    """Run CPU-only synthetic 400-splat + 8-camera verification with `node --check`."""
    print("[self-test] Creating synthetic 400-splat Before/After PLYs + 8 cameras + mock JSONs...")
    with tempfile.TemporaryDirectory(prefix="mod_a1_04_selftest_") as tmp_dir:
        tmp = Path(tmp_dir)
        sparse_dir = tmp / "sparse" / "0"
        _write_synthetic_colmap_txt(sparse_dir, n_cams=8)

        seed_ply = tmp / "city_brush800_seed_pruned.ply"
        ref_ply = tmp / "city_v5_dca_a1_refined.ply"
        _write_synthetic_3dgs_ply(seed_ply, n_splats=400, sh_deg=1, seed=11)
        _write_synthetic_3dgs_ply(ref_ply, n_splats=400, sh_deg=2, seed=29)

        audit_json = tmp / "stage3_a1_audit_report.json"
        audit_json.write_text(
            json.dumps(
                {
                    "seed": {
                        "mean_psnr_db": 33.42,
                        "mean_ssim": 0.9612,
                        "mean_alpha_iou": 0.9781,
                        "tenengrad_ratio_vs_gt": 0.845,
                        "wall_seconds": 88.5,
                        "total_steps": 3000,
                    },
                    "refined": {
                        "mean_psnr_db": 36.78,
                        "mean_ssim": 0.9804,
                        "mean_alpha_iou": 0.9895,
                        "tenengrad_ratio_vs_gt": 0.948,
                        "wall_seconds": 142.3,
                        "total_updates": 42,
                        "stop_reason": "epsilon_converged",
                    },
                }
            ),
            encoding="utf-8",
        )
        train_log = tmp / "v5_dca_train_log.json"
        train_log.write_text(
            json.dumps({"wall_seconds": 142.3, "total_updates": 42, "best_psnr_db": 36.78}),
            encoding="utf-8",
        )
        s2_json = tmp / "stage2_summary.json"
        s2_json.write_text(
            json.dumps(
                {
                    "registered_views": 8,
                    "total_input_views": 8,
                    "focal_error_pct": 0.194,
                    "after_dca_ba": {"rot_mean_deg": 0.0479},
                }
            ),
            encoding="utf-8",
        )

        # Verify R_align maps Z-up camera rig onto +Y-up
        sp = parse_colmap_sparse(sparse_dir)
        ref_xyz = _extract_active_xyz(ref_ply, min_opacity=0.015)
        R_align, center_world, norm_scale = compute_alignment_and_scale(sp["images"], ref_xyz)
        aligned_z = R_align @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        assert aligned_z[1] > 0.90, f"Expected Z-up to align to +Y, got {aligned_z}"

        # Verify u_align_inv column-major matrix equals R_align.T
        pack_ref, _ = pack_3dgs_model(ref_ply, R_align, center_world, norm_scale, min_opacity=0.015)
        assert pack_ref["meta"]["shDegree"] == 2, f"Expected shDegree=2, got {pack_ref['meta']['shDegree']}"
        assert pack_ref["meta"]["covScale"] > 256.0, f"Expected adaptive covScale > 256, got {pack_ref['meta']['covScale']}"
        col_major = np.asarray(pack_ref["meta"]["alignInvColMajor"], dtype=np.float64)
        mat_gl = col_major.reshape(3, 3, order="F")
        assert np.allclose(mat_gl, R_align.T, atol=1e-5), "u_align_inv column-major matrix mismatch vs R_align.T"

        # Verify COLMAP .bin parser roundtrip in temp dir
        bin_dir = tmp / "sparse_bin" / "0"
        bin_dir.mkdir(parents=True, exist_ok=True)
        (bin_dir / "cameras.bin").write_bytes(
            struct.pack("<Q", 1) + struct.pack("<IiQQ4d", 1, 1, 800, 800, 960.0, 960.0, 400.0, 400.0)
        )
        (bin_dir / "images.bin").write_bytes(
            struct.pack("<Q", 1)
            + struct.pack("<I7dI", 1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1)
            + b"view_000_tierA_mid_full.png\x00"
            + struct.pack("<Qddq", 1, 400.0, 400.0, 1)
        )
        parsed_bin = parse_colmap_sparse(bin_dir)
        assert parsed_bin["format"] == "bin" and len(parsed_bin["images"]) == 1

        out_split = tmp / "lowpoly_city_a1_before_vs_after_viewer.html"
        out_50cam = tmp / "lowpoly_city_a1_v5_dca_50cams_viewer.html"
        res = build_all_viewers(
            seed_ply=seed_ply,
            refined_ply=ref_ply,
            sparse_dir=sparse_dir,
            audit_json_path=audit_json,
            train_log_path=train_log,
            stage2_summary_path=s2_json,
            out_split_html=out_split,
            out_50cam_html=out_50cam,
        )

        assert res["n_cameras"] == 8 and res["n_full_cameras"] == 5 and res["n_closeup_cameras"] == 3
        assert res["metrics"]["seed"]["psnr_db"] == 33.42
        assert res["metrics"]["refined"]["psnr_db"] == 36.78
        assert res["metrics"]["deltas"]["psnr_delta_db"] == 3.36
        assert res["metrics"]["stage2"]["reg_str"] == "8/8"

        print(f"[self-test] aligned +Z -> {np.round(aligned_z, 5).tolist()} (aligned_z[1]={aligned_z[1]:.4f} > 0.90)")
        print(f"[self-test] Split HTML : {res['split_viewer_mb']} MB | Refined covScale={pack_ref['meta']['covScale']}")
        print(f"[self-test] 50Cam HTML : {res['cam50_viewer_mb']} MB | cams={res['n_full_cameras']} Full + {res['n_closeup_cameras']} Close-up")
        for a in res["qa_split"]["assertions"]:
            print(f"[self-test] Split OK: {a}")
        for a in res["qa_50cam"]["assertions"]:
            print(f"[self-test] 50Cam OK: {a}")
    print("[self-test] ALL CHECKS PASSED (temp dir cleaned up).")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Offline WebGL 2.0 Before-vs-After and 50-Cam Viewers for Stage 3 Track A1."
    )
    parser.add_argument("--self-test", action="store_true", help="Run CPU-only synthetic 400-splat + 8-cam test.")
    parser.add_argument("--seed-ply", type=Path, default=DEFAULT_SEED_PLY)
    parser.add_argument("--refined-ply", type=Path, default=DEFAULT_REFINED_PLY)
    parser.add_argument("--sparse-dir", type=Path, default=STAGE2_DIR)
    parser.add_argument("--audit-json", type=Path, default=DEFAULT_AUDIT_JSON)
    parser.add_argument("--train-log", type=Path, default=DEFAULT_TRAIN_LOG)
    parser.add_argument("--stage2-summary", type=Path, default=DEFAULT_STAGE2_SUMMARY)
    parser.add_argument("--out-split-html", type=Path, default=OUT_SPLIT_HTML)
    parser.add_argument("--out-50cam-html", type=Path, default=OUT_50CAM_HTML)
    parser.add_argument("--min-opacity", type=float, default=0.015)
    parser.add_argument("--max-splats-cap", type=int, default=280_000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return 0

    res = build_all_viewers(
        seed_ply=args.seed_ply,
        refined_ply=args.refined_ply,
        sparse_dir=args.sparse_dir,
        audit_json_path=args.audit_json,
        train_log_path=args.train_log,
        stage2_summary_path=args.stage2_summary,
        out_split_html=args.out_split_html,
        out_50cam_html=args.out_50cam_html,
        min_opacity=args.min_opacity,
        max_splats_cap=args.max_splats_cap,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
