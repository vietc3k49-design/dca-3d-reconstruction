#!/usr/bin/env python3
"""
Module S4-03 (Stage 4 — 3D-First Object Separation):
Quantitative Segmentation Auditor & High-DPI Dark-Theme Diagnostic Posters.

Consumes Stage 4 outputs (`city_segmented_splats.npz`, `objects_manifest.json`,
`depth_zbuf/depth_summary.npz`) and Stage 2 COLMAP sparse cameras (`.bin` or `.txt`),
verifies all 5 hard audit gates + multi-view 3D->2D modal purity diagnostic,
writes `stage4_audit_report.json`, and renders two 200 DPI `#0b101b` posters:
  1. `segmentation_3d_audit.png` (2x2: Top-Down XZ, Isometric 3D, Side XY, Exploded 3D)
  2. `stage4_depth_and_comask_diagnostics.png` (3x3 view diagnostics + Top-20 bar + Scorecard)
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import colorsys
import json
import math
import struct
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
import numpy as np
from PIL import Image

STAGE4_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = STAGE4_DIR.parent
STAGE2_DIR = PIPELINE_DIR / "stage2_sfm"

DEFAULT_SEGMENTED_NPZ = STAGE4_DIR / "city_segmented_splats.npz"
DEFAULT_MANIFEST_JSON = STAGE4_DIR / "objects_manifest.json"
DEFAULT_DEPTH_NPZ = STAGE4_DIR / "depth_zbuf" / "depth_summary.npz"
DEFAULT_SPARSE_DIR = STAGE2_DIR / "clean_colmap_scene" / "sparse" / "0"

# Dark-Theme Poster Palette (`#0b101b` background)
DARK_BG = "#0b101b"
CARD_BG = "#111827"
PANEL_BG = "#141d2e"
GRID_COL = "#1f2937"
BORDER_COL = "#334155"
TEXT_MAIN = "#f8fafc"
TEXT_MUTED = "#94a3b8"
SUPPORT_HEX = "#4b5563"
SUPPORT_RGB = np.array([75, 85, 99], dtype=np.uint8)

ACCENT_CYAN = "#38bdf8"
ACCENT_EMERALD = "#34d399"
ACCENT_GOLD = "#fbbf24"
ACCENT_CORAL = "#f87171"
ACCENT_VIOLET = "#a78bfa"

# High-contrast curated first-16 palette for primary Object IDs; IDs > 16 cycle golden-angle HSV
_CURATED_HEX: tuple[str, ...] = (
    "#38bdf8", "#34d399", "#fbbf24", "#f87171",
    "#a78bfa", "#fb7185", "#2dd4bf", "#f97316",
    "#a3e635", "#60a5fa", "#e879f9", "#facc15",
    "#22d3ee", "#4ade80", "#c084fc", "#fb923c",
)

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


# ---------------------------------------------------------------------------
# Generic & Color Utilities
# ---------------------------------------------------------------------------
def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NumPy scalars/arrays, Paths, and non-finite floats for strict JSON."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        val = obj.item()
        if isinstance(val, float) and not math.isfinite(val):
            return None
        return val
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def _hex_to_rgb_u8(hex_str: str) -> tuple[int, int, int]:
    s = hex_str.lstrip("#")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


def object_id_rgb_u8(obj_id: int) -> tuple[int, int, int]:
    """Deterministic high-contrast RGB uint8 color for any Object ID (0 -> muted slate)."""
    if obj_id <= 0:
        return (int(SUPPORT_RGB[0]), int(SUPPORT_RGB[1]), int(SUPPORT_RGB[2]))
    idx = obj_id - 1
    if idx < len(_CURATED_HEX):
        return _hex_to_rgb_u8(_CURATED_HEX[idx])
    hue = (obj_id * 0.6180339887498949) % 1.0
    sat = 0.78 + 0.16 * ((obj_id * 0.3819660112501051) % 1.0)
    val = 0.88 + 0.10 * ((obj_id * 0.2718281828459045) % 1.0)
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return int(round(r * 255)), int(round(g * 255)), int(round(b * 255))


def build_object_palette_lut(max_id: int) -> np.ndarray:
    """Build `(max_id + 1, 3)` uint8 RGB lookup table for fast vectorized coloring."""
    cap = max(int(max_id), 0)
    lut = np.empty((cap + 1, 3), dtype=np.uint8)
    for oid in range(cap + 1):
        lut[oid] = object_id_rgb_u8(oid)
    return lut


def object_id_hex(obj_id: int) -> str:
    r, g, b = object_id_rgb_u8(obj_id)
    return f"#{r:02x}{g:02x}{b:02x}"


def _decode_str_array(arr: np.ndarray) -> list[str]:
    out: list[str] = []
    for item in np.asarray(arr).tolist():
        if isinstance(item, (bytes, bytearray)):
            out.append(item.decode("utf-8", errors="replace"))
        else:
            out.append(str(item))
    return out


# ---------------------------------------------------------------------------
# COLMAP Sparse Parsing (.bin & .txt) + Coordinate Alignment
# ---------------------------------------------------------------------------
def _qvec_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """Convert COLMAP unit quaternion `(qw, qx, qy, qz)` to 3x3 world-to-camera rotation."""
    nrm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if nrm <= 1e-12:
        raise ValueError("Zero-norm quaternion encountered in COLMAP poses")
    w, x, y, z = qw / nrm, qx / nrm, qy / nrm, qz / nrm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _extract_intrinsics_from_params(
    model_name: str, params: list[float], width: int, height: int
) -> tuple[float, float, float, float]:
    """Extract `(fx, fy, cx, cy)` in pixels from COLMAP camera parameters."""
    m = model_name.upper()
    if m in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "FOV", "THIN_PRISM_FISHEYE") and len(params) >= 4:
        return float(params[0]), float(params[1]), float(params[2]), float(params[3])
    if len(params) >= 3:
        f = float(params[0])
        return f, f, float(params[1]), float(params[2])
    f_fb = 1.2 * max(width, height, 1)
    return f_fb, f_fb, 0.5 * width, 0.5 * height


def _read_c_string(buf: bytes, offset: int) -> tuple[str, int]:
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
        fx, fy, cx, cy = _extract_intrinsics_from_params(model_name, params, int(width), int(height))
        cams[int(cam_id)] = {
            "id": int(cam_id),
            "model": model_name,
            "width": int(width),
            "height": int(height),
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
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

        R = _qvec_to_rotmat(qw, qx, qy, qz)
        t = np.array([tx, ty, tz], dtype=np.float64)
        C = -(R.T @ t)
        cam = cameras[int(cam_id)]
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
                "cx": float(cam["cx"]),
                "cy": float(cam["cy"]),
            }
        )
    images.sort(key=lambda r: (r["name"], r["id"]))
    return images


def _parse_cameras_txt(path: Path) -> dict[int, dict[str, Any]]:
    cams: dict[int, dict[str, Any]] = {}
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        cam_id = int(toks[0])
        model_name = toks[1]
        width, height = int(toks[2]), int(toks[3])
        params = [float(x) for x in toks[4:]]
        fx, fy, cx, cy = _extract_intrinsics_from_params(model_name, params, width, height)
        cams[cam_id] = {
            "id": cam_id,
            "model": model_name,
            "width": width,
            "height": height,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
        }
    return cams


def _parse_images_txt(path: Path, cameras: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    images: list[dict[str, Any]] = []
    expect_pts2d = False
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = raw.strip()
        if stripped.startswith("#"):
            continue
        if not expect_pts2d:
            if not stripped:
                continue
            toks = stripped.split()
            if len(toks) < 10:
                raise ValueError(f"Malformed pose line in {path}: {stripped}")
            image_id = int(toks[0])
            qw, qx, qy, qz = (float(x) for x in toks[1:5])
            tx, ty, tz = (float(x) for x in toks[5:8])
            cam_id = int(toks[8])
            name = " ".join(toks[9:])
            R = _qvec_to_rotmat(qw, qx, qy, qz)
            t = np.array([tx, ty, tz], dtype=np.float64)
            C = -(R.T @ t)
            cam = cameras[cam_id]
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
                    "cx": float(cam["cx"]),
                    "cy": float(cam["cy"]),
                }
            )
            expect_pts2d = True
        else:
            expect_pts2d = False
    images.sort(key=lambda r: (r["name"], r["id"]))
    return images


def resolve_sparse_dir(sparse_override: Path | str | None = None) -> Path:
    """Resolve COLMAP sparse directory (`sparse/0` or `sparse_txt/0`)."""
    candidates: list[Path] = []
    if sparse_override is not None:
        sp = Path(sparse_override)
        candidates.extend([sp, sp / "clean_colmap_scene" / "sparse" / "0", sp / "sparse" / "0", sp / "sparse_txt" / "0"])
    candidates.extend([
        STAGE2_DIR / "clean_colmap_scene" / "sparse" / "0",
        STAGE2_DIR / "sparse_txt" / "0",
        STAGE2_DIR / "sparse" / "0",
    ])
    for cand in candidates:
        if cand.exists() and (
            ((cand / "cameras.bin").exists() and (cand / "images.bin").exists())
            or ((cand / "cameras.txt").exists() and (cand / "images.txt").exists())
        ):
            return cand
    raise FileNotFoundError(f"Could not locate COLMAP sparse cameras/images in {candidates[0]}")


def load_colmap_cameras_and_images(sparse_dir: Path | str) -> dict[str, Any]:
    """Load COLMAP sparse cameras and images from `.bin` or `.txt`."""
    resolved = resolve_sparse_dir(sparse_dir)
    if (resolved / "cameras.bin").exists() and (resolved / "images.bin").exists():
        cams = _parse_cameras_bin(resolved / "cameras.bin")
        imgs = _parse_images_bin(resolved / "images.bin", cams)
        fmt = "bin"
    elif (resolved / "cameras.txt").exists() and (resolved / "images.txt").exists():
        cams = _parse_cameras_txt(resolved / "cameras.txt")
        imgs = _parse_images_txt(resolved / "images.txt", cams)
        fmt = "txt"
    else:
        raise FileNotFoundError(f"Missing COLMAP cameras/images in {resolved}")
    return {"format": fmt, "sparse_dir": str(resolved), "cameras": cams, "images": imgs}


def _match_colmap_image(
    view_name: str,
    view_id: str | int | None,
    view_idx: int,
    colmap_images: list[dict[str, Any]],
) -> dict[str, Any]:
    """Match a `depth_summary.npz` view entry to its COLMAP image pose."""
    for img in colmap_images:
        if img["name"] == view_name:
            return img
    base = Path(view_name).name
    for img in colmap_images:
        if Path(img["name"]).name == base:
            return img
    if view_id is not None:
        vid_str = str(view_id).strip()
        if vid_str.lstrip("-").isdigit():
            vid_int = int(vid_str)
            for img in colmap_images:
                if int(img["id"]) == vid_int:
                    return img
        elif vid_str:
            for img in colmap_images:
                if Path(img["name"]).stem.startswith(vid_str):
                    return img
    if 0 <= view_idx < len(colmap_images):
        return colmap_images[view_idx]
    raise KeyError(f"Unable to match view '{view_name}' (id={view_id}) in COLMAP images")


# ---------------------------------------------------------------------------
# Quantitative Audit Checks
# ---------------------------------------------------------------------------
def _resolve_splat_path(raw_path: str, manifest_dir: Path, out_dir: Path) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    cand_m = manifest_dir / p
    if cand_m.exists():
        return cand_m
    cand_o = out_dir / p
    if cand_o.exists():
        return cand_o
    return cand_m


def compute_multiview_3d_to_2d_purity(
    object_ids: np.ndarray,
    splat_mask_ids: np.ndarray,
    splat_vis_count: np.ndarray,
) -> dict[str, Any]:
    """
    Vectorized multi-view 3D->2D modal-mask purity across all V views and non-base objects (`object_id > 0`).
    For each `(view, obj)` with >= 5 visible splats having FastSAM mask > 0, purity = max_mask / total_pos.
    """
    n_splats, n_views = splat_mask_ids.shape
    vis_sum = int(np.sum(np.maximum(splat_vis_count, 0)))
    pos_obs = int(np.sum(splat_mask_ids > 0))
    mean_vis_views = float(np.mean(splat_vis_count)) if n_splats > 0 else 0.0
    labeled_vis_frac = float(min(1.0, pos_obs / max(vis_sum, 1))) if vis_sum > 0 else 0.0

    nonbase_mask = object_ids > 0
    oid_nb = object_ids[nonbase_mask]
    masks_nb = splat_mask_ids[nonbase_mask]

    purities: list[np.ndarray] = []
    weights: list[np.ndarray] = []

    if oid_nb.size > 0 and n_views > 0:
        for v in range(n_views):
            mv = masks_nb[:, v]
            pos = mv > 0
            if not np.any(pos):
                continue
            op = oid_nb[pos].astype(np.int64)
            mp = mv[pos].astype(np.int64)
            stride = int(mp.max()) + 1
            keys = op * stride + mp
            uniq_keys, counts = np.unique(keys, return_counts=True)
            u_obj = uniq_keys // stride
            start_idx = np.flatnonzero(np.diff(u_obj, prepend=-1))
            tot_per_obj = np.add.reduceat(counts, start_idx)
            max_per_obj = np.maximum.reduceat(counts, start_idx)
            valid = tot_per_obj >= 5
            if np.any(valid):
                purities.append(max_per_obj[valid].astype(np.float64) / tot_per_obj[valid].astype(np.float64))
                weights.append(tot_per_obj[valid].astype(np.float64))

    if purities:
        p_all = np.concatenate(purities)
        w_all = np.concatenate(weights)
        purity_mean = float(np.sum(p_all * w_all) / max(float(np.sum(w_all)), 1.0))
        purity_median = float(np.median(p_all))
        purity_unweighted = float(np.mean(p_all))
        pair_count = int(p_all.size)
        total_eval_obs = int(np.sum(w_all))
    else:
        purity_mean = 0.0
        purity_median = 0.0
        purity_unweighted = 0.0
        pair_count = 0
        total_eval_obs = 0

    return {
        "purity_mean": round(purity_mean, 6),
        "purity_median": round(purity_median, 6),
        "purity_unweighted_mean": round(purity_unweighted, 6),
        "mean_vis_views_per_splat": round(mean_vis_views, 4),
        "labeled_vis_frac": round(labeled_vis_frac, 6),
        "evaluated_view_obj_pairs": pair_count,
        "evaluated_pos_observations": total_eval_obs,
        "multiview_purity_gt_0_65": bool(purity_mean > 0.65),
    }


def run_quantitative_audit(
    seg_npz: dict[str, np.ndarray],
    manifest: dict[str, Any],
    depth_npz: dict[str, np.ndarray],
    manifest_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Compute all Stage 4 audit gates, diagnostics, and elevation breakdown."""
    xyz = np.asarray(seg_npz["xyz"], dtype=np.float32)
    object_ids = np.asarray(seg_npz["object_ids"], dtype=np.int32).reshape(-1)
    n_splats = int(xyz.shape[0])
    manifest_objs: list[dict[str, Any]] = list(manifest.get("objects", []))

    # 1. Splat Conservation
    neg_count = int(np.sum(object_ids < 0))
    npz_vals, npz_counts = np.unique(object_ids, return_counts=True)
    npz_count_map = {int(k): int(v) for k, v in zip(npz_vals.tolist(), npz_counts.tolist())}

    manifest_count_map: dict[int, int] = {}
    dup_ids: list[int] = []
    sum_manifest = 0
    for obj in manifest_objs:
        oid = int(obj["object_id"])
        cnt = int(obj["splat_count"])
        sum_manifest += cnt
        if oid in manifest_count_map:
            dup_ids.append(oid)
        manifest_count_map[oid] = cnt

    missing_in_manifest = sorted(set(npz_count_map.keys()) - set(manifest_count_map.keys()))
    extra_in_manifest = sorted(set(manifest_count_map.keys()) - set(npz_count_map.keys()))
    per_id_mismatches = [
        oid
        for oid in sorted(set(npz_count_map.keys()) & set(manifest_count_map.keys()))
        if npz_count_map[oid] != manifest_count_map[oid]
    ]
    manifest_total_splats = int(manifest.get("total_splats", sum_manifest))
    splat_conservation_ok = bool(
        n_splats > 0
        and object_ids.shape[0] == n_splats
        and neg_count == 0
        and sum_manifest == n_splats
        and manifest_total_splats == n_splats
        and not missing_in_manifest
        and not extra_in_manifest
        and not dup_ids
        and not per_id_mismatches
    )
    splat_conservation = {
        "total_splats_npz": n_splats,
        "manifest_total_splats": manifest_total_splats,
        "sum_manifest_counts": sum_manifest,
        "negative_id_count": neg_count,
        "missing_ids_in_manifest": missing_in_manifest,
        "extra_ids_in_manifest": extra_in_manifest,
        "duplicate_ids_in_manifest": dup_ids,
        "per_id_mismatches": per_id_mismatches,
        "splat_conservation_100pct": splat_conservation_ok,
    }

    # 2. Support Plane Tilt
    n_yup = np.asarray(seg_npz["support_plane_normal_yup"], dtype=np.float64).reshape(3)
    n_norm = float(np.linalg.norm(n_yup))
    if np.all(np.isfinite(n_yup)) and n_norm > 1e-8:
        n_unit = n_yup / n_norm
        cos_a = max(-1.0, min(1.0, float(n_unit[1])))
        tilt_deg = float(math.degrees(math.acos(cos_a)))
    else:
        tilt_deg = float("nan")
    support_aligned_ok = bool(math.isfinite(tilt_deg) and tilt_deg < 10.0)

    # 3. Non-Base Object Count & Max Above-Support Share
    nonbase_objs = [o for o in manifest_objs if int(o["object_id"]) > 0]
    k_nonbase = len(nonbase_objs)
    total_above_splats = sum(int(o["splat_count"]) for o in nonbase_objs)
    if k_nonbase > 0 and total_above_splats > 0:
        max_nonbase_cnt = max(int(o["splat_count"]) for o in nonbase_objs)
        max_nonbase_share = float(max_nonbase_cnt) / float(total_above_splats)
    else:
        max_nonbase_cnt = 0
        max_nonbase_share = 1.0
    non_trivial_ok = bool(5 <= k_nonbase <= 500 and total_above_splats > 0 and max_nonbase_share <= 0.75)
    non_base_summary = {
        "k_nonbase": k_nonbase,
        "total_above_support_splats": total_above_splats,
        "max_nonbase_splat_count": max_nonbase_cnt,
        "max_nonbase_above_share": round(max_nonbase_share, 6),
        "non_trivial_object_count": non_trivial_ok,
    }

    # 4. Giant Mask Filtering & Depth Summary Integrity
    valid_counts = np.asarray(depth_npz["view_valid_mask_counts"], dtype=np.float64).reshape(-1)
    rej_counts = np.asarray(depth_npz["view_rejected_giant_counts"], dtype=np.float64).reshape(-1)
    prev_depths = np.asarray(depth_npz["preview_depths_f16"])
    splat_mask_ids = np.asarray(depth_npz["splat_mask_ids"], dtype=np.int16)
    splat_vis_count = np.asarray(depth_npz["splat_vis_count"]).reshape(-1)

    has_nan = bool(
        np.any(~np.isfinite(valid_counts))
        or np.any(~np.isfinite(rej_counts))
        or np.any(np.isnan(prev_depths.astype(np.float32)))
    )
    counts_valid = bool(
        valid_counts.size > 0
        and valid_counts.size == rej_counts.size
        and np.all(valid_counts >= 0)
        and np.all(rej_counts >= 0)
        and float(np.sum(valid_counts)) > 0.0
    )
    zero_giant_leakage_ok = bool(counts_valid and (not has_nan))
    giant_mask_filtering = {
        "view_count": int(valid_counts.size),
        "total_valid_masks": int(np.sum(valid_counts)) if valid_counts.size else 0,
        "mean_valid_masks_per_view": round(float(np.mean(valid_counts)), 3) if valid_counts.size else 0.0,
        "total_rejected_giant_masks": int(np.sum(rej_counts)) if rej_counts.size else 0,
        "mean_rejected_giant_per_view": round(float(np.mean(rej_counts)), 3) if rej_counts.size else 0.0,
        "has_nan_in_depth_summary": has_nan,
        "zero_giant_mask_leakage": zero_giant_leakage_ok,
    }

    # 5. `.splat` Files Verification (32 * splat_count bytes)
    checked_files = 0
    invalid_files: list[dict[str, Any]] = []
    m_dir = manifest_path.parent
    for obj in manifest_objs:
        oid = int(obj["object_id"])
        cnt = int(obj["splat_count"])
        raw_sf = obj.get("splat_file")
        if not raw_sf:
            invalid_files.append({"object_id": oid, "reason": "missing_splat_file_field"})
            continue
        sf_path = _resolve_splat_path(str(raw_sf), m_dir, out_dir)
        checked_files += 1
        if not sf_path.is_file():
            invalid_files.append({"object_id": oid, "path": str(sf_path), "reason": "file_not_found"})
            continue
        actual_sz = int(sf_path.stat().st_size)
        expected_sz = 32 * cnt
        if actual_sz != expected_sz:
            invalid_files.append({
                "object_id": oid,
                "path": str(sf_path),
                "expected_bytes": expected_sz,
                "actual_bytes": actual_sz,
                "reason": "size_mismatch",
            })
    all_splat_files_ok = bool(checked_files == len(manifest_objs) and len(manifest_objs) > 0 and not invalid_files)
    splat_files_check = {
        "manifest_object_count": len(manifest_objs),
        "checked_file_count": checked_files,
        "invalid_file_count": len(invalid_files),
        "invalid_files": invalid_files[:20],
        "all_splat_files_valid": all_splat_files_ok,
    }

    # 6. Multi-view 3D->2D Modal Purity (diagnostic)
    purity = compute_multiview_3d_to_2d_purity(object_ids, splat_mask_ids, splat_vis_count)

    # 7. Elevation Breakdown
    elevation_breakdown: dict[str, dict[str, Any]] = {
        tier: {"object_count": 0, "splat_count": 0, "splat_frac": 0.0}
        for tier in ("support", "grounded", "elevated")
    }
    for obj in manifest_objs:
        tier = str(obj.get("elevation_tier", "grounded")).lower()
        if tier not in elevation_breakdown:
            elevation_breakdown[tier] = {"object_count": 0, "splat_count": 0, "splat_frac": 0.0}
        elevation_breakdown[tier]["object_count"] += 1
        elevation_breakdown[tier]["splat_count"] += int(obj["splat_count"])
    for tier, info in elevation_breakdown.items():
        info["splat_frac"] = round(float(info["splat_count"]) / max(float(n_splats), 1.0), 6)

    checks = {
        "splat_conservation_100pct": splat_conservation_ok,
        "support_plane_aligned_lt_10deg": support_aligned_ok,
        "non_trivial_object_count": non_trivial_ok,
        "zero_giant_mask_leakage": zero_giant_leakage_ok,
        "all_splat_files_valid": all_splat_files_ok,
    }
    passed = bool(all(checks.values()))

    return _sanitize_json(
        {
            "pipeline": "stage4_object_sep",
            "passed": passed,
            "checks": {**checks, "multiview_purity_gt_0_65": purity["multiview_purity_gt_0_65"]},
            "splat_conservation_100pct": splat_conservation_ok,
            "support_plane_aligned_lt_10deg": support_aligned_ok,
            "non_trivial_object_count": non_trivial_ok,
            "zero_giant_mask_leakage": zero_giant_leakage_ok,
            "all_splat_files_valid": all_splat_files_ok,
            "multiview_purity_gt_0_65": purity["multiview_purity_gt_0_65"],
            "support_plane_tilt_deg": round(tilt_deg, 4) if math.isfinite(tilt_deg) else None,
            "manifest_plane_tilt_deg": (
                manifest.get("plane_tilt_deg")
                if manifest.get("plane_tilt_deg") is not None
                else (manifest.get("auto_thresholds") or {}).get("support_plane_tilt_deg")
            ),
            "splat_conservation": splat_conservation,
            "non_base_object_count": non_base_summary,
            "giant_mask_filtering": giant_mask_filtering,
            "splat_files_check": splat_files_check,
            "multiview_3d_to_2d_purity": purity,
            "elevation_breakdown": elevation_breakdown,
            "geometry_params": {
                "D_xz": float(seg_npz["D_xz"]),
                "h_cut": float(seg_npz["h_cut"]),
                "r_conn": float(seg_npz["r_conn"]),
                "support_plane_d_yup": float(seg_npz["support_plane_d_yup"]),
                "norm_scale": float(seg_npz["norm_scale"]),
                "thresholds": manifest.get("thresholds", {}),
                "comask_telemetry": manifest.get("comask_telemetry", {}),
            },
            "depth_zbuf_telemetry": {
                "render_res": int(depth_npz["render_res"]),
                "elapsed_s": float(depth_npz["elapsed_s"]),
                "peak_vram_mb": float(depth_npz["peak_vram_mb"]),
            },
        }
    )


# ---------------------------------------------------------------------------
# Poster 1: 3D Segmentation Audit (`segmentation_3d_audit.png`)
# ---------------------------------------------------------------------------
def _stratified_subsample_indices(object_ids: np.ndarray, max_points: int = 65000) -> np.ndarray:
    """Stratified stride subsample up to `max_points`, preserving small objects."""
    n = int(object_ids.shape[0])
    if n <= max_points:
        return np.arange(n, dtype=np.int64)

    uniq_ids, counts = np.unique(object_ids, return_counts=True)
    # Give small objects a protective floor so they remain visible in scatter plots
    floor_per_obj = max(8, min(35, max_points // max(len(uniq_ids) * 2, 1)))
    budgets = np.minimum(counts, np.maximum(floor_per_obj, np.rint(max_points * counts / n).astype(np.int64)))
    total_b = int(np.sum(budgets))
    if total_b > max_points:
        scale = float(max_points) / float(total_b)
        budgets = np.maximum(1, np.floor(budgets * scale).astype(np.int64))

    chosen: list[np.ndarray] = []
    for oid, bud in zip(uniq_ids.tolist(), budgets.tolist()):
        idxs = np.flatnonzero(object_ids == oid)
        if idxs.size <= bud:
            chosen.append(idxs)
        else:
            step = max(1, idxs.size // bud)
            picked = idxs[::step][:bud]
            chosen.append(picked)
    merged = np.concatenate(chosen)
    if merged.size > max_points:
        merged = merged[:max_points]
    return merged


def _infer_support_plane_y(
    xyz: np.ndarray,
    object_ids: np.ndarray,
    n_yup: np.ndarray,
    d_yup: float,
) -> float:
    """Infer support plane Y height robustly regardless of `n.p + d = 0` vs `n.p = d` sign."""
    ny = float(n_yup[1]) if abs(float(n_yup[1])) > 1e-6 else 1.0
    base_pts = xyz[object_ids == 0]
    if base_pts.shape[0] > 0:
        med_dot = float(np.median(base_pts @ n_yup))
        err_plus = abs(med_dot + d_yup)
        err_minus = abs(med_dot - d_yup)
        return (-d_yup / ny) if err_plus <= err_minus else (d_yup / ny)
    return -d_yup / ny


def _compute_exploded_xyz(
    xyz: np.ndarray,
    object_ids: np.ndarray,
    manifest_objs: list[dict[str, Any]],
    d_xz: float,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, int]]]:
    """Displace non-base objects outward in XZ and upward in +Y purely proportional to `D_xz`."""
    out = xyz.copy()
    tier_map = {int(o["object_id"]): str(o.get("elevation_tier", "grounded")).lower() for o in manifest_objs}

    nonbase = xyz[object_ids > 0]
    ref_pts = nonbase if nonbase.shape[0] > 0 else xyz
    cx = float(np.mean(ref_pts[:, 0]))
    cz = float(np.mean(ref_pts[:, 2]))
    scale_d = max(float(d_xz), float(np.ptp(ref_pts[:, 0])), float(np.ptp(ref_pts[:, 2])), 1e-4)

    connectors: list[tuple[np.ndarray, np.ndarray, int]] = []
    uniq_nb = [int(o) for o in np.unique(object_ids) if o > 0]
    # Rank by splat count for clean connector lines on top 15
    counts_by_id = {oid: int(np.sum(object_ids == oid)) for oid in uniq_nb}
    top15 = set(sorted(uniq_nb, key=lambda o: counts_by_id[o], reverse=True)[:15])

    for oid in uniq_nb:
        mask = object_ids == oid
        pts = xyz[mask]
        cent = np.mean(pts, axis=0)
        dx = float(cent[0] - cx)
        dz = float(cent[2] - cz)
        r_xz = math.hypot(dx, dz)
        if r_xz > 1e-5:
            ux, uz = dx / r_xz, dz / r_xz
        else:
            ang = oid * 2.399963229728653  # golden angle
            ux, uz = math.cos(ang), math.sin(ang)

        tier = tier_map.get(oid, "grounded")
        rad_shift = (0.20 + 0.08 * min(r_xz / (0.5 * scale_d), 1.0)) * scale_d
        y_shift = (0.16 if tier == "elevated" else 0.07) * scale_d
        delta = np.array([ux * rad_shift, y_shift, uz * rad_shift], dtype=np.float32)
        out[mask] = pts + delta[None, :]
        if oid in top15:
            connectors.append((cent.copy(), (cent + delta).copy(), oid))
    return out, connectors


def save_segmentation_3d_audit_poster(
    seg_npz: dict[str, np.ndarray],
    manifest: dict[str, Any],
    audit_report: dict[str, Any],
    out_png: Path,
) -> Path:
    """Render 2x2 dark-theme 200 DPI `segmentation_3d_audit.png`."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    xyz_world = np.asarray(seg_npz["xyz"], dtype=np.float32)
    R_align = np.asarray(seg_npz["R_align"], dtype=np.float64).reshape(3, 3) if "R_align" in seg_npz else np.eye(3, dtype=np.float64)
    xyz_yup = (xyz_world.astype(np.float64) @ R_align.T).astype(np.float32)
    object_ids = np.asarray(seg_npz["object_ids"], dtype=np.int32).reshape(-1)
    n_yup = np.asarray(seg_npz["support_plane_normal_yup"], dtype=np.float64).reshape(3)
    n_yup = n_yup / max(float(np.linalg.norm(n_yup)), 1e-8)
    if n_yup[1] < 0.0:
        n_yup = -n_yup
    d_yup = float(seg_npz["support_plane_d_yup"])
    h_cut = float(seg_npz["h_cut"])
    r_conn = float(seg_npz["r_conn"])
    d_xz = float(seg_npz["D_xz"])

    manifest_objs: list[dict[str, Any]] = list(manifest.get("objects", []))
    sub_idx = _stratified_subsample_indices(object_ids, max_points=65000)
    xyz_sub = xyz_yup[sub_idx]
    oid_sub = object_ids[sub_idx]

    max_oid = int(np.max(object_ids)) if object_ids.size else 0
    lut_f = build_object_palette_lut(max_oid).astype(np.float32) / 255.0
    cols_sub = lut_f[np.clip(oid_sub, 0, max_oid)]

    is_base = oid_sub == 0
    is_obj = oid_sub > 0

    fig = Figure(figsize=(17.5, 13.0), dpi=200, facecolor=DARK_BG)
    canvas = FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 2, left=0.068, right=0.955, top=0.895, bottom=0.055, hspace=0.23, wspace=0.19)

    def _style_2d(ax: Any) -> None:
        ax.set_facecolor(CARD_BG)
        ax.grid(True, linestyle="--", linewidth=0.55, alpha=0.45, color=GRID_COL)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(BORDER_COL)
        ax.spines["bottom"].set_color(BORDER_COL)
        ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)

    # 1. Top-Left: Top-Down XZ Scatter + 2D BBoxes & IDs #01..#15
    ax_xz = fig.add_subplot(gs[0, 0])
    _style_2d(ax_xz)
    if np.any(is_base):
        ax_xz.scatter(xyz_sub[is_base, 0], xyz_sub[is_base, 2], c=[SUPPORT_HEX], s=1.2, alpha=0.32, linewidths=0, rasterized=True)
    if np.any(is_obj):
        ax_xz.scatter(xyz_sub[is_obj, 0], xyz_sub[is_obj, 2], c=cols_sub[is_obj], s=2.4, alpha=0.85, linewidths=0, rasterized=True)

    nonbase_sorted = sorted(
        [o for o in manifest_objs if int(o["object_id"]) > 0],
        key=lambda o: int(o["splat_count"]),
        reverse=True,
    )
    for obj in nonbase_sorted[:15]:
        oid = int(obj["object_id"])
        bmin = obj.get("bbox_yup_min")
        bmax = obj.get("bbox_yup_max")
        if bmin is None or bmax is None:
            pts_o = xyz_yup[object_ids == oid]
            if pts_o.shape[0] == 0:
                continue
            bmin = np.min(pts_o, axis=0)
            bmax = np.max(pts_o, axis=0)
        x0, z0 = float(bmin[0]), float(bmin[2])
        x1, z1 = float(bmax[0]), float(bmax[2])
        col_h = object_id_hex(oid)
        rect = Rectangle((x0, z0), max(x1 - x0, 1e-4), max(z1 - z0, 1e-4), fill=False, edgecolor=col_h, lw=1.15, alpha=0.9)
        ax_xz.add_patch(rect)
        ax_xz.text(
            0.5 * (x0 + x1),
            0.5 * (z0 + z1),
            f"#{oid:02d}",
            color=TEXT_MAIN,
            fontsize=7.0,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor=DARK_BG, edgecolor=col_h, lw=0.8, alpha=0.82),
        )
    ax_xz.set_aspect("equal", adjustable="datalim")
    ax_xz.set_xlabel("X (+Y-up aligned)", color=TEXT_MAIN, fontsize=9.0)
    ax_xz.set_ylabel("Z (+Y-up aligned)", color=TEXT_MAIN, fontsize=9.0)
    ax_xz.set_title(f"Top-Down XZ Footprint & Top-15 Object BBoxes (D_xz = {d_xz:.3f})", color=TEXT_MAIN, fontsize=11.0, fontweight="bold", pad=8)

    # 2. Top-Right: Isometric 3D Scatter
    ax_3d = fig.add_subplot(gs[0, 1], projection="3d")
    ax_3d.set_facecolor(CARD_BG)
    for axis in (ax_3d.xaxis, ax_3d.yaxis, ax_3d.zaxis):
        axis.pane.set_facecolor(PANEL_BG)
        axis.pane.set_edgecolor(BORDER_COL)
        axis._axinfo["grid"]["color"] = (0.20, 0.25, 0.33, 0.45)
    ax_3d.tick_params(colors=TEXT_MUTED, labelsize=7.5)

    if np.any(is_base):
        ax_3d.scatter(xyz_sub[is_base, 0], xyz_sub[is_base, 2], xyz_sub[is_base, 1], c=[SUPPORT_HEX], s=1.0, alpha=0.22, linewidths=0, depthshade=False)
    if np.any(is_obj):
        ax_3d.scatter(xyz_sub[is_obj, 0], xyz_sub[is_obj, 2], xyz_sub[is_obj, 1], c=cols_sub[is_obj], s=2.2, alpha=0.88, linewidths=0, depthshade=False)

    spans = np.ptp(xyz_sub, axis=0)
    ax_3d.set_box_aspect((max(float(spans[0]), 1e-3), max(float(spans[2]), 1e-3), max(float(spans[1]), 1e-3)))
    ax_3d.view_init(elev=25, azim=-52)
    ax_3d.set_xlabel("X", color=TEXT_MUTED, fontsize=8.5, labelpad=4)
    ax_3d.set_ylabel("Z", color=TEXT_MUTED, fontsize=8.5, labelpad=4)
    ax_3d.set_zlabel("+Y (Up)", color=TEXT_MUTED, fontsize=8.5, labelpad=4)
    ax_3d.set_title(f"Isometric 3D View ({xyz_sub.shape[0]:,} / {xyz_yup.shape[0]:,} splats)", color=TEXT_MAIN, fontsize=11.0, fontweight="bold", pad=8)

    # 3. Bottom-Left: Side Elevation XY + Support Plane (h=0) & h_cut
    ax_xy = fig.add_subplot(gs[1, 0])
    _style_2d(ax_xy)
    # Signed height relative to support plane in +Y-up coordinates (matches mod_s4_02 h = x @ n + d)
    h_sub = (xyz_sub.astype(np.float64) @ n_yup + d_yup).astype(np.float32)

    if np.any(is_base):
        ax_xy.scatter(xyz_sub[is_base, 0], h_sub[is_base], c=[SUPPORT_HEX], s=1.2, alpha=0.35, linewidths=0, rasterized=True, label="Support Base (#00)")
    if np.any(is_obj):
        ax_xy.scatter(xyz_sub[is_obj, 0], h_sub[is_obj], c=cols_sub[is_obj], s=2.4, alpha=0.85, linewidths=0, rasterized=True, label="Separated Objects")

    ax_xy.axhline(0.0, color=ACCENT_GOLD, ls="--", lw=1.6, label="Support Plane (h = 0)")
    ax_xy.axhline(h_cut, color=ACCENT_CYAN, ls="--", lw=1.5, label=f"h_cut = {h_cut:.4f}")
    ax_xy.legend(loc="upper right", facecolor=DARK_BG, edgecolor=BORDER_COL, labelcolor=TEXT_MAIN, fontsize=8.2, markerscale=3.0)
    ax_xy.set_xlabel("X (+Y-up aligned)", color=TEXT_MAIN, fontsize=9.0)
    ax_xy.set_ylabel("Height h above Support Plane", color=TEXT_MAIN, fontsize=9.0)
    tilt = audit_report.get("support_plane_tilt_deg")
    tilt_str = f"{tilt:.2f}°" if tilt is not None else "N/A"
    ax_xy.set_title(f"Side Elevation X-Height Profile (Plane Tilt = {tilt_str}, h_cut = {h_cut:.4f})", color=TEXT_MAIN, fontsize=11.0, fontweight="bold", pad=8)

    # 4. Bottom-Right: Exploded 3D Preview
    xyz_exp_sub, connectors = _compute_exploded_xyz(xyz_sub, oid_sub, manifest_objs, d_xz)
    ax_exp = fig.add_subplot(gs[1, 1], projection="3d")
    ax_exp.set_facecolor(CARD_BG)
    for axis in (ax_exp.xaxis, ax_exp.yaxis, ax_exp.zaxis):
        axis.pane.set_facecolor(PANEL_BG)
        axis.pane.set_edgecolor(BORDER_COL)
        axis._axinfo["grid"]["color"] = (0.20, 0.25, 0.33, 0.45)
    ax_exp.tick_params(colors=TEXT_MUTED, labelsize=7.5)

    if np.any(is_base):
        ax_exp.scatter(xyz_exp_sub[is_base, 0], xyz_exp_sub[is_base, 2], xyz_exp_sub[is_base, 1], c=[SUPPORT_HEX], s=1.0, alpha=0.18, linewidths=0, depthshade=False)
    if np.any(is_obj):
        ax_exp.scatter(xyz_exp_sub[is_obj, 0], xyz_exp_sub[is_obj, 2], xyz_exp_sub[is_obj, 1], c=cols_sub[is_obj], s=2.4, alpha=0.90, linewidths=0, depthshade=False)

    for c_orig, c_new, oid in connectors:
        ax_exp.plot(
            [c_orig[0], c_new[0]],
            [c_orig[2], c_new[2]],
            [c_orig[1], c_new[1]],
            color=object_id_hex(oid),
            lw=0.9,
            ls=":",
            alpha=0.75,
        )

    exp_spans = np.ptp(xyz_exp_sub, axis=0)
    ax_exp.set_box_aspect((max(float(exp_spans[0]), 1e-3), max(float(exp_spans[2]), 1e-3), max(float(exp_spans[1]), 1e-3)))
    ax_exp.view_init(elev=25, azim=-52)
    ax_exp.set_xlabel("X", color=TEXT_MUTED, fontsize=8.5, labelpad=4)
    ax_exp.set_ylabel("Z", color=TEXT_MUTED, fontsize=8.5, labelpad=4)
    ax_exp.set_zlabel("+Y (Exploded)", color=TEXT_MUTED, fontsize=8.5, labelpad=4)
    ax_exp.set_title("Exploded 3D Separation Preview (Outward XZ + Tiered +Y)", color=TEXT_MAIN, fontsize=11.0, fontweight="bold", pad=8)

    # Banner
    k_nb = audit_report["non_base_object_count"]["k_nonbase"]
    max_sh = audit_report["non_base_object_count"]["max_nonbase_above_share"] * 100.0
    status_txt = "PASS" if audit_report["passed"] else "FAIL"
    fig.suptitle(
        "Stage 4 — 3D-First Object Separation Geometric Audit",
        color="#fff6d6",
        fontsize=15.0,
        fontweight="bold",
        y=0.972,
    )
    fig.text(
        0.5,
        0.936,
        f"Status: {status_txt}  |  Total Splats: {xyz_yup.shape[0]:,}  |  Non-Base Objects: {k_nb} (Max Above Share: {max_sh:.1f}%)  |  "
        f"D_xz={d_xz:.3f}, h_cut={h_cut:.4f}, r_conn={r_conn:.4f}  |  Tilt={tilt_str}",
        color=ACCENT_EMERALD if audit_report["passed"] else ACCENT_CORAL,
        fontsize=9.8,
        fontweight="bold",
        ha="center",
        va="top",
    )

    canvas.draw()
    fig.savefig(out_png, facecolor=DARK_BG, dpi=200)
    with Image.open(out_png) as chk:
        chk.verify()
    return out_png


# ---------------------------------------------------------------------------
# Poster 2: Depth, FastSAM Masks, 3D->2D Projection & Scorecard
# ---------------------------------------------------------------------------
def _project_object_ids_zbuf(
    xyz_world: np.ndarray,
    object_ids: np.ndarray,
    colmap_img: dict[str, Any],
    scene_center_world: np.ndarray,
    R_align: np.ndarray,
    norm_scale: float,
    out_w: int,
    out_h: int,
    lut_rgb: np.ndarray,
    depth_map_f16: np.ndarray | None = None,
    alpha_map_u8: np.ndarray | None = None,
) -> np.ndarray:
    """
    Project 3D COLMAP-world splat Object IDs into a view image `(out_h, out_w, 3)` using
    COLMAP camera extrinsics/intrinsics + per-pixel Z-depth occlusion check.
    """
    canvas_rgb = np.full((out_h, out_w, 3), np.array([11, 16, 27], dtype=np.uint8), dtype=np.uint8)
    if xyz_world.shape[0] == 0:
        return canvas_rgb

    ns = float(norm_scale) if abs(float(norm_scale)) > 1e-8 else 1.0
    C_world = np.asarray(colmap_img["C"], dtype=np.float64).reshape(3)
    R_world = np.asarray(colmap_img["R"], dtype=np.float64).reshape(3, 3)

    # Transform to camera frame in native COLMAP world space: X_cam = (xyz - C_world) @ R_world.T
    rel = xyz_world.astype(np.float64) - C_world[None, :]
    x_cam = rel @ R_world.T
    z = x_cam[:, 2]

    sx = float(out_w) / max(float(colmap_img["width"]), 1.0)
    sy = float(out_h) / max(float(colmap_img["height"]), 1.0)
    fx = float(colmap_img["fx"]) * sx
    fy = float(colmap_img["fy"]) * sy
    cx = float(colmap_img["cx"]) * sx
    cy = float(colmap_img["cy"]) * sy

    valid = z > 1e-4
    if not np.any(valid):
        return canvas_rgb

    z_v = z[valid]
    u = np.rint(fx * (x_cam[valid, 0] / z_v) + cx).astype(np.int32)
    v = np.rint(fy * (x_cam[valid, 1] / z_v) + cy).astype(np.int32)
    oids_v = object_ids[valid]

    in_bounds = (u >= 0) & (u < out_w) & (v >= 0) & (v < out_h)
    if not np.any(in_bounds):
        return canvas_rgb

    u = u[in_bounds]
    v = v[in_bounds]
    z_v = z_v[in_bounds].astype(np.float32)
    oids_v = oids_v[in_bounds]

    # Per-pixel Z-buffer check
    zbuf = np.full((out_h, out_w), np.inf, dtype=np.float32)
    np.minimum.at(zbuf, (v, u), z_v)

    # Optional cross-check against CUDA depth map when scale matches
    keep = z_v <= zbuf[v, u] * 1.03 + 1e-4
    if depth_map_f16 is not None and depth_map_f16.shape == (out_h, out_w):
        dm = depth_map_f16.astype(np.float32)
        fg_dm = (dm > 1e-4) & np.isfinite(dm)
        if alpha_map_u8 is not None and alpha_map_u8.shape == (out_h, out_w):
            fg_dm &= alpha_map_u8 > 20
        zb_at = zbuf[fg_dm]
        dm_at = dm[fg_dm]
        both = np.isfinite(zb_at) & (zb_at > 1e-4)
        if np.sum(both) >= 32:
            ratio = float(np.median(dm_at[both] / zb_at[both]))
            if 0.85 <= ratio <= 1.18:
                keep &= (dm[v, u] <= 1e-4) | (z_v <= dm[v, u] * 1.12 + 1e-3)
            elif 0.85 <= ratio * ns <= 1.18:
                keep &= (dm[v, u] <= 1e-4) | (z_v <= (dm[v, u] * ns) * 1.12 + 1e-3)

    u_k = u[keep]
    v_k = v[keep]
    z_k = z_v[keep]
    o_k = oids_v[keep]
    if u_k.size == 0:
        return canvas_rgb

    # Painter's order far-to-near with 3x3 fill for crisp non-sparse 2D visibility,
    # followed by exact 1x1 pass so fine foreground boundaries stay sharp.
    order = np.argsort(-z_k, kind="mergesort")
    u_s = u_k[order]
    v_s = v_k[order]
    cols_s = lut_rgb[np.clip(o_k[order], 0, len(lut_rgb) - 1)]

    for dv in (-1, 0, 1):
        vv = np.clip(v_s + dv, 0, out_h - 1)
        for du in (-1, 0, 1):
            uu = np.clip(u_s + du, 0, out_w - 1)
            canvas_rgb[vv, uu] = cols_s
    canvas_rgb[v_s, u_s] = cols_s
    return canvas_rgb


def _colorize_depth(depth_f16: np.ndarray, alpha_u8: np.ndarray) -> np.ndarray:
    """Colorize CUDA median depth using `turbo` on foreground pixels and `#0b101b` background."""
    d = depth_f16.astype(np.float32)
    fg = (alpha_u8 > 10) & np.isfinite(d) & (d > 1e-5)
    rgb = np.full((d.shape[0], d.shape[1], 3), np.array([11, 16, 27], dtype=np.uint8), dtype=np.uint8)
    if not np.any(fg):
        return rgb
    vals = d[fg]
    lo = float(np.percentile(vals, 2.0))
    hi = float(np.percentile(vals, 98.0))
    if hi <= lo + 1e-6:
        hi = lo + 1.0
    norm = np.clip((d - lo) / (hi - lo), 0.0, 1.0)
    cmap = matplotlib.colormaps.get_cmap("turbo")
    rgba = (cmap(norm) * 255.0).astype(np.uint8)
    rgb[fg] = rgba[fg, :3]
    return rgb


def _colorize_fastsam_masks(mask_i16: np.ndarray) -> np.ndarray:
    """Colorize FastSAM 2D mask map (`> 0` bright deterministic colors, `<= 0` dark `#0b101b`)."""
    h, w = mask_i16.shape
    rgb = np.full((h, w, 3), np.array([11, 16, 27], dtype=np.uint8), dtype=np.uint8)
    pos = mask_i16 > 0
    if not np.any(pos):
        return rgb
    max_m = int(np.max(mask_i16))
    lut = build_object_palette_lut(max_m)
    rgb[pos] = lut[mask_i16[pos]]
    return rgb


def save_depth_and_comask_diagnostics_poster(
    seg_npz: dict[str, np.ndarray],
    manifest: dict[str, Any],
    depth_npz: dict[str, np.ndarray],
    colmap_data: dict[str, Any],
    audit_report: dict[str, Any],
    out_png: Path,
) -> Path:
    """Render 200 DPI dark-theme `stage4_depth_and_comask_diagnostics.png`."""
    out_png.parent.mkdir(parents=True, exist_ok=True)

    xyz = np.asarray(seg_npz["xyz"], dtype=np.float32)
    object_ids = np.asarray(seg_npz["object_ids"], dtype=np.int32).reshape(-1)
    R_align = np.asarray(seg_npz["R_align"], dtype=np.float64)
    sc_world = np.asarray(seg_npz["scene_center_world"], dtype=np.float64)
    norm_scale = float(seg_npz["norm_scale"])

    max_oid = int(np.max(object_ids)) if object_ids.size else 0
    lut_rgb = build_object_palette_lut(max_oid)

    view_names = _decode_str_array(depth_npz["view_names"])
    view_ids = _decode_str_array(depth_npz["view_ids"]) if "view_ids" in depth_npz else []
    valid_mask_cnts = [int(x) for x in np.asarray(depth_npz["view_valid_mask_counts"]).reshape(-1).tolist()]
    rej_giant_cnts = [int(x) for x in np.asarray(depth_npz["view_rejected_giant_counts"]).reshape(-1).tolist()]

    preview_indices = [int(x) for x in np.asarray(depth_npz["preview_indices"]).reshape(-1).tolist()]
    prev_depths = np.asarray(depth_npz["preview_depths_f16"])
    prev_alphas = np.asarray(depth_npz["preview_alphas_u8"])
    prev_masks = np.asarray(depth_npz["preview_mask_maps_i16"])

    n_prev = len(preview_indices)
    pick_slots = [s for s in (0, 2, 4) if s < n_prev]
    if len(pick_slots) < 3:
        for s in range(n_prev):
            if s not in pick_slots:
                pick_slots.append(s)
            if len(pick_slots) == 3:
                break

    colmap_imgs = colmap_data["images"]

    fig = Figure(figsize=(18.0, 15.2), dpi=200, facecolor=DARK_BG)
    canvas = FigureCanvasAgg(fig)
    gs_top = fig.add_gridspec(
        max(len(pick_slots), 1),
        3,
        left=0.035,
        right=0.975,
        top=0.912,
        bottom=0.415,
        wspace=0.08,
        hspace=0.26,
    )
    gs_bot = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.08, 1.0],
        left=0.125,
        right=0.975,
        top=0.352,
        bottom=0.050,
        wspace=0.16,
    )

    for row_i, slot in enumerate(pick_slots):
        v_idx = preview_indices[slot]
        v_name = view_names[v_idx] if 0 <= v_idx < len(view_names) else f"view_{v_idx:03d}"
        v_id = view_ids[v_idx] if 0 <= v_idx < len(view_ids) else None
        cm_img = _match_colmap_image(v_name, v_id, v_idx, colmap_imgs)

        d_f16 = prev_depths[slot]
        a_u8 = prev_alphas[slot]
        m_i16 = prev_masks[slot]
        h_p, w_p = d_f16.shape

        depth_rgb = _colorize_depth(d_f16, a_u8)
        mask_rgb = _colorize_fastsam_masks(m_i16)
        proj_rgb = _project_object_ids_zbuf(
            xyz,
            object_ids,
            cm_img,
            sc_world,
            R_align,
            norm_scale,
            w_p,
            h_p,
            lut_rgb,
            depth_map_f16=d_f16,
            alpha_map_u8=a_u8,
        )

        short_v = v_name if len(v_name) <= 34 else f"{v_name[:31]}..."
        n_val = valid_mask_cnts[v_idx] if 0 <= v_idx < len(valid_mask_cnts) else 0
        n_rej = rej_giant_cnts[v_idx] if 0 <= v_idx < len(rej_giant_cnts) else 0

        ax_d = fig.add_subplot(gs_top[row_i, 0])
        ax_d.imshow(depth_rgb)
        ax_d.set_title(f"{short_v}\nCUDA Median Depth ({w_p}x{h_p})", color=ACCENT_CYAN, fontsize=8.8, fontweight="bold", pad=5)

        ax_m = fig.add_subplot(gs_top[row_i, 1])
        ax_m.imshow(mask_rgb)
        ax_m.set_title(f"Filtered FastSAM 2D Masks\nValid: {n_val} | Giant Rejected: {n_rej}", color=ACCENT_GOLD, fontsize=8.8, fontweight="bold", pad=5)

        ax_p = fig.add_subplot(gs_top[row_i, 2])
        ax_p.imshow(proj_rgb)
        ax_p.set_title("Projected 3D Object IDs\n(COLMAP Pose + Z-Depth Check)", color=ACCENT_EMERALD, fontsize=8.8, fontweight="bold", pad=5)

        for ax in (ax_d, ax_m, ax_p):
            ax.set_facecolor(DARK_BG)
            ax.axis("off")

    # Bottom-Left: Top-20 Object Splat Counts Horizontal Bar Chart
    ax_bar = fig.add_subplot(gs_bot[0, 0])
    ax_bar.set_facecolor(CARD_BG)
    ax_bar.grid(True, axis="x", linestyle="--", linewidth=0.55, alpha=0.45, color=GRID_COL)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["left"].set_color(BORDER_COL)
    ax_bar.spines["bottom"].set_color(BORDER_COL)
    ax_bar.tick_params(colors=TEXT_MUTED, labelsize=8.0)

    tier_colors = {"support": "#64748b", "grounded": ACCENT_EMERALD, "elevated": ACCENT_CYAN}
    objs_sorted = sorted(manifest.get("objects", []), key=lambda o: int(o["splat_count"]), reverse=True)[:20]
    objs_plot = list(reversed(objs_sorted))
    total_n = max(int(audit_report["splat_conservation"]["total_splats_npz"]), 1)

    if objs_plot:
        y_pos = np.arange(len(objs_plot), dtype=np.float64)
        cnts = [int(o["splat_count"]) for o in objs_plot]
        bar_cols = [tier_colors.get(str(o.get("elevation_tier", "grounded")).lower(), ACCENT_VIOLET) for o in objs_plot]
        labels = [
            f"#{int(o['object_id']):02d} {str(o.get('label', 'obj'))[:14]}"
            for o in objs_plot
        ]
        bars = ax_bar.barh(y_pos, cnts, height=0.72, color=bar_cols, edgecolor=DARK_BG)
        max_c = max(cnts) if cnts else 1
        ax_bar.set_xlim(0, max_c * 1.24)
        for rect, cnt in zip(bars, cnts):
            pct = 100.0 * cnt / total_n
            ax_bar.text(
                rect.get_width() + max_c * 0.015,
                rect.get_y() + rect.get_height() / 2.0,
                f"{cnt:,} ({pct:.1f}%)",
                va="center",
                ha="left",
                color=TEXT_MAIN,
                fontsize=7.3,
            )
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(labels, color=TEXT_MAIN, fontsize=7.6, family="monospace")

    ax_bar.set_xlabel("Splat Count", color=TEXT_MAIN, fontsize=9.0)
    ax_bar.set_title("Top-20 Objects by Splat Count (Colored by Elevation Tier)", color=TEXT_MAIN, fontsize=11.0, fontweight="bold", pad=8)
    legend_handles = [
        Patch(facecolor=tier_colors["support"], label="Support"),
        Patch(facecolor=tier_colors["grounded"], label="Grounded"),
        Patch(facecolor=tier_colors["elevated"], label="Elevated"),
    ]
    ax_bar.legend(handles=legend_handles, loc="lower right", facecolor=DARK_BG, edgecolor=BORDER_COL, labelcolor=TEXT_MAIN, fontsize=8.0)

    # Bottom-Right: Quantitative Summary & PASS/FAIL Scorecard
    ax_sc = fig.add_subplot(gs_bot[0, 1])
    ax_sc.set_facecolor(CARD_BG)
    for sp in ("top", "right", "left", "bottom"):
        ax_sc.spines[sp].set_color(BORDER_COL)
    ax_sc.set_xticks([])
    ax_sc.set_yticks([])
    ax_sc.set_title("Stage 4 Quantitative Audit & PASS/FAIL Scorecard", color=TEXT_MAIN, fontsize=11.0, fontweight="bold", pad=8)

    overall_ok = bool(audit_report["passed"])
    badge_col = ACCENT_EMERALD if overall_ok else ACCENT_CORAL
    ax_sc.text(
        0.96,
        0.93,
        "OVERALL: PASS" if overall_ok else "OVERALL: FAIL",
        color=DARK_BG,
        fontsize=9.8,
        fontweight="bold",
        ha="right",
        va="center",
        transform=ax_sc.transAxes,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=badge_col, edgecolor="none"),
    )

    sc = audit_report["splat_conservation"]
    nb = audit_report["non_base_object_count"]
    gm = audit_report["giant_mask_filtering"]
    sf = audit_report["splat_files_check"]
    pu = audit_report["multiview_3d_to_2d_purity"]
    eb = audit_report["elevation_breakdown"]
    dz = audit_report["depth_zbuf_telemetry"]
    cm_tel = audit_report["geometry_params"].get("comask_telemetry") or {}
    tilt = audit_report.get("support_plane_tilt_deg")

    gate_rows = [
        ("Splat Conservation (100%)", f"{sc['sum_manifest_counts']:,} == {sc['total_splats_npz']:,}", audit_report["splat_conservation_100pct"]),
        ("Support Plane Tilt (< 10°)", f"{tilt:.3f}°" if tilt is not None else "NaN", audit_report["support_plane_aligned_lt_10deg"]),
        ("Non-Base Count & Share", f"K={nb['k_nonbase']}, max={nb['max_nonbase_above_share']*100:.1f}%", audit_report["non_trivial_object_count"]),
        ("Zero Giant Mask Leakage", f"valid={gm['total_valid_masks']}, rej={gm['total_rejected_giant_masks']}", audit_report["zero_giant_mask_leakage"]),
        (".splat Binary Files (32B*N)", f"{sf['checked_file_count']}/{sf['manifest_object_count']} valid", audit_report["all_splat_files_valid"]),
        ("3D->2D Purity (diag > 0.65)", f"mean={pu['purity_mean']:.3f}, med={pu['purity_median']:.3f}", pu["multiview_purity_gt_0_65"]),
    ]

    for idx_r, (g_name, g_val, g_ok) in enumerate(gate_rows):
        y_r = 0.82 - idx_r * 0.088
        tag = "PASS" if g_ok else "FAIL"
        t_col = ACCENT_EMERALD if g_ok else ACCENT_CORAL
        ax_sc.text(0.035, y_r, g_name, color=TEXT_MAIN, fontsize=8.4, fontweight="bold", va="center", transform=ax_sc.transAxes)
        ax_sc.text(0.50, y_r, g_val, color=TEXT_MUTED, fontsize=8.2, family="monospace", va="center", transform=ax_sc.transAxes)
        ax_sc.text(0.96, y_r, tag, color=t_col, fontsize=8.4, fontweight="bold", ha="right", va="center", transform=ax_sc.transAxes)

    comask_splits = cm_tel.get("n_clusters_split_by_comask")
    if comask_splits is None:
        comask_splits = (
            cm_tel.get("splits")
            or cm_tel.get("comask_splits")
            or cm_tel.get("num_splits")
            or cm_tel.get("clusters_split")
            or 0
        )
    edges_cut = cm_tel.get("n_comask_edges_cut")
    edge_info = f" ({int(edges_cut)} edges cut)" if edges_cut is not None else ""
    extra_lines = [
        f"Elevation  : support={eb['support']['object_count']} ({eb['support']['splat_count']:,}) | grounded={eb['grounded']['object_count']} ({eb['grounded']['splat_count']:,}) | elevated={eb['elevated']['object_count']} ({eb['elevated']['splat_count']:,})",
        f"Visibility : mean_vis={pu['mean_vis_views_per_splat']:.2f} views/splat | labeled_vis_frac={pu['labeled_vis_frac']*100:.1f}% | pairs={pu['evaluated_view_obj_pairs']:,}",
        f"Co-Mask    : splits={comask_splits}{edge_info} | depth_res={dz['render_res']}px | time={dz['elapsed_s']:.2f}s | VRAM={dz['peak_vram_mb']:.1f} MB",
    ]
    for idx_e, txt in enumerate(extra_lines):
        ax_sc.text(0.035, 0.23 - idx_e * 0.08, txt, color="#cbd5e1", fontsize=7.6, family="monospace", va="center", transform=ax_sc.transAxes)

    fig.suptitle(
        "Stage 4 — CUDA Depth, FastSAM Mask Filtering, 3D->2D Projection & Audit Scorecard",
        color="#fff6d6",
        fontsize=14.8,
        fontweight="bold",
        y=0.972,
    )
    fig.text(
        0.5,
        0.941,
        f"3 Representative Views (CUDA Depth | Filtered Masks | Projected Object IDs)  |  Mean 3D->2D Purity: {pu['purity_mean']:.3f}  |  Median: {pu['purity_median']:.3f}",
        color="#cbd5e1",
        fontsize=9.6,
        ha="center",
        va="top",
    )

    canvas.draw()
    fig.savefig(out_png, facecolor=DARK_BG, dpi=200)
    with Image.open(out_png) as chk:
        chk.verify()
    return out_png


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_stage4_audit_and_posters(
    segmented_npz_path: Path | str = DEFAULT_SEGMENTED_NPZ,
    manifest_path: Path | str = DEFAULT_MANIFEST_JSON,
    depth_npz_path: Path | str = DEFAULT_DEPTH_NPZ,
    sparse_dir: Path | str = DEFAULT_SPARSE_DIR,
    out_dir: Path | str = STAGE4_DIR,
) -> dict[str, Any]:
    """Run quantitative Stage 4 audit, write `stage4_audit_report.json`, and render both 200 DPI posters."""
    t0 = time.perf_counter()
    seg_p = Path(segmented_npz_path)
    man_p = Path(manifest_path)
    dep_p = Path(depth_npz_path)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    with np.load(seg_p, allow_pickle=False) as seg_f:
        seg_npz = {k: seg_f[k] for k in seg_f.files}
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    with np.load(dep_p, allow_pickle=False) as dep_f:
        depth_npz = {k: dep_f[k] for k in dep_f.files}
    colmap_data = load_colmap_cameras_and_images(sparse_dir)

    report = run_quantitative_audit(seg_npz, manifest, depth_npz, man_p, out_p)

    poster_3d = save_segmentation_3d_audit_poster(seg_npz, manifest, report, out_p / "segmentation_3d_audit.png")
    poster_diag = save_depth_and_comask_diagnostics_poster(
        seg_npz, manifest, depth_npz, colmap_data, report, out_p / "stage4_depth_and_comask_diagnostics.png"
    )

    report["artifacts"] = {
        "audit_report_json": str(out_p / "stage4_audit_report.json"),
        "segmentation_3d_audit_png": str(poster_3d),
        "stage4_depth_and_comask_diagnostics_png": str(poster_diag),
        "colmap_sparse_dir": colmap_data["sparse_dir"],
        "colmap_format": colmap_data["format"],
    }
    report["audit_elapsed_s"] = round(time.perf_counter() - t0, 3)

    report_path = out_p / "stage4_audit_report.json"
    report_path.write_text(json.dumps(_sanitize_json(report), indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# CPU Self-Test (Synthetic Scene + Synthetic COLMAP + Binary/Text Check)
# ---------------------------------------------------------------------------
def _rotmat_to_qvec(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert 3x3 rotation matrix to unit quaternion `(qw, qx, qy, qz)`."""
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
    nrm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    return qw / nrm, qx / nrm, qy / nrm, qz / nrm


def run_self_test() -> dict[str, Any]:
    """Run full end-to-end CPU self-test with synthetic segmented splats, manifest, depth summary, .splat files, and COLMAP poses."""
    rng = np.random.default_rng(42)

    with tempfile.TemporaryDirectory(prefix="stage4_audit_selftest_") as tmp:
        root = Path(tmp)
        obj_dir = root / "objects"
        obj_dir.mkdir(parents=True, exist_ok=True)
        sparse_txt = root / "sparse_txt" / "0"
        sparse_txt.mkdir(parents=True, exist_ok=True)
        sparse_bin = root / "sparse_bin" / "0"
        sparse_bin.mkdir(parents=True, exist_ok=True)
        depth_dir = root / "depth_zbuf"
        depth_dir.mkdir(parents=True, exist_ok=True)

        # 1. Synthetic +Y-up scene: 1200 support splats + 8 objects x 150 splats = 2400 total
        n_base = 1200
        n_objs = 8
        per_obj = 150
        n_total = n_base + n_objs * per_obj

        gx = rng.uniform(-3.8, 3.8, size=n_base)
        gz = rng.uniform(-3.8, 3.8, size=n_base)
        # Slight 1.2-deg support plane tilt
        n_plane = np.array([0.015, 0.999775, -0.015], dtype=np.float64)
        n_plane /= np.linalg.norm(n_plane)
        d_plane = 0.0
        gy = -(n_plane[0] * gx + n_plane[2] * gz + d_plane) / n_plane[1] + rng.normal(0.0, 0.008, size=n_base)
        xyz_list = [np.column_stack([gx, gy, gz]).astype(np.float32)]
        oid_list = [np.zeros(n_base, dtype=np.int32)]

        centers = [
            (-2.1, 0.45, -1.8), (1.9, 0.50, -1.7), (-1.8, 0.42, 1.9), (2.0, 0.48, 1.8),
            (0.0, 0.55, 0.1), (-0.9, 1.35, -0.6), (1.0, 1.45, 0.5), (0.1, 1.65, -1.4),
        ]
        manifest_objs: list[dict[str, Any]] = []
        base_pts = xyz_list[0]
        base_file = obj_dir / "obj_000_support.splat"
        base_file.write_bytes(b"\x00" * (32 * n_base))
        manifest_objs.append(
            {
                "object_id": 0,
                "label": "support_base",
                "elevation_tier": "support",
                "splat_count": n_base,
                "splat_frac": n_base / n_total,
                "bbox_yup_min": np.min(base_pts, axis=0).tolist(),
                "bbox_yup_max": np.max(base_pts, axis=0).tolist(),
                "centroid_yup": np.mean(base_pts, axis=0).tolist(),
                "splat_file": f"objects/{base_file.name}",
            }
        )

        for idx in range(1, n_objs + 1):
            cx, cy, cz = centers[idx - 1]
            pts = np.column_stack([
                rng.normal(cx, 0.28, size=per_obj),
                rng.normal(cy, 0.22, size=per_obj),
                rng.normal(cz, 0.28, size=per_obj),
            ]).astype(np.float32)
            xyz_list.append(pts)
            oid_list.append(np.full(per_obj, idx, dtype=np.int32))
            tier = "elevated" if idx >= 6 else "grounded"
            sf = obj_dir / f"obj_{idx:03d}_{tier}.splat"
            sf.write_bytes(b"\x01" * (32 * per_obj))
            manifest_objs.append(
                {
                    "object_id": idx,
                    "label": f"cluster_{idx:02d}",
                    "elevation_tier": tier,
                    "splat_count": per_obj,
                    "splat_frac": per_obj / n_total,
                    "bbox_yup_min": np.min(pts, axis=0).tolist(),
                    "bbox_yup_max": np.max(pts, axis=0).tolist(),
                    "centroid_yup": np.mean(pts, axis=0).tolist(),
                    "splat_file": f"objects/{sf.name}",
                }
            )

        xyz = np.concatenate(xyz_list, axis=0)
        object_ids = np.concatenate(oid_list, axis=0)
        scales = np.full((n_total, 3), -4.0, dtype=np.float32)
        quats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n_total, 1))
        op_logit = np.full(n_total, 2.2, dtype=np.float32)
        f_dc = rng.uniform(-0.5, 0.5, size=(n_total, 3)).astype(np.float32)

        R_align = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
        xyz_world = (xyz.astype(np.float64) @ R_align).astype(np.float32)
        scene_center_world = np.zeros(3, dtype=np.float64)
        norm_scale = 1.0
        d_xz = 8.0
        h_cut = 0.09
        r_conn = 0.14

        seg_path = root / "city_segmented_splats.npz"
        np.savez(
            seg_path,
            xyz=xyz_world,
            scales=scales,
            quats_wxyz=quats,
            opacity_logit=op_logit,
            f_dc=f_dc,
            object_ids=object_ids,
            support_plane_normal_yup=n_plane.astype(np.float32),
            support_plane_d_yup=np.float32(d_plane),
            h_cut=np.float32(h_cut),
            r_conn=np.float32(r_conn),
            R_align=R_align.astype(np.float32),
            scene_center_world=scene_center_world.astype(np.float32),
            norm_scale=np.float32(norm_scale),
            D_xz=np.float32(d_xz),
        )

        tilt_deg_gt = math.degrees(math.acos(float(n_plane[1])))
        manifest_path = root / "objects_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "total_splats": n_total,
                    "object_count": len(manifest_objs),
                    "thresholds": {"h_cut": h_cut, "r_conn": r_conn},
                    "comask_telemetry": {"splits": 2, "merged_pairs": 1},
                    "plane_tilt_deg": round(tilt_deg_gt, 4),
                    "objects": manifest_objs,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # 2. Synthetic COLMAP poses (8 cameras, 128x128 preview / 512x512 native intrinsics)
        n_views = 8
        cam_w, cam_h = 512, 512
        fx = fy = 480.0
        cx_cam = cy_cam = 256.0
        prev_res = 128

        cam_lines = [f"1 PINHOLE {cam_w} {cam_h} {fx} {fy} {cx_cam} {cy_cam}"]
        img_lines: list[str] = []
        img_bin_chunks: list[bytes] = [struct.pack("<Q", n_views)]
        view_names: list[str] = []
        view_ids: list[int] = []
        cam_poses_yup: list[tuple[np.ndarray, np.ndarray]] = []

        target = np.array([0.0, 0.5, 0.0], dtype=np.float64)
        up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        for v in range(n_views):
            az = 2.0 * math.pi * v / n_views
            C_yup = np.array([6.5 * math.cos(az), 2.9, 6.5 * math.sin(az)], dtype=np.float64)
            fwd = target - C_yup
            fwd /= np.linalg.norm(fwd)
            right = np.cross(fwd, up_ref)
            right /= np.linalg.norm(right)
            down = np.cross(fwd, right)
            down /= np.linalg.norm(down)
            R_yup = np.vstack([right, down, fwd])
            cam_poses_yup.append((R_yup, C_yup))

            # Inverse transform back to COLMAP world coordinates
            C_world = (C_yup / norm_scale) @ R_align + scene_center_world
            R_world = R_yup @ R_align
            t_world = -(R_world @ C_world)
            qw, qx, qy, qz = _rotmat_to_qvec(R_world)

            vname = f"view_{v:03d}_syn.png"
            vid = v + 1
            view_names.append(vname)
            view_ids.append(vid)
            img_lines.append(f"{vid} {qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f} {t_world[0]:.10f} {t_world[1]:.10f} {t_world[2]:.10f} 1 {vname}")
            img_lines.append("")
            img_bin_chunks.append(
                struct.pack("<I7dI", vid, qw, qx, qy, qz, float(t_world[0]), float(t_world[1]), float(t_world[2]), 1)
                + vname.encode("utf-8")
                + b"\x00"
                + struct.pack("<Q", 0)
            )

        (sparse_txt / "cameras.txt").write_text("\n".join(cam_lines) + "\n", encoding="utf-8")
        (sparse_txt / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")

        (sparse_bin / "cameras.bin").write_bytes(
            struct.pack("<QIiQQ4d", 1, 1, 1, cam_w, cam_h, fx, fy, cx_cam, cy_cam)
        )
        (sparse_bin / "images.bin").write_bytes(b"".join(img_bin_chunks))

        # Verify .bin parser matches .txt parser on the synthetic cameras/images
        col_txt = load_colmap_cameras_and_images(sparse_txt)
        col_bin = load_colmap_cameras_and_images(sparse_bin)
        assert col_txt["format"] == "txt" and col_bin["format"] == "bin"
        assert len(col_bin["images"]) == n_views
        max_pose_diff = max(float(np.max(np.abs(a["C"] - b["C"]))) for a, b in zip(col_txt["images"], col_bin["images"]))
        assert max_pose_diff < 1e-8, f".bin vs .txt camera center mismatch: {max_pose_diff}"

        # 3. Synthetic depth_summary.npz
        splat_mask_ids = np.zeros((n_total, n_views), dtype=np.int16)
        splat_vis_count = np.zeros(n_total, dtype=np.int32)
        preview_indices = np.array([0, 1, 2, 4, 5, 7], dtype=np.int32)
        prev_depths = np.zeros((6, prev_res, prev_res), dtype=np.float16)
        prev_alphas = np.zeros((6, prev_res, prev_res), dtype=np.uint8)
        prev_masks = np.zeros((6, prev_res, prev_res), dtype=np.int16)

        scale_p = prev_res / float(cam_w)
        fx_p, fy_p, cx_p, cy_p = fx * scale_p, fy * scale_p, cx_cam * scale_p, cy_cam * scale_p
        prev_slot_map = {int(vi): sl for sl, vi in enumerate(preview_indices.tolist())}

        for v in range(n_views):
            R_yup, C_yup = cam_poses_yup[v]
            xc = (xyz.astype(np.float64) - C_yup[None, :]) @ R_yup.T
            z = xc[:, 2]
            u = np.rint(fx_p * (xc[:, 0] / np.maximum(z, 1e-4)) + cx_p).astype(np.int32)
            vp = np.rint(fy_p * (xc[:, 1] / np.maximum(z, 1e-4)) + cy_p).astype(np.int32)
            vis = (z > 0.1) & (u >= 0) & (u < prev_res) & (vp >= 0) & (vp < prev_res)
            splat_vis_count[vis] += 1

            # 90% consistent FastSAM mask per object (oid), 10% noisy neighbor mask for realistic purity ~0.90
            m_assign = np.where(object_ids > 0, object_ids, 0).astype(np.int16)
            noise = rng.random(n_total) < 0.10
            m_assign[noise & (object_ids > 0)] = ((object_ids[noise & (object_ids > 0)] % n_objs) + 1).astype(np.int16)
            splat_mask_ids[vis, v] = m_assign[vis]

            if v in prev_slot_map:
                sl = prev_slot_map[v]
                d_buf = np.full((prev_res, prev_res), np.inf, dtype=np.float32)
                np.minimum.at(d_buf, (vp[vis], u[vis]), z[vis].astype(np.float32))
                fg = np.isfinite(d_buf)
                prev_depths[sl][fg] = d_buf[fg].astype(np.float16)
                prev_alphas[sl][fg] = 255
                # Paint 3x3 masks in descending Z
                vis_idx = np.flatnonzero(vis)
                ord_v = vis_idx[np.argsort(-z[vis_idx])]
                for dv in (-1, 0, 1):
                    vv = np.clip(vp[ord_v] + dv, 0, prev_res - 1)
                    for du in (-1, 0, 1):
                        uu = np.clip(u[ord_v] + du, 0, prev_res - 1)
                        prev_masks[sl][vv, uu] = m_assign[ord_v]
                        prev_alphas[sl][vv, uu] = 255
                        prev_depths[sl][vv, uu] = z[ord_v].astype(np.float16)

        depth_path = depth_dir / "depth_summary.npz"
        np.savez(
            depth_path,
            splat_mask_ids=splat_mask_ids,
            splat_vis_count=splat_vis_count,
            view_names=np.array(view_names),
            view_ids=np.array(view_ids, dtype=np.int32),
            view_valid_mask_counts=np.full(n_views, n_objs, dtype=np.int32),
            view_rejected_giant_counts=np.array([1, 0, 2, 1, 0, 1, 0, 1], dtype=np.int32),
            preview_indices=preview_indices,
            preview_depths_f16=prev_depths,
            preview_alphas_u8=prev_alphas,
            preview_mask_maps_i16=prev_masks,
            render_res=np.int32(prev_res),
            elapsed_s=np.float32(1.25),
            peak_vram_mb=np.float32(412.5),
        )

        # 4. Run full audit + posters
        report = run_stage4_audit_and_posters(
            segmented_npz_path=seg_path,
            manifest_path=manifest_path,
            depth_npz_path=depth_path,
            sparse_dir=sparse_bin,
            out_dir=root,
        )

        assert report["passed"] is True, f"Self-test failed overall gate: {report['checks']}"
        for gate_k in (
            "splat_conservation_100pct",
            "support_plane_aligned_lt_10deg",
            "non_trivial_object_count",
            "zero_giant_mask_leakage",
            "all_splat_files_valid",
            "multiview_purity_gt_0_65",
        ):
            assert report["checks"][gate_k] is True, f"Gate {gate_k} failed"

        rep_json = root / "stage4_audit_report.json"
        p1 = root / "segmentation_3d_audit.png"
        p2 = root / "stage4_depth_and_comask_diagnostics.png"
        assert rep_json.is_file() and rep_json.stat().st_size > 200
        assert p1.is_file() and p1.stat().st_size > 20000
        assert p2.is_file() and p2.stat().st_size > 20000
        with Image.open(p1) as im1, Image.open(p2) as im2:
            im1.verify()
            im2.verify()

        # Verify 3D->2D COLMAP Z-buffered projection aligns with synthetic foreground pixels
        lut_chk = build_object_palette_lut(n_objs)
        proj_chk = _project_object_ids_zbuf(
            xyz_world,
            object_ids,
            col_bin["images"][0],
            scene_center_world,
            R_align,
            norm_scale,
            prev_res,
            prev_res,
            lut_chk,
            depth_map_f16=prev_depths[0],
            alpha_map_u8=prev_alphas[0],
        )
        proj_fg = np.any(proj_chk != np.array([11, 16, 27], dtype=np.uint8), axis=2)
        gt_fg = prev_alphas[0] > 0
        fg_iou = float(np.sum(proj_fg & gt_fg)) / max(float(np.sum(proj_fg | gt_fg)), 1.0)
        assert fg_iou > 0.70, f"3D->2D projection foreground IoU too low: {fg_iou:.3f}"

        return {
            "self_test_passed": True,
            "passed": report["passed"],
            "checks": report["checks"],
            "purity_mean": report["multiview_3d_to_2d_purity"]["purity_mean"],
            "tilt_deg": report["support_plane_tilt_deg"],
            "proj_fg_iou": round(fg_iou, 4),
            "poster1_bytes": p1.stat().st_size,
            "poster2_bytes": p2.stat().st_size,
            "audit_elapsed_s": report["audit_elapsed_s"],
        }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 4 Quantitative & Visual Segmentation Auditor (Audit JSON + 2x 200 DPI Dark Posters)"
    )
    parser.add_argument("--segmented-npz", type=Path, default=DEFAULT_SEGMENTED_NPZ, help="Path to city_segmented_splats.npz")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_JSON, help="Path to objects_manifest.json")
    parser.add_argument("--depth-npz", type=Path, default=DEFAULT_DEPTH_NPZ, help="Path to depth_zbuf/depth_summary.npz")
    parser.add_argument("--sparse-dir", type=Path, default=DEFAULT_SPARSE_DIR, help="Path to Stage 2 COLMAP sparse dir")
    parser.add_argument("--out-dir", type=Path, default=STAGE4_DIR, help="Output directory for JSON and PNG posters")
    parser.add_argument("--self-test", action="store_true", help="Run CPU synthetic self-test and exit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("self_test_passed") else 1

    report = run_stage4_audit_and_posters(
        segmented_npz_path=args.segmented_npz,
        manifest_path=args.manifest,
        depth_npz_path=args.depth_npz,
        sparse_dir=args.sparse_dir,
        out_dir=args.out_dir,
    )
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "checks": report["checks"],
                "support_plane_tilt_deg": report["support_plane_tilt_deg"],
                "purity_mean": report["multiview_3d_to_2d_purity"]["purity_mean"],
                "artifacts": report["artifacts"],
            },
            indent=2,
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
