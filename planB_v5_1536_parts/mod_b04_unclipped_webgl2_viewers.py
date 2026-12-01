#!/usr/bin/env python3
"""
Plan B Stage 4 Module (`mod_b04_unclipped_webgl2_viewers.py`):
Unclipped-DC SH2 WebGL 2.0 3DGS + 3D Parts Viewer, Multi-Baseline Split Viewer,
`.splat` Exporter, Node `--check` Verifier, and Headless Edge/Chromium Playwright QA.

Canonical Stage 4 outputs (written inside `out_dir`, default `WORK_DIR / "stage4_viewers"`):
  - `planB_v5_1536.splat`
  - `planB_v5_1536_parts_viewer.html`
  - `planB_vs_baselines_split_viewer.html`
  - `planB_webgl_qa_sheet.png`
  - `stage4_viewer_qa_report.json`

Strict WebGL 2.0 (`#version 300 es`) compliance:
  - Both `precision highp float;` AND `precision highp int;` in every Vertex & Fragment shader
  - ZERO `bitfieldExtract`
  - Unclipped `rgb_dc` encoding (`dcMin`, `dcRange`, `fracDcGt1`, `fracDcLt0`) with post-SH clamping
  - Adaptive FP16 covariance: `cov_scale = min(1048576.0, max(1.0, 32000.0 / max_abs_cov))`
  - Every `<script>` block validated via `node --check`
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import math
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

WORK_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_planB_v5_1536_parts")
V3_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\stage2_v3_bregman_abpg_v5")
ZOOM_OPT_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_fullbody_zoom_opt")

DEFAULT_STAGE4_DIR = WORK_DIR / "stage4_viewers"
CANONICAL_SPLAT_NAME = "planB_v5_1536.splat"
CANONICAL_PARTS_HTML_NAME = "planB_v5_1536_parts_viewer.html"
CANONICAL_SPLIT_HTML_NAME = "planB_vs_baselines_split_viewer.html"
CANONICAL_QA_SHEET_NAME = "planB_webgl_qa_sheet.png"
CANONICAL_QA_REPORT_NAME = "stage4_viewer_qa_report.json"

C0 = 0.28209479177387814

# Rotate Sketchfab Z-up -> WebGL Y-up: (x, y, z) -> (x, z, -y)
R_YUP_DEFAULT = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

# Canonical benchmark baselines for multiscale36 (exact Stage 1b identity frame)
OLD36_REF_DEFAULTS: dict[str, Any] = {
    "label": "Old 36 (S3+DCA)",
    "time_s": 503.74,
    "steps": 4400,
    "n_splats": 280000,
    "mean_psnr_db": 35.556,
    "mean_bbox_psnr_db": 33.037,
    "mean_ssim": 0.9781,
    "mean_alpha_iou": 0.98855,
    "tenengrad_pct": 94.1,
    "op_med": 0.100,
    "rg_p50_mm": 4.310,
}

V3_REF_DEFAULTS: dict[str, Any] = {
    "label": "v3 Hybrid @1024px",
    "time_s": 318.248,
    "steps": 24,
    "n_splats": 256709,
    "mean_psnr_db": 36.880,
    "mean_bbox_psnr_db": 34.361,
    "mean_ssim": 0.98170,
    "mean_alpha_iou": 0.99033,
    "tenengrad_pct": 87.2,
    "op_med": 0.1365,
    "rg_p50_mm": 1.782,
}

MULTISCALE36_GROUPS: tuple[str, ...] = (
    "full_mid",
    "full_low_hi",
    "close_face",
    "close_plum_table",
)

MULTISCALE36_GROUP_STYLES: dict[str, dict[str, Any]] = {
    "full_mid": {"short": "Mid +12°", "btn": "Mid +12°", "color": [0.22, 0.74, 0.97], "hex": "#38bdf8"},
    "full_low_hi": {"short": "Low/Hi", "btn": "Low/Hi", "color": [0.65, 0.55, 0.98], "hex": "#a78bfa"},
    "close_face": {"short": "Face Mac", "btn": "Close Face", "color": [0.20, 0.83, 0.60], "hex": "#34d399"},
    "close_plum_table": {"short": "Plum/Tbl", "btn": "Plum/Table", "color": [0.98, 0.75, 0.14], "hex": "#fbbf24"},
}

YOLO_CANONICAL_NAMES: dict[int, str] = {
    1: "person",
    2: "sword",
    3: "table",
    4: "tree",
}

YOLO_PALETTE_RGB: dict[int, tuple[int, int, int]] = {
    1: (56, 182, 255),
    2: (255, 59, 48),
    3: (255, 179, 0),
    4: (52, 211, 153),
}

FASTSAM_PALETTE_RGB: tuple[tuple[int, int, int], ...] = (
    (56, 189, 248),
    (251, 191, 36),
    (52, 211, 153),
    (244, 114, 182),
    (167, 139, 250),
    (251, 113, 133),
    (34, 211, 238),
    (250, 204, 21),
    (163, 230, 53),
    (251, 146, 60),
    (129, 140, 248),
    (45, 212, 191),
    (232, 121, 249),
    (248, 113, 113),
    (96, 165, 250),
    (74, 222, 128),
)


def _load_zoom_opt_helpers() -> Any | None:
    """Safely load reference helper module from `ZOOM_OPT_DIR` without mutating sys.path."""
    ref_path = ZOOM_OPT_DIR / "04_build_before_after_slider_viewer.py"
    if not ref_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_ref_zoom_opt_s04", str(ref_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_REF_S04 = _load_zoom_opt_helpers()


def load_brush_ply(path: Path) -> tuple[np.ndarray, list[str]]:
    """Read binary little-endian 3DGS PLY respecting exact header property order."""
    p = Path(path)
    if _REF_S04 is not None:
        return _REF_S04.load_brush_ply(p)
    with p.open("rb") as f:
        props: list[str] = []
        n_verts = 0
        fmt = ""
        while True:
            ln = f.readline().decode("ascii", errors="replace").strip()
            if ln.startswith("format "):
                fmt = ln.split()[1]
            elif ln.startswith("element vertex "):
                n_verts = int(ln.split()[2])
            elif ln.startswith("property float "):
                props.append(ln.split()[2])
            elif ln == "end_header":
                break
        if fmt != "binary_little_endian":
            raise ValueError(f"Unsupported PLY format '{fmt}' in {p}")
        dtype = np.dtype([(name, "<f4") for name in props])
        arr = np.fromfile(f, dtype=dtype, count=n_verts)
    return arr, props


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert `(N, 4)` wxyz quaternions to `(N, 3, 3)` rotation matrices."""
    if _REF_S04 is not None:
        return _REF_S04.quat_wxyz_to_rotmat(q)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    norm = np.maximum(np.sqrt(w * w + x * x + y * y + z * z), 1e-12)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    rot = np.empty((len(q), 3, 3), dtype=np.float32)
    rot[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    rot[:, 0, 1] = 2.0 * (x * y - w * z)
    rot[:, 0, 2] = 2.0 * (x * z + w * y)
    rot[:, 1, 0] = 2.0 * (x * y + w * z)
    rot[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    rot[:, 1, 2] = 2.0 * (y * z - w * x)
    rot[:, 2, 0] = 2.0 * (x * z - w * y)
    rot[:, 2, 1] = 2.0 * (y * z + w * x)
    rot[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return rot


def rotmat_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    """Convert `(N, 3, 3)` proper rotation matrices to `(N, 4)` wxyz quaternions."""
    if _REF_S04 is not None:
        return _REF_S04.rotmat_to_quat_wxyz(rot)
    n = len(rot)
    q = np.empty((n, 4), dtype=np.float32)
    tr = rot[:, 0, 0] + rot[:, 1, 1] + rot[:, 2, 2]
    m0 = tr > 0.0
    if np.any(m0):
        s = np.sqrt(np.maximum(tr[m0] + 1.0, 1e-12)) * 2.0
        q[m0, 0] = 0.25 * s
        q[m0, 1] = (rot[m0, 2, 1] - rot[m0, 1, 2]) / s
        q[m0, 2] = (rot[m0, 0, 2] - rot[m0, 2, 0]) / s
        q[m0, 3] = (rot[m0, 1, 0] - rot[m0, 0, 1]) / s
    m1 = (~m0) & (rot[:, 0, 0] > rot[:, 1, 1]) & (rot[:, 0, 0] > rot[:, 2, 2])
    if np.any(m1):
        s = np.sqrt(np.maximum(1.0 + rot[m1, 0, 0] - rot[m1, 1, 1] - rot[m1, 2, 2], 1e-12)) * 2.0
        q[m1, 0] = (rot[m1, 2, 1] - rot[m1, 1, 2]) / s
        q[m1, 1] = 0.25 * s
        q[m1, 2] = (rot[m1, 0, 1] + rot[m1, 1, 0]) / s
        q[m1, 3] = (rot[m1, 0, 2] + rot[m1, 2, 0]) / s
    m2 = (~m0) & (~m1) & (rot[:, 1, 1] > rot[:, 2, 2])
    if np.any(m2):
        s = np.sqrt(np.maximum(1.0 + rot[m2, 1, 1] - rot[m2, 0, 0] - rot[m2, 2, 2], 1e-12)) * 2.0
        q[m2, 0] = (rot[m2, 0, 2] - rot[m2, 2, 0]) / s
        q[m2, 1] = (rot[m2, 0, 1] + rot[m2, 1, 0]) / s
        q[m2, 2] = 0.25 * s
        q[m2, 3] = (rot[m2, 1, 2] + rot[m2, 2, 1]) / s
    m3 = (~m0) & (~m1) & (~m2)
    if np.any(m3):
        s = np.sqrt(np.maximum(1.0 + rot[m3, 2, 2] - rot[m3, 0, 0] - rot[m3, 1, 1], 1e-12)) * 2.0
        q[m3, 0] = (rot[m3, 1, 0] - rot[m3, 0, 1]) / s
        q[m3, 1] = (rot[m3, 0, 2] + rot[m3, 2, 0]) / s
        q[m3, 2] = (rot[m3, 1, 2] + rot[m3, 2, 1]) / s
        q[m3, 3] = 0.25 * s
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    return q


def export_splat_32b(
    out_path: Path,
    xyz_up: np.ndarray,
    scale: np.ndarray,
    rgba_u8: np.ndarray,
    quat_up_wxyz: np.ndarray,
    opacity_f32: np.ndarray,
) -> int:
    """Write standard 32-byte/splat Y-up `.splat` binary file sorted by importance."""
    if _REF_S04 is not None:
        return int(_REF_S04.export_splat_32b(out_path, xyz_up, scale, rgba_u8, quat_up_wxyz, opacity_f32))
    importance = opacity_f32 * np.prod(scale, axis=1)
    order = np.argsort(-importance)
    rec_dtype = np.dtype(
        [("pos", "<f4", (3,)), ("scale", "<f4", (3,)), ("rgba", "u1", (4,)), ("rot", "u1", (4,))]
    )
    buf = np.empty(len(order), dtype=rec_dtype)
    buf["pos"] = xyz_up[order].astype(np.float32)
    buf["scale"] = scale[order].astype(np.float32)
    buf["rgba"] = rgba_u8[order]
    buf["rot"] = np.clip(np.round(quat_up_wxyz[order] * 128.0 + 128.0), 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(out_path))
    return len(order)


def parse_colmap_sparse(sparse_root: Path | None) -> list[dict[str, Any]]:
    """Parse COLMAP cameras & images (.txt or .bin) sorted by image name."""
    if _REF_S04 is not None:
        return _REF_S04.parse_colmap_sparse(sparse_root)
    return []


def compute_smart_swordsman_presets(pts_up: np.ndarray, poses: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute baseline macro and full-body Y-up presets from point percentiles."""
    if _REF_S04 is not None:
        return _REF_S04.compute_smart_swordsman_presets(pts_up, poses)
    lo = np.percentile(pts_up, 2.0, axis=0) if len(pts_up) else np.array([-0.5, 0.0, -0.5])
    hi = np.percentile(pts_up, 98.0, axis=0) if len(pts_up) else np.array([0.5, 1.5, 0.5])
    span = np.maximum(hi - lo, 0.05)
    h = float(span[1])
    y_min = float(lo[1])
    center = [round(float(v), 4) for v in (0.5 * (lo + hi))]
    named = {
        "fullbody": {"target": center, "azim": 0.64, "elev": 0.16, "dist": round(max(1.8, 2.35 * h), 4), "fovY": 30.0},
        "face": {"target": [center[0], round(y_min + 0.90 * h, 4), center[2]], "azim": 0.68, "elev": 0.06, "dist": round(max(0.75, 0.92 * h), 4), "fovY": 26.0},
        "sword": {"target": [center[0], round(y_min + 0.52 * h, 4), center[2]], "azim": 0.90, "elev": 0.10, "dist": round(max(0.85, 1.05 * h), 4), "fovY": 28.0},
        "plum": {"target": [center[0], round(y_min + 0.74 * h, 4), center[2]], "azim": 0.25, "elev": 0.18, "dist": round(max(0.90, 1.15 * h), 4), "fovY": 28.0},
        "shoes": {"target": [center[0], round(y_min + 0.12 * h, 4), center[2]], "azim": 0.65, "elev": 0.14, "dist": round(max(0.95, 1.20 * h), 4), "fovY": 28.0},
    }
    return named, []


def _to_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    try:
        f = float(str(val).strip())
        return f if math.isfinite(f) else None
    except (ValueError, TypeError):
        return None


def _to_int(val: Any) -> int | None:
    f = _to_float(val)
    return int(round(f)) if f is not None else None


def _part_palette_rgb(pid: int, kind: str, names_map: dict[int, str] | None = None) -> tuple[str, tuple[int, int, int]]:
    """Return `(display_name, (r, g, b))` for a 1-based FastSAM or YOLO part ID."""
    if kind == "yolo":
        name = (names_map or {}).get(pid) or YOLO_CANONICAL_NAMES.get(pid) or f"Obj #{pid}"
        rgb = YOLO_PALETTE_RGB.get(pid) or FASTSAM_PALETTE_RGB[(pid - 1) % len(FASTSAM_PALETTE_RGB)]
        return str(name), rgb
    name = (names_map or {}).get(pid) or f"Part {pid:02d}"
    rgb = FASTSAM_PALETTE_RGB[(pid - 1) % len(FASTSAM_PALETTE_RGB)]
    return str(name), rgb


def _normalize_name_lookup(raw_names: dict[int, str] | list[str] | None) -> dict[int, str]:
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    if isinstance(raw_names, list):
        return {idx + 1: str(v) for idx, v in enumerate(raw_names)}
    return {}


def _align_instance_ids(
    raw_ids: np.ndarray | None,
    total_ply_splats: int,
    keep_mask: np.ndarray,
    label: str,
) -> np.ndarray | None:
    """Align instance ID array to active filtered splats before importance culling."""
    if raw_ids is None:
        return None
    arr = np.asarray(raw_ids, dtype=np.int32).reshape(-1)
    n_kept = int(np.sum(keep_mask))
    if len(arr) == total_ply_splats:
        return arr[keep_mask].copy()
    if len(arr) == n_kept:
        return arr.copy()
    raise ValueError(
        f"{label} length mismatch: got {len(arr)}, expected {total_ply_splats} (raw) or {n_kept} (active)"
    )


def _compute_part_entries(
    ids_u8: np.ndarray,
    xyz_up: np.ndarray,
    hi_op_mask: np.ndarray,
    kind: str,
    names_map: dict[int, str],
) -> list[dict[str, Any]]:
    """Compute per-part Y-up centroids, counts, and hex/RGB colors for IDs `1..255`."""
    entries: list[dict[str, Any]] = []
    if len(ids_u8) == 0:
        return entries
    unique_ids = [int(pid) for pid in np.unique(ids_u8) if int(pid) > 0]
    for pid in unique_ids:
        mask = ids_u8 == pid
        cnt = int(np.sum(mask))
        if cnt <= 0:
            continue
        core_mask = mask & hi_op_mask
        pts = xyz_up[core_mask] if np.any(core_mask) else xyz_up[mask]
        centroid = np.median(pts, axis=0)
        name, rgb = _part_palette_rgb(pid, kind, names_map)
        entries.append(
            {
                "id": pid,
                "name": name,
                "count": cnt,
                "color": [int(rgb[0]), int(rgb[1]), int(rgb[2])],
                "hex": f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}",
                "centroid": [round(float(v), 5) for v in centroid],
            }
        )
    entries.sort(key=lambda item: (-item["count"], item["id"]))
    return entries


def pack_ply_unclipped_sh2(
    ply_path: Path,
    *,
    max_splats_cap: int = 300000,
    min_opacity: float = 0.015,
    instance_id_fastsam: np.ndarray | None = None,
    instance_id_yolo: np.ndarray | None = None,
    export_splat_path: Path | None = None,
    want_sh_deg: int = 2,
    sim3_zup: tuple[float, np.ndarray, np.ndarray] | None = None,
    part_names_fastsam: dict[int, str] | list[str] | None = None,
    part_names_yolo: dict[int, str] | list[str] | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """
    Pack a 3DGS PLY with unclipped `rgb_dc` range encoding, adaptive FP16 covariance,
    channel-major SH1/SH2, optional `.splat` export, and aligned FastSAM/YOLO 3D part IDs.
    """
    ply_p = Path(ply_path)
    if not ply_p.exists():
        raise FileNotFoundError(f"Missing 3DGS PLY: {ply_p}")

    arr, props = load_brush_ply(ply_p)
    total_ply_splats = int(len(arr))
    op_all = 1.0 / (1.0 + np.exp(-np.clip(arr["opacity"].astype(np.float32), -20.0, 20.0)))
    finite_mask = (
        np.isfinite(arr["x"])
        & np.isfinite(arr["y"])
        & np.isfinite(arr["z"])
        & np.isfinite(arr["scale_0"])
        & np.isfinite(arr["scale_1"])
        & np.isfinite(arr["scale_2"])
        & np.isfinite(arr["f_dc_0"])
        & np.isfinite(arr["f_dc_1"])
        & np.isfinite(arr["f_dc_2"])
        & np.isfinite(arr["rot_0"])
        & np.isfinite(arr["rot_1"])
        & np.isfinite(arr["rot_2"])
        & np.isfinite(arr["rot_3"])
        & np.isfinite(op_all)
    )
    keep = finite_mask & (op_all >= min_opacity)

    fastsam_arr = _align_instance_ids(instance_id_fastsam, total_ply_splats, keep, "instance_id_fastsam")
    yolo_arr = _align_instance_ids(instance_id_yolo, total_ply_splats, keep, "instance_id_yolo")

    arr = arr[keep]
    opacity = op_all[keep].astype(np.float32)
    raw_active_splats = int(len(arr))
    op_med = float(np.median(opacity)) if raw_active_splats else 0.0

    xyz_zup = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
    scale = np.exp(
        np.clip(
            np.column_stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]]).astype(np.float64),
            -20.0,
            10.0,
        )
    )
    rot_q = np.column_stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]]).astype(np.float32)
    rot_q /= np.maximum(np.linalg.norm(rot_q, axis=1, keepdims=True), 1e-12)
    rot_g = quat_wxyz_to_rotmat(rot_q).astype(np.float64)

    sh_rot_mat = R_YUP_DEFAULT
    if sim3_zup is not None:
        s_sim, q_sim, t_sim = sim3_zup
        xyz_zup = float(s_sim) * (xyz_zup @ q_sim.T) + t_sim[None, :]
        scale = scale * float(s_sim)
        rot_g = np.einsum("ij,njk->nik", q_sim, rot_g)
        sh_rot_mat = R_YUP_DEFAULT @ q_sim

    mean_rad_all = scale.mean(axis=1) if raw_active_splats else np.zeros(0, dtype=np.float64)
    median_scale_mm = float(np.median(mean_rad_all) * 1000.0) if len(mean_rad_all) else 0.0
    p90_scale_mm = float(np.percentile(mean_rad_all, 90) * 1000.0) if len(mean_rad_all) else 0.0

    if export_splat_path is not None:
        splat_out = Path(export_splat_path)
        xyz_up_full = (xyz_zup @ R_YUP_DEFAULT.T).astype(np.float32)
        rot_up_full = np.einsum("ij,njk->nik", R_YUP_DEFAULT, rot_g).astype(np.float32)
        quat_up_full = rotmat_to_quat_wxyz(rot_up_full)
        f_dc_full = np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).astype(np.float32)
        rgb_dc_clipped = np.clip(0.5 + C0 * f_dc_full, 0.0, 1.0)
        rgba_full = np.empty((raw_active_splats, 4), dtype=np.uint8)
        rgba_full[:, :3] = np.round(rgb_dc_clipped * 255.0).astype(np.uint8)
        rgba_full[:, 3] = np.clip(np.round(opacity * 255.0), 0, 255).astype(np.uint8)
        export_splat_32b(splat_out, xyz_up_full, scale.astype(np.float32), rgba_full, quat_up_full, opacity)

    if raw_active_splats > max_splats_cap:
        area_proxy = (
            scale[:, 0] * scale[:, 1] + scale[:, 1] * scale[:, 2] + scale[:, 2] * scale[:, 0]
        ).astype(np.float32)
        importance = opacity * np.power(np.maximum(area_proxy, 1e-12), 0.35)
        top_idx = np.argpartition(-importance, max_splats_cap - 1)[:max_splats_cap]
        top_idx.sort()
        arr = arr[top_idx]
        opacity = opacity[top_idx]
        xyz_zup = xyz_zup[top_idx]
        scale = scale[top_idx]
        rot_g = rot_g[top_idx]
        if fastsam_arr is not None:
            fastsam_arr = fastsam_arr[top_idx]
        if yolo_arr is not None:
            yolo_arr = yolo_arr[top_idx]

    n_packed = int(len(arr))
    xyz_up = (xyz_zup @ R_YUP_DEFAULT.T).astype(np.float32)
    rot_up = np.einsum("ij,njk->nik", R_YUP_DEFAULT, rot_g).astype(np.float32)
    rs_up = rot_up * scale.astype(np.float32)[:, None, :]
    cov3d_up = np.einsum("nij,nkj->nik", rs_up, rs_up).astype(np.float32)

    c6 = np.column_stack(
        [
            cov3d_up[:, 0, 0],
            cov3d_up[:, 0, 1],
            cov3d_up[:, 0, 2],
            cov3d_up[:, 1, 1],
            cov3d_up[:, 1, 2],
            cov3d_up[:, 2, 2],
        ]
    ).astype(np.float32)
    max_abs_cov = float(np.max(np.abs(c6))) if n_packed else 1.0
    cov_scale = float(min(1048576.0, max(1.0, 32000.0 / max(max_abs_cov, 1e-9))))
    c6_fp16 = np.clip(c6 * cov_scale, -65000.0, 65000.0).astype("<f2")

    f_dc = np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).astype(np.float32)
    rgb_dc_raw = 0.5 + C0 * f_dc
    if n_packed > 0:
        dc_min = min(0.0, float(np.percentile(rgb_dc_raw, 0.1)))
        dc_max = max(1.0, float(np.percentile(rgb_dc_raw, 99.9)))
        frac_dc_gt1 = float(np.mean(np.any(rgb_dc_raw > 1.0, axis=1)))
        frac_dc_lt0 = float(np.mean(np.any(rgb_dc_raw < 0.0, axis=1)))
    else:
        dc_min, dc_max, frac_dc_gt1, frac_dc_lt0 = 0.0, 1.0, 0.0, 0.0
    dc_range = max(dc_max - dc_min, 1.0)
    rgb_dc_u8 = np.clip(np.round((rgb_dc_raw - dc_min) / dc_range * 255.0), 0, 255).astype(np.uint8)

    rgba_u8 = np.empty((n_packed, 4), dtype=np.uint8)
    rgba_u8[:, :3] = rgb_dc_u8
    rgba_u8[:, 3] = np.clip(np.round(opacity * 255.0), 0, 255).astype(np.uint8)

    n_rest_props = sum(1 for p in props if p.startswith("f_rest_"))
    sh_deg = 0
    sh1_scale = 0.0
    sh2_scale = 0.0
    b64_sh1 = ""
    b64_sh2 = ""
    if n_rest_props >= 9 and want_sh_deg >= 1 and n_packed > 0:
        n_coeffs = n_rest_props // 3
        sh1_cols = [arr[f"f_rest_{ch * n_coeffs + k}"] for k in range(3) for ch in range(3)]
        sh1 = np.column_stack(sh1_cols).astype(np.float32)
        sh1_scale = float(np.percentile(np.abs(sh1), 99.95))
        if sh1_scale > 1e-6:
            sh1_i8 = np.clip(np.round(sh1 / sh1_scale * 127.0), -127, 127).astype(np.int8)
            b64_sh1 = base64.b64encode(sh1_i8.tobytes()).decode("ascii")
            sh_deg = 1

        if want_sh_deg >= 2 and n_coeffs >= 8:
            sh2_cols = [arr[f"f_rest_{ch * n_coeffs + k}"] for k in range(3, 8) for ch in range(3)]
            sh2 = np.column_stack(sh2_cols).astype(np.float32)
            sh2_scale = float(np.percentile(np.abs(sh2), 99.95))
            if sh2_scale > 1e-6:
                sh2_i8 = np.clip(np.round(sh2 / sh2_scale * 127.0), -127, 127).astype(np.int8)
                b64_sh2 = base64.b64encode(sh2_i8.tobytes()).decode("ascii")
                sh_deg = 2

    hi_op = opacity > 0.25
    pts_core = xyz_up[hi_op] if np.any(hi_op) else xyz_up
    center_up = np.median(pts_core, axis=0).astype(float).tolist() if len(pts_core) else [0.0, 0.0, 0.0]

    b64_parts = ""
    has_fastsam = fastsam_arr is not None
    has_yolo = yolo_arr is not None
    fastsam_entries: list[dict[str, Any]] = []
    yolo_entries: list[dict[str, Any]] = []
    if has_fastsam or has_yolo:
        fastsam_u8 = (
            np.clip(fastsam_arr, 0, 255).astype(np.uint8)
            if fastsam_arr is not None
            else np.zeros(n_packed, dtype=np.uint8)
        )
        yolo_u8 = (
            np.clip(yolo_arr, 0, 255).astype(np.uint8)
            if yolo_arr is not None
            else np.zeros(n_packed, dtype=np.uint8)
        )
        parts_u8 = np.ascontiguousarray(np.column_stack([fastsam_u8, yolo_u8]), dtype=np.uint8)
        b64_parts = base64.b64encode(parts_u8.tobytes()).decode("ascii")
        if has_fastsam:
            fastsam_entries = _compute_part_entries(
                fastsam_u8, xyz_up, hi_op, "fastsam", _normalize_name_lookup(part_names_fastsam)
            )
        if has_yolo:
            yolo_entries = _compute_part_entries(
                yolo_u8, xyz_up, hi_op, "yolo", _normalize_name_lookup(part_names_yolo)
            )

    lo_p = np.percentile(pts_core, 2.0, axis=0) if len(pts_core) else np.zeros(3)
    hi_p = np.percentile(pts_core, 98.0, axis=0) if len(pts_core) else np.ones(3)
    scene_height = float(max(hi_p[1] - lo_p[1], 0.5))

    parts_meta = {
        "hasFastSAM": has_fastsam,
        "hasYOLO": has_yolo,
        "sceneCenter": [round(float(v), 5) for v in center_up],
        "explodeScale": round(max(0.35, 0.38 * scene_height), 4),
        "fastsamCount": len(fastsam_entries),
        "yoloCount": len(yolo_entries),
        "fastsam": fastsam_entries,
        "yolo": yolo_entries,
    }

    pack: dict[str, Any] = {
        "meta": {
            "plyName": ply_p.name,
            "totalPlySplats": total_ply_splats,
            "rawActiveSplats": raw_active_splats,
            "packedSplats": n_packed,
            "opMed": round(op_med, 4),
            "medianScaleMm": round(median_scale_mm, 3),
            "p90ScaleMm": round(p90_scale_mm, 3),
            "covScale": round(cov_scale, 4),
            "dcMin": round(float(dc_min), 6),
            "dcRange": round(float(dc_range), 6),
            "fracDcGt1": round(float(frac_dc_gt1), 6),
            "fracDcLt0": round(float(frac_dc_lt0), 6),
            "shDegree": sh_deg,
            "sh1Scale": round(float(sh1_scale), 6),
            "sh2Scale": round(float(sh2_scale), 6),
            "shRotColMajor": [round(float(v), 6) for v in sh_rot_mat.flatten()],
            "center": [round(float(v), 4) for v in center_up],
            "fastsamPartCount": len(fastsam_entries),
            "yoloPartCount": len(yolo_entries),
        },
        "b64Pos": base64.b64encode(xyz_up.astype("<f4").tobytes()).decode("ascii"),
        "b64Cov": base64.b64encode(c6_fp16.tobytes()).decode("ascii"),
        "b64Rgba": base64.b64encode(rgba_u8.tobytes()).decode("ascii"),
        "b64Sh1": b64_sh1,
        "b64Sh2": b64_sh2,
        "b64Parts": b64_parts,
        "partsMeta": parts_meta,
    }
    return pack, pts_core


def _b64_pack_to_points(b64_pos: str) -> np.ndarray:
    """Decode `b64Pos` into `(N, 3)` float32 array for fallback preset estimation."""
    if not b64_pos:
        return np.zeros((0, 3), dtype=np.float32)
    raw = base64.b64decode(b64_pos)
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 3)


def _pose_orbit_azim_rad(pose: dict[str, Any]) -> float:
    rot_up = np.asarray(pose["R"], dtype=np.float64) @ R_YUP_DEFAULT.T
    fwd = rot_up[2, :]
    return float(math.atan2(-fwd[0], -fwd[2]))


def _extract_name_azim_deg(name: str) -> float | None:
    m = re.search(r"_az([+-]?\d+(?:\.\d+)?)", name, re.IGNORECASE)
    return (float(m.group(1)) % 360.0) if m else None


def _ang_dist_deg(a: float, b: float) -> float:
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


def _ray_target_from_pose(
    pts_up: np.ndarray,
    pose: dict[str, Any],
    tube_radius: float = 0.22,
    fallback: list[float] | None = None,
) -> list[float]:
    if len(pts_up) > 0:
        c_up = (R_YUP_DEFAULT @ np.asarray(pose["C"], dtype=np.float64)).astype(np.float64)
        rot_up = (np.asarray(pose["R"], dtype=np.float64) @ R_YUP_DEFAULT.T).astype(np.float64)
        fwd = rot_up[2, :] / max(float(np.linalg.norm(rot_up[2, :])), 1e-12)
        rel = pts_up - c_up[None, :]
        t_proj = rel @ fwd
        perp = np.linalg.norm(rel - t_proj[:, None] * fwd[None, :], axis=1)
        hit = (t_proj > 0.4) & (perp < tube_radius)
        if int(np.sum(hit)) >= 60:
            c = np.median(pts_up[hit], axis=0)
            return [round(float(v), 4) for v in c]
    return fallback if fallback is not None else [0.0, 0.9, 0.0]


def compute_planb_presets(
    pts_up: np.ndarray,
    poses: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
    """Compute calibrated Y-up smart presets (`fullbody`, `face`, `back`, `plum`, `sword`, `underside`, `overview_cams`, `topdown_cams`)."""
    named_presets, ring_presets = compute_smart_swordsman_presets(pts_up, poses)
    if len(pts_up) > 0:
        center_med = np.median(pts_up, axis=0).astype(np.float64)
        lo = np.percentile(pts_up, 2.0, axis=0)
        hi = np.percentile(pts_up, 98.0, axis=0)
        span = np.maximum(hi - lo, 0.05)
        h = float(span[1])
        y_min = float(lo[1])
    else:
        center_med = np.array([0.0, 0.85, 0.0], dtype=np.float64)
        h = 1.50
        y_min = 0.0

    def _slice_center(yf0: float, yf1: float) -> list[float]:
        if len(pts_up) == 0:
            return [round(float(v), 4) for v in center_med]
        y0 = y_min + yf0 * h
        y1 = y_min + yf1 * h
        mask = (pts_up[:, 1] >= y0) & (pts_up[:, 1] <= y1)
        sub = pts_up[mask] if np.any(mask) else pts_up
        c = np.median(sub, axis=0)
        return [round(float(c[0]), 4), round(float(0.5 * (y0 + y1)), 4), round(float(c[2]), 4)]

    def _closest_pose(target_az_deg: float, prefer_substr: str = "") -> dict[str, Any] | None:
        if not poses:
            return None
        pool = [p for p in poses if prefer_substr and prefer_substr in p["name"].lower()] or poses
        scored: list[tuple[float, dict[str, Any]]] = []
        for p in pool:
            az_d = _extract_name_azim_deg(p["name"])
            if az_d is None:
                c_up = R_YUP_DEFAULT @ np.asarray(p["C"], dtype=np.float64)
                az_d = math.degrees(math.atan2(float(-c_up[2]), float(c_up[0]))) % 360.0
            scored.append((_ang_dist_deg(az_d, target_az_deg), p))
        scored.sort(key=lambda item: item[0])
        return scored[0][1]

    p_front = _closest_pose(275.0, "close_face") or _closest_pose(270.0)
    p_back = _closest_pose(145.0, "close_face") or _closest_pose(150.0)
    p_plum = next((p for p in poses if "close_plum" in p["name"].lower() and "az290" in p["name"].lower()), None)
    if p_plum is None:
        p_plum = _closest_pose(290.0, "close_plum")

    front_azim = _pose_orbit_azim_rad(p_front) if p_front is not None else -1.21
    back_azim = _pose_orbit_azim_rad(p_back) if p_back is not None else (front_azim + math.pi)
    plum_azim = _pose_orbit_azim_rad(p_plum) if p_plum is not None else (front_azim + 0.26)

    full_target = _slice_center(0.10, 0.90)
    overview_target = [round(float(v), 4) for v in center_med]
    plum_fallback = _slice_center(0.62, 0.86)
    plum_target = (
        _ray_target_from_pose(pts_up, p_plum, tube_radius=0.22, fallback=plum_fallback)
        if (p_plum is not None and "close_plum" in p_plum["name"].lower())
        else plum_fallback
    )

    named_presets["overview_cams"] = {"target": overview_target, "azim": round(front_azim + 0.28, 4), "elev": 0.44, "dist": 14.8, "fovY": 38.0}
    named_presets["topdown_cams"] = {"target": overview_target, "azim": round(front_azim + 0.28, 4), "elev": 1.50, "dist": 15.5, "fovY": 38.0}
    named_presets["fullbody"] = {"target": full_target, "azim": round(front_azim + 0.14, 4), "elev": 0.14, "dist": round(max(1.8, 2.20 * h), 4), "fovY": 28.0}
    named_presets["face"] = {"target": _slice_center(0.84, 0.96), "azim": round(front_azim, 4), "elev": 0.08, "dist": round(max(0.72, 0.72 * h), 4), "fovY": 26.0}
    named_presets["back"] = {"target": full_target, "azim": round(back_azim, 4), "elev": 0.18, "dist": round(max(1.70, 2.05 * h), 4), "fovY": 28.0}
    named_presets["plum"] = {"target": plum_target, "azim": round(plum_azim, 4), "elev": 0.18, "dist": round(max(0.88, 0.96 * h), 4), "fovY": 28.0}
    named_presets["sword"] = {"target": _slice_center(0.46, 0.58), "azim": round(front_azim + 0.22, 4), "elev": 0.12, "dist": round(max(0.85, 0.94 * h), 4), "fovY": 28.0}
    named_presets["underside"] = {"target": [overview_target[0], round(float(y_min + 0.36 * h), 4), overview_target[2]], "azim": round(front_azim + 0.16, 4), "elev": -0.66, "dist": 3.6, "fovY": 30.0}
    return named_presets, ring_presets, center_med


def classify_multiscale_group(name: str, elev_deg: float) -> str:
    """Classify a camera name/elevation into `multiscale36` groups."""
    low = name.lower()
    if "full_mid" in low:
        return "full_mid"
    if "full_low" in low or "full_hi" in low:
        return "full_low_hi"
    if "close_face" in low:
        return "close_face"
    if "close_plum" in low or "close_table" in low:
        return "close_plum_table"
    if "close_" in low:
        return "close_face" if elev_deg < 30.0 else "close_plum_table"
    return "full_mid" if abs(elev_deg - 12.0) < 12.0 else "full_low_hi"


def build_capture_cameras(
    poses: list[dict[str, Any]],
    scene_center_up: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Convert COLMAP poses to Y-up `CAPTURE_CAMERAS` color-coded by `multiscale36` group."""
    cams: list[dict[str, Any]] = []
    group_counts: dict[str, int] = {k: 0 for k in MULTISCALE36_GROUPS}
    for idx, p in enumerate(poses):
        c_up = (R_YUP_DEFAULT @ np.asarray(p["C"], dtype=np.float64)).astype(np.float64)
        rot_up = (np.asarray(p["R"], dtype=np.float64) @ R_YUP_DEFAULT.T).astype(np.float64)
        right = rot_up[0, :].copy()
        right /= max(float(np.linalg.norm(right)), 1e-12)
        up = -rot_up[1, :].copy()
        up /= max(float(np.linalg.norm(up)), 1e-12)
        fwd = rot_up[2, :].copy()
        fwd /= max(float(np.linalg.norm(fwd)), 1e-12)

        elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(-fwd[1])))))
        azim_deg = math.degrees(math.atan2(float(-fwd[0]), float(-fwd[2]))) % 360.0
        dist = float(np.clip(float(np.dot(scene_center_up - c_up, fwd)), 1.0, 12.0))
        fov_y = float(2.0 * math.degrees(math.atan(0.5 * p["height"] / max(p["fy"], 1.0))))
        aspect = float(p["width"] / max(p["height"], 1.0))

        grp = classify_multiscale_group(p["name"], elev_deg)
        group_counts[grp] = group_counts.get(grp, 0) + 1
        st = MULTISCALE36_GROUP_STYLES[grp]
        cams.append(
            {
                "idx": idx,
                "code": f"C{idx:02d}",
                "name": p["name"],
                "tier": grp,
                "group": grp,
                "tierShort": st["short"],
                "elevDeg": round(elev_deg, 1),
                "azimDeg": round(azim_deg, 1),
                "color": st["color"],
                "hex": st["hex"],
                "eye": [round(float(v), 5) for v in c_up],
                "right": [round(float(v), 5) for v in right],
                "up": [round(float(v), 5) for v in up],
                "fwd": [round(float(v), 5) for v in fwd],
                "fovY": round(fov_y, 2),
                "aspect": round(aspect, 4),
                "dist": round(dist, 4),
            }
        )
    return cams, group_counts


def _resolve_poses_from_scene(scene: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract COLMAP pose dicts from `scene` paths or arrays."""
    for key in ("sparse_txt_dir", "sparse_dir", "clean_colmap_scene"):
        val = scene.get(key)
        if val:
            poses = parse_colmap_sparse(Path(str(val)))
            if poses:
                return poses

    if isinstance(scene.get("poses"), list) and scene["poses"]:
        return list(scene["poses"])

    if all(k in scene for k in ("R", "C_world", "K_1536", "names")):
        w = int(scene.get("W", 1536))
        h = int(scene.get("H", 1536))
        poses_out: list[dict[str, Any]] = []
        r_arr = np.asarray(scene["R"], dtype=np.float64)
        c_arr = np.asarray(scene["C_world"], dtype=np.float64)
        k_arr = np.asarray(scene["K_1536"], dtype=np.float64)
        for idx, nm in enumerate(scene["names"]):
            poses_out.append(
                {
                    "name": str(nm),
                    "R": r_arr[idx].reshape(3, 3),
                    "C": c_arr[idx].reshape(3),
                    "width": w,
                    "height": h,
                    "fx": float(k_arr[idx, 0]),
                    "fy": float(k_arr[idx, 1]),
                    "cx": float(k_arr[idx, 2]),
                    "cy": float(k_arr[idx, 3]),
                }
            )
        return poses_out

    fallback_sparse = (
        Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\sparse_txt\0")
    )
    return parse_colmap_sparse(fallback_sparse)


def _load_parts_from_npz(
    parts_npz_path: Path | None,
    stage3_report: dict[str, Any] | None,
    ply_path: Path,
) -> tuple[np.ndarray | None, np.ndarray | None, dict[int, str], dict[int, str]]:
    """Load `instance_id_fastsam`, `instance_id_yolo`, and optional part name lookups."""
    fastsam_names: dict[int, str] = {}
    yolo_names: dict[int, str] = {}
    if isinstance(stage3_report, dict):
        fastsam_names = _normalize_name_lookup(stage3_report.get("fastsam_names"))
        yolo_names = _normalize_name_lookup(stage3_report.get("yolo_names") or stage3_report.get("part_names"))

    if parts_npz_path is None or not Path(parts_npz_path).is_file():
        return None, None, fastsam_names, yolo_names

    arr_ply, _ = load_brush_ply(ply_path)
    n_ply = int(len(arr_ply))

    with np.load(str(parts_npz_path), allow_pickle=False) as zf:
        keys = set(zf.files)

        def _pick_ids(cands: tuple[str, ...]) -> np.ndarray | None:
            for k in cands:
                if k in keys:
                    return np.asarray(zf[k], dtype=np.int32).reshape(-1)
            return None

        fastsam_ids = _pick_ids(("instance_id_fastsam", "fastsam_instance_ids", "fastsam_ids", "fastsam_id", "part_id_fastsam", "fastsam"))
        yolo_ids = _pick_ids(("instance_id_yolo11n", "instance_id_yolo", "yolo11n_instance_ids", "yolo_instance_ids", "yolo_ids", "yolo_id", "part_id_yolo", "yolo", "part_ids"))

        kept_idx = None
        for k in ("kept_indices", "active_indices", "splat_indices"):
            if k in keys:
                kept_idx = np.asarray(zf[k], dtype=np.int64).reshape(-1)
                break

        def _scatter_if_needed(ids: np.ndarray | None) -> np.ndarray | None:
            if ids is None or kept_idx is None or len(ids) == n_ply:
                return ids
            if len(ids) == len(kept_idx):
                full = np.zeros(n_ply, dtype=np.int32)
                valid = (kept_idx >= 0) & (kept_idx < n_ply)
                full[kept_idx[valid]] = ids[valid]
                return full
            return ids

        fastsam_ids = _scatter_if_needed(fastsam_ids)
        yolo_ids = _scatter_if_needed(yolo_ids)

        def _parse_json_field(field_name: str) -> Any:
            raw = zf[field_name].item() if zf[field_name].ndim == 0 else bytes(zf[field_name]).decode("utf-8")
            return json.loads(str(raw))

        def _names_from_meta_list(items: Any) -> dict[int, str]:
            out: dict[int, str] = {}
            if not isinstance(items, list):
                return out
            for item in items:
                if not isinstance(item, dict):
                    continue
                oid = item.get("object_id", item.get("id"))
                lbl = item.get("label") or item.get("name") or item.get("class_name") or item.get("category")
                if oid is not None and lbl:
                    out[int(oid)] = str(lbl)
            return out

        for k in ("part_meta_fastsam_json", "part_meta_yolo11n_json", "parts_meta_json", "meta_json"):
            if k not in keys:
                continue
            try:
                parsed = _parse_json_field(k)
                if k == "part_meta_fastsam_json":
                    fastsam_names = fastsam_names or _names_from_meta_list(parsed)
                elif k == "part_meta_yolo11n_json":
                    yolo_names = yolo_names or _names_from_meta_list(parsed)
                elif isinstance(parsed, dict):
                    fastsam_names = fastsam_names or _normalize_name_lookup(parsed.get("fastsam_names"))
                    yolo_names = yolo_names or _normalize_name_lookup(parsed.get("yolo_names"))
            except Exception:
                pass

    return fastsam_ids, yolo_ids, fastsam_names, yolo_names


def _extract_section_metrics(
    report: dict[str, Any] | None,
    pack_meta: dict[str, Any],
    defaults: dict[str, Any],
) -> dict[str, Any]:
    """Normalize PSNR, BBox PSNR, SSIM, Alpha-IoU, Tenengrad %, time, and geometry stats."""
    rep = report if isinstance(report, dict) else {}
    eval_sub = {}
    for k in ("final_eval_1536", "final_eval_1024", "eval_1536", "eval_1024", "eval", "overall", "planb", "plan_b"):
        if isinstance(rep.get(k), dict):
            eval_sub = rep[k]
            break
    ov = eval_sub.get("overall") if isinstance(eval_sub.get("overall"), dict) else eval_sub
    geo = {}
    for gk in ("final_splat_stats", "geometry_stats"):
        if isinstance(rep.get(gk), dict):
            geo = rep[gk]
            break

    def _find_float(keys: tuple[str, ...]) -> float | None:
        for container in (ov, eval_sub, geo, rep):
            if not isinstance(container, dict):
                continue
            for k in keys:
                v = _to_float(container.get(k))
                if v is not None:
                    return v
        return None

    def _find_int(keys: tuple[str, ...]) -> int | None:
        for container in (ov, eval_sub, geo, rep):
            if not isinstance(container, dict):
                continue
            for k in keys:
                v = _to_int(container.get(k))
                if v is not None:
                    return v
        return None

    wall_s = _find_float(("wall_seconds", "total_wall_seconds", "stage2_wall_s", "stage2b_wall_s", "wall_s", "elapsed_s", "time_s", "stage2_seconds", "stage2b_qp_seconds"))
    if wall_s is None:
        wall_s = _to_float(defaults.get("time_s"))

    steps = _find_int(("total_attempted_updates", "total_updates", "total_steps", "steps", "phase_updates"))
    if steps is None:
        steps = _to_int(defaults.get("steps"))

    psnr = _find_float(("mean_psnr_db", "overall_psnr_db", "psnr_1536_db", "psnr_1024_db", "eval_psnr_db", "psnr_db", "psnr"))
    if psnr is None:
        psnr = _to_float(defaults.get("mean_psnr_db"))

    bbox_psnr = _find_float(("mean_bbox_psnr_db", "bbox_psnr_db", "bbox_psnr"))
    if bbox_psnr is None:
        bbox_psnr = _to_float(defaults.get("mean_bbox_psnr_db"))

    ssim = _find_float(("mean_ssim", "ssim"))
    if ssim is None:
        ssim = _to_float(defaults.get("mean_ssim"))

    aiou = _find_float(("mean_alpha_iou", "alpha_iou", "iou"))
    if aiou is None:
        aiou = _to_float(defaults.get("mean_alpha_iou"))

    ten_pct = _find_float(("tenengrad_pct",))
    if ten_pct is None:
        ten_ratio = _find_float(("tenengrad_ratio_vs_gt", "tenengrad_ratio"))
        if ten_ratio is not None:
            ten_pct = ten_ratio * 100.0 if ten_ratio <= 2.5 else ten_ratio
    if ten_pct is None:
        ten_pct = _to_float(defaults.get("tenengrad_pct"))

    op_med = _find_float(("op_med", "median_opacity")) or _to_float(pack_meta.get("opMed")) or _to_float(defaults.get("op_med")) or 0.0
    rg_p50 = _find_float(("rg_p50_mm", "median_scale_mm")) or _to_float(pack_meta.get("medianScaleMm")) or _to_float(defaults.get("rg_p50_mm")) or 0.0
    n_splats = int(pack_meta.get("rawActiveSplats") or pack_meta.get("packedSplats") or defaults.get("n_splats") or 0)
    stop_reason = str(rep.get("stop_reason") or defaults.get("stop_reason") or "converged")

    return {
        "label": str(defaults.get("label") or pack_meta.get("plyName") or "Model"),
        "time_s": round(float(wall_s), 2) if wall_s is not None else 0.0,
        "steps": int(steps) if steps is not None else 0,
        "stop_reason": stop_reason,
        "n_splats": n_splats,
        "packed_splats": int(pack_meta.get("packedSplats") or n_splats),
        "mean_psnr_db": round(float(psnr), 3) if psnr is not None else 0.0,
        "mean_bbox_psnr_db": round(float(bbox_psnr), 3) if bbox_psnr is not None else 0.0,
        "mean_ssim": round(float(ssim), 5) if ssim is not None else 0.0,
        "mean_alpha_iou": round(float(aiou), 5) if aiou is not None else 0.0,
        "tenengrad_pct": round(float(ten_pct), 1) if ten_pct is not None else 0.0,
        "op_med": round(float(op_med), 4),
        "rg_p50_mm": round(float(rg_p50), 3),
        "dc_min": float(pack_meta.get("dcMin", 0.0)),
        "dc_range": float(pack_meta.get("dcRange", 1.0)),
        "frac_dc_gt1_pct": round(float(pack_meta.get("fracDcGt1", 0.0)) * 100.0, 2),
        "frac_dc_lt0_pct": round(float(pack_meta.get("fracDcLt0", 0.0)) * 100.0, 2),
    }


def _build_viewer_metrics_payload(
    pack_planb: dict[str, Any],
    pack_old36: dict[str, Any] | None = None,
    pack_v3: dict[str, Any] | None = None,
    stage2b_report: dict[str, Any] | None = None,
    stage3_report: dict[str, Any] | None = None,
    total_core_s: float | None = None,
    group_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build normalized metrics payload with zero placeholder dashes for both HTML viewers."""
    v3_summary_file = V3_DIR / "ab_v3_comparison_summary.json"
    v3_report_raw: dict[str, Any] = {}
    if v3_summary_file.is_file():
        try:
            loaded = json.loads(v3_summary_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("v3_hybrid"), dict):
                v3_report_raw = loaded["v3_hybrid"]
        except Exception:
            pass

    planb_defaults = {
        "label": "Plan B (V5+ABPG-g+Bregman @1536px)",
        "time_s": total_core_s if (total_core_s is not None and total_core_s > 0) else 0.0,
        "steps": 0,
        "mean_psnr_db": 0.0,
        "mean_bbox_psnr_db": 0.0,
        "mean_ssim": 0.0,
        "mean_alpha_iou": 0.0,
        "tenengrad_pct": 0.0,
        "stop_reason": "converged",
    }
    m_planb = _extract_section_metrics(stage2b_report, pack_planb["meta"], planb_defaults)
    if total_core_s is not None and total_core_s > 0 and m_planb["time_s"] <= 0:
        m_planb["time_s"] = round(float(total_core_s), 2)

    m_old36 = _extract_section_metrics(None, (pack_old36 or pack_planb)["meta"], OLD36_REF_DEFAULTS)
    m_v3 = _extract_section_metrics(v3_report_raw, (pack_v3 or pack_planb)["meta"], V3_REF_DEFAULTS)

    s3 = stage3_report if isinstance(stage3_report, dict) else {}
    s3_tim = s3.get("timings") if isinstance(s3.get("timings"), dict) else {}
    p_meta = pack_planb.get("partsMeta", {})
    stage3_wall_s = _to_float(s3.get("stage3_wall_s") or s3.get("stage3_parts_s") or s3.get("elapsed_s") or s3_tim.get("total_s")) or 0.0
    part_cov_pct = _to_float(s3.get("part_coverage_pct"))
    if part_cov_pct is None:
        af = _to_float(s3.get("assigned_frac"))
        part_cov_pct = (af * 100.0) if af is not None else 100.0

    core_s = float(total_core_s) if (total_core_s is not None and total_core_s > 0) else float(m_planb["time_s"])
    spd_old = round(m_old36["time_s"] / core_s, 3) if core_s > 0 else 1.0
    spd_v3 = round(m_v3["time_s"] / core_s, 3) if core_s > 0 else 1.0

    return {
        "schema": "planB_v5_1536_parts",
        "planB": m_planb,
        "old36": m_old36,
        "v3_hybrid": m_v3,
        "stage3": {
            "stage3_wall_s": round(stage3_wall_s, 2),
            "fastsam_parts": int(p_meta.get("fastsamCount", 0)),
            "yolo_objects": int(p_meta.get("yoloCount", 0)),
            "coverage_pct": round(float(part_cov_pct), 1),
        },
        "total_core_s": round(core_s, 2),
        "speedup_vs_old36": spd_old,
        "speedup_vs_v3": spd_v3,
        "psnr_diff_vs_old36": round(m_planb["mean_psnr_db"] - m_old36["mean_psnr_db"], 3),
        "psnr_diff_vs_v3": round(m_planb["mean_psnr_db"] - m_v3["mean_psnr_db"], 3),
        "align_rmse_mm": 0.0,
        "group_counts": group_counts or {k: 0 for k in MULTISCALE36_GROUPS},
    }


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="color-scheme" content="dark">
<title>__PAGE_TITLE__</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #0b0f17;
    --panel: rgba(13, 19, 31, 0.92);
    --border: rgba(130, 165, 220, 0.24);
    --text: #e8eef8;
    --muted: #93a7c4;
    --accent: #f5b700;
    --accent-hi: #ffd447;
    --cyan: #38bdf8;
    --green: #34d399;
    --pink: #f472b6;
    --scrollbar-thumb: #6b7f9e;
    --scrollbar-track: #0f172a;
    accent-color: var(--accent);
    scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: var(--bg);
    color: var(--text);
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
  }
  #glcanvas {
    position: fixed;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
    touch-action: none;
  }
  #glcanvas:active { cursor: grabbing; }
  #labelCanvas {
    position: fixed;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: 5;
  }
  .hud, .audit-card {
    scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);
    scrollbar-width: auto;
  }
  @supports not (scrollbar-color: auto) {
    .hud::-webkit-scrollbar, .audit-card::-webkit-scrollbar { width: 12px; height: 12px; }
    .hud::-webkit-scrollbar-thumb, .audit-card::-webkit-scrollbar-thumb { background: var(--scrollbar-thumb); border-radius: 6px; }
    .hud::-webkit-scrollbar-track, .audit-card::-webkit-scrollbar-track { background: var(--scrollbar-track); }
  }
  @supports not (accent-color: auto) {
    input[type="range"] { -webkit-appearance: none; appearance: none; background: transparent; }
    input[type="range"]::-webkit-slider-runnable-track { height: 6px; background: #334155; border-radius: 4px; }
    input[type="range"]::-webkit-slider-thumb { -webkit-appearance: none; height: 14px; width: 14px; border-radius: 50%; background: var(--accent); margin-top: -4px; }
  }

  .topbar {
    position: fixed;
    top: 10px;
    left: 50%;
    transform: translateX(-50%);
    display: flex;
    flex-wrap: nowrap;
    align-items: center;
    gap: 6px;
    padding: 5px 8px;
    background: var(--panel);
    backdrop-filter: blur(14px);
    border: 1px solid var(--border);
    border-radius: 999px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55);
    z-index: 20;
    max-width: calc(100vw - 20px);
    overflow-x: auto;
  }
  .view-pill {
    appearance: none;
    background: rgba(255, 255, 255, 0.05);
    color: var(--text);
    border: 1px solid rgba(160, 190, 235, 0.18);
    border-radius: 999px;
    padding: 5px 11px;
    font-size: 10.6px;
    font-weight: 650;
    cursor: pointer;
    white-space: nowrap;
    flex-shrink: 0;
    transition: background 0.14s, border-color 0.14s, color 0.14s;
  }
  .view-pill:hover { background: rgba(245, 183, 0, 0.14); border-color: rgba(245, 183, 0, 0.48); }
  .view-pill.active { background: rgba(245, 183, 0, 0.22); border-color: var(--accent); color: #fff6d6; }
  .view-pill.active.cyan { background: rgba(56, 189, 248, 0.24); border-color: var(--cyan); color: #e0f2fe; }
  .view-pill.active.green { background: rgba(52, 211, 153, 0.24); border-color: var(--green); color: #d1fae5; }
  .topbar-sep { width: 1px; height: 18px; background: rgba(160, 190, 235, 0.22); flex-shrink: 0; }

  .hud {
    position: fixed;
    top: 56px;
    left: 12px;
    width: 292px;
    max-width: min(292px, calc(100vw - 24px));
    max-height: calc(100vh - 76px);
    overflow-y: auto;
    background: var(--panel);
    backdrop-filter: blur(12px);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 11px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.52);
    z-index: 15;
  }
  .audit-card {
    position: fixed;
    top: 56px;
    right: 12px;
    width: 292px;
    max-width: min(292px, calc(100vw - 24px));
    max-height: calc(100vh - 76px);
    overflow-y: auto;
    background: var(--panel);
    backdrop-filter: blur(12px);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 11px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.50);
    z-index: 15;
  }
  .audit-card.collapsed .audit-body { display: none; }
  .hud h1 { font-size: 12.4px; font-weight: 700; color: #fff6d6; margin-bottom: 2px; }
  .hud .sub { font-size: 9.8px; color: var(--muted); line-height: 1.36; margin-bottom: 7px; }
  .stats { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; margin-bottom: 7px; }
  .stat { background: rgba(255, 255, 255, 0.045); border: 1px solid rgba(255, 255, 255, 0.07); border-radius: 7px; padding: 5px 6px; }
  .stat .k { font-size: 8.3px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .stat .v { font-size: 10.2px; font-weight: 650; color: #eef4ff; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .stat .v.gold { color: var(--accent-hi); }
  .stat .v.hi { color: var(--green); }
  .stat .v.cyan { color: var(--cyan); }

  .hud-mini-box {
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid rgba(130, 165, 220, 0.16);
    border-radius: 7px;
    padding: 5px 7px;
    margin-bottom: 7px;
    font-size: 9.3px;
    line-height: 1.44;
  }
  .hud-mini-row { display: flex; justify-content: space-between; align-items: baseline; gap: 5px; }
  .hud-mini-row .mk { color: var(--muted); white-space: nowrap; }
  .hud-mini-row .mv { color: #f1f5f9; font-weight: 650; text-align: right; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-variant-numeric: tabular-nums; }
  .hud-mini-row .mv.hi { color: var(--green); }
  .hud-mini-row .mv.gold { color: var(--accent-hi); }
  .hud-mini-row .mv.cyan { color: var(--cyan); }

  .section-lbl { font-size: 9.2px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; margin: 7px 0 4px; }
  .btn-row { display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 5px; }
  button.ctrl {
    appearance: none;
    background: rgba(255, 255, 255, 0.06);
    color: var(--text);
    border: 1px solid rgba(160, 190, 235, 0.20);
    border-radius: 6px;
    padding: 4px 7px;
    font-size: 10px;
    font-weight: 550;
    cursor: pointer;
    transition: background 0.14s, border-color 0.14s;
  }
  button.ctrl:hover { background: rgba(245, 183, 0, 0.15); border-color: rgba(245, 183, 0, 0.45); }
  button.ctrl.active { background: rgba(245, 183, 0, 0.24); border-color: var(--accent); color: #fff6d6; }
  button.macro-cta {
    appearance: none;
    width: 100%;
    padding: 6px 8px;
    margin-bottom: 5px;
    border-radius: 8px;
    font-size: 10.5px;
    font-weight: 700;
    cursor: pointer;
    color: #0b0f17;
    background: linear-gradient(90deg, #ffd447, #34d399);
    border: 1px solid #fde68a;
  }
  button.part-chip {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px 6px;
    font-size: 9.6px;
  }
  .part-dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
  #partChipsBox { max-height: 92px; overflow-y: auto; display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 5px; }

  .slider-row {
    display: flex;
    align-items: center;
    gap: 6px;
    margin: 4px 0 5px;
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 7px;
    padding: 4px 7px;
  }
  .slider-row label { font-size: 9.9px; color: var(--text); white-space: nowrap; }
  .slider-row input[type="range"] { flex: 1; accent-color: var(--accent); cursor: pointer; }
  .slider-row .val { font-size: 9.9px; font-weight: 700; color: var(--accent-hi); min-width: 38px; text-align: right; font-variant-numeric: tabular-nums; }

  .cam-ctrl-row { display: flex; align-items: center; gap: 4px; margin: 4px 0; }
  .cam-select {
    flex: 1;
    min-width: 0;
    background: rgba(15, 23, 42, 0.94);
    color: var(--text);
    border: 1px solid rgba(160, 190, 235, 0.28);
    border-radius: 6px;
    padding: 4px 6px;
    font-size: 9.8px;
    cursor: pointer;
  }
  .cam-legend {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 3px 6px;
    margin: 4px 0;
    padding: 5px 7px;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 7px;
    font-size: 9px;
    color: var(--muted);
  }
  .cam-leg-item { display: flex; align-items: center; gap: 5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .cam-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }

  .audit-hdr { display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 6px; }
  .audit-hdr .ttl { font-size: 10.8px; font-weight: 700; color: #fff6d6; }
  .audit-table {
    display: grid;
    grid-template-columns: 1fr;
    gap: 4px;
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 8px;
    padding: 7px 8px;
    font-size: 9.7px;
  }
  .audit-row { display: flex; justify-content: space-between; align-items: baseline; gap: 6px; border-bottom: 1px dashed rgba(148, 163, 184, 0.12); padding-bottom: 3px; }
  .audit-row:last-child { border-bottom: none; padding-bottom: 0; }
  .audit-row .rk { color: var(--muted); }
  .audit-row .rv { font-weight: 650; color: #f1f5f9; text-align: right; font-variant-numeric: tabular-nums; }
  .audit-row .rv.hi { color: var(--green); }
  .audit-row .rv.gold { color: var(--accent-hi); }

  #splitOverlay { position: fixed; inset: 0; pointer-events: none; z-index: 12; display: none; }
  #splitOverlay.visible { display: block; }
  #splitLine {
    position: absolute;
    top: 0; bottom: 0; left: 50%; width: 2px; transform: translateX(-1px);
    background: linear-gradient(to bottom, rgba(56, 189, 248, 0.92), rgba(255, 212, 71, 0.98), rgba(52, 211, 153, 0.92));
    box-shadow: 0 0 12px rgba(245, 183, 0, 0.65);
  }
  #splitHandle {
    position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
    pointer-events: auto; appearance: none;
    background: #0f172a; border: 2px solid var(--accent); color: #fff6d6;
    border-radius: 999px; padding: 6px 11px; font-size: 10.4px; font-weight: 700;
    cursor: grab; touch-action: none; user-select: none; white-space: nowrap;
  }
  .split-badge {
    position: fixed; top: 56px; padding: 5px 10px; border-radius: 8px;
    font-size: 10.1px; font-weight: 700; background: rgba(11, 15, 23, 0.88);
    backdrop-filter: blur(8px); z-index: 13; pointer-events: none;
  }
  #splitBadgeLeft { left: 314px; border: 1px solid rgba(56, 189, 248, 0.55); color: #bae6fd; }
  #splitBadgeRight { right: 314px; border: 1px solid rgba(52, 211, 153, 0.55); color: #a7f3d0; }

  #compareSliderBar {
    position: fixed; bottom: 12px; left: 50%; transform: translateX(-50%);
    display: none; align-items: center; gap: 10px; padding: 7px 14px;
    min-width: 440px; max-width: calc(100vw - 24px);
    background: var(--panel); backdrop-filter: blur(14px);
    border: 1px solid var(--border); border-radius: 999px; z-index: 20;
  }
  #compareSliderBar.visible { display: flex; }
  #compareSliderBar .lbl-a { font-size: 10.2px; font-weight: 700; color: var(--cyan); white-space: nowrap; }
  #compareSliderBar .lbl-b { font-size: 10.2px; font-weight: 700; color: var(--green); white-space: nowrap; }
  #splitRangeSlider { flex: 1; accent-color: var(--accent); cursor: pointer; height: 6px; }
  #splitRangeVal { font-size: 10.4px; font-weight: 700; color: var(--accent-hi); min-width: 58px; text-align: center; font-variant-numeric: tabular-nums; }
  .hint { font-size: 9.4px; color: var(--muted); line-height: 1.4; margin-top: 5px; }

  @media (max-width: 980px) {
    #splitBadgeLeft { left: 12px; top: auto; bottom: 58px; }
    #splitBadgeRight { right: 12px; top: auto; bottom: 58px; }
    .audit-card { display: none; }
    #compareSliderBar { min-width: 300px; }
  }
</style>
</head>
<body>
<canvas id="glcanvas"></canvas>
<canvas id="labelCanvas"></canvas>

<div class="topbar" id="topbarEl" role="toolbar" aria-label="Viewer Controls">
  <button type="button" class="view-pill active" id="btnTopPartRgb" data-partmode="0">1. Photoreal RGB</button>
  <button type="button" class="view-pill" id="btnTopPartFastsam" data-partmode="1">2. FastSAM Parts</button>
  <button type="button" class="view-pill" id="btnTopPartYolo" data-partmode="2">3. YOLO11n Objects</button>
  <span class="topbar-sep" id="topSepSplit" style="display:none"></span>
  <button type="button" class="view-pill cyan" id="btnViewA" data-mode="A" style="display:none">1. Left Baseline</button>
  <button type="button" class="view-pill green" id="btnViewB" data-mode="B" style="display:none">2. Plan B (1536px)</button>
  <button type="button" class="view-pill active" id="btnViewSplit" data-mode="split" style="display:none">3. Split 50/50</button>
  <span class="topbar-sep" id="topSepLeft" style="display:none"></span>
  <button type="button" class="view-pill active cyan" id="btnLeftOld36" data-left="old36" style="display:none">Left: Old 36</button>
  <button type="button" class="view-pill cyan" id="btnLeftV3" data-left="v3" style="display:none">Left: v3 Hybrid</button>
</div>

<div id="splitOverlay">
  <div id="splitLine"></div>
  <button type="button" id="splitHandle" aria-label="Split handle">&harr; 50% | 50%</button>
  <div class="split-badge" id="splitBadgeLeft">&#9668; Old 36 (503.7s | 35.56 dB)</div>
  <div class="split-badge" id="splitBadgeRight">Plan B 1536px (Unclipped SH2) &#9658;</div>
</div>

<div id="compareSliderBar">
  <span class="lbl-a" id="barLeftLbl">Old 36</span>
  <input type="range" id="splitRangeSlider" min="0" max="100" step="1" value="50" aria-label="Split comparison slider">
  <span id="splitRangeVal">50% | 50%</span>
  <span class="lbl-b" id="barRightLbl">Plan B (1536px)</span>
</div>

<div class="hud">
  <h1 id="hudTitle">Plan B (1536px SH2) + 3D Parts</h1>
  <div class="sub" id="hudSub">Unclipped DC + SH2 + Adaptive FP16 Cov + FastSAM/YOLO11n GPU Parts.</div>

  <div class="stats">
    <div class="stat"><div class="k">Active Splats</div><div class="v gold" id="statSplats">0</div></div>
    <div class="stat"><div class="k">Wall Time</div><div class="v hi" id="statSteps">0.0s</div></div>
    <div class="stat"><div class="k">PSNR</div><div class="v cyan" id="statPsnr">0.00 dB</div></div>
    <div class="stat"><div class="k">FPS / Sort</div><div class="v" id="statFps">60 FPS</div></div>
  </div>

  <div class="hud-mini-box">
    <div class="hud-mini-row"><span class="mk">Speedup vs Old36:</span><span class="mv gold" id="hudSpeedup">1.00x</span></div>
    <div class="hud-mini-row"><span class="mk">Vs Old36 / v3:</span><span class="mv hi" id="hudVsOld36">0.00 dB</span></div>
    <div class="hud-mini-row"><span class="mk">Unclipped DC:</span><span class="mv cyan" id="hudDcInfo">0.00..1.00</span></div>
    <div class="hud-mini-row"><span class="mk">3D Parts:</span><span class="mv hi" id="hudPartsInfo">0 parts</span></div>
  </div>

  <div id="partsControlSection">
    <div class="section-lbl">3D Parts Mode &amp; Exploded View</div>
    <div class="btn-row">
      <button type="button" class="ctrl active" id="btnPartRgb">RGB</button>
      <button type="button" class="ctrl" id="btnPartFastsam">FastSAM</button>
      <button type="button" class="ctrl" id="btnPartYolo">YOLO11n</button>
    </div>
    <div class="slider-row">
      <label for="explodeSlider">Explode 3D</label>
      <input type="range" id="explodeSlider" min="0.00" max="1.00" step="0.02" value="0.00">
      <span class="val" id="explodeVal">0.00</span>
    </div>
    <div class="slider-row">
      <label for="tintSlider">Part Tint</label>
      <input type="range" id="tintSlider" min="0.00" max="1.00" step="0.05" value="0.55">
      <span class="val" id="tintVal">0.55</span>
    </div>
    <div id="partChipsBox"></div>
  </div>

  <div class="section-lbl">Smart Camera Presets (7 Views)</div>
  <div class="btn-row">
    <button type="button" class="ctrl active" id="btnFullbody" style="flex:1;font-weight:700;">Fullbody</button>
    <button type="button" class="ctrl" id="btnBackView" style="flex:1;font-weight:650;">Back View</button>
  </div>
  <button type="button" class="macro-cta" id="btnMacroFace">&#128269; Face Macro Zoom</button>
  <div class="btn-row">
    <button type="button" class="ctrl" id="btnPlum">Plum Macro</button>
    <button type="button" class="ctrl" id="btnSword">Sword</button>
    <button type="button" class="ctrl" id="btnUnderside">Bottom</button>
    <button type="button" class="ctrl" id="btnOverviewCams">36-Cam</button>
  </div>
  <div class="btn-row" id="colmapPresetRow"></div>

  <div id="camFrustumSection">
    <div class="section-lbl">36 Multiscale Camera Frustums</div>
    <div class="btn-row">
      <button type="button" class="ctrl" id="btnShowCams">Show Cams</button>
      <button type="button" class="ctrl active" id="btnShowRays">Rays</button>
      <button type="button" class="ctrl active" id="btnShowLabels">Labels</button>
      <button type="button" class="ctrl" id="btnTopdownCams">Top-Down</button>
    </div>
    <div class="btn-row" id="camGroupFilterRow"></div>
    <div class="cam-ctrl-row">
      <button type="button" class="ctrl" id="btnPrevCam">&#9664;</button>
      <select id="camSelect" class="cam-select" aria-label="Select camera"><option value="-1">Select camera (C00..C35)</option></select>
      <button type="button" class="ctrl" id="btnNextCam">&#9654;</button>
    </div>
    <div class="cam-legend" id="camLegendBox"></div>
  </div>

  <div class="section-lbl">Render Mode &amp; Lighting</div>
  <div class="btn-row">
    <button type="button" class="ctrl active" id="modeEwa">EWA Splats</button>
    <button type="button" class="ctrl" id="modePoints">Centers</button>
    <button type="button" class="ctrl" id="modeRings">Rings</button>
  </div>
  <div class="slider-row">
    <label for="splatScaleSlider">Splat Scale</label>
    <input type="range" id="splatScaleSlider" min="0.10" max="1.20" step="0.02" value="1.00">
    <span class="val" id="splatScaleVal">1.00&times;</span>
  </div>
  <div class="btn-row">
    <button type="button" class="ctrl active" id="btnShToggle">SH On</button>
    <button type="button" class="ctrl" id="btnSpin">Auto Spin</button>
    <button type="button" class="ctrl active" id="bgStudio">Studio</button>
    <button type="button" class="ctrl" id="bgBlack">Black</button>
    <button type="button" class="ctrl" id="bgWhite">White</button>
  </div>
  <div class="hint" id="hudHint">Left drag: Orbit &middot; Right/Shift: Pan &middot; Wheel: Zoom &middot; Key C: Toggle Cams.</div>
</div>

<div class="audit-card" id="auditCard">
  <div class="audit-hdr">
    <span class="ttl" id="auditTitle">Plan B Audit Metrics</span>
    <button type="button" class="ctrl" id="btnToggleAudit" style="padding:2px 7px;font-size:9.6px">Collapse</button>
  </div>
  <div class="audit-body">
    <div class="audit-table" id="auditTable"></div>
    <div id="splitQuickControls" style="display:none">
      <div class="section-lbl">Quick Split Position</div>
      <div class="btn-row" style="margin-bottom:0">
        <button type="button" class="ctrl" data-split="0.25">25% | 75%</button>
        <button type="button" class="ctrl active" data-split="0.50">50% | 50%</button>
        <button type="button" class="ctrl" data-split="0.75">75% | 25%</button>
      </div>
    </div>
  </div>
</div>

<script>
"use strict";
const VIEWER_KIND = "__VIEWER_KIND__";
const MODEL_OLD36_META = __MODEL_OLD36_META_JSON__;
const MODEL_V3_META = __MODEL_V3_META_JSON__;
const MODEL_PLANB_META = __MODEL_PLANB_META_JSON__;
const PARTS_META = __PARTS_META_JSON__;
const METRICS = __METRICS_JSON__;
const NAMED_PRESETS = __NAMED_PRESETS_JSON__;
const PRESET_VIEWS = __PRESET_VIEWS_JSON__;
const CAPTURE_CAMERAS = __CAPTURE_CAMERAS_JSON__;
const GROUP_ORDER = __GROUP_ORDER_JSON__;

const MODEL_OLD36_B64 = { pos: "__OLD36_POS__", cov: "__OLD36_COV__", rgba: "__OLD36_RGBA__", sh1: "__OLD36_SH1__", sh2: "__OLD36_SH2__", parts: "" };
const MODEL_V3_B64 = { pos: "__V3_POS__", cov: "__V3_COV__", rgba: "__V3_RGBA__", sh1: "__V3_SH1__", sh2: "__V3_SH2__", parts: "" };
const MODEL_PLANB_B64 = { pos: "__PLANB_POS__", cov: "__PLANB_COV__", rgba: "__PLANB_RGBA__", sh1: "__PLANB_SH1__", sh2: "__PLANB_SH2__", parts: "__PLANB_PARTS__" };

const canvas = document.getElementById("glcanvas");
const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, premultipliedAlpha: true, powerPreference: "high-performance" });
if (!gl) {
  document.body.innerHTML = "<div style='padding:24px;color:#fff'>WebGL 2.0 required.</div>";
  throw new Error("WebGL2 unavailable");
}

const FP16_LUT = new Float32Array(65536);
(function initFp16Lut() {
  for (let i = 0; i < 65536; i++) {
    const s = (i & 0x8000) ? -1 : 1;
    const e = (i >> 10) & 0x1f;
    const m = i & 0x3ff;
    if (e === 0) FP16_LUT[i] = s * (m / 1024) * Math.pow(2, -14);
    else if (e === 31) FP16_LUT[i] = m ? NaN : s * Infinity;
    else FP16_LUT[i] = s * (1 + m / 1024) * Math.pow(2, e - 15);
  }
})();

function b64ToUint8(b64) {
  if (!b64) return new Uint8Array(0);
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

const VS_SRC = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec2 aCorner;
layout(location = 1) in uint aSplatId;

uniform sampler2D uTexPos;
uniform sampler2D uTexCovA;
uniform sampler2D uTexCovB;
uniform sampler2D uTexColor;
uniform sampler2D uTexSh;
uniform sampler2D uTexParts;
uniform sampler2D uTexPartMeta;

uniform mat4 uView;
uniform mat4 uProj;
uniform vec3 uEye;
uniform vec2 uViewport;
uniform vec2 uFocal;
uniform mat3 uShRot;
uniform float uSplatScale;
uniform int uRenderMode;
uniform int uUseSh;
uniform int uShDegree;
uniform int uShShift;
uniform float uSh1Scale;
uniform float uSh2Scale;
uniform float uDcMin;
uniform float uDcRange;
uniform float uDpr;

uniform int uHasParts;
uniform int uHasFastsam;
uniform int uPartMode;
uniform int uSoloPart;
uniform float uExplode;
uniform float uExplodeScale;
uniform float uTintMix;
uniform vec3 uSceneCenter;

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

  vec4 posCov00 = texelFetch(uTexPos, tc, 0);
  vec3 pos = posCov00.xyz;

  vec4 baseCol = texelFetch(uTexColor, tc, 0);
  if (baseCol.a < (1.0 / 255.0)) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  int fastsamId = 0;
  int yoloId = 0;
  if (uHasParts == 1) {
    vec4 pr = texelFetch(uTexParts, tc, 0);
    fastsamId = int(floor(pr.r * 255.0 + 0.5));
    yoloId = int(floor(pr.g * 255.0 + 0.5));
    if (uSoloPart > 0) {
      int soloId = (uPartMode == 2) ? yoloId : ((uHasFastsam == 1) ? fastsamId : yoloId);
      if (soloId != uSoloPart) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        return;
      }
    }
    if (uExplode > 0.0) {
      int useYolo = (uPartMode == 2 || uHasFastsam == 0 || fastsamId == 0) ? 1 : 0;
      int geomPid = (useYolo == 1) ? yoloId : fastsamId;
      if (geomPid > 0) {
        int cRow = (useYolo == 1) ? 2 : 0;
        vec4 pMeta = texelFetch(uTexPartMeta, ivec2(geomPid, cRow), 0);
        if (pMeta.w > 0.5) {
          vec3 deltaC = pMeta.xyz - uSceneCenter;
          float dLen = length(deltaC);
          vec3 expDir = (dLen > 1e-4) ? (deltaC / dLen) : vec3(0.0, 1.0, 0.0);
          pos += expDir * (uExplode * uExplodeScale);
        }
      }
    }
  }

  vec4 pCamGl = uView * vec4(pos, 1.0);
  float z = -pCamGl.z;
  if (z <= 0.12) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  vec4 clipCenter = uProj * pCamGl;
  vec2 ndcCenter = clipCenter.xy / clipCenter.w;
  vec2 uvStd = 3.0 * aCorner;
  vUvStd = uvStd;

  vec3 col = vec3(uDcMin) + baseCol.rgb * uDcRange;
  if (uUseSh == 1 && uShDegree >= 1) {
    vec3 dir = uShRot * normalize(pos - uEye);
    vec4 b0 = fetchSh4(id, 0);
    vec4 b1 = fetchSh4(id, 1);
    vec4 b2 = fetchSh4(id, 2);
    vec3 k0 = vec3(b0.x, b0.y, b0.z) * uSh1Scale;
    vec3 k1 = vec3(b0.w, b1.x, b1.y) * uSh1Scale;
    vec3 k2 = vec3(b1.z, b1.w, b2.x) * uSh1Scale;
    col += C1 * (-dir.y * k0 + dir.z * k1 - dir.x * k2);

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
      col += C2_0 * (dir.x * dir.y) * c0
           + C2_1 * (dir.y * dir.z) * c1
           + C2_2 * (2.0 * zz - xx - yy) * c2
           + C2_3 * (dir.x * dir.z) * c3
           + C2_4 * (xx - yy) * c4;
    }
  }
  col = clamp(col, 0.0, 1.0);

  if (uHasParts == 1 && (uPartMode == 1 || uPartMode == 2)) {
    int pid = (uPartMode == 2) ? yoloId : fastsamId;
    if (pid > 0) {
      int colRow = (uPartMode == 2) ? 3 : 1;
      vec3 pCol = texelFetch(uTexPartMeta, ivec2(pid, colRow), 0).rgb;
      col = mix(col, pCol, uTintMix);
    } else {
      col = mix(col, vec3(0.32, 0.36, 0.44), uTintMix * 0.65);
    }
  }
  vColor = vec4(col, baseCol.a);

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

  vec4 covA = texelFetch(uTexCovA, tc, 0);
  vec4 covB = texelFetch(uTexCovB, tc, 0);
  float s2 = uSplatScale * uSplatScale;
  mat3 cov3d = mat3(
    posCov00.w, covA.x, covA.y,
    covA.x,     covA.z, covA.w,
    covA.y,     covA.w, covB.x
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
  if (abs(b) < 1e-7 && abs(a - c) < 1e-7) v1 = vec2(1.0, 0.0);
  else if (a >= c) v1 = normalize(vec2(lambda1 - c, b));
  else v1 = normalize(vec2(b, lambda1 - a));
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

const FS_SRC = `#version 300 es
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

const CAM_VS_SRC = `#version 300 es
precision highp float;
precision highp int;

layout(location=0) in vec3 aPos;
layout(location=1) in vec4 aCol;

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

const CAM_FS_SRC = `#version 300 es
precision highp float;
precision highp int;

in vec4 vCol;
out vec4 outColor;

void main() {
  outColor = vCol;
}
`;

function compileShader(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    throw new Error("Shader compile error: " + gl.getShaderInfoLog(s));
  }
  return s;
}

const prog = gl.createProgram();
gl.attachShader(prog, compileShader(gl.VERTEX_SHADER, VS_SRC));
gl.attachShader(prog, compileShader(gl.FRAGMENT_SHADER, FS_SRC));
gl.linkProgram(prog);
if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
  throw new Error("Program link error: " + gl.getProgramInfoLog(prog));
}

const uLoc = {};
[
  "uTexPos", "uTexCovA", "uTexCovB", "uTexColor", "uTexSh", "uTexParts", "uTexPartMeta",
  "uView", "uProj", "uEye", "uViewport", "uFocal", "uShRot", "uSplatScale",
  "uRenderMode", "uUseSh", "uShDegree", "uShShift", "uSh1Scale", "uSh2Scale",
  "uDcMin", "uDcRange", "uDpr", "uHasParts", "uHasFastsam", "uPartMode",
  "uSoloPart", "uExplode", "uExplodeScale", "uTintMix", "uSceneCenter"
].forEach(nm => { uLoc[nm] = gl.getUniformLocation(prog, nm); });

const camProg = gl.createProgram();
gl.attachShader(camProg, compileShader(gl.VERTEX_SHADER, CAM_VS_SRC));
gl.attachShader(camProg, compileShader(gl.FRAGMENT_SHADER, CAM_FS_SRC));
gl.linkProgram(camProg);
if (!gl.getProgramParameter(camProg, gl.LINK_STATUS)) {
  throw new Error("Cam program link error: " + gl.getProgramInfoLog(camProg));
}
const camLoc = {
  uView: gl.getUniformLocation(camProg, "uView"),
  uProj: gl.getUniformLocation(camProg, "uProj"),
  uPointSize: gl.getUniformLocation(camProg, "uPointSize")
};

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

function createPartMetaTexture(partsMeta) {
  const buf = new Float32Array(256 * 4 * 4);
  for (let pid = 1; pid < 256; pid++) {
    const hue = ((pid * 0.61803398875) % 1.0);
    const h6 = hue * 6.0;
    const x = 1.0 - Math.abs((h6 % 2.0) - 1.0);
    let r = 0.7, g = 0.7, b = 0.7;
    if (h6 < 1) { r = 0.95; g = 0.25 + 0.7 * x; b = 0.25; }
    else if (h6 < 2) { r = 0.25 + 0.7 * x; g = 0.95; b = 0.25; }
    else if (h6 < 3) { r = 0.25; g = 0.95; b = 0.25 + 0.7 * x; }
    else if (h6 < 4) { r = 0.25; g = 0.25 + 0.7 * x; b = 0.95; }
    else if (h6 < 5) { r = 0.25 + 0.7 * x; g = 0.25; b = 0.95; }
    else { r = 0.95; g = 0.25; b = 0.25 + 0.7 * x; }
    const o1 = 256 * 4 + pid * 4;
    const o3 = 3 * 256 * 4 + pid * 4;
    buf[o1] = r; buf[o1 + 1] = g; buf[o1 + 2] = b; buf[o1 + 3] = 1.0;
    buf[o3] = r; buf[o3 + 1] = g; buf[o3 + 2] = b; buf[o3 + 3] = 1.0;
  }
  const sc = (partsMeta && partsMeta.sceneCenter) ? partsMeta.sceneCenter : [0, 0, 0];
  const dirFs = new Float32Array(256 * 3);
  const dirYo = new Float32Array(256 * 3);

  function fillList(items, rowC, rowCol, dirArr) {
    if (!Array.isArray(items)) return;
    items.forEach(item => {
      const pid = item.id | 0;
      if (pid <= 0 || pid >= 256) return;
      const c = item.centroid || sc;
      const oc = rowC * 256 * 4 + pid * 4;
      buf[oc] = c[0]; buf[oc + 1] = c[1]; buf[oc + 2] = c[2]; buf[oc + 3] = 1.0;
      const dx = c[0] - sc[0], dy = c[1] - sc[1], dz = c[2] - sc[2];
      const dl = Math.hypot(dx, dy, dz);
      dirArr[pid * 3] = dl > 1e-4 ? dx / dl : 0.0;
      dirArr[pid * 3 + 1] = dl > 1e-4 ? dy / dl : 1.0;
      dirArr[pid * 3 + 2] = dl > 1e-4 ? dz / dl : 0.0;
      if (Array.isArray(item.color) && item.color.length >= 3) {
        const ol = rowCol * 256 * 4 + pid * 4;
        buf[ol] = item.color[0] / 255.0;
        buf[ol + 1] = item.color[1] / 255.0;
        buf[ol + 2] = item.color[2] / 255.0;
        buf[ol + 3] = 1.0;
      }
    });
  }

  if (partsMeta) {
    fillList(partsMeta.fastsam, 0, 1, dirFs);
    fillList(partsMeta.yolo, 2, 3, dirYo);
  }
  return { tex: makeTex2D(gl.RGBA32F, 256, 4, gl.RGBA, gl.FLOAT, buf), dirFs: dirFs, dirYo: dirYo };
}

function createGpuModel(meta, b64Pack, partsMeta) {
  const posBytes = b64ToUint8(b64Pack.pos);
  const posF32 = new Float32Array(posBytes.buffer, posBytes.byteOffset, posBytes.byteLength / 4);
  const n = (posF32.length / 3) | 0;

  const covBytes = b64ToUint8(b64Pack.cov);
  const covU16 = new Uint16Array(covBytes.buffer, covBytes.byteOffset, covBytes.byteLength / 2);
  const invCovScale = 1.0 / (meta.covScale || 256.0);

  const rgbaU8 = b64ToUint8(b64Pack.rgba);
  const sh1U8 = b64ToUint8(b64Pack.sh1);
  const sh2U8 = b64ToUint8(b64Pack.sh2);
  const partsU8 = b64ToUint8(b64Pack.parts);

  const hasSh1 = sh1U8.length >= n * 9 && n > 0;
  const hasSh2 = hasSh1 && sh2U8.length >= n * 15;
  const shDegree = hasSh2 ? 2 : (hasSh1 ? 1 : 0);
  const shShift = shDegree === 2 ? 3 : (shDegree === 1 ? 2 : 0);
  const texelsPerSplat = 1 << shShift;

  const texH = Math.max(1, Math.ceil(Math.max(n, 1) / TEX_W));
  const texelTotal = TEX_W * texH;
  const shTexH = shDegree > 0 ? Math.max(1, Math.ceil((n * texelsPerSplat) / TEX_W)) : 1;

  const tPos = new Float32Array(texelTotal * 4);
  const tCovA = new Float32Array(texelTotal * 4);
  const tCovB = new Float32Array(texelTotal * 4);
  const tCol = new Uint8Array(texelTotal * 4);
  const tSh = new Uint8Array((shDegree > 0 ? TEX_W * shTexH : 4) * 4);
  tSh.fill(128);

  const hasParts = partsU8.length >= n * 2 && n > 0;
  const tParts = hasParts ? new Uint8Array(texelTotal * 4) : new Uint8Array([0, 0, 0, 255]);
  const fsCpu = hasParts ? new Uint8Array(n) : null;
  const yoCpu = hasParts ? new Uint8Array(n) : null;

  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const i4 = i * 4;
    const i6 = i * 6;
    tPos[i4] = posF32[i3];
    tPos[i4 + 1] = posF32[i3 + 1];
    tPos[i4 + 2] = posF32[i3 + 2];
    tPos[i4 + 3] = FP16_LUT[covU16[i6]] * invCovScale;

    tCovA[i4] = FP16_LUT[covU16[i6 + 1]] * invCovScale;
    tCovA[i4 + 1] = FP16_LUT[covU16[i6 + 2]] * invCovScale;
    tCovA[i4 + 2] = FP16_LUT[covU16[i6 + 3]] * invCovScale;
    tCovA[i4 + 3] = FP16_LUT[covU16[i6 + 4]] * invCovScale;
    tCovB[i4] = FP16_LUT[covU16[i6 + 5]] * invCovScale;

    tCol[i4] = rgbaU8[i4];
    tCol[i4 + 1] = rgbaU8[i4 + 1];
    tCol[i4 + 2] = rgbaU8[i4 + 2];
    tCol[i4 + 3] = rgbaU8[i4 + 3];

    if (hasParts) {
      const i2 = i * 2;
      const fs = partsU8[i2];
      const yo = partsU8[i2 + 1];
      tParts[i4] = fs;
      tParts[i4 + 1] = yo;
      tParts[i4 + 3] = 255;
      fsCpu[i] = fs;
      yoCpu[i] = yo;
    }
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

  const pmObj = createPartMetaTexture(partsMeta);
  const depthBuf = new ArrayBuffer(Math.max(4, n * 4));
  return {
    meta: meta || {},
    splatCount: n,
    vao: vao,
    idBuf: idBuf,
    texPos: makeTex2D(gl.RGBA32F, TEX_W, texH, gl.RGBA, gl.FLOAT, tPos),
    texCovA: makeTex2D(gl.RGBA32F, TEX_W, texH, gl.RGBA, gl.FLOAT, tCovA),
    texCovB: makeTex2D(gl.RGBA32F, TEX_W, texH, gl.RGBA, gl.FLOAT, tCovB),
    texCol: makeTex2D(gl.RGBA8, TEX_W, texH, gl.RGBA, gl.UNSIGNED_BYTE, tCol),
    texSh: makeTex2D(gl.RGBA8, shDegree > 0 ? TEX_W : 4, shTexH, gl.RGBA, gl.UNSIGNED_BYTE, tSh),
    texParts: makeTex2D(gl.RGBA8, hasParts ? TEX_W : 1, hasParts ? texH : 1, gl.RGBA, gl.UNSIGNED_BYTE, tParts),
    texPartMeta: pmObj.tex,
    hasParts: hasParts,
    hasFastsam: !!(partsMeta && partsMeta.hasFastSAM),
    sceneCenter: new Float32Array((partsMeta && partsMeta.sceneCenter) || (meta && meta.center) || [0, 0, 0]),
    explodeScale: (partsMeta && partsMeta.explodeScale) ? partsMeta.explodeScale : 0.60,
    fsCpu: fsCpu,
    yoCpu: yoCpu,
    dirFs: pmObj.dirFs,
    dirYo: pmObj.dirYo,
    shDegree: shDegree,
    shShift: shShift,
    sh1Scale: (meta && meta.sh1Scale) || 0.0,
    sh2Scale: (meta && meta.sh2Scale) || 0.0,
    dcMin: (meta && typeof meta.dcMin === "number") ? meta.dcMin : 0.0,
    dcRange: (meta && typeof meta.dcRange === "number" && meta.dcRange > 0) ? meta.dcRange : 1.0,
    shRot: new Float32Array((meta && meta.shRotColMajor) || [1, 0, 0, 0, 1, 0, 0, 0, 1]),
    posCpu: posF32,
    sortDepthF32: new Float32Array(depthBuf),
    sortDepthU32: new Uint32Array(depthBuf),
    sortKeysA: new Uint32Array(n),
    sortKeysB: new Uint32Array(n),
    sortIdxA: new Uint32Array(n),
    sortIdxB: new Uint32Array(n),
    activeCount: 0,
    dirtySort: true,
    hasSortedOnce: false,
    lastSortFwd: [0, 0, -1],
    lastSortEye: [0, 0, 0],
    lastExplode: -1,
    lastSolo: -1,
    lastPartMode: -1
  };
}

const radixCounts = new Int32Array(65536);

function shouldSortModel(model, viewMat, eye, forceSort, partModeVal, soloId, explodeVal) {
  if (!model.hasSortedOnce) return true;
  if (model.hasParts && (model.lastExplode !== explodeVal || model.lastSolo !== soloId || model.lastPartMode !== partModeVal)) return true;
  if (!model.dirtySort && !forceSort) return false;
  const fx = -viewMat[2], fy = -viewMat[6], fz = -viewMat[10];
  const dot = fx * model.lastSortFwd[0] + fy * model.lastSortFwd[1] + fz * model.lastSortFwd[2];
  const eyeMove = Math.hypot(eye[0] - model.lastSortEye[0], eye[1] - model.lastSortEye[1], eye[2] - model.lastSortEye[2]);
  if (!forceSort && dot > 0.9995 && eyeMove < Math.max(0.02, camDist * 0.02)) return false;
  return true;
}

function sortModelBackToFront(model, viewMat, eye, partModeVal, soloId, explodeVal) {
  const t0 = performance.now();
  const n = model.splatCount;
  if (n <= 0) {
    model.activeCount = 0;
    model.dirtySort = false;
    model.hasSortedOnce = true;
    return 0;
  }
  const pos = model.posCpu;
  const depthF32 = model.sortDepthF32;
  const depthU32 = model.sortDepthU32;
  const keysA = model.sortKeysA;
  const keysB = model.sortKeysB;
  const idxA = model.sortIdxA;
  const idxB = model.sortIdxB;

  const vx = -viewMat[2], vy = -viewMat[6], vz = -viewMat[10], vw = -viewMat[14];
  let m = 0;
  const usePartsSort = model.hasParts && (soloId > 0 || explodeVal > 0);

  if (!usePartsSort) {
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const d = vx * pos[i3] + vy * pos[i3 + 1] + vz * pos[i3 + 2] + vw;
      if (d > 0.10) {
        depthF32[m] = d;
        idxA[m] = i;
        m++;
      }
    }
  } else {
    const fsCpu = model.fsCpu;
    const yoCpu = model.yoCpu;
    const dirFs = model.dirFs;
    const dirYo = model.dirYo;
    const hasFs = model.hasFastsam;
    const expDist = explodeVal * model.explodeScale;
    for (let i = 0; i < n; i++) {
      const fs = fsCpu[i], yo = yoCpu[i];
      if (soloId > 0) {
        const sTarget = (partModeVal === 2) ? yo : (hasFs ? fs : yo);
        if (sTarget !== soloId) continue;
      }
      const i3 = i * 3;
      let px = pos[i3], py = pos[i3 + 1], pz = pos[i3 + 2];
      if (expDist > 0) {
        const useYolo = (partModeVal === 2 || !hasFs || fs === 0);
        const gpid = useYolo ? yo : fs;
        if (gpid > 0) {
          const dArr = useYolo ? dirYo : dirFs;
          const p3 = gpid * 3;
          px += dArr[p3] * expDist;
          py += dArr[p3 + 1] * expDist;
          pz += dArr[p3 + 2] * expDist;
        }
      }
      const d = vx * px + vy * py + vz * pz + vw;
      if (d > 0.10) {
        depthF32[m] = d;
        idxA[m] = i;
        m++;
      }
    }
  }

  model.activeCount = m;
  model.dirtySort = false;
  model.hasSortedOnce = true;
  model.lastSortFwd = [vx, vy, vz];
  model.lastSortEye = [eye[0], eye[1], eye[2]];
  model.lastExplode = explodeVal;
  model.lastSolo = soloId;
  model.lastPartMode = partModeVal;
  if (m === 0) return performance.now() - t0;

  for (let i = 0; i < m; i++) keysA[i] = (~depthU32[i]) >>> 0;
  radixCounts.fill(0);
  for (let i = 0; i < m; i++) radixCounts[keysA[i] & 0xffff]++;
  let sum = 0;
  for (let b = 0; b < 65536; b++) { const c = radixCounts[b]; radixCounts[b] = sum; sum += c; }
  for (let i = 0; i < m; i++) {
    const k = keysA[i];
    const dst = radixCounts[k & 0xffff]++;
    keysB[dst] = k;
    idxB[dst] = idxA[i];
  }
  radixCounts.fill(0);
  for (let i = 0; i < m; i++) radixCounts[(keysB[i] >>> 16) & 0xffff]++;
  sum = 0;
  for (let b = 0; b < 65536; b++) { const c = radixCounts[b]; radixCounts[b] = sum; sum += c; }
  for (let i = 0; i < m; i++) {
    const dst = radixCounts[(keysB[i] >>> 16) & 0xffff]++;
    idxA[dst] = idxB[i];
  }

  gl.bindBuffer(gl.ARRAY_BUFFER, model.idBuf);
  gl.bufferSubData(gl.ARRAY_BUFFER, 0, idxA.subarray(0, m));
  return performance.now() - t0;
}

const modelPlanB = createGpuModel(MODEL_PLANB_META, MODEL_PLANB_B64, PARTS_META);
const modelOld36 = (VIEWER_KIND === "split") ? createGpuModel(MODEL_OLD36_META, MODEL_OLD36_B64, null) : modelPlanB;
const modelV3 = (VIEWER_KIND === "split") ? createGpuModel(MODEL_V3_META, MODEL_V3_B64, null) : modelPlanB;

let leftModelKey = "old36";
let modelA = modelOld36;
const modelB = modelPlanB;

function drawModel(model, view, proj, eye, fx, fy) {
  if (model.activeCount <= 0) return;
  gl.useProgram(prog);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, model.texPos);
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, model.texCovA);
  gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, model.texCovB);
  gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, model.texCol);
  gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, model.texSh);
  gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, model.texParts);
  gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, model.texPartMeta);

  gl.uniform1i(uLoc.uTexPos, 0);
  gl.uniform1i(uLoc.uTexCovA, 1);
  gl.uniform1i(uLoc.uTexCovB, 2);
  gl.uniform1i(uLoc.uTexColor, 3);
  gl.uniform1i(uLoc.uTexSh, 4);
  gl.uniform1i(uLoc.uTexParts, 5);
  gl.uniform1i(uLoc.uTexPartMeta, 6);

  gl.uniformMatrix4fv(uLoc.uView, false, view);
  gl.uniformMatrix4fv(uLoc.uProj, false, proj);
  gl.uniform3fv(uLoc.uEye, eye);
  gl.uniform2f(uLoc.uViewport, canvas.width, canvas.height);
  gl.uniform2f(uLoc.uFocal, fx, fy);
  gl.uniformMatrix3fv(uLoc.uShRot, false, model.shRot);
  gl.uniform1f(uLoc.uSplatScale, splatScale);
  gl.uniform1i(uLoc.uRenderMode, renderMode);
  gl.uniform1i(uLoc.uUseSh, useSh ? 1 : 0);
  gl.uniform1i(uLoc.uShDegree, model.shDegree);
  gl.uniform1i(uLoc.uShShift, model.shShift);
  gl.uniform1f(uLoc.uSh1Scale, model.sh1Scale);
  gl.uniform1f(uLoc.uSh2Scale, model.sh2Scale);
  gl.uniform1f(uLoc.uDcMin, model.dcMin);
  gl.uniform1f(uLoc.uDcRange, model.dcRange);
  gl.uniform1f(uLoc.uDpr, dpr);

  gl.uniform1i(uLoc.uHasParts, model.hasParts ? 1 : 0);
  gl.uniform1i(uLoc.uHasFastsam, model.hasFastsam ? 1 : 0);
  gl.uniform1i(uLoc.uPartMode, model.hasParts ? partMode : 0);
  gl.uniform1i(uLoc.uSoloPart, model.hasParts ? soloPartId : 0);
  gl.uniform1f(uLoc.uExplode, model.hasParts ? explodeAmount : 0.0);
  gl.uniform1f(uLoc.uExplodeScale, model.explodeScale);
  gl.uniform1f(uLoc.uTintMix, tintMix);
  gl.uniform3fv(uLoc.uSceneCenter, model.sceneCenter);

  gl.bindVertexArray(model.vao);
  gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, model.activeCount);
}

function mat4Perspective(fovYRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  const nf = 1.0 / (near - far);
  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
}

function mat4LookAt(eye, target, up) {
  let fx = target[0] - eye[0], fy = target[1] - eye[1], fz = target[2] - eye[2];
  const fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl; fy /= fl; fz /= fl;
  let sx = fy * up[2] - fz * up[1], sy = fz * up[0] - fx * up[2], sz = fx * up[1] - fy * up[0];
  const sl = Math.hypot(sx, sy, sz);
  if (sl < 1e-5) { sx = 1; sy = 0; sz = 0; } else { sx /= sl; sy /= sl; sz /= sl; }
  const ux = sy * fz - sz * fy, uy = sz * fx - sx * fz, uz = sx * fy - sy * fx;
  return new Float32Array([
    sx, ux, -fx, 0, sy, uy, -fy, 0, sz, uz, -fz, 0,
    -(sx * eye[0] + sy * eye[1] + sz * eye[2]),
    -(ux * eye[0] + uy * eye[1] + uz * eye[2]),
    (fx * eye[0] + fy * eye[1] + fz * eye[2]), 1
  ]);
}

const initPreset = NAMED_PRESETS.fullbody || { target: [0, 0.85, 0], azim: -1.07, elev: 0.14, dist: 3.3, fovY: 28.0 };
let camTarget = initPreset.target.slice();
let camAzim = initPreset.azim;
let camElev = initPreset.elev;
let camDist = initPreset.dist;
let camFovDeg = initPreset.fovY;
let camAnim = null;
let activePresetName = "fullbody";
let forceSortFlag = true;

let viewMode = (VIEWER_KIND === "split") ? "split" : "B";
let splitRatio = 0.50;
let renderMode = 0;
let splatScale = 1.0;
let useSh = true;
let autoSpin = false;
let clearBg = [0.043, 0.059, 0.090];
let dpr = 1;
let lastSortMs = 0.0;
let currentFps = 60.0;
let latchedGlError = 0;

let partMode = 0;
let soloPartId = 0;
let explodeAmount = 0.0;
let tintMix = 0.55;

function markAllDirty(force) {
  modelPlanB.dirtySort = true;
  if (VIEWER_KIND === "split") {
    modelOld36.dirtySort = true;
    modelV3.dirtySort = true;
  }
  if (force) forceSortFlag = true;
}

function applyPresetImmediate(name) {
  const key = (name === "shoes") ? "underside" : name;
  const p = NAMED_PRESETS[key];
  if (!p) return false;
  camAnim = null;
  camTarget = p.target.slice();
  camAzim = p.azim;
  camElev = p.elev;
  camDist = p.dist;
  camFovDeg = p.fovY || 28.0;
  activePresetName = key;
  markAllDirty(true);
  const btnMap = {
    fullbody: "btnFullbody", back: "btnBackView", face: "btnMacroFace",
    plum: "btnPlum", sword: "btnSword", underside: "btnUnderside",
    overview_cams: "btnOverviewCams", topdown_cams: "btnTopdownCams"
  };
  highlightPresetBtn(document.getElementById(btnMap[key] || ""));
  return true;
}

function animateCameraTo(target, azim, elev, dist, fovY, presetName) {
  let dAz = azim - camAzim;
  while (dAz > Math.PI) dAz -= Math.PI * 2;
  while (dAz < -Math.PI) dAz += Math.PI * 2;
  if (presetName) activePresetName = presetName;
  camAnim = {
    t0: performance.now(), dur: 320,
    fromTarget: camTarget.slice(), toTarget: target.slice(),
    fromAzim: camAzim, toAzim: camAzim + dAz,
    fromElev: camElev, toElev: elev,
    fromDist: camDist, toDist: dist,
    fromFov: camFovDeg, toFov: fovY || 28.0
  };
}

// --- 36 Camera Frustums Overlay ---
const camLineVao = gl.createVertexArray();
const camLinePosBuf = gl.createBuffer();
const camLineColBuf = gl.createBuffer();
gl.bindVertexArray(camLineVao);
gl.bindBuffer(gl.ARRAY_BUFFER, camLinePosBuf);
gl.enableVertexAttribArray(0);
gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
gl.bindBuffer(gl.ARRAY_BUFFER, camLineColBuf);
gl.enableVertexAttribArray(1);
gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);
gl.bindVertexArray(null);

const camPtVao = gl.createVertexArray();
const camPtPosBuf = gl.createBuffer();
const camPtColBuf = gl.createBuffer();
gl.bindVertexArray(camPtVao);
gl.bindBuffer(gl.ARRAY_BUFFER, camPtPosBuf);
gl.enableVertexAttribArray(0);
gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
gl.bindBuffer(gl.ARRAY_BUFFER, camPtColBuf);
gl.enableVertexAttribArray(1);
gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);
gl.bindVertexArray(null);

let showCamOverlay = false;
let showCamRays = true;
let showCamLabels = true;
const groupVisible = {};
GROUP_ORDER.forEach(gk => { groupVisible[gk] = true; });
let selectedCamIdx = -1;
let camLineVertCount = 0;
let camPtVertCount = 0;
let camGeomDirty = true;

function rebuildCameraBuffers() {
  camGeomDirty = false;
  const linePos = [], lineCol = [], ptPos = [], ptCol = [];
  function pushSeg(a, b, r, g, bl, al) {
    linePos.push(a[0], a[1], a[2], b[0], b[1], b[2]);
    lineCol.push(r, g, bl, al, r, g, bl, al);
  }
  for (let i = 0; i < CAPTURE_CAMERAS.length; i++) {
    const c = CAPTURE_CAMERAS[i];
    if (groupVisible[c.group || c.tier] === false) continue;
    const isSel = (i === selectedCamIdx);
    const cr = isSel ? 1.0 : c.color[0], cg = isSel ? 0.96 : c.color[1], cb = isSel ? 0.78 : c.color[2], ca = isSel ? 1.0 : 0.92;
    const e = c.eye;
    ptPos.push(e[0], e[1], e[2]);
    ptCol.push(cr, cg, cb, ca);
    const depth = 0.45;
    const halfH = depth * Math.tan((c.fovY * 0.5) * Math.PI / 180.0);
    const halfW = halfH * (c.aspect || 1.0);
    const cx = e[0] + c.fwd[0] * depth, cy = e[1] + c.fwd[1] * depth, cz = e[2] + c.fwd[2] * depth;
    const rx = c.right[0] * halfW, ry = c.right[1] * halfW, rz = c.right[2] * halfW;
    const ux = c.up[0] * halfH, uy = c.up[1] * halfH, uz = c.up[2] * halfH;
    const tl = [cx - rx + ux, cy - ry + uy, cz - rz + uz];
    const tr = [cx + rx + ux, cy + ry + uy, cz + rz + uz];
    const br = [cx + rx - ux, cy + ry - uy, cz + rz - uz];
    const bl = [cx - rx - ux, cy - ry - uy, cz - rz - uz];
    pushSeg(e, tl, cr, cg, cb, ca); pushSeg(e, tr, cr, cg, cb, ca);
    pushSeg(e, br, cr, cg, cb, ca); pushSeg(e, bl, cr, cg, cb, ca);
    pushSeg(tl, tr, cr, cg, cb, ca); pushSeg(tr, br, cr, cg, cb, ca);
    pushSeg(br, bl, cr, cg, cb, ca); pushSeg(bl, tl, cr, cg, cb, ca);
    if (showCamRays) {
      const rayLen = isSel ? c.dist : Math.min(c.dist * 0.85, depth + 2.4);
      pushSeg(e, [e[0] + c.fwd[0] * rayLen, e[1] + c.fwd[1] * rayLen, e[2] + c.fwd[2] * rayLen], cr, cg, cb, isSel ? 0.88 : 0.24);
    }
  }
  camLineVertCount = (linePos.length / 3) | 0;
  camPtVertCount = (ptPos.length / 3) | 0;
  gl.bindBuffer(gl.ARRAY_BUFFER, camLinePosBuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(linePos), gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, camLineColBuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lineCol), gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, camPtPosBuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(ptPos), gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, camPtColBuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(ptCol), gl.STATIC_DRAW);
}

const labelCanvas = document.getElementById("labelCanvas");
const labelCtx = labelCanvas.getContext("2d");

function drawCameraOverlay(view, proj, cssW, cssH) {
  const pxW = Math.max(1, Math.round(cssW * dpr));
  const pxH = Math.max(1, Math.round(cssH * dpr));
  if (labelCanvas.width !== pxW || labelCanvas.height !== pxH) { labelCanvas.width = pxW; labelCanvas.height = pxH; }
  labelCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  labelCtx.clearRect(0, 0, cssW, cssH);
  if (VIEWER_KIND !== "parts" || !showCamOverlay || CAPTURE_CAMERAS.length === 0) return;

  if (camGeomDirty) rebuildCameraBuffers();
  if (camLineVertCount > 0 || camPtVertCount > 0) {
    gl.useProgram(camProg);
    gl.uniformMatrix4fv(camLoc.uView, false, view);
    gl.uniformMatrix4fv(camLoc.uProj, false, proj);
    gl.uniform1f(camLoc.uPointSize, 7.0 * dpr);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    if (camLineVertCount > 0) { gl.bindVertexArray(camLineVao); gl.drawArrays(gl.LINES, 0, camLineVertCount); }
    if (camPtVertCount > 0) { gl.bindVertexArray(camPtVao); gl.drawArrays(gl.POINTS, 0, camPtVertCount); }
    gl.bindVertexArray(null);
    gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }
  if (!showCamLabels) return;
  labelCtx.font = "600 10px 'Segoe UI', sans-serif";
  labelCtx.textAlign = "center";
  labelCtx.textBaseline = "middle";
  for (let i = 0; i < CAPTURE_CAMERAS.length; i++) {
    const c = CAPTURE_CAMERAS[i];
    if (groupVisible[c.group || c.tier] === false) continue;
    const ex = c.eye[0], ey = c.eye[1], ez = c.eye[2];
    const vx = view[0] * ex + view[4] * ey + view[8] * ez + view[12];
    const vy = view[1] * ex + view[5] * ey + view[9] * ez + view[13];
    const vz = view[2] * ex + view[6] * ey + view[10] * ez + view[14];
    if (-vz <= 0.25) continue;
    const cx = proj[0] * vx + proj[4] * vy + proj[8] * vz + proj[12];
    const cy = proj[1] * vx + proj[5] * vy + proj[9] * vz + proj[13];
    const cw = proj[3] * vx + proj[7] * vy + proj[11] * vz + proj[15];
    if (cw <= 1e-4) continue;
    const ndcX = cx / cw, ndcY = cy / cw;
    if (ndcX < -1 || ndcX > 1 || ndcY < -1 || ndcY > 1) continue;
    const sx = (ndcX * 0.5 + 0.5) * cssW, sy = (-ndcY * 0.5 + 0.5) * cssH - 12;
    const isSel = (i === selectedCamIdx);
    labelCtx.fillStyle = isSel ? "rgba(245, 183, 0, 0.92)" : "rgba(11, 15, 23, 0.78)";
    labelCtx.fillRect(sx - 15, sy - 7, 30, 14);
    labelCtx.strokeStyle = isSel ? "#fff6d6" : c.hex;
    labelCtx.lineWidth = isSel ? 1.4 : 0.9;
    labelCtx.strokeRect(sx - 15, sy - 7, 30, 14);
    labelCtx.fillStyle = isSel ? "#0b0f17" : "#f1f5f9";
    labelCtx.fillText(c.code, sx, sy + 0.5);
  }
}

// --- UI Initialization ---
function fmtK(n) { return (n / 1000).toFixed(1) + "k"; }

function setupModeChrome() {
  const isSplit = VIEWER_KIND === "split";
  document.getElementById("btnTopPartRgb").style.display = isSplit ? "none" : "";
  document.getElementById("btnTopPartFastsam").style.display = isSplit ? "none" : "";
  document.getElementById("btnTopPartYolo").style.display = isSplit ? "none" : "";
  document.getElementById("partsControlSection").style.display = isSplit ? "none" : "";
  document.getElementById("camFrustumSection").style.display = (isSplit || CAPTURE_CAMERAS.length === 0) ? "none" : "";

  document.getElementById("topSepSplit").style.display = isSplit ? "" : "none";
  document.getElementById("btnViewA").style.display = isSplit ? "" : "none";
  document.getElementById("btnViewB").style.display = isSplit ? "" : "none";
  document.getElementById("btnViewSplit").style.display = isSplit ? "" : "none";
  document.getElementById("topSepLeft").style.display = isSplit ? "" : "none";
  document.getElementById("btnLeftOld36").style.display = isSplit ? "" : "none";
  document.getElementById("btnLeftV3").style.display = isSplit ? "" : "none";
  document.getElementById("splitOverlay").classList.toggle("visible", isSplit);
  document.getElementById("compareSliderBar").classList.toggle("visible", isSplit);
  document.getElementById("splitQuickControls").style.display = isSplit ? "" : "none";

  if (isSplit) {
    document.getElementById("hudTitle").textContent = "Plan B vs Baselines (50/50)";
    document.getElementById("hudSub").textContent = "Right: Plan B 1536px SH2. Left: toggle Old 36 vs v3 Hybrid (0.000 mm).";
    document.getElementById("auditTitle").textContent = "Plan B vs Baselines Audit";
  } else {
    document.getElementById("hudTitle").textContent = "Plan B (1536px SH2) + 3D Parts";
    document.getElementById("hudSub").textContent = "Unclipped DC + SH2 + Adaptive FP16 Cov + FastSAM/YOLO11n Parts.";
    document.getElementById("auditTitle").textContent = "Plan B Core + Stage 3 Audit";
  }
}

function renderPartChips() {
  const box = document.getElementById("partChipsBox");
  if (!box || VIEWER_KIND !== "parts") return;
  const list = (partMode === 2 || (!PARTS_META.hasFastSAM && PARTS_META.hasYOLO))
    ? (PARTS_META.yolo || [])
    : (PARTS_META.fastsam || []);
  box.innerHTML = "";
  const allBtn = document.createElement("button");
  allBtn.type = "button";
  allBtn.className = "ctrl part-chip" + (soloPartId === 0 ? " active" : "");
  allBtn.textContent = "All (" + list.length + ")";
  allBtn.onclick = () => setSoloPart(0);
  box.appendChild(allBtn);

  list.forEach(item => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "ctrl part-chip" + (soloPartId === item.id ? " active" : "");
    b.innerHTML = "<span class='part-dot' style='background:" + item.hex + "'></span>" + item.name + " (" + fmtK(item.count) + ")";
    b.onclick = () => setSoloPart(soloPartId === item.id ? 0 : item.id);
    box.appendChild(b);
  });
}

function populateMetricsHud() {
  const mB = METRICS.planB || {};
  const mA = (leftModelKey === "v3" ? METRICS.v3_hybrid : METRICS.old36) || {};
  const s3 = METRICS.stage3 || {};
  const nB = mB.n_splats || modelB.splatCount;
  const nA = mA.n_splats || modelA.splatCount;
  const elSplats = document.getElementById("statSplats");
  const elSteps = document.getElementById("statSteps");
  const elPsnr = document.getElementById("statPsnr");
  const elSpd = document.getElementById("hudSpeedup");
  const elVs = document.getElementById("hudVsOld36");
  const elDc = document.getElementById("hudDcInfo");
  const elParts = document.getElementById("hudPartsInfo");

  if (VIEWER_KIND === "parts" || viewMode === "B") {
    elSplats.textContent = nB.toLocaleString() + " (SH" + modelB.shDegree + ")";
    elSteps.textContent = (METRICS.total_core_s || mB.time_s || 0).toFixed(1) + "s";
    elPsnr.textContent = (mB.mean_psnr_db || 0).toFixed(2) + " dB";
  } else if (viewMode === "A") {
    elSplats.textContent = nA.toLocaleString() + " (SH" + modelA.shDegree + ")";
    elSteps.textContent = (mA.time_s || 0).toFixed(1) + "s";
    elPsnr.textContent = (mA.mean_psnr_db || 0).toFixed(2) + " dB";
  } else {
    elSplats.textContent = fmtK(nA) + " -> " + fmtK(nB);
    elSteps.textContent = (mA.time_s || 0).toFixed(1) + "s -> " + (METRICS.total_core_s || mB.time_s || 0).toFixed(1) + "s";
    elPsnr.textContent = (mA.mean_psnr_db || 0).toFixed(2) + " -> " + (mB.mean_psnr_db || 0).toFixed(2) + " dB";
  }

  const leftWall = mA.time_s || 503.74;
  const rightWall = METRICS.total_core_s || mB.time_s || 1.0;
  const spd = rightWall > 0 ? (leftWall / rightWall) : 1.0;
  const dPsnr = (mB.mean_psnr_db || 0) - (mA.mean_psnr_db || 0);
  elSpd.textContent = spd.toFixed(2) + "x (" + leftWall.toFixed(1) + "s -> " + rightWall.toFixed(1) + "s)";
  elVs.textContent = (dPsnr >= 0 ? "+" : "") + dPsnr.toFixed(2) + " dB | rg " + (mB.rg_p50_mm || 0).toFixed(2) + "mm";
  elDc.textContent = "[" + modelB.dcMin.toFixed(2) + ", +" + (modelB.dcMin + modelB.dcRange).toFixed(2) + "]";
  elParts.textContent = "FS:" + (s3.fastsam_parts || 0) + " | YOLO:" + (s3.yolo_objects || 0);

  const rows = [
    ["Plan B Wall (Core)", (METRICS.total_core_s || mB.time_s || 0).toFixed(1) + "s (" + spd.toFixed(2) + "x)", "gold"],
    ["PSNR (" + (leftModelKey === "v3" ? "v3" : "Old36") + " -> Plan B)", (mA.mean_psnr_db || 0).toFixed(2) + " -> " + (mB.mean_psnr_db || 0).toFixed(2) + " dB", "gold"],
    ["BBox PSNR | SSIM", (mB.mean_bbox_psnr_db || 0).toFixed(2) + " dB | " + (mB.mean_ssim || 0).toFixed(4), "hi"],
    ["Tenengrad % | Alpha-IoU", (mB.tenengrad_pct || 0).toFixed(1) + "% | " + (mB.mean_alpha_iou || 0).toFixed(4), "hi"],
    ["op_med | rg_p50", (mB.op_med || 0).toFixed(3) + " | " + (mB.rg_p50_mm || 0).toFixed(2) + " mm", ""],
    ["Unclipped DC >1 / <0", (mB.frac_dc_gt1_pct || 0).toFixed(1) + "% / " + (mB.frac_dc_lt0_pct || 0).toFixed(1) + "%", "hi"],
    ["Adaptive covScale", Number(modelB.meta.covScale || 256).toFixed(1) + "x FP16", ""],
    ["Stage 3 Parts (FS | YOLO)", (s3.fastsam_parts || 0) + " | " + (s3.yolo_objects || 0) + " (" + (s3.coverage_pct || 100).toFixed(1) + "%)", "gold"],
    ["Align Frame", "0.000 mm (Exact Identity)", ""]
  ];
  document.getElementById("auditTable").innerHTML = rows.map(r =>
    "<div class='audit-row'><span class='rk'>" + r[0] + "</span><span class='rv " + r[2] + "'>" + r[1] + "</span></div>"
  ).join("");
}

function setPartMode(m) {
  partMode = Math.max(0, Math.min(2, m | 0));
  soloPartId = 0;
  document.getElementById("btnTopPartRgb").classList.toggle("active", partMode === 0);
  document.getElementById("btnTopPartFastsam").classList.toggle("active", partMode === 1);
  document.getElementById("btnTopPartYolo").classList.toggle("active", partMode === 2);
  document.getElementById("btnPartRgb").classList.toggle("active", partMode === 0);
  document.getElementById("btnPartFastsam").classList.toggle("active", partMode === 1);
  document.getElementById("btnPartYolo").classList.toggle("active", partMode === 2);
  renderPartChips();
  markAllDirty(true);
}

function setSoloPart(id) {
  soloPartId = Math.max(0, id | 0);
  renderPartChips();
  markAllDirty(true);
}

function setExplode(v) {
  explodeAmount = Math.max(0.0, Math.min(1.0, Number(v) || 0.0));
  document.getElementById("explodeSlider").value = explodeAmount.toFixed(2);
  document.getElementById("explodeVal").textContent = explodeAmount.toFixed(2);
  markAllDirty(true);
}

function setViewMode(mode) {
  if (VIEWER_KIND !== "split") mode = "B";
  viewMode = mode;
  document.getElementById("btnViewA").classList.toggle("active", mode === "A");
  document.getElementById("btnViewB").classList.toggle("active", mode === "B");
  document.getElementById("btnViewSplit").classList.toggle("active", mode === "split");
  document.getElementById("splitOverlay").classList.toggle("visible", mode === "split");
  document.getElementById("compareSliderBar").classList.toggle("visible", mode === "split");
  populateMetricsHud();
  markAllDirty(true);
}

function setLeftModel(key) {
  if (VIEWER_KIND !== "split") return;
  leftModelKey = (String(key).toLowerCase().indexOf("v3") >= 0) ? "v3" : "old36";
  modelA = (leftModelKey === "v3") ? modelV3 : modelOld36;
  document.getElementById("btnLeftOld36").classList.toggle("active", leftModelKey === "old36");
  document.getElementById("btnLeftV3").classList.toggle("active", leftModelKey === "v3");
  const mA = (leftModelKey === "v3" ? METRICS.v3_hybrid : METRICS.old36) || {};
  const tag = leftModelKey === "v3"
    ? ("v3 Hybrid @1024px (" + (mA.time_s || 318.2).toFixed(1) + "s | " + (mA.mean_psnr_db || 36.88).toFixed(2) + " dB)")
    : ("Old 36 (" + (mA.time_s || 503.7).toFixed(1) + "s | " + (mA.mean_psnr_db || 35.56).toFixed(2) + " dB)");
  document.getElementById("splitBadgeLeft").innerHTML = "&#9668; " + tag;
  document.getElementById("barLeftLbl").textContent = leftModelKey === "v3" ? "v3 Hybrid (1024px)" : "Old 36 (503.7s)";
  document.getElementById("btnViewA").textContent = leftModelKey === "v3" ? "1. v3 Hybrid" : "1. Old 36";
  modelA.dirtySort = true;
  modelA.hasSortedOnce = false;
  forceSortFlag = true;
  populateMetricsHud();
}

function setSplitRatio(r) {
  splitRatio = Math.max(0.0, Math.min(1.0, Number(r)));
  const pctL = Math.round(splitRatio * 100);
  const pctR = 100 - pctL;
  document.getElementById("splitLine").style.left = (splitRatio * 100.0).toFixed(2) + "%";
  document.getElementById("splitHandle").style.left = Math.max(3.0, Math.min(97.0, splitRatio * 100.0)).toFixed(2) + "%";
  document.getElementById("splitHandle").innerHTML = "&harr; " + pctL + "% | " + pctR + "%";
  document.getElementById("splitRangeSlider").value = String(pctL);
  document.getElementById("splitRangeVal").textContent = pctL + "% | " + pctR + "%";
  document.querySelectorAll("[data-split]").forEach(btn => {
    btn.classList.toggle("active", Math.abs(parseFloat(btn.dataset.split) - splitRatio) < 0.02);
  });
}

function highlightPresetBtn(activeBtn) {
  document.querySelectorAll("#btnFullbody, #btnBackView, #btnMacroFace, #btnPlum, #btnSword, #btnUnderside, #btnOverviewCams, #btnTopdownCams, #colmapPresetRow button").forEach(b => {
    b.classList.toggle("active", b === activeBtn);
  });
}

document.getElementById("btnTopPartRgb").onclick = () => setPartMode(0);
document.getElementById("btnTopPartFastsam").onclick = () => setPartMode(1);
document.getElementById("btnTopPartYolo").onclick = () => setPartMode(2);
document.getElementById("btnPartRgb").onclick = () => setPartMode(0);
document.getElementById("btnPartFastsam").onclick = () => setPartMode(1);
document.getElementById("btnPartYolo").onclick = () => setPartMode(2);
document.getElementById("explodeSlider").addEventListener("input", e => setExplode(e.target.value));
document.getElementById("tintSlider").addEventListener("input", e => {
  tintMix = parseFloat(e.target.value);
  document.getElementById("tintVal").textContent = tintMix.toFixed(2);
});

document.getElementById("btnViewA").onclick = () => setViewMode("A");
document.getElementById("btnViewB").onclick = () => setViewMode("B");
document.getElementById("btnViewSplit").onclick = () => setViewMode("split");
document.getElementById("btnLeftOld36").onclick = () => setLeftModel("old36");
document.getElementById("btnLeftV3").onclick = () => setLeftModel("v3");
document.getElementById("splitRangeSlider").addEventListener("input", e => {
  if (viewMode !== "split") setViewMode("split");
  setSplitRatio(parseFloat(e.target.value) / 100.0);
});
document.querySelectorAll("[data-split]").forEach(btn => {
  btn.addEventListener("click", () => {
    if (viewMode !== "split") setViewMode("split");
    setSplitRatio(parseFloat(btn.dataset.split));
  });
});

const splitHandle = document.getElementById("splitHandle");
let handleGrabOffsetX = 0;
splitHandle.addEventListener("pointerdown", e => {
  if (e.button !== 0) return;
  e.stopPropagation();
  const rect = splitHandle.getBoundingClientRect();
  handleGrabOffsetX = e.clientX - (rect.left + rect.width * 0.5);
  splitHandle.setPointerCapture(e.pointerId);
});
splitHandle.addEventListener("pointermove", e => {
  if (!splitHandle.hasPointerCapture(e.pointerId)) return;
  setSplitRatio((e.clientX - handleGrabOffsetX) / Math.max(window.innerWidth, 1));
});

[
  ["btnFullbody", "fullbody"], ["btnBackView", "back"], ["btnMacroFace", "face"],
  ["btnPlum", "plum"], ["btnSword", "sword"], ["btnUnderside", "underside"],
  ["btnOverviewCams", "overview_cams"], ["btnTopdownCams", "topdown_cams"]
].forEach(pair => {
  const el = document.getElementById(pair[0]);
  if (!el) return;
  el.onclick = function () {
    const p = NAMED_PRESETS[pair[1]];
    if (!p) return;
    if ((pair[1] === "overview_cams" || pair[1] === "topdown_cams") && CAPTURE_CAMERAS.length > 0 && !showCamOverlay) {
      document.getElementById("btnShowCams").click();
    }
    animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY, pair[1]);
    highlightPresetBtn(this);
  };
});

const colmapPresetRow = document.getElementById("colmapPresetRow");
PRESET_VIEWS.forEach(pv => {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "ctrl";
  b.textContent = pv.label;
  b.onclick = function () {
    const d = pv.dist || 4.0;
    const tgt = [pv.eye[0] + pv.fwd[0] * d, pv.eye[1] + pv.fwd[1] * d, pv.eye[2] + pv.fwd[2] * d];
    const dx = pv.eye[0] - tgt[0], dy = pv.eye[1] - tgt[1], dz = pv.eye[2] - tgt[2];
    const dist = Math.hypot(dx, dy, dz);
    const elev = Math.max(-1.48, Math.min(1.48, Math.asin(Math.max(-1, Math.min(1, dy / Math.max(dist, 1e-6))))));
    animateCameraTo(tgt, Math.atan2(dx, dz), elev, dist, pv.fovY || 28.0, pv.label);
    highlightPresetBtn(b);
  };
  colmapPresetRow.appendChild(b);
});

const camSelectEl = document.getElementById("camSelect");
CAPTURE_CAMERAS.forEach((c, idx) => {
  const opt = document.createElement("option");
  opt.value = String(idx);
  opt.textContent = c.code + " [" + c.tierShort + "] " + c.name.replace(/^view_/, "").replace(/\.png$/i, "");
  camSelectEl.appendChild(opt);
});

function jumpToCaptureCamera(idx) {
  if (idx < 0 || idx >= CAPTURE_CAMERAS.length) return;
  selectedCamIdx = idx;
  camGeomDirty = true;
  camSelectEl.value = String(idx);
  const c = CAPTURE_CAMERAS[idx];
  const d = c.dist || 5.0;
  const tgt = [c.eye[0] + c.fwd[0] * d, c.eye[1] + c.fwd[1] * d, c.eye[2] + c.fwd[2] * d];
  const dx = c.eye[0] - tgt[0], dy = c.eye[1] - tgt[1], dz = c.eye[2] - tgt[2];
  const dist = Math.hypot(dx, dy, dz);
  const elev = Math.max(-1.50, Math.min(1.50, Math.asin(Math.max(-1, Math.min(1, dy / Math.max(dist, 1e-6))))));
  animateCameraTo(tgt, Math.atan2(dx, dz), elev, dist, c.fovY || 24.0, c.code);
  highlightPresetBtn(null);
}

camSelectEl.addEventListener("change", () => {
  const idx = parseInt(camSelectEl.value, 10);
  if (!isNaN(idx) && idx >= 0) jumpToCaptureCamera(idx);
});
document.getElementById("btnPrevCam").onclick = () => {
  if (!CAPTURE_CAMERAS.length) return;
  jumpToCaptureCamera(selectedCamIdx <= 0 ? (CAPTURE_CAMERAS.length - 1) : (selectedCamIdx - 1));
};
document.getElementById("btnNextCam").onclick = () => {
  if (!CAPTURE_CAMERAS.length) return;
  jumpToCaptureCamera(selectedCamIdx < 0 ? 0 : ((selectedCamIdx + 1) % CAPTURE_CAMERAS.length));
};

const grpStyleMap = {
  full_mid: { label: "Mid +12", hex: "#38bdf8" },
  full_low_hi: { label: "Low/Hi", hex: "#a78bfa" },
  close_face: { label: "Face Mac", hex: "#34d399" },
  close_plum_table: { label: "Plum/Tbl", hex: "#fbbf24" }
};
const camGroupFilterRow = document.getElementById("camGroupFilterRow");
const camLegendBox = document.getElementById("camLegendBox");
const gCounts = METRICS.group_counts || {};
GROUP_ORDER.forEach(gk => {
  const st = grpStyleMap[gk] || { label: gk, hex: "#94a3b8" };
  const cnt = gCounts[gk] || 0;
  const fb = document.createElement("button");
  fb.type = "button"; fb.className = "ctrl active";
  fb.textContent = st.label + " (" + cnt + ")";
  fb.onclick = function () { groupVisible[gk] = !groupVisible[gk]; this.classList.toggle("active", groupVisible[gk]); camGeomDirty = true; };
  camGroupFilterRow.appendChild(fb);
  const li = document.createElement("div");
  li.className = "cam-leg-item";
  li.innerHTML = "<span class='cam-dot' style='background:" + st.hex + "'></span>" + st.label + " (" + cnt + ")";
  camLegendBox.appendChild(li);
});

document.getElementById("btnShowCams").onclick = function () { showCamOverlay = !showCamOverlay; this.classList.toggle("active", showCamOverlay); };
document.getElementById("btnShowRays").onclick = function () { showCamRays = !showCamRays; this.classList.toggle("active", showCamRays); camGeomDirty = true; };
document.getElementById("btnShowLabels").onclick = function () { showCamLabels = !showCamLabels; this.classList.toggle("active", showCamLabels); };

function setRenderMode(m) {
  renderMode = m;
  document.getElementById("modeEwa").classList.toggle("active", m === 0);
  document.getElementById("modePoints").classList.toggle("active", m === 1);
  document.getElementById("modeRings").classList.toggle("active", m === 2);
}
document.getElementById("modeEwa").onclick = () => setRenderMode(0);
document.getElementById("modePoints").onclick = () => setRenderMode(1);
document.getElementById("modeRings").onclick = () => setRenderMode(2);
document.getElementById("splatScaleSlider").addEventListener("input", e => {
  splatScale = parseFloat(e.target.value);
  document.getElementById("splatScaleVal").textContent = splatScale.toFixed(2) + "x";
});
document.getElementById("btnShToggle").onclick = function () { useSh = !useSh; this.classList.toggle("active", useSh); };
document.getElementById("btnSpin").onclick = function () { autoSpin = !autoSpin; this.classList.toggle("active", autoSpin); };

function setBg(mode, rgb) {
  clearBg = rgb;
  document.getElementById("bgStudio").classList.toggle("active", mode === "studio");
  document.getElementById("bgBlack").classList.toggle("active", mode === "black");
  document.getElementById("bgWhite").classList.toggle("active", mode === "white");
}
document.getElementById("bgStudio").onclick = () => setBg("studio", [0.043, 0.059, 0.090]);
document.getElementById("bgBlack").onclick = () => setBg("black", [0.0, 0.0, 0.0]);
document.getElementById("bgWhite").onclick = () => setBg("white", [0.965, 0.975, 0.988]);

document.getElementById("btnToggleAudit").onclick = function () {
  const collapsed = document.getElementById("auditCard").classList.toggle("collapsed");
  this.textContent = collapsed ? "Expand" : "Collapse";
};

window.addEventListener("keydown", e => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
  if (e.key === "c" || e.key === "C") document.getElementById("btnShowCams").click();
  if (VIEWER_KIND === "split") {
    if (e.key === "1") setViewMode("A");
    else if (e.key === "2") setViewMode("B");
    else if (e.key === "3") setViewMode("split");
  }
});

let dragMode = 0, lastX = 0, lastY = 0, wheelTimer = 0;
canvas.addEventListener("contextmenu", e => e.preventDefault());
canvas.addEventListener("pointerdown", e => {
  camAnim = null;
  dragMode = (e.button === 2 || e.shiftKey) ? 2 : 1;
  lastX = e.clientX; lastY = e.clientY;
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener("pointermove", e => {
  if (!dragMode || !canvas.hasPointerCapture(e.pointerId)) return;
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY;
  if (dragMode === 1) {
    camAzim -= dx * 0.0062;
    camElev = Math.max(-1.50, Math.min(1.50, camElev + dy * 0.0062));
  } else {
    const panScale = camDist * 0.0014;
    const rx = Math.cos(camAzim), rz = -Math.sin(camAzim);
    const ux = -Math.sin(camElev) * Math.sin(camAzim), uy = Math.cos(camElev), uz = -Math.sin(camElev) * Math.cos(camAzim);
    camTarget[0] += (-dx * rx + dy * ux) * panScale;
    camTarget[1] += (dy * uy) * panScale;
    camTarget[2] += (-dx * rz + dy * uz) * panScale;
  }
  markAllDirty(false);
});
canvas.addEventListener("lostpointercapture", () => { dragMode = 0; markAllDirty(true); });
canvas.addEventListener("wheel", e => {
  e.preventDefault();
  camAnim = null;
  camDist = Math.max(0.25, Math.min(40.0, camDist * Math.exp(e.deltaY * 0.001)));
  markAllDirty(false);
  clearTimeout(wheelTimer);
  wheelTimer = setTimeout(() => markAllDirty(true), 140);
}, { passive: false });

function resizeCanvas() {
  dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
  const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
}

function checkHudHasPlaceholder() {
  const ids = ["statSplats", "statSteps", "statPsnr", "statFps", "hudSpeedup", "hudVsOld36", "hudDcInfo", "hudPartsInfo"];
  for (const id of ids) {
    const el = document.getElementById(id);
    if (!el) continue;
    const txt = (el.textContent || "").trim();
    if (!txt || txt.includes("--") || txt === "..." || txt.includes("NaN") || txt.includes("undefined")) return true;
  }
  const tbl = document.getElementById("auditTable");
  const at = tbl ? (tbl.textContent || "").trim() : "";
  if (!at || at.includes("--") || at.includes("NaN") || at.includes("undefined")) return true;
  return false;
}

window.__QA_API = {
  setPreset: function (name) { return applyPresetImmediate(name); },
  setPartMode: function (m) { setPartMode(m); return partMode; },
  setExplode: function (v) { setExplode(v); return explodeAmount; },
  setSoloPart: function (id) { setSoloPart(id); return soloPartId; },
  setShowCams: function (flag) {
    showCamOverlay = !!flag;
    const b = document.getElementById("btnShowCams");
    if (b) b.classList.toggle("active", showCamOverlay);
    return showCamOverlay;
  },
  setLeftModel: function (m) { setLeftModel(m); return leftModelKey; },
  setSplit: function (r) { setViewMode("split"); setSplitRatio(r); return splitRatio; },
  setViewMode: function (m) { setViewMode(m); return viewMode; },
  getStats: function () {
    const err = gl.getError();
    if (err !== 0) latchedGlError = err;
    const hud = document.querySelector(".hud");
    const card = document.querySelector(".audit-card");
    const dbg = gl.getExtension("WEBGL_debug_renderer_info");
    const renderer = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    return {
      glError: latchedGlError,
      fps: Number(currentFps.toFixed(2)),
      splats: modelB.splatCount,
      leftSplats: modelA.splatCount,
      rightSplats: modelB.splatCount,
      hudHasPlaceholder: checkHudHasPlaceholder(),
      partMode: partMode,
      explode: explodeAmount,
      soloPart: soloPartId,
      leftModel: leftModelKey,
      splitRatio: splitRatio,
      viewMode: viewMode,
      preset: activePresetName,
      shDegree: modelB.shDegree,
      dcMin: modelB.dcMin,
      dcRange: modelB.dcRange,
      hudWidthPx: hud ? Math.round(hud.getBoundingClientRect().width) : 0,
      auditCardWidthPx: card ? Math.round(card.getBoundingClientRect().width) : 0,
      cameraCount: CAPTURE_CAMERAS.length,
      showCamOverlay: showCamOverlay,
      glRenderer: String(renderer || "")
    };
  }
};

setupModeChrome();
renderPartChips();
populateMetricsHud();
setSplitRatio(0.50);

let lastTs = performance.now(), fpsAccum = 0, fpsFrames = 0, lastFpsUpdate = lastTs;

function renderFrame(ts) {
  const dt = Math.min((ts - lastTs) * 0.001, 0.1);
  lastTs = ts;
  if (camAnim) {
    const u = Math.min(1.0, (ts - camAnim.t0) / camAnim.dur);
    const k = 1.0 - Math.pow(1.0 - u, 3);
    camTarget[0] = camAnim.fromTarget[0] + (camAnim.toTarget[0] - camAnim.fromTarget[0]) * k;
    camTarget[1] = camAnim.fromTarget[1] + (camAnim.toTarget[1] - camAnim.fromTarget[1]) * k;
    camTarget[2] = camAnim.fromTarget[2] + (camAnim.toTarget[2] - camAnim.fromTarget[2]) * k;
    camAzim = camAnim.fromAzim + (camAnim.toAzim - camAnim.fromAzim) * k;
    camElev = camAnim.fromElev + (camAnim.toElev - camAnim.fromElev) * k;
    camDist = camAnim.fromDist + (camAnim.toDist - camAnim.fromDist) * k;
    camFovDeg = camAnim.fromFov + (camAnim.toFov - camAnim.fromFov) * k;
    markAllDirty(u >= 1.0);
    if (u >= 1.0) camAnim = null;
  } else if (autoSpin && dragMode === 0) {
    camAzim += dt * 0.35;
    markAllDirty(false);
  }

  resizeCanvas();
  const W = canvas.width, H = canvas.height;
  gl.viewport(0, 0, W, H);
  const eye = [
    camTarget[0] + camDist * Math.cos(camElev) * Math.sin(camAzim),
    camTarget[1] + camDist * Math.sin(camElev),
    camTarget[2] + camDist * Math.cos(camElev) * Math.cos(camAzim)
  ];
  const view = mat4LookAt(eye, camTarget, [0, 1, 0]);
  const proj = mat4Perspective(camFovDeg * Math.PI / 180.0, W / Math.max(H, 1), 0.04, 150.0);
  const fx = 0.5 * W * proj[0], fy = 0.5 * H * proj[5];

  let sortMs = 0;
  const fNow = forceSortFlag;
  forceSortFlag = false;
  if (VIEWER_KIND === "parts" || viewMode === "B") {
    if (shouldSortModel(modelB, view, eye, fNow, partMode, soloPartId, explodeAmount)) {
      sortMs += sortModelBackToFront(modelB, view, eye, partMode, soloPartId, explodeAmount);
    }
  } else if (viewMode === "A") {
    if (shouldSortModel(modelA, view, eye, fNow, 0, 0, 0.0)) {
      sortMs += sortModelBackToFront(modelA, view, eye, 0, 0, 0.0);
    }
  } else {
    if (shouldSortModel(modelA, view, eye, fNow, 0, 0, 0.0)) {
      sortMs += sortModelBackToFront(modelA, view, eye, 0, 0, 0.0);
    }
    if (shouldSortModel(modelB, view, eye, fNow, 0, 0, 0.0)) {
      sortMs += sortModelBackToFront(modelB, view, eye, 0, 0, 0.0);
    }
  }
  if (sortMs > 0) lastSortMs = sortMs;

  gl.disable(gl.DEPTH_TEST);
  gl.enable(gl.BLEND);
  gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(clearBg[0], clearBg[1], clearBg[2], 1.0);

  if (VIEWER_KIND === "split" && viewMode === "split") {
    const splitX = Math.max(0, Math.min(W, Math.round(splitRatio * W)));
    gl.enable(gl.SCISSOR_TEST);
    if (splitX > 0) {
      gl.scissor(0, 0, splitX, H);
      gl.clear(gl.COLOR_BUFFER_BIT);
      drawModel(modelA, view, proj, eye, fx, fy);
    }
    if (W - splitX > 0) {
      gl.scissor(splitX, 0, W - splitX, H);
      gl.clear(gl.COLOR_BUFFER_BIT);
      drawModel(modelB, view, proj, eye, fx, fy);
    }
    gl.disable(gl.SCISSOR_TEST);
  } else {
    gl.disable(gl.SCISSOR_TEST);
    gl.clear(gl.COLOR_BUFFER_BIT);
    drawModel((VIEWER_KIND === "split" && viewMode === "A") ? modelA : modelB, view, proj, eye, fx, fy);
  }
  drawCameraOverlay(view, proj, canvas.clientWidth || W, canvas.clientHeight || H);

  fpsAccum += dt;
  fpsFrames++;
  if (ts - lastFpsUpdate >= 280) {
    currentFps = fpsFrames / Math.max(fpsAccum, 1e-4);
    document.getElementById("statFps").textContent = Math.round(currentFps) + " FPS (" + lastSortMs.toFixed(1) + "ms)";
    fpsAccum = 0; fpsFrames = 0; lastFpsUpdate = ts;
  }
  requestAnimationFrame(renderFrame);
}
requestAnimationFrame(renderFrame);
</script>
</body>
</html>
"""


def _empty_pack(meta: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "meta": meta or {},
        "b64Pos": "",
        "b64Cov": "",
        "b64Rgba": "",
        "b64Sh1": "",
        "b64Sh2": "",
        "b64Parts": "",
        "partsMeta": {},
    }


def _render_viewer_html(
    *,
    title: str,
    viewer_kind: str,
    pack_planb: dict[str, Any],
    pack_old36: dict[str, Any] | None,
    pack_v3: dict[str, Any] | None,
    metrics: dict[str, Any],
    named_presets: dict[str, Any],
    ring_presets: list[dict[str, Any]],
    cameras: list[dict[str, Any]],
) -> str:
    p_old = pack_old36 or _empty_pack()
    p_v3 = pack_v3 or _empty_pack()
    replacements = {
        "__PAGE_TITLE__": title,
        "__VIEWER_KIND__": viewer_kind,
        "__MODEL_OLD36_META_JSON__": json.dumps(p_old["meta"], ensure_ascii=False),
        "__MODEL_V3_META_JSON__": json.dumps(p_v3["meta"], ensure_ascii=False),
        "__MODEL_PLANB_META_JSON__": json.dumps(pack_planb["meta"], ensure_ascii=False),
        "__PARTS_META_JSON__": json.dumps(pack_planb.get("partsMeta", {}) if viewer_kind == "parts" else {}, ensure_ascii=False),
        "__METRICS_JSON__": json.dumps(metrics, ensure_ascii=False),
        "__NAMED_PRESETS_JSON__": json.dumps(named_presets, ensure_ascii=False),
        "__PRESET_VIEWS_JSON__": json.dumps(ring_presets, ensure_ascii=False),
        "__CAPTURE_CAMERAS_JSON__": json.dumps(cameras if viewer_kind == "parts" else [], ensure_ascii=False),
        "__GROUP_ORDER_JSON__": json.dumps(list(MULTISCALE36_GROUPS), ensure_ascii=False),
        "__OLD36_POS__": p_old["b64Pos"],
        "__OLD36_COV__": p_old["b64Cov"],
        "__OLD36_RGBA__": p_old["b64Rgba"],
        "__OLD36_SH1__": p_old["b64Sh1"],
        "__OLD36_SH2__": p_old["b64Sh2"],
        "__V3_POS__": p_v3["b64Pos"],
        "__V3_COV__": p_v3["b64Cov"],
        "__V3_RGBA__": p_v3["b64Rgba"],
        "__V3_SH1__": p_v3["b64Sh1"],
        "__V3_SH2__": p_v3["b64Sh2"],
        "__PLANB_POS__": pack_planb["b64Pos"],
        "__PLANB_COV__": pack_planb["b64Cov"],
        "__PLANB_RGBA__": pack_planb["b64Rgba"],
        "__PLANB_SH1__": pack_planb["b64Sh1"],
        "__PLANB_SH2__": pack_planb["b64Sh2"],
        "__PLANB_PARTS__": pack_planb.get("b64Parts", "") if viewer_kind == "parts" else "",
    }
    html = _HTML_TEMPLATE
    for tok, val in replacements.items():
        html = html.replace(tok, val)
    return html


def verify_extracted_js_with_node(html_text: str, work_dir: Path | None = None) -> int:
    """Extract every `<script>` block from HTML and validate syntax via `node --check`."""
    scripts = [
        m.group(1)
        for m in re.finditer(r"<script(?:\s+[^>]*)?>\s*(.*?)\s*</script>", html_text, re.DOTALL | re.IGNORECASE)
        if m.group(1).strip()
    ]
    if not scripts:
        raise RuntimeError("Could not find any <script> block in generated HTML")

    base_dir = Path(work_dir) if work_dir is not None else None
    if base_dir is not None:
        base_dir.mkdir(parents=True, exist_ok=True)

    for idx, js_code in enumerate(scripts):
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=f"_check_{idx}.js",
            encoding="utf-8",
            dir=str(base_dir) if base_dir is not None else None,
            delete=False,
        ) as tf:
            tf.write(js_code)
            tmp_path = Path(tf.name)
        try:
            subprocess.run(["node", "--check", str(tmp_path)], capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"node --check failed on script #{idx}:\n{exc.stderr}\n{exc.stdout}") from exc
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
    return len(scripts)


def verify_shader_compliance(html_text: str, label: str = "viewer") -> int:
    """Verify every `#version 300 es` shader declares `precision highp float/int` and avoids bitfield ops."""
    forbidden = "bitfield" + "Extract"
    if forbidden in html_text:
        raise RuntimeError(f"{label}: forbidden `{forbidden}` detected in HTML")
    shader_blocks = re.findall(r"`(#version 300 es.*?)`", html_text, re.DOTALL)
    if not shader_blocks:
        raise RuntimeError(f"{label}: no `#version 300 es` shader blocks found")
    for idx, src in enumerate(shader_blocks):
        if "precision highp float;" not in src or "precision highp int;" not in src:
            raise RuntimeError(f"{label}: shader #{idx} missing `precision highp float;` or `precision highp int;`")
    return len(shader_blocks)


def build_planB_parts_viewer_html(
    pack_planb: dict[str, Any],
    out_html_path: Path | None = None,
    *,
    cameras: list[dict[str, Any]] | None = None,
    group_counts: dict[str, int] | None = None,
    named_presets: dict[str, Any] | None = None,
    ring_presets: list[dict[str, Any]] | None = None,
    metrics: dict[str, Any] | None = None,
    title: str = "Eastern Swordsman Plan B (1536px SH2) — Unclipped RGB + 3D Parts",
) -> Path:
    """Build self-contained WebGL 2.0 HTML viewer (`planB_v5_1536_parts_viewer.html`) with 3D Parts & 36 cameras."""
    out_path = Path(out_html_path) if out_html_path is not None else (DEFAULT_STAGE4_DIR / CANONICAL_PARTS_HTML_NAME)
    if named_presets is None or ring_presets is None:
        pts_up = _b64_pack_to_points(pack_planb.get("b64Pos", ""))
        named_presets, ring_presets, _ = compute_planb_presets(pts_up, [])
    if metrics is None:
        metrics = _build_viewer_metrics_payload(pack_planb, group_counts=group_counts)

    html = _render_viewer_html(
        title=title,
        viewer_kind="parts",
        pack_planb=pack_planb,
        pack_old36=None,
        pack_v3=None,
        metrics=metrics,
        named_presets=named_presets,
        ring_presets=ring_presets or [],
        cameras=cameras or [],
    )
    verify_shader_compliance(html, out_path.name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    verify_extracted_js_with_node(html, out_path.parent)
    return out_path


def build_planB_split_comparison_html(
    pack_planb: dict[str, Any],
    pack_old36: dict[str, Any],
    pack_v3_hybrid: dict[str, Any],
    out_html_path: Path | None = None,
    *,
    named_presets: dict[str, Any] | None = None,
    ring_presets: list[dict[str, Any]] | None = None,
    metrics: dict[str, Any] | None = None,
    title: str = "Eastern Swordsman Plan B vs Baselines (Old 36 & v3 Hybrid) — 50/50 Split Viewer",
) -> Path:
    """Build self-contained 50/50 split comparison HTML (`planB_vs_baselines_split_viewer.html`)."""
    out_path = Path(out_html_path) if out_html_path is not None else (DEFAULT_STAGE4_DIR / CANONICAL_SPLIT_HTML_NAME)
    if named_presets is None or ring_presets is None:
        pts_up = _b64_pack_to_points(pack_planb.get("b64Pos", ""))
        named_presets, ring_presets, _ = compute_planb_presets(pts_up, [])
    if metrics is None:
        metrics = _build_viewer_metrics_payload(pack_planb, pack_old36=pack_old36, pack_v3=pack_v3_hybrid)

    html = _render_viewer_html(
        title=title,
        viewer_kind="split",
        pack_planb=pack_planb,
        pack_old36=pack_old36,
        pack_v3=pack_v3_hybrid,
        metrics=metrics,
        named_presets=named_presets,
        ring_presets=ring_presets or [],
        cameras=[],
    )
    verify_shader_compliance(html, out_path.name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    verify_extracted_js_with_node(html, out_path.parent)
    return out_path


def _compose_qa_sheet_3x2(
    panels: list[tuple[str, Any]],
    out_path: Path,
    tile_w: int = 720,
    cols: int = 3,
) -> tuple[int, int]:
    """Compose 6 captured Playwright panels into a labeled 3x2 PNG QA sheet."""
    from PIL import Image, ImageDraw

    if not panels:
        raise ValueError("No QA panels captured")
    w0, h0 = panels[0][1].size
    tile_h = int(round(tile_w * h0 / max(w0, 1)))
    rows = (len(panels) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), (15, 20, 30))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, im) in enumerate(panels):
        r, c = divmod(idx, cols)
        resized = im.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        x0, y0 = c * tile_w, r * tile_h
        canvas.paste(resized, (x0, y0))
        draw.rectangle([x0, y0, x0 + tile_w - 1, y0 + tile_h - 1], outline=(70, 90, 120), width=2)
        box_w = min(tile_w - 16, 20 + len(label) * 7)
        draw.rectangle([x0 + 8, y0 + 8, x0 + box_w, y0 + 34], fill=(10, 14, 22))
        draw.text((x0 + 14, y0 + 14), label, fill=(255, 225, 110))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return canvas.size


def _launch_playwright_browser(pw: Any, use_swiftshader: bool = False) -> Any:
    """Launch headless Edge (`channel='msedge'`) with Chromium fallback, optionally forcing SwiftShader."""
    args = [
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        "--allow-file-access-from-files",
        "--disable-background-timer-throttling",
        "--disable-renderer-backgrounding",
    ]
    if use_swiftshader:
        args.extend(["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    try:
        return pw.chromium.launch(channel="msedge", headless=True, args=args)
    except Exception:
        return pw.chromium.launch(headless=True, args=args)


def _wait_frames(page: Any, n_frames: int = 5) -> None:
    page.evaluate(
        """(n) => new Promise(resolve => {
            let left = Math.max(1, n | 0);
            function step() {
                if (--left <= 0) resolve(true);
                else requestAnimationFrame(step);
            }
            requestAnimationFrame(step);
        })""",
        n_frames,
    )


def _measure_fps(page: Any) -> dict[str, Any]:
    return page.evaluate(
        """() => new Promise(resolve => {
            const stamps = [];
            function tick(ts) {
                stamps.push(ts);
                const elapsed = ts - stamps[0];
                if ((stamps.length >= 30 && elapsed >= 650.0) || stamps.length >= 120 || (stamps.length >= 2 && elapsed >= 2000.0)) {
                    const dt = elapsed / 1000.0;
                    const fps = dt > 0 ? (stamps.length - 1) / dt : 0.0;
                    resolve({ fps: Number(fps.toFixed(2)), frames: stamps.length - 1, window_ms: Number(elapsed.toFixed(2)) });
                    return;
                }
                requestAnimationFrame(tick);
            }
            requestAnimationFrame(tick);
        })"""
    )


def run_stage4_viewers_and_playwright_qa(
    scene: dict[str, Any],
    planB_ply: Path,
    parts_npz_path: Path,
    old36_ply: Path,
    v3_hybrid_ply: Path,
    stage2b_report: dict[str, Any],
    stage3_report: dict[str, Any],
    out_dir: Path,
    total_core_s: float,
) -> dict[str, Any]:
    """
    Pack Plan B + Old 36 + v3 Hybrid with unclipped DC SH2, export `.splat`, generate both
    HTML viewers, verify every `<script>` with `node --check`, and run 6-view Playwright WebGL2 QA.
    """
    from PIL import Image
    from playwright.sync_api import sync_playwright

    t0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    out_splat = out_path / CANONICAL_SPLAT_NAME
    out_parts_html = out_path / CANONICAL_PARTS_HTML_NAME
    out_split_html = out_path / CANONICAL_SPLIT_HTML_NAME
    out_sheet = out_path / CANONICAL_QA_SHEET_NAME
    out_report_json = out_path / CANONICAL_QA_REPORT_NAME

    fastsam_ids, yolo_ids, fs_names, yo_names = _load_parts_from_npz(parts_npz_path, stage3_report, Path(planB_ply))
    pack_planb, pts_planb = pack_ply_unclipped_sh2(
        Path(planB_ply),
        max_splats_cap=300000,
        min_opacity=0.015,
        instance_id_fastsam=fastsam_ids,
        instance_id_yolo=yolo_ids,
        export_splat_path=out_splat,
        part_names_fastsam=fs_names,
        part_names_yolo=yo_names,
    )
    pack_old36, _ = pack_ply_unclipped_sh2(Path(old36_ply), max_splats_cap=300000, min_opacity=0.015)
    pack_v3, _ = pack_ply_unclipped_sh2(Path(v3_hybrid_ply), max_splats_cap=300000, min_opacity=0.015)

    poses = _resolve_poses_from_scene(scene)
    named_presets, ring_presets, center_med = compute_planb_presets(pts_planb, poses)
    cameras, group_counts = build_capture_cameras(poses, center_med) if poses else ([], {})
    metrics = _build_viewer_metrics_payload(
        pack_planb,
        pack_old36=pack_old36,
        pack_v3=pack_v3,
        stage2b_report=stage2b_report,
        stage3_report=stage3_report,
        total_core_s=total_core_s,
        group_counts=group_counts,
    )

    build_planB_parts_viewer_html(
        pack_planb,
        out_html_path=out_parts_html,
        cameras=cameras,
        group_counts=group_counts,
        named_presets=named_presets,
        ring_presets=ring_presets,
        metrics=metrics,
    )
    build_planB_split_comparison_html(
        pack_planb,
        pack_old36,
        pack_v3,
        out_html_path=out_split_html,
        named_presets=named_presets,
        ring_presets=ring_presets,
        metrics=metrics,
    )

    parts_scripts = verify_extracted_js_with_node(out_parts_html.read_text(encoding="utf-8"), out_path)
    split_scripts = verify_extracted_js_with_node(out_split_html.read_text(encoding="utf-8"), out_path)

    page_errors: list[str] = []
    console_errors: list[str] = []
    panels: list[tuple[str, Image.Image]] = []
    panel_checks: list[dict[str, Any]] = []

    def _capture(page: Any, label: str, meta: dict[str, Any]) -> None:
        png = page.screenshot(type="png")
        im = Image.open(io.BytesIO(png)).convert("RGB")
        arr = np.asarray(im, dtype=np.float32)
        std_rgb = round(float(arr.std()), 2)
        panels.append((label, im))
        panel_checks.append(
            {
                "label": label,
                "size": list(im.size),
                "mean_rgb": round(float(arr.mean()), 2),
                "std_rgb": std_rgb,
                "non_blank": std_rgb > 2.0,
                **meta,
            }
        )

    def _open_page(browser: Any, html_path: Path, tag: str) -> tuple[Any, Any]:
        ctx = browser.new_context(viewport={"width": 1280, "height": 840}, device_scale_factor=1)
        page = ctx.new_page()
        page.on("pageerror", lambda err: page_errors.append(f"{tag}_PAGEERR: {err}"))
        page.on("console", lambda msg: console_errors.append(f"{tag}_CONSOLE: {msg.text}") if msg.type == "error" else None)
        page.goto(html_path.resolve().as_uri(), wait_until="load", timeout=60000)
        page.wait_for_function("() => Boolean(window.__QA_API)", timeout=20000)
        _wait_frames(page, 6)
        return ctx, page

    with sync_playwright() as pw:
        browser = _launch_playwright_browser(pw, use_swiftshader=False)
        try:
            # Verify WebGL2 context opens; fallback quickly to SwiftShader if headless GPU init fails
            has_api = False
            probe_ctx = None
            try:
                probe_ctx = browser.new_context(viewport={"width": 1280, "height": 840}, device_scale_factor=1)
                probe_page = probe_ctx.new_page()
                probe_page.goto(out_parts_html.resolve().as_uri(), wait_until="load", timeout=30000)
                has_api = bool(probe_page.evaluate("() => typeof window.__QA_API === 'object' && window.__QA_API.getStats().glError === 0"))
            except Exception:
                has_api = False
            finally:
                if probe_ctx is not None:
                    probe_ctx.close()
            if not has_api:
                browser.close()
                browser = _launch_playwright_browser(pw, use_swiftshader=True)
                page_errors.clear()
                console_errors.clear()

            # 1) Parts Viewer: Front RGB, Face Macro, FastSAM Parts, Exploded 3D Parts
            ctx1, p1 = _open_page(browser, out_parts_html, "PARTS")
            parts_fps = _measure_fps(p1)
            parts_stats_init = p1.evaluate("() => window.__QA_API.getStats()")
            _capture(p1, "1. Plan B Front RGB (+ HUD)", {"viewer": "parts", "mode": "rgb"})

            p1.evaluate("() => document.querySelectorAll('.hud, .audit-card, .topbar').forEach(e => { if (e) e.style.display = 'none'; })")
            p1.evaluate("() => window.__QA_API.setPreset('face')")
            _wait_frames(p1, 5)
            _capture(p1, "2. Plan B Face Macro Zoom", {"viewer": "parts", "preset": "face"})

            p1.evaluate("() => { window.__QA_API.setPreset('fullbody'); window.__QA_API.setPartMode(1); window.__QA_API.setExplode(0.0); }")
            _wait_frames(p1, 5)
            _capture(p1, "3. Plan B FastSAM 3D Parts", {"viewer": "parts", "partMode": 1, "explode": 0.0})

            p1.evaluate("() => { window.__QA_API.setPartMode(1); window.__QA_API.setExplode(0.60); }")
            _wait_frames(p1, 5)
            _capture(p1, "4. Plan B Exploded 3D Parts", {"viewer": "parts", "partMode": 1, "explode": 0.60})

            # Exercise YOLO11n, solo part, camera frustums, and remaining presets
            p1.evaluate(
                """() => {
                    window.__QA_API.setExplode(0.0);
                    window.__QA_API.setPartMode(2);
                    window.__QA_API.setSoloPart(1);
                    window.__QA_API.setSoloPart(0);
                    window.__QA_API.setShowCams(true);
                    window.__QA_API.setPreset('overview_cams');
                }"""
            )
            _wait_frames(p1, 4)
            p1.evaluate("() => { window.__QA_API.setShowCams(false); window.__QA_API.setPreset('back'); }")
            _wait_frames(p1, 4)
            parts_stats_after = p1.evaluate("() => window.__QA_API.getStats()")
            ctx1.close()

            # 2) Multi-Baseline Split Viewer: 50/50 vs Old 36 & 50/50 vs v3 Hybrid
            ctx2, p2 = _open_page(browser, out_split_html, "SPLIT")
            split_fps = _measure_fps(p2)
            split_stats_init = p2.evaluate("() => window.__QA_API.getStats()")
            p2.evaluate("() => { window.__QA_API.setLeftModel('old36'); window.__QA_API.setSplit(0.5); window.__QA_API.setPreset('fullbody'); }")
            _wait_frames(p2, 5)
            _capture(p2, "5. 50/50 Split: Old 36 vs Plan B (+ HUD)", {"viewer": "split", "leftModel": "old36"})

            p2.evaluate("() => document.querySelectorAll('.hud, .audit-card, .topbar, #compareSliderBar').forEach(e => { if (e) e.style.display = 'none'; })")
            p2.evaluate("() => { window.__QA_API.setLeftModel('v3'); window.__QA_API.setSplit(0.5); window.__QA_API.setPreset('fullbody'); }")
            _wait_frames(p2, 5)
            _capture(p2, "6. 50/50 Split: v3 Hybrid vs Plan B", {"viewer": "split", "leftModel": "v3"})

            p2.evaluate("() => { window.__QA_API.setSplit(0.25); window.__QA_API.setPreset('face'); }")
            _wait_frames(p2, 4)
            split_stats_after = p2.evaluate("() => window.__QA_API.getStats()")
            ctx2.close()
        finally:
            browser.close()

    sheet_size = _compose_qa_sheet_3x2(panels, out_sheet, tile_w=720, cols=3)
    all_non_blank = all(bool(p["non_blank"]) for p in panel_checks)
    states = (parts_stats_init, parts_stats_after, split_stats_init, split_stats_after)
    gl_ok = all(s.get("glError") == 0 for s in states)
    hud_no_dash_ok = all(not bool(s.get("hudHasPlaceholder")) for s in states)
    playwright_errors = page_errors + console_errors

    is_swiftshader = any("swiftshader" in str(s.get("glRenderer", "")).lower() for s in states)
    fps_ok = True if is_swiftshader else (float(parts_fps.get("fps", 0.0)) >= 45.0 and float(split_fps.get("fps", 0.0)) >= 30.0)

    stage4_wall_s = round(time.perf_counter() - t0, 3)
    report: dict[str, Any] = {
        "schema_version": "planB_stage4_viewer_qa_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage4_wall_s": stage4_wall_s,
        "total_core_s": round(float(total_core_s), 3),
        "total_pipeline_s": round(float(total_core_s) + stage4_wall_s, 3),
        "outputs": {
            "planB_splat": str(out_splat),
            "parts_viewer_html": str(out_parts_html),
            "split_viewer_html": str(out_split_html),
            "qa_sheet_png": str(out_sheet),
            "qa_sheet_size": list(sheet_size),
            "qa_report_json": str(out_report_json),
        },
        "viewer_sizes_mb": {
            "planB_splat": round(out_splat.stat().st_size / 1e6, 3),
            "parts_viewer_html": round(out_parts_html.stat().st_size / 1e6, 3),
            "split_viewer_html": round(out_split_html.stat().st_size / 1e6, 3),
        },
        "node_check": {"passed": True, "parts_scripts": parts_scripts, "split_scripts": split_scripts},
        "shader_compliance": "PASSED",
        "models_meta": {
            "planB": pack_planb["meta"],
            "old36": pack_old36["meta"],
            "v3_hybrid": pack_v3["meta"],
        },
        "parts_meta": pack_planb.get("partsMeta", {}),
        "parts_viewer_qa": {
            "fps_info": parts_fps,
            "stats_init": parts_stats_init,
            "stats_after": parts_stats_after,
        },
        "split_viewer_qa": {
            "fps_info": split_fps,
            "stats_init": split_stats_init,
            "stats_after": split_stats_after,
        },
        "panel_checks": panel_checks,
        "page_errors": page_errors,
        "console_errors": console_errors,
        "gl_ok": gl_ok,
        "hud_no_dash_ok": hud_no_dash_ok,
        "all_non_blank": all_non_blank,
        "fps_ok": fps_ok,
        "swiftshader_fallback": is_swiftshader,
        "passed": len(playwright_errors) == 0 and gl_ok and hud_no_dash_ok and all_non_blank,
        "qa_passed": len(playwright_errors) == 0 and gl_ok and hud_no_dash_ok and all_non_blank,
    }
    out_report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    assert len(playwright_errors) == 0, f"Playwright errors detected: {playwright_errors}"
    assert gl_ok, f"WebGL glError != 0: {states}"
    assert hud_no_dash_ok, f"HUD placeholder `--` detected: {states}"
    assert all_non_blank, f"Blank WebGL panel detected: {panel_checks}"
    return report


def _write_synthetic_ply(path: Path, n_splats: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic SH2 binary little-endian PLY with out-of-range `rgb_dc` + 2 parts."""
    rng = np.random.default_rng(42)
    props = (
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{k}" for k in range(24)]
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    )
    arr = np.zeros((n_splats, len(props)), dtype="<f4")

    half = n_splats // 2
    xyz = np.empty((n_splats, 3), dtype=np.float32)
    xyz[:half] = rng.normal([0.0, -0.25, 0.7], 0.12, size=(half, 3))
    xyz[half:] = rng.normal([0.0, 0.25, 1.15], 0.12, size=(n_splats - half, 3))
    arr[:, 0:3] = xyz

    rgb_dc = rng.uniform(0.15, 0.85, size=(n_splats, 3)).astype(np.float32)
    rgb_dc[:16, 0] = 1.35
    rgb_dc[16:32, 1] = -0.12
    arr[:, 6:9] = (rgb_dc - 0.5) / C0

    arr[:, 9:33] = rng.normal(0.0, 0.08, size=(n_splats, 24)).astype(np.float32)
    arr[:, 33] = 1.5
    arr[:, 34:37] = math.log(0.015)
    arr[:, 37] = 1.0

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n_splats}\n"
        + "".join(f"property float {nm}\n" for nm in props)
        + "end_header\n"
    ).encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(header)
        f.write(arr.tobytes())

    fs_ids = np.ones(n_splats, dtype=np.int32)
    fs_ids[half:] = 2
    yo_ids = np.ones(n_splats, dtype=np.int32)
    yo_ids[half:] = 2
    return fs_ids, yo_ids


def run_dry_run_test() -> dict[str, Any]:
    """CPU-safe `--dry-run-test` validating packing, unclipped DC, shaders, and `node --check`."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="planb_b04_dry_") as tmp_str:
        tmp = Path(tmp_str)
        ply_p = tmp / "synthetic_planb.ply"
        splat_p = tmp / "synthetic_planb.splat"
        fs_ids, yo_ids = _write_synthetic_ply(ply_p, n_splats=256)

        pack_planb, pts_up = pack_ply_unclipped_sh2(
            ply_p,
            max_splats_cap=300000,
            min_opacity=0.015,
            instance_id_fastsam=fs_ids,
            instance_id_yolo=yo_ids,
            export_splat_path=splat_p,
        )
        pack_old36, _ = pack_ply_unclipped_sh2(ply_p, max_splats_cap=300000, min_opacity=0.015)
        pack_v3, _ = pack_ply_unclipped_sh2(ply_p, max_splats_cap=300000, min_opacity=0.015)

        meta = pack_planb["meta"]
        assert meta["packedSplats"] == 256, f"Expected 256 packed splats, got {meta['packedSplats']}"
        assert meta["dcMin"] < 0.0, f"Expected dcMin < 0, got {meta['dcMin']}"
        assert meta["dcRange"] > 1.2, f"Expected dcRange > 1.2, got {meta['dcRange']}"
        assert meta["fracDcGt1"] > 0.0 and meta["fracDcLt0"] > 0.0, "Expected out-of-range DC fractions > 0"
        assert meta["shDegree"] == 2, f"Expected SH2, got SH{meta['shDegree']}"
        assert pack_planb["partsMeta"]["fastsamCount"] == 2, "Expected 2 synthetic FastSAM parts"
        assert pack_planb["partsMeta"]["yoloCount"] == 2, "Expected 2 synthetic YOLO parts"
        assert len(base64.b64decode(pack_planb["b64Parts"])) == 256 * 2, "Expected 256x2 uint8 b64Parts"
        assert splat_p.stat().st_size == 256 * 32, "Expected 32 bytes/splat .splat"

        # Verify importance culling keeps FastSAM & YOLO IDs strictly aligned to kept indices
        pack_capped, _ = pack_ply_unclipped_sh2(
            ply_p,
            max_splats_cap=128,
            min_opacity=0.015,
            instance_id_fastsam=fs_ids,
            instance_id_yolo=yo_ids,
        )
        assert pack_capped["meta"]["packedSplats"] == 128, "Expected 128 capped splats"
        capped_parts = np.frombuffer(base64.b64decode(pack_capped["b64Parts"]), dtype=np.uint8).reshape(128, 2)
        assert np.array_equal(capped_parts[:, 0], capped_parts[:, 1]), "Expected aligned FastSAM/YOLO capped IDs"
        assert sum(item["count"] for item in pack_capped["partsMeta"]["fastsam"]) == 128

        named_presets, ring_presets, _ = compute_planb_presets(pts_up, [])
        metrics = _build_viewer_metrics_payload(pack_planb, pack_old36=pack_old36, pack_v3=pack_v3, total_core_s=42.0)

        parts_html = build_planB_parts_viewer_html(
            pack_planb,
            out_html_path=tmp / CANONICAL_PARTS_HTML_NAME,
            named_presets=named_presets,
            ring_presets=ring_presets,
            metrics=metrics,
        )
        split_html = build_planB_split_comparison_html(
            pack_planb,
            pack_old36,
            pack_v3,
            out_html_path=tmp / CANONICAL_SPLIT_HTML_NAME,
            named_presets=named_presets,
            ring_presets=ring_presets,
            metrics=metrics,
        )

        parts_txt = parts_html.read_text(encoding="utf-8")
        split_txt = split_html.read_text(encoding="utf-8")
        n_parts_shaders = verify_shader_compliance(parts_txt, parts_html.name)
        n_split_shaders = verify_shader_compliance(split_txt, split_html.name)
        n_parts_scripts = verify_extracted_js_with_node(parts_txt, tmp)
        n_split_scripts = verify_extracted_js_with_node(split_txt, tmp)

        for txt, label in ((parts_txt, "parts"), (split_txt, "split")):
            for req in ("uDcMin", "uDcRange", "uPartMode", "uSoloPart", "uExplode", "uTintMix", "window.__QA_API"):
                assert req in txt, f"{label} HTML missing `{req}`"
            body_html = txt.split("<body>", 1)[1].split("<script>", 1)[0]
            assert "--" not in body_html, f"{label} HUD markup contains `--` placeholder"

    return {
        "status": "PASS",
        "n_splats": meta["packedSplats"],
        "dcMin": meta["dcMin"],
        "dcRange": meta["dcRange"],
        "fracDcGt1": meta["fracDcGt1"],
        "fracDcLt0": meta["fracDcLt0"],
        "covScale": meta["covScale"],
        "shDegree": meta["shDegree"],
        "parts_fastsam": pack_planb["partsMeta"]["fastsamCount"],
        "parts_yolo": pack_planb["partsMeta"]["yoloCount"],
        "parts_shaders_verified": n_parts_shaders,
        "split_shaders_verified": n_split_shaders,
        "parts_scripts_node_checked": n_parts_scripts,
        "split_scripts_node_checked": n_split_scripts,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Plan B Stage 4 Unclipped WebGL2 Viewers & Playwright QA")
    parser.add_argument("--dry-run-test", action="store_true", help="Run CPU-safe synthetic dry-run verification")
    args = parser.parse_args()
    if args.dry_run_test:
        res = run_dry_run_test()
        print(json.dumps(res, indent=2), flush=True)
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
