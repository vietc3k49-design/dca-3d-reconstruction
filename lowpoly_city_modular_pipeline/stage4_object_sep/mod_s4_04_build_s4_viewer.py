#!/usr/bin/env python3
"""mod_s4_04_build_s4_viewer.py

Offline WebGL 2.0 (`#version 300 es`) Stage 4 `3D-First` Object-Filter &
Exploded-View 3D Gaussian Splatting Viewer builder.

Reads Stage 4 segmented artifacts:
  - `city_segmented_splats.npz`
  - `objects_manifest.json`
  - `stage4_audit_report.json`
  - optional `stage4_pipeline_timing.json`

Generates a 100% self-contained single-file offline HTML viewer:
  - `lowpoly_city_stage4_objects_viewer.html` (zero external CDN URLs).

Strict WebGL 2.0 `#version 300 es` compliance:
  - Both `precision highp float;` and `precision highp int;` in every shader.
  - ZERO `bitfieldExtract`.
  - Adaptive FP16 covariance packing (`cov_scale = min(1048576.0, max(1.0, 32000.0 / max_abs_cov))`)
    uploaded into `RGBA16F` (`HALF_FLOAT`) textures and divided by `u_cov_scale` in vertex shader.
  - World-space SH1 + SH2 evaluation via `u_align_inv` (`R_align.T` column-major) in vertex shader.
  - Per-splat `RGBA8` Object ID texture (`u_obj_id_tex`) + `1024x1` `RGBA32F` object state
    texture (`u_obj_state_tex`, updated via `texSubImage2D`) + `1024x1` `RGBA8` palette texture
    (`u_obj_color_tex`).
  - Automated shader/HTML invariant verification + `node --check` on extracted `<script>`.
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import base64
import colorsys
import html as html_lib
import json
import math
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

STAGE4_DIR = Path(__file__).resolve().parent
DEFAULT_SEGMENTED_NPZ = STAGE4_DIR / "city_segmented_splats.npz"
DEFAULT_MANIFEST_JSON = STAGE4_DIR / "objects_manifest.json"
DEFAULT_AUDIT_JSON = STAGE4_DIR / "stage4_audit_report.json"
DEFAULT_TIMING_JSON = STAGE4_DIR / "stage4_pipeline_timing.json"
DEFAULT_OUT_HTML = STAGE4_DIR / "lowpoly_city_stage4_objects_viewer.html"

C0 = 0.28209479177387814
MAX_OBJECTS = 1024

ELEV_NAME_TO_CODE: dict[str, int] = {
    "support": 0,
    "base": 0,
    "ground": 0,
    "grounded": 1,
    "elevated": 2,
    "air": 2,
    "floating": 2,
}
ELEV_CODE_TO_NAME: dict[int, str] = {
    0: "support",
    1: "grounded",
    2: "elevated",
}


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


def _load_json_if_exists(path: Path | None) -> Any:
    if path is None or not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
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


def _normalize_tier_name(raw_tier: Any, obj_id: int) -> str:
    if obj_id == 0:
        return "support"
    if isinstance(raw_tier, (int, float)) and not isinstance(raw_tier, bool):
        return ELEV_CODE_TO_NAME.get(int(round(raw_tier)), "grounded")
    if isinstance(raw_tier, str):
        key = raw_tier.strip().lower()
        if key in ELEV_NAME_TO_CODE:
            return ELEV_CODE_TO_NAME[ELEV_NAME_TO_CODE[key]]
        if "elev" in key:
            return "elevated"
        if "supp" in key or "base" in key:
            return "support"
    return "grounded"


def deterministic_object_color_rgb(obj_id: int) -> tuple[int, int, int]:
    """Generate deterministic distinct RGB uint8 color (`obj_0` slate gray, `obj_1..` golden-angle HSV)."""
    if obj_id == 0:
        return (112, 128, 144)
    golden_conjugate = 0.6180339887498949
    hue = ((obj_id - 1) * golden_conjugate) % 1.0
    sat = 0.78 + 0.16 * float((obj_id % 3) / 2.0)
    val = 0.94 - 0.12 * float(obj_id % 2)
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return (
        int(max(0, min(255, round(r * 255.0)))),
        int(max(0, min(255, round(g * 255.0)))),
        int(max(0, min(255, round(b * 255.0)))),
    )


def _extract_manifest_objects(manifest_raw: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if isinstance(manifest_raw, list):
        return {}, [x for x in manifest_raw if isinstance(x, dict)]
    if isinstance(manifest_raw, dict):
        objs = manifest_raw.get("objects")
        if not isinstance(objs, list):
            objs = manifest_raw.get("object_list")
        if not isinstance(objs, list):
            objs = manifest_raw.get("items")
        obj_list = [x for x in objs if isinstance(x, dict)] if isinstance(objs, list) else []
        return manifest_raw, obj_list
    return {}, []


def pack_stage4_npz(
    npz_path: Path,
    manifest_raw: Any,
    max_splats_cap: int = 300_000,
    want_sh_deg: int = 2,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Load `city_segmented_splats.npz`, align to `+Y`-up, and Base64-pack GPU buffers.

    Returns `(pack, objects_meta, pos_view_pts, obj_ids_packed)`.
    """
    if not npz_path.is_file():
        raise FileNotFoundError(f"Segmented NPZ not found: {npz_path}")

    with np.load(str(npz_path)) as d:
        keys = set(d.files)
        xyz_raw = np.asarray(d["xyz"], dtype=np.float64)
        scales_raw = np.asarray(d["scales"], dtype=np.float64)
        quats_raw = np.asarray(d["quats_wxyz"], dtype=np.float64)
        op_logit_raw = np.asarray(d["opacity_logit"], dtype=np.float32).reshape(-1)
        f_dc_raw = np.asarray(d["f_dc"], dtype=np.float32) if "f_dc" in keys else None
        f_rest_raw = np.asarray(d["f_rest"], dtype=np.float32) if "f_rest" in keys else None
        obj_ids_raw = np.asarray(d["object_ids"], dtype=np.int32).reshape(-1)

        R_align = np.asarray(d["R_align"], dtype=np.float64) if "R_align" in keys else np.eye(3, dtype=np.float64)
        if R_align.shape != (3, 3) or not np.all(np.isfinite(R_align)):
            R_align = np.eye(3, dtype=np.float64)

        if "scene_center_world" in keys:
            center_world = np.asarray(d["scene_center_world"], dtype=np.float64).reshape(3)
        elif "scene_center" in keys:
            center_world = np.asarray(d["scene_center"], dtype=np.float64).reshape(3)
        else:
            p05 = np.percentile(xyz_raw, 5.0, axis=0)
            p95 = np.percentile(xyz_raw, 95.0, axis=0)
            center_world = 0.5 * (p05 + p95)

        if "norm_scale" in keys:
            norm_scale = float(np.asarray(d["norm_scale"], dtype=np.float64).reshape(()))
            if not math.isfinite(norm_scale) or norm_scale <= 1e-12:
                norm_scale = 1.0
        else:
            dists = np.linalg.norm(xyz_raw - center_world[None, :], axis=1)
            scene_rad = float(np.percentile(dists, 95.0)) if len(dists) else 5.0
            norm_scale = 5.0 / max(scene_rad, 1e-6)

        npz_elev_tiers = np.asarray(d["elevation_tiers"]).reshape(-1) if "elevation_tiers" in keys else None

    n_raw = int(len(xyz_raw))
    if n_raw == 0:
        raise ValueError(f"Empty segmented NPZ: {npz_path}")

    opacity_all = 1.0 / (1.0 + np.exp(-np.clip(op_logit_raw, -20.0, 20.0)))
    finite_mask = (
        np.all(np.isfinite(xyz_raw), axis=1)
        & np.all(np.isfinite(scales_raw), axis=1)
        & np.all(np.isfinite(quats_raw), axis=1)
        & np.isfinite(opacity_all)
    )
    if not np.any(finite_mask):
        raise ValueError(f"No finite splats in {npz_path}")

    xyz_f = xyz_raw[finite_mask]
    scales_f = np.maximum(scales_raw[finite_mask], 1e-8)
    quats_f = quats_raw[finite_mask]
    opacity_f = opacity_all[finite_mask].astype(np.float32)
    obj_ids_f = np.clip(obj_ids_raw[finite_mask], 0, MAX_OBJECTS - 1).astype(np.int32)
    f_dc_f = f_dc_raw[finite_mask] if f_dc_raw is not None else None
    f_rest_f = f_rest_raw[finite_mask] if f_rest_raw is not None else None
    npz_elev_f = npz_elev_tiers[finite_mask] if npz_elev_tiers is not None else None

    raw_active = int(len(xyz_f))
    if raw_active > max_splats_cap:
        area_proxy = (
            scales_f[:, 0] * scales_f[:, 1]
            + scales_f[:, 1] * scales_f[:, 2]
            + scales_f[:, 2] * scales_f[:, 0]
        )
        importance = opacity_f.astype(np.float64) * np.power(np.maximum(area_proxy, 1e-18), 0.35)
        order = np.argsort(-importance)[:max_splats_cap]
        xyz_f = xyz_f[order]
        scales_f = scales_f[order]
        quats_f = quats_f[order]
        opacity_f = opacity_f[order]
        obj_ids_f = obj_ids_f[order]
        if f_dc_f is not None:
            f_dc_f = f_dc_f[order]
        if f_rest_f is not None:
            f_rest_f = f_rest_f[order]
        if npz_elev_f is not None:
            npz_elev_f = npz_elev_f[order]

    n_packed = int(len(xyz_f))

    # Align positions and 3D covariances to +Y-up viewer frame
    pos_view = ((xyz_f - center_world[None, :]) @ R_align.T * float(norm_scale)).astype(np.float32)
    R_splat = quat_wxyz_to_rotmat(quats_f)
    s2 = np.square(scales_f)
    R_scaled = R_splat * s2[:, None, :]
    Sigma_world = np.einsum("nij,nkj->nik", R_scaled, R_splat)
    tmp_cov = np.einsum("ij,njk->nik", R_align, Sigma_world)
    Sigma_view = np.einsum("nij,kj->nik", tmp_cov, R_align) * (float(norm_scale) ** 2)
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

    if f_dc_f is not None and f_dc_f.shape == (n_packed, 3):
        rgb_dc = np.clip(0.5 + C0 * f_dc_f, 0.0, 1.0)
    else:
        rgb_dc = np.full((n_packed, 3), 0.75, dtype=np.float32)

    rgba_u8 = np.empty((n_packed, 4), dtype=np.uint8)
    rgba_u8[:, :3] = np.clip(np.rint(rgb_dc * 255.0), 0, 255).astype(np.uint8)
    rgba_u8[:, 3] = np.clip(np.rint(opacity_f * 255.0), 0, 255).astype(np.uint8)

    # SH1 + SH2 packing: f_rest is channel-major (N, 24) -> (N, 3, 8)
    sh_deg = 0
    sh1_scale = 0.0
    sh2_scale = 0.0
    b64_sh1 = ""
    b64_sh2 = ""
    if f_rest_f is not None and f_rest_f.ndim == 2 and f_rest_f.shape[1] >= 9 and want_sh_deg >= 1:
        n_coeffs = f_rest_f.shape[1] // 3
        f_rest_3c = f_rest_f[:, : 3 * n_coeffs].reshape(n_packed, 3, n_coeffs)
        sh1 = np.transpose(f_rest_3c[:, :, 0:3], (0, 2, 1)).reshape(n_packed, 9).astype(np.float32)
        sh1_scale = float(np.percentile(np.abs(sh1), 99.95)) if len(sh1) else 0.0
        if sh1_scale > 1e-6:
            sh1_i8 = np.clip(np.rint(sh1 / sh1_scale * 127.0), -127, 127).astype(np.int8)
            b64_sh1 = base64.b64encode(sh1_i8.tobytes()).decode("ascii")
            sh_deg = 1

            if want_sh_deg >= 2 and n_coeffs >= 8:
                sh2 = np.transpose(f_rest_3c[:, :, 3:8], (0, 2, 1)).reshape(n_packed, 15).astype(np.float32)
                sh2_scale = float(np.percentile(np.abs(sh2), 99.95)) if len(sh2) else 0.0
                if sh2_scale > 1e-6:
                    sh2_i8 = np.clip(np.rint(sh2 / sh2_scale * 127.0), -127, 127).astype(np.int8)
                    b64_sh2 = base64.b64encode(sh2_i8.tobytes()).decode("ascii")
                    sh_deg = 2

    # Build per-object metadata + explosion vectors in +Y-up viewer space
    _, manifest_objs = _extract_manifest_objects(manifest_raw)
    manifest_by_id: dict[int, dict[str, Any]] = {}
    for entry in manifest_objs:
        oid = _to_int(_pick_first_scalar([entry], ("object_id", "obj_id", "id")))
        if oid is not None and 0 <= oid < MAX_OBJECTS:
            manifest_by_id[oid] = entry

    unique_ids = sorted(set(int(x) for x in np.unique(obj_ids_f).tolist()) | set(manifest_by_id.keys()))
    pos_view64 = pos_view.astype(np.float64)
    p02_all = np.percentile(pos_view64, 2.0, axis=0)
    p98_all = np.percentile(pos_view64, 98.0, axis=0)
    D_xz_view = max(float(p98_all[0] - p02_all[0]), float(p98_all[2] - p02_all[2]), 1e-3)
    xz_center = np.array(
        [0.5 * (p02_all[0] + p98_all[0]), 0.5 * (p02_all[2] + p98_all[2])],
        dtype=np.float64,
    )

    tier_by_id: dict[int, str] = {}
    objects_meta: list[dict[str, Any]] = []

    for oid in unique_ids:
        mask = obj_ids_f == oid
        packed_count = int(np.sum(mask))
        entry = manifest_by_id.get(oid, {})

        manifest_count = _to_int(_pick_first_scalar([entry], ("splat_count", "n_splats", "num_splats", "count")))
        splat_count = manifest_count if (manifest_count is not None and manifest_count > 0) else packed_count
        if packed_count == 0 and splat_count == 0:
            continue

        raw_tier = _pick_first_scalar([entry], ("elevation_tier", "tier", "elevation_class", "elevation"))
        if raw_tier is None and npz_elev_f is not None and packed_count > 0:
            raw_tier = npz_elev_f[mask][0]
        tier = _normalize_tier_name(raw_tier, oid)
        tier_by_id[oid] = tier

        # Determine viewer-space centroid
        c_view: np.ndarray | None = None
        if isinstance(entry.get("centroid_view"), (list, tuple)) and len(entry["centroid_view"]) == 3:
            c_view = np.asarray(entry["centroid_view"], dtype=np.float64)
        else:
            cw_raw = entry.get("centroid_world") or entry.get("centroid") or entry.get("center_world")
            if isinstance(cw_raw, (list, tuple)) and len(cw_raw) == 3:
                cw = np.asarray(cw_raw, dtype=np.float64)
                if np.all(np.isfinite(cw)):
                    c_view = (cw - center_world) @ R_align.T * float(norm_scale)
        if c_view is None or not np.all(np.isfinite(c_view)):
            c_view = np.median(pos_view64[mask], axis=0) if packed_count > 0 else np.zeros(3, dtype=np.float64)

        if oid == 0 or tier == "support":
            explode_vec = [0.0, 0.0, 0.0]
        else:
            rx = float(c_view[0] - xz_center[0])
            rz = float(c_view[2] - xz_center[1])
            r_xz = math.hypot(rx, rz)
            if r_xz > 1e-4 * D_xz_view:
                ux, uz = rx / r_xz, rz / r_xz
            else:
                ang = float(oid) * 2.399963229728653
                ux, uz = math.cos(ang), math.sin(ang)
            r_mag = (0.12 + 0.14 * min(1.0, r_xz / (0.5 * D_xz_view))) * D_xz_view
            y_mag = (0.22 if tier == "elevated" else 0.11) * D_xz_view
            explode_vec = [
                round(ux * r_mag, 5),
                round(y_mag, 5),
                round(uz * r_mag, 5),
            ]

        r_col, g_col, b_col = deterministic_object_color_rgb(oid)
        raw_name = _pick_first_scalar([entry], ("name", "label", "tag"))
        label = str(raw_name).strip() if raw_name else ("Base Support" if oid == 0 else f"Object #{oid}")

        objects_meta.append(
            {
                "id": int(oid),
                "label": label,
                "tier": tier,
                "elevCode": int(ELEV_NAME_TO_CODE.get(tier, 1)),
                "splatCount": int(splat_count),
                "packedCount": int(packed_count),
                "colorRgb": [r_col, g_col, b_col],
                "centroidView": [round(float(v), 4) for v in c_view],
                "explodeVec": explode_vec,
            }
        )

    # Pack per-splat RGBA8 Object ID texture: (obj_id & 255, (obj_id >> 8) & 255, elevation_code, 255)
    elev_codes = np.array([ELEV_NAME_TO_CODE.get(tier_by_id.get(int(oid), "grounded"), 1) for oid in obj_ids_f], dtype=np.uint8)
    obj_id_rgba = np.empty((n_packed, 4), dtype=np.uint8)
    obj_id_rgba[:, 0] = (obj_ids_f & 255).astype(np.uint8)
    obj_id_rgba[:, 1] = ((obj_ids_f >> 8) & 255).astype(np.uint8)
    obj_id_rgba[:, 2] = elev_codes
    obj_id_rgba[:, 3] = 255

    align_inv_col_major = np.ascontiguousarray(R_align.T.flatten(order="F"), dtype=np.float32)
    op_med = float(np.median(opacity_f)) if len(opacity_f) else 0.0
    rg_world = np.cbrt(np.maximum(scales_f[:, 0] * scales_f[:, 1] * scales_f[:, 2], 1e-36))
    rg_p50_mm = float(np.median(rg_world) * 1000.0) if len(rg_world) else 0.0

    pack = {
        "meta": {
            "npzName": npz_path.name,
            "rawSplats": n_raw,
            "packedSplats": n_packed,
            "opMed": round(op_med, 4),
            "rgP50Mm": round(rg_p50_mm, 3),
            "covScale": round(cov_scale, 4),
            "shDegree": sh_deg,
            "sh1Scale": round(sh1_scale, 6),
            "sh2Scale": round(sh2_scale, 6),
            "alignInvColMajor": [round(float(v), 7) for v in align_inv_col_major.tolist()],
            "dXzView": round(D_xz_view, 4),
        },
        "b64Pos": base64.b64encode(np.ascontiguousarray(pos_view, dtype="<f4").tobytes()).decode("ascii"),
        "b64Cov": base64.b64encode(np.ascontiguousarray(c6_fp16).tobytes()).decode("ascii"),
        "b64Rgba": base64.b64encode(np.ascontiguousarray(rgba_u8).tobytes()).decode("ascii"),
        "b64ObjId": base64.b64encode(np.ascontiguousarray(obj_id_rgba).tobytes()).decode("ascii"),
        "b64Sh1": b64_sh1,
        "b64Sh2": b64_sh2,
    }
    return pack, objects_meta, pos_view, obj_ids_f


def compute_stage4_presets(
    pos_view: np.ndarray,
    obj_ids: np.ndarray,
    d_xz_view: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute calibrated `+Y`-up viewer bounds and the 4 Stage 4 camera presets."""
    if len(pos_view) > 0:
        pts64 = np.asarray(pos_view, dtype=np.float64)
        lo = np.percentile(pts64, 2.0, axis=0)
        hi = np.percentile(pts64, 98.0, axis=0)
        full_center = 0.5 * (lo + hi)
        radius = float(max(np.linalg.norm(hi - lo) * 0.5, 1.0))

        fg_mask = obj_ids > 0
        fg_pts = pts64[fg_mask] if np.any(fg_mask) else pts64
        fg_lo = np.percentile(fg_pts, 2.0, axis=0)
        fg_hi = np.percentile(fg_pts, 98.0, axis=0)
        fg_center = 0.5 * (fg_lo + fg_hi)
        fg_radius = float(max(np.linalg.norm(fg_hi - fg_lo) * 0.5, 0.45 * radius))
    else:
        full_center = np.zeros(3, dtype=np.float64)
        fg_center = np.zeros(3, dtype=np.float64)
        radius = 5.0
        fg_radius = 3.0

    presets = {
        "isometric": {
            "label": "Isometric",
            "target": [round(float(v), 4) for v in full_center],
            "azim": 0.74,
            "elev": 0.54,
            "dist": round(radius * 1.65, 4),
            "fovY": 42.0,
        },
        "topdown": {
            "label": "Top-Down",
            "target": [round(float(v), 4) for v in full_center],
            "azim": 0.0,
            "elev": 1.50,
            "dist": round(radius * 1.75, 4),
            "fovY": 42.0,
        },
        "closeup": {
            "label": "Street Close-up",
            "target": [round(float(v), 4) for v in fg_center],
            "azim": -0.96,
            "elev": 0.24,
            "dist": round(radius * 0.58, 4),
            "fovY": 36.0,
        },
        "exploded": {
            "label": "Exploded Macro",
            "target": [
                round(float(fg_center[0]), 4),
                round(float(fg_center[1] + 0.10 * d_xz_view), 4),
                round(float(fg_center[2]), 4),
            ],
            "azim": 0.62,
            "elev": 0.44,
            "dist": round(fg_radius * 1.55, 4),
            "fovY": 40.0,
        },
    }
    bounds = {
        "center": [round(float(v), 4) for v in full_center],
        "radius": round(float(radius), 4),
        "dXzView": round(float(d_xz_view), 4),
    }
    return presets, bounds


def extract_stage4_metrics(
    manifest_raw: Any,
    audit_json: Any,
    timing_json: Any,
    objects_meta: list[dict[str, Any]],
    pack_meta: dict[str, Any],
) -> dict[str, Any]:
    """Extract verified Stage 4 metrics with graceful fallbacks and zero `--` / `N/A` placeholders."""
    manifest_dict, _ = _extract_manifest_objects(manifest_raw)
    audit_dict = audit_json if isinstance(audit_json, dict) else {}
    timing_dict = timing_json if isinstance(timing_json, dict) else {}

    manifest_summary = _pick_subdict(manifest_dict, ("summary",))
    manifest_thresh = _pick_subdict(manifest_dict, ("auto_thresholds", "thresholds"))
    manifest_comask = _pick_subdict(manifest_dict, ("comask_telemetry",))

    audit_summary = _pick_subdict(audit_dict, ("summary", "metrics", "stage4_summary", "overall"))
    audit_geom = _pick_subdict(audit_dict, ("geometry_params",))
    audit_comask = _pick_subdict(audit_geom, ("comask_telemetry",)) or _pick_subdict(audit_dict, ("comask_telemetry",))
    ground_sec = _pick_subdict(audit_dict, ("ground_plane", "support_plane", "plane_fit", "base_support"))
    if not ground_sec:
        ground_sec = manifest_thresh or _pick_subdict(manifest_dict, ("ground_plane", "support_plane", "plane_fit"))
    purity_sec = _pick_subdict(
        audit_dict,
        ("multiview_3d_to_2d_purity", "purity", "projection_purity", "mask_purity", "audit"),
    )
    depth_sec = _pick_subdict(audit_dict, ("depth_zbuf_telemetry", "depth_summary", "depth", "stage4_depth"))
    if not depth_sec:
        depth_sec = _pick_subdict(manifest_dict, ("depth_zbuf_telemetry", "depth_summary", "depth"))

    cands = [audit_summary, audit_dict, manifest_summary, manifest_dict, ground_sec, purity_sec, depth_sec]

    total_splats = _to_int(_pick_first_scalar(cands, ("total_splats", "n_splats", "num_splats", "splat_count")))
    if total_splats is None or total_splats <= 0:
        total_splats = int(pack_meta.get("rawSplats") or pack_meta.get("packedSplats") or 0)

    n_objects_total = len(objects_meta)
    n_fg_objects = sum(1 for o in objects_meta if o["id"] > 0)
    has_base = any(o["id"] == 0 for o in objects_meta)

    base_splats_manifest = _to_int(
        _pick_first_scalar(cands, ("base_support_splats", "support_splat_count", "base_splat_count", "support_splats"))
    )
    if base_splats_manifest is None:
        base_splats_manifest = sum(int(o["splatCount"]) for o in objects_meta if o["id"] == 0 or o["tier"] == "support")

    grounded_objs = _to_int(_pick_first_scalar(cands, ("grounded_objects", "n_grounded_objects", "grounded_count")))
    if grounded_objs is None:
        grounded_objs = sum(1 for o in objects_meta if o["id"] > 0 and o["tier"] == "grounded")

    elevated_objs = _to_int(_pick_first_scalar(cands, ("elevated_objects", "n_elevated_objects", "elevated_count")))
    if elevated_objs is None:
        elevated_objs = sum(1 for o in objects_meta if o["id"] > 0 and o["tier"] == "elevated")

    support_objs = _to_int(_pick_first_scalar(cands, ("support_objects", "n_support_objects")))
    if support_objs is None:
        support_objs = sum(1 for o in objects_meta if o["id"] == 0 or o["tier"] == "support")

    plane_tilt_deg = _to_float(
        _pick_first_scalar(
            [audit_dict, ground_sec, manifest_thresh, audit_summary, manifest_dict],
            (
                "support_plane_tilt_deg",
                "manifest_plane_tilt_deg",
                "plane_tilt_deg",
                "tilt_deg",
                "ground_plane_tilt_deg",
                "residual_tilt_deg",
            ),
        )
    )

    comask_splits = _to_int(
        _pick_first_scalar(
            [audit_comask, manifest_comask, audit_summary, audit_dict, manifest_dict],
            (
                "n_clusters_split_by_comask",
                "splits",
                "co_mask_splits",
                "comask_splits",
                "n_splits",
                "split_count",
                "co_mask_split_count",
                "n_comask_splits",
            ),
        )
    )

    purity_val = _to_float(
        _pick_first_scalar(
            [purity_sec, audit_summary, audit_dict, manifest_dict],
            ("purity_mean", "purity_3d_to_2d", "mean_purity", "overall_purity", "purity_pct", "purity"),
        )
    )
    if purity_val is not None and purity_val <= 1.05:
        purity_pct = round(purity_val * 100.0, 2)
    elif purity_val is not None:
        purity_pct = round(purity_val, 2)
    else:
        purity_pct = None

    # Runtime extraction: timing_json -> manifest + depth_zbuf -> audit -> graceful fallback
    runtime_s = _to_float(
        _pick_first_scalar(
            [timing_dict],
            ("total_elapsed_s", "total_s", "pipeline_total_s", "wall_seconds", "elapsed_s", "runtime_s"),
        )
    )
    if runtime_s is None and isinstance(timing_dict.get("stages"), dict):
        stage_vals = [_to_float(v) for v in timing_dict["stages"].values()]
        valid_vals = [v for v in stage_vals if v is not None]
        if valid_vals:
            runtime_s = float(sum(valid_vals))
    if runtime_s is None and isinstance(timing_dict.get("steps"), list):
        step_vals = [
            _to_float(st.get("elapsed_s"))
            for st in timing_dict["steps"]
            if isinstance(st, dict)
        ]
        valid_steps = [v for v in step_vals if v is not None]
        if valid_steps:
            runtime_s = float(sum(valid_steps))
    if runtime_s is None:
        man_t = _to_float(_pick_first_scalar([manifest_dict], ("elapsed_sec", "elapsed_s", "total_s", "runtime_s")))
        dep_t = _to_float(_pick_first_scalar([depth_sec], ("elapsed_s", "elapsed_sec", "total_s")))
        if man_t is not None or dep_t is not None:
            runtime_s = float((man_t or 0.0) + (dep_t or 0.0))
    if runtime_s is None:
        runtime_s = _to_float(
            _pick_first_scalar(
                [audit_summary, audit_dict],
                ("total_elapsed_s", "total_s", "elapsed_s", "runtime_s", "wall_seconds", "stage4_time_s"),
            )
        )

    runtime_text = f"{runtime_s:.2f}s" if runtime_s is not None else "Chưa chạy"

    return {
        "totalSplats": int(total_splats),
        "packedSplats": int(pack_meta.get("packedSplats") or total_splats),
        "totalObjects": int(n_objects_total),
        "fgObjects": int(n_fg_objects),
        "hasBase": bool(has_base),
        "supportObjects": int(support_objs),
        "baseSupportSplats": int(base_splats_manifest),
        "groundedObjects": int(grounded_objs),
        "elevatedObjects": int(elevated_objs),
        "planeTiltDeg": round(plane_tilt_deg, 3) if plane_tilt_deg is not None else None,
        "coMaskSplits": int(comask_splits) if comask_splits is not None else 0,
        "purityPct": purity_pct,
        "runtimeSec": round(runtime_s, 3) if runtime_s is not None else None,
        "runtimeText": runtime_text,
        "shDegree": int(pack_meta.get("shDegree") or 0),
        "covScale": float(pack_meta.get("covScale") or 1.0),
        "opMed": float(pack_meta.get("opMed") or 0.0),
        "rgP50Mm": float(pack_meta.get("rgP50Mm") or 0.0),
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
    --amber: light-dark(#d97706, #fbbf24);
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
    --amber: #d97706;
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
    padding: 5px 9px;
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
  .top-fps {
    font-size: 10.6px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    color: var(--green);
    white-space: nowrap;
    flex-shrink: 0;
    padding: 0 6px 0 3px;
  }
  .top-pill:focus-visible,
  .ctrl-btn:focus-visible,
  .hud-collapse-btn:focus-visible,
  .obj-eye-btn:focus-visible {
    outline: 2px solid var(--cyan);
    outline-offset: 2px;
  }

  .hud-panel {
    position: fixed;
    top: 56px;
    left: 10px;
    z-index: 15;
    width: 282px;
    max-width: min(282px, calc(100dvw - 20px));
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
    font-size: 11.4px;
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
    max-height: calc(100dvh - 108px);
    overflow-y: auto;
    scrollbar-gutter: stable;
    overscroll-behavior: contain;
    scrollbar-width: auto;
    scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);
  }
  .hud-sub {
    font-size: 9.8px;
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
    font-size: 8.4px;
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
    font-size: 9.6px;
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
    font-size: 9.0px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    margin-top: 1px;
    display: flex;
    justify-content: space-between;
    align-items: center;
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
    padding: 4px 6px;
    font-size: 10.0px;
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
    font-size: 10.0px;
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
    --control-value: 0;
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

  .obj-list {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    max-height: 196px;
    overflow-y: auto;
    padding: 3px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .obj-row {
    display: flex;
    align-items: center;
    gap: 5px;
    padding: 4px 5px;
    border-radius: 6px;
    border: 1px solid transparent;
    cursor: pointer;
    user-select: none;
    transition: background 0.12s ease, border-color 0.12s ease, opacity 0.12s ease;
  }
  .obj-row:hover {
    background: var(--btn-hover);
  }
  .obj-row.isolated {
    background: rgba(245, 183, 0, 0.18);
    border-color: var(--accent);
  }
  .obj-row.hidden-obj {
    opacity: 0.45;
  }
  .obj-swatch {
    width: 10px;
    height: 10px;
    border-radius: 3px;
    border: 1px solid rgba(255, 255, 255, 0.35);
    flex-shrink: 0;
  }
  .obj-id {
    font-weight: 700;
    font-size: 10.0px;
    color: var(--text);
    white-space: nowrap;
    min-width: 24px;
    font-variant-numeric: tabular-nums;
  }
  .obj-badge {
    font-size: 8.4px;
    font-weight: 700;
    text-transform: uppercase;
    padding: 1px 4px;
    border-radius: 4px;
    border: 1px solid var(--border);
    flex-shrink: 0;
  }
  .obj-badge.support { color: var(--muted); }
  .obj-badge.grounded { color: var(--green); border-color: rgba(52, 211, 153, 0.35); }
  .obj-badge.elevated { color: var(--amber); border-color: rgba(251, 191, 36, 0.40); }
  .obj-count {
    margin-left: auto;
    font-size: 9.4px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }
  .obj-eye-btn {
    appearance: none;
    border: 1px solid var(--border);
    background: var(--btn-bg);
    color: var(--text);
    border-radius: 4px;
    width: 22px;
    height: 18px;
    padding: 0;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    flex-shrink: 0;
  }
  .obj-eye-btn:hover { border-color: var(--accent); }
  .obj-eye-btn.off { color: var(--muted); }

  .hud-foot {
    display: flex;
    justify-content: space-between;
    font-size: 9.4px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .hint {
    font-size: 9.2px;
    color: var(--muted);
    line-height: 1.35;
  }

  .err-banner {
    position: fixed;
    bottom: 24px;
    left: 50%;
    transform: translateX(-50%);
    z-index: 30;
    background: rgba(185, 28, 28, 0.94);
    color: #ffffff;
    padding: 8px 14px;
    border-radius: 8px;
    font-weight: 600;
  }

  @media (forced-colors: active) {
    .top-bar, .hud-panel, .ctrl-btn, .top-pill, .stat-box, .metrics-card, .obj-list {
      border: 1px solid CanvasText;
    }
    .top-pill.active, .ctrl-btn.active, .obj-row.isolated {
      outline: 2px solid Highlight;
    }
  }
</style>
</head>
<body>
<canvas id="glCanvas"></canvas>

<div class="top-bar" role="toolbar" aria-label="Stage 4 Camera Presets and Controls">
  <button type="button" class="top-pill active" data-preset="isometric">Isometric</button>
  <button type="button" class="top-pill" data-preset="topdown">Top-Down</button>
  <button type="button" class="top-pill" data-preset="closeup">Street Close-up</button>
  <button type="button" class="top-pill" data-preset="exploded">Exploded Macro</button>
  <span class="bar-sep" aria-hidden="true"></span>
  <button type="button" class="top-pill" id="topBgToggle">Dark Studio</button>
  <span class="top-fps" id="statFps">60 FPS</span>
</div>

<aside class="hud-panel" id="hudPanel">
  <div class="hud-header">
    <span class="hud-title" id="hudTitle">Stage 4: 3D-First Objects</span>
    <button class="hud-collapse-btn" id="collapseBtn" type="button" aria-expanded="true">Hide</button>
  </div>
  <div class="hud-body" id="hudBody">
    <div class="hud-sub">3D-First Object Separation &middot; Interactive Filter &amp; Exploded View</div>

    <div class="stats-grid">
      <div class="stat-box"><div class="stat-k">Total Splats</div><div class="stat-v gold" id="kpiSplats">0</div></div>
      <div class="stat-box"><div class="stat-k">Objects</div><div class="stat-v hi" id="kpiObjects">0</div></div>
      <div class="stat-box"><div class="stat-k">3D&rarr;2D Purity</div><div class="stat-v cyan" id="kpiPurity">0.0%</div></div>
      <div class="stat-box"><div class="stat-k">Stage 4 Time</div><div class="stat-v" id="kpiRuntime">0.00s</div></div>
    </div>

    <div class="metrics-card" id="metricsCard"></div>

    <div class="slider-block">
      <div class="slider-head">
        <label for="explodeSlider">Explode View</label>
        <span class="slider-val" id="explodeVal">0.00</span>
      </div>
      <input type="range" class="styled-range" id="explodeSlider" min="0.00" max="1.00" step="0.01" value="0.00">
    </div>

    <div class="sec-lbl">Color Mode</div>
    <div class="btn-row">
      <button type="button" class="ctrl-btn active" data-colormode="sh2">True Color (SH2)</button>
      <button type="button" class="ctrl-btn" data-colormode="id">Object IDs</button>
      <button type="button" class="ctrl-btn" data-colormode="hybrid">Hybrid 50%</button>
    </div>

    <div class="sec-lbl">Quick Filters</div>
    <div class="btn-row">
      <button type="button" class="ctrl-btn active" id="filterAllBtn">All</button>
      <button type="button" class="ctrl-btn" id="filterHideBaseBtn">Hide Base</button>
      <button type="button" class="ctrl-btn" data-elev-filter="grounded">Grounded</button>
      <button type="button" class="ctrl-btn" data-elev-filter="elevated">Elevated</button>
      <button type="button" class="ctrl-btn" id="filterResetBtn">Reset</button>
    </div>

    <div class="sec-lbl">
      <span>Objects</span>
      <span id="objVisSummary" style="color:var(--cyan);font-weight:700;">0 / 0</span>
    </div>
    <div class="obj-list" id="objectList" role="list"></div>

    <div class="sec-lbl">Render &amp; Splat Scale</div>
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
    <div class="btn-row">
      <button type="button" class="ctrl-btn active" id="btnShToggle">SH2 View-Dep</button>
      <button type="button" class="ctrl-btn" id="btnSpin">Auto Spin</button>
    </div>

    <div class="hud-foot">
      <span id="liveSplats">0 splats</span>
      <span id="liveGl">GL OK</span>
    </div>
    <div class="hint">
      Click row: Isolate &middot; Eye: Toggle &middot; L-Drag: Orbit &middot; R-Drag: Pan
    </div>
  </div>
</aside>

<div class="err-banner" id="errBanner" hidden></div>

<script id="viewer-payload" type="application/json">__PAYLOAD_JSON__</script>
<script>
(() => {
  "use strict";

  const PAYLOAD = JSON.parse(document.getElementById("viewer-payload").textContent);
  const MODEL_PACK = PAYLOAD.model;
  const OBJECTS = PAYLOAD.objects || [];
  const METRICS = PAYLOAD.metrics || {};
  const PRESETS = PAYLOAD.presets || {};
  const BOUNDS = PAYLOAD.bounds || { center: [0, 0, 0], radius: 5.0, dXzView: 10.0 };
  const MAX_OBJECTS = 1024;

  const canvas = document.getElementById("glCanvas");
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
uniform sampler2D u_obj_id_tex;
uniform sampler2D u_obj_state_tex;
uniform sampler2D u_obj_color_tex;

uniform mat4 uView;
uniform mat4 uProj;
uniform vec3 uEye;
uniform vec2 uViewport;
uniform vec2 uFocal;
uniform mat3 u_align_inv;
uniform float u_cov_scale;
uniform float uSplatScale;
uniform float u_explode;
uniform int u_color_mode;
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

  vec4 idPix = texelFetch(u_obj_id_tex, tc, 0);
  int objId = clamp(int(round(idPix.r * 255.0)) + 256 * int(round(idPix.g * 255.0)), 0, 1023);
  vec4 objState = texelFetch(u_obj_state_tex, ivec2(objId, 0), 0);
  if (objState.a < 0.5) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  vec4 posData = texelFetch(uTexPos, tc, 0);
  vec3 basePos = posData.xyz;
  vec3 worldPos = basePos + u_explode * objState.xyz;

  vec4 pCamGl = uView * vec4(worldPos, 1.0);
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
  if (u_color_mode != 1 && uUseSh == 1 && uShDegree >= 1) {
    vec3 dir = normalize(u_align_inv * normalize(worldPos - uEye));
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

  vec3 objRgb = texelFetch(u_obj_color_tex, ivec2(objId, 0), 0).rgb;
  vec3 finalRgb = rgb;
  if (u_color_mode == 1) {
    finalRgb = objRgb;
  } else if (u_color_mode == 2) {
    finalRgb = mix(rgb, objRgb, 0.5);
  }
  vColor = vec4(finalRgb, baseCol.a);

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
  try {
    splatProg = linkProgram(SPLAT_VS, SPLAT_FS);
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
    u_obj_id_tex: gl.getUniformLocation(splatProg, "u_obj_id_tex"),
    u_obj_state_tex: gl.getUniformLocation(splatProg, "u_obj_state_tex"),
    u_obj_color_tex: gl.getUniformLocation(splatProg, "u_obj_color_tex"),
    uView: gl.getUniformLocation(splatProg, "uView"),
    uProj: gl.getUniformLocation(splatProg, "uProj"),
    uEye: gl.getUniformLocation(splatProg, "uEye"),
    uViewport: gl.getUniformLocation(splatProg, "uViewport"),
    uFocal: gl.getUniformLocation(splatProg, "uFocal"),
    u_align_inv: gl.getUniformLocation(splatProg, "u_align_inv"),
    u_cov_scale: gl.getUniformLocation(splatProg, "u_cov_scale"),
    uSplatScale: gl.getUniformLocation(splatProg, "uSplatScale"),
    u_explode: gl.getUniformLocation(splatProg, "u_explode"),
    u_color_mode: gl.getUniformLocation(splatProg, "u_color_mode"),
    uRenderMode: gl.getUniformLocation(splatProg, "uRenderMode"),
    uUseSh: gl.getUniformLocation(splatProg, "uUseSh"),
    uShDegree: gl.getUniformLocation(splatProg, "uShDegree"),
    uShShift: gl.getUniformLocation(splatProg, "uShShift"),
    uSh1Scale: gl.getUniformLocation(splatProg, "uSh1Scale"),
    uSh2Scale: gl.getUniformLocation(splatProg, "uSh2Scale"),
    uDpr: gl.getUniformLocation(splatProg, "uDpr")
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

  function createGpuModel(pack, objectsMeta) {
    const meta = pack.meta;
    const posBytes = b64ToUint8(pack.b64Pos);
    const posF32 = new Float32Array(posBytes.buffer, posBytes.byteOffset, posBytes.byteLength / 4);
    const n = (posF32.length / 3) | 0;

    const covBytes = b64ToUint8(pack.b64Cov);
    const covU16 = new Uint16Array(covBytes.buffer, covBytes.byteOffset, covBytes.byteLength / 2);
    const rgbaU8 = b64ToUint8(pack.b64Rgba);
    const objIdRgbaU8 = b64ToUint8(pack.b64ObjId);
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
    const tObjIdTex = new Uint8Array(texelTotal * 4);
    const tSh = new Uint8Array(shTexW * shTexH * 4);
    tSh.fill(128);

    const splatObjIds = new Uint16Array(n);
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

      const rId = objIdRgbaU8[i4];
      const gId = objIdRgbaU8[i4 + 1];
      tObjIdTex[i4] = rId;
      tObjIdTex[i4 + 1] = gId;
      tObjIdTex[i4 + 2] = objIdRgbaU8[i4 + 2];
      tObjIdTex[i4 + 3] = 255;
      splatObjIds[i] = Math.min(MAX_OBJECTS - 1, rId + 256 * gId);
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

    const objStateCpu = new Float32Array(MAX_OBJECTS * 4);
    const objColorCpu = new Uint8Array(MAX_OBJECTS * 4);
    const objVisCpu = new Uint8Array(MAX_OBJECTS);
    const objDispX = new Float32Array(MAX_OBJECTS);
    const objDispY = new Float32Array(MAX_OBJECTS);
    const objDispZ = new Float32Array(MAX_OBJECTS);

    for (let k = 0; k < MAX_OBJECTS; k++) {
      objStateCpu[k * 4 + 3] = 1.0;
      objColorCpu[k * 4] = 112;
      objColorCpu[k * 4 + 1] = 128;
      objColorCpu[k * 4 + 2] = 144;
      objColorCpu[k * 4 + 3] = 255;
      objVisCpu[k] = 1;
    }

    for (const o of objectsMeta) {
      const oid = o.id | 0;
      if (oid < 0 || oid >= MAX_OBJECTS) continue;
      const ev = o.explodeVec || [0, 0, 0];
      const rgb = o.colorRgb || [180, 180, 180];
      objStateCpu[oid * 4] = ev[0];
      objStateCpu[oid * 4 + 1] = ev[1];
      objStateCpu[oid * 4 + 2] = ev[2];
      objStateCpu[oid * 4 + 3] = 1.0;

      objDispX[oid] = ev[0];
      objDispY[oid] = ev[1];
      objDispZ[oid] = ev[2];

      objColorCpu[oid * 4] = rgb[0];
      objColorCpu[oid * 4 + 1] = rgb[1];
      objColorCpu[oid * 4 + 2] = rgb[2];
      objColorCpu[oid * 4 + 3] = 255;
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
      texObjId: makeTex2D(gl.RGBA8, TEX_W, texH, gl.RGBA, gl.UNSIGNED_BYTE, tObjIdTex),
      texObjState: makeTex2D(gl.RGBA32F, MAX_OBJECTS, 1, gl.RGBA, gl.FLOAT, objStateCpu),
      texObjColor: makeTex2D(gl.RGBA8, MAX_OBJECTS, 1, gl.RGBA, gl.UNSIGNED_BYTE, objColorCpu),
      objStateCpu: objStateCpu,
      objVisCpu: objVisCpu,
      objDispX: objDispX,
      objDispY: objDispY,
      objDispZ: objDispZ,
      splatObjIds: splatObjIds,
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

  function sortModelBackToFront(model, viewMat, explodeVal) {
    const t0 = performance.now();
    const n = model.splatCount;
    if (n <= 0) {
      model.activeCount = 0;
      model.dirtySort = false;
      return 0;
    }
    const pos = model.posCpu;
    const objIds = model.splatObjIds;
    const objVis = model.objVisCpu;
    const dxArr = model.objDispX;
    const dyArr = model.objDispY;
    const dzArr = model.objDispZ;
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
    if (explodeVal > 1e-5) {
      for (let i = 0; i < n; i++) {
        const oid = objIds[i];
        if (!objVis[oid]) continue;
        const i3 = i * 3;
        const px = pos[i3] + explodeVal * dxArr[oid];
        const py = pos[i3 + 1] + explodeVal * dyArr[oid];
        const pz = pos[i3 + 2] + explodeVal * dzArr[oid];
        const d = vx * px + vy * py + vz * pz + vw;
        if (d > 0.10) {
          depthF32[m] = d;
          idxA[m] = i;
          m++;
        }
      }
    } else {
      for (let i = 0; i < n; i++) {
        if (!objVis[objIds[i]]) continue;
        const i3 = i * 3;
        const d = vx * pos[i3] + vy * pos[i3 + 1] + vz * pos[i3 + 2] + vw;
        if (d > 0.10) {
          depthF32[m] = d;
          idxA[m] = i;
          m++;
        }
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

  const model = createGpuModel(MODEL_PACK, OBJECTS);

  // Per-object state management
  const objById = new Map();
  const objUserHidden = new Map();
  for (const o of OBJECTS) {
    objById.set(o.id, o);
    objUserHidden.set(o.id, false);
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

  const initPreset = PRESETS.isometric || { target: [0, 0, 0], azim: 0.74, elev: 0.54, dist: 8.2, fovY: 42.0 };
  const state = {
    ready: false,
    preset: "isometric",
    colorMode: "sh2",
    explode: 0.0,
    hideBase: false,
    elevationFilter: "all",
    isolatedId: null,
    visibleObjectCount: OBJECTS.length,
    renderMode: 0,
    splatScale: 1.0,
    useSh: true,
    autoSpin: false,
    bgTheme: "dark",
    clearBg: [0.047, 0.063, 0.094],
    dpr: 1.0,
    fps: 60.0,
    lastSortMs: 0.0,
    camTarget: initPreset.target.slice(),
    camAzim: initPreset.azim,
    camElev: initPreset.elev,
    camDist: initPreset.dist,
    camFovDeg: initPreset.fovY || 42.0
  };

  function computeObjectVisible(o) {
    if (state.isolatedId !== null) {
      return o.id === state.isolatedId && !objUserHidden.get(o.id);
    }
    if (objUserHidden.get(o.id)) return false;
    if (state.hideBase && (o.id === 0 || o.tier === "support")) return false;
    if (state.elevationFilter !== "all" && o.tier !== state.elevationFilter) return false;
    return true;
  }

  function syncObjectStateTexture() {
    let visCount = 0;
    model.objVisCpu.fill(0);
    for (let k = 0; k < MAX_OBJECTS; k++) {
      model.objStateCpu[k * 4 + 3] = 0.0;
    }
    for (const o of OBJECTS) {
      const vis = computeObjectVisible(o);
      model.objVisCpu[o.id] = vis ? 1 : 0;
      model.objStateCpu[o.id * 4 + 3] = vis ? 1.0 : 0.0;
      if (vis) visCount++;
    }
    state.visibleObjectCount = visCount;

    gl.bindTexture(gl.TEXTURE_2D, model.texObjState);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, MAX_OBJECTS, 1, gl.RGBA, gl.FLOAT, model.objStateCpu);
    model.dirtySort = true;
    refreshObjectListUi();
    refreshFilterButtonsUi();
  }

  function drawModel(view, proj, eye, fx, fy) {
    if (model.activeCount <= 0) return;
    gl.useProgram(splatProg);

    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, model.texPos);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, model.texCovA);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, model.texCovB);
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, model.texCol);
    gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, model.texSh);
    gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, model.texObjId);
    gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, model.texObjState);
    gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, model.texObjColor);

    gl.uniform1i(uLoc.uTexPos, 0);
    gl.uniform1i(uLoc.uTexCovA, 1);
    gl.uniform1i(uLoc.uTexCovB, 2);
    gl.uniform1i(uLoc.uTexColor, 3);
    gl.uniform1i(uLoc.uTexSh, 4);
    gl.uniform1i(uLoc.u_obj_id_tex, 5);
    gl.uniform1i(uLoc.u_obj_state_tex, 6);
    gl.uniform1i(uLoc.u_obj_color_tex, 7);

    gl.uniformMatrix4fv(uLoc.uView, false, view);
    gl.uniformMatrix4fv(uLoc.uProj, false, proj);
    gl.uniform3fv(uLoc.uEye, eye);
    gl.uniform2f(uLoc.uViewport, canvas.width, canvas.height);
    gl.uniform2f(uLoc.uFocal, fx, fy);
    gl.uniformMatrix3fv(uLoc.u_align_inv, false, model.alignInv);
    gl.uniform1f(uLoc.u_cov_scale, model.covScale);
    gl.uniform1f(uLoc.uSplatScale, state.splatScale);
    gl.uniform1f(uLoc.u_explode, state.explode);
    const cmInt = state.colorMode === "id" ? 1 : (state.colorMode === "hybrid" ? 2 : 0);
    gl.uniform1i(uLoc.u_color_mode, cmInt);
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

  const liveSplatsEl = document.getElementById("liveSplats");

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

    if (model.dirtySort) {
      state.lastSortMs = sortModelBackToFront(model, view, state.explode);
      if (liveSplatsEl) {
        liveSplatsEl.textContent = model.activeCount.toLocaleString() + " / " + model.splatCount.toLocaleString() + " splats";
      }
    }

    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.clearColor(state.clearBg[0], state.clearBg[1], state.clearBg[2], 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    drawModel(view, proj, eye, fx, fy);
    gl.bindVertexArray(null);
  }

  // Formatting & Metrics HUD (Zero '--' placeholders)
  function fmtK(n) {
    return n >= 1000 ? (n / 1000).toFixed(1) + "k" : String(n);
  }
  function syncSliderCss(el) {
    if (!el) return;
    el.style.setProperty("--attr-min", el.min || "0");
    el.style.setProperty("--attr-max", el.max || "100");
    el.style.setProperty("--control-value", el.value);
  }

  function populateMetricsHud() {
    const nSplats = METRICS.totalSplats || model.splatCount || 0;
    const fgObjs = METRICS.fgObjects !== undefined ? METRICS.fgObjects : OBJECTS.filter(o => o.id > 0).length;
    const totalObjs = METRICS.totalObjects !== undefined ? METRICS.totalObjects : OBJECTS.length;

    document.getElementById("kpiSplats").textContent = nSplats.toLocaleString();
    document.getElementById("kpiObjects").textContent = fgObjs + " fg (" + totalObjs + " tot)";
    document.getElementById("kpiPurity").textContent =
      (typeof METRICS.purityPct === "number" && isFinite(METRICS.purityPct))
        ? (METRICS.purityPct.toFixed(1) + "%")
        : "Ch\u01b0a \u0111o";
    document.getElementById("kpiRuntime").textContent = METRICS.runtimeText || "Ch\u01b0a ch\u1ea1y";

    const baseSplats = METRICS.baseSupportSplats || 0;
    const basePct = nSplats > 0 ? ((baseSplats / nSplats) * 100.0).toFixed(1) + "%" : "0.0%";
    const tiltStr = (typeof METRICS.planeTiltDeg === "number" && isFinite(METRICS.planeTiltDeg))
      ? (METRICS.planeTiltDeg.toFixed(2) + "\u00b0")
      : "0.00\u00b0";

    const rows = [
      ["Base Support", baseSplats.toLocaleString() + " (" + basePct + ")", ""],
      ["Grounded | Elevated", (METRICS.groundedObjects || 0) + " | " + (METRICS.elevatedObjects || 0) + " objs", "hi"],
      ["Plane Tilt | Co-Splits", tiltStr + " | " + (METRICS.coMaskSplits || 0), "cyan"],
      ["SH / covScale", "SH" + model.shDegree + " | " + Math.round(model.covScale) + "\u00d7", "gold"]
    ];
    const card = document.getElementById("metricsCard");
    card.innerHTML = rows.map(r =>
      "<div class='metric-row'><span class='metric-k'>" + r[0] + "</span><span class='metric-v " + r[2] + "'>" + r[1] + "</span></div>"
    ).join("");
  }

  // Build scrollable object list rows
  const objectListEl = document.getElementById("objectList");
  const objVisSummaryEl = document.getElementById("objVisSummary");
  const rowRefs = new Map();

  const EYE_OPEN_SVG = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7-11-7-11-7z"/><circle cx="12" cy="12" r="3"/></svg>';
  const EYE_OFF_SVG = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M17.94 17.94A10.94 10.94 0 0 1 12 19c-7 0-11-7-11-7a21.8 21.8 0 0 1 5.06-5.94M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 7 11 7a21.8 21.8 0 0 1-2.88 4.19M1 1l22 22"/></svg>';

  function buildObjectListDom() {
    objectListEl.innerHTML = "";
    rowRefs.clear();
    const sortedObjs = OBJECTS.slice().sort((a, b) => a.id - b.id);
    for (const o of sortedObjs) {
      const row = document.createElement("div");
      row.className = "obj-row";
      row.setAttribute("role", "listitem");
      row.dataset.objId = String(o.id);

      const swatch = document.createElement("span");
      swatch.className = "obj-swatch";
      swatch.style.backgroundColor = "rgb(" + o.colorRgb[0] + "," + o.colorRgb[1] + "," + o.colorRgb[2] + ")";

      const idSpan = document.createElement("span");
      idSpan.className = "obj-id";
      idSpan.textContent = "#" + o.id;

      const badge = document.createElement("span");
      badge.className = "obj-badge " + o.tier;
      badge.textContent = o.tier === "support" ? "Support" : (o.tier === "elevated" ? "Elevated" : "Grounded");

      const cnt = document.createElement("span");
      cnt.className = "obj-count";
      cnt.textContent = fmtK(o.splatCount);

      const eyeBtn = document.createElement("button");
      eyeBtn.type = "button";
      eyeBtn.className = "obj-eye-btn";
      eyeBtn.setAttribute("aria-label", "Toggle visibility for object " + o.id);
      eyeBtn.innerHTML = EYE_OPEN_SVG;

      eyeBtn.addEventListener("click", e => {
        e.stopPropagation();
        const curVis = computeObjectVisible(o);
        setObjectVisible(o.id, !curVis);
      });

      row.addEventListener("click", () => {
        isolateObject(state.isolatedId === o.id ? null : o.id);
      });

      row.appendChild(swatch);
      row.appendChild(idSpan);
      row.appendChild(badge);
      row.appendChild(cnt);
      row.appendChild(eyeBtn);
      objectListEl.appendChild(row);
      rowRefs.set(o.id, { row, eyeBtn, obj: o });
    }
  }

  function refreshObjectListUi() {
    for (const [oid, ref] of rowRefs.entries()) {
      const vis = computeObjectVisible(ref.obj);
      ref.row.classList.toggle("isolated", state.isolatedId === oid);
      ref.row.classList.toggle("hidden-obj", !vis);
      ref.eyeBtn.classList.toggle("off", !vis);
      ref.eyeBtn.innerHTML = vis ? EYE_OPEN_SVG : EYE_OFF_SVG;
    }
    if (objVisSummaryEl) {
      objVisSummaryEl.textContent = state.visibleObjectCount + " / " + OBJECTS.length;
    }
  }

  const filterAllBtn = document.getElementById("filterAllBtn");
  const filterHideBaseBtn = document.getElementById("filterHideBaseBtn");

  function refreshFilterButtonsUi() {
    if (filterAllBtn) {
      const isAll = !state.hideBase && state.elevationFilter === "all" && state.isolatedId === null;
      filterAllBtn.classList.toggle("active", isAll);
    }
    if (filterHideBaseBtn) {
      filterHideBaseBtn.classList.toggle("active", state.hideBase);
    }
    document.querySelectorAll("[data-elev-filter]").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.elevFilter === state.elevationFilter);
    });
  }

  // Interactive Setters (wired to UI + window.__STAGE4_VIEWER__)
  const PRESET_ALIASES = {
    "isometric": "isometric",
    "iso": "isometric",
    "topdown": "topdown",
    "top-down": "topdown",
    "top_down": "topdown",
    "top": "topdown",
    "closeup": "closeup",
    "street": "closeup",
    "street close-up": "closeup",
    "street-closeup": "closeup",
    "street_closeup": "closeup",
    "exploded": "exploded",
    "exploded macro": "exploded",
    "exploded-macro": "exploded",
    "exploded_macro": "exploded",
    "macro": "exploded"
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
    state.camFovDeg = p.fovY || 42.0;
    document.querySelectorAll("[data-preset]").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.preset === key);
    });
    model.dirtySort = true;
    renderFrame();
    return true;
  }

  function setColorMode(mode) {
    const m = String(mode || "").trim().toLowerCase();
    const norm = (m === "id" || m === "object_id" || m === "object_ids") ? "id"
      : ((m === "hybrid" || m === "mix" || m === "blend") ? "hybrid" : (m === "sh2" || m === "sh" || m === "true" ? "sh2" : ""));
    if (!norm) return false;
    state.colorMode = norm;
    document.querySelectorAll("[data-colormode]").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.colormode === norm);
    });
    renderFrame();
    return true;
  }

  const explodeSlider = document.getElementById("explodeSlider");
  const explodeValEl = document.getElementById("explodeVal");

  function setExplode(val) {
    const num = Number(val);
    if (!isFinite(num)) return state.explode;
    state.explode = Math.max(0.0, Math.min(1.0, num));
    if (explodeSlider) {
      explodeSlider.value = state.explode.toFixed(2);
      syncSliderCss(explodeSlider);
    }
    if (explodeValEl) explodeValEl.textContent = state.explode.toFixed(2);
    model.dirtySort = true;
    renderFrame();
    return state.explode;
  }

  function setHideBase(flag) {
    state.hideBase = Boolean(flag);
    syncObjectStateTexture();
    renderFrame();
    return state.hideBase;
  }

  function setElevationFilter(tier) {
    const t = String(tier || "").trim().toLowerCase();
    if (!["all", "grounded", "elevated", "support"].includes(t)) return false;
    state.elevationFilter = t;
    state.isolatedId = null;
    if (t === "support") state.hideBase = false;
    syncObjectStateTexture();
    renderFrame();
    return true;
  }

  function isolateObject(objIdOrNull) {
    if (objIdOrNull === null || objIdOrNull === undefined || objIdOrNull === "") {
      state.isolatedId = null;
    } else {
      const id = Number(objIdOrNull);
      if (!Number.isInteger(id) || !objById.has(id)) return false;
      state.isolatedId = id;
      objUserHidden.set(id, false);
    }
    syncObjectStateTexture();
    renderFrame();
    return true;
  }

  function setObjectVisible(objId, flag) {
    const id = Number(objId);
    if (!Number.isInteger(id) || !objById.has(id)) return false;
    const vis = Boolean(flag);
    if (state.isolatedId !== null && vis && id !== state.isolatedId) {
      state.isolatedId = null;
    }
    if (state.isolatedId === id && !vis) {
      state.isolatedId = null;
    }
    objUserHidden.set(id, !vis);
    if (vis && (id === 0 || objById.get(id).tier === "support")) {
      state.hideBase = false;
    }
    syncObjectStateTexture();
    renderFrame();
    return true;
  }

  const topBgToggle = document.getElementById("topBgToggle");
  function setBgTheme(theme) {
    const m = String(theme || "").trim().toLowerCase();
    const isLight = (m === "light" || m === "light_slate" || m === "slate");
    state.bgTheme = isLight ? "light" : "dark";
    state.clearBg = isLight ? [0.886, 0.910, 0.941] : [0.047, 0.063, 0.094];
    const metaScheme = document.querySelector('meta[name="color-scheme"]');
    if (metaScheme) metaScheme.content = state.bgTheme;
    document.body.classList.toggle("light-slate", isLight);
    if (topBgToggle) topBgToggle.textContent = isLight ? "Light Slate" : "Dark Studio";
    renderFrame();
    return state.bgTheme;
  }

  // UI Bindings
  document.querySelectorAll("[data-preset]").forEach(btn => {
    btn.addEventListener("click", () => setPreset(btn.dataset.preset));
  });
  document.querySelectorAll("[data-colormode]").forEach(btn => {
    btn.addEventListener("click", () => setColorMode(btn.dataset.colormode));
  });

  if (explodeSlider) {
    syncSliderCss(explodeSlider);
    explodeSlider.addEventListener("input", () => setExplode(parseFloat(explodeSlider.value)));
  }

  if (filterAllBtn) {
    filterAllBtn.addEventListener("click", () => {
      state.isolatedId = null;
      state.hideBase = false;
      state.elevationFilter = "all";
      for (const oid of objUserHidden.keys()) objUserHidden.set(oid, false);
      syncObjectStateTexture();
      renderFrame();
    });
  }
  if (filterHideBaseBtn) {
    filterHideBaseBtn.addEventListener("click", () => setHideBase(!state.hideBase));
  }
  document.querySelectorAll("[data-elev-filter]").forEach(btn => {
    btn.addEventListener("click", () => {
      const t = btn.dataset.elevFilter;
      setElevationFilter(state.elevationFilter === t ? "all" : t);
    });
  });
  const filterResetBtn = document.getElementById("filterResetBtn");
  if (filterResetBtn) {
    filterResetBtn.addEventListener("click", () => {
      state.isolatedId = null;
      state.hideBase = false;
      state.elevationFilter = "all";
      for (const oid of objUserHidden.keys()) objUserHidden.set(oid, false);
      setColorMode("sh2");
      setExplode(0.0);
      syncObjectStateTexture();
      setPreset("isometric");
    });
  }

  if (topBgToggle) {
    topBgToggle.addEventListener("click", () => setBgTheme(state.bgTheme === "dark" ? "light" : "dark"));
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

  const collapseBtn = document.getElementById("collapseBtn");
  const hudBody = document.getElementById("hudBody");
  collapseBtn.onclick = () => {
    const nextHidden = !hudBody.hidden;
    hudBody.hidden = nextHidden;
    collapseBtn.textContent = nextHidden ? "Show" : "Hide";
    collapseBtn.setAttribute("aria-expanded", String(!nextHidden));
  };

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
    model.dirtySort = true;
  });
  canvas.addEventListener("lostpointercapture", () => { dragMode = 0; });
  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    state.camDist = Math.max(0.25, Math.min(45.0, state.camDist * Math.exp(e.deltaY * 0.001)));
    model.dirtySort = true;
  }, { passive: false });

  // Initialization & Render Loop
  buildObjectListDom();
  populateMetricsHud();
  syncObjectStateTexture();
  setBgTheme("dark");
  setColorMode("sh2");
  setExplode(0.0);
  setPreset("isometric");
  state.ready = true;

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
      model.dirtySort = true;
    }
    renderFrame();
    fpsAccum += dt;
    fpsFrames++;
    if (ts - lastFpsUpdate >= 400) {
      state.fps = fpsFrames / Math.max(fpsAccum, 1e-4);
      if (statFpsEl) {
        statFpsEl.textContent = Math.round(state.fps) + " FPS";
      }
      fpsAccum = 0;
      fpsFrames = 0;
      lastFpsUpdate = ts;
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);

  function getGlErrorCode() {
    const err = gl.getError();
    const glEl = document.getElementById("liveGl");
    if (glEl) glEl.textContent = err === 0 ? "GL OK" : ("GL ERR " + err);
    return err;
  }

  window.__STAGE4_VIEWER__ = {
    getState: function () {
      const glErr = getGlErrorCode();
      return {
        ready: state.ready,
        splatCount: model.splatCount,
        objectCount: OBJECTS.length,
        visibleObjectCount: state.visibleObjectCount,
        preset: state.preset,
        colorMode: state.colorMode,
        explode: state.explode,
        hideBase: state.hideBase,
        elevationFilter: state.elevationFilter,
        isolatedId: state.isolatedId,
        fps: Number(state.fps.toFixed(1)),
        glError: glErr,
        bgTheme: state.bgTheme
      };
    },
    setPreset: setPreset,
    setColorMode: setColorMode,
    setExplode: setExplode,
    setHideBase: setHideBase,
    setElevationFilter: setElevationFilter,
    isolateObject: isolateObject,
    setObjectVisible: setObjectVisible,
    setBgTheme: setBgTheme,
    getGlError: getGlErrorCode,
    getCanvasStats: function () {
      const topBar = document.querySelector(".top-bar");
      const hud = document.getElementById("hudPanel");
      let wrapped = false;
      if (topBar) {
        const items = Array.from(topBar.children).filter(el => el.offsetParent !== null);
        if (items.length > 1) {
          const top0 = items[0].getBoundingClientRect().top;
          for (let i = 1; i < items.length; i++) {
            if (Math.abs(items[i].getBoundingClientRect().top - top0) > 4) {
              wrapped = true;
              break;
            }
          }
        }
      }
      return {
        width: canvas.width,
        height: canvas.height,
        clientWidth: canvas.clientWidth,
        clientHeight: canvas.clientHeight,
        hudWidth: hud ? Math.round(hud.getBoundingClientRect().width) : 0,
        topBarWrapped: wrapped
      };
    }
  };
})();
</script>
</body>
</html>
"""


def build_stage4_viewer_html(
    pack: dict[str, Any],
    objects_meta: list[dict[str, Any]],
    metrics: dict[str, Any],
    presets: dict[str, Any],
    bounds: dict[str, Any],
    title: str = "Stage 4 — 3D-First Object Separation & Exploded 3DGS Viewer",
) -> str:
    """Assemble the 100% self-contained Stage 4 WebGL 2.0 viewer HTML."""
    payload = {
        "model": pack,
        "objects": objects_meta,
        "metrics": metrics,
        "presets": presets,
        "bounds": bounds,
    }
    return (
        _HTML_TEMPLATE.replace("__PAGE_TITLE__", html_lib.escape(title))
        .replace("__PAYLOAD_JSON__", _safe_json_for_html(payload))
    )


def verify_html_and_js(html_text: str) -> dict[str, Any]:
    """Verify strict WebGL 2.0 shaders, offline invariants, QA API symbols, and `node --check`."""
    assertions: list[str] = []

    if '<link rel="icon" href="data:,">' not in html_text:
        raise AssertionError('Missing <link rel="icon" href="data:,">')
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

    # Strip SVG XML namespace URI before checking for external HTTP/HTTPS URLs
    html_for_url_check = html_text.replace("http://www.w3.org/2000/svg", "")
    if re.search(r"https?://", html_for_url_check):
        raise AssertionError("External http(s) URL found in offline HTML")
    assertions.append("zero external http/https CDN URLs")

    shaders = re.findall(r"`(#version 300 es.*?)`", html_text, flags=re.DOTALL)
    if len(shaders) < 2:
        raise AssertionError(f"Expected >= 2 embedded GLSL #version 300 es shaders, got {len(shaders)}")
    for idx, src in enumerate(shaders):
        if "precision highp float;" not in src or "precision highp int;" not in src:
            raise AssertionError(f"Shader #{idx} missing precision highp float or precision highp int")
    assertions.append(f"{len(shaders)}x #version 300 es shaders with highp float + highp int")

    required_webgl_syms = (
        "u_cov_scale",
        "u_align_inv",
        "RGBA16F",
        "HALF_FLOAT",
        "RGBA32F",
        "RGBA8",
        "texelFetch",
        "texSubImage2D",
        "u_obj_id_tex",
        "u_obj_state_tex",
        "u_obj_color_tex",
        "u_explode",
        "u_color_mode",
    )
    for sym in required_webgl_syms:
        if sym not in html_text:
            raise AssertionError(f"Missing required WebGL2 shader/buffer symbol: {sym}")
    assertions.append("adaptive FP16 + SH2 + Stage 4 object texture uniforms verified")

    html_no_payload = re.sub(
        r'<script id="viewer-payload" type="application/json">.*?</script>',
        "",
        html_text,
        flags=re.DOTALL,
    )
    if re.search(r'"--"|>\s*--\s*<|--\s+FPS|--\s+pts|\bN/A\b', html_no_payload):
        raise AssertionError("Forbidden '--' or 'N/A' placeholder found in HTML/JS")
    assertions.append("zero '--' or 'N/A' placeholders in HUD/JS")

    required_api = (
        "window.__STAGE4_VIEWER__",
        "getState",
        "setPreset",
        "setColorMode",
        "setExplode",
        "setHideBase",
        "setElevationFilter",
        "isolateObject",
        "setObjectVisible",
        "getGlError",
        "getCanvasStats",
    )
    for sym in required_api:
        if sym not in html_no_payload:
            raise AssertionError(f"Missing required QA API symbol: {sym}")
    assertions.append("window.__STAGE4_VIEWER__ QA API symbols present")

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

    with tempfile.TemporaryDirectory(prefix="s4_js_check_") as tmp_dir:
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

    m_json = re.search(
        r'<script id="viewer-payload" type="application/json">(.*?)</script>',
        html_text,
        flags=re.DOTALL,
    )
    if not m_json:
        raise AssertionError("Missing viewer-payload JSON block")
    payload = json.loads(m_json.group(1).replace("<\\/", "</"))
    mod = payload["model"]
    n = int(mod["meta"]["packedSplats"])
    assert len(base64.b64decode(mod["b64Pos"])) == n * 12, "pos byte mismatch"
    assert len(base64.b64decode(mod["b64Cov"])) == n * 12, "cov FP16 byte mismatch"
    assert len(base64.b64decode(mod["b64Rgba"])) == n * 4, "rgba byte mismatch"
    assert len(base64.b64decode(mod["b64ObjId"])) == n * 4, "objId RGBA8 byte mismatch"
    if mod["meta"]["shDegree"] >= 1:
        assert len(base64.b64decode(mod["b64Sh1"])) == n * 9, "sh1 byte mismatch"
    if mod["meta"]["shDegree"] >= 2:
        assert len(base64.b64decode(mod["b64Sh2"])) == n * 15, "sh2 byte mismatch"
    assertions.append("base64 buffer byte-length roundtrip verified")

    return {"ok": True, "assertions": assertions}


def build_stage4_viewer(
    segmented_npz: Path = DEFAULT_SEGMENTED_NPZ,
    manifest_json: Path = DEFAULT_MANIFEST_JSON,
    audit_json: Path = DEFAULT_AUDIT_JSON,
    timing_json: Path | None = DEFAULT_TIMING_JSON,
    out_html: Path = DEFAULT_OUT_HTML,
    max_splats_cap: int = 300_000,
) -> dict[str, Any]:
    """Load Stage 4 segmented artifacts, build viewer HTML, validate invariants, and save."""
    t0 = time.perf_counter()
    manifest_raw = _load_json_if_exists(manifest_json)
    audit_raw = _load_json_if_exists(audit_json)
    timing_raw = _load_json_if_exists(timing_json)

    pack, objects_meta, pos_view, obj_ids = pack_stage4_npz(
        segmented_npz,
        manifest_raw=manifest_raw,
        max_splats_cap=max_splats_cap,
        want_sh_deg=2,
    )
    presets, bounds = compute_stage4_presets(
        pos_view=pos_view,
        obj_ids=obj_ids,
        d_xz_view=float(pack["meta"]["dXzView"]),
    )
    metrics = extract_stage4_metrics(
        manifest_raw=manifest_raw,
        audit_json=audit_raw,
        timing_json=timing_raw,
        objects_meta=objects_meta,
        pack_meta=pack["meta"],
    )

    html_text = build_stage4_viewer_html(
        pack=pack,
        objects_meta=objects_meta,
        metrics=metrics,
        presets=presets,
        bounds=bounds,
    )
    qa_check = verify_html_and_js(html_text)

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html_text, encoding="utf-8")

    return {
        "ok": True,
        "out_html": str(out_html),
        "html_bytes": len(html_text.encode("utf-8")),
        "splats_packed": int(pack["meta"]["packedSplats"]),
        "objects_count": len(objects_meta),
        "sh_degree": int(pack["meta"]["shDegree"]),
        "cov_scale": float(pack["meta"]["covScale"]),
        "qa_assertions": qa_check["assertions"],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _create_synthetic_stage4_inputs(tmp_dir: Path, n_splats: int = 300, seed: int = 42) -> tuple[Path, Path, Path, Path]:
    """Create a synthetic 3-object Stage 4 segmented NPZ (300 splats) + manifest + audit + timing JSON."""
    rng = np.random.default_rng(seed)
    # 3 objects: obj_id 0 (support, 120 splats), obj_id 1 (grounded, 100 splats), obj_id 2 (elevated, 80 splats)
    counts = {0: 120, 1: 100, 2: 80}
    assert sum(counts.values()) == n_splats

    xyz_parts = []
    obj_id_parts = []
    # Object 0: flat ground plane in XY-tilted world frame
    c0 = np.column_stack([rng.uniform(-3.0, 3.0, counts[0]), rng.normal(0.0, 0.02, counts[0]), rng.uniform(-3.0, 3.0, counts[0])])
    xyz_parts.append(c0)
    obj_id_parts.append(np.full(counts[0], 0, dtype=np.int32))

    # Object 1: grounded cluster
    c1 = np.array([1.2, 0.45, -0.8]) + rng.normal(0.0, 0.25, (counts[1], 3))
    xyz_parts.append(c1)
    obj_id_parts.append(np.full(counts[1], 1, dtype=np.int32))

    # Object 2: elevated cluster
    c2 = np.array([-1.4, 1.35, 0.9]) + rng.normal(0.0, 0.22, (counts[2], 3))
    xyz_parts.append(c2)
    obj_id_parts.append(np.full(counts[2], 2, dtype=np.int32))

    xyz = np.vstack(xyz_parts).astype(np.float32)
    object_ids = np.concatenate(obj_id_parts).astype(np.int32)
    scales = rng.uniform(0.008, 0.04, (n_splats, 3)).astype(np.float32)
    quats = rng.normal(0.0, 1.0, (n_splats, 4)).astype(np.float32)
    quats /= np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-8)
    opacity_logit = rng.uniform(0.5, 3.0, n_splats).astype(np.float32)
    f_dc = rng.uniform(-1.0, 1.0, (n_splats, 3)).astype(np.float32)
    f_rest = rng.uniform(-0.25, 0.25, (n_splats, 24)).astype(np.float32)

    theta = 0.28
    R_align = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(theta), -math.sin(theta)],
            [0.0, math.sin(theta), math.cos(theta)],
        ],
        dtype=np.float32,
    )
    scene_center_world = np.mean(xyz, axis=0).astype(np.float32)
    norm_scale = np.asarray(1.25, dtype=np.float32)

    npz_path = tmp_dir / "city_segmented_splats.npz"
    np.savez(
        str(npz_path),
        xyz=xyz,
        scales=scales,
        quats_wxyz=quats,
        opacity_logit=opacity_logit,
        f_dc=f_dc,
        f_rest=f_rest,
        object_ids=object_ids,
        R_align=R_align,
        scene_center_world=scene_center_world,
        norm_scale=norm_scale,
    )

    manifest_path = tmp_dir / "objects_manifest.json"
    manifest = {
        "schema": "stage4_3d_first_object_manifest_v1",
        "elapsed_sec": 4.5,
        "summary": {
            "total_splats": n_splats,
            "total_objects_including_support": 3,
            "non_base_objects": 2,
            "base_support_splats": counts[0],
        },
        "auto_thresholds": {
            "support_plane_tilt_deg": 0.42,
        },
        "comask_telemetry": {"splits": 1},
        "objects": [
            {
                "object_id": 0,
                "label": "Base Support",
                "elevation_tier": "support",
                "splat_count": counts[0],
                "centroid_world": [float(v) for v in np.mean(c0, axis=0)],
            },
            {
                "object_id": 1,
                "label": "Object #1",
                "elevation_tier": "grounded",
                "splat_count": counts[1],
                "centroid_world": [float(v) for v in np.mean(c1, axis=0)],
            },
            {
                "object_id": 2,
                "label": "Object #2",
                "elevation_tier": "elevated",
                "splat_count": counts[2],
                "centroid_world": [float(v) for v in np.mean(c2, axis=0)],
            },
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    audit_path = tmp_dir / "stage4_audit_report.json"
    audit = {
        "support_plane_tilt_deg": 0.42,
        "multiview_3d_to_2d_purity": {"purity_mean": 0.945, "purity_median": 0.96},
        "geometry_params": {"comask_telemetry": {"splits": 1}},
        "depth_zbuf_telemetry": {"render_res": 512, "elapsed_s": 7.84},
        "summary": {
            "total_splats": n_splats,
            "total_objects": 3,
            "grounded_objects": 1,
            "elevated_objects": 1,
            "base_support_splats": counts[0],
        },
    }
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    timing_path = tmp_dir / "stage4_pipeline_timing.json"
    timing_path.write_text(json.dumps({"total_elapsed_s": 12.34}, indent=2), encoding="utf-8")

    return npz_path, manifest_path, audit_path, timing_path


def run_self_test() -> None:
    """Self-test with synthetic 3-object segmented NPZ (300 splats) + manifest + audit JSON."""
    print("[self-test] Running Stage 4 WebGL 2.0 Object-Filter Viewer self-test...")
    with tempfile.TemporaryDirectory(prefix="stage4_viewer_selftest_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        npz_path, manifest_path, audit_path, timing_path = _create_synthetic_stage4_inputs(tmp_path, n_splats=300)
        out_html = tmp_path / "lowpoly_city_stage4_objects_viewer.html"

        res = build_stage4_viewer(
            segmented_npz=npz_path,
            manifest_json=manifest_path,
            audit_json=audit_path,
            timing_json=timing_path,
            out_html=out_html,
            max_splats_cap=10_000,
        )
        assert res["ok"] is True
        assert out_html.is_file()
        assert res["splats_packed"] == 300
        assert res["objects_count"] == 3
        assert res["sh_degree"] == 2
        assert res["cov_scale"] >= 1.0

        html_text = out_html.read_text(encoding="utf-8")
        m_json = re.search(
            r'<script id="viewer-payload" type="application/json">(.*?)</script>',
            html_text,
            flags=re.DOTALL,
        )
        assert m_json is not None
        payload = json.loads(m_json.group(1).replace("<\\/", "</"))
        assert len(payload["objects"]) == 3
        assert payload["objects"][0]["explodeVec"] == [0.0, 0.0, 0.0]
        assert any(abs(v) > 1e-4 for v in payload["objects"][1]["explodeVec"])
        assert payload["objects"][2]["explodeVec"][1] > payload["objects"][1]["explodeVec"][1]
        assert payload["metrics"]["purityPct"] == 94.5
        assert payload["metrics"]["runtimeText"] == "12.34s"
        assert set(payload["presets"].keys()) == {"isometric", "topdown", "closeup", "exploded"}

        # Also test graceful fallback when timing JSON is absent (falls back to manifest + depth_zbuf = 12.34s)
        out_html_notiming = tmp_path / "viewer_no_timing.html"
        res2 = build_stage4_viewer(
            segmented_npz=npz_path,
            manifest_json=manifest_path,
            audit_json=audit_path,
            timing_json=tmp_path / "nonexistent_timing.json",
            out_html=out_html_notiming,
        )
        assert res2["ok"] is True
        html2 = out_html_notiming.read_text(encoding="utf-8")
        assert '"runtimeText":"12.34s"' in html2

        # Also test graceful fallback when no timing exists anywhere -> "Chưa chạy"
        out_html_truly_absent = tmp_path / "viewer_no_timing_anywhere.html"
        res3 = build_stage4_viewer(
            segmented_npz=npz_path,
            manifest_json=tmp_path / "missing_manifest.json",
            audit_json=tmp_path / "missing_audit.json",
            timing_json=tmp_path / "nonexistent_timing.json",
            out_html=out_html_truly_absent,
        )
        assert res3["ok"] is True
        html3 = out_html_truly_absent.read_text(encoding="utf-8")
        assert '"runtimeText":"Chưa chạy"' in html3

        print(f"[self-test] PASS: packed={res['splats_packed']} splats, objects={res['objects_count']}, sh={res['sh_degree']}, covScale={res['cov_scale']}")
        for a in res["qa_assertions"]:
            print(f"  [assert] {a}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build Stage 4 Offline WebGL 2.0 Object-Filter & Exploded 3DGS Viewer")
    ap.add_argument("--segmented-npz", type=Path, default=DEFAULT_SEGMENTED_NPZ)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_JSON)
    ap.add_argument("--audit-json", type=Path, default=DEFAULT_AUDIT_JSON)
    ap.add_argument("--timing-json", type=Path, default=DEFAULT_TIMING_JSON)
    ap.add_argument("--out-html", type=Path, default=DEFAULT_OUT_HTML)
    ap.add_argument("--max-splats-cap", type=int, default=300_000)
    ap.add_argument("--self-test", action="store_true", help="Run synthetic 300-splat 3-object CPU self-test")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return 0

    summary = build_stage4_viewer(
        segmented_npz=args.segmented_npz,
        manifest_json=args.manifest,
        audit_json=args.audit_json,
        timing_json=args.timing_json,
        out_html=args.out_html,
        max_splats_cap=args.max_splats_cap,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
