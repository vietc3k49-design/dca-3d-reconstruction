#!/usr/bin/env python3
"""mod_s5_04_build_s5_viewer.py

Offline WebGL 2.0 (`#version 300 es`) Stage 5 Dual-Engine Modular Mesh + 3DGS SH2
Comparison Viewer builder.

Reads Stage 5 & Stage 4 artifacts:
  - `stage5_mesh_export/intermediate/viewer_mesh_pack.npz`
  - `stage5_mesh_export/intermediate/atlas_4k_viewer.jpg`
    (fallback: `stage5_mesh_export/atlas_4k_srgb.png`)
  - `stage5_mesh_export/stage5_mesh_manifest.json`
  - `stage4_object_sep/city_segmented_splats.npz`
  - `stage4_object_sep/objects_manifest.json`
  - optional `stage5_mesh_export/stage5_audit_report.json`
  - optional `stage5_mesh_export/stage5_pipeline_timing.json`

Generates a 100% self-contained single-file offline HTML viewer:
  - `stage5_mesh_export/lowpoly_city_stage5_modular_viewer.html`

Strict WebGL 2.0 `#version 300 es` compliance:
  - Both `precision highp float;` and `precision highp int;` in every Vertex and Fragment shader.
  - ZERO `bitfieldExtract`.
  - ZERO external CDN URLs (`<link rel="icon" href="data:,">`).
  - Identical Y-up normalized camera + shared `1024x1 RGBA32F` `u_obj_state_tex`
    and `1024x1 RGBA8` `u_obj_color_tex` across 3DGS SH2 and Modular Mesh engines.
  - 4K sRGB atlas uploaded as `gl.SRGB8_ALPHA8` (`UNPACK_FLIP_Y_WEBGL = false`)
    with `generateMipmap`, `LINEAR_MIPMAP_LINEAR`, and `EXT_texture_filter_anisotropic`.
  - Quad-dominant wireframe via screen-space `fwidth(v_bary)` suppressing quad diagonals.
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
import io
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
from PIL import Image

STAGE5_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = STAGE5_DIR.parent
STAGE4_DIR = PIPELINE_DIR / "stage4_object_sep"

DEFAULT_MESH_PACK_NPZ = STAGE5_DIR / "intermediate" / "viewer_mesh_pack.npz"
DEFAULT_ATLAS_JPG = STAGE5_DIR / "intermediate" / "atlas_4k_viewer.jpg"
DEFAULT_ATLAS_PNG_FALLBACK = STAGE5_DIR / "atlas_4k_srgb.png"
DEFAULT_S5_MANIFEST = STAGE5_DIR / "stage5_mesh_manifest.json"
DEFAULT_S5_AUDIT = STAGE5_DIR / "stage5_audit_report.json"
DEFAULT_S5_TIMING = STAGE5_DIR / "stage5_pipeline_timing.json"

DEFAULT_S4_NPZ = STAGE4_DIR / "city_segmented_splats.npz"
DEFAULT_S4_MANIFEST = STAGE4_DIR / "objects_manifest.json"
DEFAULT_OUT_HTML = STAGE5_DIR / "lowpoly_city_stage5_modular_viewer.html"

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
    if isinstance(raw_tier, (int, float, np.integer, np.floating)) and not isinstance(raw_tier, bool):
        return ELEV_CODE_TO_NAME.get(int(round(float(raw_tier))), "grounded")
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
    """Generate deterministic distinct RGB uint8 color matching Stage 4 (`obj_0` slate gray)."""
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


def _extract_manifest_objects(manifest_raw: Any) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    if isinstance(manifest_raw, list):
        objs = [x for x in manifest_raw if isinstance(x, dict)]
        root: dict[str, Any] = {}
    elif isinstance(manifest_raw, dict):
        root = manifest_raw
        raw_list = manifest_raw.get("objects")
        if not isinstance(raw_list, list):
            raw_list = manifest_raw.get("object_list")
        if not isinstance(raw_list, list):
            raw_list = manifest_raw.get("items")
        objs = [x for x in raw_list if isinstance(x, dict)] if isinstance(raw_list, list) else []
    else:
        return {}, {}

    by_id: dict[int, dict[str, Any]] = {}
    for entry in objs:
        oid = _to_int(_pick_first_scalar([entry], ("object_id", "obj_id", "id")))
        if oid is not None and 0 <= oid < MAX_OBJECTS:
            by_id[oid] = entry
    return root, by_id


def pack_stage4_splats_npz(
    npz_path: Path,
    max_splats_cap: int = 300_000,
    want_sh_deg: int = 2,
) -> dict[str, Any]:
    """Load `city_segmented_splats.npz`, align to `+Y`-up normalized frame, and Base64-pack GPU buffers."""
    if not npz_path.is_file():
        raise FileNotFoundError(f"Stage 4 segmented NPZ not found: {npz_path}")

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
        raise ValueError(f"Empty Stage 4 NPZ: {npz_path}")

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

    # Exact Stage 4 Y-up normalized alignment:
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

    obj_id_rgba = np.empty((n_packed, 4), dtype=np.uint8)
    obj_id_rgba[:, 0] = (obj_ids_f & 255).astype(np.uint8)
    obj_id_rgba[:, 1] = ((obj_ids_f >> 8) & 255).astype(np.uint8)
    obj_id_rgba[:, 2] = 0
    obj_id_rgba[:, 3] = 255

    align_inv_col_major = np.ascontiguousarray(R_align.T.flatten(order="F"), dtype=np.float32)
    op_med = float(np.median(opacity_f)) if len(opacity_f) else 0.0
    rg_world = np.cbrt(np.maximum(scales_f[:, 0] * scales_f[:, 1] * scales_f[:, 2], 1e-36))
    rg_p50_mm = float(np.median(rg_world) * 1000.0) if len(rg_world) else 0.0

    splat_counts_by_id: dict[int, int] = {}
    splat_centroids_view: dict[int, np.ndarray] = {}
    splat_elev_by_id: dict[int, Any] = {}
    u_oids, u_counts = np.unique(obj_ids_f, return_counts=True)
    for oid_val, cnt_val in zip(u_oids.tolist(), u_counts.tolist()):
        oid_i = int(oid_val)
        m = obj_ids_f == oid_i
        splat_counts_by_id[oid_i] = int(cnt_val)
        splat_centroids_view[oid_i] = np.median(pos_view[m].astype(np.float64), axis=0)
        if npz_elev_f is not None:
            splat_elev_by_id[oid_i] = npz_elev_f[m][0]

    splat_pack = {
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
        },
        "b64Pos": base64.b64encode(np.ascontiguousarray(pos_view, dtype="<f4").tobytes()).decode("ascii"),
        "b64Cov": base64.b64encode(np.ascontiguousarray(c6_fp16).tobytes()).decode("ascii"),
        "b64Rgba": base64.b64encode(np.ascontiguousarray(rgba_u8).tobytes()).decode("ascii"),
        "b64ObjId": base64.b64encode(np.ascontiguousarray(obj_id_rgba).tobytes()).decode("ascii"),
        "b64Sh1": b64_sh1,
        "b64Sh2": b64_sh2,
    }
    return {
        "pack": splat_pack,
        "pos_view": pos_view,
        "obj_ids": obj_ids_f,
        "R_align": R_align,
        "center_world": center_world,
        "norm_scale": norm_scale,
        "splat_counts_by_id": splat_counts_by_id,
        "splat_centroids_view": splat_centroids_view,
        "splat_elev_by_id": splat_elev_by_id,
    }


def _recompute_clean_vertex_normals(verts: np.ndarray, faces: np.ndarray, raw_nrm: np.ndarray) -> np.ndarray:
    """Keep finite normalized `raw_nrm`, replacing degenerate normals with area-weighted face normals."""
    nrm = np.asarray(raw_nrm, dtype=np.float32).copy()
    bad = ~np.all(np.isfinite(nrm), axis=1)
    lens = np.linalg.norm(nrm, axis=1, keepdims=True)
    bad |= lens[:, 0] < 1e-6

    if np.any(bad) and len(faces) > 0:
        acc = np.zeros_like(verts, dtype=np.float64)
        v0 = verts[faces[:, 0]].astype(np.float64)
        v1 = verts[faces[:, 1]].astype(np.float64)
        v2 = verts[faces[:, 2]].astype(np.float64)
        fn = np.cross(v1 - v0, v2 - v0)
        np.add.at(acc, faces[:, 0], fn)
        np.add.at(acc, faces[:, 1], fn)
        np.add.at(acc, faces[:, 2], fn)
        acc_len = np.linalg.norm(acc, axis=1, keepdims=True)
        good_acc = bad & (acc_len[:, 0] > 1e-8)
        nrm[good_acc] = (acc[good_acc] / acc_len[good_acc]).astype(np.float32)
        still_bad = bad & ~(acc_len[:, 0] > 1e-8)
        nrm[still_bad] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        lens = np.linalg.norm(nrm, axis=1, keepdims=True)

    nrm /= np.maximum(lens, 1e-6)
    return nrm


def _align_mesh_to_splat_view_space(
    verts_yup: np.ndarray,
    obj_centroids_yup: np.ndarray,
    splat_pos_view: np.ndarray,
    R_align: np.ndarray,
    center_world: np.ndarray,
    norm_scale: float,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Ensure mesh `verts_yup` & `obj_centroids_yup` sit in exact Stage 4 normalized view space."""
    if len(verts_yup) == 0 or len(splat_pos_view) == 0:
        return verts_yup.astype(np.float32), obj_centroids_yup.astype(np.float32), "as_is"

    v64 = verts_yup.astype(np.float64)
    sp64 = splat_pos_view.astype(np.float64)

    m_p02 = np.percentile(v64, 2.0, axis=0)
    m_p98 = np.percentile(v64, 98.0, axis=0)
    m_ctr = 0.5 * (m_p02 + m_p98)
    m_span = float(np.max(m_p98 - m_p02))

    s_p02 = np.percentile(sp64, 2.0, axis=0)
    s_p98 = np.percentile(sp64, 98.0, axis=0)
    s_ctr = 0.5 * (s_p02 + s_p98)
    s_span = float(np.max(s_p98 - s_p02))

    center_yup = center_world @ R_align.T
    v_norm_ctr = (m_ctr - center_yup) * float(norm_scale)
    v_norm_span = m_span * float(norm_scale)

    err_as_is = float(np.linalg.norm(m_ctr - s_ctr)) + abs(m_span - s_span)
    err_norm = float(np.linalg.norm(v_norm_ctr - s_ctr)) + abs(v_norm_span - s_span)

    if err_norm + 1e-3 < err_as_is and abs(norm_scale - 1.0) > 1e-3:
        verts_out = ((v64 - center_yup[None, :]) * float(norm_scale)).astype(np.float32)
        if len(obj_centroids_yup) > 0:
            cent_out = ((obj_centroids_yup.astype(np.float64) - center_yup[None, :]) * float(norm_scale)).astype(np.float32)
        else:
            cent_out = obj_centroids_yup.astype(np.float32)
        return verts_out, cent_out, "normalized_from_raw_yup"

    return verts_yup.astype(np.float32), obj_centroids_yup.astype(np.float32), "already_normalized_yup"


def pack_stage5_mesh_npz(
    mesh_npz_path: Path,
    splat_info: dict[str, Any],
) -> dict[str, Any]:
    """Load `viewer_mesh_pack.npz`, align to Stage 4 Y-up frame, and pack compact unindexed corner buffers."""
    if not mesh_npz_path.is_file():
        raise FileNotFoundError(f"Stage 5 viewer_mesh_pack.npz not found: {mesh_npz_path}")

    with np.load(str(mesh_npz_path), allow_pickle=True) as d:
        keys = set(d.files)
        verts_raw = np.asarray(d["verts_yup"], dtype=np.float32)
        normals_raw = np.asarray(d["normals_yup"], dtype=np.float32) if "normals_yup" in keys else np.zeros_like(verts_raw)
        uvs_raw = np.asarray(d["uvs"], dtype=np.float32) if "uvs" in keys else np.zeros((len(verts_raw), 2), dtype=np.float32)
        faces = np.asarray(d["faces"], dtype=np.int32).reshape(-1, 3)
        face_obj_id = np.asarray(d["face_obj_id"], dtype=np.int32).reshape(-1)
        if "tri_quad_edge_mask" in keys:
            edge_mask = np.asarray(d["tri_quad_edge_mask"], dtype=np.uint8).reshape(-1, 3)
        else:
            edge_mask = np.ones((len(faces), 3), dtype=np.uint8)

        obj_ids = np.asarray(d["obj_ids"], dtype=np.int32).reshape(-1) if "obj_ids" in keys else np.array([], dtype=np.int32)
        obj_centroids = (
            np.asarray(d["obj_centroids_yup"], dtype=np.float32).reshape(-1, 3)
            if "obj_centroids_yup" in keys
            else np.zeros((len(obj_ids), 3), dtype=np.float32)
        )
        obj_tiers = (
            np.asarray(d["obj_tiers"], dtype=np.int32).reshape(-1)
            if "obj_tiers" in keys
            else np.ones(len(obj_ids), dtype=np.int32)
        )
        obj_tri_counts = (
            np.asarray(d["obj_tri_counts"], dtype=np.int32).reshape(-1)
            if "obj_tri_counts" in keys
            else np.zeros(len(obj_ids), dtype=np.int32)
        )
        obj_quad_counts = (
            np.asarray(d["obj_quad_counts"], dtype=np.int32).reshape(-1)
            if "obj_quad_counts" in keys
            else np.zeros(len(obj_ids), dtype=np.int32)
        )
        obj_res_tri_counts = (
            np.asarray(d["obj_res_tri_counts"], dtype=np.int32).reshape(-1)
            if "obj_res_tri_counts" in keys
            else np.zeros(len(obj_ids), dtype=np.int32)
        )
        obj_bottom_capped = (
            np.asarray(d["obj_bottom_capped"], dtype=np.uint8).reshape(-1)
            if "obj_bottom_capped" in keys
            else np.zeros(len(obj_ids), dtype=np.uint8)
        )
        if "obj_labels" in keys:
            raw_labels = d["obj_labels"].tolist()
            obj_labels = [
                lbl.decode("utf-8", errors="replace") if isinstance(lbl, (bytes, np.bytes_)) else str(lbl)
                for lbl in raw_labels
            ]
        else:
            obj_labels = [f"Object #{int(oid)}" if int(oid) > 0 else "Base Support" for oid in obj_ids]

    verts_view, centroids_view, space_mode = _align_mesh_to_splat_view_space(
        verts_yup=verts_raw,
        obj_centroids_yup=obj_centroids,
        splat_pos_view=splat_info["pos_view"],
        R_align=splat_info["R_align"],
        center_world=splat_info["center_world"],
        norm_scale=splat_info["norm_scale"],
    )
    normals_clean = _recompute_clean_vertex_normals(verts_view, faces, normals_raw)

    n_verts = int(len(verts_view))
    n_faces = int(len(faces))
    n_corners = n_faces * 3

    if n_faces > 0:
        valid_faces = np.all((faces >= 0) & (faces < n_verts), axis=1)
        if not np.all(valid_faces):
            faces = faces[valid_faces]
            face_obj_id = face_obj_id[valid_faces]
            edge_mask = edge_mask[valid_faces]
            n_faces = int(len(faces))
            n_corners = n_faces * 3

    if n_faces > 0:
        tri_pos = np.ascontiguousarray(verts_view[faces].reshape(n_corners, 3), dtype="<f4")
        tri_nrm_f = normals_clean[faces].reshape(n_corners, 3)
        tri_nrm_i16 = np.ascontiguousarray(
            np.clip(np.rint(tri_nrm_f * 32767.0), -32767, 32767), dtype="<i2"
        )
        tri_uv_f = np.nan_to_num(uvs_raw[faces].reshape(n_corners, 2), nan=0.0, posinf=1.0, neginf=0.0)
        tri_uv_u16 = np.ascontiguousarray(
            np.clip(np.rint(np.clip(tri_uv_f, 0.0, 1.0) * 65535.0), 0, 65535), dtype="<u2"
        )

        tri_oid_u16 = np.repeat(np.clip(face_obj_id, 0, MAX_OBJECTS - 1).astype("<u2"), 3)
        bary_idx = np.tile(np.array([0, 1, 2], dtype=np.uint16), n_faces)
        m0 = (edge_mask[:, 0] > 0).astype(np.uint16)
        m1 = (edge_mask[:, 1] > 0).astype(np.uint16)
        m2 = (edge_mask[:, 2] > 0).astype(np.uint16)
        edge_bits_face = m0 | (m1 << 1) | (m2 << 2)
        edge_bits_corner = np.repeat(edge_bits_face, 3)

        tri_meta_u16 = np.empty((n_corners, 2), dtype="<u2")
        tri_meta_u16[:, 0] = tri_oid_u16
        tri_meta_u16[:, 1] = bary_idx | (edge_bits_corner << 2)
    else:
        tri_pos = np.zeros((0, 3), dtype="<f4")
        tri_nrm_i16 = np.zeros((0, 3), dtype="<i2")
        tri_uv_u16 = np.zeros((0, 2), dtype="<u2")
        tri_meta_u16 = np.zeros((0, 2), dtype="<u2")

    mesh_stats_by_id: dict[int, dict[str, Any]] = {}
    for idx in range(len(obj_ids)):
        oid = int(obj_ids[idx])
        if oid < 0 or oid >= MAX_OBJECTS:
            continue
        c_vec = centroids_view[idx] if idx < len(centroids_view) else np.zeros(3, dtype=np.float32)
        mesh_stats_by_id[oid] = {
            "id": oid,
            "label": obj_labels[idx] if idx < len(obj_labels) else (f"Object #{oid}" if oid > 0 else "Base Support"),
            "tier_code": int(obj_tiers[idx]) if idx < len(obj_tiers) else (0 if oid == 0 else 1),
            "tri_count": int(obj_tri_counts[idx]) if idx < len(obj_tri_counts) else int(np.sum(face_obj_id == oid)),
            "quad_count": int(obj_quad_counts[idx]) if idx < len(obj_quad_counts) else 0,
            "res_tri_count": int(obj_res_tri_counts[idx]) if idx < len(obj_res_tri_counts) else 0,
            "bottom_capped": bool(int(obj_bottom_capped[idx]) > 0) if idx < len(obj_bottom_capped) else False,
            "centroid_view": c_vec.astype(np.float64),
        }

    # Backfill any face_obj_id missing from obj_ids array
    for oid_val in np.unique(face_obj_id).tolist():
        oid = int(oid_val)
        if 0 <= oid < MAX_OBJECTS and oid not in mesh_stats_by_id:
            fmask = face_obj_id == oid
            v_idx = np.unique(faces[fmask])
            c_vec = np.mean(verts_view[v_idx], axis=0) if len(v_idx) else np.zeros(3, dtype=np.float32)
            mesh_stats_by_id[oid] = {
                "id": oid,
                "label": "Base Support" if oid == 0 else f"Object #{oid}",
                "tier_code": 0 if oid == 0 else 1,
                "tri_count": int(np.sum(fmask)),
                "quad_count": 0,
                "res_tri_count": int(np.sum(fmask)),
                "bottom_capped": False,
                "centroid_view": c_vec.astype(np.float64),
            }

    mesh_pack = {
        "meta": {
            "npzName": mesh_npz_path.name,
            "vertexCount": n_verts,
            "triCount": n_faces,
            "cornerCount": n_corners,
            "quadCount": int(sum(v["quad_count"] for v in mesh_stats_by_id.values())),
            "resTriCount": int(sum(v["res_tri_count"] for v in mesh_stats_by_id.values())),
            "alignSpaceMode": space_mode,
            "rawBufferBytes": int(tri_pos.nbytes + tri_nrm_i16.nbytes + tri_uv_u16.nbytes + tri_meta_u16.nbytes),
        },
        "b64Pos": base64.b64encode(tri_pos.tobytes()).decode("ascii"),
        "b64Nrm": base64.b64encode(tri_nrm_i16.tobytes()).decode("ascii"),
        "b64Uv": base64.b64encode(tri_uv_u16.tobytes()).decode("ascii"),
        "b64Meta": base64.b64encode(tri_meta_u16.tobytes()).decode("ascii"),
    }
    return {
        "pack": mesh_pack,
        "verts_view": verts_view,
        "mesh_stats_by_id": mesh_stats_by_id,
    }


def _sniff_image_mime_and_size(img_bytes: bytes) -> tuple[str, int, int]:
    mime = "image/jpeg"
    w, h = 0, 0
    if img_bytes[:8] == b"\x89PNG\r\n\x1a\n" and len(img_bytes) >= 24:
        mime = "image/png"
        w, h = struct.unpack(">II", img_bytes[16:24])
    elif img_bytes[:3] == b"\xff\xd8\xff":
        mime = "image/jpeg"
        pos = 2
        while pos + 9 < len(img_bytes):
            if img_bytes[pos] != 0xFF:
                break
            marker = img_bytes[pos + 1]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3):
                h, w = struct.unpack(">HH", img_bytes[pos + 5 : pos + 9])
                break
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                pos += 2
                continue
            seg_len = struct.unpack(">H", img_bytes[pos + 2 : pos + 4])[0]
            pos += 2 + seg_len
    return mime, int(w), int(h)


def load_atlas_data_uri(atlas_jpg: Path, atlas_png_fallback: Path) -> dict[str, Any]:
    """Load 4K viewer atlas JPEG (or fallback PNG) as inline data URI."""
    src_path: Path | None = None
    if atlas_jpg.is_file() and atlas_jpg.stat().st_size > 0:
        src_path = atlas_jpg
    elif atlas_png_fallback.is_file() and atlas_png_fallback.stat().st_size > 0:
        src_path = atlas_png_fallback
    else:
        raise FileNotFoundError(
            f"Missing 4K atlas texture: neither {atlas_jpg} nor {atlas_png_fallback} exists."
        )

    raw_bytes = src_path.read_bytes()
    mime, w, h = _sniff_image_mime_and_size(raw_bytes)

    # Keep total single-file HTML compact (< 35 MB) if fallback PNG is oversized.
    if mime == "image/png" and len(raw_bytes) > 6_000_000:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            rgb_im = im.convert("RGB")
            w, h = rgb_im.size
            buf = io.BytesIO()
            rgb_im.save(buf, format="JPEG", quality=92, optimize=True)
            raw_bytes = buf.getvalue()
            mime = "image/jpeg"

    if w <= 0 or h <= 0:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            w, h = im.size

    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return {
        "fileName": src_path.name,
        "mime": mime,
        "width": int(w),
        "height": int(h),
        "bytes": int(len(raw_bytes)),
        "dataUri": f"data:{mime};base64,{b64}",
    }


def build_unified_objects_and_presets(
    splat_info: dict[str, Any],
    mesh_info: dict[str, Any],
    s4_manifest_raw: Any,
    s5_manifest_raw: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], float]:
    """Merge Stage 4 + Stage 5 object metadata, unified explode vectors, and calibrated camera presets."""
    _, s4_by_id = _extract_manifest_objects(s4_manifest_raw)
    _, s5_by_id = _extract_manifest_objects(s5_manifest_raw)

    mesh_by_id = mesh_info["mesh_stats_by_id"]
    splat_counts = splat_info["splat_counts_by_id"]
    splat_centroids = splat_info["splat_centroids_view"]
    splat_elev = splat_info["splat_elev_by_id"]

    pos_view64 = splat_info["pos_view"].astype(np.float64)
    verts_view64 = mesh_info["verts_view"].astype(np.float64)
    ref_pts = verts_view64 if len(verts_view64) > 0 else pos_view64

    p02_all = np.percentile(ref_pts, 2.0, axis=0)
    p98_all = np.percentile(ref_pts, 98.0, axis=0)
    d_xz_view = max(float(p98_all[0] - p02_all[0]), float(p98_all[2] - p02_all[2]), 1e-3)
    xz_center = np.array(
        [0.5 * (p02_all[0] + p98_all[0]), 0.5 * (p02_all[2] + p98_all[2])],
        dtype=np.float64,
    )

    all_ids = sorted(
        set(mesh_by_id.keys())
        | set(splat_counts.keys())
        | set(s5_by_id.keys())
        | set(s4_by_id.keys())
    )

    objects_meta: list[dict[str, Any]] = []
    for oid in all_ids:
        m_entry = mesh_by_id.get(oid, {})
        s5_entry = s5_by_id.get(oid, {})
        s4_entry = s4_by_id.get(oid, {})

        tri_count = int(m_entry.get("tri_count", _to_int(_pick_first_scalar([s5_entry], ("tri_count", "tris", "n_tris"))) or 0))
        quad_count = int(m_entry.get("quad_count", _to_int(_pick_first_scalar([s5_entry], ("quad_count", "quads", "n_quads"))) or 0))
        res_tri_count = int(m_entry.get("res_tri_count", _to_int(_pick_first_scalar([s5_entry], ("res_tri_count", "residual_tris"))) or 0))
        bottom_capped = bool(m_entry.get("bottom_capped", bool(_pick_first_scalar([s5_entry], ("bottom_capped", "is_capped")))))

        splat_count = int(
            splat_counts.get(oid)
            or _to_int(_pick_first_scalar([s4_entry], ("splat_count", "n_splats", "num_splats")))
            or 0
        )
        if tri_count == 0 and splat_count == 0:
            continue

        raw_tier = m_entry.get("tier_code")
        if raw_tier is None:
            raw_tier = _pick_first_scalar([s5_entry, s4_entry], ("elevation_tier", "tier", "elevation_class", "elevation"))
        if raw_tier is None and oid in splat_elev:
            raw_tier = splat_elev[oid]
        tier = _normalize_tier_name(raw_tier, oid)

        c_view: np.ndarray | None = m_entry.get("centroid_view")
        if c_view is None or not np.all(np.isfinite(c_view)):
            c_view = splat_centroids.get(oid)
        if c_view is None or not np.all(np.isfinite(c_view)):
            c_view = np.zeros(3, dtype=np.float64)

        if oid == 0 or tier == "support":
            explode_vec = [0.0, 0.0, 0.0]
        else:
            rx = float(c_view[0] - xz_center[0])
            rz = float(c_view[2] - xz_center[1])
            r_xz = math.hypot(rx, rz)
            if r_xz > 1e-4 * d_xz_view:
                ux, uz = rx / r_xz, rz / r_xz
            else:
                ang = float(oid) * 2.399963229728653
                ux, uz = math.cos(ang), math.sin(ang)
            r_mag = (0.12 + 0.14 * min(1.0, r_xz / (0.5 * d_xz_view))) * d_xz_view
            y_mag = (0.22 if tier == "elevated" else 0.11) * d_xz_view
            explode_vec = [
                round(ux * r_mag, 5),
                round(y_mag, 5),
                round(uz * r_mag, 5),
            ]

        raw_label = m_entry.get("label") or _pick_first_scalar([s5_entry, s4_entry], ("label", "name", "tag"))
        label = str(raw_label).strip() if raw_label else ("Base Support" if oid == 0 else f"Object #{oid}")
        r_col, g_col, b_col = deterministic_object_color_rgb(oid)

        objects_meta.append(
            {
                "id": int(oid),
                "label": label,
                "tier": tier,
                "elevCode": int(ELEV_NAME_TO_CODE.get(tier, 1)),
                "triCount": int(tri_count),
                "quadCount": int(quad_count),
                "resTriCount": int(res_tri_count),
                "bottomCapped": bool(bottom_capped),
                "splatCount": int(splat_count),
                "colorRgb": [r_col, g_col, b_col],
                "centroidView": [round(float(v), 4) for v in c_view],
                "explodeVec": explode_vec,
            }
        )

    # Calibrated Y-up camera presets identical to Stage 4 + Bottom-Cap preset
    lo = np.percentile(ref_pts, 2.0, axis=0)
    hi = np.percentile(ref_pts, 98.0, axis=0)
    full_center = 0.5 * (lo + hi)
    radius = float(max(np.linalg.norm(hi - lo) * 0.5, 1.0))

    fg_splat_mask = splat_info["obj_ids"] > 0
    fg_pts = pos_view64[fg_splat_mask] if np.any(fg_splat_mask) else ref_pts
    fg_lo = np.percentile(fg_pts, 2.0, axis=0)
    fg_hi = np.percentile(fg_pts, 98.0, axis=0)
    fg_center = 0.5 * (fg_lo + fg_hi)
    fg_radius = float(max(np.linalg.norm(fg_hi - fg_lo) * 0.5, 0.45 * radius))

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
            "label": "Street Close-Up",
            "target": [round(float(v), 4) for v in fg_center],
            "azim": -0.96,
            "elev": 0.24,
            "dist": round(radius * 0.58, 4),
            "fovY": 36.0,
        },
        "bottomcap": {
            "label": "Bottom-Cap",
            "target": [round(float(v), 4) for v in fg_center],
            "azim": 0.62,
            "elev": -0.58,
            "dist": round(fg_radius * 1.48, 4),
            "fovY": 42.0,
        },
    }
    bounds = {
        "center": [round(float(v), 4) for v in full_center],
        "radius": round(float(radius), 4),
        "dXzView": round(float(d_xz_view), 4),
    }
    return objects_meta, presets, bounds, d_xz_view


def extract_stage5_metrics(
    s5_manifest_raw: Any,
    s5_audit_raw: Any,
    s5_timing_raw: Any,
    objects_meta: list[dict[str, Any]],
    mesh_meta: dict[str, Any],
    splat_meta: dict[str, Any],
    atlas_info: dict[str, Any],
) -> dict[str, Any]:
    """Extract verified Stage 5 + Stage 4 metrics with zero `--`, `N/A`, or `TBD` placeholders."""
    s5_man = s5_manifest_raw if isinstance(s5_manifest_raw, dict) else {}
    s5_aud = s5_audit_raw if isinstance(s5_audit_raw, dict) else {}
    s5_tim = s5_timing_raw if isinstance(s5_timing_raw, dict) else {}

    man_sum = _pick_subdict(s5_man, ("summary", "mesh_summary", "totals"))
    aud_sum = _pick_subdict(s5_aud, ("summary", "metrics", "mesh_audit"))
    cands = [aud_sum, s5_aud, man_sum, s5_man]

    total_tris = _to_int(_pick_first_scalar(cands, ("total_tris", "tri_count", "n_tris", "faces_total")))
    if total_tris is None or total_tris <= 0:
        total_tris = int(mesh_meta.get("triCount") or 0)

    total_verts = _to_int(_pick_first_scalar(cands, ("total_verts", "vertex_count", "n_verts", "verts_total")))
    if total_verts is None or total_verts <= 0:
        total_verts = int(mesh_meta.get("vertexCount") or 0)

    total_quads = _to_int(_pick_first_scalar(cands, ("total_quads", "quad_count", "n_quads")))
    if total_quads is None:
        total_quads = int(mesh_meta.get("quadCount") or sum(int(o["quadCount"]) for o in objects_meta))

    total_res_tris = _to_int(_pick_first_scalar(cands, ("total_res_tris", "residual_tris", "res_tri_count")))
    if total_res_tris is None:
        total_res_tris = int(mesh_meta.get("resTriCount") or sum(int(o["resTriCount"]) for o in objects_meta))

    n_objects_total = len(objects_meta)
    n_fg_objects = sum(1 for o in objects_meta if o["id"] > 0)
    capped_objects = sum(1 for o in objects_meta if o["bottomCapped"])
    grounded_objs = sum(1 for o in objects_meta if o["id"] > 0 and o["tier"] == "grounded")
    elevated_objs = sum(1 for o in objects_meta if o["id"] > 0 and o["tier"] == "elevated")

    quad_pct = round((2.0 * total_quads / max(total_tris, 1)) * 100.0, 1) if total_tris > 0 else 0.0

    runtime_s = _to_float(
        _pick_first_scalar(
            [s5_tim, s5_man, s5_aud],
            ("total_elapsed_s", "total_s", "pipeline_total_s", "wall_seconds", "elapsed_s", "elapsed_sec", "runtime_s"),
        )
    )
    if runtime_s is None and isinstance(s5_tim.get("stages"), dict):
        vals = [v for v in (_to_float(x) for x in s5_tim["stages"].values()) if v is not None]
        if vals:
            runtime_s = float(sum(vals))
    if runtime_s is None and isinstance(s5_tim.get("steps"), list):
        vals = [v for v in (_to_float(st.get("elapsed_s")) for st in s5_tim["steps"] if isinstance(st, dict)) if v is not None]
        if vals:
            runtime_s = float(sum(vals))
    runtime_text = f"{runtime_s:.2f}s" if runtime_s is not None else "Chưa chạy"

    return {
        "totalTris": int(total_tris),
        "totalVerts": int(total_verts),
        "totalQuads": int(total_quads),
        "totalResTris": int(total_res_tris),
        "quadPct": float(quad_pct),
        "totalObjects": int(n_objects_total),
        "fgObjects": int(n_fg_objects),
        "groundedObjects": int(grounded_objs),
        "elevatedObjects": int(elevated_objs),
        "cappedObjects": int(capped_objects),
        "totalSplats": int(splat_meta.get("rawSplats") or splat_meta.get("packedSplats") or 0),
        "packedSplats": int(splat_meta.get("packedSplats") or 0),
        "shDegree": int(splat_meta.get("shDegree") or 0),
        "covScale": float(splat_meta.get("covScale") or 1.0),
        "atlasWidth": int(atlas_info.get("width") or 0),
        "atlasHeight": int(atlas_info.get("height") or 0),
        "atlasBytes": int(atlas_info.get("bytes") or 0),
        "runtimeSec": round(runtime_s, 3) if runtime_s is not None else None,
        "runtimeText": runtime_text,
    }


def _safe_json_for_html(obj: Any) -> str:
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
    --bg-dark: #0b1018;
    --hud-light: rgba(248, 250, 252, 0.92);
    --hud-dark: rgba(11, 16, 26, 0.90);
    --card-light: rgba(241, 245, 249, 0.90);
    --card-dark: rgba(18, 26, 42, 0.76);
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
    top: 8px;
    left: 50%;
    transform: translateX(-50%);
    z-index: 25;
    display: flex;
    flex-wrap: nowrap;
    align-items: center;
    gap: 3px;
    padding: 4px 8px;
    background: var(--hud-bg);
    backdrop-filter: blur(12px);
    border: 1px solid var(--border);
    border-radius: 999px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.36);
    max-width: calc(100dvw - 16px);
    overflow-x: auto;
    user-select: none;
  }
  .bar-sep {
    width: 1px;
    height: 16px;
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
    padding: 4px 7px;
    font-size: 10.3px;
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
  .top-select {
    appearance: auto;
    border: 1px solid var(--border);
    background: var(--btn-bg);
    color: var(--text);
    border-radius: 999px;
    padding: 3px 6px;
    font-size: 10.3px;
    font-weight: 600;
    flex-shrink: 0;
    cursor: pointer;
  }
  .top-explode-wrap {
    display: flex;
    align-items: center;
    gap: 4px;
    padding: 0 4px;
    flex-shrink: 0;
  }
  .top-explode-lbl {
    font-size: 10px;
    font-weight: 600;
    color: var(--muted);
    white-space: nowrap;
  }
  .top-explode-val {
    font-size: 10px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    color: var(--accent-hi);
    min-width: 24px;
    text-align: right;
  }
  .top-fps {
    font-size: 10.3px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    color: var(--green);
    white-space: nowrap;
    flex-shrink: 0;
    padding: 0 4px 0 2px;
  }
  .top-pill:focus-visible,
  .top-select:focus-visible,
  .ctrl-btn:focus-visible,
  .hud-collapse-btn:focus-visible,
  .obj-eye-btn:focus-visible {
    outline: 2px solid var(--cyan);
    outline-offset: 2px;
  }

  input[type="range"].styled-range {
    --slider-track-size: 5px;
    --slider-thumb-size: 13px;
    --slider-track-color: rgba(148, 163, 184, 0.35);
    --slider-fill-color: var(--accent);
    --slider-thumb-color: var(--accent);
    --attr-min: 0;
    --attr-max: 1;
    --control-value: 0;
    --slider-progress: calc(progress(var(--control-value), var(--attr-min), var(--attr-max)) * 100%);
    appearance: none;
    width: 100%;
    height: 18px;
    margin: 0;
    padding: 0;
    border: 0;
    background: transparent;
    cursor: pointer;
  }
  input[type="range"].styled-range.compact-range {
    width: 62px;
    flex-shrink: 0;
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

  .hud-panel {
    position: fixed;
    top: 52px;
    left: 10px;
    z-index: 20;
    width: 284px;
    max-width: min(284px, calc(100dvw - 20px));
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
    padding: 7px 10px;
    border-bottom: 1px solid var(--border);
    user-select: none;
  }
  .hud-title {
    margin: 0;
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
    max-height: calc(100dvh - 102px);
    overflow-y: auto;
    scrollbar-gutter: stable;
    overscroll-behavior: contain;
    scrollbar-width: auto;
    scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);
  }
  .hud-sub {
    font-size: 9.7px;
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
    font-size: 8.3px;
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
    font-size: 9.5px;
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
    font-size: 9.8px;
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

  .search-box {
    width: 100%;
    border: 1px solid var(--border);
    background: var(--card-bg);
    color: var(--text);
    border-radius: 6px;
    padding: 4px 7px;
    font-size: 10.2px;
  }
  .search-box:focus-visible {
    outline: 2px solid var(--cyan);
    outline-offset: 1px;
  }

  .obj-list {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    max-height: 206px;
    overflow-y: auto;
    padding: 3px;
    display: flex;
    flex-direction: column;
    gap: 3px;
  }
  .obj-row {
    display: flex;
    flex-direction: column;
    gap: 2px;
    padding: 4px 6px;
    border-radius: 6px;
    border: 1px solid transparent;
    cursor: pointer;
    user-select: none;
    transition: background 0.12s ease, border-color 0.12s ease, opacity 0.12s ease;
  }
  .obj-row:hover { background: var(--btn-hover); }
  .obj-row.isolated {
    background: rgba(245, 183, 0, 0.18);
    border-color: var(--accent);
  }
  .obj-row.hidden-obj { opacity: 0.45; }
  .obj-row-top {
    display: flex;
    align-items: center;
    gap: 5px;
    min-width: 0;
  }
  .obj-row-sub {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 4px;
    padding-left: 15px;
    font-size: 9.0px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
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
    font-size: 9.8px;
    color: var(--text);
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }
  .obj-label {
    font-size: 9.8px;
    color: var(--text);
    min-width: 0;
    flex: 1 1 auto;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .obj-badge {
    font-size: 8.0px;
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
  .cap-pill {
    font-size: 8.0px;
    font-weight: 700;
    padding: 0 4px;
    border-radius: 4px;
    border: 1px solid var(--border);
    white-space: nowrap;
  }
  .cap-pill.capped { color: var(--green); border-color: rgba(52, 211, 153, 0.40); }
  .cap-pill.open { color: var(--muted); }
  .obj-eye-btn {
    appearance: none;
    border: 1px solid var(--border);
    background: var(--btn-bg);
    color: var(--text);
    border-radius: 4px;
    width: 21px;
    height: 17px;
    padding: 0;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    flex-shrink: 0;
  }
  .obj-eye-btn:hover { border-color: var(--accent); }
  .obj-eye-btn.off { color: var(--muted); }

  .slider-block {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 5px 8px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .slider-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 9.8px;
  }
  .slider-val {
    font-weight: 700;
    color: var(--accent-hi);
    font-variant-numeric: tabular-nums;
  }

  .hud-foot {
    display: flex;
    justify-content: space-between;
    font-size: 9.2px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .hint {
    font-size: 9.0px;
    color: var(--muted);
    line-height: 1.35;
  }

  #splitHandle {
    position: fixed;
    top: 46px;
    bottom: 0;
    left: 50%;
    width: 2px;
    transform: translateX(-1px);
    background: linear-gradient(to bottom, rgba(56, 189, 248, 0.65), rgba(255, 255, 255, 0.96) 50%, rgba(52, 211, 153, 0.65));
    z-index: 18;
    cursor: ew-resize;
    box-shadow: 0 0 12px rgba(56, 189, 248, 0.55);
  }
  #splitKnob {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    padding: 5px 9px;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.94);
    border: 2px solid var(--accent);
    color: #fffbeb;
    font-size: 10.5px;
    font-weight: 700;
    white-space: nowrap;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.6);
  }
  .side-badge {
    position: fixed;
    bottom: 14px;
    z-index: 17;
    padding: 4px 10px;
    border-radius: 8px;
    background: var(--hud-bg);
    backdrop-filter: blur(8px);
    font-size: 10.4px;
    font-weight: 700;
    pointer-events: none;
    border: 1px solid var(--border);
  }
  #badgeLeft { left: 306px; color: var(--cyan); border-color: rgba(56, 189, 248, 0.50); }
  #badgeRight { right: 14px; color: var(--green); border-color: rgba(52, 211, 153, 0.50); }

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

<div id="splitHandle" tabindex="0" role="slider" aria-label="Split curtain between 3DGS and Mesh" aria-valuemin="2" aria-valuemax="98" aria-valuenow="50" hidden>
  <div id="splitKnob">&#8644; 50% | 50%</div>
</div>
<div class="side-badge" id="badgeLeft" hidden>&#9668; Stage 4: 3DGS SH2</div>
<div class="side-badge" id="badgeRight" hidden>Stage 5: Modular Mesh &#9658;</div>

<div class="top-bar" role="toolbar" aria-label="Stage 5 View Modes, Shading, Filters, and Camera Presets">
  <button type="button" class="top-pill active" data-viewmode="mesh">Mesh</button>
  <button type="button" class="top-pill" data-viewmode="wire">Wire</button>
  <button type="button" class="top-pill" data-viewmode="splat">Splat</button>
  <button type="button" class="top-pill" data-viewmode="split">Split</button>
  <span class="bar-sep" aria-hidden="true"></span>
  <select id="shadingSelect" class="top-select" aria-label="Mesh Shading Mode">
    <option value="textured">Textured 4K</option>
    <option value="clay">MatCap Clay</option>
    <option value="objid">Object IDs</option>
  </select>
  <button type="button" class="top-pill" id="topWireToggle" aria-pressed="false">Quad Wire</button>
  <div class="top-explode-wrap">
    <label class="top-explode-lbl" for="explodeSlider">Explode</label>
    <input type="range" class="styled-range compact-range" id="explodeSlider" min="0.00" max="1.00" step="0.01" value="0.00" aria-label="Explode factor">
    <span class="top-explode-val" id="explodeVal">0.00</span>
  </div>
  <span class="bar-sep" aria-hidden="true"></span>
  <button type="button" class="top-pill active" data-filter="all">All</button>
  <button type="button" class="top-pill" data-filter="hide_base">Hide Base</button>
  <button type="button" class="top-pill" data-filter="grounded">Grounded</button>
  <button type="button" class="top-pill" data-filter="elevated">Elevated</button>
  <span class="bar-sep" aria-hidden="true"></span>
  <button type="button" class="top-pill active" data-preset="isometric">Isometric</button>
  <button type="button" class="top-pill" data-preset="topdown">Top-Down</button>
  <button type="button" class="top-pill" data-preset="closeup">Street Close-Up</button>
  <button type="button" class="top-pill" data-preset="bottomcap">Bottom-Cap</button>
  <button type="button" class="top-pill" data-preset="reset">Reset</button>
  <span class="bar-sep" aria-hidden="true"></span>
  <span class="top-fps" id="statFps">60 FPS</span>
</div>

<aside class="hud-panel" id="hudPanel">
  <div class="hud-header">
    <h1 class="hud-title" id="hudTitle">Stage 5: Modular City GLB</h1>
    <button class="hud-collapse-btn" id="collapseBtn" type="button" aria-expanded="true">Hide</button>
  </div>
  <div class="hud-body" id="hudBody">
    <div class="hud-sub">Multi-Node PBR Mesh + Quad Wireframe &middot; Synchronized 3DGS SH2 Split</div>

    <div class="stats-grid">
      <div class="stat-box"><div class="stat-k">Mesh Tris</div><div class="stat-v gold" id="kpiTris">0</div></div>
      <div class="stat-box"><div class="stat-k">Quad Faces</div><div class="stat-v hi" id="kpiQuads">0</div></div>
      <div class="stat-box"><div class="stat-k">Objects</div><div class="stat-v cyan" id="kpiObjects">0</div></div>
      <div class="stat-box"><div class="stat-k">3DGS Splats</div><div class="stat-v" id="kpiSplats">0</div></div>
    </div>

    <div class="metrics-card" id="metricsCard"></div>

    <div class="sec-lbl">Wireframe &amp; Studio</div>
    <div class="btn-row">
      <button type="button" class="ctrl-btn active" id="wireModeOverlayBtn">Wire Overlay</button>
      <button type="button" class="ctrl-btn" id="wireModeOnlyBtn">Wire Only</button>
      <button type="button" class="ctrl-btn" id="bgThemeBtn">Dark Studio</button>
      <button type="button" class="ctrl-btn" id="btnSpin">Auto Spin</button>
    </div>

    <div class="sec-lbl">
      <span>Objects</span>
      <span id="objVisSummary" style="color:var(--cyan);font-weight:700;">0 / 0</span>
    </div>
    <search>
      <input type="search" class="search-box" id="objSearchInput" placeholder="Search #id, label, tier..." aria-label="Search objects">
    </search>
    <div class="obj-list" id="objectList" role="list"></div>

    <div class="slider-block">
      <div class="slider-head">
        <label for="splatScaleSlider">3DGS Splat Scale</label>
        <span class="slider-val" id="splatScaleVal">1.00&times;</span>
      </div>
      <input type="range" class="styled-range" id="splatScaleSlider" min="0.20" max="1.50" step="0.05" value="1.00">
    </div>

    <div class="hud-foot">
      <span id="liveStats">0 tris | 0 splats</span>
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
  const SPLAT_PACK = PAYLOAD.splatModel;
  const MESH_PACK = PAYLOAD.meshModel;
  const ATLAS_INFO = PAYLOAD.atlas || {};
  const OBJECTS = PAYLOAD.objects || [];
  const METRICS = PAYLOAD.metrics || {};
  const PRESETS = PAYLOAD.presets || {};
  const MAX_OBJECTS = 1024;

  const canvas = document.getElementById("glCanvas");
  const errBanner = document.getElementById("errBanner");

  function showError(msg) {
    errBanner.textContent = msg;
    errBanner.hidden = false;
  }

  const gl = canvas.getContext("webgl2", {
    antialias: true,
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

  const anisoExt =
    gl.getExtension("EXT_texture_filter_anisotropic") ||
    gl.getExtension("WEBKIT_EXT_texture_filter_anisotropic") ||
    gl.getExtension("MOZ_EXT_texture_filter_anisotropic");
  const maxAniso = anisoExt
    ? Math.min(16, gl.getParameter(anisoExt.MAX_TEXTURE_MAX_ANISOTROPY_EXT) || 4)
    : 1;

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
  vec3 worldPos = posData.xyz + u_explode * objState.xyz;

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
  vUvStd = 3.0 * aCorner;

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
  vec3 finalRgb = (u_color_mode == 1) ? objRgb : rgb;
  vColor = vec4(finalRgb, baseCol.a);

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

  vec2 pxOffset = v1 * (vUvStd.x * sig1) + v2 * (vUvStd.y * sig2);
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

in vec4 vColor;
in vec2 vUvStd;
out vec4 outColor;

void main() {
  float A = -0.5 * dot(vUvStd, vUvStd);
  if (A < -4.5) discard;
  float alpha = min(0.99, vColor.a * exp(A));
  if (alpha < (1.0 / 255.0)) discard;
  outColor = vec4(vColor.rgb * alpha, alpha);
}
`;

  const MESH_VS = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNrm;
layout(location = 2) in vec2 aUv;
layout(location = 3) in uvec2 aMeta;

uniform sampler2D u_obj_state_tex;
uniform mat4 uView;
uniform mat4 uProj;
uniform float u_explode;

out vec3 vWorldPos;
out vec3 vWorldNrm;
out vec2 vUv;
out vec3 vBary;
flat out vec3 vEdgeVis;
flat out int vObjId;

void main() {
  int objId = clamp(int(aMeta.x), 0, 1023);
  vec4 objState = texelFetch(u_obj_state_tex, ivec2(objId, 0), 0);
  if (objState.a < 0.5) {
    vWorldPos = vec3(0.0);
    vWorldNrm = vec3(0.0, 1.0, 0.0);
    vUv = vec2(0.0);
    vBary = vec3(1.0, 0.0, 0.0);
    vEdgeVis = vec3(0.0);
    vObjId = objId;
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  vec3 worldPos = aPos + u_explode * objState.xyz;
  vWorldPos = worldPos;
  vWorldNrm = aNrm;
  vUv = aUv;
  vObjId = objId;

  int metaPacked = int(aMeta.y);
  int cornerIdx = metaPacked % 4;
  int edgeBits = metaPacked / 4;
  int m0 = edgeBits % 2;
  int e1 = edgeBits / 2;
  int m1 = e1 % 2;
  int m2 = (e1 / 2) % 2;

  vBary = cornerIdx == 0 ? vec3(1.0, 0.0, 0.0)
        : (cornerIdx == 1 ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0));
  // edge (0,1)->opposite corner 2 (vBary.z), edge (1,2)->corner 0 (vBary.x), edge (2,0)->corner 1 (vBary.y)
  vEdgeVis = vec3(float(m1), float(m2), float(m0));

  gl_Position = uProj * uView * vec4(worldPos, 1.0);
}
`;

  const MESH_FS = `#version 300 es
precision highp float;
precision highp int;

in vec3 vWorldPos;
in vec3 vWorldNrm;
in vec2 vUv;
in vec3 vBary;
flat in vec3 vEdgeVis;
flat in int vObjId;

uniform sampler2D u_atlas_tex;
uniform sampler2D u_obj_color_tex;
uniform vec3 uCamPos;
uniform int uShadeMode;   // 0=Textured 4K PBR, 1=MatCap Clay, 2=Object IDs
uniform int uWireMode;    // 0=Off, 1=Quad Overlay, 2=Wireframe Only

out vec4 fragColor;

const float PI = 3.14159265359;

vec3 acesToneMap(vec3 x) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float distributionGGX(vec3 N, vec3 H, float roughness) {
  float a = roughness * roughness;
  float a2 = a * a;
  float ndh = max(dot(N, H), 0.0);
  float ndh2 = ndh * ndh;
  float denom = ndh2 * (a2 - 1.0) + 1.0;
  return a2 / max(PI * denom * denom, 1e-6);
}

float geometrySchlickGGX(float ndv, float roughness) {
  float r = roughness + 1.0;
  float k = (r * r) / 8.0;
  return ndv / max(ndv * (1.0 - k) + k, 1e-6);
}

float geometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
  return geometrySchlickGGX(max(dot(N, V), 0.0), roughness) *
         geometrySchlickGGX(max(dot(N, L), 0.0), roughness);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
  return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 fresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
  return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 evalStudioEnv(vec3 dir, float roughness) {
  float up = clamp(0.5 * dir.y + 0.5, 0.0, 1.0);
  vec3 studioDome = mix(vec3(0.14, 0.16, 0.22), vec3(0.58, 0.62, 0.70), up);
  vec3 sb1 = normalize(vec3(0.52, 0.72, 0.46));
  vec3 sb2 = normalize(vec3(-0.74, 0.40, 0.53));
  vec3 sb3 = normalize(vec3(0.05, 0.65, -0.76));
  float p = mix(24.0, 2.2, clamp(roughness, 0.0, 1.0));
  float s1 = pow(max(dot(dir, sb1), 0.0), p) * mix(1.35, 0.25, roughness);
  float s2 = pow(max(dot(dir, sb2), 0.0), p * 0.7) * mix(0.80, 0.18, roughness);
  float s3 = pow(max(dot(dir, sb3), 0.0), p * 0.8) * mix(0.65, 0.14, roughness);
  return studioDome + vec3(1.0, 0.96, 0.90) * s1 + vec3(0.70, 0.84, 1.0) * s2 + vec3(0.95, 0.88, 0.78) * s3;
}

vec3 evalCookTorranceLight(vec3 L, vec3 radiance, vec3 N, vec3 V, vec3 albedo, float metallic, float roughness, vec3 F0) {
  float ndl = max(dot(N, L), 0.0);
  if (ndl <= 0.0) return vec3(0.0);
  vec3 H = normalize(V + L);
  float D = distributionGGX(N, H, roughness);
  float G = geometrySmith(N, V, L, roughness);
  vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
  vec3 spec = (D * G * F) / max(4.0 * max(dot(N, V), 0.0) * ndl, 1e-4);
  vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
  return (kD * albedo / PI + spec) * radiance * ndl;
}

vec3 shadeLightStudioClay(vec3 N, vec3 V) {
  vec3 clayAlbedo = vec3(0.56, 0.54, 0.51);
  float hemi = 0.5 * N.y + 0.5;
  vec3 amb = mix(vec3(0.14, 0.16, 0.20), vec3(0.32, 0.34, 0.38), hemi) * clayAlbedo;

  vec3 L1 = normalize(vec3(0.68, 0.64, 0.36));
  vec3 H1 = normalize(L1 + V);
  float ndl1 = max(dot(N, L1), 0.0);
  float spec1 = pow(max(dot(N, H1), 0.0), 48.0) * 0.22;
  vec3 cKey = vec3(1.00, 0.96, 0.90) * (clayAlbedo * (1.18 * ndl1) + vec3(spec1));

  vec3 L2 = normalize(vec3(-0.78, 0.24, 0.58));
  vec3 cFill = vec3(0.54, 0.70, 0.96) * clayAlbedo * (0.48 * max(dot(N, L2), 0.0));

  vec3 L3 = normalize(vec3(-0.16, 0.62, -0.77));
  float ndl3 = max(dot(N, L3), 0.0);
  float fres = pow(1.0 - max(dot(N, V), 0.0), 3.4) * 0.14;
  vec3 cRim = vec3(1.00, 0.90, 0.76) * (clayAlbedo * (0.34 * ndl3) + vec3(fres));
  return amb + cKey + cFill + cRim;
}

void main() {
  float nLen = length(vWorldNrm);
  vec3 N = nLen > 1e-5 ? (vWorldNrm / nLen) : vec3(0.0, 1.0, 0.0);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(uCamPos - vWorldPos);
  if (dot(N, V) < 0.0) N = -N;

  float wireAlpha = 0.0;
  if (uWireMode > 0) {
    vec3 fw = max(fwidth(vBary), vec3(1e-6));
    vec3 dPx = vBary / fw;
    vec3 dFiltered = mix(vec3(1e5), dPx, step(0.5, vEdgeVis));
    float minEdgePx = min(dFiltered.x, min(dFiltered.y, dFiltered.z));
    wireAlpha = 1.0 - smoothstep(0.65, 1.45, minEdgePx);
  }

  if (uWireMode == 2) {
    float ndv = max(dot(N, V), 0.0);
    vec3 sil = mix(vec3(0.05, 0.07, 0.11), vec3(0.14, 0.18, 0.25), ndv);
    vec3 wireCol = vec3(0.20, 0.88, 0.68);
    fragColor = vec4(mix(sil, wireCol, wireAlpha), 1.0);
    return;
  }

  vec3 srgbOut;
  if (uShadeMode == 2) {
    vec3 objCol = texelFetch(u_obj_color_tex, ivec2(vObjId, 0), 0).rgb;
    float keyShade = max(dot(N, normalize(vec3(0.55, 0.72, 0.42))), 0.0);
    float hemiShade = 0.5 * N.y + 0.5;
    srgbOut = objCol * (0.48 + 0.36 * keyShade + 0.18 * hemiShade);
  } else if (uShadeMode == 1) {
    vec3 linClay = shadeLightStudioClay(N, V);
    srgbOut = pow(acesToneMap(linClay * 1.05), vec3(1.0 / 2.2));
  } else {
    vec3 albedo = texture(u_atlas_tex, vUv).rgb;
    float metallic = 0.04;
    float roughness = 0.62;
    vec3 F0 = mix(vec3(0.04), albedo, metallic);

    vec3 Lo = vec3(0.0);
    Lo += evalCookTorranceLight(normalize(vec3(0.54, 0.68, 0.50)), vec3(2.15, 2.08, 1.98), N, V, albedo, metallic, roughness, F0);
    Lo += evalCookTorranceLight(normalize(vec3(-0.75, 0.24, 0.61)), vec3(0.78, 0.92, 1.10), N, V, albedo, metallic, roughness, F0);
    Lo += evalCookTorranceLight(normalize(vec3(-0.18, 0.60, -0.78)), vec3(0.76, 0.70, 0.60), N, V, albedo, metallic, roughness, F0);

    float ndv = max(dot(N, V), 0.0);
    vec3 F_ibl = fresnelSchlickRoughness(ndv, F0, roughness);
    vec3 kD_ibl = (1.0 - F_ibl) * (1.0 - metallic);
    vec3 irradiance = evalStudioEnv(N, 1.0);
    vec3 diffuseIBL = kD_ibl * albedo * irradiance * 0.88;
    vec3 R = reflect(-V, N);
    vec3 specIBL = evalStudioEnv(R, roughness) * F_ibl * mix(0.55, 0.10, roughness);

    vec3 lin = diffuseIBL + specIBL + Lo;
    srgbOut = pow(acesToneMap(lin * 1.04), vec3(1.0 / 2.2));
  }

  if (uWireMode == 1) {
    vec3 overlayWire = uShadeMode == 1 ? vec3(0.10, 0.14, 0.20) : vec3(0.08, 0.88, 0.96);
    srgbOut = mix(srgbOut, overlayWire, wireAlpha * 0.88);
  }
  fragColor = vec4(srgbOut, 1.0);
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
  let meshProg;
  try {
    splatProg = linkProgram(SPLAT_VS, SPLAT_FS);
    meshProg = linkProgram(MESH_VS, MESH_FS);
  } catch (err) {
    showError(String(err));
    return;
  }

  const uSplat = {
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
    uUseSh: gl.getUniformLocation(splatProg, "uUseSh"),
    uShDegree: gl.getUniformLocation(splatProg, "uShDegree"),
    uShShift: gl.getUniformLocation(splatProg, "uShShift"),
    uSh1Scale: gl.getUniformLocation(splatProg, "uSh1Scale"),
    uSh2Scale: gl.getUniformLocation(splatProg, "uSh2Scale"),
    uDpr: gl.getUniformLocation(splatProg, "uDpr")
  };

  const uMesh = {
    u_obj_state_tex: gl.getUniformLocation(meshProg, "u_obj_state_tex"),
    u_atlas_tex: gl.getUniformLocation(meshProg, "u_atlas_tex"),
    u_obj_color_tex: gl.getUniformLocation(meshProg, "u_obj_color_tex"),
    uView: gl.getUniformLocation(meshProg, "uView"),
    uProj: gl.getUniformLocation(meshProg, "uProj"),
    uCamPos: gl.getUniformLocation(meshProg, "uCamPos"),
    u_explode: gl.getUniformLocation(meshProg, "u_explode"),
    uShadeMode: gl.getUniformLocation(meshProg, "uShadeMode"),
    uWireMode: gl.getUniformLocation(meshProg, "uWireMode")
  };

  const TEX_W = 2048;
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

  // Shared 1024x1 Object State (RGBA32F) and Palette (RGBA8) textures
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
  for (const o of OBJECTS) {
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
  const sharedTexObjState = makeTex2D(gl.RGBA32F, MAX_OBJECTS, 1, gl.RGBA, gl.FLOAT, objStateCpu);
  const sharedTexObjColor = makeTex2D(gl.RGBA8, MAX_OBJECTS, 1, gl.RGBA, gl.UNSIGNED_BYTE, objColorCpu);

  // Build 3DGS SH2 GPU Model
  const sharedCornerBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, sharedCornerBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);

  function createSplatGpuModel(pack) {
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
      meta,
      splatCount: n,
      vao,
      idBuf,
      texPos: makeTex2D(gl.RGBA32F, TEX_W, texH, gl.RGBA, gl.FLOAT, tPos),
      texCovA: makeTex2D(gl.RGBA16F, TEX_W, texH, gl.RGBA, gl.HALF_FLOAT, tCovA),
      texCovB: makeTex2D(gl.RGBA16F, TEX_W, texH, gl.RGBA, gl.HALF_FLOAT, tCovB),
      texCol: makeTex2D(gl.RGBA8, TEX_W, texH, gl.RGBA, gl.UNSIGNED_BYTE, tCol),
      texSh: makeTex2D(gl.RGBA8, shTexW, shTexH, gl.RGBA, gl.UNSIGNED_BYTE, tSh),
      texObjId: makeTex2D(gl.RGBA8, TEX_W, texH, gl.RGBA, gl.UNSIGNED_BYTE, tObjIdTex),
      splatObjIds,
      covScale: meta.covScale || 1.0,
      alignInv: new Float32Array(meta.alignInvColMajor || [1, 0, 0, 0, 1, 0, 0, 0, 1]),
      shDegree,
      shShift,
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

  // Build Modular Mesh GPU Model + 4K sRGB Atlas Texture
  function createMeshGpuModel(pack, atlasInfo) {
    const posU8 = b64ToUint8(pack.b64Pos);
    const posF32 = new Float32Array(posU8.buffer, posU8.byteOffset, posU8.byteLength >> 2);
    const nrmU8 = b64ToUint8(pack.b64Nrm);
    const nrmI16 = new Int16Array(nrmU8.buffer, nrmU8.byteOffset, nrmU8.byteLength >> 1);
    const uvU8 = b64ToUint8(pack.b64Uv);
    const uvU16 = new Uint16Array(uvU8.buffer, uvU8.byteOffset, uvU8.byteLength >> 1);
    const metaU8 = b64ToUint8(pack.b64Meta);
    const metaU16 = new Uint16Array(metaU8.buffer, metaU8.byteOffset, metaU8.byteLength >> 1);
    const cornerCount = (posF32.length / 3) | 0;

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);

    const vboPos = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboPos);
    gl.bufferData(gl.ARRAY_BUFFER, posF32, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    const vboNrm = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboNrm);
    gl.bufferData(gl.ARRAY_BUFFER, nrmI16, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.SHORT, true, 0, 0);

    const vboUv = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboUv);
    gl.bufferData(gl.ARRAY_BUFFER, uvU16, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.UNSIGNED_SHORT, true, 0, 0);

    const vboMeta = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboMeta);
    gl.bufferData(gl.ARRAY_BUFFER, metaU16, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribIPointer(3, 2, gl.UNSIGNED_SHORT, 0, 0);

    gl.bindVertexArray(null);

    const atlasTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, atlasTex);
    gl.texImage2D(
      gl.TEXTURE_2D, 0, gl.SRGB8_ALPHA8, 1, 1, 0,
      gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([220, 220, 220, 255])
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    return {
      meta: pack.meta,
      cornerCount,
      triCount: (cornerCount / 3) | 0,
      vao,
      atlasTex
    };
  }

  const splatModel = createSplatGpuModel(SPLAT_PACK);
  const meshModel = createMeshGpuModel(MESH_PACK, ATLAS_INFO);

  const radixCounts = new Int32Array(65536);
  function sortSplatsBackToFront(model, viewMat, explodeVal) {
    const n = model.splatCount;
    if (n <= 0) {
      model.activeCount = 0;
      model.dirtySort = false;
      return;
    }
    const pos = model.posCpu;
    const objIds = model.splatObjIds;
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
        if (!objVisCpu[oid]) continue;
        const i3 = i * 3;
        const px = pos[i3] + explodeVal * objDispX[oid];
        const py = pos[i3 + 1] + explodeVal * objDispY[oid];
        const pz = pos[i3 + 2] + explodeVal * objDispZ[oid];
        const d = vx * px + vy * py + vz * pz + vw;
        if (d > 0.10) {
          depthF32[m] = d;
          idxA[m] = i;
          m++;
        }
      }
    } else {
      for (let i = 0; i < n; i++) {
        if (!objVisCpu[objIds[i]]) continue;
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
    if (m === 0) return;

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

  const objById = new Map();
  const objUserHidden = new Map();
  for (const o of OBJECTS) {
    objById.set(o.id, o);
    objUserHidden.set(o.id, false);
  }

  const initPreset = PRESETS.isometric || { target: [0, 0, 0], azim: 0.74, elev: 0.54, dist: 3.5, fovY: 42.0 };
  const state = {
    ready: false,
    atlasReady: false,
    viewMode: "mesh",          // "mesh" | "wire" | "splat" | "split"
    shading: "textured",       // "textured" | "clay" | "objid"
    wireframe: false,
    wireStyle: "overlay",      // "overlay" | "only"
    explode: 0.0,
    hideBase: false,
    elevationFilter: "all",    // "all" | "grounded" | "elevated" | "support"
    isolatedId: null,
    splitPos: 0.5,
    preset: "isometric",
    visibleObjectCount: OBJECTS.length,
    splatScale: 1.0,
    autoSpin: false,
    bgTheme: "dark",
    clearBg: [0.043, 0.063, 0.094],
    dpr: 1.0,
    fps: 60.0,
    searchQuery: "",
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
    objVisCpu.fill(0);
    for (let k = 0; k < MAX_OBJECTS; k++) {
      objStateCpu[k * 4 + 3] = 0.0;
    }
    for (const o of OBJECTS) {
      const vis = computeObjectVisible(o);
      objVisCpu[o.id] = vis ? 1 : 0;
      objStateCpu[o.id * 4 + 3] = vis ? 1.0 : 0.0;
      if (vis) visCount++;
    }
    state.visibleObjectCount = visCount;

    gl.bindTexture(gl.TEXTURE_2D, sharedTexObjState);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, MAX_OBJECTS, 1, gl.RGBA, gl.FLOAT, objStateCpu);
    splatModel.dirtySort = true;
    refreshObjectListUi();
    refreshFilterButtonsUi();
  }

  function drawSplats(view, proj, eye, fx, fy) {
    if (splatModel.activeCount <= 0) return;
    gl.useProgram(splatProg);

    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, splatModel.texPos);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, splatModel.texCovA);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, splatModel.texCovB);
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, splatModel.texCol);
    gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, splatModel.texSh);
    gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, splatModel.texObjId);
    gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, sharedTexObjState);
    gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, sharedTexObjColor);

    gl.uniform1i(uSplat.uTexPos, 0);
    gl.uniform1i(uSplat.uTexCovA, 1);
    gl.uniform1i(uSplat.uTexCovB, 2);
    gl.uniform1i(uSplat.uTexColor, 3);
    gl.uniform1i(uSplat.uTexSh, 4);
    gl.uniform1i(uSplat.u_obj_id_tex, 5);
    gl.uniform1i(uSplat.u_obj_state_tex, 6);
    gl.uniform1i(uSplat.u_obj_color_tex, 7);

    gl.uniformMatrix4fv(uSplat.uView, false, view);
    gl.uniformMatrix4fv(uSplat.uProj, false, proj);
    gl.uniform3fv(uSplat.uEye, eye);
    gl.uniform2f(uSplat.uViewport, canvas.width, canvas.height);
    gl.uniform2f(uSplat.uFocal, fx, fy);
    gl.uniformMatrix3fv(uSplat.u_align_inv, false, splatModel.alignInv);
    gl.uniform1f(uSplat.u_cov_scale, splatModel.covScale);
    gl.uniform1f(uSplat.uSplatScale, state.splatScale);
    gl.uniform1f(uSplat.u_explode, state.explode);
    gl.uniform1i(uSplat.u_color_mode, state.shading === "objid" ? 1 : 0);
    gl.uniform1i(uSplat.uUseSh, 1);
    gl.uniform1i(uSplat.uShDegree, splatModel.shDegree);
    gl.uniform1i(uSplat.uShShift, splatModel.shShift);
    gl.uniform1f(uSplat.uSh1Scale, splatModel.sh1Scale);
    gl.uniform1f(uSplat.uSh2Scale, splatModel.sh2Scale);
    gl.uniform1f(uSplat.uDpr, state.dpr);

    gl.bindVertexArray(splatModel.vao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, splatModel.activeCount);
  }

  function drawMesh(view, proj, eye) {
    if (meshModel.cornerCount <= 0) return;
    gl.useProgram(meshProg);

    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, sharedTexObjState);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, meshModel.atlasTex);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, sharedTexObjColor);

    gl.uniform1i(uMesh.u_obj_state_tex, 0);
    gl.uniform1i(uMesh.u_atlas_tex, 1);
    gl.uniform1i(uMesh.u_obj_color_tex, 2);

    gl.uniformMatrix4fv(uMesh.uView, false, view);
    gl.uniformMatrix4fv(uMesh.uProj, false, proj);
    gl.uniform3f(uMesh.uCamPos, eye[0], eye[1], eye[2]);
    gl.uniform1f(uMesh.u_explode, state.explode);

    const shadeInt = state.shading === "clay" ? 1 : (state.shading === "objid" ? 2 : 0);
    const wireActive = state.viewMode === "wire" || state.wireframe;
    const wireInt = !wireActive ? 0 : (state.wireStyle === "only" ? 2 : 1);
    gl.uniform1i(uMesh.uShadeMode, shadeInt);
    gl.uniform1i(uMesh.uWireMode, wireInt);

    gl.bindVertexArray(meshModel.vao);
    gl.drawArrays(gl.TRIANGLES, 0, meshModel.cornerCount);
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

  const liveStatsEl = document.getElementById("liveStats");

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

    const needSplats = state.viewMode === "splat" || state.viewMode === "split";
    if (needSplats && splatModel.dirtySort) {
      sortSplatsBackToFront(splatModel, view, state.explode);
      if (liveStatsEl) {
        liveStatsEl.textContent = meshModel.triCount.toLocaleString() + " tris | " + splatModel.activeCount.toLocaleString() + " splats";
      }
    }

    const r = state.clearBg[0], g = state.clearBg[1], b = state.clearBg[2];

    if (state.viewMode === "split") {
      const splitPx = Math.max(1, Math.min(W - 1, Math.round(state.splitPos * W)));
      gl.enable(gl.SCISSOR_TEST);

      // Left: Stage 4 3DGS SH2
      gl.scissor(0, 0, splitPx, H);
      gl.disable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.clearColor(r, g, b, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      drawSplats(view, proj, eye, fx, fy);

      // Right: Stage 5 Modular Mesh
      gl.scissor(splitPx, 0, W - splitPx, H);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.disable(gl.BLEND);
      gl.disable(gl.CULL_FACE);
      gl.clearColor(r, g, b, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      drawMesh(view, proj, eye);

      gl.disable(gl.SCISSOR_TEST);
    } else if (state.viewMode === "splat") {
      gl.disable(gl.SCISSOR_TEST);
      gl.disable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.clearColor(r, g, b, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      drawSplats(view, proj, eye, fx, fy);
    } else {
      gl.disable(gl.SCISSOR_TEST);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.disable(gl.BLEND);
      gl.disable(gl.CULL_FACE);
      gl.clearColor(r, g, b, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      drawMesh(view, proj, eye);
    }

    gl.bindVertexArray(null);
  }

  // Load 4K sRGB Atlas Texture
  const readyWaiters = [];
  function checkReadyResolved() {
    if (state.ready && state.atlasReady) {
      while (readyWaiters.length) {
        const resFn = readyWaiters.shift();
        resFn(getQaState());
      }
    }
  }

  if (ATLAS_INFO.dataUri) {
    const atlasImg = new Image();
    atlasImg.onload = () => {
      gl.bindTexture(gl.TEXTURE_2D, meshModel.atlasTex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.SRGB8_ALPHA8, gl.RGBA, gl.UNSIGNED_BYTE, atlasImg);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      if (anisoExt) {
        gl.texParameterf(gl.TEXTURE_2D, anisoExt.TEXTURE_MAX_ANISOTROPY_EXT, maxAniso);
      }
      gl.bindTexture(gl.TEXTURE_2D, null);
      state.atlasReady = true;
      renderFrame();
      checkReadyResolved();
    };
    atlasImg.onerror = () => {
      state.atlasReady = true;
      checkReadyResolved();
    };
    atlasImg.src = ATLAS_INFO.dataUri;
  } else {
    state.atlasReady = true;
  }

  function fmtK(n) {
    return n >= 1000 ? (n / 1000).toFixed(1) + "k" : String(n);
  }
  function syncSliderCss(el) {
    if (!el) return;
    el.style.setProperty("--attr-min", el.min || "0");
    el.style.setProperty("--attr-max", el.max || "1");
    el.style.setProperty("--control-value", el.value);
  }

  function populateMetricsHud() {
    const nTris = METRICS.totalTris || meshModel.triCount || 0;
    const nQuads = METRICS.totalQuads || 0;
    const fgObjs = METRICS.fgObjects !== undefined ? METRICS.fgObjects : OBJECTS.filter(o => o.id > 0).length;
    const totalObjs = METRICS.totalObjects !== undefined ? METRICS.totalObjects : OBJECTS.length;
    const nSplats = METRICS.totalSplats || splatModel.splatCount || 0;

    document.getElementById("kpiTris").textContent = fmtK(nTris);
    document.getElementById("kpiQuads").textContent = fmtK(nQuads) + " (" + (METRICS.quadPct || 0).toFixed(0) + "%)";
    document.getElementById("kpiObjects").textContent = fgObjs + " fg (" + totalObjs + ")";
    document.getElementById("kpiSplats").textContent = fmtK(nSplats);

    const atlasText = (METRICS.atlasWidth || 0) + "x" + (METRICS.atlasHeight || 0) + " sRGB";
    const rows = [
      ["Verts | Tris", (METRICS.totalVerts || 0).toLocaleString() + " | " + nTris.toLocaleString(), "gold"],
      ["Quads | Res. Tris", nQuads.toLocaleString() + " | " + (METRICS.totalResTris || 0).toLocaleString(), "hi"],
      ["Bottom-Capped", (METRICS.cappedObjects || 0) + " / " + totalObjs + " objs", "cyan"],
      ["4K Texture | SH", atlasText + " | SH" + splatModel.shDegree, ""],
      ["Stage 5 Time", METRICS.runtimeText || "Ch\u01b0a ch\u1ea1y", ""]
    ];
    const card = document.getElementById("metricsCard");
    card.innerHTML = rows.map(r =>
      "<div class='metric-row'><span class='metric-k'>" + r[0] + "</span><span class='metric-v " + r[2] + "'>" + r[1] + "</span></div>"
    ).join("");
    if (liveStatsEl) {
      liveStatsEl.textContent = nTris.toLocaleString() + " tris | " + nSplats.toLocaleString() + " splats";
    }
  }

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

      const topLine = document.createElement("div");
      topLine.className = "obj-row-top";

      const swatch = document.createElement("span");
      swatch.className = "obj-swatch";
      swatch.style.backgroundColor = "rgb(" + o.colorRgb[0] + "," + o.colorRgb[1] + "," + o.colorRgb[2] + ")";

      const idSpan = document.createElement("span");
      idSpan.className = "obj-id";
      idSpan.textContent = "#" + o.id;

      const lblSpan = document.createElement("span");
      lblSpan.className = "obj-label";
      lblSpan.textContent = o.label || ("Object #" + o.id);

      const badge = document.createElement("span");
      badge.className = "obj-badge " + o.tier;
      badge.textContent = o.tier === "support" ? "Support" : (o.tier === "elevated" ? "Elevated" : "Grounded");

      const eyeBtn = document.createElement("button");
      eyeBtn.type = "button";
      eyeBtn.className = "obj-eye-btn";
      eyeBtn.setAttribute("aria-label", "Toggle visibility for object " + o.id);
      eyeBtn.innerHTML = EYE_OPEN_SVG;
      eyeBtn.addEventListener("click", e => {
        e.stopPropagation();
        setObjectVisible(o.id, !computeObjectVisible(o));
      });

      topLine.appendChild(swatch);
      topLine.appendChild(idSpan);
      topLine.appendChild(lblSpan);
      topLine.appendChild(badge);
      topLine.appendChild(eyeBtn);

      const subLine = document.createElement("div");
      subLine.className = "obj-row-sub";
      const geomSpan = document.createElement("span");
      geomSpan.textContent = fmtK(o.triCount) + " tris \u00b7 " + fmtK(o.quadCount) + " quads";

      const capPill = document.createElement("span");
      capPill.className = "cap-pill " + (o.bottomCapped ? "capped" : "open");
      capPill.textContent = o.bottomCapped ? "Capped" : "Open";

      subLine.appendChild(geomSpan);
      subLine.appendChild(capPill);

      row.addEventListener("click", () => {
        isolateObject(state.isolatedId === o.id ? null : o.id);
      });

      row.appendChild(topLine);
      row.appendChild(subLine);
      objectListEl.appendChild(row);

      const searchText = ("#" + o.id + " " + (o.label || "") + " " + o.tier + " " + (o.bottomCapped ? "capped" : "open")).toLowerCase();
      rowRefs.set(o.id, { row, eyeBtn, obj: o, searchText });
    }
  }

  function refreshObjectListUi() {
    const q = state.searchQuery.trim().toLowerCase();
    for (const [oid, ref] of rowRefs.entries()) {
      const vis = computeObjectVisible(ref.obj);
      const matches = !q || ref.searchText.includes(q);
      ref.row.hidden = !matches;
      ref.row.classList.toggle("isolated", state.isolatedId === oid);
      ref.row.classList.toggle("hidden-obj", !vis);
      ref.eyeBtn.classList.toggle("off", !vis);
      ref.eyeBtn.innerHTML = vis ? EYE_OPEN_SVG : EYE_OFF_SVG;
    }
    if (objVisSummaryEl) {
      objVisSummaryEl.textContent = state.visibleObjectCount + " / " + OBJECTS.length;
    }
  }

  function refreshFilterButtonsUi() {
    const activeFilter = state.isolatedId !== null
      ? ""
      : (state.hideBase ? "hide_base" : state.elevationFilter);
    document.querySelectorAll("[data-filter]").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.filter === activeFilter);
    });
  }

  const splitHandle = document.getElementById("splitHandle");
  const splitKnob = document.getElementById("splitKnob");
  const badgeLeft = document.getElementById("badgeLeft");
  const badgeRight = document.getElementById("badgeRight");

  function syncSplitUi() {
    const pct = Math.round(state.splitPos * 100);
    splitHandle.style.left = pct + "%";
    splitHandle.setAttribute("aria-valuenow", String(pct));
    splitKnob.textContent = "\u21C4 " + pct + "% | " + (100 - pct) + "%";
    const isSplit = state.viewMode === "split";
    splitHandle.hidden = !isSplit;
    badgeLeft.hidden = !isSplit;
    badgeRight.hidden = !isSplit;
  }

  const topWireToggle = document.getElementById("topWireToggle");
  const wireModeOverlayBtn = document.getElementById("wireModeOverlayBtn");
  const wireModeOnlyBtn = document.getElementById("wireModeOnlyBtn");
  const shadingSelect = document.getElementById("shadingSelect");

  function syncTopUi() {
    document.querySelectorAll("[data-viewmode]").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.viewmode === state.viewMode);
    });
    const wireActive = state.viewMode === "wire" || state.wireframe;
    if (topWireToggle) {
      topWireToggle.classList.toggle("active", wireActive);
      topWireToggle.setAttribute("aria-pressed", String(wireActive));
    }
    if (wireModeOverlayBtn) wireModeOverlayBtn.classList.toggle("active", state.wireStyle === "overlay");
    if (wireModeOnlyBtn) wireModeOnlyBtn.classList.toggle("active", state.wireStyle === "only");
    if (shadingSelect) shadingSelect.value = state.shading;
    syncSplitUi();
  }

  function setViewMode(mode) {
    const m = String(mode || "").trim().toLowerCase();
    if (!["mesh", "wire", "splat", "split"].includes(m)) return false;
    state.viewMode = m;
    if (m === "wire") {
      state.wireframe = true;
    } else if (m === "mesh") {
      state.wireframe = false;
    }
    if (m === "splat" || m === "split") {
      splatModel.dirtySort = true;
    }
    syncTopUi();
    renderFrame();
    return state.viewMode;
  }

  function setShading(s) {
    const m = String(s || "").trim().toLowerCase();
    if (m === "textured" || m === "textured_4k" || m === "pbr" || m === "4k") {
      state.shading = "textured";
    } else if (m === "clay" || m === "matcap" || m === "matcap_clay") {
      state.shading = "clay";
    } else if (m === "objid" || m === "object_ids" || m === "id" || m === "ids") {
      state.shading = "objid";
    } else if (m === "wire_only" || m === "wireonly") {
      state.wireframe = true;
      state.wireStyle = "only";
    } else {
      return false;
    }
    syncTopUi();
    renderFrame();
    return state.shading;
  }

  function setWireframe(flag) {
    if (typeof flag === "string") {
      const f = flag.trim().toLowerCase();
      if (f === "only" || f === "wire_only") {
        state.wireframe = true;
        state.wireStyle = "only";
      } else if (f === "overlay") {
        state.wireframe = true;
        state.wireStyle = "overlay";
      } else if (f === "off" || f === "false" || f === "0") {
        state.wireframe = false;
        if (state.viewMode === "wire") state.viewMode = "mesh";
      } else {
        state.wireframe = true;
      }
    } else {
      state.wireframe = Boolean(flag);
      if (!state.wireframe && state.viewMode === "wire") {
        state.viewMode = "mesh";
      }
    }
    syncTopUi();
    renderFrame();
    return state.wireframe;
  }

  const explodeSlider = document.getElementById("explodeSlider");
  const explodeValEl = document.getElementById("explodeVal");
  function setExplode(val) {
    const num = Number(val);
    if (!isFinite(num)) return state.explode;
    state.explode = Math.max(0.0, Math.min(1.0, num));
    if (explodeSlider) {
      explodeSlider.value = state.explode.toFixed(2);
      explodeSlider.setAttribute("aria-valuetext", state.explode.toFixed(2));
      syncSliderCss(explodeSlider);
    }
    if (explodeValEl) explodeValEl.textContent = state.explode.toFixed(2);
    splatModel.dirtySort = true;
    renderFrame();
    return state.explode;
  }

  function setFilter(f) {
    const key = String(f || "").trim().toLowerCase();
    state.isolatedId = null;
    if (key === "all") {
      state.hideBase = false;
      state.elevationFilter = "all";
      for (const oid of objUserHidden.keys()) objUserHidden.set(oid, false);
    } else if (key === "hide_base" || key === "hidebase" || key === "no_base") {
      state.hideBase = true;
      state.elevationFilter = "all";
    } else if (key === "grounded" || key === "elevated" || key === "support") {
      state.hideBase = false;
      state.elevationFilter = key;
    } else {
      return false;
    }
    syncObjectStateTexture();
    renderFrame();
    return true;
  }

  // Kept as a direct QA/public API in addition to the top-bar filter button.
  // It must not reset an already selected object; callers can explicitly clear
  // isolation when that is the intended behaviour.
  function setHideBase(enabled) {
    state.hideBase = Boolean(enabled);
    if (state.hideBase) state.elevationFilter = "all";
    syncObjectStateTexture();
    renderFrame();
    return state.hideBase;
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

  function setSplitPos(p) {
    let v = Number(p);
    if (!isFinite(v)) return state.splitPos;
    if (v > 1.0) v = v / 100.0;
    state.splitPos = Math.max(0.02, Math.min(0.98, v));
    syncSplitUi();
    renderFrame();
    return state.splitPos;
  }

  const PRESET_ALIASES = {
    "isometric": "isometric",
    "iso": "isometric",
    "topdown": "topdown",
    "top-down": "topdown",
    "top_down": "topdown",
    "top": "topdown",
    "closeup": "closeup",
    "street close-up": "closeup",
    "street-closeup": "closeup",
    "street_closeup": "closeup",
    "street": "closeup",
    "bottomcap": "bottomcap",
    "bottom-cap": "bottomcap",
    "bottom_cap": "bottomcap",
    "bottom": "bottomcap",
    "reset": "reset"
  };

  function setCameraPreset(name) {
    const norm = PRESET_ALIASES[String(name || "").trim().toLowerCase()];
    if (!norm) return false;
    const targetKey = norm === "reset" ? "isometric" : norm;
    const p = PRESETS[targetKey];
    if (!p) return false;

    state.preset = targetKey;
    state.camTarget = p.target.slice();
    state.camAzim = p.azim;
    state.camElev = p.elev;
    state.camDist = p.dist;
    state.camFovDeg = p.fovY || 42.0;

    if (norm === "reset") {
      setExplode(0.0);
      setFilter("all");
    }

    document.querySelectorAll("[data-preset]").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.preset === targetKey);
    });
    splatModel.dirtySort = true;
    renderFrame();
    return true;
  }

  const bgThemeBtn = document.getElementById("bgThemeBtn");
  function setBgTheme(theme) {
    const isLight = String(theme || "").trim().toLowerCase() === "light";
    state.bgTheme = isLight ? "light" : "dark";
    state.clearBg = isLight ? [0.886, 0.910, 0.941] : [0.043, 0.063, 0.094];
    const metaScheme = document.querySelector('meta[name="color-scheme"]');
    if (metaScheme) metaScheme.content = state.bgTheme;
    document.body.classList.toggle("light-slate", isLight);
    if (bgThemeBtn) bgThemeBtn.textContent = isLight ? "Light Slate" : "Dark Studio";
    renderFrame();
    return state.bgTheme;
  }

  // UI Event Bindings
  document.querySelectorAll("[data-viewmode]").forEach(btn => {
    btn.addEventListener("click", () => setViewMode(btn.dataset.viewmode));
  });
  if (shadingSelect) {
    shadingSelect.addEventListener("change", () => setShading(shadingSelect.value));
  }
  if (topWireToggle) {
    topWireToggle.addEventListener("click", () => setWireframe(!(state.viewMode === "wire" || state.wireframe)));
  }
  if (wireModeOverlayBtn) {
    wireModeOverlayBtn.addEventListener("click", () => {
      state.wireStyle = "overlay";
      setWireframe(true);
    });
  }
  if (wireModeOnlyBtn) {
    wireModeOnlyBtn.addEventListener("click", () => {
      state.wireStyle = "only";
      setWireframe(true);
    });
  }
  if (explodeSlider) {
    syncSliderCss(explodeSlider);
    explodeSlider.addEventListener("input", () => setExplode(parseFloat(explodeSlider.value)));
  }
  document.querySelectorAll("[data-filter]").forEach(btn => {
    btn.addEventListener("click", () => setFilter(btn.dataset.filter));
  });
  document.querySelectorAll("[data-preset]").forEach(btn => {
    btn.addEventListener("click", () => setCameraPreset(btn.dataset.preset));
  });
  if (bgThemeBtn) {
    bgThemeBtn.addEventListener("click", () => setBgTheme(state.bgTheme === "dark" ? "light" : "dark"));
  }

  const btnSpin = document.getElementById("btnSpin");
  if (btnSpin) {
    btnSpin.addEventListener("click", () => {
      state.autoSpin = !state.autoSpin;
      btnSpin.classList.toggle("active", state.autoSpin);
    });
  }

  const objSearchInput = document.getElementById("objSearchInput");
  if (objSearchInput) {
    objSearchInput.addEventListener("input", () => {
      state.searchQuery = objSearchInput.value;
      refreshObjectListUi();
    });
  }

  const splatScaleSlider = document.getElementById("splatScaleSlider");
  const splatScaleVal = document.getElementById("splatScaleVal");
  if (splatScaleSlider) {
    syncSliderCss(splatScaleSlider);
    splatScaleSlider.addEventListener("input", () => {
      state.splatScale = parseFloat(splatScaleSlider.value);
      if (splatScaleVal) splatScaleVal.textContent = state.splatScale.toFixed(2) + "\u00d7";
      syncSliderCss(splatScaleSlider);
      renderFrame();
    });
  }

  const collapseBtn = document.getElementById("collapseBtn");
  const hudBody = document.getElementById("hudBody");
  if (collapseBtn && hudBody) {
    collapseBtn.addEventListener("click", () => {
      const nextHidden = !hudBody.hidden;
      hudBody.hidden = nextHidden;
      collapseBtn.textContent = nextHidden ? "Show" : "Hide";
      collapseBtn.setAttribute("aria-expanded", String(!nextHidden));
    });
  }

  // Draggable split curtain + keyboard accessibility
  let draggingSplit = false;
  splitHandle.addEventListener("pointerdown", e => {
    draggingSplit = true;
    splitHandle.setPointerCapture(e.pointerId);
    e.stopPropagation();
  });
  window.addEventListener("pointermove", e => {
    if (!draggingSplit) return;
    setSplitPos(e.clientX / Math.max(1, window.innerWidth));
  });
  window.addEventListener("pointerup", () => { draggingSplit = false; });
  splitHandle.addEventListener("keydown", e => {
    const step = e.shiftKey ? 0.08 : 0.03;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setSplitPos(state.splitPos - step);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setSplitPos(state.splitPos + step);
    }
  });

  // Pointer orbit / pan / zoom controls (identical to Stage 4)
  let dragMode = 0;
  let lastX = 0;
  let lastY = 0;
  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener("pointerdown", e => {
    if (draggingSplit) return;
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
    splatModel.dirtySort = true;
  });
  canvas.addEventListener("lostpointercapture", () => { dragMode = 0; });
  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    state.camDist = Math.max(0.25, Math.min(45.0, state.camDist * Math.exp(e.deltaY * 0.001)));
    splatModel.dirtySort = true;
  }, { passive: false });

  // Initialization & Render Loop
  buildObjectListDom();
  populateMetricsHud();
  syncObjectStateTexture();
  setBgTheme("dark");
  setViewMode("mesh");
  setShading("textured");
  setExplode(0.0);
  setCameraPreset("isometric");
  state.ready = true;
  checkReadyResolved();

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
      splatModel.dirtySort = true;
    }
    renderFrame();
    fpsAccum += dt;
    fpsFrames++;
    if (ts - lastFpsUpdate >= 400) {
      state.fps = fpsFrames / Math.max(fpsAccum, 1e-4);
      if (statFpsEl) statFpsEl.textContent = Math.round(state.fps) + " FPS";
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

  function getCanvasStats() {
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
      topBarWrapped: wrapped,
      topBarScrollOverflow: topBar ? (topBar.scrollWidth > topBar.clientWidth + 2) : false
    };
  }

  function getQaState() {
    const stats = getCanvasStats();
    const glErr = getGlErrorCode();
    return {
      ready: state.ready,
      atlasReady: state.atlasReady,
      viewMode: state.viewMode,
      shading: state.shading,
      wireframe: state.wireframe,
      wireStyle: state.wireStyle,
      explode: state.explode,
      filter: state.hideBase ? "hide_base" : state.elevationFilter,
      hideBase: state.hideBase,
      elevationFilter: state.elevationFilter,
      isolatedId: state.isolatedId,
      splitPos: state.splitPos,
      preset: state.preset,
      visibleObjectCount: state.visibleObjectCount,
      objectCount: OBJECTS.length,
      splatCount: splatModel.splatCount,
      meshTriCount: meshModel.triCount,
      meshQuadCount: METRICS.totalQuads || 0,
      fps: Number(state.fps.toFixed(1)),
      glError: glErr,
      hudWidth: stats.hudWidth,
      topBarWrapped: stats.topBarWrapped,
      bgTheme: state.bgTheme
    };
  }

  window.__STAGE5_QA__ = {
    waitForReady: function () {
      if (state.ready && state.atlasReady) {
        return new Promise(resolve => requestAnimationFrame(() => resolve(getQaState())));
      }
      return new Promise(resolve => readyWaiters.push(() => requestAnimationFrame(() => resolve(getQaState()))));
    },
    setViewMode,
    setShading,
    setWireframe,
    setExplode,
    setFilter,
    setHideBase,
    isolateObject,
    setObjectVisible,
    setSplitPos,
    setCameraPreset,
    setBgTheme,
    getState: getQaState,
    getGlError: getGlErrorCode,
    getCanvasStats,
    measureFps: function (nFrames = 30) {
      const count = Math.max(2, Math.min(240, Number(nFrames) || 30));
      return new Promise(resolve => {
        let done = 0;
        const tStart = performance.now();
        function step() {
          splatModel.dirtySort = true;
          renderFrame();
          done++;
          if (done >= count) {
            const elapsedMs = Math.max(0.1, performance.now() - tStart);
            resolve({
              frames: done,
              elapsedMs: Number(elapsedMs.toFixed(2)),
              fps: Number(((done * 1000.0) / elapsedMs).toFixed(2))
            });
          } else {
            requestAnimationFrame(step);
          }
        }
        requestAnimationFrame(step);
      });
    }
  };
})();
</script>
</body>
</html>
"""


def build_stage5_viewer_html(
    splat_pack: dict[str, Any],
    mesh_pack: dict[str, Any],
    atlas_info: dict[str, Any],
    objects_meta: list[dict[str, Any]],
    metrics: dict[str, Any],
    presets: dict[str, Any],
    bounds: dict[str, Any],
    title: str = "Stage 5 — Modular PBR Mesh & 3DGS SH2 Comparison Viewer",
) -> str:
    """Assemble the 100% self-contained Stage 5 WebGL 2.0 dual-engine HTML viewer."""
    payload = {
        "splatModel": splat_pack,
        "meshModel": mesh_pack,
        "atlas": atlas_info,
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
        raise AssertionError("Missing flex-wrap: nowrap on top bar")
    assertions.append("top bar flex-wrap: nowrap present")

    m_hud_w = re.search(r"\.hud-panel\s*\{[^}]*?\bwidth:\s*(\d+)px", html_text, flags=re.DOTALL)
    if not m_hud_w or int(m_hud_w.group(1)) > 290:
        raise AssertionError(f"HUD width must be <= 290px, got {m_hud_w.group(1) if m_hud_w else 'missing'}")
    assertions.append(f"HUD width {m_hud_w.group(1)}px <= 290px")

    if "bitfieldExtract" in html_text:
        raise AssertionError("Forbidden GLSL call bitfieldExtract found")
    assertions.append("zero bitfieldExtract")

    html_for_url_check = html_text.replace("http://www.w3.org/2000/svg", "")
    if re.search(r"https?://", html_for_url_check):
        raise AssertionError("External http(s) URL found in offline HTML")
    assertions.append("zero external http/https CDN URLs")

    shaders = re.findall(r"`(#version 300 es.*?)`", html_text, flags=re.DOTALL)
    if len(shaders) != 4:
        raise AssertionError(f"Expected 4 embedded GLSL #version 300 es shaders (splat VS/FS + mesh VS/FS), got {len(shaders)}")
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
        "SRGB8_ALPHA8",
        "UNPACK_FLIP_Y_WEBGL",
        "generateMipmap",
        "LINEAR_MIPMAP_LINEAR",
        "EXT_texture_filter_anisotropic",
        "SCISSOR_TEST",
        "fwidth",
        "texelFetch",
        "texSubImage2D",
        "u_obj_id_tex",
        "u_obj_state_tex",
        "u_obj_color_tex",
        "u_atlas_tex",
        "u_explode",
    )
    for sym in required_webgl_syms:
        if sym not in html_text:
            raise AssertionError(f"Missing required WebGL2 shader/buffer symbol: {sym}")
    assertions.append("dual-engine WebGL2 shaders, SRGB8_ALPHA8 atlas, SCISSOR_TEST, fwidth, and shared textures verified")

    html_no_payload = re.sub(
        r'<script id="viewer-payload" type="application/json">.*?</script>',
        "",
        html_text,
        flags=re.DOTALL,
    )
    if re.search(r'"--"|>\s*--\s*<|--\s+FPS|--\s+pts|\bN/A\b|\bTBD\b', html_no_payload):
        raise AssertionError("Forbidden '--', 'N/A', or 'TBD' placeholder found in HTML/JS")
    assertions.append("zero '--', 'N/A', or 'TBD' placeholders in HUD/JS")

    required_api = (
        "window.__STAGE5_QA__",
        "waitForReady",
        "setViewMode",
        "setShading",
        "setWireframe",
        "setExplode",
        "setFilter",
        "isolateObject",
        "setSplitPos",
        "setCameraPreset",
        "getState",
        "measureFps",
    )
    for sym in required_api:
        if sym not in html_no_payload:
            raise AssertionError(f"Missing required QA API symbol: {sym}")
    assertions.append("window.__STAGE5_QA__ API symbols present")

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

    with tempfile.TemporaryDirectory(prefix="s5_js_check_") as tmp_dir:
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

    s_mod = payload["splatModel"]
    n_splats = int(s_mod["meta"]["packedSplats"])
    assert len(base64.b64decode(s_mod["b64Pos"])) == n_splats * 12, "splat pos byte mismatch"
    assert len(base64.b64decode(s_mod["b64Cov"])) == n_splats * 12, "splat cov FP16 byte mismatch"
    assert len(base64.b64decode(s_mod["b64Rgba"])) == n_splats * 4, "splat rgba byte mismatch"
    assert len(base64.b64decode(s_mod["b64ObjId"])) == n_splats * 4, "splat objId byte mismatch"
    if s_mod["meta"]["shDegree"] >= 1:
        assert len(base64.b64decode(s_mod["b64Sh1"])) == n_splats * 9, "splat sh1 byte mismatch"
    if s_mod["meta"]["shDegree"] >= 2:
        assert len(base64.b64decode(s_mod["b64Sh2"])) == n_splats * 15, "splat sh2 byte mismatch"

    m_mod = payload["meshModel"]
    n_corners = int(m_mod["meta"]["cornerCount"])
    assert n_corners == int(m_mod["meta"]["triCount"]) * 3, "mesh cornerCount mismatch"
    assert len(base64.b64decode(m_mod["b64Pos"])) == n_corners * 12, "mesh pos byte mismatch"
    assert len(base64.b64decode(m_mod["b64Nrm"])) == n_corners * 6, "mesh nrm byte mismatch"
    assert len(base64.b64decode(m_mod["b64Uv"])) == n_corners * 4, "mesh uv byte mismatch"
    assert len(base64.b64decode(m_mod["b64Meta"])) == n_corners * 4, "mesh meta byte mismatch"
    assert str(payload["atlas"]["dataUri"]).startswith("data:image/"), "missing atlas data URI"
    assertions.append("base64 buffer byte-length roundtrip verified (3DGS + Mesh + Atlas)")

    return {"ok": True, "assertions": assertions}


def build_stage5_viewer(
    mesh_pack_npz: Path = DEFAULT_MESH_PACK_NPZ,
    atlas_jpg: Path = DEFAULT_ATLAS_JPG,
    atlas_png_fallback: Path = DEFAULT_ATLAS_PNG_FALLBACK,
    s5_manifest_json: Path = DEFAULT_S5_MANIFEST,
    s5_audit_json: Path | None = DEFAULT_S5_AUDIT,
    s5_timing_json: Path | None = DEFAULT_S5_TIMING,
    s4_splats_npz: Path = DEFAULT_S4_NPZ,
    s4_manifest_json: Path = DEFAULT_S4_MANIFEST,
    out_html: Path = DEFAULT_OUT_HTML,
    max_splats_cap: int = 300_000,
) -> dict[str, Any]:
    """Build and verify the self-contained Stage 5 Dual-Engine Offline WebGL 2.0 Viewer."""
    t0 = time.perf_counter()

    s4_manifest_raw = _load_json_if_exists(s4_manifest_json)
    s5_manifest_raw = _load_json_if_exists(s5_manifest_json)
    s5_audit_raw = _load_json_if_exists(s5_audit_json)
    s5_timing_raw = _load_json_if_exists(s5_timing_json)

    splat_info = pack_stage4_splats_npz(
        s4_splats_npz,
        max_splats_cap=max_splats_cap,
        want_sh_deg=2,
    )
    mesh_info = pack_stage5_mesh_npz(
        mesh_pack_npz,
        splat_info=splat_info,
    )
    atlas_info = load_atlas_data_uri(atlas_jpg, atlas_png_fallback)

    objects_meta, presets, bounds, _ = build_unified_objects_and_presets(
        splat_info=splat_info,
        mesh_info=mesh_info,
        s4_manifest_raw=s4_manifest_raw,
        s5_manifest_raw=s5_manifest_raw,
    )
    metrics = extract_stage5_metrics(
        s5_manifest_raw=s5_manifest_raw,
        s5_audit_raw=s5_audit_raw,
        s5_timing_raw=s5_timing_raw,
        objects_meta=objects_meta,
        mesh_meta=mesh_info["pack"]["meta"],
        splat_meta=splat_info["pack"]["meta"],
        atlas_info=atlas_info,
    )

    html_text = build_stage5_viewer_html(
        splat_pack=splat_info["pack"],
        mesh_pack=mesh_info["pack"],
        atlas_info=atlas_info,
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
        "html_mb": round(len(html_text.encode("utf-8")) / (1024.0 * 1024.0), 3),
        "mesh_tris": int(mesh_info["pack"]["meta"]["triCount"]),
        "mesh_quads": int(metrics["totalQuads"]),
        "mesh_align_mode": str(mesh_info["pack"]["meta"]["alignSpaceMode"]),
        "splats_packed": int(splat_info["pack"]["meta"]["packedSplats"]),
        "objects_count": len(objects_meta),
        "atlas_size": [int(atlas_info["width"]), int(atlas_info["height"])],
        "sh_degree": int(splat_info["pack"]["meta"]["shDegree"]),
        "cov_scale": float(splat_info["pack"]["meta"]["covScale"]),
        "qa_assertions": qa_check["assertions"],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _create_synthetic_stage5_inputs(tmp_dir: Path, seed: int = 7) -> dict[str, Path]:
    """Create a synthetic 2-object Stage 5 + Stage 4 dataset in `tmp_dir` for `--self-test`."""
    rng = np.random.default_rng(seed)

    # Object 0: flat ground quad (2 tris, edge (0,2)/(2,0) diagonal suppressed)
    # Object 1: unit cube on top of ground (6 quads = 12 tris, each quad's diagonal suppressed)
    verts = np.array(
        [
            # Ground quad (y=0)
            [-1.5, 0.0, -1.5],
            [1.5, 0.0, -1.5],
            [1.5, 0.0, 1.5],
            [-1.5, 0.0, 1.5],
            # Box (y in [0, 0.8], centered at (0.4, 0.4, -0.3))
            [0.0, 0.0, -0.7],   # 4: front-bl
            [0.8, 0.0, -0.7],   # 5: front-br
            [0.8, 0.8, -0.7],   # 6: front-tr
            [0.0, 0.8, -0.7],   # 7: front-tl
            [0.0, 0.0, 0.1],    # 8: back-bl
            [0.8, 0.0, 0.1],    # 9: back-br
            [0.8, 0.8, 0.1],    # 10: back-tr
            [0.0, 0.8, 0.1],    # 11: back-tl
        ],
        dtype=np.float32,
    )
    uvs = np.tile(np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], dtype=np.float32), (3, 1))
    normals = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (len(verts), 1))

    quads = [
        (0, 1, 2, 3, 0),    # ground (obj 0)
        (4, 5, 6, 7, 1),    # front (obj 1)
        (9, 8, 11, 10, 1),  # back
        (8, 4, 7, 11, 1),   # left
        (5, 9, 10, 6, 1),   # right
        (7, 6, 10, 11, 1),  # top
        (8, 9, 5, 4, 1),    # bottom cap
    ]
    faces_list = []
    face_oids = []
    edge_masks = []
    for a, b, c, d, oid in quads:
        # Tri 0: (a,b,c) -> diagonal (c,a) = edge (2,0) masked 0
        faces_list.append([a, b, c])
        face_oids.append(oid)
        edge_masks.append([1, 1, 0])
        # Tri 1: (a,c,d) -> diagonal (a,c) = edge (0,1) masked 0
        faces_list.append([a, c, d])
        face_oids.append(oid)
        edge_masks.append([0, 1, 1])

    faces = np.array(faces_list, dtype=np.int32)
    face_obj_id = np.array(face_oids, dtype=np.int32)
    tri_quad_edge_mask = np.array(edge_masks, dtype=np.uint8)

    mesh_pack_npz = tmp_dir / "viewer_mesh_pack.npz"
    np.savez(
        str(mesh_pack_npz),
        verts_yup=verts,
        normals_yup=normals,
        uvs=uvs,
        faces=faces,
        face_obj_id=face_obj_id,
        tri_quad_edge_mask=tri_quad_edge_mask,
        obj_ids=np.array([0, 1], dtype=np.int32),
        obj_centroids_yup=np.array([[0.0, 0.0, 0.0], [0.4, 0.4, -0.3]], dtype=np.float32),
        obj_tiers=np.array([0, 1], dtype=np.int32),
        obj_tri_counts=np.array([2, 12], dtype=np.int32),
        obj_quad_counts=np.array([1, 6], dtype=np.int32),
        obj_res_tri_counts=np.array([0, 0], dtype=np.int32),
        obj_bottom_capped=np.array([1, 1], dtype=np.uint8),
        obj_labels=np.array(["Base Support", "Building #1"]),
    )

    # Small synthetic JPEG atlas (128x128)
    atlas_jpg = tmp_dir / "atlas_4k_viewer.jpg"
    arr_img = np.zeros((128, 128, 3), dtype=np.uint8)
    arr_img[:, :, 0] = np.linspace(40, 220, 128, dtype=np.uint8)[None, :]
    arr_img[:, :, 1] = np.linspace(60, 200, 128, dtype=np.uint8)[:, None]
    arr_img[:, :, 2] = 140
    Image.fromarray(arr_img, mode="RGB").save(str(atlas_jpg), format="JPEG", quality=90)

    # Synthetic Stage 4 splats aligned with the 2 objects
    n_splats = 160
    xyz_0 = np.column_stack([rng.uniform(-1.4, 1.4, 80), np.zeros(80), rng.uniform(-1.4, 1.4, 80)])
    xyz_1 = np.column_stack([rng.uniform(0.0, 0.8, 80), rng.uniform(0.0, 0.8, 80), rng.uniform(-0.7, 0.1, 80)])
    xyz = np.vstack([xyz_0, xyz_1]).astype(np.float32)
    object_ids = np.array([0] * 80 + [1] * 80, dtype=np.int32)
    scales = rng.uniform(0.02, 0.06, (n_splats, 3)).astype(np.float32)
    quats = rng.normal(0.0, 1.0, (n_splats, 4)).astype(np.float32)
    quats /= np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-8)
    opacity_logit = rng.uniform(0.8, 2.5, n_splats).astype(np.float32)
    f_dc = rng.uniform(-0.8, 0.8, (n_splats, 3)).astype(np.float32)
    f_rest = rng.uniform(-0.2, 0.2, (n_splats, 24)).astype(np.float32)

    s4_npz = tmp_dir / "city_segmented_splats.npz"
    np.savez(
        str(s4_npz),
        xyz=xyz,
        scales=scales,
        quats_wxyz=quats,
        opacity_logit=opacity_logit,
        f_dc=f_dc,
        f_rest=f_rest,
        object_ids=object_ids,
        R_align=np.eye(3, dtype=np.float32),
        scene_center_world=np.zeros(3, dtype=np.float32),
        norm_scale=np.asarray(1.0, dtype=np.float32),
    )

    s4_manifest = tmp_dir / "objects_manifest.json"
    s4_manifest.write_text(
        json.dumps(
            {
                "objects": [
                    {"object_id": 0, "label": "Base Support", "elevation_tier": "support", "splat_count": 80},
                    {"object_id": 1, "label": "Building #1", "elevation_tier": "grounded", "splat_count": 80},
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    s5_manifest = tmp_dir / "stage5_mesh_manifest.json"
    s5_manifest.write_text(
        json.dumps(
            {
                "schema": "stage5_modular_mesh_manifest_v1",
                "summary": {
                    "total_tris": 14,
                    "total_verts": 12,
                    "total_quads": 7,
                    "total_res_tris": 0,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    s5_audit = tmp_dir / "stage5_audit_report.json"
    s5_audit.write_text(json.dumps({"summary": {"capped_objects": 2}}, indent=2), encoding="utf-8")

    s5_timing = tmp_dir / "stage5_pipeline_timing.json"
    s5_timing.write_text(json.dumps({"total_elapsed_s": 9.87}, indent=2), encoding="utf-8")

    return {
        "mesh_pack_npz": mesh_pack_npz,
        "atlas_jpg": atlas_jpg,
        "s5_manifest": s5_manifest,
        "s5_audit": s5_audit,
        "s5_timing": s5_timing,
        "s4_npz": s4_npz,
        "s4_manifest": s4_manifest,
    }


def run_self_test() -> None:
    """Run synthetic 2-object Stage 5 + Stage 4 self-test and validate HTML, shaders, and `node --check`."""
    print("[self-test] Running Stage 5 Dual-Engine WebGL 2.0 Viewer self-test...")
    with tempfile.TemporaryDirectory(prefix="stage5_viewer_selftest_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        paths = _create_synthetic_stage5_inputs(tmp_path)
        out_html = tmp_path / "lowpoly_city_stage5_modular_viewer.html"

        res = build_stage5_viewer(
            mesh_pack_npz=paths["mesh_pack_npz"],
            atlas_jpg=paths["atlas_jpg"],
            atlas_png_fallback=tmp_path / "missing_fallback.png",
            s5_manifest_json=paths["s5_manifest"],
            s5_audit_json=paths["s5_audit"],
            s5_timing_json=paths["s5_timing"],
            s4_splats_npz=paths["s4_npz"],
            s4_manifest_json=paths["s4_manifest"],
            out_html=out_html,
            max_splats_cap=10_000,
        )
        assert res["ok"] is True
        assert out_html.is_file()
        assert res["mesh_tris"] == 14
        assert res["mesh_quads"] == 7
        assert res["splats_packed"] == 160
        assert res["objects_count"] == 2
        assert res["sh_degree"] == 2
        assert res["atlas_size"] == [128, 128]

        html_text = out_html.read_text(encoding="utf-8")
        m_json = re.search(
            r'<script id="viewer-payload" type="application/json">(.*?)</script>',
            html_text,
            flags=re.DOTALL,
        )
        assert m_json is not None
        payload = json.loads(m_json.group(1).replace("<\\/", "</"))
        assert len(payload["objects"]) == 2
        assert payload["objects"][0]["explodeVec"] == [0.0, 0.0, 0.0]
        assert any(abs(v) > 1e-4 for v in payload["objects"][1]["explodeVec"])
        assert payload["objects"][0]["bottomCapped"] is True
        assert payload["objects"][1]["quadCount"] == 6
        assert payload["metrics"]["runtimeText"] == "9.87s"
        assert set(payload["presets"].keys()) == {"isometric", "topdown", "closeup", "bottomcap"}

        # Verify fallback when timing JSON is absent -> "Chưa chạy" (zero '--' or 'N/A')
        out_notiming = tmp_path / "viewer_no_timing.html"
        res2 = build_stage5_viewer(
            mesh_pack_npz=paths["mesh_pack_npz"],
            atlas_jpg=paths["atlas_jpg"],
            atlas_png_fallback=tmp_path / "missing_fallback.png",
            s5_manifest_json=paths["s5_manifest"],
            s5_audit_json=tmp_path / "missing_audit.json",
            s5_timing_json=tmp_path / "missing_timing.json",
            s4_splats_npz=paths["s4_npz"],
            s4_manifest_json=paths["s4_manifest"],
            out_html=out_notiming,
        )
        assert res2["ok"] is True
        assert '"runtimeText":"Chưa chạy"' in out_notiming.read_text(encoding="utf-8")

        print(
            f"[self-test] PASS: tris={res['mesh_tris']}, quads={res['mesh_quads']}, "
            f"splats={res['splats_packed']}, objects={res['objects_count']}, "
            f"sh={res['sh_degree']}, html_bytes={res['html_bytes']}"
        )
        for a in res["qa_assertions"]:
            print(f"  [assert] {a}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build Stage 5 Dual-Engine Offline WebGL 2.0 Viewer")
    ap.add_argument("--mesh-pack", type=Path, default=DEFAULT_MESH_PACK_NPZ)
    ap.add_argument("--atlas-jpg", type=Path, default=DEFAULT_ATLAS_JPG)
    ap.add_argument("--atlas-png-fallback", type=Path, default=DEFAULT_ATLAS_PNG_FALLBACK)
    ap.add_argument("--s5-manifest", type=Path, default=DEFAULT_S5_MANIFEST)
    ap.add_argument("--s5-audit", type=Path, default=DEFAULT_S5_AUDIT)
    ap.add_argument("--s5-timing", type=Path, default=DEFAULT_S5_TIMING)
    ap.add_argument("--s4-splats", type=Path, default=DEFAULT_S4_NPZ)
    ap.add_argument("--s4-manifest", type=Path, default=DEFAULT_S4_MANIFEST)
    ap.add_argument("--out-html", type=Path, default=DEFAULT_OUT_HTML)
    ap.add_argument("--max-splats-cap", type=int, default=300_000)
    ap.add_argument("--self-test", action="store_true", help="Run synthetic 2-object Stage 5 + Stage 4 self-test")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return 0

    summary = build_stage5_viewer(
        mesh_pack_npz=args.mesh_pack,
        atlas_jpg=args.atlas_jpg,
        atlas_png_fallback=args.atlas_png_fallback,
        s5_manifest_json=args.s5_manifest,
        s5_audit_json=args.s5_audit,
        s5_timing_json=args.s5_timing,
        s4_splats_npz=args.s4_splats,
        s4_manifest_json=args.s4_manifest,
        out_html=args.out_html,
        max_splats_cap=args.max_splats_cap,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
