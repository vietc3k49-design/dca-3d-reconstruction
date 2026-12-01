#!/usr/bin/env python3
"""
Subagent 5: Offline WebGL 2.0 Viewers, Front+Back Sharpness Poster & Headless Edge QA Audit (v3)
for Eastern Female Swordsman Stage 2 v3 (Bregman-ABPG Baseline vs Bregman-ABPG + V5 Hybrid vs Old 36-View).

Builds inside WORK_DIR (`Path(__file__).resolve().parent`, `stage2_v3_bregman_abpg_v5`):
  1. `.splat` exports (32-byte/splat Y-up binary):
       - `eastern_v3_baseline.splat`
       - `eastern_v3_hybrid.splat`
       - `eastern_old36_ref.splat`
  2. `eastern_swordsman_v3_vs_old36_viewer.html`
       - 50/50 split-screen: Old 36 [503.7s | 35.56 dB | Ten 94.1% | op 0.100]
         vs Stage 2 v3 Hybrid [wall_s, PSNR, BBox PSNR, Tenengrad %, op_med, rg_p50_mm].
       - Exact identity alignment (`0.000 mm`, `sim3_zup = None`) on `multiscale36`;
         GT Umeyama Sim(3) alignment on `uniform36`.
  3. `eastern_swordsman_v3_hybrid_vs_baseline_viewer.html`
       - 50/50 split-screen: v3 Baseline vs v3 Hybrid.
  4. `eastern_swordsman_v3_hybrid_36cams_viewer.html`
       - Standalone v3 Hybrid + toggleable 36 camera frustums color-coded by dataset groups
         (`full_mid`, `full_low_hi`, `close_face`, `close_plum_table` on `multiscale36`;
          `tier1_top`..`tier4_bot` on `uniform36`) + presets (`Overview 36 Cams`, `Top-Down`,
          `Fullbody`, `Face Macro`, `Back View`, `Plum Macro`, `Sword`, `Underside`).
  5. `v3_front_back_closeup_compare.png`
       - Sequential CUDA `@1024px` (`bg = 0.12`) 4-row x 5-column dark comparison sheet:
         `GT | Old 36 (503.7s) | v3 Baseline | v3 Hybrid | 2.5x Zoom (GT / Old36 / v3 Hybrid)`
         across 4 critical Front + Back + Macro views with per-view PSNR & Tenengrad %.
  6. `v3_webgl_audit_sheet.png`, `webgl_v3_audit.json`, `viewer_v3_build_summary.json`
       - Headless Edge/Chromium Playwright WebGL 2.0 QA across all 3 viewers
         (Front + Back orbit capture on `v3_vs_old36_viewer.html`, `glError == 0`,
          `console_errors == []`, `page_errors == []`, zero `--` in HUD,
          dual FPS >= 45, single FPS >= 60).

Strict WebGL 2.0 `#version 300 es` compliance:
  - Both `precision highp float;` and `precision highp int;` in every Vertex and Fragment shader
  - ZERO `bitfieldExtract`
  - Adaptive FP16 `cov_scale = min(1048576.0, max(1.0, 32000.0 / max_abs_cov))`
  - `want_sh_deg = 2`, default `max_splats_cap = 350_000`
  - Embedded `<script>` validated via `node --check`
"""

from __future__ import annotations

import argparse
import base64
import gc
import importlib
import importlib.util
import io
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

WORK_DIR = Path(__file__).resolve().parent

BASELINE_PLY = WORK_DIR / "out_v3_baseline" / "eastern_v3_baseline.ply"
HYBRID_PLY = WORK_DIR / "out_v3_hybrid" / "eastern_v3_hybrid.ply"
AB_SUMMARY_JSON = WORK_DIR / "ab_v3_comparison_summary.json"

OLD36_ROOT = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3"
)
OLD36_PLY = OLD36_ROOT / "gs_out" / "s3_dca_splats_4400.ply"
OLD36_SPARSE_DEFAULT = OLD36_ROOT / "sparse_txt" / "0"
OLD36_GT_META_JSON = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_multiscale36_dca\capture_1536\cameras_meta.json"
)
OLD36_EVAL_JSON = OLD36_ROOT / "stage2_s3_dca_eval_and_audit.json"

UNIFORM36_ROOT = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_uniform36_4tier")
UNIFORM36_SPARSE_DEFAULT = UNIFORM36_ROOT / "sparse_txt" / "0"
UNIFORM36_IMAGES_DEFAULT = UNIFORM36_ROOT / "clean_colmap_scene" / "images"
UNIFORM36_GT_META_JSON = UNIFORM36_ROOT / "gt_eval" / "cameras_meta.json"

MULTISCALE36_SPARSE_DEFAULT = OLD36_ROOT / "sparse_txt" / "0"
MULTISCALE36_IMAGES_DEFAULT = OLD36_ROOT / "clean_colmap_scene" / "images"
MULTISCALE36_GT_META_JSON = OLD36_GT_META_JSON

OUT_BASELINE_SPLAT = WORK_DIR / "eastern_v3_baseline.splat"
OUT_HYBRID_SPLAT = WORK_DIR / "eastern_v3_hybrid.splat"
OUT_OLD36_SPLAT = WORK_DIR / "eastern_old36_ref.splat"

OUT_SPLIT_OLD36_HTML = WORK_DIR / "eastern_swordsman_v3_vs_old36_viewer.html"
OUT_SPLIT_AB_HTML = WORK_DIR / "eastern_swordsman_v3_hybrid_vs_baseline_viewer.html"
OUT_HYBRID_HTML = WORK_DIR / "eastern_swordsman_v3_hybrid_36cams_viewer.html"

OUT_POSTER_PNG = WORK_DIR / "v3_front_back_closeup_compare.png"
OUT_BUILD_SUMMARY = WORK_DIR / "viewer_v3_build_summary.json"
OUT_AUDIT_SHEET = WORK_DIR / "v3_webgl_audit_sheet.png"
OUT_AUDIT_JSON = WORK_DIR / "webgl_v3_audit.json"

OLD36_DEFAULT_WALL_S = 503.74
OLD36_DEFAULT_PSNR_DB = 35.556
OLD36_DEFAULT_BBOX_DB = 33.037
OLD36_DEFAULT_IOU = 0.98855
OLD36_DEFAULT_TEN_RATIO = 0.9409
OLD36_DEFAULT_OP_MED = 0.100
OLD36_DEFAULT_RG_P50_MM = 4.310
OLD36_DEFAULT_SPLATS = 280000
OLD36_DEFAULT_STEPS = 4400

_REF_ZOOM_OPT_DIR = r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_fullbody_zoom_opt"
if _REF_ZOOM_OPT_DIR not in sys.path:
    sys.path.insert(0, _REF_ZOOM_OPT_DIR)

mod_s04 = importlib.import_module("04_build_before_after_slider_viewer")

C0 = mod_s04.C0
R_YUP_DEFAULT = mod_s04.R_YUP_DEFAULT
load_brush_ply = mod_s04.load_brush_ply
parse_colmap_sparse = mod_s04.parse_colmap_sparse
quat_wxyz_to_rotmat = mod_s04.quat_wxyz_to_rotmat
rotmat_to_quat_wxyz = mod_s04.rotmat_to_quat_wxyz
export_splat_32b = mod_s04.export_splat_32b
verify_extracted_js_with_node = mod_s04.verify_extracted_js_with_node
compute_smart_swordsman_presets = mod_s04.compute_smart_swordsman_presets

NVRTC_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_turbo_sloyd_1280")
S3A_SCRIPT = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_multiscale36_dca\02_stage3a_dca_surface_splats.py"
)

DATASET_GROUP_CONFIGS: dict[str, tuple[tuple[str, ...], dict[str, dict[str, Any]]]] = {
    "multiscale36": (
        ("full_mid", "full_low_hi", "close_face", "close_plum_table"),
        {
            "full_mid": {
                "short": "Mid +12°",
                "btn": "Mid +12°",
                "color": [0.22, 0.74, 0.97],
                "hex": "#38bdf8",
            },
            "full_low_hi": {
                "short": "Low/Hi",
                "btn": "Low/Hi",
                "color": [0.65, 0.55, 0.98],
                "hex": "#a78bfa",
            },
            "close_face": {
                "short": "Face Mac",
                "btn": "Close Face",
                "color": [0.20, 0.83, 0.60],
                "hex": "#34d399",
            },
            "close_plum_table": {
                "short": "Plum/Tbl",
                "btn": "Plum/Table",
                "color": [0.98, 0.75, 0.14],
                "hex": "#fbbf24",
            },
        },
    ),
    "uniform36": (
        ("tier1_top", "tier2_mid", "tier3_low", "tier4_bot"),
        {
            "tier1_top": {
                "short": "T1 +38°",
                "btn": "T1 +38°",
                "elev_nominal": 38.0,
                "color": [0.65, 0.55, 0.98],
                "hex": "#a78bfa",
            },
            "tier2_mid": {
                "short": "T2 +10°",
                "btn": "T2 +10°",
                "elev_nominal": 10.0,
                "color": [0.22, 0.74, 0.97],
                "hex": "#38bdf8",
            },
            "tier3_low": {
                "short": "T3 -16°",
                "btn": "T3 -16°",
                "elev_nominal": -16.0,
                "color": [0.20, 0.83, 0.60],
                "hex": "#34d399",
            },
            "tier4_bot": {
                "short": "T4 -38°",
                "btn": "T4 -38°",
                "elev_nominal": -38.0,
                "color": [0.98, 0.75, 0.14],
                "hex": "#fbbf24",
            },
        },
    ),
}


def _load_module_from_path(mod_name: str, file_path: Path) -> Any:
    """Import a sibling or reference Python module cleanly by file path."""
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {mod_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _replace_once(src: str, target: str, replacement: str, label: str) -> str:
    cnt = src.count(target)
    if cnt != 1:
        raise ValueError(f"Template anchor '{label}' matched {cnt} times (expected 1)")
    return src.replace(target, replacement, 1)


def _replace_span(src: str, start_marker: str, end_marker: str, replacement: str, label: str) -> str:
    i0 = src.find(start_marker)
    if i0 < 0:
        raise ValueError(f"Start marker '{label}' not found: {start_marker!r}")
    i1 = src.find(end_marker, i0)
    if i1 < 0:
        raise ValueError(f"End marker '{label}' not found: {end_marker!r}")
    return src[:i0] + replacement + src[i1:]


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


def _pick_first_key(d: dict[str, Any] | None, keys: tuple[str, ...]) -> Any:
    """Lookup scalar value from explicit top-level keys only (never descend into milestone dicts)."""
    if not isinstance(d, dict):
        return None
    lower_map = {str(k).lower(): v for k, v in d.items()}
    for k in keys:
        val = lower_map.get(k.lower())
        if val is not None and not isinstance(val, (dict, list)):
            return val
    return None


def _pick_dict(d: dict[str, Any] | None, keys: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(d, dict):
        return {}
    lower_map = {str(k).lower(): v for k, v in d.items()}
    for k in keys:
        val = lower_map.get(k.lower())
        if isinstance(val, dict):
            return val
    return {}


def _pick_path_from_cfg(cfg: dict[str, Any], keys: tuple[str, ...]) -> Path | None:
    for k in keys:
        v = cfg.get(k)
        if v is not None and str(v).strip():
            return Path(str(v))
    return None


def resolve_dataset_paths(
    dataset: str,
    work_dir: Path = WORK_DIR,
    sparse_override: Path | None = None,
    images_override: Path | None = None,
    old36_ply_override: Path | None = None,
    old36_sparse_override: Path | None = None,
) -> dict[str, Any]:
    """
    Resolve sparse_dir, images_dir, GT metadata, and old36 PLY using
    `mod_01_scene_loader_v3.DATASET_CONFIGS` with resilient fallbacks.
    """
    if str(work_dir) not in sys.path:
        sys.path.insert(0, str(work_dir))

    cfg: dict[str, Any] = {}
    loader_path = work_dir / "mod_01_scene_loader_v3.py"
    if loader_path.exists():
        try:
            mod_01 = importlib.import_module("mod_01_scene_loader_v3")
            ds_cfgs = getattr(mod_01, "DATASET_CONFIGS", {})
            if isinstance(ds_cfgs, dict) and isinstance(ds_cfgs.get(dataset), dict):
                cfg = dict(ds_cfgs[dataset])
        except Exception as exc:
            print(f"[Warn] Could not read mod_01_scene_loader_v3.DATASET_CONFIGS ({exc}); using defaults.", flush=True)

    if dataset == "multiscale36":
        def_sparse = MULTISCALE36_SPARSE_DEFAULT
        def_images = MULTISCALE36_IMAGES_DEFAULT
        def_gt_meta = MULTISCALE36_GT_META_JSON
    else:
        def_sparse = UNIFORM36_SPARSE_DEFAULT
        def_images = UNIFORM36_IMAGES_DEFAULT
        def_gt_meta = UNIFORM36_GT_META_JSON

    sparse_dir = sparse_override or _pick_path_from_cfg(
        cfg,
        ("sparse_txt_dir", "sparse_dir", "sparse_txt", "sparse_path", "colmap_sparse_dir", "sparse"),
    ) or def_sparse

    images_dir = images_override or _pick_path_from_cfg(
        cfg,
        ("images_dir", "image_dir", "img_dir", "clean_images_dir", "images"),
    ) or def_images

    new_gt_meta = _pick_path_from_cfg(
        cfg,
        ("gt_meta_json", "cameras_meta_json", "gt_meta", "meta_json"),
    ) or def_gt_meta

    old36_ply = old36_ply_override or _pick_path_from_cfg(cfg, ("old36_ply_path", "old36_ply")) or OLD36_PLY
    if not old36_ply.exists():
        alt_ply = OLD36_ROOT / "gs_s3_dca" / "s3_dca_splats_4400.ply"
        if alt_ply.exists():
            old36_ply = alt_ply
    if not old36_ply.exists():
        raise FileNotFoundError(f"Missing Old 36-view PLY: {old36_ply}")

    old36_sparse = old36_sparse_override or _pick_path_from_cfg(cfg, ("old36_sparse", "old36_sparse_dir"))
    if old36_sparse is None or not old36_sparse.exists():
        for cand in (
            OLD36_ROOT / "sparse_txt" / "0",
            OLD36_ROOT / "clean_colmap_scene" / "sparse" / "0",
            OLD36_ROOT / "dca_out",
            OLD36_ROOT / "sparse" / "0",
        ):
            if cand.exists() and parse_colmap_sparse(cand):
                old36_sparse = cand
                break
    if old36_sparse is None or not old36_sparse.exists():
        raise FileNotFoundError(f"Missing Old 36-view sparse dir under {OLD36_ROOT}")

    old36_gt_meta = _pick_path_from_cfg(cfg, ("old36_gt_meta",)) or OLD36_GT_META_JSON
    old36_eval_json = _pick_path_from_cfg(cfg, ("old36_eval_json",)) or OLD36_EVAL_JSON

    if not parse_colmap_sparse(sparse_dir):
        # Attempt common subdirectories before failing
        for sub in (sparse_dir / "sparse_txt" / "0", sparse_dir / "sparse" / "0", def_sparse):
            if sub.exists() and parse_colmap_sparse(sub):
                sparse_dir = sub
                break
    if not parse_colmap_sparse(sparse_dir):
        raise FileNotFoundError(f"No valid COLMAP sparse poses found for dataset='{dataset}' at {sparse_dir}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Missing images_dir for dataset='{dataset}': {images_dir}")

    return {
        "dataset": dataset,
        "sparse_dir": sparse_dir,
        "images_dir": images_dir,
        "new_gt_meta": new_gt_meta,
        "old36_ply": old36_ply,
        "old36_sparse": old36_sparse,
        "old36_gt_meta": old36_gt_meta,
        "old36_eval_json": old36_eval_json,
    }


def resolve_v3_ply_path(
    preferred_path: Path,
    summary_raw: dict[str, Any],
    branch_keys: tuple[str, ...],
    fallback_dir: Path,
) -> Path:
    """Resolve v3 baseline/hybrid PLY from explicit path, ab_v3_comparison_summary.json, or directory scan."""
    if preferred_path.exists():
        return preferred_path
    for bk in branch_keys:
        branch = summary_raw.get(bk)
        if isinstance(branch, dict) and branch.get("ply_path"):
            cand = Path(str(branch["ply_path"]))
            if cand.exists():
                return cand
    if fallback_dir.exists():
        plys = sorted(fallback_dir.glob("*.ply"))
        if plys:
            return plys[0]
    raise FileNotFoundError(f"Missing 3DGS PLY for {branch_keys}: {preferred_path}")


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Compute similarity transform dst ~= s * (Q @ src) + t with Q in SO(3) and s > 0."""
    if len(src) < 3 or len(dst) < 3 or len(src) != len(dst):
        raise ValueError(f"Umeyama Sim(3) requires >=3 matched points, got {len(src)} vs {len(dst)}")
    src64 = np.asarray(src, dtype=np.float64)
    dst64 = np.asarray(dst, dtype=np.float64)
    mu_s = src64.mean(axis=0)
    mu_d = dst64.mean(axis=0)
    cs = src64 - mu_s
    cd = dst64 - mu_d
    cov = (cd.T @ cs) / float(len(src64))
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        S[2, 2] = -1.0
    Q = U @ S @ Vt
    var_s = float(np.mean(np.sum(cs * cs, axis=1)))
    s = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-12))
    t = mu_d - s * (Q @ mu_s)
    pred = s * (src64 @ Q.T) + t
    rmse = float(np.sqrt(np.mean(np.sum((pred - dst64) ** 2, axis=1))))
    return s, Q, t, rmse


def _load_gt_eye_map(gt_meta_json: Path) -> dict[str, np.ndarray]:
    if not gt_meta_json.exists():
        raise FileNotFoundError(f"Missing GT cameras_meta.json: {gt_meta_json}")
    data = json.loads(gt_meta_json.read_text(encoding="utf-8"))
    out: dict[str, np.ndarray] = {}
    for fr in data.get("frames", []):
        fp = fr.get("file_path") or fr.get("file") or ""
        eye = fr.get("eye")
        if fp and isinstance(eye, list) and len(eye) == 3:
            name = Path(str(fp)).name
            out[name] = np.array([float(eye[0]), float(eye[1]), float(eye[2])], dtype=np.float64)
    return out


def compute_old36_to_new_sim3(
    old36_sparse: Path,
    new_sparse: Path,
    old36_gt_meta: Path,
    new_gt_meta: Path,
) -> dict[str, Any]:
    """
    Compose T_old_to_new = T_gt_to_new @ T_old_to_gt using shared GT Blender/Sketchfab world frames.
    Used when `dataset == "uniform36"`.
    """
    poses_old = parse_colmap_sparse(old36_sparse)
    poses_new = parse_colmap_sparse(new_sparse)
    if not poses_old:
        raise RuntimeError(f"No poses parsed from old36 sparse: {old36_sparse}")
    if not poses_new:
        raise RuntimeError(f"No poses parsed from uniform36 sparse: {new_sparse}")

    gt_old_map = _load_gt_eye_map(old36_gt_meta)
    gt_new_map = _load_gt_eye_map(new_gt_meta)

    src1_list: list[np.ndarray] = []
    dst1_list: list[np.ndarray] = []
    for p in poses_old:
        nm = Path(p["name"]).name
        if nm in gt_old_map:
            src1_list.append(p["C"])
            dst1_list.append(gt_old_map[nm])

    src2_list: list[np.ndarray] = []
    dst2_list: list[np.ndarray] = []
    for p in poses_new:
        nm = Path(p["name"]).name
        if nm in gt_new_map:
            src2_list.append(gt_new_map[nm])
            dst2_list.append(p["C"])

    if len(src1_list) < 3 or len(src2_list) < 3:
        raise RuntimeError(
            f"Insufficient camera matches for Sim(3): old={len(src1_list)}, new={len(src2_list)}"
        )

    s1, Q1, t1, rmse1 = umeyama_sim3(np.array(src1_list), np.array(dst1_list))
    s2, Q2, t2, rmse2 = umeyama_sim3(np.array(src2_list), np.array(dst2_list))

    s_comp = float(s2 * s1)
    Q_raw = Q2 @ Q1
    Uq, _, Vtq = np.linalg.svd(Q_raw)
    Sq = np.eye(3, dtype=np.float64)
    if np.linalg.det(Uq) * np.linalg.det(Vtq) < 0.0:
        Sq[2, 2] = -1.0
    Q_comp = Uq @ Sq @ Vtq
    t_comp = s2 * (Q2 @ t1) + t2

    cos_ang = max(-1.0, min(1.0, 0.5 * (float(np.trace(Q_comp)) - 1.0)))
    ang_deg = math.degrees(math.acos(cos_ang))

    return {
        "method": "gt_cameras_meta_umeyama_sim3",
        "matched_old": len(src1_list),
        "matched_new": len(src2_list),
        "old_to_gt_scale": round(s1, 6),
        "old_to_gt_rmse_mm": round(rmse1 * 1000.0, 3),
        "gt_to_new_scale": round(s2, 6),
        "gt_to_new_rmse_mm": round(rmse2 * 1000.0, 3),
        "s_comp": s_comp,
        "Q_comp": Q_comp,
        "t_comp": t_comp,
        "comp_scale": round(s_comp, 6),
        "comp_rot_deg": round(ang_deg, 5),
        "comp_trans_m": [round(float(v), 6) for v in t_comp],
        "align_rmse_mm": round((rmse1 + rmse2) * 1000.0, 3),
    }


def pack_ply_model_high_precision(
    ply_path: Path,
    min_opacity: float = 0.015,
    max_splats_cap: int = 350_000,
    want_sh_deg: int = 2,
    export_splat_path: Path | None = None,
    sim3_zup: tuple[float, np.ndarray, np.ndarray] | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """
    Pack 3DGS PLY with SH1/SH2, .splat export, optional Z-up Sim(3) alignment,
    and adaptive FP16 `cov_scale = min(1048576.0, max(1.0, 32000.0 / max_abs_cov))`.
    """
    if not ply_path.exists():
        raise FileNotFoundError(f"Missing 3DGS PLY: {ply_path}")

    arr, props = load_brush_ply(ply_path)
    total_ply_splats = int(len(arr))
    op_all = 1.0 / (1.0 + np.exp(-np.clip(arr["opacity"].astype(np.float32), -20.0, 20.0)))
    finite_mask = (
        np.isfinite(arr["x"])
        & np.isfinite(arr["y"])
        & np.isfinite(arr["z"])
        & np.isfinite(arr["scale_0"])
        & np.isfinite(arr["scale_1"])
        & np.isfinite(arr["scale_2"])
        & np.isfinite(op_all)
    )
    keep = finite_mask & (op_all >= min_opacity)
    arr = arr[keep]
    opacity = op_all[keep].astype(np.float32)
    raw_active_splats = int(len(arr))
    op_med = float(np.median(opacity)) if len(opacity) else 0.0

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
    R_g = quat_wxyz_to_rotmat(rot_q).astype(np.float64)

    sh_rot_mat = R_YUP_DEFAULT
    if sim3_zup is not None:
        s_sim, Q_sim, t_sim = sim3_zup
        xyz_zup = float(s_sim) * (xyz_zup @ Q_sim.T) + t_sim[None, :]
        scale = scale * float(s_sim)
        R_g = np.einsum("ij,njk->nik", Q_sim, R_g)
        sh_rot_mat = R_YUP_DEFAULT @ Q_sim

    mean_rad_all = scale.mean(axis=1)
    median_scale_mm = float(np.median(mean_rad_all) * 1000.0) if len(mean_rad_all) else 0.0
    p90_scale_mm = float(np.percentile(mean_rad_all, 90) * 1000.0) if len(mean_rad_all) else 0.0

    if export_splat_path is not None:
        xyz_up_full = (xyz_zup @ R_YUP_DEFAULT.T).astype(np.float32)
        R_g_up_full = np.einsum("ij,njk->nik", R_YUP_DEFAULT, R_g).astype(np.float32)
        quat_up_full = rotmat_to_quat_wxyz(R_g_up_full)
        f_dc_full = np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).astype(np.float32)
        rgb_dc_full = np.clip(0.5 + C0 * f_dc_full, 0.0, 1.0)
        rgba_full = np.empty((len(arr), 4), dtype=np.uint8)
        rgba_full[:, :3] = np.round(rgb_dc_full * 255.0).astype(np.uint8)
        rgba_full[:, 3] = np.clip(np.round(opacity * 255.0), 0, 255).astype(np.uint8)
        export_splat_32b(
            export_splat_path,
            xyz_up_full,
            scale.astype(np.float32),
            rgba_full,
            quat_up_full,
            opacity,
        )

    if len(arr) > max_splats_cap:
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
        R_g = R_g[top_idx]

    n_packed = int(len(arr))
    xyz_up = (xyz_zup @ R_YUP_DEFAULT.T).astype(np.float32)
    R_g_up = np.einsum("ij,njk->nik", R_YUP_DEFAULT, R_g).astype(np.float32)
    RS_up = R_g_up * scale.astype(np.float32)[:, None, :]
    cov3d_up = np.einsum("nij,nkj->nik", RS_up, RS_up).astype(np.float32)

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
    max_abs_cov = float(np.max(np.abs(c6))) if len(c6) else 1.0
    cov_scale = float(min(1048576.0, max(1.0, 32000.0 / max(max_abs_cov, 1e-9))))
    c6_fp16 = np.clip(c6 * cov_scale, -65000.0, 65000.0).astype("<f2")

    f_dc = np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).astype(np.float32)
    rgb_dc = np.clip(0.5 + C0 * f_dc, 0.0, 1.0)
    rgba_u8 = np.empty((n_packed, 4), dtype=np.uint8)
    rgba_u8[:, :3] = np.round(rgb_dc * 255.0).astype(np.uint8)
    rgba_u8[:, 3] = np.clip(np.round(opacity * 255.0), 0, 255).astype(np.uint8)

    n_rest_props = sum(1 for p in props if p.startswith("f_rest_"))
    sh_deg = 0
    sh1_scale = 0.0
    sh2_scale = 0.0
    b64_sh1 = ""
    b64_sh2 = ""
    if n_rest_props >= 9 and want_sh_deg >= 1:
        n_coeffs = n_rest_props // 3
        sh1_cols = [arr[f"f_rest_{ch * n_coeffs + k}"] for k in range(3) for ch in range(3)]
        sh1 = np.column_stack(sh1_cols).astype(np.float32)
        sh1_scale = float(np.percentile(np.abs(sh1), 99.95)) if len(sh1) else 0.0
        if sh1_scale > 1e-6:
            sh1_i8 = np.clip(np.round(sh1 / sh1_scale * 127.0), -127, 127).astype(np.int8)
            b64_sh1 = base64.b64encode(sh1_i8.tobytes()).decode("ascii")
            sh_deg = 1

        if want_sh_deg >= 2 and n_coeffs >= 8:
            sh2_cols = [arr[f"f_rest_{ch * n_coeffs + k}"] for k in range(3, 8) for ch in range(3)]
            sh2 = np.column_stack(sh2_cols).astype(np.float32)
            sh2_scale = float(np.percentile(np.abs(sh2), 99.95)) if len(sh2) else 0.0
            if sh2_scale > 1e-6:
                sh2_i8 = np.clip(np.round(sh2 / sh2_scale * 127.0), -127, 127).astype(np.int8)
                b64_sh2 = base64.b64encode(sh2_i8.tobytes()).decode("ascii")
                sh_deg = 2

    hi_op = opacity > 0.25
    pts_core = xyz_up[hi_op] if np.any(hi_op) else xyz_up
    center_up = np.median(pts_core, axis=0).astype(float).tolist() if len(pts_core) else [0.0, 0.0, 0.0]

    pack = {
        "meta": {
            "plyName": ply_path.name,
            "totalPlySplats": total_ply_splats,
            "rawActiveSplats": raw_active_splats,
            "packedSplats": n_packed,
            "opMed": round(op_med, 4),
            "medianScaleMm": round(median_scale_mm, 3),
            "p90ScaleMm": round(p90_scale_mm, 3),
            "covScale": round(cov_scale, 4),
            "shDegree": sh_deg,
            "sh1Scale": round(float(sh1_scale), 6),
            "sh2Scale": round(float(sh2_scale), 6),
            "shRotColMajor": [round(float(v), 6) for v in sh_rot_mat.flatten()],
            "center": [round(float(v), 4) for v in center_up],
        },
        "b64Pos": base64.b64encode(xyz_up.astype("<f4").tobytes()).decode("ascii"),
        "b64Cov": base64.b64encode(c6_fp16.tobytes()).decode("ascii"),
        "b64Rgba": base64.b64encode(rgba_u8.tobytes()).decode("ascii"),
        "b64Sh1": b64_sh1,
        "b64Sh2": b64_sh2,
    }
    return pack, pts_core


def classify_camera_group(name: str, elev_deg: float, dataset: str) -> str:
    """Classify a camera into one of the 4 dataset-specific visualization groups."""
    low = name.lower()
    if dataset == "multiscale36":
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

    group_order, group_styles = DATASET_GROUP_CONFIGS["uniform36"]
    for tk in group_order:
        short_tag = tk.split("_")[0]
        if tk in low or short_tag in low or f"_{short_tag.replace('tier', 't')}_" in low:
            return tk
    m = re.search(r"el([+-]?\d+(?:\.\d+)?)", low)
    ref_elev = float(m.group(1)) if m else float(elev_deg)
    return min(group_order, key=lambda k: abs(ref_elev - float(group_styles[k]["elev_nominal"])))


def build_capture_cameras(
    poses: list[dict[str, Any]],
    scene_center_up: np.ndarray,
    dataset: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Convert COLMAP poses to Y-up CAPTURE_CAMERAS color-coded across dataset groups."""
    if not poses:
        raise RuntimeError("No COLMAP poses found to build CAPTURE_CAMERAS")

    group_order, group_styles = DATASET_GROUP_CONFIGS[dataset]
    cams: list[dict[str, Any]] = []
    group_counts: dict[str, int] = {k: 0 for k in group_order}

    for idx, p in enumerate(poses):
        C_up = (R_YUP_DEFAULT @ p["C"]).astype(np.float64)
        R_up = (p["R"] @ R_YUP_DEFAULT.T).astype(np.float64)

        right = R_up[0, :].copy()
        right /= max(float(np.linalg.norm(right)), 1e-12)
        up = -R_up[1, :].copy()
        up /= max(float(np.linalg.norm(up)), 1e-12)
        fwd = R_up[2, :].copy()
        fwd /= max(float(np.linalg.norm(fwd)), 1e-12)

        elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(-fwd[1])))))
        azim_deg = math.degrees(math.atan2(float(-fwd[0]), float(-fwd[2]))) % 360.0

        proj_dist = float(np.dot(scene_center_up - C_up, fwd))
        dist = float(np.clip(proj_dist, 1.0, 12.0))
        fov_y = float(2.0 * math.degrees(math.atan(0.5 * p["height"] / max(p["fy"], 1.0))))
        aspect = float(p["width"] / max(p["height"], 1.0))

        grp = classify_camera_group(p["name"], elev_deg, dataset=dataset)
        group_counts[grp] = group_counts.get(grp, 0) + 1
        st = group_styles[grp]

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
                "eye": [round(float(v), 5) for v in C_up],
                "right": [round(float(v), 5) for v in right],
                "up": [round(float(v), 5) for v in up],
                "fwd": [round(float(v), 5) for v in fwd],
                "fovY": round(fov_y, 2),
                "aspect": round(aspect, 4),
                "dist": round(dist, 4),
            }
        )

    return cams, group_counts


def _pose_orbit_azim_rad(pose: dict[str, Any]) -> float:
    R_up = pose["R"] @ R_YUP_DEFAULT.T
    fwd = R_up[2, :]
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
        C_up = (R_YUP_DEFAULT @ pose["C"]).astype(np.float64)
        R_up = (pose["R"] @ R_YUP_DEFAULT.T).astype(np.float64)
        fwd = R_up[2, :] / max(float(np.linalg.norm(R_up[2, :])), 1e-12)
        rel = pts_up - C_up[None, :]
        t_proj = rel @ fwd
        perp = np.linalg.norm(rel - t_proj[:, None] * fwd[None, :], axis=1)
        hit = (t_proj > 0.4) & (perp < tube_radius)
        if int(np.sum(hit)) >= 60:
            c = np.median(pts_up[hit], axis=0)
            return [round(float(v), 4) for v in c]
    return fallback if fallback is not None else [0.0, 0.9, 0.0]


def compute_v3_presets(
    pts_up: np.ndarray,
    poses: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
    """Compute calibrated Y-up presets (`fullbody`, `face`, `back`, `plum`, `sword`, `underside`, `overview_cams`, `topdown_cams`)."""
    named_presets, ring_presets = compute_smart_swordsman_presets(pts_up, poses)

    if len(pts_up) > 0:
        center_med = np.median(pts_up, axis=0).astype(np.float64)
        lo = np.percentile(pts_up, 2.0, axis=0)
        hi = np.percentile(pts_up, 98.0, axis=0)
        span = np.maximum(hi - lo, 0.05)
        h = float(span[1])
        y_min = float(lo[1])
    else:
        center_med = np.array([-0.20, 0.85, -0.25], dtype=np.float64)
        h = 1.50
        y_min = 0.0

    def _slice_center(yf0: float, yf1: float) -> list[float]:
        if len(pts_up) == 0:
            return [round(float(v), 4) for v in center_med]
        y0 = y_min + yf0 * h
        y1 = y_min + yf1 * h
        m = (pts_up[:, 1] >= y0) & (pts_up[:, 1] <= y1)
        sub = pts_up[m] if np.any(m) else pts_up
        c = np.median(sub, axis=0)
        return [round(float(c[0]), 4), round(float(0.5 * (y0 + y1)), 4), round(float(c[2]), 4)]

    full_target = _slice_center(0.10, 0.90)
    overview_target = [round(float(v), 4) for v in center_med]

    def _closest_pose(target_az_deg: float, prefer_substr: str = "") -> dict[str, Any] | None:
        if not poses:
            return None
        pool = [p for p in poses if prefer_substr and prefer_substr in p["name"].lower()]
        if not pool:
            pool = poses
        scored: list[tuple[float, dict[str, Any]]] = []
        for p in pool:
            az_d = _extract_name_azim_deg(p["name"])
            if az_d is None:
                C_up = R_YUP_DEFAULT @ p["C"]
                az_d = math.degrees(math.atan2(float(-C_up[2]), float(C_up[0]))) % 360.0
            scored.append((_ang_dist_deg(az_d, target_az_deg), p))
        scored.sort(key=lambda item: item[0])
        return scored[0][1]

    p_front_face = _closest_pose(275.0, "close_face") or _closest_pose(270.0)
    p_back_macro = _closest_pose(145.0, "close_face") or _closest_pose(150.0)
    p_plum = next((p for p in poses if "close_plum" in p["name"].lower() and "az290" in p["name"].lower()), None)
    if p_plum is None:
        p_plum = _closest_pose(290.0, "close_plum")

    front_azim = _pose_orbit_azim_rad(p_front_face) if p_front_face is not None else -1.21
    back_azim = _pose_orbit_azim_rad(p_back_macro) if p_back_macro is not None else (front_azim + math.pi)
    plum_azim = _pose_orbit_azim_rad(p_plum) if p_plum is not None else (front_azim + 0.26)

    face_target = _slice_center(0.84, 0.96)
    plum_fallback = _slice_center(0.62, 0.86)
    plum_target = (
        _ray_target_from_pose(pts_up, p_plum, tube_radius=0.22, fallback=plum_fallback)
        if (p_plum is not None and "close_plum" in p_plum["name"].lower())
        else plum_fallback
    )

    named_presets["overview_cams"] = {
        "target": overview_target,
        "azim": round(front_azim + 0.28, 4),
        "elev": 0.44,
        "dist": 14.8,
        "fovY": 38.0,
    }
    named_presets["topdown_cams"] = {
        "target": overview_target,
        "azim": round(front_azim + 0.28, 4),
        "elev": 1.50,
        "dist": 15.5,
        "fovY": 38.0,
    }
    named_presets["fullbody"] = {
        "target": full_target,
        "azim": round(front_azim + 0.14, 4),
        "elev": 0.14,
        "dist": round(max(1.8, 2.20 * h), 4),
        "fovY": 28.0,
    }
    named_presets["face"] = {
        "target": face_target,
        "azim": round(front_azim, 4),
        "elev": 0.08,
        "dist": round(max(0.72, 0.72 * h), 4),
        "fovY": 26.0,
    }
    named_presets["back"] = {
        "target": full_target,
        "azim": round(back_azim, 4),
        "elev": 0.18,
        "dist": round(max(1.70, 2.05 * h), 4),
        "fovY": 28.0,
    }
    named_presets["plum"] = {
        "target": plum_target,
        "azim": round(plum_azim, 4),
        "elev": 0.18,
        "dist": round(max(0.88, 0.96 * h), 4),
        "fovY": 28.0,
    }
    named_presets["sword"] = {
        "target": _slice_center(0.46, 0.58),
        "azim": round(front_azim + 0.22, 4),
        "elev": 0.12,
        "dist": round(max(0.85, 0.94 * h), 4),
        "fovY": 28.0,
    }
    named_presets["underside"] = {
        "target": [overview_target[0], round(float(y_min + 0.36 * h), 4), overview_target[2]],
        "azim": round(front_azim + 0.16, 4),
        "elev": -0.66,
        "dist": 3.6,
        "fovY": 30.0,
    }

    return named_presets, ring_presets, center_med


def _extract_groups_direct(
    section: dict[str, Any],
    group_order: tuple[str, ...],
    dataset: str,
) -> dict[str, float]:
    """Extract per-group PSNR from `per_group`, `per_tier`, `eval_1024`, or aggregate from `per_view`."""
    eval_sub = _pick_dict(section, ("eval_1024", "eval"))
    out: dict[str, float] = {}

    for container in (section, eval_sub):
        for key in ("per_group", "per_tier"):
            pg = container.get(key)
            if not isinstance(pg, dict):
                continue
            for gk in group_order:
                if gk in out:
                    continue
                entry = pg.get(gk)
                if isinstance(entry, dict):
                    p = _to_float(_pick_first_key(entry, ("mean_psnr_db", "psnr_db", "mean_psnr", "psnr")))
                    if p is not None:
                        out[gk] = round(p, 3)
                else:
                    p = _to_float(entry)
                    if p is not None:
                        out[gk] = round(p, 3)

    if len(out) < len(group_order):
        per_view = eval_sub.get("per_view") if isinstance(eval_sub.get("per_view"), list) else section.get("per_view")
        if isinstance(per_view, list) and per_view:
            buckets: dict[str, list[float]] = {gk: [] for gk in group_order}
            for row in per_view:
                if not isinstance(row, dict):
                    continue
                nm = str(row.get("name") or "")
                el = _to_float(row.get("elevation_deg")) or 0.0
                psnr = _to_float(_pick_first_key(row, ("psnr_db", "mean_psnr_db", "psnr")))
                if psnr is None:
                    continue
                grp = str(row.get("group") or "")
                if grp not in buckets:
                    grp = classify_camera_group(nm, el, dataset=dataset)
                if grp in buckets:
                    buckets[grp].append(psnr)
            for gk in group_order:
                if gk not in out and buckets[gk]:
                    out[gk] = round(float(np.mean(buckets[gk])), 3)

    return out


def _weighted_group_metric(section: dict[str, Any], metric_keys: tuple[str, ...]) -> float | None:
    eval_sub = _pick_dict(section, ("eval_1024", "eval"))
    for container in (section, eval_sub):
        for key in ("per_group", "per_tier"):
            pg = container.get(key)
            if not isinstance(pg, dict):
                continue
            w_sum = 0.0
            v_sum = 0.0
            for entry in pg.values():
                if not isinstance(entry, dict):
                    continue
                val = _to_float(_pick_first_key(entry, metric_keys))
                if val is None:
                    continue
                nv = _to_float(_pick_first_key(entry, ("n_views",))) or 1.0
                v_sum += val * nv
                w_sum += nv
            if w_sum > 0.0:
                return v_sum / w_sum
    return None


def _normalize_branch_metrics(
    section: dict[str, Any],
    fallback_label: str,
    pack_meta: dict[str, Any],
    speedups_sec: dict[str, Any],
    speedup_step_keys: tuple[str, ...],
    group_order: tuple[str, ...],
    dataset: str,
) -> dict[str, Any]:
    """
    Strictly extract wall_s, updates/steps, stop reason, PSNR, BBox PSNR, SSIM,
    Alpha-IoU, Tenengrad %, op_med, rg_p50_mm, and per-group PSNRs with PLY fallbacks.
    """
    wall_s = _to_float(
        _pick_first_key(
            section,
            (
                "wall_seconds",
                "total_wall_seconds",
                "wall_time_s",
                "train_time_s",
                "total_train_s",
                "stage2_seconds",
                "stage2_brush_s",
                "total_s",
                "elapsed_s",
                "wall_s",
            ),
        )
    )
    phase_summaries = section.get("phase_summaries")
    if wall_s is None and isinstance(phase_summaries, list) and phase_summaries:
        wall_s = _to_float(_pick_first_key(phase_summaries[-1], ("elapsed_s", "wall_seconds", "wall_s")))

    steps = _to_int(
        _pick_first_key(
            section,
            (
                "total_attempted_updates",
                "total_updates",
                "executed_updates",
                "actual_updates",
                "actual_steps",
                "executed_steps",
                "total_steps",
                "stop_step",
                "final_step",
                "steps",
                "iters",
            ),
        )
    )
    if steps is None and isinstance(phase_summaries, list) and phase_summaries:
        p_vals = [
            _to_int(_pick_first_key(p, ("phase_updates", "actual_updates", "updates", "steps")))
            for p in phase_summaries
            if isinstance(p, dict)
        ]
        if p_vals and all(v is not None for v in p_vals):
            steps = int(sum(int(v) for v in p_vals if v is not None))
    if steps is None and isinstance(speedups_sec, dict):
        steps = _to_int(_pick_first_key(speedups_sec, speedup_step_keys))

    stop_reason = _pick_first_key(
        section,
        ("stop_reason", "epsilon_stop_reason", "early_stop_reason", "termination_reason", "converged_reason"),
    )
    if stop_reason is None and isinstance(phase_summaries, list) and phase_summaries:
        stop_reason = _pick_first_key(phase_summaries[-1], ("stop_reason", "reason"))
    if stop_reason is None:
        stop_reason = f"fixed_{steps}_steps" if steps is not None else "converged"

    eval_sub = _pick_dict(section, ("eval_1024", "eval"))
    ov_sub = _pick_dict(section, ("overall",))
    eval_ov = _pick_dict(eval_sub, ("overall",))
    geo_sub = _pick_dict(section, ("geometry_stats", "splat_stats", "geometry", "stats"))
    candidates = [ov_sub, eval_ov, eval_sub, geo_sub, section]

    def _pick_ov_float(keys: tuple[str, ...]) -> float | None:
        for cand in candidates:
            v = _to_float(_pick_first_key(cand, keys))
            if v is not None:
                return v
        return None

    def _pick_ov_int(keys: tuple[str, ...]) -> int | None:
        for cand in candidates:
            v = _to_int(_pick_first_key(cand, keys))
            if v is not None:
                return v
        return None

    n_splats = _pick_ov_int(("n_splats", "final_active_splats", "raw_active_splats", "active_splats", "ply_splats"))
    if n_splats is None or n_splats <= 0:
        n_splats = int(pack_meta.get("rawActiveSplats") or pack_meta.get("packedSplats") or 0)

    psnr = _pick_ov_float(("mean_psnr_db", "overall_psnr_db", "psnr_db", "psnr"))
    bbox_psnr = _pick_ov_float(("mean_bbox_psnr_db", "bbox_psnr_db", "bbox_psnr"))
    ssim = _pick_ov_float(("mean_ssim", "ssim", "mean_ssim_val", "eval_ssim", "ssim_mean"))
    if ssim is None:
        ssim = _weighted_group_metric(section, ("mean_ssim", "ssim", "mean_ssim_val"))
    aiou = _pick_ov_float(("mean_alpha_iou", "alpha_iou", "iou"))
    ten_ratio = _pick_ov_float(("tenengrad_ratio_vs_gt", "tenengrad_ratio", "tenengrad_pct"))
    if ten_ratio is not None and ten_ratio > 2.5:
        # Handle percentage inputs like 94.1 -> 0.941
        ten_ratio = ten_ratio / 100.0

    op_med = _pick_ov_float(("op_med", "median_opacity", "opacity_median", "op_p50", "opacity_p50"))
    if op_med is None:
        op_med = _to_float(pack_meta.get("opMed"))

    rg_p50_mm = _pick_ov_float(("rg_p50_mm", "median_scale_mm", "scale_p50_mm", "rg_med_mm", "radius_p50_mm"))
    if rg_p50_mm is None:
        rg_p50_mm = _to_float(pack_meta.get("medianScaleMm"))

    eval_res = _pick_ov_int(("eval_res", "eval_resolution", "resolution")) or 1024

    return {
        "label": fallback_label,
        "time_s": round(wall_s, 3) if wall_s is not None else None,
        "steps": steps,
        "stop_reason": str(stop_reason),
        "n_splats": n_splats,
        "packed_splats": int(pack_meta.get("packedSplats") or n_splats),
        "mean_psnr_db": round(psnr, 3) if psnr is not None else None,
        "mean_bbox_psnr_db": round(bbox_psnr, 3) if bbox_psnr is not None else None,
        "mean_ssim": round(ssim, 5) if ssim is not None else None,
        "mean_alpha_iou": round(aiou, 5) if aiou is not None else None,
        "tenengrad_ratio_vs_gt": round(ten_ratio, 4) if ten_ratio is not None else None,
        "tenengrad_pct": round(ten_ratio * 100.0, 1) if ten_ratio is not None else None,
        "op_med": round(op_med, 4) if op_med is not None else None,
        "rg_p50_mm": round(rg_p50_mm, 3) if rg_p50_mm is not None else None,
        "eval_res": eval_res,
        "groups": _extract_groups_direct(section, group_order, dataset=dataset),
    }


def extract_old36_metrics(old36_eval_json: Path, pack_old_meta: dict[str, Any]) -> dict[str, Any]:
    """Load Old 36-view benchmark metrics (`503.74s | 35.556 dB | Ten 94.1% | op 0.100`)."""
    wall_s = OLD36_DEFAULT_WALL_S
    steps = OLD36_DEFAULT_STEPS
    n_splats = OLD36_DEFAULT_SPLATS
    psnr_db = OLD36_DEFAULT_PSNR_DB
    bbox_db = OLD36_DEFAULT_BBOX_DB
    alpha_iou = OLD36_DEFAULT_IOU
    ten_ratio = OLD36_DEFAULT_TEN_RATIO
    mean_ssim: float | None = None

    if old36_eval_json.exists():
        try:
            raw = json.loads(old36_eval_json.read_text(encoding="utf-8"))
            s12 = raw.get("stage12_summary", {})
            st2 = s12.get("stage2", {})
            ev = raw.get("eval_1024px_36views_s3_dca_stage2", {})
            wall_s = _to_float(st2.get("stage2_brush_s")) or wall_s
            steps = _to_int(st2.get("total_steps")) or steps
            n_splats = _to_int(ev.get("n_splats") or st2.get("ply_splats")) or n_splats
            psnr_db = _to_float(ev.get("mean_psnr_db")) or psnr_db
            bbox_db = _to_float(ev.get("mean_bbox_psnr_db")) or bbox_db
            alpha_iou = _to_float(ev.get("mean_alpha_iou")) or alpha_iou
            ten_ratio = _to_float(ev.get("tenengrad_ratio_vs_gt")) or ten_ratio
            mean_ssim = _to_float(ev.get("mean_ssim") or ev.get("ssim"))
        except Exception as exc:
            print(f"[Warn] Failed parsing old36 eval JSON {old36_eval_json}: {exc}", flush=True)

    op_med = _to_float(pack_old_meta.get("opMed"))
    if op_med is None or op_med <= 0.0:
        op_med = OLD36_DEFAULT_OP_MED
    rg_p50_mm = _to_float(pack_old_meta.get("medianScaleMm"))
    if rg_p50_mm is None or rg_p50_mm <= 0.0:
        rg_p50_mm = OLD36_DEFAULT_RG_P50_MM

    return {
        "label": "Old 36 (S3+DCA)",
        "time_s": round(wall_s, 2),
        "steps": steps,
        "stop_reason": f"fixed_{steps}_steps",
        "n_splats": n_splats,
        "packed_splats": int(pack_old_meta.get("packedSplats") or n_splats),
        "mean_psnr_db": round(psnr_db, 3),
        "mean_bbox_psnr_db": round(bbox_db, 3),
        "mean_ssim": round(mean_ssim, 5) if mean_ssim is not None else None,
        "mean_alpha_iou": round(alpha_iou, 5),
        "tenengrad_ratio_vs_gt": round(ten_ratio, 4),
        "tenengrad_pct": round(ten_ratio * 100.0, 1),
        "op_med": round(op_med, 4),
        "rg_p50_mm": round(rg_p50_mm, 3),
        "eval_res": 1024,
        "groups": {},
    }


def extract_v3_ab_metrics(
    raw_summary: dict[str, Any],
    pack_base_meta: dict[str, Any],
    pack_hyb_meta: dict[str, Any],
    old36_ref: dict[str, Any],
    group_counts: dict[str, int],
    dataset: str,
) -> dict[str, Any]:
    """Build normalized v3 A/B metrics dict across `v3_baseline`, `v3_hybrid`, and `old36_ref`."""
    group_order, group_styles = DATASET_GROUP_CONFIGS[dataset]

    sec_base = _pick_dict(raw_summary, ("v3_baseline", "baseline", "abpg_baseline", "baseline_v3"))
    sec_hyb = _pick_dict(raw_summary, ("v3_hybrid", "hybrid", "bregman_hybrid", "v5_hybrid", "hybrid_v3"))
    sec_spd = _pick_dict(raw_summary, ("v3_vs_baseline", "speedups_and_savings", "v5_vs_baseline", "hybrid_vs_baseline"))

    base_m = _normalize_branch_metrics(
        sec_base,
        "Stage 2 v3 Baseline",
        pack_base_meta,
        sec_spd,
        ("baseline_total_updates", "baseline_updates", "baseline_steps"),
        group_order,
        dataset=dataset,
    )
    hyb_m = _normalize_branch_metrics(
        sec_hyb,
        "Stage 2 v3 Hybrid",
        pack_hyb_meta,
        sec_spd,
        ("hybrid_total_updates", "hybrid_updates", "hybrid_steps"),
        group_order,
        dataset=dataset,
    )

    wall_speedup: float | None = None
    if base_m["time_s"] and hyb_m["time_s"] and hyb_m["time_s"] > 0.0:
        wall_speedup = round(base_m["time_s"] / hyb_m["time_s"], 3)
    if wall_speedup is None:
        wall_speedup = _to_float(_pick_first_key(sec_spd, ("wall_time_speedup", "time_speedup", "speedup")))

    time_saved_s = None
    if base_m["time_s"] is not None and hyb_m["time_s"] is not None:
        time_saved_s = round(base_m["time_s"] - hyb_m["time_s"], 2)

    step_delta = None
    step_reduction_pct = None
    if base_m["steps"] is not None and hyb_m["steps"] is not None and base_m["steps"] > 0:
        step_delta = hyb_m["steps"] - base_m["steps"]
        step_reduction_pct = round(100.0 * (base_m["steps"] - hyb_m["steps"]) / base_m["steps"], 2)

    psnr_delta = None
    if base_m["mean_psnr_db"] is not None and hyb_m["mean_psnr_db"] is not None:
        psnr_delta = round(hyb_m["mean_psnr_db"] - base_m["mean_psnr_db"], 3)

    bbox_delta = None
    if base_m["mean_bbox_psnr_db"] is not None and hyb_m["mean_bbox_psnr_db"] is not None:
        bbox_delta = round(hyb_m["mean_bbox_psnr_db"] - base_m["mean_bbox_psnr_db"], 3)

    ssim_delta = None
    if base_m["mean_ssim"] is not None and hyb_m["mean_ssim"] is not None:
        ssim_delta = round(hyb_m["mean_ssim"] - base_m["mean_ssim"], 5)

    group_deltas: dict[str, float] = {}
    for gk in group_order:
        va = base_m["groups"].get(gk)
        vb = hyb_m["groups"].get(gk)
        if va is not None and vb is not None:
            group_deltas[gk] = round(vb - va, 3)

    speedup_vs_old36 = None
    if old36_ref.get("time_s") and hyb_m["time_s"] and hyb_m["time_s"] > 0.0:
        speedup_vs_old36 = round(float(old36_ref["time_s"]) / hyb_m["time_s"], 3)

    psnr_diff_vs_old36 = None
    if old36_ref.get("mean_psnr_db") is not None and hyb_m["mean_psnr_db"] is not None:
        psnr_diff_vs_old36 = round(hyb_m["mean_psnr_db"] - float(old36_ref["mean_psnr_db"]), 3)

    group_labels = {gk: group_styles[gk]["short"] for gk in group_order}

    return {
        "schema": "stage2_v3_bregman_abpg_v5",
        "dataset": dataset,
        "viewer_kind": "ab_v3",
        "group_order": list(group_order),
        "group_labels": group_labels,
        "group_counts": {k: int(group_counts.get(k, 0)) for k in group_order},
        "baseline": base_m,
        "v3_hybrid": hyb_m,
        "old36_ref": old36_ref,
        "deltas": {
            "time_speedup": wall_speedup,
            "time_saved_s": time_saved_s,
            "step_delta": step_delta,
            "step_reduction_pct": step_reduction_pct,
            "psnr_delta_db": psnr_delta,
            "bbox_psnr_delta_db": bbox_delta,
            "ssim_delta": ssim_delta,
            "group_deltas": group_deltas,
            "speedup_vs_old36": speedup_vs_old36,
            "psnr_diff_vs_old36": psnr_diff_vs_old36,
        },
    }


_EXTRA_COMPACT_HUD_CSS = """  .hud {
    width: 292px;
    max-width: min(292px, calc(100vw - 24px));
  }
  .audit-card {
    width: 292px;
    max-width: min(292px, calc(100vw - 24px));
  }
  #splitBadgeLeft { left: 314px; }
  #splitBadgeRight { right: 314px; }
  .hud-mini-box {
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid rgba(130, 165, 220, 0.16);
    border-radius: 7px;
    padding: 5px 7px;
    margin-bottom: 7px;
    font-size: 9.4px;
    line-height: 1.44;
  }
  .hud-mini-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 5px;
  }
  .hud-mini-row .mk { color: var(--muted); white-space: nowrap; }
  .hud-mini-row .mv {
    color: #f1f5f9;
    font-weight: 650;
    text-align: right;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }
  .hud-mini-row .mv.hi { color: var(--green); }
  .hud-mini-row .mv.gold { color: var(--accent-hi); }
  .hud-mini-row .mv.cyan { color: var(--cyan); }
"""


def _render_base_template(
    title: str,
    single_mode: bool,
    pack_a: dict[str, Any],
    pack_b: dict[str, Any],
    comp_metrics: dict[str, Any],
    named_presets: dict[str, Any],
    ring_presets: list[dict[str, Any]],
) -> str:
    empty_pack = {
        "meta": pack_b["meta"],
        "b64Pos": "",
        "b64Cov": "",
        "b64Rgba": "",
        "b64Sh1": "",
        "b64Sh2": "",
    }
    pa = empty_pack if single_mode else pack_a
    return (
        mod_s04.SPLIT_HTML_TEMPLATE.replace("__PAGE_TITLE__", title)
        .replace("__SINGLE_MODE_BOOL__", "true" if single_mode else "false")
        .replace("__MODEL_A_META_JSON__", json.dumps(pa["meta"], ensure_ascii=False))
        .replace("__MODEL_B_META_JSON__", json.dumps(pack_b["meta"], ensure_ascii=False))
        .replace("__COMPARISON_METRICS_JSON__", json.dumps(comp_metrics, ensure_ascii=False))
        .replace("__NAMED_PRESETS_JSON__", json.dumps(named_presets, ensure_ascii=False))
        .replace("__PRESET_VIEWS_JSON__", json.dumps(ring_presets, ensure_ascii=False))
        .replace("__A_POS__", pa["b64Pos"])
        .replace("__A_COV__", pa["b64Cov"])
        .replace("__A_RGBA__", pa["b64Rgba"])
        .replace("__A_SH1__", pa["b64Sh1"])
        .replace("__A_SH2__", pa["b64Sh2"])
        .replace("__B_POS__", pack_b["b64Pos"])
        .replace("__B_COV__", pack_b["b64Cov"])
        .replace("__B_RGBA__", pack_b["b64Rgba"])
        .replace("__B_SH1__", pack_b["b64Sh1"])
        .replace("__B_SH2__", pack_b["b64Sh2"])
    )


_COMMON_METRICS_JS = r"""function fmtNum(v, digits, suffix) {
  if (typeof v !== "number" || !isFinite(v)) return "N/A";
  return v.toFixed(digits) + (suffix || "");
}

function fmtSigned(v, digits, suffix) {
  if (typeof v !== "number" || !isFinite(v)) return "N/A";
  return (v >= 0 ? "+" : "") + v.toFixed(digits) + (suffix || "");
}

function fmtTenPct(m) {
  if (!m) return "N/A";
  if (typeof m.tenengrad_pct === "number" && isFinite(m.tenengrad_pct)) {
    return m.tenengrad_pct.toFixed(1) + "%";
  }
  if (typeof m.tenengrad_ratio_vs_gt === "number" && isFinite(m.tenengrad_ratio_vs_gt)) {
    return (m.tenengrad_ratio_vs_gt * 100.0).toFixed(1) + "%";
  }
  return "N/A";
}

function fmtGroupsLine(groups, order, labels) {
  if (!groups) return "N/A";
  const parts = [];
  const ks = Array.isArray(order) && order.length ? order : Object.keys(groups);
  for (const gk of ks) {
    if (typeof groups[gk] === "number" && isFinite(groups[gk])) {
      const lbl = (labels && labels[gk]) ? labels[gk] : gk;
      parts.push(lbl + ":" + groups[gk].toFixed(1));
    }
  }
  return parts.length ? (parts.join(" ") + " dB") : "PSNR @1024px";
}

function populateMetricsHud() {
  const cm = COMPARISON_METRICS || {};
  const kind = cm.viewer_kind || "ab_v3";
  const bA = (kind === "old36_vs_v3" ? cm.old36_ref : cm.baseline) || {};
  const vB = cm.v3_hybrid || {};
  const oldRef = cm.old36_ref || {};
  const d = cm.deltas || {};
  const gOrder = cm.group_order || [];
  const gLabels = cm.group_labels || {};

  const nA = bA.n_splats || MODEL_A_META.rawActiveSplats || MODEL_A_META.packedSplats || 0;
  const nB = vB.n_splats || MODEL_B_META.rawActiveSplats || MODEL_B_META.packedSplats || 0;
  const rgB = (typeof vB.rg_p50_mm === "number") ? vB.rg_p50_mm : (MODEL_B_META.medianScaleMm || 0);
  const opB = (typeof vB.op_med === "number") ? vB.op_med : (MODEL_B_META.opMed || 0);
  const opA = (typeof bA.op_med === "number") ? bA.op_med : (MODEL_A_META.opMed || 0);
  const rgA = (typeof bA.rg_p50_mm === "number") ? bA.rg_p50_mm : (MODEL_A_META.medianScaleMm || 0);

  const tA = bA.time_s;
  const tB = vB.time_s;
  const spd = (typeof tA === "number" && typeof tB === "number" && tB > 0) ? (tA / tB) : d.time_speedup;

  const stA = bA.steps;
  const stB = vB.steps;
  const pA = bA.mean_psnr_db;
  const pB = vB.mean_psnr_db;
  const bbA = bA.mean_bbox_psnr_db;
  const bbB = vB.mean_bbox_psnr_db;
  const ssimA = bA.mean_ssim;
  const ssimB = vB.mean_ssim;
  const iouA = bA.mean_alpha_iou;
  const iouB = vB.mean_alpha_iou;

  const oldWall = oldRef.time_s || 503.74;
  const oldPsnr = oldRef.mean_psnr_db || 35.556;
  const spdOld = (typeof tB === "number" && tB > 0) ? (oldWall / tB) : d.speedup_vs_old36;
  const psnrDiffOld = (typeof pB === "number") ? (pB - oldPsnr) : d.psnr_diff_vs_old36;

  const elSplats = document.getElementById("statSplats");
  const elSteps = document.getElementById("statSteps");
  const elPsnr = document.getElementById("statPsnr");
  const elStopA = document.getElementById("hudStopA");
  const elStopB = document.getElementById("hudStopB");
  const elTiers = document.getElementById("hudTiers");
  const elSpeed = document.getElementById("hudSpeedup");
  const elVsOld = document.getElementById("hudVsOld36");

  if (SINGLE_MODE_ONLY) {
    if (elSplats) elSplats.textContent = nB.toLocaleString() + " (SH" + modelB.shDegree + ")";
    if (elSteps) {
      elSteps.textContent = stB
        ? (stB.toLocaleString() + (typeof d.step_reduction_pct === "number" && d.step_reduction_pct !== 0
            ? (" (" + (d.step_reduction_pct > 0 ? "-" : "+") + Math.abs(d.step_reduction_pct).toFixed(0) + "%)")
            : ""))
        : (tB ? fmtNum(tB, 1, "s") : "Done");
    }
    if (elPsnr) elPsnr.textContent = fmtNum(pB, 2, " dB");
  } else if (viewMode === "A") {
    if (elSplats) elSplats.textContent = nA.toLocaleString() + " (SH" + modelA.shDegree + ")";
    if (elSteps) elSteps.textContent = tA ? fmtNum(tA, 1, "s") : (stA ? stA.toLocaleString() : "Ref");
    if (elPsnr) elPsnr.textContent = fmtNum(pA, 2, " dB");
  } else if (viewMode === "B") {
    if (elSplats) elSplats.textContent = nB.toLocaleString() + " (SH" + modelB.shDegree + ")";
    if (elSteps) elSteps.textContent = tB ? fmtNum(tB, 1, "s") : (stB ? stB.toLocaleString() : "Done");
    if (elPsnr) elPsnr.textContent = fmtNum(pB, 2, " dB");
  } else {
    if (elSplats) elSplats.textContent = fmtK(nA) + " \u2192 " + fmtK(nB);
    if (elSteps) {
      if (typeof tA === "number" && typeof tB === "number") {
        elSteps.textContent = tA.toFixed(1) + "s \u2192 " + tB.toFixed(1) + "s";
      } else {
        elSteps.textContent = (stA && stB) ? (stA + " \u2192 " + stB) : (stB ? String(stB) : "Done");
      }
    }
    if (elPsnr) {
      elPsnr.textContent = (typeof pA === "number" && typeof pB === "number")
        ? (pA.toFixed(2) + " \u2192 " + pB.toFixed(2) + " dB")
        : fmtNum(pB, 2, " dB");
    }
  }

  if (elSpeed) {
    if (typeof spd === "number" && typeof tA === "number" && typeof tB === "number") {
      elSpeed.textContent = spd.toFixed(2) + "\u00d7 (" + tA.toFixed(1) + "s \u2192 " + tB.toFixed(1) + "s)";
    } else if (typeof tB === "number") {
      elSpeed.textContent = tB.toFixed(1) + "s";
    } else {
      elSpeed.textContent = fmtNum(spd, 2, "\u00d7");
    }
  }
  if (elVsOld) {
    if (kind === "old36_vs_v3") {
      const sim = cm.sim3_alignment || {};
      const rmse = (typeof sim.align_rmse_mm === "number") ? sim.align_rmse_mm : (sim.old_to_gt_rmse_mm || 0.0);
      elVsOld.textContent = "Align " + fmtNum(rmse, 2, "mm") + " | " + fmtSigned(psnrDiffOld, 2, " dB");
    } else if (typeof spdOld === "number" && typeof psnrDiffOld === "number") {
      elVsOld.textContent = spdOld.toFixed(2) + "\u00d7 nhanh | " + fmtSigned(psnrDiffOld, 2, " dB");
    } else {
      elVsOld.textContent = fmtSigned(psnrDiffOld, 2, " dB");
    }
  }

  if (elStopA) elStopA.textContent = bA.stop_reason || "converged";
  if (elStopB) elStopB.textContent = vB.stop_reason || "converged";
  if (elTiers) {
    elTiers.textContent = "Ten " + fmtTenPct(vB) + " | op " + fmtNum(opB, 3, "") + " | rg " + fmtNum(rgB, 2, "mm");
  }

  const gA = bA.groups || {};
  const gB = vB.groups || {};
  const rows = [];

  if (kind === "old36_vs_v3") {
    const sim = cm.sim3_alignment || {};
    const rmse = (typeof sim.align_rmse_mm === "number") ? sim.align_rmse_mm : (sim.old_to_gt_rmse_mm || 0.0);
    rows.push([
      "Speedup (Old36 \u2192 v3)",
      (typeof spd === "number" ? spd.toFixed(2) + "\u00d7 " : "") + "(" + fmtNum(tA, 1, "s") + " \u2192 " + fmtNum(tB, 1, "s") + ")",
      "gold"
    ]);
    rows.push([
      "PSNR @1024px (Old36 \u2192 v3)",
      fmtNum(pA, 2, "") + " \u2192 " + fmtNum(pB, 2, " dB") + " (" + fmtSigned(psnrDiffOld, 2, "") + ")",
      "gold"
    ]);
    rows.push([
      "Old 36 (BBox | Ten | op)",
      fmtNum(bbA, 2, " dB") + " | " + fmtTenPct(bA) + " | " + fmtNum(opA, 3, ""),
      ""
    ]);
    rows.push([
      "v3 Hyb BBox PSNR | Ten",
      fmtNum(bbB, 2, " dB") + " | " + fmtTenPct(vB),
      "hi"
    ]);
    rows.push([
      "v3 Hyb op_med | rg_p50",
      "op " + fmtNum(opB, 3, "") + " | rg " + fmtNum(rgB, 2, " mm"),
      "hi"
    ]);
    rows.push([
      "v3 Hyb SSIM | Alpha-IoU",
      fmtNum(ssimB, 4, "") + " | " + fmtNum(iouB, 4, ""),
      ""
    ]);
    rows.push([
      "Updates (Old36 \u2192 v3)",
      (stA ? stA.toLocaleString() : "4,400") + " \u2192 " + (stB ? stB.toLocaleString() : "N/A"),
      ""
    ]);
    if (gOrder.length >= 4 && typeof gB[gOrder[0]] === "number") {
      rows.push([
        (gLabels[gOrder[0]] || gOrder[0]) + " | " + (gLabels[gOrder[1]] || gOrder[1]),
        fmtNum(gB[gOrder[0]], 2, " dB") + " | " + fmtNum(gB[gOrder[1]], 2, " dB"),
        ""
      ]);
      rows.push([
        (gLabels[gOrder[2]] || gOrder[2]) + " | " + (gLabels[gOrder[3]] || gOrder[3]),
        fmtNum(gB[gOrder[2]], 2, " dB") + " | " + fmtNum(gB[gOrder[3]], 2, " dB"),
        "hi"
      ]);
    }
    rows.push([
      "Align Frame (Stage1b)",
      rmse === 0 ? "0.000 mm (Exact Identity)" : ("Sim(3) " + fmtNum(rmse, 2, " mm")),
      ""
    ]);
    rows.push([
      "Splats (Old36 \u2192 v3)",
      fmtK(nA) + " \u2192 " + fmtK(nB) + " (rg " + fmtNum(rgA, 2, "") + "\u2192" + fmtNum(rgB, 2, "mm") + ")",
      "gold"
    ]);
  } else {
    const baseRun = cm.baseline || {};
    const bSpd = d.time_speedup;
    const btA = baseRun.time_s;
    const bstA = baseRun.steps;
    const bpA = baseRun.mean_psnr_db;
    const bbbA = baseRun.mean_bbox_psnr_db;
    const bssimA = baseRun.mean_ssim;
    const biouA = baseRun.mean_alpha_iou;
    const bopA = (typeof baseRun.op_med === "number") ? baseRun.op_med : (MODEL_A_META.opMed || 0);
    const brgA = (typeof baseRun.rg_p50_mm === "number") ? baseRun.rg_p50_mm : (MODEL_A_META.medianScaleMm || 0);
    const bgA = baseRun.groups || {};
    const bnA = baseRun.n_splats || MODEL_A_META.rawActiveSplats || MODEL_A_META.packedSplats || 0;

    rows.push([
      "Wall Speedup (Base \u2192 Hyb)",
      (typeof bSpd === "number" ? bSpd.toFixed(2) + "\u00d7 " : "") + "(" + fmtNum(btA, 1, "s") + " \u2192 " + fmtNum(tB, 1, "s") + ")",
      "gold"
    ]);
    rows.push([
      "Vs Old 36 (" + oldWall.toFixed(1) + "s, " + oldPsnr.toFixed(2) + "dB)",
      (typeof spdOld === "number" ? spdOld.toFixed(2) + "\u00d7 faster | " : "") + fmtSigned(psnrDiffOld, 2, " dB"),
      "hi"
    ]);
    rows.push([
      "Updates (Base \u2192 Hyb)",
      (bstA ? bstA.toLocaleString() : "N/A") + " \u2192 " + (stB ? stB.toLocaleString() : "N/A") +
        (typeof d.step_reduction_pct === "number" && d.step_reduction_pct !== 0
          ? (" (" + (d.step_reduction_pct > 0 ? "-" : "+") + Math.abs(d.step_reduction_pct).toFixed(1) + "%)")
          : ""),
      "hi"
    ]);
    rows.push(["Stop (Base | Hyb)", (baseRun.stop_reason || "converged") + " | " + (vB.stop_reason || "converged"), ""]);
    rows.push([
      "PSNR @1024px (Base \u2192 Hyb)",
      fmtNum(bpA, 2, "") + " \u2192 " + fmtNum(pB, 2, " dB") + " (" + fmtSigned(d.psnr_delta_db, 2, "") + ")",
      "gold"
    ]);
    rows.push([
      "BBox PSNR (Base \u2192 Hyb)",
      fmtNum(bbbA, 2, "") + " \u2192 " + fmtNum(bbB, 2, " dB"),
      ""
    ]);
    rows.push([
      "Tenengrad % (Base \u2192 Hyb)",
      fmtTenPct(baseRun) + " \u2192 " + fmtTenPct(vB),
      "hi"
    ]);
    rows.push([
      "op_med | rg_p50 (v3 Hyb)",
      "op " + fmtNum(bopA, 3, "") + "\u2192" + fmtNum(opB, 3, "") + " | " + fmtNum(brgA, 2, "") + "\u2192" + fmtNum(rgB, 2, "mm"),
      "hi"
    ]);
    rows.push([
      "SSIM | IoU (v3 Hyb)",
      fmtNum(bssimA, 4, "") + "\u2192" + fmtNum(ssimB, 4, "") + " | " + fmtNum(iouB, 4, ""),
      ""
    ]);
    for (let gi = 0; gi < gOrder.length; gi++) {
      const gk = gOrder[gi];
      if (typeof gB[gk] === "number") {
        rows.push([
          (gLabels[gk] || gk) + " (Base \u2192 Hyb)",
          fmtNum(bgA[gk], 2, "") + " \u2192 " + fmtNum(gB[gk], 2, " dB"),
          gi === gOrder.length - 1 ? "hi" : ""
        ]);
      }
    }
    rows.push([
      "Splats (FP16 Cov / SH" + modelB.shDegree + ")",
      fmtK(bnA) + " \u2192 " + fmtK(nB) + " | " + rgB.toFixed(2) + "mm",
      "gold"
    ]);
  }

  const tbl = document.getElementById("auditTable");
  if (tbl) {
    tbl.innerHTML = rows.map(function (r) {
      return "<div class='audit-row'><span class='rk'>" + r[0] + "</span><span class='rv " + r[2] + "'>" + r[1] + "</span></div>";
    }).join("");
  }
}

"""


def _apply_split_common_chrome(
    html: str,
    pill_a: str,
    pill_b: str,
    pill_split: str,
    badge_left: str,
    badge_right: str,
    bar_left: str,
    bar_right: str,
    hud_h1: str,
    hud_sub: str,
    stat_splats_lbl: str,
    stat_steps_lbl: str,
    stat_psnr_lbl: str,
    mini_rows_html: str,
    audit_title: str,
) -> str:
    html = _replace_once(
        html,
        "  @media (max-width: 980px) {",
        _EXTRA_COMPACT_HUD_CSS + "  @media (max-width: 980px) {",
        "split_extra_css",
    )
    html = _replace_once(
        html,
        '  <button type="button" class="view-pill" data-mode="A" id="btnViewA">1. Trước Nâng Cấp</button>\n'
        '  <button type="button" class="view-pill" data-mode="B" id="btnViewB">2. Sau Nâng Cấp</button>\n'
        '  <button type="button" class="view-pill active" data-mode="split" id="btnViewSplit">3. Kéo Thanh So Sánh Trước/Sau</button>',
        f'  <button type="button" class="view-pill" data-mode="A" id="btnViewA">{pill_a}</button>\n'
        f'  <button type="button" class="view-pill" data-mode="B" id="btnViewB">{pill_b}</button>\n'
        f'  <button type="button" class="view-pill active" data-mode="split" id="btnViewSplit">{pill_split}</button>',
        "split_topbar",
    )
    html = _replace_once(
        html,
        '  <div class="split-badge" id="splitBadgeLeft">&#9668; TRƯỚC NÂNG CẤP (960px)</div>\n'
        '  <div class="split-badge" id="splitBadgeRight">SAU NÂNG CẤP (Zoom 1536px) &#9658;</div>',
        f'  <div class="split-badge" id="splitBadgeLeft">{badge_left}</div>\n'
        f'  <div class="split-badge" id="splitBadgeRight">{badge_right}</div>',
        "split_badges",
    )
    html = _replace_once(
        html,
        '  <span class="lbl-a">Trước (960px)</span>\n'
        '  <input type="range" id="splitRangeSlider" min="0" max="100" step="1" value="50" aria-label="Thanh kéo so sánh Trước / Sau nâng cấp">\n'
        '  <span id="splitRangeVal">50% | 50%</span>\n'
        '  <span class="lbl-b">Sau (1536px)</span>',
        f'  <span class="lbl-a">{bar_left}</span>\n'
        '  <input type="range" id="splitRangeSlider" min="0" max="100" step="1" value="50" aria-label="Thanh kéo so sánh 50/50">\n'
        '  <span id="splitRangeVal">50% | 50%</span>\n'
        f'  <span class="lbl-b">{bar_right}</span>',
        "split_compare_bar",
    )

    old_hud_top = (
        "  <h1>Eastern Swordsman — Trước &amp; Sau</h1>\n"
        '  <div class="sub">Khóa cứng 1 camera 3D thực tế: Baseline 960px (377s) vs Zoom-Opt 1536px (SH1).</div>\n\n'
        '  <div class="stats">\n'
        '    <div class="stat"><div class="k">Đốm Hoạt Động</div><div class="v gold" id="statSplats">--</div></div>\n'
        '    <div class="stat"><div class="k">Bán Kính Đốm 3D</div><div class="v hi" id="statScale">--</div></div>\n'
        '    <div class="stat"><div class="k">PSNR (GT 960px)</div><div class="v cyan" id="statPsnr">--</div></div>\n'
        '    <div class="stat"><div class="k">Khung Hình / Sort</div><div class="v" id="statFps">-- FPS</div></div>\n'
        "  </div>"
    )
    new_hud_top = (
        f"  <h1>{hud_h1}</h1>\n"
        f'  <div class="sub">{hud_sub}</div>\n\n'
        '  <div class="stats">\n'
        f'    <div class="stat"><div class="k">{stat_splats_lbl}</div><div class="v gold" id="statSplats">...</div></div>\n'
        f'    <div class="stat"><div class="k">{stat_steps_lbl}</div><div class="v hi" id="statSteps">...</div></div>\n'
        f'    <div class="stat"><div class="k">{stat_psnr_lbl}</div><div class="v cyan" id="statPsnr">...</div></div>\n'
        '    <div class="stat"><div class="k">FPS / Sort</div><div class="v" id="statFps">... FPS</div></div>\n'
        "  </div>\n"
        '  <div class="hud-mini-box">\n'
        f"{mini_rows_html}\n"
        "  </div>"
    )
    html = _replace_once(html, old_hud_top, new_hud_top, "split_hud_header")

    old_presets_html = """  <div class="section-lbl">Góc Macro Toàn Thân &amp; Chi Tiết</div>
  <button type="button" class="ctrl active" id="btnFullbody" style="width:100%;margin-bottom:5px;font-weight:700;">Toàn Thân 3/4</button>
  <button type="button" class="macro-cta" id="btnMacroFace">&#128269; Zoom Khuôn Mặt &amp; Trâm Cài</button>
  <div class="btn-row">
    <button type="button" class="ctrl" id="btnSword">&#9876;&#65039; Zoom Kiếm &amp; Hoa Văn Áo</button>
    <button type="button" class="ctrl" id="btnPlum">&#127800; Zoom Cành Mai &amp; Bình</button>
    <button type="button" class="ctrl" id="btnShoes">&#128096; Zoom Hài &amp; 4 Chân Bàn</button>
  </div>
  <div class="btn-row" id="colmapPresetRow"></div>"""

    new_presets_html = """  <div class="section-lbl">Camera Presets (Front &amp; Back)</div>
  <div class="btn-row">
    <button type="button" class="ctrl active" id="btnFullbody" style="flex:1;font-weight:700;">Fullbody</button>
    <button type="button" class="ctrl" id="btnBackView" style="flex:1;font-weight:650;">Back View</button>
  </div>
  <button type="button" class="macro-cta" id="btnMacroFace">&#128269; Face Macro</button>
  <div class="btn-row">
    <button type="button" class="ctrl" id="btnPlum">&#127800; Plum Macro</button>
    <button type="button" class="ctrl" id="btnSword">&#9876;&#65039; Sword</button>
    <button type="button" class="ctrl" id="btnUnderside">&#11015;&#65039; Bottom</button>
  </div>
  <div class="btn-row" id="colmapPresetRow"></div>"""
    html = _replace_once(html, old_presets_html, new_presets_html, "split_presets_html")

    html = _replace_once(
        html,
        '<span class="ttl">Hiệu Năng &amp; Chất Lượng (Trước &rarr; Sau)</span>',
        f'<span class="ttl">{audit_title}</span>',
        "split_audit_title",
    )

    html = _replace_span(
        html,
        "function populateMetricsHud() {",
        "function setViewMode(mode) {",
        _COMMON_METRICS_JS,
        "split_populate_metrics",
    )

    old_preset_js = """function highlightPresetBtn(activeBtn) {
  document.querySelectorAll("#btnFullbody, #btnMacroFace, #btnSword, #btnPlum, #btnShoes, #colmapPresetRow button").forEach(b => {
    b.classList.toggle("active", b === activeBtn);
  });
}

document.getElementById("btnFullbody").onclick = function () {
  const p = NAMED_PRESETS.fullbody;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnMacroFace").onclick = function () {
  const p = NAMED_PRESETS.face;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnSword").onclick = function () {
  const p = NAMED_PRESETS.sword;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnPlum").onclick = function () {
  const p = NAMED_PRESETS.plum;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnShoes").onclick = function () {
  const p = NAMED_PRESETS.shoes;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};"""

    new_preset_js = """function highlightPresetBtn(activeBtn) {
  document.querySelectorAll("#btnFullbody, #btnBackView, #btnMacroFace, #btnSword, #btnPlum, #btnUnderside, #colmapPresetRow button").forEach(b => {
    b.classList.toggle("active", b === activeBtn);
  });
}

document.getElementById("btnFullbody").onclick = function () {
  const p = NAMED_PRESETS.fullbody;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnBackView").onclick = function () {
  const p = NAMED_PRESETS.back || NAMED_PRESETS.fullbody;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnMacroFace").onclick = function () {
  const p = NAMED_PRESETS.face;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnSword").onclick = function () {
  const p = NAMED_PRESETS.sword;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnPlum").onclick = function () {
  const p = NAMED_PRESETS.plum;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnUnderside").onclick = function () {
  const p = NAMED_PRESETS.underside;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};"""
    html = _replace_once(html, old_preset_js, new_preset_js, "split_preset_js")
    html = _replace_once(
        html,
        "camDist = Math.max(0.25, Math.min(25.0, camDist * Math.exp(e.deltaY * 0.001)));",
        "camDist = Math.max(0.25, Math.min(40.0, camDist * Math.exp(e.deltaY * 0.001)));",
        "split_wheel_limit",
    )
    html = _replace_once(
        html,
        "const proj = mat4Perspective(fovRad, W / Math.max(H, 1), 0.04, 100.0);",
        "const proj = mat4Perspective(fovRad, W / Math.max(H, 1), 0.04, 150.0);",
        "split_far_plane",
    )
    return html


def build_split_vs_old36_html(
    pack_old36: dict[str, Any],
    pack_hyb: dict[str, Any],
    comp_metrics: dict[str, Any],
    sim3_info: dict[str, Any],
    named_presets: dict[str, Any],
    ring_presets: list[dict[str, Any]],
) -> str:
    """Build Viewer 1: 50/50 Split-Screen Old 36 vs Stage 2 v3 Hybrid."""
    old_ref = comp_metrics["old36_ref"]
    hyb_ref = comp_metrics["v3_hybrid"]
    old_wall = float(old_ref.get("time_s") or OLD36_DEFAULT_WALL_S)
    old_psnr = float(old_ref.get("mean_psnr_db") or OLD36_DEFAULT_PSNR_DB)
    old_ten = float(old_ref.get("tenengrad_pct") or (OLD36_DEFAULT_TEN_RATIO * 100.0))
    old_op = float(old_ref.get("op_med") or OLD36_DEFAULT_OP_MED)

    hyb_wall = hyb_ref.get("time_s")
    hyb_psnr = hyb_ref.get("mean_psnr_db")
    hyb_ten = hyb_ref.get("tenengrad_pct")
    hyb_op = hyb_ref.get("op_med")

    old_tag = f"Old 36 ({old_wall:.1f}s | {old_psnr:.2f} dB | Ten {old_ten:.1f}% | op {old_op:.3f})"
    if hyb_wall is not None and hyb_psnr is not None and hyb_ten is not None and hyb_op is not None:
        hyb_tag = f"Stage 2 v3 Hybrid ({hyb_wall:.1f}s | {hyb_psnr:.2f} dB | Ten {hyb_ten:.1f}% | op {hyb_op:.3f})"
    else:
        hyb_tag = "Stage 2 v3 Hybrid"

    sim3_compact = {k: v for k, v in sim3_info.items() if k not in ("Q_comp", "t_comp")}
    metrics_payload = {
        **comp_metrics,
        "viewer_kind": "old36_vs_v3",
        "sim3_alignment": sim3_compact,
    }

    html = _render_base_template(
        title=f"Eastern Swordsman v3 — {old_tag} vs Stage 2 v3 Hybrid",
        single_mode=False,
        pack_a=pack_old36,
        pack_b=pack_hyb,
        comp_metrics=metrics_payload,
        named_presets=named_presets,
        ring_presets=ring_presets,
    )
    mini_rows = (
        '    <div class="hud-mini-row"><span class="mk">Speedup:</span><span class="mv gold" id="hudSpeedup">...</span></div>\n'
        '    <div class="hud-mini-row"><span class="mk">Align / ΔPSNR:</span><span class="mv cyan" id="hudVsOld36">...</span></div>\n'
        '    <div class="hud-mini-row"><span class="mk">Stop v3 Hyb:</span><span class="mv hi" id="hudStopB">...</span></div>\n'
        '    <div class="hud-mini-row"><span class="mk">v3 Sharp/Geo:</span><span class="mv cyan" id="hudTiers">...</span></div>'
    )
    return _apply_split_common_chrome(
        html=html,
        pill_a=f"1. Old 36 ({old_wall:.1f}s | {old_psnr:.2f} dB)",
        pill_b="2. Stage 2 v3 Hybrid",
        pill_split="3. Split 50/50 (Old 36 | v3 Hybrid)",
        badge_left=f"&#9668; {old_tag}",
        badge_right=f"{hyb_tag} &#9658;",
        bar_left=f"Old 36 ({old_wall:.1f}s | Ten {old_ten:.1f}% | op {old_op:.3f})",
        bar_right="Stage 2 v3 Hybrid",
        hud_h1="Old 36 vs Stage 2 v3 Hybrid",
        hud_sub=f"Left: <b>{old_tag}</b> &middot; Right: <b>Stage 2 v3 Hybrid</b> (Bregman-ABPG + V5).",
        stat_splats_lbl="Splats (Old &rarr; v3)",
        stat_steps_lbl="Wall Time (s)",
        stat_psnr_lbl="PSNR @1024px",
        mini_rows_html=mini_rows,
        audit_title="Old 36 vs Stage 2 v3 Hybrid Audit",
    )


def build_split_ab_v3_html(
    pack_base: dict[str, Any],
    pack_hyb: dict[str, Any],
    comp_metrics: dict[str, Any],
    named_presets: dict[str, Any],
    ring_presets: list[dict[str, Any]],
) -> str:
    """Build Viewer 2: 50/50 Split-Screen Stage 2 v3 Baseline vs v3 Hybrid."""
    metrics_payload = {**comp_metrics, "viewer_kind": "ab_v3"}
    html = _render_base_template(
        title="Eastern Swordsman v3 — v3 Baseline vs v3 Hybrid (Bregman-ABPG + V5)",
        single_mode=False,
        pack_a=pack_base,
        pack_b=pack_hyb,
        comp_metrics=metrics_payload,
        named_presets=named_presets,
        ring_presets=ring_presets,
    )
    mini_rows = (
        '    <div class="hud-mini-row"><span class="mk">Speedup:</span><span class="mv gold" id="hudSpeedup">...</span></div>\n'
        '    <div class="hud-mini-row"><span class="mk">Vs Old 36:</span><span class="mv hi" id="hudVsOld36">...</span></div>\n'
        '    <div class="hud-mini-row"><span class="mk">Stop Base:</span><span class="mv" id="hudStopA">...</span></div>\n'
        '    <div class="hud-mini-row"><span class="mk">Stop Hyb:</span><span class="mv hi" id="hudStopB">...</span></div>\n'
        '    <div class="hud-mini-row"><span class="mk">v3 Sharp/Geo:</span><span class="mv cyan" id="hudTiers">...</span></div>'
    )
    return _apply_split_common_chrome(
        html=html,
        pill_a="1. v3 Baseline",
        pill_b="2. v3 Hybrid",
        pill_split="3. Split 50/50 (v3 Base | v3 Hybrid)",
        badge_left="&#9668; Stage 2 v3 Baseline",
        badge_right="Stage 2 v3 Hybrid &#9658;",
        bar_left="v3 Baseline",
        bar_right="v3 Hybrid",
        hud_h1="v3 Baseline vs v3 Hybrid",
        hud_sub="Left: <b>v3 Baseline</b> &middot; Right: <b>v3 Hybrid</b> (Bregman-ABPG + V5, SH2).",
        stat_splats_lbl="Splats (Base &rarr; Hyb)",
        stat_steps_lbl="Wall Time (s)",
        stat_psnr_lbl="PSNR @1024px",
        mini_rows_html=mini_rows,
        audit_title="Stage 2 v3 A/B Comparison Audit",
    )


def build_hybrid_camera_viewer_html(
    pack_hyb: dict[str, Any],
    comp_metrics: dict[str, Any],
    named_presets: dict[str, Any],
    ring_presets: list[dict[str, Any]],
    cameras: list[dict[str, Any]],
    group_counts: dict[str, int],
    dataset: str,
) -> str:
    """Build Viewer 3: Standalone Stage 2 v3 Hybrid with toggleable 36 dataset-grouped cameras."""
    group_order, group_styles = DATASET_GROUP_CONFIGS[dataset]
    metrics_payload = {**comp_metrics, "viewer_kind": "hybrid_36cams"}
    html = _render_base_template(
        title=f"Eastern Swordsman Stage 2 v3 Hybrid ({dataset}) — Standalone WebGL 2.0 + 36 Cameras",
        single_mode=True,
        pack_a=pack_hyb,
        pack_b=pack_hyb,
        comp_metrics=metrics_payload,
        named_presets=named_presets,
        ring_presets=ring_presets,
    )

    extra_css = (
        _EXTRA_COMPACT_HUD_CSS
        + """  .hud, .audit-card {
    top: 14px;
    max-height: calc(100vh - 28px);
  }
  #labelCanvas {
    position: fixed;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: 5;
  }
  .cam-ctrl-row {
    display: flex;
    align-items: center;
    gap: 4px;
    margin: 5px 0;
  }
  .cam-select {
    flex: 1;
    min-width: 0;
    background: rgba(15, 23, 42, 0.92);
    color: var(--text);
    border: 1px solid rgba(160, 190, 235, 0.28);
    border-radius: 6px;
    padding: 4px 6px;
    font-size: 10.1px;
    font-family: inherit;
    cursor: pointer;
  }
  .cam-legend {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 3px 6px;
    margin: 5px 0 4px;
    padding: 5px 7px;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 7px;
    font-size: 9.2px;
    color: var(--muted);
  }
  .cam-leg-item {
    display: flex;
    align-items: center;
    gap: 5px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .cam-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
  }
  @media (max-width: 980px) {"""
    )
    html = _replace_once(html, "  @media (max-width: 980px) {", extra_css, "hybrid_extra_css")
    html = _replace_once(
        html,
        '<canvas id="glcanvas"></canvas>',
        '<canvas id="glcanvas"></canvas>\n<canvas id="labelCanvas"></canvas>',
        "hybrid_label_canvas",
    )
    html = _replace_once(
        html,
        '  <button type="button" class="view-pill" data-mode="A" id="btnViewA">1. Trước Nâng Cấp</button>\n'
        '  <button type="button" class="view-pill" data-mode="B" id="btnViewB">2. Sau Nâng Cấp</button>\n'
        '  <button type="button" class="view-pill active" data-mode="split" id="btnViewSplit">3. Kéo Thanh So Sánh Trước/Sau</button>',
        '  <button type="button" class="view-pill" data-mode="A" id="btnViewA">1. v3 Baseline</button>\n'
        '  <button type="button" class="view-pill active" data-mode="B" id="btnViewB">2. Stage 2 v3 Hybrid</button>\n'
        '  <button type="button" class="view-pill" data-mode="split" id="btnViewSplit">3. Single 3DGS</button>',
        "hybrid_topbar_cleanup",
    )
    html = _replace_once(
        html,
        '  <div class="split-badge" id="splitBadgeLeft">&#9668; TRƯỚC NÂNG CẤP (960px)</div>\n'
        '  <div class="split-badge" id="splitBadgeRight">SAU NÂNG CẤP (Zoom 1536px) &#9658;</div>',
        '  <div class="split-badge" id="splitBadgeLeft">&#9668; v3 Baseline</div>\n'
        '  <div class="split-badge" id="splitBadgeRight">Stage 2 v3 Hybrid &#9658;</div>',
        "hybrid_badges_cleanup",
    )
    html = _replace_once(
        html,
        '  <span class="lbl-a">Trước (960px)</span>\n'
        '  <input type="range" id="splitRangeSlider" min="0" max="100" step="1" value="50" aria-label="Thanh kéo so sánh Trước / Sau nâng cấp">\n'
        '  <span id="splitRangeVal">50% | 50%</span>\n'
        '  <span class="lbl-b">Sau (1536px)</span>',
        '  <span class="lbl-a">v3 Baseline</span>\n'
        '  <input type="range" id="splitRangeSlider" min="0" max="100" step="1" value="50" aria-label="Split Slider">\n'
        '  <span id="splitRangeVal">50% | 50%</span>\n'
        '  <span class="lbl-b">v3 Hybrid</span>',
        "hybrid_compare_cleanup",
    )

    grp_desc = ", ".join(
        f"{group_styles[gk]['short']} ({group_counts.get(gk, 0)})" for gk in group_order
    )

    old_hud_top = (
        "  <h1>Eastern Swordsman — Trước &amp; Sau</h1>\n"
        '  <div class="sub">Khóa cứng 1 camera 3D thực tế: Baseline 960px (377s) vs Zoom-Opt 1536px (SH1).</div>\n\n'
        '  <div class="stats">\n'
        '    <div class="stat"><div class="k">Đốm Hoạt Động</div><div class="v gold" id="statSplats">--</div></div>\n'
        '    <div class="stat"><div class="k">Bán Kính Đốm 3D</div><div class="v hi" id="statScale">--</div></div>\n'
        '    <div class="stat"><div class="k">PSNR (GT 960px)</div><div class="v cyan" id="statPsnr">--</div></div>\n'
        '    <div class="stat"><div class="k">Khung Hình / Sort</div><div class="v" id="statFps">-- FPS</div></div>\n'
        "  </div>"
    )
    new_hud_top = (
        f"  <h1>v3 Hybrid (36 Cam &middot; {dataset})</h1>\n"
        f'  <div class="sub">{grp_desc} &middot; SH2 / Adaptive FP16.</div>\n\n'
        '  <div class="stats">\n'
        '    <div class="stat"><div class="k">Active Splats</div><div class="v gold" id="statSplats">...</div></div>\n'
        '    <div class="stat"><div class="k">Updates (v3)</div><div class="v hi" id="statSteps">...</div></div>\n'
        '    <div class="stat"><div class="k">PSNR @1024px</div><div class="v cyan" id="statPsnr">...</div></div>\n'
        '    <div class="stat"><div class="k">FPS / Sort</div><div class="v" id="statFps">... FPS</div></div>\n'
        "  </div>\n"
        '  <div class="hud-mini-box">\n'
        '    <div class="hud-mini-row"><span class="mk">Speedup:</span><span class="mv gold" id="hudSpeedup">...</span></div>\n'
        '    <div class="hud-mini-row"><span class="mk">Vs Old 36:</span><span class="mv hi" id="hudVsOld36">...</span></div>\n'
        '    <div class="hud-mini-row"><span class="mk">Stop v3 Hyb:</span><span class="mv hi" id="hudStopB">...</span></div>\n'
        '    <div class="hud-mini-row"><span class="mk">v3 Sharp/Geo:</span><span class="mv cyan" id="hudTiers">...</span></div>\n'
        "  </div>"
    )
    html = _replace_once(html, old_hud_top, new_hud_top, "hybrid_hud_header")

    filter_btns_html = "\n".join(
        f'    <button type="button" class="ctrl active" id="btnFilterG{idx}">'
        f'{group_styles[gk]["btn"]} ({group_counts.get(gk, 0)})</button>'
        for idx, gk in enumerate(group_order)
    )
    legend_items_html = "\n".join(
        f'    <div class="cam-leg-item"><span class="cam-dot" style="background:{group_styles[gk]["hex"]}"></span>'
        f'{group_styles[gk]["btn"]} ({group_counts.get(gk, 0)})</div>'
        for gk in group_order
    )

    old_hud_presets = """  <div class="section-lbl">Góc Macro Toàn Thân &amp; Chi Tiết</div>
  <button type="button" class="ctrl active" id="btnFullbody" style="width:100%;margin-bottom:5px;font-weight:700;">Toàn Thân 3/4</button>
  <button type="button" class="macro-cta" id="btnMacroFace">&#128269; Zoom Khuôn Mặt &amp; Trâm Cài</button>
  <div class="btn-row">
    <button type="button" class="ctrl" id="btnSword">&#9876;&#65039; Zoom Kiếm &amp; Hoa Văn Áo</button>
    <button type="button" class="ctrl" id="btnPlum">&#127800; Zoom Cành Mai &amp; Bình</button>
    <button type="button" class="ctrl" id="btnShoes">&#128096; Zoom Hài &amp; 4 Chân Bàn</button>
  </div>
  <div class="btn-row" id="colmapPresetRow"></div>"""

    new_hud_presets = f"""  <div class="section-lbl">Camera Presets &amp; 36 Views</div>
  <button type="button" class="ctrl active" id="btnOverviewCams" style="width:100%;margin-bottom:5px;font-weight:700;">&#127760; Overview 36 Cams</button>
  <div class="btn-row">
    <button type="button" class="ctrl" id="btnFullbody" style="flex:1;font-weight:650;">Fullbody</button>
    <button type="button" class="ctrl" id="btnBackView" style="flex:1;font-weight:650;">Back View</button>
    <button type="button" class="ctrl" id="btnTopdownCams" style="flex:1;font-weight:650;">Top-Down</button>
  </div>
  <button type="button" class="macro-cta" id="btnMacroFace">&#128269; Face Macro</button>
  <div class="btn-row">
    <button type="button" class="ctrl" id="btnPlum">&#127800; Plum Macro</button>
    <button type="button" class="ctrl" id="btnSword">&#9876;&#65039; Sword</button>
    <button type="button" class="ctrl" id="btnUnderside">&#11015;&#65039; Bottom</button>
  </div>
  <div class="btn-row" id="colmapPresetRow"></div>

  <div class="section-lbl">36 Camera Frustums (C00..C35)</div>
  <div class="btn-row">
    <button type="button" class="ctrl active" id="btnShowCams">Show Cams</button>
    <button type="button" class="ctrl active" id="btnShowRays">Rays</button>
    <button type="button" class="ctrl active" id="btnShowLabels">Labels</button>
  </div>
  <div class="btn-row">
{filter_btns_html}
  </div>
  <div class="slider-row">
    <label for="camSizeSlider">Cam Scale</label>
    <input type="range" id="camSizeSlider" min="0.15" max="1.00" step="0.05" value="0.45">
    <span class="val" id="camSizeVal">0.45 m</span>
  </div>
  <div class="cam-ctrl-row">
    <button type="button" class="ctrl" id="btnPrevCam" title="Previous camera">&#9664; Prev</button>
    <select id="camSelect" class="cam-select" aria-label="Jump to camera C00..C35">
      <option value="-1">Select camera (C00..C35)</option>
    </select>
    <button type="button" class="ctrl" id="btnNextCam" title="Next camera">Next &#9654;</button>
  </div>
  <div class="cam-legend">
{legend_items_html}
  </div>"""
    html = _replace_once(html, old_hud_presets, new_hud_presets, "hybrid_hud_cam_block")

    html = _replace_once(
        html,
        "Chuột trái: Xoay 3D &middot; Chuột phải / Shift: Dịch tâm &middot; Cuộn: Zoom cận &middot; Phím <b>1 / 2 / 3</b>: Đổi chế độ.",
        "Left drag: Orbit &middot; Right drag / Shift: Pan &middot; Scroll: Zoom &middot; Key <b>C</b>: Toggle Cameras.",
        "hybrid_hud_hint",
    )
    html = _replace_once(
        html,
        '<span class="ttl">Hiệu Năng &amp; Chất Lượng (Trước &rarr; Sau)</span>',
        '<span class="ttl">Stage 2 v3 Hybrid Audit</span>',
        "hybrid_audit_title",
    )

    cams_json = json.dumps(cameras, ensure_ascii=False)
    group_order_json = json.dumps(list(group_order), ensure_ascii=False)
    html = _replace_once(
        html,
        "const PRESET_VIEWS =",
        f"const CAPTURE_CAMERAS = {cams_json};\nconst GROUP_ORDER = {group_order_json};\nconst PRESET_VIEWS =",
        "hybrid_capture_cameras",
    )

    cam_overlay_shaders_and_buffers = """const CAM_VS_SRC = `#version 300 es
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

const camProg = gl.createProgram();
gl.attachShader(camProg, compileShader(gl.VERTEX_SHADER, CAM_VS_SRC));
gl.attachShader(camProg, compileShader(gl.FRAGMENT_SHADER, CAM_FS_SRC));
gl.linkProgram(camProg);
if (!gl.getProgramParameter(camProg, gl.LINK_STATUS)) {
  throw new Error("Cam overlay program link error: " + gl.getProgramInfoLog(camProg));
}
const camLoc = {
  uView: gl.getUniformLocation(camProg, "uView"),
  uProj: gl.getUniformLocation(camProg, "uProj"),
  uPointSize: gl.getUniformLocation(camProg, "uPointSize")
};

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

let showCamOverlay = true;
let showCamRays = true;
let showCamLabels = true;
const groupVisible = {};
GROUP_ORDER.forEach(gk => { groupVisible[gk] = true; });
let camFrustumScale = 0.45;
let selectedCamIdx = -1;
let camLineVertCount = 0;
let camPtVertCount = 0;
let camGeomDirty = true;

function rebuildCameraBuffers() {
  camGeomDirty = false;
  const linePos = [];
  const lineCol = [];
  const ptPos = [];
  const ptCol = [];

  function pushSeg(a, b, r, g, bl, al) {
    linePos.push(a[0], a[1], a[2], b[0], b[1], b[2]);
    lineCol.push(r, g, bl, al, r, g, bl, al);
  }

  for (let i = 0; i < CAPTURE_CAMERAS.length; i++) {
    const c = CAPTURE_CAMERAS[i];
    const gKey = c.group || c.tier;
    if (groupVisible[gKey] === false) continue;

    const isSel = (i === selectedCamIdx);
    const cr = isSel ? 1.0 : c.color[0];
    const cg = isSel ? 0.96 : c.color[1];
    const cb = isSel ? 0.78 : c.color[2];
    const ca = isSel ? 1.0 : 0.92;

    const e = c.eye;
    ptPos.push(e[0], e[1], e[2]);
    ptCol.push(cr, cg, cb, ca);

    const depth = camFrustumScale;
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
      cx + c.up[0] * (halfH * 1.45),
      cy + c.up[1] * (halfH * 1.45),
      cz + c.up[2] * (halfH * 1.45)
    ];
    const upL = [cx - rx * 0.45 + ux, cy - ry * 0.45 + uy, cz - rz * 0.45 + uz];
    const upR = [cx + rx * 0.45 + ux, cy + ry * 0.45 + uy, cz + rz * 0.45 + uz];
    pushSeg(upL, upTip, cr, cg, cb, ca);
    pushSeg(upR, upTip, cr, cg, cb, ca);

    if (showCamRays) {
      const rayLen = isSel ? c.dist : Math.min(c.dist * 0.85, depth + 2.4);
      const rayEnd = [
        e[0] + c.fwd[0] * rayLen,
        e[1] + c.fwd[1] * rayLen,
        e[2] + c.fwd[2] * rayLen
      ];
      pushSeg(e, rayEnd, cr, cg, cb, isSel ? 0.88 : 0.24);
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

function drawCameraOverlay(view, proj) {
  if (!showCamOverlay) return;
  if (camGeomDirty) rebuildCameraBuffers();
  if (camLineVertCount <= 0 && camPtVertCount <= 0) return;

  gl.useProgram(camProg);
  gl.uniformMatrix4fv(camLoc.uView, false, view);
  gl.uniformMatrix4fv(camLoc.uProj, false, proj);
  gl.uniform1f(camLoc.uPointSize, 7.0 * dpr);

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

const labelCanvas = document.getElementById("labelCanvas");
const labelCtx = labelCanvas.getContext("2d");

function drawCameraLabels(view, proj, cssW, cssH) {
  const pxW = Math.max(1, Math.round(cssW * dpr));
  const pxH = Math.max(1, Math.round(cssH * dpr));
  if (labelCanvas.width !== pxW || labelCanvas.height !== pxH) {
    labelCanvas.width = pxW;
    labelCanvas.height = pxH;
  }
  labelCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  labelCtx.clearRect(0, 0, cssW, cssH);
  if (!showCamOverlay || !showCamLabels) return;

  labelCtx.font = "600 10px 'Segoe UI', sans-serif";
  labelCtx.textAlign = "center";
  labelCtx.textBaseline = "middle";

  for (let i = 0; i < CAPTURE_CAMERAS.length; i++) {
    const c = CAPTURE_CAMERAS[i];
    const gKey = c.group || c.tier;
    if (groupVisible[gKey] === false) continue;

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
    const sy = (-ndcY * 0.5 + 0.5) * cssH - 12;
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

const modelB = createGpuModel(MODEL_B_META, MODEL_B_B64);"""

    html = _replace_once(
        html,
        "const modelB = createGpuModel(MODEL_B_META, MODEL_B_B64);",
        cam_overlay_shaders_and_buffers,
        "hybrid_cam_overlay",
    )
    html = _replace_once(
        html,
        "let camTarget = NAMED_PRESETS.fullbody.target.slice();\n"
        "let camAzim = NAMED_PRESETS.fullbody.azim;\n"
        "let camElev = NAMED_PRESETS.fullbody.elev;\n"
        "let camDist = NAMED_PRESETS.fullbody.dist;\n"
        "let camFovDeg = NAMED_PRESETS.fullbody.fovY;",
        "let camTarget = NAMED_PRESETS.overview_cams.target.slice();\n"
        "let camAzim = NAMED_PRESETS.overview_cams.azim;\n"
        "let camElev = NAMED_PRESETS.overview_cams.elev;\n"
        "let camDist = NAMED_PRESETS.overview_cams.dist;\n"
        "let camFovDeg = NAMED_PRESETS.overview_cams.fovY;",
        "hybrid_init_cam",
    )
    html = _replace_span(
        html,
        "function populateMetricsHud() {",
        "function setViewMode(mode) {",
        _COMMON_METRICS_JS,
        "hybrid_populate_metrics",
    )

    cam_ui_handlers = """function highlightPresetBtn(activeBtn) {
  document.querySelectorAll(
    "#btnOverviewCams, #btnTopdownCams, #btnFullbody, #btnBackView, #btnUnderside, " +
    "#btnMacroFace, #btnSword, #btnPlum, #colmapPresetRow button"
  ).forEach(b => {
    b.classList.toggle("active", b === activeBtn);
  });
}

document.getElementById("btnOverviewCams").onclick = function () {
  const p = NAMED_PRESETS.overview_cams;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnTopdownCams").onclick = function () {
  const p = NAMED_PRESETS.topdown_cams;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnBackView").onclick = function () {
  const p = NAMED_PRESETS.back || NAMED_PRESETS.fullbody;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnUnderside").onclick = function () {
  const p = NAMED_PRESETS.underside;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};

const camSelectEl = document.getElementById("camSelect");
CAPTURE_CAMERAS.forEach((c, idx) => {
  const opt = document.createElement("option");
  opt.value = String(idx);
  const shortName = c.name.replace(/^view_/, "").replace(/\\.png$/i, "");
  opt.textContent = c.code + " [" + c.tierShort + "] " + shortName;
  camSelectEl.appendChild(opt);
});

function jumpToCaptureCamera(idx) {
  if (idx < 0 || idx >= CAPTURE_CAMERAS.length) return;
  selectedCamIdx = idx;
  camGeomDirty = true;
  camSelectEl.value = String(idx);
  const c = CAPTURE_CAMERAS[idx];
  const d = c.dist || 5.0;
  const tgt = [
    c.eye[0] + c.fwd[0] * d,
    c.eye[1] + c.fwd[1] * d,
    c.eye[2] + c.fwd[2] * d
  ];
  const dx = c.eye[0] - tgt[0];
  const dy = c.eye[1] - tgt[1];
  const dz = c.eye[2] - tgt[2];
  const dist = Math.hypot(dx, dy, dz);
  const elev = Math.max(-1.50, Math.min(1.50, Math.asin(Math.max(-1, Math.min(1, dy / Math.max(dist, 1e-6))))));
  const azim = Math.atan2(dx, dz);
  animateCameraTo(tgt, azim, elev, dist, c.fovY || 24.0);
  highlightPresetBtn(null);
}

camSelectEl.addEventListener("change", () => {
  const idx = parseInt(camSelectEl.value, 10);
  if (!isNaN(idx) && idx >= 0) jumpToCaptureCamera(idx);
  else {
    selectedCamIdx = -1;
    camGeomDirty = true;
  }
});

document.getElementById("btnPrevCam").onclick = () => {
  const next = selectedCamIdx <= 0 ? (CAPTURE_CAMERAS.length - 1) : (selectedCamIdx - 1);
  jumpToCaptureCamera(next);
};
document.getElementById("btnNextCam").onclick = () => {
  const next = selectedCamIdx < 0 ? 0 : ((selectedCamIdx + 1) % CAPTURE_CAMERAS.length);
  jumpToCaptureCamera(next);
};

document.getElementById("btnShowCams").onclick = function () {
  showCamOverlay = !showCamOverlay;
  this.classList.toggle("active", showCamOverlay);
};
document.getElementById("btnShowRays").onclick = function () {
  showCamRays = !showCamRays;
  this.classList.toggle("active", showCamRays);
  camGeomDirty = true;
};
document.getElementById("btnShowLabels").onclick = function () {
  showCamLabels = !showCamLabels;
  this.classList.toggle("active", showCamLabels);
};

GROUP_ORDER.forEach((gk, idx) => {
  const btn = document.getElementById("btnFilterG" + idx);
  if (!btn) return;
  btn.onclick = function () {
    groupVisible[gk] = !groupVisible[gk];
    this.classList.toggle("active", groupVisible[gk]);
    camGeomDirty = true;
  };
});

const camSizeSlider = document.getElementById("camSizeSlider");
const camSizeVal = document.getElementById("camSizeVal");
camSizeSlider.addEventListener("input", () => {
  camFrustumScale = parseFloat(camSizeSlider.value);
  camSizeVal.textContent = camFrustumScale.toFixed(2) + " m";
  camGeomDirty = true;
});

window.addEventListener("keydown", e => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT")) return;
  if (e.key === "c" || e.key === "C") {
    document.getElementById("btnShowCams").click();
  }
});

document.getElementById("btnFullbody").onclick = function () {
  const p = NAMED_PRESETS.fullbody;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnMacroFace").onclick = function () {
  const p = NAMED_PRESETS.face;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnSword").onclick = function () {
  const p = NAMED_PRESETS.sword;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnPlum").onclick = function () {
  const p = NAMED_PRESETS.plum;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};"""

    old_preset_block = """function highlightPresetBtn(activeBtn) {
  document.querySelectorAll("#btnFullbody, #btnMacroFace, #btnSword, #btnPlum, #btnShoes, #colmapPresetRow button").forEach(b => {
    b.classList.toggle("active", b === activeBtn);
  });
}

document.getElementById("btnFullbody").onclick = function () {
  const p = NAMED_PRESETS.fullbody;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnMacroFace").onclick = function () {
  const p = NAMED_PRESETS.face;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnSword").onclick = function () {
  const p = NAMED_PRESETS.sword;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnPlum").onclick = function () {
  const p = NAMED_PRESETS.plum;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};
document.getElementById("btnShoes").onclick = function () {
  const p = NAMED_PRESETS.shoes;
  animateCameraTo(p.target, p.azim, p.elev, p.dist, p.fovY);
  highlightPresetBtn(this);
};"""
    html = _replace_once(html, old_preset_block, cam_ui_handlers, "hybrid_cam_ui_handlers")
    html = _replace_once(
        html,
        "camDist = Math.max(0.25, Math.min(25.0, camDist * Math.exp(e.deltaY * 0.001)));",
        "camDist = Math.max(0.25, Math.min(40.0, camDist * Math.exp(e.deltaY * 0.001)));",
        "hybrid_wheel_limit",
    )
    html = _replace_once(
        html,
        "const proj = mat4Perspective(fovRad, W / Math.max(H, 1), 0.04, 100.0);",
        "const proj = mat4Perspective(fovRad, W / Math.max(H, 1), 0.04, 150.0);",
        "hybrid_far_plane",
    )
    html = _replace_once(
        html,
        '    drawModel(viewMode === "A" ? modelA : modelB, view, proj, eye, fx, fy);\n  }',
        '    drawModel(viewMode === "A" ? modelA : modelB, view, proj, eye, fx, fy);\n  }\n  drawCameraOverlay(view, proj);\n  drawCameraLabels(view, proj, canvas.clientWidth || W, canvas.clientHeight || H);',
        "hybrid_draw_overlay",
    )
    return html


def _verify_shader_compliance(html_text: str, label: str) -> None:
    """Assert strict WebGL 2.0 #version 300 es rules on all embedded shader strings."""
    if "bitfieldExtract" in html_text:
        raise RuntimeError(f"{label}: forbidden `bitfieldExtract` detected")
    shader_blocks = re.findall(r"`(#version 300 es.*?)`", html_text, re.DOTALL)
    if not shader_blocks:
        raise RuntimeError(f"{label}: no `#version 300 es` shaders found")
    for idx, src in enumerate(shader_blocks):
        if "precision highp float;" not in src or "precision highp int;" not in src:
            raise RuntimeError(f"{label}: shader #{idx} missing `precision highp float;` or `precision highp int;`")


def _write_and_validate_html(out_path: Path, html_text: str, work_dir: Path) -> float:
    _verify_shader_compliance(html_text, out_path.name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_text, encoding="utf-8")
    verify_extracted_js_with_node(html_text, work_dir)
    return round(out_path.stat().st_size / 1e6, 3)


def _load_poses_for_nvrtc(sparse_dir: Path, images_dir: Path, mod_s3a: Any) -> list[dict[str, Any]]:
    """Load poses in `mod_s3a` dict format (`name, R, t, C, cam:{w,h,fx,fy,cx,cy}`), supporting .txt or .bin."""
    if (sparse_dir / "cameras.txt").exists() and (sparse_dir / "images.txt").exists():
        _, poses = mod_s3a.load_colmap_poses(sparse_dir)
    else:
        raw_poses = parse_colmap_sparse(sparse_dir)
        poses = []
        for p in raw_poses:
            R = np.asarray(p["R"], dtype=np.float32)
            C = np.asarray(p["C"], dtype=np.float32)
            tvec = (-R @ C).astype(np.float32)
            poses.append(
                {
                    "name": p["name"],
                    "R": R,
                    "t": tvec,
                    "C": C,
                    "cam": {
                        "w": int(p["width"]),
                        "h": int(p["height"]),
                        "fx": float(p["fx"]),
                        "fy": float(p["fy"]),
                        "cx": float(p["cx"]),
                        "cy": float(p["cy"]),
                    },
                }
            )
    for pose in poses:
        if not (images_dir / pose["name"]).exists():
            png_name = Path(pose["name"]).with_suffix(".png").name
            if (images_dir / png_name).exists():
                pose["name"] = png_name
    return poses


def _select_4_critical_views(poses: list[dict[str, Any]], dataset: str) -> list[tuple[str, dict[str, Any]]]:
    """Pick the 4 required Front + Back + Macro views for `v3_front_back_closeup_compare.png`."""
    used: set[str] = set()

    def _pick(
        exact_name: str | None,
        target_az: float,
        prefer_tag: str | None = None,
        target_el: float | None = None,
    ) -> dict[str, Any]:
        if exact_name:
            hit = next((p for p in poses if p["name"] == exact_name), None)
            if hit is not None:
                used.add(hit["name"])
                return hit
        pool = [p for p in poses if p["name"] not in used] or poses
        if prefer_tag:
            sub = [p for p in pool if prefer_tag in p["name"].lower()]
            if sub:
                pool = sub

        def _score(p: dict[str, Any]) -> tuple[float, float]:
            az_d = _extract_name_azim_deg(p["name"])
            if az_d is None:
                C_up = R_YUP_DEFAULT @ p["C"]
                az_d = math.degrees(math.atan2(float(-C_up[2]), float(C_up[0]))) % 360.0
            el_m = re.search(r"_el([+-]?\d+(?:\.\d+)?)", p["name"], re.IGNORECASE)
            el_d = float(el_m.group(1)) if el_m else 0.0
            el_pen = abs(el_d - target_el) if target_el is not None else 0.0
            return (_ang_dist_deg(az_d, target_az) + 0.5 * el_pen, el_pen)

        chosen = min(pool, key=_score)
        used.add(chosen["name"])
        return chosen

    if dataset == "multiscale36":
        return [
            ("Front Face Macro", _pick("view_022_close_face_el+06_az275.png", 275.0, "close_face", 6.0)),
            ("Back Hair/Cape Macro", _pick("view_027_close_face_el+14_az145.png", 145.0, "close_face", 14.0)),
            ("Back Fullbody", _pick("view_005_full_mid_el+12_az150.png", 150.0, "full_mid", 12.0)),
            ("Plum Blossoms Macro", _pick("view_029_close_plum_el+18_az290.png", 290.0, "close_plum", 18.0)),
        ]

    return [
        ("Front Mid (az~275)", _pick(None, 275.0, "tier2_mid", 10.0)),
        ("Back Mid (az~148)", _pick(None, 148.0, "tier2_mid", 10.0)),
        ("Top View (+38 deg)", _pick(None, 275.0, "tier1_top", 38.0)),
        ("Bottom View (-38 deg)", _pick(None, 275.0, "tier4_bot", -38.0)),
    ]


def _apply_sim3_to_ply_struct(
    arr: np.ndarray,
    sim3_zup: tuple[float, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Apply Z-up Sim(3) transform `(s, Q, t)` to structured PLY array coordinates, scales, and quaternions."""
    s_sim, Q_sim, t_sim = sim3_zup
    out = arr.copy()
    xyz = np.column_stack([out["x"], out["y"], out["z"]]).astype(np.float64)
    xyz_t = float(s_sim) * (xyz @ Q_sim.T) + t_sim[None, :]
    out["x"] = xyz_t[:, 0].astype(np.float32)
    out["y"] = xyz_t[:, 1].astype(np.float32)
    out["z"] = xyz_t[:, 2].astype(np.float32)

    log_s = math.log(max(float(s_sim), 1e-12))
    out["scale_0"] = (out["scale_0"].astype(np.float64) + log_s).astype(np.float32)
    out["scale_1"] = (out["scale_1"].astype(np.float64) + log_s).astype(np.float32)
    out["scale_2"] = (out["scale_2"].astype(np.float64) + log_s).astype(np.float32)

    rot_q = np.column_stack([out["rot_0"], out["rot_1"], out["rot_2"], out["rot_3"]]).astype(np.float32)
    rot_q /= np.maximum(np.linalg.norm(rot_q, axis=1, keepdims=True), 1e-12)
    R_g = quat_wxyz_to_rotmat(rot_q).astype(np.float64)
    R_new = np.einsum("ij,njk->nik", Q_sim, R_g).astype(np.float32)
    q_new = rotmat_to_quat_wxyz(R_new)
    out["rot_0"] = q_new[:, 0]
    out["rot_1"] = q_new[:, 1]
    out["rot_2"] = q_new[:, 2]
    out["rot_3"] = q_new[:, 3]
    return out


def _compute_25x_zoom_roi(
    gt_comp_u8: np.ndarray,
    gt_alpha_f32: np.ndarray,
    view_name: str,
    grad_energy_map: np.ndarray | None = None,
) -> tuple[int, int, int, int]:
    """Compute a 40% square (`2.5x` zoom) ROI anchored on salient foreground detail."""
    h, w = gt_comp_u8.shape[:2]
    side = max(64, int(round(0.40 * min(h, w))))
    side = min(side, min(h, w))

    fg = gt_alpha_f32 > 0.15
    ys, xs = np.where(fg)
    if len(xs) < 80:
        cx, cy = w // 2, h // 2
    else:
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        fg_h = max(24, y_max - y_min)
        low = view_name.lower()

        if "full_" in low or "tier" in low:
            upper = ys <= (y_min + int(0.36 * fg_h))
            cx = int(np.median(xs[upper])) if np.any(upper) else (x_min + x_max) // 2
            cy = y_min + int(0.22 * fg_h)
        elif grad_energy_map is not None:
            # Integral image search for sharpest 40% crop inside foreground
            ge = grad_energy_map * fg.astype(np.float32)
            half = side // 2
            # Strided peak search on 16px grid for fast deterministic framing
            best_score = -1.0
            cx, cy = int(np.median(xs)), int(np.median(ys))
            for cand_y in range(max(half, y_min), min(h - half + 1, y_max + 1), 16):
                for cand_x in range(max(half, x_min), min(w - half + 1, x_max + 1), 16):
                    sc = float(ge[cand_y - half : cand_y + half, cand_x - half : cand_x + half].sum())
                    if sc > best_score:
                        best_score = sc
                        cx, cy = cand_x, cand_y
        else:
            cx = int(np.median(xs))
            cy = int(np.median(ys))

    half = side // 2
    rx0 = max(0, min(w - side, cx - half))
    ry0 = max(0, min(h - side, cy - half))
    return rx0, ry0, rx0 + side, ry0 + side


def render_v3_front_back_closeup_poster(
    old36_ply: Path,
    baseline_ply: Path,
    hybrid_ply: Path,
    sparse_dir: Path,
    images_dir: Path,
    dataset: str,
    sim3_zup: tuple[float, np.ndarray, np.ndarray] | None,
    comp_metrics: dict[str, Any],
    out_poster: Path = OUT_POSTER_PNG,
    eval_res: int = 1024,
    bg: float = 0.12,
) -> dict[str, Any]:
    """
    Sequentially load/render `old36`, `v3_baseline`, and `v3_hybrid` (1 PLY at a time!)
    via `mod_nvrtc_fast_depth_rgb.render_36_views_median_depth_cuda` at 1024px (`bg=0.12`)
    on 4 critical Front + Back + Macro views and save `v3_front_back_closeup_compare.png`.
    """
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for render_v3_front_back_closeup_poster")

    if str(NVRTC_DIR) not in sys.path:
        sys.path.insert(0, str(NVRTC_DIR))
    mod_nvrtc = importlib.import_module("mod_nvrtc_fast_depth_rgb")
    mod_s3a = _load_module_from_path("_v3_poster_s3a", S3A_SCRIPT)

    poses = _load_poses_for_nvrtc(sparse_dir, images_dir, mod_s3a)
    selected = _select_4_critical_views(poses, dataset=dataset)
    view_labels = [lbl for lbl, _ in selected]
    poses_4 = [p for _, p in selected]

    device = torch.device("cuda")
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3).contiguous()

    gt_comp_list: list[torch.Tensor] = []
    gt_a_list: list[torch.Tensor] = []
    gt_u8_list: list[np.ndarray] = []
    gt_ten_list: list[float] = []
    gt_grad_maps: list[np.ndarray] = []
    bbox_list: list[tuple[int, int, int, int]] = []

    for pose in poses_4:
        im_path = images_dir / pose["name"]
        im = cv2.imread(str(im_path), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise FileNotFoundError(f"Missing GT image: {im_path}")
        rgba = cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA)
        if rgba.shape[0] != eval_res or rgba.shape[1] != eval_res:
            f = rgba.astype(np.float32) * (1.0 / 255.0)
            pre = f[:, :, :3] * f[:, :, 3:4]
            pre_s = cv2.resize(pre, (eval_res, eval_res), interpolation=cv2.INTER_AREA)
            a_s = cv2.resize(f[:, :, 3], (eval_res, eval_res), interpolation=cv2.INTER_AREA)
            rgb_s = np.where(a_s[:, :, None] > 1e-4, np.clip(pre_s / np.maximum(a_s[:, :, None], 1e-4), 0.0, 1.0), 0.0)
            rgba_ev = np.dstack([rgb_s, np.clip(a_s, 0.0, 1.0)]).astype(np.float32)
        else:
            rgba_ev = rgba.astype(np.float32) * (1.0 / 255.0)

        gt_t = torch.from_numpy(rgba_ev).to(device=device, dtype=torch.float32)
        gt_a = gt_t[:, :, 3]
        gt_comp = (gt_t[:, :, :3] * gt_a.unsqueeze(-1) + (1.0 - gt_a.unsqueeze(-1)) * float(bg)).clamp(0.0, 1.0)
        gt_u8 = torch.clamp(torch.round(gt_comp * 255.0), 0, 255).to(torch.uint8).cpu().numpy()

        fg = gt_a > 0.15
        ys = torch.nonzero(fg.any(dim=1), as_tuple=False).squeeze(-1)
        xs = torch.nonzero(fg.any(dim=0), as_tuple=False).squeeze(-1)
        if ys.numel() > 0 and xs.numel() > 0:
            y0, y1 = int(ys[0].item()), int(ys[-1].item()) + 1
            x0, x1 = int(xs[0].item()), int(xs[-1].item()) + 1
        else:
            y0, y1, x0, x1 = 0, eval_res, 0, eval_res
        bbox_list.append((y0, y1, x0, x1))

        lum_full = (0.299 * gt_comp[:, :, 0] + 0.587 * gt_comp[:, :, 1] + 0.114 * gt_comp[:, :, 2])[None, None]
        gx_f = F.conv2d(lum_full, kx, padding=1)[0, 0]
        gy_f = F.conv2d(lum_full, ky, padding=1)[0, 0]
        grad_map = (gx_f * gx_f + gy_f * gy_f)
        m_bb = fg[y0:y1, x0:x1]
        ten_g = float(grad_map[y0:y1, x0:x1][m_bb].mean().item()) if torch.any(m_bb) else 0.0

        gt_comp_list.append(gt_comp)
        gt_a_list.append(gt_a)
        gt_u8_list.append(gt_u8)
        gt_ten_list.append(ten_g)
        gt_grad_maps.append(grad_map.cpu().numpy())

        del im, rgba, rgba_ev, gt_t, lum_full, gx_f, gy_f, grad_map

    models_spec = [
        ("old36", old36_ply, sim3_zup is not None),
        ("baseline", baseline_ply, False),
        ("hybrid", hybrid_ply, False),
    ]
    rendered_by_model: dict[str, list[dict[str, Any]]] = {}

    for m_key, ply_p, apply_sim3 in models_spec:
        print(f"  [Poster GPU] Rendering 4 views @1024px for {m_key} ({ply_p.name})...", flush=True)
        arr, props, _ = mod_s3a.load_ply_structured(ply_p)
        if apply_sim3 and sim3_zup is not None:
            arr = _apply_sim3_to_ply_struct(arr, sim3_zup)
        splats = mod_s3a.build_splats_dict_for_nvrtc(arr, props, device)
        del arr, props

        depths, alphas, rgbs = mod_nvrtc.render_36_views_median_depth_cuda(
            splats, poses_4, H=eval_res, W=eval_res
        )
        del depths, splats

        per_view_res: list[dict[str, Any]] = []
        for idx, pose in enumerate(poses_4):
            pred_comp = (rgbs[idx] + (1.0 - alphas[idx].unsqueeze(-1)) * float(bg)).clamp(0.0, 1.0)
            gt_comp = gt_comp_list[idx]
            gt_a = gt_a_list[idx]
            y0, y1, x0, x1 = bbox_list[idx]

            mse_full = float(torch.mean((pred_comp - gt_comp) ** 2).item())
            psnr_i = -10.0 * math.log10(max(mse_full, 1e-10))

            mse_bb = float(torch.mean((pred_comp[y0:y1, x0:x1] - gt_comp[y0:y1, x0:x1]) ** 2).item())
            bb_psnr_i = -10.0 * math.log10(max(mse_bb, 1e-10))

            lum_p = (
                0.299 * pred_comp[y0:y1, x0:x1, 0]
                + 0.587 * pred_comp[y0:y1, x0:x1, 1]
                + 0.114 * pred_comp[y0:y1, x0:x1, 2]
            )[None, None]
            gx_p = F.conv2d(lum_p, kx, padding=1)
            gy_p = F.conv2d(lum_p, ky, padding=1)
            m_bb = gt_a[y0:y1, x0:x1] > 0.15
            ten_p = float((gx_p[0, 0][m_bb] ** 2 + gy_p[0, 0][m_bb] ** 2).mean().item()) if torch.any(m_bb) else 0.0
            ten_pct = 100.0 * ten_p / max(gt_ten_list[idx], 1e-12)

            pred_u8 = torch.clamp(torch.round(pred_comp * 255.0), 0, 255).to(torch.uint8).cpu().numpy()
            per_view_res.append(
                {
                    "name": pose["name"],
                    "psnr_db": round(psnr_i, 3),
                    "bbox_psnr_db": round(bb_psnr_i, 3),
                    "tenengrad_pred": round(ten_p, 6),
                    "tenengrad_gt": round(gt_ten_list[idx], 6),
                    "tenengrad_pct": round(ten_pct, 1),
                    "rgb_u8": pred_u8,
                }
            )
            del pred_comp, lum_p, gx_p, gy_p

        rendered_by_model[m_key] = per_view_res
        del alphas, rgbs
        gc.collect()
        torch.cuda.empty_cache()

    del gt_comp_list, kx, ky
    torch.cuda.empty_cache()

    old_m = comp_metrics["old36_ref"]
    base_m = comp_metrics["baseline"]
    hyb_m = comp_metrics["v3_hybrid"]

    old_wall = float(old_m.get("time_s") or OLD36_DEFAULT_WALL_S)
    base_wall_s = f"{float(base_m['time_s']):.1f}s" if isinstance(base_m.get("time_s"), (int, float)) else "v3 Base"
    hyb_wall_s = f"{float(hyb_m['time_s']):.1f}s" if isinstance(hyb_m.get("time_s"), (int, float)) else "v3 Hybrid"

    fig = Figure(figsize=(23.0, 17.5), dpi=165, facecolor="#0b0f17")
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(4, 5, gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.0, 2.25]})

    poster_rows_summary: list[dict[str, Any]] = []
    for row_idx in range(4):
        vname = poses_4[row_idx]["name"]
        vlabel = view_labels[row_idx]
        gt_u8 = gt_u8_list[row_idx]
        gt_a_np = gt_a_list[row_idx].cpu().numpy()
        r_old = rendered_by_model["old36"][row_idx]
        r_base = rendered_by_model["baseline"][row_idx]
        r_hyb = rendered_by_model["hybrid"][row_idx]

        rx0, ry0, rx1, ry1 = _compute_25x_zoom_roi(gt_u8, gt_a_np, vname, gt_grad_maps[row_idx])
        z_gt = cv2.resize(gt_u8[ry0:ry1, rx0:rx1], (340, 340), interpolation=cv2.INTER_LINEAR)
        z_old = cv2.resize(r_old["rgb_u8"][ry0:ry1, rx0:rx1], (340, 340), interpolation=cv2.INTER_LINEAR)
        z_hyb = cv2.resize(r_hyb["rgb_u8"][ry0:ry1, rx0:rx1], (340, 340), interpolation=cv2.INTER_LINEAR)
        div = np.full((340, 6, 3), 24, dtype=np.uint8)
        zoom_strip = np.concatenate([z_gt, div, z_old, div, z_hyb], axis=1)

        ax0, ax1, ax2, ax3, ax4 = axes[row_idx]
        ax0.imshow(gt_u8)
        ax0.set_title(
            f"GT: {vlabel}\n{vname} (Ten {gt_ten_list[row_idx]:.4f})",
            color="#e2e8f0",
            fontsize=8.6,
            fontweight="bold",
        )

        ax1.imshow(r_old["rgb_u8"])
        ax1.set_title(
            f"Old 36 ({old_wall:.1f}s)\nPSNR {r_old['psnr_db']:.2f} dB | Ten {r_old['tenengrad_pct']:.1f}%",
            color="#fbbf24",
            fontsize=8.8,
            fontweight="bold",
        )

        ax2.imshow(r_base["rgb_u8"])
        ax2.set_title(
            f"v3 Baseline ({base_wall_s})\nPSNR {r_base['psnr_db']:.2f} dB | Ten {r_base['tenengrad_pct']:.1f}%",
            color="#38bdf8",
            fontsize=8.8,
            fontweight="bold",
        )

        ax3.imshow(r_hyb["rgb_u8"])
        ax3.set_title(
            f"v3 Hybrid ({hyb_wall_s})\nPSNR {r_hyb['psnr_db']:.2f} dB | Ten {r_hyb['tenengrad_pct']:.1f}%",
            color="#34d399",
            fontsize=8.8,
            fontweight="bold",
        )

        d_psnr = r_hyb["psnr_db"] - r_old["psnr_db"]
        d_ten = r_hyb["tenengrad_pct"] - r_old["tenengrad_pct"]
        ax4.imshow(zoom_strip)
        ax4.set_title(
            f"2.5x Zoom: GT  |  Old 36  |  v3 Hybrid\n"
            f"v3 Hyb vs Old36: {d_psnr:+.2f} dB | Ten {d_ten:+.1f}%",
            color="#fff6d6",
            fontsize=8.8,
            fontweight="bold",
        )

        for ax in (ax0, ax1, ax2, ax3, ax4):
            ax.axis("off")

        poster_rows_summary.append(
            {
                "label": vlabel,
                "view_name": vname,
                "zoom_roi": [rx0, ry0, rx1, ry1],
                "old36_psnr_db": r_old["psnr_db"],
                "old36_ten_pct": r_old["tenengrad_pct"],
                "baseline_psnr_db": r_base["psnr_db"],
                "baseline_ten_pct": r_base["tenengrad_pct"],
                "hybrid_psnr_db": r_hyb["psnr_db"],
                "hybrid_ten_pct": r_hyb["tenengrad_pct"],
            }
        )

    del gt_a_list
    fig.suptitle(
        f"Eastern Swordsman Stage 2 v3 ({dataset}, @1024px bg=0.12) — Front, Back & Macro Sharpness Comparison",
        color="#fff6d6",
        fontsize=14.0,
        fontweight="bold",
        y=0.988,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.962))
    out_poster.parent.mkdir(parents=True, exist_ok=True)
    canvas.draw()
    fig.savefig(out_poster, facecolor="#0b0f17", dpi=165)

    return {
        "poster_png": str(out_poster),
        "eval_res": eval_res,
        "bg": bg,
        "views": poster_rows_summary,
    }


def _make_audit_sheet_3x2(
    panels: list[tuple[str, Image.Image]],
    out_path: Path,
    tile_w: int = 720,
    cols: int = 3,
) -> tuple[int, int]:
    """Compose a 6-panel 3x2 labeled PNG audit sheet."""
    if not panels:
        raise ValueError("No panels captured for audit sheet")

    w0, h0 = panels[0][1].size
    tile_h = int(round(tile_w * h0 / max(w0, 1)))
    rows = (len(panels) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), (15, 20, 30))
    draw = ImageDraw.Draw(canvas)

    for idx, (label, img) in enumerate(panels):
        r, c = divmod(idx, cols)
        resized = img.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        x0, y0 = c * tile_w, r * tile_h
        canvas.paste(resized, (x0, y0))
        draw.rectangle([x0, y0, x0 + tile_w - 1, y0 + tile_h - 1], outline=(70, 90, 120), width=2)
        box_w = min(tile_w - 16, 20 + len(label) * 7)
        draw.rectangle([x0 + 8, y0 + 8, x0 + box_w, y0 + 34], fill=(10, 14, 22))
        draw.text((x0 + 14, y0 + 14), label, fill=(255, 225, 110))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return canvas.size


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
                    const statEl = document.getElementById("statFps");
                    resolve({
                        fps: Number(fps.toFixed(2)),
                        frames: stamps.length - 1,
                        window_ms: Number(elapsed.toFixed(2)),
                        hud_stat_fps: statEl ? statEl.textContent : ""
                    });
                    return;
                }
                requestAnimationFrame(tick);
            }
            requestAnimationFrame(tick);
        })"""
    )


def _wait_cam_settled(page: Any) -> None:
    page.evaluate(
        """() => new Promise(resolve => {
            const t0 = performance.now();
            function waitAnim() {
                if ((typeof camAnim === "undefined" || camAnim === null) || (performance.now() - t0 > 1500)) {
                    requestAnimationFrame(() =>
                        requestAnimationFrame(() =>
                            requestAnimationFrame(() =>
                                requestAnimationFrame(() => resolve(true))
                            )
                        )
                    );
                } else {
                    requestAnimationFrame(waitAnim);
                }
            }
            requestAnimationFrame(waitAnim);
        })"""
    )


def _inspect_hud_and_gl(page: Any, include_cams: bool = False) -> dict[str, Any]:
    return page.evaluate(
        """(includeCams) => {
            const hud = document.querySelector(".hud");
            const card = document.querySelector(".audit-card");
            const ids = ["statSplats", "statSteps", "statPsnr", "statFps", "hudSpeedup", "hudVsOld36", "hudStopA", "hudStopB", "hudTiers"];
            const hudFields = {};
            const dashBugs = [];
            for (const id of ids) {
                const el = document.getElementById(id);
                if (!el) continue;
                const txt = (el.textContent || "").trim();
                hudFields[id] = txt;
                if (txt.includes("--") || txt === "..." || txt === "... FPS") dashBugs.push(id + "=" + txt);
            }
            const tbl = document.getElementById("auditTable");
            const auditText = tbl ? (tbl.textContent || "").trim() : "";
            if (auditText.includes("--")) dashBugs.push("auditTable_contains_--");

            const out = {
                glErrorInit: typeof gl !== "undefined" && gl ? gl.getError() : -1,
                modelASplats: typeof modelA !== "undefined" && modelA ? modelA.splatCount : 0,
                modelBSplats: typeof modelB !== "undefined" && modelB ? modelB.splatCount : 0,
                viewMode: typeof viewMode !== "undefined" ? viewMode : "",
                splitRatio: typeof splitRatio !== "undefined" ? splitRatio : -1,
                hudWidthPx: hud ? Math.round(hud.getBoundingClientRect().width) : 0,
                auditCardWidthPx: card ? Math.round(card.getBoundingClientRect().width) : 0,
                presetKeys: typeof NAMED_PRESETS !== "undefined" && NAMED_PRESETS ? Object.keys(NAMED_PRESETS) : [],
                hudFields,
                dashBugs,
                hudNoDashOk: dashBugs.length === 0
            };
            if (includeCams) {
                const cams = (typeof CAPTURE_CAMERAS !== "undefined" && Array.isArray(CAPTURE_CAMERAS)) ? CAPTURE_CAMERAS : [];
                const groupCounts = {};
                for (const c of cams) {
                    const g = c.group || c.tier || "unknown";
                    groupCounts[g] = (groupCounts[g] || 0) + 1;
                }
                out.cameraCount = cams.length;
                out.groupCounts = groupCounts;
                out.showCamOverlay = typeof showCamOverlay !== "undefined" ? showCamOverlay : false;
            }
            return out;
        }""",
        include_cams,
    )


def _test_split_slider(page: Any) -> dict[str, Any]:
    return page.evaluate(
        """() => {
            const slider = document.getElementById("splitRangeSlider");
            const valEl = document.getElementById("splitRangeVal");
            if (!slider || !valEl) return { ok: false };
            slider.value = "25";
            slider.dispatchEvent(new Event("input", { bubbles: true }));
            const r25 = splitRatio;
            slider.value = "75";
            slider.dispatchEvent(new Event("input", { bubbles: true }));
            const r75 = splitRatio;
            slider.value = "50";
            slider.dispatchEvent(new Event("input", { bubbles: true }));
            const r50 = splitRatio;
            return {
                ok: Math.abs(r25 - 0.25) < 0.02 && Math.abs(r75 - 0.75) < 0.02 && Math.abs(r50 - 0.50) < 0.02,
                r25, r75, r50
            };
        }"""
    )


def _launch_browser(pw: Any, browser_args: list[str]) -> Any:
    try:
        return pw.chromium.launch(channel="msedge", headless=True, args=browser_args)
    except Exception as exc:
        print(f"[Warn] msedge launch failed ({exc}); falling back to Chromium...", flush=True)
        return pw.chromium.launch(headless=True, args=browser_args)


def run_audit(
    split_old36_html: Path = OUT_SPLIT_OLD36_HTML,
    split_ab_html: Path = OUT_SPLIT_AB_HTML,
    hybrid_html: Path = OUT_HYBRID_HTML,
    out_sheet: Path = OUT_AUDIT_SHEET,
    out_audit_json: Path = OUT_AUDIT_JSON,
) -> dict[str, Any]:
    """Run headless Edge/Chromium Playwright WebGL 2.0 QA across all 3 v3 viewers."""
    from playwright.sync_api import sync_playwright

    for p, nm in (
        (split_old36_html, "v3 vs old36 viewer"),
        (split_ab_html, "v3 hybrid vs baseline viewer"),
        (hybrid_html, "v3 hybrid 36-cam viewer"),
    ):
        if not p.exists():
            raise FileNotFoundError(f"Missing {nm} HTML: {p}")

    t0 = time.perf_counter()
    page_errors: list[str] = []
    console_errors: list[str] = []
    panels: list[tuple[str, Image.Image]] = []
    panel_checks: list[dict[str, Any]] = []

    browser_args = [
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        "--allow-file-access-from-files",
        "--disable-background-timer-throttling",
        "--disable-renderer-backgrounding",
    ]

    def _capture_panel(page: Any, label: str, meta: dict[str, Any] | None = None) -> None:
        png_bytes = page.screenshot(type="png")
        im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        arr = np.asarray(im, dtype=np.float32)
        mean_rgb = round(float(arr.mean()), 2)
        std_rgb = round(float(arr.std()), 2)
        panels.append((label, im))
        panel_checks.append(
            {
                "label": label,
                "size": list(im.size),
                "mean_rgb": mean_rgb,
                "std_rgb": std_rgb,
                "non_blank": std_rgb > 2.0,
                **(meta or {}),
            }
        )

    def _open_audited_page(browser: Any, html_path: Path, tag: str) -> tuple[Any, Any]:
        ctx = browser.new_context(viewport={"width": 1280, "height": 840}, device_scale_factor=1)
        page = ctx.new_page()
        page.on("pageerror", lambda err: page_errors.append(f"{tag}_PAGEERR: {err}"))
        page.on(
            "console",
            lambda msg: console_errors.append(f"{tag}_CONSOLE: {msg.text}") if msg.type == "error" else None,
        )
        page.goto(html_path.resolve().as_uri(), wait_until="load", timeout=60000)
        time.sleep(1.2)
        return ctx, page

    with sync_playwright() as pw:
        browser = _launch_browser(pw, browser_args)
        try:
            # --- 1. Viewer 1: Stage 2 v3 Hybrid vs Old 36 (50/50, Front + Back orbit angles!) ---
            ctx1, page1 = _open_audited_page(browser, split_old36_html, "VS_OLD36")
            old36_fps = _measure_fps(page1)
            old36_state = _inspect_hud_and_gl(page1, include_cams=False)
            _capture_panel(page1, "1. v3 vs Old36 50/50 Front (+ HUD)", {"viewer": "old36_vs_v3", "angle": "front"})
            old36_slider = _test_split_slider(page1)
            page1.evaluate(
                """() => {
                    document.querySelectorAll(".hud, .audit-card, .topbar, #compareSliderBar, .split-badge").forEach(el => {
                        if (el) el.style.display = "none";
                    });
                }"""
            )
            page1.evaluate("() => document.getElementById('btnBackView').click()")
            _wait_cam_settled(page1)
            time.sleep(0.2)
            _capture_panel(page1, "2. v3 vs Old36 50/50 Back View", {"viewer": "old36_vs_v3", "angle": "back"})
            for sel in ("#btnMacroFace", "#btnPlum", "#btnSword", "#btnUnderside", "#btnFullbody"):
                page1.evaluate("(s) => document.querySelector(s).click()", sel)
                _wait_cam_settled(page1)
            old36_state["glErrorAfter"] = page1.evaluate("() => (typeof gl !== 'undefined' && gl ? gl.getError() : -1)")
            ctx1.close()

            # --- 2. Viewer 2: v3 Hybrid vs v3 Baseline (50/50) ---
            ctx2, page2 = _open_audited_page(browser, split_ab_html, "AB_V3")
            ab_fps = _measure_fps(page2)
            ab_state = _inspect_hud_and_gl(page2, include_cams=False)
            _capture_panel(page2, "3. v3 Hybrid vs Baseline 50/50 (+ HUD)", {"viewer": "ab_v3"})
            ab_slider = _test_split_slider(page2)
            page2.evaluate(
                """() => {
                    document.querySelectorAll(".hud, .audit-card, .topbar, #compareSliderBar, .split-badge").forEach(el => {
                        if (el) el.style.display = "none";
                    });
                }"""
            )
            page2.evaluate("() => document.getElementById('btnMacroFace').click()")
            _wait_cam_settled(page2)
            time.sleep(0.2)
            _capture_panel(page2, "4. v3 Hybrid vs Baseline Face Macro", {"viewer": "ab_v3", "preset": "face"})
            for sel in ("#btnBackView", "#btnPlum", "#btnSword", "#btnUnderside", "#btnFullbody"):
                page2.evaluate("(s) => document.querySelector(s).click()", sel)
                _wait_cam_settled(page2)
            ab_state["glErrorAfter"] = page2.evaluate("() => (typeof gl !== 'undefined' && gl ? gl.getError() : -1)")
            ctx2.close()

            # --- 3. Viewer 3: Standalone 36-Camera v3 Hybrid ---
            ctx3, page3 = _open_audited_page(browser, hybrid_html, "HYBRID_36CAM")
            hyb_fps = _measure_fps(page3)
            hyb_state = _inspect_hud_and_gl(page3, include_cams=True)
            _capture_panel(page3, "5. v3 Hybrid 36-Cam Overview (+ HUD)", {"viewer": "hybrid_36cams"})
            frustums_verified = page3.evaluate(
                """() => {
                    const btn = document.getElementById("btnShowCams");
                    if (!btn) return { ok: false };
                    const initOn = showCamOverlay === true;
                    btn.click();
                    const toggledOff = showCamOverlay === false;
                    btn.click();
                    const toggledBackOn = showCamOverlay === true;
                    return { ok: initOn && toggledOff && toggledBackOn, initOn, toggledOff, toggledBackOn };
                }"""
            )
            page3.evaluate(
                """() => {
                    document.querySelectorAll(".hud, .audit-card, .topbar, #splitOverlay, #compareSliderBar").forEach(el => {
                        if (el) el.style.display = "none";
                    });
                }"""
            )
            page3.evaluate("() => document.getElementById('btnTopdownCams').click()")
            _wait_cam_settled(page3)
            time.sleep(0.2)
            _capture_panel(
                page3,
                "6. v3 Hybrid Top-Down 36-Cam Frustums",
                {"viewer": "hybrid_36cams", "preset": "topdown_cams"},
            )

            cam_jump_meta = page3.evaluate(
                """() => {
                    const idx = CAPTURE_CAMERAS.length > 22 ? 22 : (CAPTURE_CAMERAS.length - 1);
                    const sel = document.getElementById("camSelect");
                    if (sel) {
                        sel.value = String(idx);
                        sel.dispatchEvent(new Event("change", { bubbles: true }));
                    } else if (typeof jumpToCaptureCamera === "function") {
                        jumpToCaptureCamera(idx);
                    }
                    const cam = CAPTURE_CAMERAS[idx];
                    return { ok: selectedCamIdx === idx, idx, code: cam ? cam.code : "", group: cam ? cam.group : "" };
                }"""
            )
            _wait_cam_settled(page3)
            for sel in ("#btnBackView", "#btnPlum", "#btnFullbody"):
                page3.evaluate("(s) => document.querySelector(s).click()", sel)
                _wait_cam_settled(page3)
            hyb_state["glErrorAfter"] = page3.evaluate("() => (typeof gl !== 'undefined' && gl ? gl.getError() : -1)")
            ctx3.close()
        finally:
            browser.close()

    sheet_size = _make_audit_sheet_3x2(panels, out_sheet, tile_w=720, cols=3)
    playwright_errors = page_errors + console_errors
    all_non_blank = all(p["non_blank"] for p in panel_checks)
    states = (old36_state, ab_state, hyb_state)
    fps_list = (old36_fps, ab_fps, hyb_fps)

    gl_ok = all(s.get("glErrorInit") == 0 and s.get("glErrorAfter") == 0 for s in states)
    hud_no_dash_ok = all(bool(s.get("hudNoDashOk")) for s in states)
    hud_width_ok = all(0 < s.get("hudWidthPx", 0) <= 292 and 0 < s.get("auditCardWidthPx", 0) <= 292 for s in states)
    fps_ok = (
        float(old36_fps.get("fps", 0.0)) >= 45.0
        and float(ab_fps.get("fps", 0.0)) >= 45.0
        and float(hyb_fps.get("fps", 0.0)) >= 60.0
    )

    audit_payload = {
        "schema_version": "stage2_v3_webgl_audit",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_sheet_png": str(out_sheet),
        "audit_sheet_size": list(sheet_size),
        "old36_vs_v3_viewer": {
            "viewer_html": str(split_old36_html),
            "viewer_mb": round(split_old36_html.stat().st_size / 1e6, 3),
            "fps_info": old36_fps,
            "gl_state": old36_state,
            "slider_verified": old36_slider,
        },
        "ab_v3_viewer": {
            "viewer_html": str(split_ab_html),
            "viewer_mb": round(split_ab_html.stat().st_size / 1e6, 3),
            "fps_info": ab_fps,
            "gl_state": ab_state,
            "slider_verified": ab_slider,
        },
        "hybrid_36cams_viewer": {
            "viewer_html": str(hybrid_html),
            "viewer_mb": round(hybrid_html.stat().st_size / 1e6, 3),
            "fps_info": hyb_fps,
            "gl_state": hyb_state,
            "frustums_verified": frustums_verified,
            "cam_jump_verified": cam_jump_meta,
        },
        "panel_checks": panel_checks,
        "page_errors": page_errors,
        "console_errors": console_errors,
        "playwright_errors": playwright_errors,
        "gl_ok": gl_ok,
        "hud_no_dash_ok": hud_no_dash_ok,
        "hud_width_ok": hud_width_ok,
        "fps_ok": fps_ok,
        "all_non_blank": all_non_blank,
        "passed": (
            len(playwright_errors) == 0
            and gl_ok
            and all_non_blank
            and hud_no_dash_ok
            and hud_width_ok
            and fps_ok
        ),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    out_audit_json.parent.mkdir(parents=True, exist_ok=True)
    out_audit_json.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    assert len(playwright_errors) == 0, f"Playwright errors detected: {playwright_errors}"
    assert gl_ok, f"WebGL glError != 0: states={states}"
    assert all_non_blank, f"Blank WebGL panel detected: {panel_checks}"
    assert hud_no_dash_ok, f"HUD/Audit `--` placeholder detected: {[s.get('dashBugs') for s in states]}"
    assert hud_width_ok, f"HUD/Audit width > 292px: {[(s.get('hudWidthPx'), s.get('auditCardWidthPx')) for s in states]}"
    assert fps_ok, f"FPS below gate (dual>=45 / single>=60): {fps_list}"
    assert old36_slider.get("ok"), f"Viewer 1 slider failed: {old36_slider}"
    assert ab_slider.get("ok"), f"Viewer 2 slider failed: {ab_slider}"
    assert frustums_verified.get("ok"), f"Camera frustum toggle failed: {frustums_verified}"
    assert cam_jump_meta.get("ok"), f"Camera jump failed: {cam_jump_meta}"

    print(
        f"[Audit PASSED] old36_vs_v3={old36_fps.get('fps')} FPS | ab_v3={ab_fps.get('fps')} FPS | "
        f"36cam={hyb_fps.get('fps')} FPS | glError=0 | errors=[] | sheet={out_sheet.name}",
        flush=True,
    )
    return audit_payload


def build_viewers(
    dataset: str = "multiscale36",
    work_dir: Path = WORK_DIR,
    baseline_ply: Path = BASELINE_PLY,
    hybrid_ply: Path = HYBRID_PLY,
    old36_ply: Path | None = None,
    old36_sparse: Path | None = None,
    sparse_dir: Path | None = None,
    images_dir: Path | None = None,
    ab_summary_json: Path = AB_SUMMARY_JSON,
    out_split_old36_html: Path = OUT_SPLIT_OLD36_HTML,
    out_split_ab_html: Path = OUT_SPLIT_AB_HTML,
    out_hybrid_html: Path = OUT_HYBRID_HTML,
    out_baseline_splat: Path = OUT_BASELINE_SPLAT,
    out_hybrid_splat: Path = OUT_HYBRID_SPLAT,
    out_old36_splat: Path = OUT_OLD36_SPLAT,
    out_poster_png: Path = OUT_POSTER_PNG,
    out_build_summary: Path = OUT_BUILD_SUMMARY,
    min_opacity: float = 0.015,
    max_splats_cap: int = 350_000,
    want_sh_deg: int = 2,
    skip_poster: bool = False,
) -> dict[str, Any]:
    """Pack `.splat` binaries, build all 3 WebGL 2.0 HTML viewers, and render Front+Back poster."""
    t0 = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)

    ds = resolve_dataset_paths(
        dataset=dataset,
        work_dir=work_dir,
        sparse_override=sparse_dir,
        images_override=images_dir,
        old36_ply_override=old36_ply,
        old36_sparse_override=old36_sparse,
    )
    resolved_sparse = ds["sparse_dir"]
    resolved_images = ds["images_dir"]
    resolved_old36_ply = ds["old36_ply"]
    resolved_old36_sparse = ds["old36_sparse"]

    raw_summary: dict[str, Any] = {}
    if ab_summary_json.exists():
        loaded = json.loads(ab_summary_json.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw_summary = loaded
    else:
        print(f"[Warn] Summary JSON not found yet: {ab_summary_json}", flush=True)

    baseline_ply = resolve_v3_ply_path(
        baseline_ply, raw_summary, ("v3_baseline", "baseline", "abpg_baseline"), work_dir / "out_v3_baseline"
    )
    hybrid_ply = resolve_v3_ply_path(
        hybrid_ply, raw_summary, ("v3_hybrid", "hybrid", "bregman_hybrid", "v5_hybrid"), work_dir / "out_v3_hybrid"
    )

    poses = parse_colmap_sparse(resolved_sparse)
    if not poses:
        raise RuntimeError(f"No COLMAP poses parsed from {resolved_sparse}")

    print(f"[1/7] Packing v3 Baseline PLY -> {out_baseline_splat.name}...", flush=True)
    pack_base, pts_base = pack_ply_model_high_precision(
        baseline_ply,
        min_opacity=min_opacity,
        max_splats_cap=max_splats_cap,
        want_sh_deg=want_sh_deg,
        export_splat_path=out_baseline_splat,
    )

    print(f"[2/7] Packing v3 Hybrid PLY -> {out_hybrid_splat.name}...", flush=True)
    pack_hyb, pts_hyb = pack_ply_model_high_precision(
        hybrid_ply,
        min_opacity=min_opacity,
        max_splats_cap=max_splats_cap,
        want_sh_deg=want_sh_deg,
        export_splat_path=out_hybrid_splat,
    )

    if dataset == "multiscale36":
        print("[3/7] Exact identity alignment (`sim3_zup = None`, 0.000 mm) on multiscale36...", flush=True)
        sim3_zup = None
        sim3_info: dict[str, Any] = {
            "method": "identity_same_stage1b_frame",
            "matched_old": len(poses),
            "matched_new": len(poses),
            "old_to_gt_scale": 1.0,
            "old_to_gt_rmse_mm": 0.0,
            "gt_to_new_scale": 1.0,
            "gt_to_new_rmse_mm": 0.0,
            "comp_scale": 1.0,
            "comp_rot_deg": 0.0,
            "comp_trans_m": [0.0, 0.0, 0.0],
            "align_rmse_mm": 0.0,
        }
    else:
        print("[3/7] Computing GT Umeyama Sim(3) alignment for uniform36 -> old36...", flush=True)
        sim3_info = compute_old36_to_new_sim3(
            old36_sparse=resolved_old36_sparse,
            new_sparse=resolved_sparse,
            old36_gt_meta=ds["old36_gt_meta"],
            new_gt_meta=ds["new_gt_meta"],
        )
        sim3_zup = (sim3_info["s_comp"], sim3_info["Q_comp"], sim3_info["t_comp"])

    pack_old36, pts_old36 = pack_ply_model_high_precision(
        resolved_old36_ply,
        min_opacity=min_opacity,
        max_splats_cap=max_splats_cap,
        want_sh_deg=want_sh_deg,
        export_splat_path=out_old36_splat,
        sim3_zup=sim3_zup,
    )

    named_presets, ring_presets, center_med = compute_v3_presets(pts_hyb, poses)
    cameras, group_counts = build_capture_cameras(poses, center_med, dataset=dataset)
    old36_ref = extract_old36_metrics(ds["old36_eval_json"], pack_old36["meta"])
    comp_metrics = extract_v3_ab_metrics(
        raw_summary, pack_base["meta"], pack_hyb["meta"], old36_ref, group_counts, dataset=dataset
    )

    base_hyb_centroid_diff = (
        float(np.linalg.norm(np.median(pts_base, axis=0) - np.median(pts_hyb, axis=0)))
        if (len(pts_base) and len(pts_hyb))
        else 0.0
    )
    old_hyb_bbox_center_diff = 0.0
    if len(pts_old36) and len(pts_hyb):
        c_old = 0.5 * (np.percentile(pts_old36, 2.0, axis=0) + np.percentile(pts_old36, 98.0, axis=0))
        c_hyb = 0.5 * (np.percentile(pts_hyb, 2.0, axis=0) + np.percentile(pts_hyb, 98.0, axis=0))
        old_hyb_bbox_center_diff = float(np.linalg.norm(c_old - c_hyb))

    print(
        f"  Metrics extracted -> wall: {comp_metrics['baseline']['time_s']}s -> {comp_metrics['v3_hybrid']['time_s']}s "
        f"({comp_metrics['deltas']['time_speedup']}x) | PSNR: {comp_metrics['v3_hybrid']['mean_psnr_db']} dB | "
        f"Ten: {comp_metrics['v3_hybrid']['tenengrad_pct']}% | op_med: {comp_metrics['v3_hybrid']['op_med']} | "
        f"rg_p50: {comp_metrics['v3_hybrid']['rg_p50_mm']}mm",
        flush=True,
    )

    print(f"[4/7] Writing Viewer 1 (v3 Hybrid vs Old36) -> {out_split_old36_html.name}...", flush=True)
    split_old36_mb = _write_and_validate_html(
        out_split_old36_html,
        build_split_vs_old36_html(pack_old36, pack_hyb, comp_metrics, sim3_info, named_presets, ring_presets),
        work_dir,
    )

    print(f"[5/7] Writing Viewer 2 (v3 Hybrid vs Baseline) -> {out_split_ab_html.name}...", flush=True)
    split_ab_mb = _write_and_validate_html(
        out_split_ab_html,
        build_split_ab_v3_html(pack_base, pack_hyb, comp_metrics, named_presets, ring_presets),
        work_dir,
    )

    print(f"[6/7] Writing Viewer 3 (standalone 36-cam) -> {out_hybrid_html.name}...", flush=True)
    hybrid_mb = _write_and_validate_html(
        out_hybrid_html,
        build_hybrid_camera_viewer_html(
            pack_hyb, comp_metrics, named_presets, ring_presets, cameras, group_counts, dataset=dataset
        ),
        work_dir,
    )

    poster_info: dict[str, Any] = {"skipped": True}
    if not skip_poster:
        print(f"[7/7] Rendering Front+Back @1024px comparison poster -> {out_poster_png.name}...", flush=True)
        poster_info = render_v3_front_back_closeup_poster(
            old36_ply=resolved_old36_ply,
            baseline_ply=baseline_ply,
            hybrid_ply=hybrid_ply,
            sparse_dir=resolved_sparse,
            images_dir=resolved_images,
            dataset=dataset,
            sim3_zup=sim3_zup,
            comp_metrics=comp_metrics,
            out_poster=out_poster_png,
            eval_res=1024,
            bg=0.12,
        )
    else:
        print("[7/7] Skipping CUDA Front+Back comparison poster (--skip-poster).", flush=True)

    sim3_clean = {k: v for k, v in sim3_info.items() if k not in ("Q_comp", "t_comp")}
    summary = {
        "schema": "viewer_v3_build_summary",
        "dataset": dataset,
        "max_splats_cap": max_splats_cap,
        "want_sh_deg": want_sh_deg,
        "split_old36_viewer_html": str(out_split_old36_html),
        "split_old36_viewer_mb": split_old36_mb,
        "split_ab_viewer_html": str(out_split_ab_html),
        "split_ab_viewer_mb": split_ab_mb,
        "hybrid_36cams_viewer_html": str(out_hybrid_html),
        "hybrid_36cams_viewer_mb": hybrid_mb,
        "baseline_splat": str(out_baseline_splat),
        "baseline_splat_mb": round(out_baseline_splat.stat().st_size / 1e6, 3),
        "hybrid_splat": str(out_hybrid_splat),
        "hybrid_splat_mb": round(out_hybrid_splat.stat().st_size / 1e6, 3),
        "old36_splat": str(out_old36_splat),
        "old36_splat_mb": round(out_old36_splat.stat().st_size / 1e6, 3),
        "front_back_poster": poster_info,
        "n_cameras": len(cameras),
        "group_counts": group_counts,
        "base_hyb_centroid_diff_world": round(base_hyb_centroid_diff, 5),
        "old36_hyb_bbox_center_diff_world": round(old_hyb_bbox_center_diff, 5),
        "sim3_old36_to_new": sim3_clean,
        "model_baseline": pack_base["meta"],
        "model_hybrid": pack_hyb["meta"],
        "model_old36": pack_old36["meta"],
        "presets": named_presets,
        "ab_metrics": comp_metrics,
        "node_check": "PASSED",
        "shader_compliance": "PASSED",
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    out_build_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"  <- Built all 3 v3 viewers (old36={split_old36_mb} MB, ab={split_ab_mb} MB, 36cam={hybrid_mb} MB) | "
        f"node --check PASSED | {summary['elapsed_s']}s",
        flush=True,
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Stage 2 v3 WebGL 2.0 Viewers, Front+Back Poster, and Run Headless Edge QA Audit."
    )
    parser.add_argument(
        "--dataset",
        choices=["multiscale36", "uniform36"],
        default="multiscale36",
        help="Target 36-view dataset (default: multiscale36).",
    )
    parser.add_argument(
        "--max-splats-cap",
        type=int,
        default=350_000,
        help="Max splats embedded per WebGL2 viewer model (default: 350000).",
    )
    parser.add_argument(
        "--skip-playwright",
        action="store_true",
        help="Build viewers + poster without running Playwright browser QA.",
    )
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR)
    parser.add_argument("--baseline-ply", type=Path, default=BASELINE_PLY)
    parser.add_argument("--hybrid-ply", type=Path, default=HYBRID_PLY)
    parser.add_argument("--old36-ply", type=Path, default=None)
    parser.add_argument("--old36-sparse", type=Path, default=None)
    parser.add_argument("--sparse-dir", type=Path, default=None)
    parser.add_argument("--images-dir", type=Path, default=None)
    parser.add_argument("--ab-summary", type=Path, default=AB_SUMMARY_JSON)
    parser.add_argument("--min-opacity", type=float, default=0.015)
    parser.add_argument("--want-sh-deg", type=int, default=2)
    parser.add_argument("--skip-poster", action="store_true", help="Skip CUDA Front+Back poster generation.")
    parser.add_argument("--audit-only", action="store_true", help="Run Playwright audit only on existing HTMLs.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    wd = args.work_dir

    baseline_ply = wd / "out_v3_baseline" / BASELINE_PLY.name if args.baseline_ply == BASELINE_PLY else args.baseline_ply
    hybrid_ply = wd / "out_v3_hybrid" / HYBRID_PLY.name if args.hybrid_ply == HYBRID_PLY else args.hybrid_ply
    ab_summary = wd / AB_SUMMARY_JSON.name if args.ab_summary == AB_SUMMARY_JSON else args.ab_summary

    out_split_old36_html = wd / OUT_SPLIT_OLD36_HTML.name
    out_split_ab_html = wd / OUT_SPLIT_AB_HTML.name
    out_hybrid_html = wd / OUT_HYBRID_HTML.name
    out_baseline_splat = wd / OUT_BASELINE_SPLAT.name
    out_hybrid_splat = wd / OUT_HYBRID_SPLAT.name
    out_old36_splat = wd / OUT_OLD36_SPLAT.name
    out_poster_png = wd / OUT_POSTER_PNG.name
    out_build_summary = wd / OUT_BUILD_SUMMARY.name
    out_audit_sheet = wd / OUT_AUDIT_SHEET.name
    out_audit_json = wd / OUT_AUDIT_JSON.name

    if not args.audit_only:
        build_viewers(
            dataset=args.dataset,
            work_dir=wd,
            baseline_ply=baseline_ply,
            hybrid_ply=hybrid_ply,
            old36_ply=args.old36_ply,
            old36_sparse=args.old36_sparse,
            sparse_dir=args.sparse_dir,
            images_dir=args.images_dir,
            ab_summary_json=ab_summary,
            out_split_old36_html=out_split_old36_html,
            out_split_ab_html=out_split_ab_html,
            out_hybrid_html=out_hybrid_html,
            out_baseline_splat=out_baseline_splat,
            out_hybrid_splat=out_hybrid_splat,
            out_old36_splat=out_old36_splat,
            out_poster_png=out_poster_png,
            out_build_summary=out_build_summary,
            min_opacity=args.min_opacity,
            max_splats_cap=args.max_splats_cap,
            want_sh_deg=args.want_sh_deg,
            skip_poster=args.skip_poster,
        )

    if not args.skip_playwright:
        run_audit(
            split_old36_html=out_split_old36_html,
            split_ab_html=out_split_ab_html,
            hybrid_html=out_hybrid_html,
            out_sheet=out_audit_sheet,
            out_audit_json=out_audit_json,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
