#!/usr/bin/env python3
"""
Module 3 (Stage 3 A1 — Lowpoly City): Dual-Resolution 50-View Evaluator,
Geometry & Centroid Displacement Auditor, Publication Posters, and Audit JSON.

Evaluates Brush 800x800 seed vs V5_DCA SH2 refined 3DGS across all 50 registered
views (`@1024px` full breakdown + `@800px` fast summary) with FastSAM small-object
(`priority == 255`) PSNR & Tenengrad metrics, generates both dark-slate `#0f172a`
posters (`stage3_a1_before_vs_after_poster.png` and
`stage3_a1_convergence_and_speed_poster.png`), and outputs
`stage3_a1_audit_report.json` with explicit PASS/FAIL checks.
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import gc
import json
import math
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

STAGE3_A1_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = STAGE3_A1_DIR.parent
ENGINE_DIR = STAGE3_A1_DIR / "engine"

if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from mod_02_nvrtc_bregman_sh2_engine import (  # noqa: E402
    FastGpuQP2BregmanSh2Engine,
    compute_ply_geometry_stats,
    make_separable_ssim_kernels,
    sep_gauss_blur,
)

DEFAULT_SEED_PLY = STAGE3_A1_DIR / "city_brush800_seed_pruned.ply"
DEFAULT_SEED_FALLBACK_PLY = STAGE3_A1_DIR / "brush_seed_800" / "seed_3500.ply"
DEFAULT_REFINED_PLY = STAGE3_A1_DIR / "city_v5_dca_a1_refined.ply"
DEFAULT_TRAIN_LOG = STAGE3_A1_DIR / "v5_dca_train_log.json"
DEFAULT_STAGE2_SUMMARY = PIPELINE_DIR / "stage2_sfm" / "stage2_summary.json"
DEFAULT_STAGE3A_AUDIT = PIPELINE_DIR / "stage3a_init_pc" / "stage3a_audit_report.json"
DEFAULT_SPARSE_DIR = PIPELINE_DIR / "stage2_sfm" / "sparse_txt" / "0"
DEFAULT_IMAGES_DIR = PIPELINE_DIR / "stage2_sfm" / "clean_colmap_scene" / "images"
DEFAULT_PRIORITY_DIR = PIPELINE_DIR / "stage1_detect_v2_fastsam" / "priority_maps"

OLD_STAGE3A_HEAVY_MVS_S = 1351.22
FASTSAM_MIN_PIXELS = 32
C0_SH = 0.28209479177387814

CITY_GROUP_ORDER: tuple[str, ...] = (
    "tierA_mid_full",
    "tierB_low_full",
    "tierC_high_full",
    "tierE_closeup",
)
FULL_30_GROUPS: tuple[str, ...] = ("tierA_mid_full", "tierB_low_full", "tierC_high_full")
CLOSEUP_20_GROUPS: tuple[str, ...] = ("tierE_closeup",)

CITY_GROUP_LABELS: dict[str, str] = {
    "tierA_mid_full": "Tier A Mid (+28°)",
    "tierB_low_full": "Tier B Low (+14°)",
    "tierC_high_full": "Tier C High (+52°/+76°)",
    "tierE_closeup": "Tier E Close-Up",
}

_PLY_DTYPE_MAP: dict[str, str] = {
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
    "uchar": "u1",
    "uint8": "u1",
    "char": "i1",
    "int8": "i1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
}

DARK_BG = "#0f172a"
CARD_BG = "#1e293b"
GRID_COL = "#334155"
BORDER_COL = "#475569"
TEXT_MAIN = "#f8fafc"
TEXT_MUTED = "#94a3b8"
ACCENT_CYAN = "#38bdf8"
ACCENT_EMERALD = "#34d399"
ACCENT_GOLD = "#fbbf24"
ACCENT_CORAL = "#f87171"
ACCENT_VIOLET = "#a78bfa"


# ---------------------------------------------------------------------------
# Generic Helpers & COLMAP / PLY I/O
# ---------------------------------------------------------------------------
def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NumPy types, Paths, and non-finite floats to strict JSON values."""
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


def resolve_seed_ply_path(seed_ply: Path | str | None = None) -> Path:
    """Resolve Seed PLY with fallback from `city_brush800_seed_pruned.ply` to `brush_seed_800/seed_3500.ply`."""
    if seed_ply is not None:
        p = Path(seed_ply)
        if p.exists():
            return p
    if DEFAULT_SEED_PLY.exists():
        return DEFAULT_SEED_PLY
    if DEFAULT_SEED_FALLBACK_PLY.exists():
        return DEFAULT_SEED_FALLBACK_PLY
    raise FileNotFoundError(
        f"Missing seed PLY at {DEFAULT_SEED_PLY} and fallback {DEFAULT_SEED_FALLBACK_PLY}"
    )


def classify_city_view_group(name: str) -> str:
    """Map view filename or legacy group tag to one of the 4 canonical city evaluation groups."""
    nl = name.lower()
    if "tiera_mid" in nl:
        return "tierA_mid_full"
    if "tierb_low" in nl:
        return "tierB_low_full"
    if "tierc_high" in nl:
        return "tierC_high_full"
    if "tiere_closeup" in nl:
        return "tierE_closeup"
    if "tierd_rim" in nl:
        return "tierD_rim_full"
    return "tierE_closeup" if "close" in nl else "tierA_mid_full"


def _qvec_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """Convert COLMAP unit quaternion `(qw, qx, qy, qz)` to 3x3 world-to-camera rotation."""
    nrm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if nrm <= 1e-12:
        raise ValueError("Zero-norm quaternion encountered in images.txt")
    qw, qx, qy, qz = qw / nrm, qx / nrm, qy / nrm, qz / nrm
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)],
            [2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)],
            [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def parse_cameras_txt(cameras_path: Path) -> dict[int, dict[str, Any]]:
    """Parse COLMAP `cameras.txt` PINHOLE / SIMPLE_PINHOLE intrinsics."""
    cams: dict[int, dict[str, Any]] = {}
    for raw in Path(cameras_path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        cam_id = int(toks[0])
        model = toks[1]
        w, h = int(toks[2]), int(toks[3])
        params = [float(x) for x in toks[4:]]
        if model == "PINHOLE":
            fx, fy, cx, cy = params[0], params[1], params[2], params[3]
        elif model == "SIMPLE_PINHOLE":
            fx = fy = params[0]
            cx, cy = params[1], params[2]
        else:
            raise ValueError(f"Unsupported COLMAP camera model '{model}' in {cameras_path}")
        cams[cam_id] = {"model": model, "width": w, "height": h, "fx": fx, "fy": fy, "cx": cx, "cy": cy}
    if not cams:
        raise RuntimeError(f"No cameras parsed from {cameras_path}")
    return cams


def parse_images_txt(images_path: Path) -> list[dict[str, Any]]:
    """Parse COLMAP `images.txt` into filename-sorted view records with `R`, `t`, `C = -R.T @ t`."""
    lines = Path(images_path).read_text(encoding="utf-8").splitlines()
    records: list[dict[str, Any]] = []
    expect_pts2d = False
    for raw in lines:
        s = raw.strip()
        if s.startswith("#"):
            continue
        if not expect_pts2d:
            if not s:
                continue
            toks = s.split()
            if len(toks) < 10:
                raise ValueError(f"Malformed COLMAP pose line in {images_path}: {s}")
            img_id = int(toks[0])
            qw, qx, qy, qz = (float(x) for x in toks[1:5])
            tx, ty, tz = (float(x) for x in toks[5:8])
            cam_id = int(toks[8])
            name = " ".join(toks[9:])
            R = _qvec_to_rotmat(qw, qx, qy, qz)
            t = np.array([tx, ty, tz], dtype=np.float64)
            C = -(R.T @ t)
            records.append({"image_id": img_id, "camera_id": cam_id, "name": name, "R": R, "t": t, "C": C})
            expect_pts2d = True
        else:
            expect_pts2d = False
    if not records:
        raise RuntimeError(f"No images parsed from {images_path}")
    records.sort(key=lambda r: r["name"])
    return records


def load_city_scene(
    sparse_txt_dir: Path | str = DEFAULT_SPARSE_DIR,
    images_dir: Path | str = DEFAULT_IMAGES_DIR,
    priority_dir: Path | str = DEFAULT_PRIORITY_DIR,
) -> dict[str, Any]:
    """Load the 50-view registered COLMAP scene into normalized coordinates matching Stage 3 A1."""
    sp_dir = Path(sparse_txt_dir)
    img_dir = Path(images_dir)
    prio_dir = Path(priority_dir)

    cams = parse_cameras_txt(sp_dir / "cameras.txt")
    records = parse_images_txt(sp_dir / "images.txt")

    first_cam = cams[records[0]["camera_id"]]
    W, H = int(first_cam["width"]), int(first_cam["height"])
    n_views = len(records)

    C_all = np.stack([r["C"] for r in records], axis=0)
    scene_center = np.mean(C_all, axis=0).astype(np.float32)
    sc64 = scene_center.astype(np.float64)
    cam_extent = max(float(np.max(np.linalg.norm(C_all - sc64[None, :], axis=1))), 1e-6)

    R_arr = np.empty((n_views, 9), dtype=np.float32)
    C_world = np.empty((n_views, 3), dtype=np.float32)
    C_norm = np.empty((n_views, 3), dtype=np.float32)
    K_native = np.empty((n_views, 4), dtype=np.float32)

    names: list[str] = []
    groups: list[str] = []
    for i, rec in enumerate(records):
        cam = cams[rec["camera_id"]]
        R_arr[i] = rec["R"].reshape(9).astype(np.float32)
        C_world[i] = rec["C"].astype(np.float32)
        C_norm[i] = ((rec["C"] - sc64) / cam_extent).astype(np.float32)
        K_native[i] = np.array([cam["fx"], cam["fy"], cam["cx"], cam["cy"]], dtype=np.float32)
        names.append(rec["name"])
        groups.append(classify_city_view_group(rec["name"]))

    return {
        "W": W,
        "H": H,
        "n_views": n_views,
        "scene_center": scene_center,
        "cam_extent": cam_extent,
        "names": names,
        "groups": groups,
        "group_order": CITY_GROUP_ORDER,
        "group_labels": dict(CITY_GROUP_LABELS),
        "R": R_arr,
        "C": C_norm,
        "C_world": C_world,
        "K_1536": K_native,
        "K": K_native,
        "sparse_txt_dir": str(sp_dir),
        "images_dir": str(img_dir),
        "priority_dir": str(prio_dir),
        "gpu_views": {},
    }


def read_ply_structured(ply_path: Path | str) -> tuple[np.ndarray, list[str]]:
    """Read a binary little-endian 3DGS PLY file into a structured NumPy array."""
    ply_p = Path(ply_path)
    if not ply_p.exists():
        raise FileNotFoundError(f"Missing PLY file: {ply_p}")

    with ply_p.open("rb") as f:
        n_verts = 0
        fields: list[tuple[str, str]] = []
        props: list[str] = []
        fmt = ""
        in_vertex = False
        while True:
            raw = f.readline()
            if not raw:
                raise EOFError(f"Unexpected EOF in PLY header: {ply_p}")
            ln = raw.decode("ascii", errors="replace").strip()
            if ln == "end_header":
                break
            if ln.startswith("format "):
                fmt = ln.split()[1]
            elif ln.startswith("element "):
                toks = ln.split()
                if len(toks) >= 3 and toks[1] == "vertex":
                    n_verts = int(toks[2])
                    in_vertex = True
                else:
                    in_vertex = False
            elif ln.startswith("property ") and in_vertex:
                toks = ln.split()
                if len(toks) >= 3 and toks[1] != "list":
                    ptype, pname = toks[1], toks[2]
                    dt = _PLY_DTYPE_MAP.get(ptype)
                    if dt is None:
                        raise ValueError(f"Unsupported PLY property type '{ptype}' in {ply_p}")
                    props.append(pname)
                    fields.append((pname, dt))

        if fmt != "binary_little_endian":
            raise ValueError(f"Unsupported PLY format '{fmt}' in {ply_p}")
        arr = np.fromfile(f, dtype=np.dtype(fields), count=n_verts).copy()
    return arr, props


def load_world_ply_to_norm_tensors(
    ply_path: Path | str,
    scene_center: np.ndarray | list[float] | torch.Tensor,
    cam_extent: float,
    device: torch.device | str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load world-space PLY into normalized `(params [N,13], sh_rest [N,8,3])` (`dc=0.5+C0*f_dc`, channel-major SH2)."""
    arr, props = read_ply_structured(ply_path)
    n = int(len(arr))
    dev = torch.device(device)

    sc_np = (
        scene_center.detach().cpu().numpy()
        if isinstance(scene_center, torch.Tensor)
        else np.asarray(scene_center, dtype=np.float32)
    ).astype(np.float32).reshape(1, 3)
    ext = max(float(cam_extent), 1e-8)

    p_np = np.zeros((n, 13), dtype=np.float32)
    xyz_w = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32)
    p_np[:, 0:3] = (xyz_w - sc_np) / ext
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
    p_np[:, 10:13] = np.clip(0.5 + C0_SH * f_dc_np, -2.5, 3.5)

    sh_np = np.zeros((n, 8, 3), dtype=np.float32)
    n_rest = sum(1 for pr in props if pr.startswith("f_rest_"))
    if n_rest >= 3:
        n_coeffs = n_rest // 3
        k_max = min(8, n_coeffs)
        for ch in range(3):
            for k in range(k_max):
                col = f"f_rest_{ch * n_coeffs + k}"
                if col in props:
                    sh_np[:, k, ch] = arr[col].astype(np.float32)

    return torch.from_numpy(p_np).to(dev), torch.from_numpy(sh_np).to(dev)


def _downsample_straight_rgba(rgb_u8: np.ndarray, alpha_u8: np.ndarray, target_w: int, target_h: int) -> tuple[np.ndarray, np.ndarray]:
    """Premultiply RGBA, resize with `INTER_AREA`, and unpremultiply back to straight uint8."""
    if rgb_u8.shape[1] == target_w and rgb_u8.shape[0] == target_h:
        return np.ascontiguousarray(rgb_u8), np.ascontiguousarray(alpha_u8)
    a_f = alpha_u8.astype(np.float32) * (1.0 / 255.0)
    premult_f = rgb_u8.astype(np.float32) * a_f[:, :, None]
    pre_s = cv2.resize(premult_f, (target_w, target_h), interpolation=cv2.INTER_AREA)
    a_s = np.clip(cv2.resize(a_f, (target_w, target_h), interpolation=cv2.INTER_AREA), 0.0, 1.0)
    rgb_s = np.zeros_like(pre_s)
    fg = a_s > 1e-4
    rgb_s[fg] = pre_s[fg] / a_s[fg, None]
    return (
        np.clip(np.rint(rgb_s), 0.0, 255.0).astype(np.uint8),
        np.clip(np.rint(a_s * 255.0), 0.0, 255.0).astype(np.uint8),
    )


def _extract_scene_cameras_and_k(scene: dict[str, Any], target_res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract normalized `(R [V,9], C [V,3], K_scaled [V,4])` from arbitrary `scene` dicts."""
    R_raw = np.asarray(scene["R"], dtype=np.float32)
    n_views = int(R_raw.shape[0])
    R_flat = R_raw.reshape(n_views, 9).astype(np.float32)

    if "C" in scene and scene["C"] is not None:
        C_norm = np.asarray(scene["C"], dtype=np.float32).reshape(n_views, 3)
    elif "C_norm" in scene and scene["C_norm"] is not None:
        C_norm = np.asarray(scene["C_norm"], dtype=np.float32).reshape(n_views, 3)
    elif "C_world" in scene and scene["C_world"] is not None:
        sc = np.asarray(scene["scene_center"], dtype=np.float32).reshape(1, 3)
        ext = max(float(scene["cam_extent"]), 1e-8)
        C_norm = ((np.asarray(scene["C_world"], dtype=np.float32).reshape(n_views, 3) - sc) / ext).astype(np.float32)
    else:
        raise KeyError("scene must provide `C`, `C_norm`, or `C_world`")

    native_w = int(scene.get("W", 1536))
    K_src = scene.get("K_1536")
    if K_src is None:
        K_src = scene.get("K")
    if K_src is None:
        raise KeyError("scene must provide `K_1536` or `K`")
    K_arr = np.asarray(K_src, dtype=np.float32).reshape(n_views, 4).copy()
    scale = float(target_res) / float(max(native_w, 1))
    if abs(scale - 1.0) > 1e-6:
        K_arr *= scale
    return R_flat, C_norm, K_arr


def _ensure_gpu_views_at_res(
    scene: dict[str, Any],
    eng: FastGpuQP2BregmanSh2Engine,
    eval_res: int,
) -> dict[str, Any]:
    """Reuse cached `gpu_views[str(eval_res)]` or stream PNGs from disk into GPU uint8 tensors."""
    dev = eng.device
    res_key = str(int(eval_res))
    gv = scene.get("gpu_views")

    if isinstance(gv, dict):
        for candidate_key in (res_key, int(eval_res)):
            if candidate_key in gv and isinstance(gv[candidate_key], dict):
                entry = gv[candidate_key]
                if int(entry.get("W", 0)) == eval_res and int(entry.get("H", 0)) == eval_res:
                    return entry
        if "gt_rgb_u8" in gv and int(gv.get("W", 0)) == eval_res and int(gv.get("H", 0)) == eval_res:
            return gv

    names = list(scene.get("names") or scene.get("view_names") or [])
    if not names:
        raise KeyError("scene must contain `names` or `view_names`")
    n_views = len(names)
    images_dir = Path(scene.get("images_dir", DEFAULT_IMAGES_DIR))

    R_flat, C_norm, K_eval = _extract_scene_cameras_and_k(scene, eval_res)
    gt_rgb = torch.empty((n_views, eval_res, eval_res, 3), dtype=torch.uint8, device=dev)
    gt_alpha = torch.empty((n_views, eval_res, eval_res), dtype=torch.uint8, device=dev)

    for idx, name in enumerate(names):
        img_p = images_dir / name
        if not img_p.exists():
            png_alt = images_dir / Path(name).with_suffix(".png").name
            if png_alt.exists():
                img_p = png_alt
        bgra = cv2.imread(str(img_p), cv2.IMREAD_UNCHANGED)
        if bgra is None:
            raise FileNotFoundError(f"Missing GT RGBA image: {img_p}")
        if bgra.ndim == 2:
            rgb_u8 = np.repeat(bgra[:, :, None], 3, axis=2)
            alpha_u8 = np.full(bgra.shape[:2], 255, dtype=np.uint8)
        elif bgra.shape[2] == 3:
            rgb_u8 = cv2.cvtColor(bgra, cv2.COLOR_BGR2RGB)
            alpha_u8 = np.full(bgra.shape[:2], 255, dtype=np.uint8)
        else:
            rgb_u8 = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2RGB)
            alpha_u8 = bgra[:, :, 3]

        rgb_rs, alpha_rs = _downsample_straight_rgba(rgb_u8, alpha_u8, eval_res, eval_res)
        gt_rgb[idx].copy_(torch.from_numpy(rgb_rs).to(device=dev, dtype=torch.uint8))
        gt_alpha[idx].copy_(torch.from_numpy(alpha_rs).to(device=dev, dtype=torch.uint8))
        del bgra, rgb_u8, alpha_u8, rgb_rs, alpha_rs

    entry = {
        "W": int(eval_res),
        "H": int(eval_res),
        "area_scale": 1.0,
        "R": torch.from_numpy(np.ascontiguousarray(R_flat)).to(device=dev, dtype=torch.float32),
        "C": torch.from_numpy(np.ascontiguousarray(C_norm)).to(device=dev, dtype=torch.float32),
        "K": torch.from_numpy(np.ascontiguousarray(K_eval)).to(device=dev, dtype=torch.float32),
        "gt_rgb_u8": gt_rgb,
        "gt_alpha_u8": gt_alpha,
    }
    if isinstance(gv, dict) and "gt_rgb_u8" not in gv:
        gv[res_key] = entry
    elif "gpu_views" not in scene or scene["gpu_views"] is None:
        scene["gpu_views"] = {res_key: entry}
    return entry


def _resolve_priority_map_path(view_name: str, priority_dir: Path) -> Path | None:
    """Resolve `view_XXX.png` FastSAM priority map from full view name (safe when views are skipped)."""
    direct = priority_dir / view_name
    if direct.is_file():
        return direct
    stem = Path(view_name).stem
    m = re.match(r"^(view_\d+)", stem, re.IGNORECASE)
    if m:
        cand = priority_dir / f"{m.group(1)}.png"
        if cand.is_file():
            return cand
    return None


def _load_priority_mask_255(
    view_name: str,
    priority_dir: Path,
    eval_res: int,
) -> np.ndarray | None:
    """Load `priority_maps/view_XXX.png`, resize via `INTER_NEAREST` to `(eval_res, eval_res)`, return `priority == 255`."""
    pm_path = _resolve_priority_map_path(view_name, priority_dir)
    if pm_path is None:
        return None
    pm = cv2.imread(str(pm_path), cv2.IMREAD_UNCHANGED)
    if pm is None:
        return None
    if pm.ndim == 3:
        pm = pm[:, :, 0]
    if pm.shape[0] != eval_res or pm.shape[1] != eval_res:
        pm = cv2.resize(pm, (eval_res, eval_res), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(pm == 255)


# ---------------------------------------------------------------------------
# Pure Tensor Metric Functions (CPU & CUDA compatible)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_view_metrics_torch(
    pred_comp: torch.Tensor,
    pred_alpha: torch.Tensor,
    gt_comp: torch.Tensor,
    gt_alpha: torch.Tensor,
    kh: torch.Tensor,
    kv: torch.Tensor,
    kx: torch.Tensor,
    ky: torch.Tensor,
    fastsam_mask_255: torch.Tensor | np.ndarray | None = None,
    min_fastsam_px: int = FASTSAM_MIN_PIXELS,
) -> dict[str, Any]:
    """
    Compute per-view metrics for `[H, W, 3]` composited RGB & `[H, W]` alpha tensors:
      - `psnr_db` (full image)
      - `bbox_psnr_db` (tight bbox where `gt_a > 0.01` + 4px margin)
      - `ssim` (11x11 separable Gaussian via `sep_gauss_blur`)
      - `alpha_iou` (`(pred_alpha >= 0.5)` vs `(gt_alpha >= 0.5)`)
      - `tenengrad_ratio_vs_gt` (Sobel gradient energy sum `pred / gt`)
      - `fastsam_small_psnr_db`, `fastsam_small_tenengrad`, `fastsam_px_count`
    """
    h, w = int(gt_comp.shape[0]), int(gt_comp.shape[1])
    pred_c = torch.clamp(pred_comp, 0.0, 1.0)
    gt_c = torch.clamp(gt_comp, 0.0, 1.0)
    pred_a = torch.clamp(pred_alpha, 0.0, 1.0)
    gt_a = torch.clamp(gt_alpha, 0.0, 1.0)

    mse_full = float(torch.mean((pred_c - gt_c) ** 2).item())
    psnr_db = -10.0 * math.log10(max(mse_full, 1e-10))

    fg_bb = gt_a > 0.01
    ys = torch.nonzero(fg_bb.any(dim=1), as_tuple=False).squeeze(-1)
    xs = torch.nonzero(fg_bb.any(dim=0), as_tuple=False).squeeze(-1)
    if ys.numel() > 0 and xs.numel() > 0:
        y0 = max(0, int(ys[0].item()) - 4)
        y1 = min(h, int(ys[-1].item()) + 1 + 4)
        x0 = max(0, int(xs[0].item()) - 4)
        x1 = min(w, int(xs[-1].item()) + 1 + 4)
        mse_bb = float(torch.mean((pred_c[y0:y1, x0:x1] - gt_c[y0:y1, x0:x1]) ** 2).item())
        bbox_psnr_db = -10.0 * math.log10(max(mse_bb, 1e-10))
    else:
        bbox_psnr_db = psnr_db

    p_bchw = pred_c.permute(2, 0, 1).unsqueeze(0).contiguous()
    g_bchw = gt_c.permute(2, 0, 1).unsqueeze(0).contiguous()
    cat_s = torch.cat([p_bchw, g_bchw, p_bchw * p_bchw, g_bchw * g_bchw, p_bchw * g_bchw], dim=0)
    bl_s = sep_gauss_blur(cat_s, kh, kv)
    mu_x, mu_y, mu_xx, mu_yy, mu_xy = bl_s.split(1, dim=0)
    sig_x2 = mu_xx - mu_x * mu_x
    sig_y2 = mu_yy - mu_y * mu_y
    sig_xy = mu_xy - mu_x * mu_y
    num_s = (2.0 * mu_x * mu_y + 1e-4) * (2.0 * sig_xy + 9e-4)
    den_s = torch.clamp((mu_x * mu_x + mu_y * mu_y + 1e-4) * (sig_x2 + sig_y2 + 9e-4), min=1e-12)
    ssim = float((num_s / den_s).mean().item())

    mask_p_a = pred_a >= 0.5
    mask_g_a = gt_a >= 0.5
    inter = float((mask_p_a & mask_g_a).sum().item())
    union = float((mask_p_a | mask_g_a).sum().item())
    alpha_iou = 1.0 if union == 0.0 else (inter / union)

    lum_p = (0.299 * pred_c[:, :, 0] + 0.587 * pred_c[:, :, 1] + 0.114 * pred_c[:, :, 2])[None, None]
    lum_g = (0.299 * gt_c[:, :, 0] + 0.587 * gt_c[:, :, 1] + 0.114 * gt_c[:, :, 2])[None, None]
    gx_p = F.conv2d(lum_p, kx, padding=1)[0, 0]
    gy_p = F.conv2d(lum_p, ky, padding=1)[0, 0]
    gx_g = F.conv2d(lum_g, kx, padding=1)[0, 0]
    gy_g = F.conv2d(lum_g, ky, padding=1)[0, 0]

    e_p = gx_p * gx_p + gy_p * gy_p
    e_g = gx_g * gx_g + gy_g * gy_g
    ten_p_sum = float(e_p.sum().item())
    ten_g_sum = float(e_g.sum().item())
    ten_ratio = (1.0 if ten_p_sum <= 1e-12 else 0.0) if ten_g_sum <= 1e-12 else (ten_p_sum / ten_g_sum)

    fs_px = 0
    fs_psnr: float | None = None
    fs_ten: float | None = None
    fs_ten_p: float | None = None
    fs_ten_g: float | None = None
    if fastsam_mask_255 is not None:
        if isinstance(fastsam_mask_255, np.ndarray):
            m_fs = torch.from_numpy(np.ascontiguousarray(fastsam_mask_255.astype(bool))).to(device=gt_c.device)
        else:
            m_fs = fastsam_mask_255.to(device=gt_c.device, dtype=torch.bool)
        fs_px = int(m_fs.sum().item())
        if fs_px >= int(min_fastsam_px):
            mse_fs = float(torch.mean((pred_c[m_fs] - gt_c[m_fs]) ** 2).item())
            fs_psnr = -10.0 * math.log10(max(mse_fs, 1e-10))
            fs_ten_p = float(e_p[m_fs].sum().item())
            fs_ten_g = float(e_g[m_fs].sum().item())
            fs_ten = (1.0 if fs_ten_p <= 1e-12 else 0.0) if fs_ten_g <= 1e-12 else (fs_ten_p / fs_ten_g)

    return {
        "psnr_db": psnr_db,
        "bbox_psnr_db": bbox_psnr_db,
        "ssim": ssim,
        "alpha_iou": alpha_iou,
        "tenengrad_pred": ten_p_sum,
        "tenengrad_gt": ten_g_sum,
        "tenengrad_ratio_vs_gt": ten_ratio,
        "fastsam_small_psnr_db": fs_psnr,
        "fastsam_small_tenengrad": fs_ten,
        "fastsam_small_tenengrad_pred": fs_ten_p,
        "fastsam_small_tenengrad_gt": fs_ten_g,
        "fastsam_px_count": fs_px,
    }


def aggregate_view_metrics(rows: list[dict[str, Any]], include_rep: bool = False) -> dict[str, Any]:
    """Aggregate per-view metrics over any subset (`overall`, `full_30`, `closeup_20`, or group)."""
    n = len(rows)
    if n == 0:
        out: dict[str, Any] = {
            "n_views": 0,
            "mean_psnr_db": 0.0,
            "min_psnr_db": 0.0,
            "max_psnr_db": 0.0,
            "mean_bbox_psnr_db": 0.0,
            "mean_ssim": 0.0,
            "mean_alpha_iou": 0.0,
            "tenengrad_ratio_vs_gt": 0.0,
            "fastsam_small_psnr_db": None,
            "fastsam_small_tenengrad": None,
            "fastsam_valid_views": 0,
            "fastsam_total_px": 0,
        }
        if include_rep:
            out["representative_view"] = None
            out["view_names"] = []
        return out

    psnrs = [float(r["psnr_db"]) for r in rows]
    bb_psnrs = [float(r["bbox_psnr_db"]) for r in rows]
    ssims = [float(r["ssim"]) for r in rows]
    aious = [float(r["alpha_iou"]) for r in rows]

    ten_p_vals = [float(r.get("tenengrad_pred", r["tenengrad_ratio_vs_gt"])) for r in rows]
    ten_g_vals = [float(r.get("tenengrad_gt", 1.0)) for r in rows]
    tot_ten_p = float(np.sum(ten_p_vals))
    tot_ten_g = float(np.sum(ten_g_vals))
    ten_ratio = (tot_ten_p / tot_ten_g) if tot_ten_g > 1e-12 else float(np.mean([float(r["tenengrad_ratio_vs_gt"]) for r in rows]))

    valid_fs_psnr = [float(r["fastsam_small_psnr_db"]) for r in rows if r.get("fastsam_small_psnr_db") is not None]
    valid_fs_ten = [float(r["fastsam_small_tenengrad"]) for r in rows if r.get("fastsam_small_tenengrad") is not None]
    fs_px_tot = int(sum(int(r.get("fastsam_px_count", 0)) for r in rows))

    out = {
        "n_views": n,
        "mean_psnr_db": round(float(np.mean(psnrs)), 3),
        "min_psnr_db": round(float(np.min(psnrs)), 3),
        "max_psnr_db": round(float(np.max(psnrs)), 3),
        "mean_bbox_psnr_db": round(float(np.mean(bb_psnrs)), 3),
        "mean_ssim": round(float(np.mean(ssims)), 5),
        "mean_alpha_iou": round(float(np.mean(aious)), 5),
        "tenengrad_ratio_vs_gt": round(float(ten_ratio), 4),
        "fastsam_small_psnr_db": round(float(np.mean(valid_fs_psnr)), 3) if valid_fs_psnr else None,
        "fastsam_small_tenengrad": round(float(np.mean(valid_fs_ten)), 4) if valid_fs_ten else None,
        "fastsam_valid_views": len(valid_fs_psnr),
        "fastsam_total_px": fs_px_tot,
    }
    if include_rep:
        med_p = float(np.median(psnrs))
        rep_row = min(rows, key=lambda r: (abs(float(r["psnr_db"]) - med_p), r["name"]))
        out["representative_view"] = rep_row["name"]
        out["view_names"] = [r["name"] for r in rows]
    return out


@torch.no_grad()
def evaluate_ply_50views(
    ply_path: Path | str,
    scene: dict[str, Any],
    eng: FastGpuQP2BregmanSh2Engine,
    eval_res: int = 1024,
    bg: float = 0.12,
    compute_fastsam_mask: bool = True,
    return_renders: bool = False,
) -> dict[str, Any]:
    """
    Evaluate a world-space 3DGS PLY across all 50 views at `eval_res x eval_res` in micro-batches of 4.
    Reuses or builds `scene['gpu_views'][str(eval_res)]` and computes PSNR, BBox-PSNR, 11x11 SSIM,
    Alpha-IoU (>=0.5), Sobel Tenengrad ratio, and FastSAM `priority == 255` Small-Object PSNR & Tenengrad.
    """
    ply_p = Path(ply_path)
    if not ply_p.exists():
        raise FileNotFoundError(f"Missing PLY: {ply_p}")
    if eng is None or eng.device.type != "cuda":
        raise RuntimeError("evaluate_ply_50views requires a CUDA FastGpuQP2BregmanSh2Engine.")

    t0 = time.perf_counter()
    dev = eng.device
    eval_res = int(eval_res)
    bg_f = float(bg)

    views_res = _ensure_gpu_views_at_res(scene, eng, eval_res=eval_res)
    views = eng._resolve_views_res(views_res)
    R_gpu = eng._to_cuda(views["R"], torch.float32).reshape(-1, 9).contiguous()
    C_gpu = eng._to_cuda(views["C"], torch.float32).reshape(-1, 3).contiguous()
    K_gpu = eng._to_cuda(views["K"], torch.float32).reshape(-1, 4).contiguous()

    names = list(scene.get("names") or scene.get("view_names") or [])
    n_views = len(names)
    groups = [classify_city_view_group(nm) for nm in names]

    params, sh_rest = load_world_ply_to_norm_tensors(
        ply_p,
        scene_center=scene["scene_center"],
        cam_extent=float(scene["cam_extent"]),
        device=dev,
    )
    n_splats = int(params.shape[0])
    sh_flat = sh_rest.reshape(n_splats, 24).contiguous() if (sh_rest is not None and sh_rest.numel() > 0) else None

    kh, kv = make_separable_ssim_kernels(dev)
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev, dtype=torch.float32).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3).contiguous()

    priority_dir = Path(scene.get("priority_dir", DEFAULT_PRIORITY_DIR))
    bg_t = torch.tensor([bg_f, bg_f, bg_f], dtype=torch.float32, device=dev).view(1, 1, 1, 3)

    per_view_raw: list[dict[str, Any]] = []
    per_view: list[dict[str, Any]] = []
    renders: dict[str, dict[str, np.ndarray]] = {}

    mb = 4
    for start in range(0, n_views, mb):
        sub_ids = list(range(start, min(start + mb, n_views)))
        cR = R_gpu[sub_ids]
        cC = C_gpu[sub_ids]
        cK = K_gpu[sub_ids]

        gt_pre_sub, gt_a_sub = eng.slice_gt_pair(views, sub_ids, 0, eval_res, 0, eval_res)
        gt_comp_sub = torch.clamp(gt_pre_sub.float() + (1.0 - gt_a_sub.float()).unsqueeze(-1) * bg_t, 0.0, 1.0)

        out_img, out_T = eng.render_views(
            params,
            sh_flat,
            cR,
            cC,
            cK,
            W=eval_res,
            H=eval_res,
            bg_rgb=(bg_f, bg_f, bg_f),
            use_sh=True,
        )
        pred_comp_sub = torch.clamp(out_img, 0.0, 1.0)
        pred_alpha_sub = torch.clamp(1.0 - out_T, 0.0, 1.0)

        for local_i, v_idx in enumerate(sub_ids):
            v_name = names[v_idx]
            v_group = groups[v_idx]
            mask_255 = _load_priority_mask_255(v_name, priority_dir, eval_res) if compute_fastsam_mask else None

            m_raw = compute_view_metrics_torch(
                pred_comp=pred_comp_sub[local_i],
                pred_alpha=pred_alpha_sub[local_i],
                gt_comp=gt_comp_sub[local_i],
                gt_alpha=gt_a_sub[local_i],
                kh=kh,
                kv=kv,
                kx=kx,
                ky=ky,
                fastsam_mask_255=mask_255,
                min_fastsam_px=FASTSAM_MIN_PIXELS,
            )
            m_raw["view_idx"] = int(v_idx)
            m_raw["name"] = v_name
            m_raw["group"] = v_group
            per_view_raw.append(m_raw)

            per_view.append(
                {
                    "view_idx": int(v_idx),
                    "name": v_name,
                    "group": v_group,
                    "psnr_db": round(float(m_raw["psnr_db"]), 3),
                    "bbox_psnr_db": round(float(m_raw["bbox_psnr_db"]), 3),
                    "ssim": round(float(m_raw["ssim"]), 5),
                    "alpha_iou": round(float(m_raw["alpha_iou"]), 5),
                    "tenengrad_ratio_vs_gt": round(float(m_raw["tenengrad_ratio_vs_gt"]), 4),
                    "fastsam_small_psnr_db": (
                        round(float(m_raw["fastsam_small_psnr_db"]), 3)
                        if m_raw["fastsam_small_psnr_db"] is not None
                        else None
                    ),
                    "fastsam_small_tenengrad": (
                        round(float(m_raw["fastsam_small_tenengrad"]), 4)
                        if m_raw["fastsam_small_tenengrad"] is not None
                        else None
                    ),
                    "fastsam_px_count": int(m_raw["fastsam_px_count"]),
                }
            )

            if return_renders:
                pred_u8 = torch.clamp(torch.round(pred_comp_sub[local_i] * 255.0), 0, 255).to(torch.uint8).cpu().numpy()
                gt_u8 = torch.clamp(torch.round(gt_comp_sub[local_i] * 255.0), 0, 255).to(torch.uint8).cpu().numpy()
                renders[v_name] = {"gt_rgb": gt_u8, "pred_rgb": pred_u8}

        del cR, cC, cK, gt_pre_sub, gt_a_sub, gt_comp_sub, out_img, out_T, pred_comp_sub, pred_alpha_sub

    del params, sh_rest, sh_flat, kh, kv, kx, ky, R_gpu, C_gpu, K_gpu
    torch.cuda.empty_cache()

    overall = aggregate_view_metrics(per_view_raw, include_rep=False)
    overall["n_splats"] = n_splats
    overall["eval_res"] = eval_res
    overall["elapsed_s"] = round(time.perf_counter() - t0, 3)

    full_30_rows = [r for r in per_view_raw if r["group"] in FULL_30_GROUPS]
    closeup_20_rows = [r for r in per_view_raw if r["group"] in CLOSEUP_20_GROUPS]
    full_30 = aggregate_view_metrics(full_30_rows, include_rep=False)
    closeup_20 = aggregate_view_metrics(closeup_20_rows, include_rep=False)

    per_group: dict[str, dict[str, Any]] = {}
    for grp in CITY_GROUP_ORDER:
        grp_rows = [r for r in per_view_raw if r["group"] == grp]
        per_group[grp] = aggregate_view_metrics(grp_rows, include_rep=True)

    result: dict[str, Any] = {
        "ply_path": str(ply_p),
        "eval_res": eval_res,
        "bg": bg_f,
        "overall": overall,
        "full_30": full_30,
        "closeup_20": closeup_20,
        "per_group": per_group,
        "per_view": per_view,
    }
    if return_renders:
        result["renders"] = renders
    return result


# ---------------------------------------------------------------------------
# Geometry & 3D Centroid Displacement Stats
# ---------------------------------------------------------------------------
def compute_extended_geometry_stats(
    ply_path: Path | str,
    cam_extent: float,
    scene_center: np.ndarray | list[float],
) -> dict[str, Any]:
    """
    Call `compute_ply_geometry_stats(ply_path)` and augment with normalized-radius
    and world-extent-relative geometry metrics in consistent units.
    """
    base = compute_ply_geometry_stats(ply_path)
    arr, _ = read_ply_structured(ply_path)
    ext = max(float(cam_extent), 1e-8)
    sc = np.asarray(scene_center, dtype=np.float64).reshape(1, 3)

    if len(arr) == 0:
        return {
            **base,
            "cam_extent_world": round(ext, 6),
            "bbox_diag_world": 0.0,
            "rg_p50_norm": 0.0,
            "rmax_p50_norm": 0.0,
            "rmax_p90_norm": 0.0,
            "rg_p50_ext_pct": 0.0,
            "rmax_p50_ext_pct": 0.0,
            "centroid_radius_p50_norm": 0.0,
            "centroid_radius_p95_norm": 0.0,
            "unit_note": "COLMAP Sim3 world units; *_mm = world_scale * 1000.0",
        }

    op_logit = np.clip(arr["opacity"].astype(np.float64), -40.0, 40.0)
    op = 1.0 / (1.0 + np.exp(-op_logit))
    active = op >= 0.015
    if not np.any(active):
        active = np.ones(len(arr), dtype=bool)

    xyz_act = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)[active]
    bbox_span = np.max(xyz_act, axis=0) - np.min(xyz_act, axis=0)
    bbox_diag = max(float(np.linalg.norm(bbox_span)), 1e-8)
    radii_norm = np.linalg.norm(xyz_act - sc, axis=1) / ext

    rg_world = float(base["rg_p50_mm"]) * 0.001
    rmax50_world = float(base["rmax_p50_mm"]) * 0.001
    rmax90_world = float(base["rmax_p90_mm"]) * 0.001

    return {
        **base,
        "cam_extent_world": round(ext, 6),
        "bbox_diag_world": round(bbox_diag, 6),
        "rg_p50_norm": round(rg_world / ext, 6),
        "rmax_p50_norm": round(rmax50_world / ext, 6),
        "rmax_p90_norm": round(rmax90_world / ext, 6),
        "rg_p50_ext_pct": round(100.0 * rg_world / bbox_diag, 5),
        "rmax_p50_ext_pct": round(100.0 * rmax50_world / bbox_diag, 5),
        "centroid_radius_p50_norm": round(float(np.percentile(radii_norm, 50.0)), 5),
        "centroid_radius_p95_norm": round(float(np.percentile(radii_norm, 95.0)), 5),
        "unit_note": "COLMAP Sim3 world units; *_mm = world_scale * 1000.0",
    }


def compute_centroid_displacement(
    before_ply: Path | str,
    after_ply: Path | str,
    cam_extent: float = 1.0,
    nn_sample_size: int = 50000,
) -> dict[str, Any]:
    """
    Compute 3D centroid displacement (`mean/median/p90/max` in scene-extent-normalized units & mm)
    between `before_ply` and `after_ply`. Uses exact element-wise distance when `len(before) == len(after)`,
    and `scipy.spatial.cKDTree` Nearest-Neighbor on up to 50k sampled points otherwise.
    """
    arr_b, _ = read_ply_structured(before_ply)
    arr_a, _ = read_ply_structured(after_ply)
    xyz_b = np.column_stack([arr_b["x"], arr_b["y"], arr_b["z"]]).astype(np.float64)
    xyz_a = np.column_stack([arr_a["x"], arr_a["y"], arr_a["z"]]).astype(np.float64)

    n_b, n_a = int(len(xyz_b)), int(len(xyz_a))
    ext = max(float(cam_extent), 1e-8)
    if n_b == 0 or n_a == 0:
        return {
            "mode": "empty",
            "n_before": n_b,
            "n_after": n_a,
            "n_sampled": 0,
            "mean_norm": 0.0,
            "median_norm": 0.0,
            "p90_norm": 0.0,
            "max_norm": 0.0,
            "mean_mm": 0.0,
            "median_mm": 0.0,
            "p90_mm": 0.0,
            "max_mm": 0.0,
        }

    if n_b == n_a:
        dists_w = np.linalg.norm(xyz_a - xyz_b, axis=1)
        mode = "elementwise"
        n_sampled = n_a
    else:
        if n_a > nn_sample_size:
            idx = np.linspace(0, n_a - 1, int(nn_sample_size), dtype=np.int64)
            xyz_q = xyz_a[idx]
        else:
            xyz_q = xyz_a
        tree = cKDTree(xyz_b)
        dists_w, _ = tree.query(xyz_q, k=1)
        mode = "cKDTree_nn_50k"
        n_sampled = int(len(xyz_q))

    dists_norm = dists_w / ext
    dists_mm = dists_w * 1000.0
    return {
        "mode": mode,
        "n_before": n_b,
        "n_after": n_a,
        "n_sampled": n_sampled,
        "mean_norm": round(float(np.mean(dists_norm)), 6),
        "median_norm": round(float(np.median(dists_norm)), 6),
        "p90_norm": round(float(np.percentile(dists_norm, 90.0)), 6),
        "max_norm": round(float(np.max(dists_norm)), 6),
        "mean_mm": round(float(np.mean(dists_mm)), 4),
        "median_mm": round(float(np.median(dists_mm)), 4),
        "p90_mm": round(float(np.percentile(dists_mm, 90.0)), 4),
        "max_mm": round(float(np.max(dists_mm)), 4),
    }


# ---------------------------------------------------------------------------
# Posters: Before-vs-After & Convergence/Speed (Matplotlib Agg + PIL)
# ---------------------------------------------------------------------------
def _select_representative_4_views(v5_eval: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Pick 4 representative views: median-PSNR from `tierA_mid_full`, `tierB_low_full`,
    `tierC_high_full`, and highest-detail `tierE_closeup` parking/center view.
    """
    per_view = list(v5_eval.get("per_view") or [])
    selected: list[dict[str, Any]] = []

    for grp in FULL_30_GROUPS:
        grp_rows = [r for r in per_view if r.get("group") == grp]
        if grp_rows:
            med_p = float(np.median([float(r["psnr_db"]) for r in grp_rows]))
            pick = min(grp_rows, key=lambda r: (abs(float(r["psnr_db"]) - med_p), r["name"]))
            selected.append(pick)

    close_rows = [r for r in per_view if r.get("group") == "tierE_closeup"]
    if close_rows:
        pick_close = max(
            close_rows,
            key=lambda r: (
                1 if ("center" in r["name"].lower() or "parking" in r["name"].lower()) else 0,
                int(r.get("fastsam_px_count", 0)),
                float(r.get("psnr_db", 0.0)),
            ),
        )
        selected.append(pick_close)

    return selected


def _compute_high_detail_roi(
    gt_rgb_u8: np.ndarray,
    priority_mask_255: np.ndarray | None = None,
    zoom_factor: float = 2.5,
    bg_level_u8: int = 31,
) -> tuple[int, int, int, int]:
    """Select `side x side` (`side = min(H,W)/2.5`) ROI maximizing Sobel edge & FastSAM priority detail."""
    h, w = gt_rgb_u8.shape[:2]
    side = max(48, min(min(h, w), int(round(min(h, w) / max(zoom_factor, 1.1)))))
    gray = cv2.cvtColor(gt_rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    fg = (np.abs(gt_rgb_u8.astype(np.int16) - int(bg_level_u8)).max(axis=2) > 10).astype(np.float32)
    energy = (gx * gx + gy * gy) * fg
    if priority_mask_255 is not None and priority_mask_255.shape[:2] == (h, w):
        energy = energy * (1.0 + 2.0 * priority_mask_255.astype(np.float32))

    if float(energy.max()) <= 1e-6 or h <= side or w <= side:
        rx0 = max(0, (w - side) // 2)
        ry0 = max(0, (h - side) // 2)
        return rx0, ry0, rx0 + side, ry0 + side

    integ = cv2.integral(energy.astype(np.float64))
    box_sum = integ[side:, side:] - integ[:-side, side:] - integ[side:, :-side] + integ[:-side, :-side]
    flat_idx = int(np.argmax(box_sum))
    ry0, rx0 = divmod(flat_idx, box_sum.shape[1])
    return int(rx0), int(ry0), int(rx0 + side), int(ry0 + side)


def _pil_label_panel(
    img_rgb: np.ndarray,
    badge_text: str | None = None,
    badge_color: tuple[int, int, int] = (56, 189, 248),
) -> np.ndarray:
    """Optionally stamp a tiny readable dark pill badge onto an RGB tile via PIL."""
    if not badge_text:
        return img_rgb
    pil_im = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_im, "RGBA")
    pad_x, pad_y = 6, 3
    tw = max(40, len(badge_text) * 6 + 2 * pad_x)
    draw.rectangle([6, 6, min(pil_im.width - 4, 6 + tw), 24], fill=(15, 23, 42, 210), outline=badge_color + (220,))
    draw.text((6 + pad_x, 6 + pad_y), badge_text, fill=(248, 250, 252, 255))
    return np.asarray(pil_im)


def _build_zoom_strip_rgb(
    gt_rgb: np.ndarray,
    seed_rgb: np.ndarray,
    v5_rgb: np.ndarray,
    roi: tuple[int, int, int, int],
    patch_px: int = 340,
) -> np.ndarray:
    """Build `[GT | Brush | V5]` 2.5x zoom strip canvas via PIL + OpenCV."""
    rx0, ry0, rx1, ry1 = roi
    z_gt = cv2.resize(gt_rgb[ry0:ry1, rx0:rx1], (patch_px, patch_px), interpolation=cv2.INTER_LINEAR)
    z_sd = cv2.resize(seed_rgb[ry0:ry1, rx0:rx1], (patch_px, patch_px), interpolation=cv2.INTER_LINEAR)
    z_v5 = cv2.resize(v5_rgb[ry0:ry1, rx0:rx1], (patch_px, patch_px), interpolation=cv2.INTER_LINEAR)

    z_gt = _pil_label_panel(z_gt, "GT 2.5x", (226, 232, 240))
    z_sd = _pil_label_panel(z_sd, "Brush 2.5x", (56, 189, 248))
    z_v5 = _pil_label_panel(z_v5, "V5_DCA 2.5x", (52, 211, 153))

    div = np.full((patch_px, 6, 3), (15, 23, 42), dtype=np.uint8)
    return np.concatenate([z_gt, div, z_sd, div, z_v5], axis=1)


def _build_error_diff_strip_rgb(
    gt_rgb: np.ndarray,
    seed_rgb: np.ndarray,
    v5_rgb: np.ndarray,
    tile_px: int = 384,
) -> np.ndarray:
    """Build side-by-side 5x absolute error Turbo heatmap (`Brush 5x Err | V5 5x Err`) with legend bar."""
    def _err_cmap(pred: np.ndarray) -> np.ndarray:
        diff = np.abs(pred.astype(np.float32) - gt_rgb.astype(np.float32)).mean(axis=2)
        err_u8 = np.clip(diff * 5.0, 0.0, 255.0).astype(np.uint8)
        small = cv2.resize(err_u8, (tile_px, tile_px), interpolation=cv2.INTER_AREA)
        turbo_bgr = cv2.applyColorMap(small, cv2.COLORMAP_TURBO)
        return cv2.cvtColor(turbo_bgr, cv2.COLOR_BGR2RGB)

    e_sd = _pil_label_panel(_err_cmap(seed_rgb), "Brush 5x Err", (56, 189, 248))
    e_v5 = _pil_label_panel(_err_cmap(v5_rgb), "V5_DCA 5x Err", (52, 211, 153))
    div = np.full((tile_px, 6, 3), (15, 23, 42), dtype=np.uint8)
    strip = np.concatenate([e_sd, div, e_v5], axis=1)

    bar_h = 26
    canvas_rgb = np.full((tile_px + bar_h, strip.shape[1], 3), (15, 23, 42), dtype=np.uint8)
    canvas_rgb[:tile_px, :, :] = strip
    cb_w = min(220, strip.shape[1] - 120)
    cb_x = (strip.shape[1] - cb_w) // 2
    grad = np.tile(np.linspace(0, 255, cb_w, dtype=np.uint8), (10, 1))
    grad_rgb = cv2.cvtColor(cv2.applyColorMap(grad, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    canvas_rgb[tile_px + 8 : tile_px + 18, cb_x : cb_x + cb_w] = grad_rgb
    pil_c = Image.fromarray(canvas_rgb)
    dr = ImageDraw.Draw(pil_c)
    dr.text((cb_x - 14, tile_px + 6), "0", fill=(203, 213, 225))
    dr.text((cb_x + cb_w + 6, tile_px + 6), ">=51", fill=(203, 213, 225))
    return np.asarray(pil_c)


def _fmt_fs(val: float | None) -> str:
    return f"{val:.2f} dB" if val is not None else "N/A"


def save_before_vs_after_poster(
    seed_eval: dict[str, Any],
    v5_eval: dict[str, Any],
    out_poster: Path | str,
    priority_dir: Path | str = DEFAULT_PRIORITY_DIR,
    eval_res: int | None = None,
) -> Path:
    """
    Render 4x5 comparison poster (`GT @1024px | Brush 800x800 Seed | + V5_DCA SH2 |
    2.5x Zoom Patch (GT / Brush / V5) | 5x Abs Error Diff (Brush vs V5)`) in dark slate `#0f172a`.
    """
    out_p = Path(out_poster)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    prio_dir = Path(priority_dir)

    res = int(eval_res or v5_eval.get("eval_res") or 1024)
    seed_pv_map = {r["name"]: r for r in seed_eval.get("per_view", [])}
    v5_pv_map = {r["name"]: r for r in v5_eval.get("per_view", [])}
    seed_renders = seed_eval.get("renders", {})
    v5_renders = v5_eval.get("renders", {})

    chosen_rows = _select_representative_4_views(v5_eval)
    if not chosen_rows:
        raise ValueError("No views found in v5_eval['per_view'] to build before-vs-after poster.")

    rows_data: list[dict[str, Any]] = []
    for v_row in chosen_rows:
        vname = v_row["name"]
        grp = v_row["group"]
        vr = v5_renders.get(vname, {})
        sr = seed_renders.get(vname, {})
        gt_rgb = vr.get("gt_rgb") if vr.get("gt_rgb") is not None else sr.get("gt_rgb")
        v5_rgb = vr.get("pred_rgb")
        seed_rgb = sr.get("pred_rgb")
        if gt_rgb is None or v5_rgb is None or seed_rgb is None:
            raise KeyError(f"Missing render arrays for representative view '{vname}'. Pass return_renders=True.")

        h_gt, w_gt = gt_rgb.shape[:2]
        pm_255 = _load_priority_mask_255(vname, prio_dir, eval_res=w_gt)
        roi = _compute_high_detail_roi(gt_rgb, priority_mask_255=pm_255, zoom_factor=2.5)

        gt_marked = gt_rgb.copy()
        cv2.rectangle(gt_marked, (roi[0], roi[1]), (roi[2] - 1, roi[3] - 1), (251, 191, 36), max(2, w_gt // 256))

        zoom_strip = _build_zoom_strip_rgb(gt_rgb, seed_rgb, v5_rgb, roi=roi, patch_px=340)
        err_strip = _build_error_diff_strip_rgb(gt_rgb, seed_rgb, v5_rgb, tile_px=384)

        rows_data.append(
            {
                "name": vname,
                "group": grp,
                "group_label": CITY_GROUP_LABELS.get(grp, grp),
                "gt_rgb": gt_marked,
                "seed_rgb": seed_rgb,
                "v5_rgb": v5_rgb,
                "zoom_strip": zoom_strip,
                "err_strip": err_strip,
                "seed_row": seed_pv_map.get(vname, {}),
                "v5_row": v5_pv_map.get(vname, v_row),
            }
        )

    fig = Figure(figsize=(24.0, 4.35 * len(rows_data) + 1.4), dpi=160, facecolor=DARK_BG)
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(
        len(rows_data),
        5,
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 2.05, 1.45], "hspace": 0.30, "wspace": 0.06},
    )
    if len(rows_data) == 1:
        axes = np.expand_dims(axes, axis=0)

    for idx, rd in enumerate(rows_data):
        ax0, ax1, ax2, ax3, ax4 = axes[idx]
        sr_m = rd["seed_row"]
        vr_m = rd["v5_row"]

        s_psnr = float(sr_m.get("psnr_db", 0.0))
        v_psnr = float(vr_m.get("psnr_db", 0.0))
        s_ten = float(sr_m.get("tenengrad_ratio_vs_gt", 0.0)) * 100.0
        v_ten = float(vr_m.get("tenengrad_ratio_vs_gt", 0.0)) * 100.0
        s_fs = sr_m.get("fastsam_small_psnr_db")
        v_fs = vr_m.get("fastsam_small_psnr_db")
        fs_px = int(vr_m.get("fastsam_px_count", 0))

        short_name = rd["name"][:30] + ("..." if len(rd["name"]) > 30 else "")
        ax0.imshow(rd["gt_rgb"])
        ax0.set_title(
            f"GT @{res}px | {rd['group_label']}\n{short_name} (FS={fs_px / 1000.0:.1f}k px)",
            color=TEXT_MAIN,
            fontsize=8.7,
            fontweight="bold",
            pad=6,
        )

        ax1.imshow(rd["seed_rgb"])
        ax1.set_title(
            f"Brush 800x800 Seed\nPSNR {s_psnr:.2f} dB | Ten {s_ten:.1f}% | FS {_fmt_fs(s_fs)}",
            color=ACCENT_CYAN,
            fontsize=8.6,
            fontweight="bold",
            pad=6,
        )

        ax2.imshow(rd["v5_rgb"])
        ax2.set_title(
            f"+ V5_DCA SH2\nPSNR {v_psnr:.2f} dB | Ten {v_ten:.1f}% | FS {_fmt_fs(v_fs)}",
            color=ACCENT_EMERALD,
            fontsize=8.6,
            fontweight="bold",
            pad=6,
        )

        ax3.imshow(rd["zoom_strip"])
        ax3.set_title(
            f"2.5x Zoom Patch (GT / Brush / V5)\nPSNR {s_psnr:.2f}->{v_psnr:.2f} | Ten {s_ten:.1f}%->{v_ten:.1f}% | FS {_fmt_fs(v_fs)}",
            color=ACCENT_GOLD,
            fontsize=8.6,
            fontweight="bold",
            pad=6,
        )

        ax4.imshow(rd["err_strip"])
        d_psnr = v_psnr - s_psnr
        d_ten = v_ten - s_ten
        d_fs_str = f"{(v_fs - s_fs):+.2f} dB" if (s_fs is not None and v_fs is not None) else "N/A"
        ax4.set_title(
            f"5x Abs Error Diff (Brush vs V5)\ndPSNR {d_psnr:+.2f} dB | dTen {d_ten:+.1f}% | dFS {d_fs_str}",
            color=ACCENT_CORAL if d_psnr < 0 else "#f1f5f9",
            fontsize=8.6,
            fontweight="bold",
            pad=6,
        )

        for ax in (ax0, ax1, ax2, ax3, ax4):
            ax.set_facecolor(DARK_BG)
            ax.axis("off")

    s_ov = seed_eval["overall"]
    v_ov = v5_eval["overall"]
    banner = (
        f"Brush 800 Seed: {s_ov.get('n_splats', 0):,} splats | PSNR {s_ov.get('mean_psnr_db', 0):.3f} dB | "
        f"Ten {s_ov.get('tenengrad_ratio_vs_gt', 0)*100:.1f}% | FS-Small {_fmt_fs(s_ov.get('fastsam_small_psnr_db'))}   ||   "
        f"+ V5_DCA SH2: {v_ov.get('n_splats', 0):,} splats | PSNR {v_ov.get('mean_psnr_db', 0):.3f} dB "
        f"({v_ov.get('mean_psnr_db', 0) - s_ov.get('mean_psnr_db', 0):+.3f} dB) | "
        f"Ten {v_ov.get('tenengrad_ratio_vs_gt', 0)*100:.1f}% | FS-Small {_fmt_fs(v_ov.get('fastsam_small_psnr_db'))}"
    )
    fig.suptitle(
        f"Lowpoly City Stage 3 A1 (@{res}px, 50 Views) — GT vs Brush 800 Seed vs + V5_DCA SH2",
        color="#fff6d6",
        fontsize=14.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(0.5, 0.952, banner, color="#cbd5e1", fontsize=9.8, ha="center", va="top")
    fig.subplots_adjust(left=0.015, right=0.985, top=0.905, bottom=0.02)

    canvas.draw()
    fig.savefig(out_p, facecolor=DARK_BG, dpi=160)
    with Image.open(out_p) as im_chk:
        im_chk.verify()
    return out_p


def _extract_runtime_breakdown(
    train_log: dict[str, Any],
    stage3a_audit: dict[str, Any] | None,
) -> dict[str, float]:
    """Extract Brush 800s, V5_DCA seconds, total compute seconds, and Old Stage 3a Heavy MVS seconds."""
    hist = train_log.get("history") or train_log.get("monitor_history") or train_log.get("steps") or []
    brush_s = float(
        train_log.get("stage3a_brush_s")
        or train_log.get("brush_wall_s")
        or train_log.get("stage2a_seed_seconds")
        or train_log.get("brush_seconds")
        or train_log.get("seed_wall_s")
        or 0.0
    )
    v5_s = float(
        train_log.get("stage3b_v5_s")
        or train_log.get("v5_wall_s")
        or train_log.get("stage2b_qp_seconds")
        or train_log.get("v5_dca_seconds")
        or train_log.get("train_wall_s")
        or (float(hist[-1].get("wall_s", 0.0)) if hist else 0.0)
    )
    total_s = float(
        train_log.get("total_compute_s")
        or train_log.get("total_wall_s")
        or train_log.get("wall_seconds")
        or (brush_s + v5_s)
    )
    if total_s <= 0.0:
        total_s = brush_s + v5_s

    old_mvs_s = OLD_STAGE3A_HEAVY_MVS_S
    if stage3a_audit:
        ref = stage3a_audit.get("stage3a_summary_ref") or {}
        timings = ref.get("timings_s") or {}
        fusion_mode = str(ref.get("fusion_mode", "cached_raw_ply"))
        t_rec = float(timings.get("total_stage3a_s", 0.0))
        if fusion_mode != "cached_raw_ply" and t_rec > 200.0:
            old_mvs_s = t_rec

    return {
        "brush_s": brush_s,
        "v5_s": v5_s,
        "total_compute_s": total_s,
        "old_stage3a_heavy_mvs_s": old_mvs_s,
    }


def save_convergence_and_speed_poster(
    seed_eval_1024: dict[str, Any],
    v5_eval_1024: dict[str, Any],
    seed_geom: dict[str, Any],
    v5_geom: dict[str, Any],
    displacement: dict[str, Any],
    train_log: dict[str, Any],
    stage3a_audit: dict[str, Any] | None,
    out_poster: Path | str,
) -> Path:
    """
    Render 2x2 high-DPI dark-slate poster `stage3_a1_convergence_and_speed_poster.png`:
      - Top-left: `V5_DCA` Convergence Curves (Monitor PSNR dB & Loss/EMA vs Updates/Seconds)
      - Top-right: Per-Group PSNR & Tenengrad Gain (All 50, Full 30, Close-up 20, FastSAM Small-Obj)
      - Bottom-left: Runtime Comparison Horizontal Bar Chart (Old Heavy MVS vs New Stage 3 A1)
      - Bottom-right: Geometry & Opacity Distribution Summary (`op_med`, `rg_p50`, KKT residual, VRAM)
    """
    out_p = Path(out_poster)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(17.2, 11.4), dpi=180, facecolor=DARK_BG)
    canvas = FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 2, left=0.115, right=0.96, top=0.90, bottom=0.07, hspace=0.33, wspace=0.25)

    def _style_ax(ax: Any) -> None:
        ax.set_facecolor(CARD_BG)
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.55, color=GRID_COL)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(BORDER_COL)
        ax.spines["bottom"].set_color(BORDER_COL)
        ax.tick_params(colors=TEXT_MUTED, labelsize=8.8)

    # 1. Top-Left: V5_DCA Convergence Curves
    ax_conv = fig.add_subplot(gs[0, 0])
    _style_ax(ax_conv)
    hist = train_log.get("history") or train_log.get("monitor_history") or train_log.get("steps") or []
    if hist:
        steps = [float(r.get("global_step", r.get("step", r.get("update", i + 1)))) for i, r in enumerate(hist)]
        walls = [float(r.get("wall_s", r.get("elapsed_s", r.get("time_s", i)))) for i, r in enumerate(hist)]
        psnrs = [float(r.get("monitor_psnr", r.get("psnr_db", r.get("psnr", 0.0)))) for r in hist]
        losses = [float(r.get("monitor_loss", r.get("loss", 0.0))) for r in hist]
        emas = [float(r.get("ema_loss", r.get("monitor_loss", r.get("loss", 0.0)))) for r in hist]

        l1 = ax_conv.plot(steps, psnrs, color=ACCENT_EMERALD, lw=2.3, marker="o", ms=3.8, label="Monitor PSNR (dB)")
        ax_conv.set_ylabel("Monitor PSNR (dB)", color=ACCENT_EMERALD, fontsize=9.5, fontweight="bold")
        ax_conv.set_xlabel(f"V5_DCA Updates (Total Wall: {walls[-1]:.1f}s)", color=TEXT_MAIN, fontsize=9.2)

        ax_loss = ax_conv.twinx()
        ax_loss.spines["top"].set_visible(False)
        ax_loss.spines["left"].set_visible(False)
        ax_loss.spines["right"].set_color(BORDER_COL)
        ax_loss.tick_params(colors=TEXT_MUTED, labelsize=8.6)
        l2 = ax_loss.plot(steps, losses, color=ACCENT_GOLD, lw=1.4, ls="--", alpha=0.85, label="Monitor Loss")
        l3 = ax_loss.plot(steps, emas, color=ACCENT_CORAL, lw=2.0, label="EMA Loss")
        ax_loss.set_ylabel("Loss / EMA Loss", color=ACCENT_GOLD, fontsize=9.5, fontweight="bold")

        lines = l1 + l2 + l3
        ax_conv.legend(lines, [ln.get_label() for ln in lines], loc="center right", facecolor=DARK_BG, edgecolor=BORDER_COL, labelcolor=TEXT_MAIN, fontsize=8.2)
    else:
        ax_conv.text(0.5, 0.5, "No history records in v5_dca_train_log.json", color=TEXT_MUTED, ha="center", va="center", transform=ax_conv.transAxes)
    ax_conv.set_title("V5_DCA Convergence (Monitor PSNR & Loss/EMA)", color=TEXT_MAIN, fontsize=11.5, fontweight="bold", pad=10)

    # 2. Top-Right: Per-Group PSNR & Tenengrad Gain (stacked sub-panels inside cell -> zero label overlap)
    gs_tr = gs[0, 1].subgridspec(2, 1, height_ratios=[1.12, 0.88], hspace=0.28)
    ax_gp = fig.add_subplot(gs_tr[0, 0])
    ax_gt = fig.add_subplot(gs_tr[1, 0])
    _style_ax(ax_gp)
    _style_ax(ax_gt)

    subsets = [
        ("All 50", seed_eval_1024["overall"], v5_eval_1024["overall"]),
        ("Full 30", seed_eval_1024["full_30"], v5_eval_1024["full_30"]),
        ("Close-up 20", seed_eval_1024["closeup_20"], v5_eval_1024["closeup_20"]),
        (
            "FastSAM\n(prio=255)",
            {
                "mean_psnr_db": seed_eval_1024["overall"].get("fastsam_small_psnr_db") or 0.0,
                "tenengrad_ratio_vs_gt": seed_eval_1024["overall"].get("fastsam_small_tenengrad") or 0.0,
            },
            {
                "mean_psnr_db": v5_eval_1024["overall"].get("fastsam_small_psnr_db") or 0.0,
                "tenengrad_ratio_vs_gt": v5_eval_1024["overall"].get("fastsam_small_tenengrad") or 0.0,
            },
        ),
    ]
    x_pos = np.arange(len(subsets), dtype=np.float64)
    bw = 0.34
    seed_p = [float(s[1].get("mean_psnr_db") or 0.0) for s in subsets]
    v5_p = [float(s[2].get("mean_psnr_db") or 0.0) for s in subsets]
    seed_t = [float(s[1].get("tenengrad_ratio_vs_gt") or 0.0) * 100.0 for s in subsets]
    v5_t = [float(s[2].get("tenengrad_ratio_vs_gt") or 0.0) * 100.0 for s in subsets]

    b1 = ax_gp.bar(x_pos - bw / 2, seed_p, width=bw, color=ACCENT_CYAN, edgecolor=DARK_BG, label="Brush 800 Seed")
    b2 = ax_gp.bar(x_pos + bw / 2, v5_p, width=bw, color=ACCENT_EMERALD, edgecolor=DARK_BG, label="+ V5_DCA SH2")
    p_vals = [v for v in seed_p + v5_p if v > 0]
    if p_vals:
        p_lo = max(0.0, math.floor(min(p_vals) - 2.5))
        p_hi = math.ceil(max(p_vals) + 2.8)
        ax_gp.set_ylim(p_lo, p_hi)
    for rect, val in zip(b1, seed_p):
        ax_gp.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.12, f"{val:.2f}", ha="center", va="bottom", color=ACCENT_CYAN, fontsize=7.6, fontweight="bold")
    for rect, val, sval in zip(b2, v5_p, seed_p):
        ax_gp.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.12, f"{val:.2f}\n({val - sval:+.2f})", ha="center", va="bottom", color=ACCENT_EMERALD, fontsize=7.4, fontweight="bold")
    ax_gp.set_xticks(x_pos)
    ax_gp.set_xticklabels([s[0].replace("\n", " ") for s in subsets], fontsize=8.0, color=TEXT_MUTED)
    ax_gp.set_ylabel("PSNR (dB)", color=TEXT_MAIN, fontsize=8.8)
    ax_gp.set_title("Per-Group @1024px PSNR & Tenengrad Gain", color=TEXT_MAIN, fontsize=11.5, fontweight="bold", pad=8)
    ax_gp.legend(loc="upper right", ncol=2, facecolor=DARK_BG, edgecolor=BORDER_COL, labelcolor=TEXT_MAIN, fontsize=7.8)

    t1 = ax_gt.bar(x_pos - bw / 2, seed_t, width=bw, color="#0284c7", edgecolor=DARK_BG)
    t2 = ax_gt.bar(x_pos + bw / 2, v5_t, width=bw, color="#10b981", edgecolor=DARK_BG)
    t_vals = [v for v in seed_t + v5_t if v > 0]
    t_hi = max(118.0, math.ceil(max(t_vals) + 14.0)) if t_vals else 120.0
    ax_gt.set_ylim(max(0.0, min(t_vals) - 18.0) if t_vals else 0.0, t_hi)
    ax_gt.axhline(100.0, color=ACCENT_GOLD, lw=1.0, ls=":", alpha=0.8)
    for rect, val in zip(t1, seed_t):
        ax_gt.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.8, f"{val:.1f}%", ha="center", va="bottom", color=ACCENT_CYAN, fontsize=7.5)
    for rect, val in zip(t2, v5_t):
        ax_gt.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.8, f"{val:.1f}%", ha="center", va="bottom", color=ACCENT_EMERALD, fontsize=7.5, fontweight="bold")
    ax_gt.set_xticks(x_pos)
    ax_gt.set_xticklabels([s[0] for s in subsets], fontsize=8.2, color=TEXT_MAIN)
    ax_gt.set_ylabel("Ten Ratio (%)", color=TEXT_MAIN, fontsize=8.8)

    # 3. Bottom-Left: Runtime Comparison Horizontal Bar Chart
    ax_rt = fig.add_subplot(gs[1, 0])
    _style_ax(ax_rt)
    rt = _extract_runtime_breakdown(train_log, stage3a_audit)
    old_mvs_s = rt["old_stage3a_heavy_mvs_s"]
    brush_s = rt["brush_s"]
    v5_s = rt["v5_s"]
    total_new_s = max(rt["total_compute_s"], 1e-6)
    speedup = old_mvs_s / total_new_s

    y_rt = np.array([1.0, 0.0])
    ax_rt.barh([1.0], [old_mvs_s], height=0.45, color=ACCENT_CORAL, edgecolor=DARK_BG, label="Old Stage 3a Heavy MVS")
    ax_rt.barh([0.0], [brush_s], height=0.45, color=ACCENT_CYAN, edgecolor=DARK_BG, label="Brush 800x800 Seed")
    ax_rt.barh([0.0], [v5_s], left=[brush_s], height=0.45, color=ACCENT_EMERALD, edgecolor=DARK_BG, label="+ V5_DCA SH2")
    if brush_s + v5_s <= 0.0 and total_new_s > 0.0:
        ax_rt.barh([0.0], [total_new_s], height=0.45, color=ACCENT_EMERALD, edgecolor=DARK_BG)

    max_x = max(old_mvs_s, total_new_s, 1.0) * 1.32
    ax_rt.set_xlim(0.0, max_x)
    ax_rt.text(old_mvs_s + max_x * 0.015, 1.0, f"{old_mvs_s:,.2f}s", va="center", ha="left", color=ACCENT_CORAL, fontsize=9.8, fontweight="bold")
    new_lbl = f"{total_new_s:,.2f}s ({brush_s:.1f}s + {v5_s:.1f}s)\nSpeedup: {speedup:.2f}x faster"
    ax_rt.text(max(total_new_s, brush_s + v5_s) + max_x * 0.015, 0.0, new_lbl, va="center", ha="left", color=ACCENT_EMERALD, fontsize=9.4, fontweight="bold")

    ax_rt.set_yticks(y_rt)
    ax_rt.set_yticklabels(["Old Stage 3a\nHeavy MVS", "New Stage 3 A1\n(Brush + V5_DCA)"], color=TEXT_MAIN, fontsize=9.2, fontweight="bold")
    ax_rt.set_xlabel("Runtime (seconds)", color=TEXT_MAIN, fontsize=9.2)
    ax_rt.set_title(f"Pipeline Runtime Comparison — {speedup:.2f}x Speedup", color=TEXT_MAIN, fontsize=11.5, fontweight="bold", pad=10)
    ax_rt.legend(loc="lower right", facecolor=DARK_BG, edgecolor=BORDER_COL, labelcolor=TEXT_MAIN, fontsize=8.0)

    # 4. Bottom-Right: Geometry & Opacity Distribution Summary
    ax_gm = fig.add_subplot(gs[1, 1])
    ax_gm.set_facecolor(CARD_BG)
    for sp_name in ("top", "right", "left", "bottom"):
        ax_gm.spines[sp_name].set_color(BORDER_COL)
    ax_gm.set_xticks([])
    ax_gm.set_yticks([])
    ax_gm.set_title("Geometry, Opacity IQR, KKT & VRAM Audit Summary", color=TEXT_MAIN, fontsize=11.5, fontweight="bold", pad=10)

    max_kkt = train_log.get("max_kkt_residual")
    if max_kkt is None:
        max_kkt = train_log.get("max_kkt")
    peak_vram = float(train_log.get("peak_vram_mb") or train_log.get("vram_mb") or 0.0)
    v5_ov = v5_eval_1024["overall"]

    # Draw visual Opacity IQR horizontal bars at top of card
    ax_gm.text(0.04, 0.91, "Opacity Distribution (p25 -- median -- p75)", color=ACCENT_GOLD, fontsize=9.2, fontweight="bold", transform=ax_gm.transAxes)
    for row_y, lbl, gm, col in (
        (0.80, "Brush 800 Seed", seed_geom, ACCENT_CYAN),
        (0.69, "+ V5_DCA SH2", v5_geom, ACCENT_EMERALD),
    ):
        p25 = float(gm.get("op_p25", 0.0))
        med = float(gm.get("op_med", 0.0))
        p75 = float(gm.get("op_p75", 0.0))
        x_base, x_span = 0.28, 0.48
        ax_gm.text(0.04, row_y, lbl, color=col, fontsize=8.8, fontweight="bold", va="center", transform=ax_gm.transAxes)
        ax_gm.plot([x_base, x_base + x_span], [row_y, row_y], color=GRID_COL, lw=5, solid_capstyle="round", transform=ax_gm.transAxes)
        ax_gm.plot([x_base + p25 * x_span, x_base + p75 * x_span], [row_y, row_y], color=col, lw=7, solid_capstyle="round", alpha=0.85, transform=ax_gm.transAxes)
        ax_gm.scatter([x_base + med * x_span], [row_y], color="#fff6d6", s=42, zorder=5, transform=ax_gm.transAxes)
        ax_gm.text(x_base + x_span + 0.02, row_y, f"med={med:.3f} [{p25:.2f}, {p75:.2f}]", color=TEXT_MAIN, fontsize=8.2, va="center", transform=ax_gm.transAxes)

    summary_lines = [
        f"Splats (Seed -> V5)  : {seed_geom.get('n_splats', 0):,} -> {v5_geom.get('n_splats', 0):,}  (active op>=0.015: {v5_geom.get('active_op015', 0):,})",
        f"Gaussian rg_p50 (mm) : {seed_geom.get('rg_p50_mm', 0):.3f} -> {v5_geom.get('rg_p50_mm', 0):.3f}  |  rmax_p50/p90: {v5_geom.get('rmax_p50_mm', 0):.3f}/{v5_geom.get('rmax_p90_mm', 0):.3f}",
        f"Norm Radius rg_p50   : {v5_geom.get('rg_p50_norm', 0):.5f}  |  World-Extent %: {v5_geom.get('rg_p50_ext_pct', 0):.4f}%",
        f"3D Centroid Disp     : med={displacement.get('median_mm', 0):.3f} mm ({displacement.get('median_norm', 0):.5f} norm) | p90={displacement.get('p90_mm', 0):.3f} mm [{displacement.get('mode')}]",
        f"Solver KKT Residual  : {f'{float(max_kkt):.2e}' if max_kkt is not None else 'N/A'} (limit <= 1.00e-08)",
        f"Peak VRAM & AlphaIoU : {peak_vram:.1f} MB (limit <= 5000 MB)  |  @1024px Alpha-IoU = {v5_ov.get('mean_alpha_iou', 0):.5f}",
    ]
    for idx_l, txt in enumerate(summary_lines):
        ax_gm.text(0.04, 0.54 - idx_l * 0.088, txt, color=TEXT_MAIN, fontsize=8.4, family="monospace", va="center", transform=ax_gm.transAxes)

    fig.suptitle(
        "Lowpoly City Stage 3 A1 — V5_DCA SH2 Convergence, Speedup & Geometry Summary",
        color="#fff6d6",
        fontsize=14.5,
        fontweight="bold",
        y=0.965,
    )
    canvas.draw()
    fig.savefig(out_p, facecolor=DARK_BG, dpi=180)
    with Image.open(out_p) as im_chk:
        im_chk.verify()
    return out_p


# ---------------------------------------------------------------------------
# Audit Report & Orchestration
# ---------------------------------------------------------------------------
def build_audit_report(
    seed_eval_1024: dict[str, Any],
    v5_eval_1024: dict[str, Any],
    seed_eval_800: dict[str, Any] | None,
    v5_eval_800: dict[str, Any] | None,
    seed_geom: dict[str, Any],
    v5_geom: dict[str, Any],
    displacement: dict[str, Any],
    train_log: dict[str, Any],
    stage2_summary: dict[str, Any] | None,
    stage3a_audit: dict[str, Any] | None,
    runtime_peak_vram_mb: float = 0.0,
) -> dict[str, Any]:
    """Assemble `stage3_a1_audit_report.json` with all 6 explicit PASS/FAIL checks."""
    s10 = seed_eval_1024["overall"]
    v10 = v5_eval_1024["overall"]
    delta_psnr_1024 = float(v10["mean_psnr_db"]) - float(s10["mean_psnr_db"])

    s_fs = s10.get("fastsam_small_psnr_db")
    v_fs = v10.get("fastsam_small_psnr_db")
    delta_fs_psnr = (float(v_fs) - float(s_fs)) if (s_fs is not None and v_fs is not None) else None

    max_kkt = train_log.get("max_kkt_residual")
    if max_kkt is None:
        max_kkt = train_log.get("max_kkt")
    max_kkt_f = float(max_kkt) if max_kkt is not None else None

    v5_aiou_1024 = float(v10["mean_alpha_iou"])
    train_vram = float(train_log.get("peak_vram_mb") or train_log.get("vram_mb") or 0.0)
    peak_vram_mb = max(train_vram, float(runtime_peak_vram_mb))

    rt = _extract_runtime_breakdown(train_log, stage3a_audit)
    old_stage3a_s = rt["old_stage3a_heavy_mvs_s"]
    total_compute_s = rt["total_compute_s"]
    speedup = (old_stage3a_s / total_compute_s) if total_compute_s > 0.0 else 0.0

    checks = {
        "v5_improves_psnr_1024": bool(delta_psnr_1024 > 0.0),
        "v5_improves_fastsam_small": bool(delta_fs_psnr is not None and delta_fs_psnr >= 0.0),
        "kkt_residual_ok": bool(max_kkt_f is not None and math.isfinite(max_kkt_f) and max_kkt_f <= 1e-8),
        "alpha_iou_ok": bool(v5_aiou_1024 >= 0.96),
        "vram_budget_ok": bool(peak_vram_mb <= 5000.0),
        "faster_than_old_mvs_stage3a_gt_1_5x": bool(total_compute_s > 0.0 and speedup > 1.5),
    }

    def _strip_renders(d: dict[str, Any] | None) -> dict[str, Any] | None:
        if d is None:
            return None
        return {k: v for k, v in d.items() if k != "renders"}

    return _sanitize_json(
        {
            "pipeline": "stage3_v5_dca_a1",
            "passed": bool(all(checks.values())),
            "checks": checks,
            "summary_metrics": {
                "delta_psnr_1024_db": round(delta_psnr_1024, 4),
                "delta_fastsam_small_psnr_db": round(delta_fs_psnr, 4) if delta_fs_psnr is not None else None,
                "max_kkt_residual": max_kkt_f,
                "v5_alpha_iou_1024": v5_aiou_1024,
                "peak_vram_mb": round(peak_vram_mb, 2),
                "old_stage3a_heavy_mvs_s": round(old_stage3a_s, 3),
                "total_compute_s": round(total_compute_s, 3),
                "brush_wall_s": round(rt["brush_s"], 3),
                "v5_wall_s": round(rt["v5_s"], 3),
                "speedup_vs_old_mvs": round(speedup, 3),
                "speedup_vs_old_mvs_gt_2x": bool(total_compute_s > 0.0 and speedup > 2.0),
            },
            "geometry": {
                "seed": seed_geom,
                "v5_dca": v5_geom,
                "centroid_displacement": displacement,
            },
            "eval_1024": {
                "seed": _strip_renders(seed_eval_1024),
                "v5_dca": _strip_renders(v5_eval_1024),
            },
            "eval_800": {
                "seed_overall": (seed_eval_800 or {}).get("overall"),
                "v5_dca_overall": (v5_eval_800 or {}).get("overall"),
            },
            "references": {
                "stage2_registered_views": (stage2_summary or {}).get("registered_views"),
                "stage2_focal_error_pct": (stage2_summary or {}).get("focal_error_pct"),
                "stage3a_cached_postprocess_s": (
                    (stage3a_audit or {}).get("stage3a_summary_ref", {}).get("timings_s", {}).get("total_stage3a_s")
                ),
            },
        }
    )


def _read_optional_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def run_evaluation_and_posters(
    seed_ply: Path | str | None = None,
    refined_ply: Path | str = DEFAULT_REFINED_PLY,
    train_log_path: Path | str = DEFAULT_TRAIN_LOG,
    stage2_summary_path: Path | str = DEFAULT_STAGE2_SUMMARY,
    stage3a_audit_path: Path | str = DEFAULT_STAGE3A_AUDIT,
    sparse_dir: Path | str = DEFAULT_SPARSE_DIR,
    images_dir: Path | str = DEFAULT_IMAGES_DIR,
    priority_dir: Path | str = DEFAULT_PRIORITY_DIR,
    out_dir: Path | str = STAGE3_A1_DIR,
    bg: float = 0.12,
    skip_800: bool = False,
) -> dict[str, Any]:
    """Run full dual-resolution 50-view evaluation, poster generation, and audit JSON export."""
    seed_p = resolve_seed_ply_path(seed_ply)
    refined_p = Path(refined_ply)
    if not refined_p.exists():
        raise FileNotFoundError(f"Missing refined PLY: {refined_p}")

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    train_log = _read_optional_json(Path(train_log_path))
    stage2_summary = _read_optional_json(Path(stage2_summary_path))
    stage3a_audit = _read_optional_json(Path(stage3a_audit_path))

    scene = load_city_scene(sparse_txt_dir=sparse_dir, images_dir=images_dir, priority_dir=priority_dir)
    eng = FastGpuQP2BregmanSh2Engine()
    torch.cuda.reset_peak_memory_stats(eng.device)

    seed_eval_1024 = evaluate_ply_50views(seed_p, scene, eng, eval_res=1024, bg=bg, compute_fastsam_mask=True, return_renders=True)
    v5_eval_1024 = evaluate_ply_50views(refined_p, scene, eng, eval_res=1024, bg=bg, compute_fastsam_mask=True, return_renders=True)

    poster1 = save_before_vs_after_poster(
        seed_eval=seed_eval_1024,
        v5_eval=v5_eval_1024,
        out_poster=out_root / "stage3_a1_before_vs_after_poster.png",
        priority_dir=priority_dir,
        eval_res=1024,
    )
    seed_eval_1024.pop("renders", None)
    v5_eval_1024.pop("renders", None)
    scene["gpu_views"].pop("1024", None)
    gc.collect()
    torch.cuda.empty_cache()

    seed_eval_800: dict[str, Any] | None = None
    v5_eval_800: dict[str, Any] | None = None
    if not skip_800:
        seed_eval_800 = evaluate_ply_50views(seed_p, scene, eng, eval_res=800, bg=bg, compute_fastsam_mask=False, return_renders=False)
        v5_eval_800 = evaluate_ply_50views(refined_p, scene, eng, eval_res=800, bg=bg, compute_fastsam_mask=False, return_renders=False)
        scene["gpu_views"].pop("800", None)
        gc.collect()
        torch.cuda.empty_cache()

    eval_peak_vram_mb = float(torch.cuda.max_memory_allocated(eng.device) / (1024.0 * 1024.0))
    seed_geom = compute_extended_geometry_stats(seed_p, cam_extent=scene["cam_extent"], scene_center=scene["scene_center"])
    v5_geom = compute_extended_geometry_stats(refined_p, cam_extent=scene["cam_extent"], scene_center=scene["scene_center"])
    displacement = compute_centroid_displacement(seed_p, refined_p, cam_extent=scene["cam_extent"])

    poster2 = save_convergence_and_speed_poster(
        seed_eval_1024=seed_eval_1024,
        v5_eval_1024=v5_eval_1024,
        seed_geom=seed_geom,
        v5_geom=v5_geom,
        displacement=displacement,
        train_log=train_log,
        stage3a_audit=stage3a_audit,
        out_poster=out_root / "stage3_a1_convergence_and_speed_poster.png",
    )

    audit = build_audit_report(
        seed_eval_1024=seed_eval_1024,
        v5_eval_1024=v5_eval_1024,
        seed_eval_800=seed_eval_800,
        v5_eval_800=v5_eval_800,
        seed_geom=seed_geom,
        v5_geom=v5_geom,
        displacement=displacement,
        train_log=train_log,
        stage2_summary=stage2_summary,
        stage3a_audit=stage3a_audit,
        runtime_peak_vram_mb=eval_peak_vram_mb,
    )
    audit_path = out_root / "stage3_a1_audit_report.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[Audit JSON] {audit_path} (passed={audit['passed']})")
    print(f"[Poster 1]   {poster1}")
    print(f"[Poster 2]   {poster2}")
    return audit


# ---------------------------------------------------------------------------
# CPU-Only --self-test
# ---------------------------------------------------------------------------
def _write_synthetic_sh2_ply(
    path: Path,
    xyz: np.ndarray,
    scales_log: np.ndarray,
    quats_wxyz: np.ndarray,
    opac_logit: np.ndarray,
    f_dc: np.ndarray,
    sh_chan_major: np.ndarray,
) -> None:
    """Write synthetic binary little-endian SH2 PLY for CPU-only unit tests."""
    n = int(len(xyz))
    props = (
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{k}" for k in range(24)]
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    )
    arr = np.zeros((n, len(props)), dtype="<f4")
    arr[:, 0:3] = xyz
    arr[:, 6:9] = f_dc
    arr[:, 9:33] = sh_chan_major
    arr[:, 33] = opac_logit
    arr[:, 34:37] = scales_log
    arr[:, 37:41] = quats_wxyz
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        + "".join(f"property float {nm}\n" for nm in props)
        + "end_header\n"
    ).encode("ascii")
    with path.open("wb") as f:
        f.write(header)
        f.write(arr.tobytes())


def run_self_test() -> dict[str, Any]:
    """Run CPU-only unit tests for metrics, PLY loading, geometry/displacement, and poster creation."""
    dev = torch.device("cpu")
    kh, kv = make_separable_ssim_kernels(dev)
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev, dtype=torch.float32).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3).contiguous()

    # 1. Synthetic image metrics tests on CPU
    H, W = 128, 128
    yy, xx = np.mgrid[0:H, 0:W]
    gt_a_np = ((xx >= 24) & (xx < 104) & (yy >= 24) & (yy < 104)).astype(np.float32)
    gt_rgb_np = np.zeros((H, W, 3), dtype=np.float32)
    gt_rgb_np[:, :, 0] = 0.25 + 0.55 * np.sin(xx * 0.25) ** 2
    gt_rgb_np[:, :, 1] = 0.20 + 0.60 * np.cos(yy * 0.20) ** 2
    gt_rgb_np[:, :, 2] = 0.30 + 0.40 * ((xx + yy) % 8 < 4)
    gt_comp_np = gt_rgb_np * gt_a_np[:, :, None] + (1.0 - gt_a_np[:, :, None]) * 0.12

    gt_comp = torch.from_numpy(gt_comp_np)
    gt_a = torch.from_numpy(gt_a_np)
    prio_255 = (xx >= 48) & (xx < 72) & (yy >= 48) & (yy < 72)  # 576 pixels >= 32

    m_exact = compute_view_metrics_torch(
        gt_comp, gt_a, gt_comp, gt_a, kh, kv, kx, ky, fastsam_mask_255=prio_255
    )
    assert m_exact["psnr_db"] >= 99.0, f"Expected exact PSNR>=99, got {m_exact['psnr_db']}"
    assert m_exact["bbox_psnr_db"] >= 99.0
    assert m_exact["ssim"] >= 0.9999, f"Expected exact SSIM~1.0, got {m_exact['ssim']}"
    assert math.isclose(m_exact["alpha_iou"], 1.0, abs_tol=1e-6)
    assert math.isclose(m_exact["tenengrad_ratio_vs_gt"], 1.0, abs_tol=1e-5)
    assert m_exact["fastsam_px_count"] == 576
    assert m_exact["fastsam_small_psnr_db"] is not None and m_exact["fastsam_small_psnr_db"] >= 99.0
    assert m_exact["fastsam_small_tenengrad"] is not None and math.isclose(m_exact["fastsam_small_tenengrad"], 1.0, abs_tol=1e-5)

    # Blurred & shifted prediction test
    pred_blur_np = cv2.GaussianBlur(gt_comp_np, (5, 5), 1.2)
    pred_a_np = np.where((xx >= 26) & (xx < 104) & (yy >= 24) & (yy < 104), 0.9, 0.1).astype(np.float32)
    m_deg = compute_view_metrics_torch(
        torch.from_numpy(pred_blur_np),
        torch.from_numpy(pred_a_np),
        gt_comp,
        gt_a,
        kh,
        kv,
        kx,
        ky,
        fastsam_mask_255=prio_255,
    )
    assert 10.0 < m_deg["psnr_db"] < 50.0
    assert m_deg["bbox_psnr_db"] < m_deg["psnr_db"], "Expected bbox PSNR < full PSNR when bg matches"
    assert 0.3 < m_deg["ssim"] < 0.999
    assert math.isclose(m_deg["alpha_iou"], (78 * 80) / (80 * 80), abs_tol=1e-5)
    assert 0.05 < m_deg["tenengrad_ratio_vs_gt"] < 0.95
    assert m_deg["fastsam_small_psnr_db"] is not None and m_deg["fastsam_small_tenengrad"] is not None
    assert m_deg["fastsam_small_tenengrad"] < 0.95

    # Small FastSAM mask (< 32 pixels) must return None and be excluded from valid-view average
    tiny_mask = np.zeros((H, W), dtype=bool)
    tiny_mask[50:54, 50:55] = True  # 20 px < 32
    m_tiny = compute_view_metrics_torch(
        torch.from_numpy(pred_blur_np), gt_a, gt_comp, gt_a, kh, kv, kx, ky, fastsam_mask_255=tiny_mask
    )
    assert m_tiny["fastsam_px_count"] == 20
    assert m_tiny["fastsam_small_psnr_db"] is None and m_tiny["fastsam_small_tenengrad"] is None

    agg = aggregate_view_metrics([m_deg, m_tiny])
    assert agg["fastsam_valid_views"] == 1
    assert math.isclose(agg["fastsam_small_psnr_db"], round(m_deg["fastsam_small_psnr_db"], 3), abs_tol=1e-3)

    # 2. Synthetic PLY loading, geometry, displacement, posters, and audit JSON in temp dir
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        rng = np.random.default_rng(7)
        n_pts = 64
        sc = np.array([1.0, -0.5, 0.25], dtype=np.float32)
        ext = 2.0
        xyz_b = rng.normal(0.0, 0.3, size=(n_pts, 3)).astype(np.float32) + sc
        xyz_a = xyz_b + np.array([0.004, -0.003, 0.002], dtype=np.float32)
        scales_log = np.full((n_pts, 3), math.log(0.01), dtype=np.float32)
        quats = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_pts, 1))
        opac = np.full((n_pts,), 2.0, dtype=np.float32)
        f_dc = rng.uniform(-0.8, 0.8, size=(n_pts, 3)).astype(np.float32)
        sh_cm = rng.uniform(-0.2, 0.2, size=(n_pts, 24)).astype(np.float32)

        ply_b = tmp / "seed.ply"
        ply_a = tmp / "refined.ply"
        ply_c = tmp / "refined_diff_n.ply"
        _write_synthetic_sh2_ply(ply_b, xyz_b, scales_log, quats, opac, f_dc, sh_cm)
        _write_synthetic_sh2_ply(ply_a, xyz_a, scales_log * 0.99, quats, opac, f_dc, sh_cm)
        _write_synthetic_sh2_ply(ply_c, xyz_a[:48], scales_log[:48], quats[:48], opac[:48], f_dc[:48], sh_cm[:48])

        p_ten, sh_ten = load_world_ply_to_norm_tensors(ply_b, sc, ext, device=dev)
        assert p_ten.shape == (n_pts, 13) and sh_ten.shape == (n_pts, 8, 3)
        assert torch.allclose(p_ten[:, 10:13], torch.clamp(torch.from_numpy(0.5 + C0_SH * f_dc), -2.5, 3.5), atol=1e-5)
        assert torch.allclose(sh_ten[:, :, 1], torch.from_numpy(sh_cm[:, 8:16]), atol=1e-6)

        geom_b = compute_extended_geometry_stats(ply_b, cam_extent=ext, scene_center=sc)
        geom_a = compute_extended_geometry_stats(ply_a, cam_extent=ext, scene_center=sc)
        assert geom_b["n_splats"] == n_pts and geom_b["active_op015"] == n_pts
        assert geom_b["rg_p50_mm"] > 0.0 and geom_b["rg_p50_norm"] > 0.0

        disp_eq = compute_centroid_displacement(ply_b, ply_a, cam_extent=ext)
        assert disp_eq["mode"] == "elementwise"
        expected_mm = math.sqrt(0.004**2 + 0.003**2 + 0.002**2) * 1000.0
        assert math.isclose(disp_eq["median_mm"], expected_mm, abs_tol=0.05)

        disp_nn = compute_centroid_displacement(ply_b, ply_c, cam_extent=ext)
        assert disp_nn["mode"] == "cKDTree_nn_50k" and disp_nn["n_sampled"] == 48

        # Build mock 50-view eval dicts + renders + train log + priority maps
        prio_dir = tmp / "priority_maps"
        prio_dir.mkdir(parents=True, exist_ok=True)
        gt_u8 = np.clip(np.rint(gt_comp_np * 255.0), 0, 255).astype(np.uint8)
        sd_u8 = np.clip(np.rint(pred_blur_np * 255.0), 0, 255).astype(np.uint8)
        v5_u8 = np.clip(np.rint((0.7 * gt_comp_np + 0.3 * pred_blur_np) * 255.0), 0, 255).astype(np.uint8)

        pm_u8 = np.where(prio_255, 255, 100).astype(np.uint8)
        mock_groups = (
            [("tierA_mid_full", f"view_{i:03d}_tierA_mid_full_el+28_az000.png") for i in range(12)]
            + [("tierB_low_full", f"view_{i:03d}_tierB_low_full_el+14_az015.png") for i in range(12, 20)]
            + [("tierC_high_full", f"view_{i:03d}_tierC_high_full_el+52_az022.png") for i in range(20, 30)]
            + [("tierE_closeup", f"view_{i:03d}_tierE_closeup_center_el+38_az000.png") for i in range(36, 56)]
        )

        seed_pv, v5_pv = [], []
        seed_renders, v5_renders = {}, {}
        for idx, (grp, nm) in enumerate(mock_groups):
            m_tag = re.match(r"^(view_\d+)", nm)
            assert m_tag is not None
            cv2.imwrite(str(prio_dir / f"{m_tag.group(1)}.png"), pm_u8)
            seed_pv.append(
                {
                    "view_idx": idx,
                    "name": nm,
                    "group": grp,
                    "psnr_db": 31.2 + 0.05 * idx,
                    "bbox_psnr_db": 29.8 + 0.05 * idx,
                    "ssim": 0.945,
                    "alpha_iou": 0.975,
                    "tenengrad_ratio_vs_gt": 0.88,
                    "fastsam_small_psnr_db": 28.4 + 0.04 * idx,
                    "fastsam_small_tenengrad": 0.84,
                    "fastsam_px_count": 576 + idx,
                }
            )
            v5_pv.append(
                {
                    "view_idx": idx,
                    "name": nm,
                    "group": grp,
                    "psnr_db": 35.6 + 0.06 * idx,
                    "bbox_psnr_db": 34.1 + 0.06 * idx,
                    "ssim": 0.976,
                    "alpha_iou": 0.989,
                    "tenengrad_ratio_vs_gt": 0.97,
                    "fastsam_small_psnr_db": 33.1 + 0.05 * idx,
                    "fastsam_small_tenengrad": 0.96,
                    "fastsam_px_count": 576 + idx,
                }
            )
            seed_renders[nm] = {"gt_rgb": gt_u8, "pred_rgb": sd_u8}
            v5_renders[nm] = {"gt_rgb": gt_u8, "pred_rgb": v5_u8}

        def _mk_eval(pv: list[dict[str, Any]], rend: dict[str, Any], n_sp: int) -> dict[str, Any]:
            return {
                "eval_res": 128,
                "overall": {**aggregate_view_metrics(pv), "n_splats": n_sp, "eval_res": 128},
                "full_30": aggregate_view_metrics([r for r in pv if r["group"] in FULL_30_GROUPS]),
                "closeup_20": aggregate_view_metrics([r for r in pv if r["group"] in CLOSEUP_20_GROUPS]),
                "per_group": {g: aggregate_view_metrics([r for r in pv if r["group"] == g], include_rep=True) for g in CITY_GROUP_ORDER},
                "per_view": pv,
                "renders": rend,
            }

        seed_eval = _mk_eval(seed_pv, seed_renders, 220000)
        v5_eval = _mk_eval(v5_pv, v5_renders, 240000)
        train_log = {
            "brush_wall_s": 78.4,
            "v5_wall_s": 142.6,
            "total_compute_s": 221.0,
            "max_kkt_residual": 3.4e-10,
            "peak_vram_mb": 2650.0,
            "history": [
                {"global_step": k * 4, "wall_s": k * 14.2, "monitor_psnr": 31.5 + 0.55 * k, "monitor_loss": 0.045 * (0.85**k), "ema_loss": 0.048 * (0.87**k)}
                for k in range(1, 11)
            ],
        }
        stage3a_audit = {"stage3a_summary_ref": {"fusion_mode": "cached_raw_ply", "timings_s": {"total_stage3a_s": 26.908}}}

        p1 = save_before_vs_after_poster(seed_eval, v5_eval, tmp / "stage3_a1_before_vs_after_poster.png", priority_dir=prio_dir, eval_res=128)
        p2 = save_convergence_and_speed_poster(seed_eval, v5_eval, geom_b, geom_a, disp_eq, train_log, stage3a_audit, tmp / "stage3_a1_convergence_and_speed_poster.png")
        assert p1.exists() and p1.stat().st_size > 20_000, f"Poster 1 missing/too small: {p1}"
        assert p2.exists() and p2.stat().st_size > 20_000, f"Poster 2 missing/too small: {p2}"

        audit = build_audit_report(seed_eval, v5_eval, None, None, geom_b, geom_a, disp_eq, train_log, {"registered_views": 50}, stage3a_audit)
        assert audit["passed"] is True, f"Expected audit PASS, got checks={audit['checks']}"
        assert len(audit["checks"]) == 6

        bad_log = {**train_log, "max_kkt_residual": 5e-6}
        bad_audit = build_audit_report(seed_eval, v5_eval, None, None, geom_b, geom_a, disp_eq, bad_log, None, stage3a_audit)
        assert bad_audit["checks"]["kkt_residual_ok"] is False and bad_audit["passed"] is False

    assert not torch.cuda.is_initialized(), "CPU-only --self-test unexpectedly initialized CUDA!"
    print(
        f"[SELF-TEST PASS] metrics_exact_psnr={m_exact['psnr_db']:.2f}dB, "
        f"deg_psnr={m_deg['psnr_db']:.2f}dB, deg_ssim={m_deg['ssim']:.4f}, "
        f"deg_aiou={m_deg['alpha_iou']:.4f}, deg_ten={m_deg['tenengrad_ratio_vs_gt']:.4f}, "
        f"fs_psnr={m_deg['fastsam_small_psnr_db']:.2f}dB, posters_ok=2, checks=6/6"
    )
    return {"passed": True}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 3 A1: Dual-Res 50-View Evaluator, Posters & Audit JSON")
    ap.add_argument("--seed-ply", type=Path, default=None, help="Seed PLY path (default: city_brush800_seed_pruned.ply or fallback)")
    ap.add_argument("--refined-ply", type=Path, default=DEFAULT_REFINED_PLY, help="V5_DCA refined PLY path")
    ap.add_argument("--train-log", type=Path, default=DEFAULT_TRAIN_LOG, help="V5_DCA train log JSON")
    ap.add_argument("--stage2-summary", type=Path, default=DEFAULT_STAGE2_SUMMARY, help="Stage 2 SfM summary JSON")
    ap.add_argument("--stage3a-audit", type=Path, default=DEFAULT_STAGE3A_AUDIT, help="Stage 3a MVS audit JSON")
    ap.add_argument("--sparse-dir", type=Path, default=DEFAULT_SPARSE_DIR, help="COLMAP sparse_txt/0 directory")
    ap.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR, help="Clean COLMAP RGBA images directory")
    ap.add_argument("--priority-dir", type=Path, default=DEFAULT_PRIORITY_DIR, help="FastSAM priority_maps directory")
    ap.add_argument("--out-dir", type=Path, default=STAGE3_A1_DIR, help="Output directory for posters & audit report")
    ap.add_argument("--bg", type=float, default=0.12, help="Background gray level (default: 0.12)")
    ap.add_argument("--skip-800", action="store_true", help="Skip secondary @800px fast summary evaluation")
    ap.add_argument("--self-test", action="store_true", help="Run fast CPU-only self-test and exit")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return 0

    audit = run_evaluation_and_posters(
        seed_ply=args.seed_ply,
        refined_ply=args.refined_ply,
        train_log_path=args.train_log,
        stage2_summary_path=args.stage2_summary,
        stage3a_audit_path=args.stage3a_audit,
        sparse_dir=args.sparse_dir,
        images_dir=args.images_dir,
        priority_dir=args.priority_dir,
        out_dir=args.out_dir,
        bg=args.bg,
        skip_800=args.skip_800,
    )
    return 0 if audit.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
