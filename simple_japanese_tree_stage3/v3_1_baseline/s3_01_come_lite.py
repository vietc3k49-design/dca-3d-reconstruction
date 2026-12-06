#!/usr/bin/env python3
"""
Stage 3.0 CoMe-Lite Surface Consolidation for Simple Japanese Tree.

Standalone Python 3.11 + PyTorch CUDA script reusing:
  - `FastGpuQP2ComeSh2Engine`, `ComeLossConfig` (`mod_02_nvrtc_come_engine.py`)
  - `build_morton_pairs_fast_gpu`, `export_world_ply_sh2`, `make_separable_ssim_kernels`,
    `sep_gauss_blur`, `_rodrigues_batch_np`, `_rotmat_to_quat_wxyz_np`,
    `compute_ply_geometry_stats` (`mod_02_nvrtc_bregman_sh2_engine.py`)
  - `DecoupledV5AbpgHybridAccelerator`, `AbpgNonMonotoneDampingController`
    (`mod_03_abpg_bregman_v5_hybrid.py`)
  - `eval_asym_op_polarization`, `prune_come_state`, `make_scaled_come_cfg`,
    `_batch_step_come_oom_safe` (`mod_a1_06_come_solver_and_ab.py`)

Pipeline:
  1. Load 28,486 SH1 splats from `polished_denoised.ply` -> normalized `params[N,13]`
     (Rodrigues rotvec) + zero-padded SH2 `sh_rest[N,8,3]` + `gamma[N]=0`.
  2. Load 18 train views (12 whole 512x512 + 6 closeups 768x768) and 2 eval-only
     holdout views (`close_03`, `close_07`, `is_holdout=true`, NEVER trained).
  3. Build uniform-res `gpu_views` dicts: 512x512 (18 train), 768x768 (18 train),
     and 768x768 (2 holdout, eval only) with proportionally scaled `K=[fx,fy,cx,cy]`.
  4. Verify camera-splat projection alignment on view 0 (assert foreground alpha IoU > 0.70
     and exact `w2c_colmap_R` / `C = -R.T @ t` consistency).
  5. Evaluate BEFORE metrics on 18 train & 2 holdout views.
  6. Run 2-phase CTF CoMe-Lite (Phase A 512px 18 updates + Phase B 768px 14 updates)
     with active `gamma` learning (`lr_gamma=2.0e-2`), asymmetric opacity polarization
     (`lam_asym_op=0.05`), ultra-faint floater pruning (`op < 0.025`, `min_keep=12000`),
     monotone/rollback guards, and VRAM cleanup (<4.5 GB VRAM).
  7. Evaluate AFTER metrics and export `s3_01_come_splats.npz`, `s3_01_come_splats.ply`,
     and `s3_01_come_summary.json` under `stage3_come_mt_dca/`.
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import gc
import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Default Paths & Constants
# ---------------------------------------------------------------------------
TREE_ROOT = Path(r"c:/doan/colmap_sift/stage1_ryzen5_output/simple_japanese_tree_stage12")
DEFAULT_PLY = TREE_ROOT / "refine_closeups" / "polished_denoised.ply"
DEFAULT_TRAIN_META = TREE_ROOT / "refine_closeups" / "clean_colmap_scene" / "cameras_meta.json"
DEFAULT_HOLDOUT_META = TREE_ROOT / "refine_closeups" / "closeups" / "cameras_meta.json"
DEFAULT_OUT_DIR = TREE_ROOT / "stage3_come_mt_dca"

STAGE3_A1_DIR = Path(
    r"c:/doan/colmap_sift/stage1_ryzen5_output/lowpoly_city_modular_pipeline/stage3_v5_dca_a1"
)
ENGINE_DIR = STAGE3_A1_DIR / "engine"

SH_C0 = 0.28209479177387814
BG_RGB: tuple[float, float, float] = (0.12, 0.12, 0.12)
MAX_VRAM_BUDGET_MB = 4500.0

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


# ---------------------------------------------------------------------------
# Dynamic Reuse of Stage 3 Engine & Solver Helpers
# ---------------------------------------------------------------------------
def _load_module_from_path(mod_key: str, file_path: Path) -> Any:
    if not file_path.is_file():
        raise FileNotFoundError(f"Missing required module: {file_path}")
    if mod_key in sys.modules:
        return sys.modules[mod_key]
    spec = importlib.util.spec_from_file_location(mod_key, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to construct module spec for {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_key] = mod
    spec.loader.exec_module(mod)
    return mod


def load_reused_modules() -> dict[str, Any]:
    """Load the shared NVRTC CoMe engine, V5+ABPG hybrid accelerator, and solver helpers."""
    for p in (str(STAGE3_A1_DIR), str(ENGINE_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    v3_mod = _load_module_from_path(
        "_stage3_a1_engine_mod_02_nvrtc_bregman_sh2_engine",
        ENGINE_DIR / "mod_02_nvrtc_bregman_sh2_engine.py",
    )
    come_mod = _load_module_from_path(
        "_stage3_a1_engine_mod_02_nvrtc_come_engine",
        ENGINE_DIR / "mod_02_nvrtc_come_engine.py",
    )
    hybrid_mod = _load_module_from_path(
        "_stage3_a1_engine_mod_03_abpg_bregman_v5_hybrid",
        ENGINE_DIR / "mod_03_abpg_bregman_v5_hybrid.py",
    )
    come_solver_mod = _load_module_from_path(
        "_stage3_a1_mod_a1_06_come_solver_and_ab",
        STAGE3_A1_DIR / "mod_a1_06_come_solver_and_ab.py",
    )
    return {
        "v3": v3_mod,
        "come": come_mod,
        "hybrid": hybrid_mod,
        "solver": come_solver_mod,
    }


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert tensors, numpy scalars/arrays, Paths, and non-finite floats."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        return _sanitize_json(obj.detach().cpu().numpy())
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


@torch.no_grad()
def _compute_diag13_from_bpair(
    B_pair: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    n_splats: int,
) -> torch.Tensor:
    """Extract per-splat clamped 13D curvature diagonals from packed `B_pair [M, 26, 26]`."""
    diag_pair = torch.clamp(torch.diagonal(B_pair, dim1=1, dim2=2), min=1e-8)
    diag13 = torch.empty((n_splats, 13), dtype=torch.float32, device=B_pair.device)
    diag13[pair_i.long()] = diag_pair[:, 0:13]
    valid_j = pair_j >= 0
    if torch.any(valid_j):
        diag13[pair_j[valid_j].long()] = diag_pair[valid_j, 13:26]
    return diag13


# ---------------------------------------------------------------------------
# Camera Metadata, Scene Normalization & Uniform-Res GPU View Packing
# ---------------------------------------------------------------------------
def load_camera_frames(meta_path: Path, *, holdout_only: bool = False) -> list[dict[str, Any]]:
    """
    Parse `cameras_meta.json`, validate COLMAP extrinsics (`w2c_colmap_R`, `w2c_colmap_t`,
    `C = -R.T @ t`), and enforce strict train/holdout isolation.
    """
    meta_p = Path(meta_path)
    if not meta_p.is_file():
        raise FileNotFoundError(f"Missing camera metadata JSON: {meta_p}")

    payload = json.loads(meta_p.read_text(encoding="utf-8"))
    raw_frames = payload.get("frames", [])
    if not raw_frames:
        raise ValueError(f"No frames found in {meta_p}")

    base_dir = meta_p.parent
    records: list[dict[str, Any]] = []
    for fr in raw_frames:
        is_ho = bool(fr.get("is_holdout", False))
        if holdout_only:
            if not is_ho:
                continue
        else:
            if is_ho:
                raise ValueError(
                    f"Holdout frame leaked into training metadata {meta_p}: {fr.get('file_path')}"
                )

        R = np.asarray(fr["w2c_colmap_R"], dtype=np.float64)
        t = np.asarray(fr["w2c_colmap_t"], dtype=np.float64).reshape(3)
        if R.shape != (3, 3):
            raise ValueError(f"Invalid w2c_colmap_R shape {R.shape} for {fr.get('file_path')}")

        C = -(R.T @ t)
        rc_t_err = float(np.max(np.abs(R @ C + t)))
        orth_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
        det_r = float(np.linalg.det(R))
        if rc_t_err > 1e-6 or orth_err > 1e-5 or abs(det_r - 1.0) > 1e-4:
            raise AssertionError(
                f"Invalid COLMAP extrinsics for {fr.get('file_path')}: "
                f"max|R@C+t|={rc_t_err:.2e}, orth_err={orth_err:.2e}, det(R)={det_r:.6f}"
            )

        eye_err = 0.0
        if "eye" in fr and fr["eye"] is not None:
            eye = np.asarray(fr["eye"], dtype=np.float64).reshape(3)
            eye_err = float(np.max(np.abs(C - eye)))
            if eye_err > 1e-5:
                raise AssertionError(
                    f"Camera center C=-R.T@t disagrees with eye for {fr.get('file_path')}: "
                    f"max_diff={eye_err:.2e}"
                )

        img_path = base_dir / fr["file_path"]
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing view image: {img_path}")

        fname = Path(fr["file_path"]).name
        group = "closeup" if fname.lower().startswith("close_") else "whole"
        records.append(
            {
                "name": fname,
                "file_path": str(fr["file_path"]),
                "img_path": img_path,
                "group": group,
                "is_holdout": is_ho,
                "width": int(fr["width"]),
                "height": int(fr["height"]),
                "fl_x": float(fr["fl_x"]),
                "fl_y": float(fr["fl_y"]),
                "cx": float(fr["cx"]),
                "cy": float(fr["cy"]),
                "R": R,
                "t": t,
                "C": C,
                "rc_t_err": rc_t_err,
                "orth_err": orth_err,
                "eye_err": eye_err,
            }
        )

    if not records:
        raise ValueError(f"No frames matched (holdout_only={holdout_only}) in {meta_p}")
    return records


def compute_scene_normalization(train_frames: list[dict[str, Any]]) -> tuple[np.ndarray, float]:
    """Compute world-space `scene_center [3]` and `scene_extent` from training camera centers."""
    C_all = np.stack([f["C"] for f in train_frames], axis=0)
    scene_center = np.mean(C_all, axis=0).astype(np.float32)
    sc64 = scene_center.astype(np.float64)
    scene_extent = max(float(np.max(np.linalg.norm(C_all - sc64[None, :], axis=1))), 1e-6)
    return scene_center, scene_extent


def _resize_straight_rgba(
    rgb_u8: np.ndarray,
    alpha_u8: np.ndarray,
    target_w: int,
    target_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Premultiply, resize (INTER_AREA down / INTER_CUBIC up), and unpremultiply to straight uint8."""
    src_h, src_w = alpha_u8.shape
    if src_w == target_w and src_h == target_h:
        return rgb_u8, alpha_u8

    interp = cv2.INTER_AREA if (target_w <= src_w and target_h <= src_h) else cv2.INTER_CUBIC
    a_f = alpha_u8.astype(np.float32) * (1.0 / 255.0)
    premult_f = rgb_u8.astype(np.float32) * a_f[:, :, None]
    premult_res = cv2.resize(premult_f, (target_w, target_h), interpolation=interp)
    a_res = np.clip(cv2.resize(a_f, (target_w, target_h), interpolation=interp), 0.0, 1.0)
    rgb_res = np.zeros_like(premult_res)
    fg = a_res > 1e-4
    rgb_res[fg] = premult_res[fg] / a_res[fg, None]
    rgb_out = np.clip(np.rint(rgb_res), 0.0, 255.0).astype(np.uint8)
    alpha_out = np.clip(np.rint(a_res * 255.0), 0.0, 255.0).astype(np.uint8)
    return rgb_out, alpha_out


def _tile_roi_from_alpha(
    alpha_u8: np.ndarray, width: int, height: int, pad_tiles: int = 2
) -> tuple[int, int, int, int]:
    """Compute uncropped 16x16 foreground tile ROI `[tx0, ty0, tx1, ty1]`."""
    n_tx = width // 16
    n_ty = height // 16
    ys, xs = np.nonzero(alpha_u8 > 2)
    if len(xs) == 0:
        return (0, 0, n_tx, n_ty)
    tx0 = max(0, (int(xs.min()) // 16) - pad_tiles)
    ty0 = max(0, (int(ys.min()) // 16) - pad_tiles)
    tx1 = min(n_tx, (int(xs.max()) // 16) + 1 + pad_tiles)
    ty1 = min(n_ty, (int(ys.max()) // 16) + 1 + pad_tiles)
    if tx1 <= tx0 or ty1 <= ty0:
        return (0, 0, n_tx, n_ty)
    return (tx0, ty0, tx1, ty1)


def build_uniform_gpu_views(
    frames: list[dict[str, Any]],
    res: int,
    scene_center: np.ndarray,
    scene_extent: float,
    device: torch.device | str = "cuda",
    pad_tiles: int = 2,
) -> dict[str, Any]:
    """
    Pack heterogeneous-resolution RGBA views into a uniform `res x res` GPU view dict
    compatible with `FastGpuQP2ComeSh2Engine`, scaling `K=[fx,fy,cx,cy]` proportionally.
    """
    res_i = int(res)
    if res_i <= 0 or res_i % 16 != 0:
        raise ValueError(f"Uniform resolution must be a positive multiple of 16, got {res}")

    dev = torch.device(device)
    n_views = len(frames)
    sc64 = np.asarray(scene_center, dtype=np.float64).reshape(3)
    ext = float(scene_extent)

    R_np = np.empty((n_views, 9), dtype=np.float32)
    C_np = np.empty((n_views, 3), dtype=np.float32)
    K_np = np.empty((n_views, 4), dtype=np.float32)
    rois_np = np.empty((n_views, 4), dtype=np.int32)

    gt_rgb_u8 = torch.empty((n_views, res_i, res_i, 3), dtype=torch.uint8, device=dev)
    gt_alpha_u8 = torch.empty((n_views, res_i, res_i), dtype=torch.uint8, device=dev)

    for v, fr in enumerate(frames):
        bgra = cv2.imread(str(fr["img_path"]), cv2.IMREAD_UNCHANGED)
        if bgra is None:
            raise FileNotFoundError(f"Failed to read image: {fr['img_path']}")
        if bgra.ndim != 3 or bgra.shape != (fr["height"], fr["width"], 4):
            raise ValueError(
                f"Expected ({fr['height']}, {fr['width']}, 4) RGBA PNG at {fr['img_path']}, got {bgra.shape}"
            )

        rgb_u8 = np.ascontiguousarray(cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2RGB))
        alpha_u8 = np.ascontiguousarray(bgra[:, :, 3])
        del bgra

        rgb_res, alpha_res = _resize_straight_rgba(rgb_u8, alpha_u8, res_i, res_i)
        del rgb_u8, alpha_u8

        sx = float(res_i) / float(fr["width"])
        sy = float(res_i) / float(fr["height"])
        R_np[v] = fr["R"].reshape(9).astype(np.float32)
        C_np[v] = ((fr["C"] - sc64) / ext).astype(np.float32)
        K_np[v] = np.array(
            [fr["fl_x"] * sx, fr["fl_y"] * sy, fr["cx"] * sx, fr["cy"] * sy],
            dtype=np.float32,
        )
        rois_np[v] = _tile_roi_from_alpha(alpha_res, res_i, res_i, pad_tiles=pad_tiles)

        gt_rgb_u8[v].copy_(torch.from_numpy(np.ascontiguousarray(rgb_res)).to(device=dev, dtype=torch.uint8))
        gt_alpha_u8[v].copy_(torch.from_numpy(np.ascontiguousarray(alpha_res)).to(device=dev, dtype=torch.uint8))
        del rgb_res, alpha_res

    total_tiles = float(max(1, (res_i // 16) * (res_i // 16)))
    roi_areas = (rois_np[:, 2] - rois_np[:, 0]).astype(np.float64) * (
        rois_np[:, 3] - rois_np[:, 1]
    ).astype(np.float64)

    return {
        "W": res_i,
        "H": res_i,
        "full_W": res_i,
        "full_H": res_i,
        "area_scale": 1.0,
        "area_scale_base": 1.0,
        "R": torch.from_numpy(np.ascontiguousarray(R_np)).to(device=dev, dtype=torch.float32),
        "C": torch.from_numpy(np.ascontiguousarray(C_np)).to(device=dev, dtype=torch.float32),
        "K": torch.from_numpy(np.ascontiguousarray(K_np)).to(device=dev, dtype=torch.float32),
        "rois": torch.from_numpy(np.ascontiguousarray(rois_np)).to(device=dev, dtype=torch.int32),
        "mean_roi_frac": float(np.mean(roi_areas / total_tiles)),
        "gt_rgb_u8": gt_rgb_u8,
        "gt_alpha_u8": gt_alpha_u8,
        "names": [fr["name"] for fr in frames],
        "groups": [fr["group"] for fr in frames],
        "max_rc_t_err": float(max(fr["rc_t_err"] for fr in frames)),
        "max_orth_err": float(max(fr["orth_err"] for fr in frames)),
        "max_eye_err": float(max(fr["eye_err"] for fr in frames)),
    }


# ---------------------------------------------------------------------------
# PLY Loading & Output Contract Export
# ---------------------------------------------------------------------------
def load_ply_to_norm_tensors(
    ply_path: Path,
    scene_center: np.ndarray,
    scene_extent: float,
    device: torch.device | str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Read binary little-endian 3DGS PLY (SH1 or SH2, wxyz quats, log scales, logit opacity)
    into normalized `(params [N, 13], sh_rest [N, 8, 3])` matching the NVRTC engine contract.
    """
    ply_p = Path(ply_path)
    if not ply_p.is_file():
        raise FileNotFoundError(f"Missing input PLY: {ply_p}")

    with ply_p.open("rb") as f:
        props: list[str] = []
        dtypes: list[tuple[str, str]] = []
        n_verts = 0
        fmt = "binary_little_endian"
        in_vertex = False
        while True:
            raw = f.readline()
            if not raw:
                raise EOFError(f"Unexpected EOF in PLY header: {ply_p}")
            ln = raw.decode("ascii", errors="replace").strip()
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
                    dt_str = _PLY_DTYPE_MAP.get(ptype)
                    if dt_str is None:
                        raise ValueError(f"Unsupported PLY property type '{ptype}' in {ply_p}")
                    props.append(pname)
                    dtypes.append((pname, dt_str))
            elif ln == "end_header":
                break
        if fmt != "binary_little_endian":
            raise ValueError(f"Expected binary_little_endian PLY, got '{fmt}': {ply_p}")
        arr = np.fromfile(f, dtype=np.dtype(dtypes), count=n_verts).copy()

    n = int(len(arr))
    sc = np.asarray(scene_center, dtype=np.float32).reshape(1, 3)
    ext = float(scene_extent)
    dev = torch.device(device)

    p_np = np.zeros((n, 13), dtype=np.float32)
    sh_np = np.zeros((n, 8, 3), dtype=np.float32)
    if n == 0:
        return torch.from_numpy(p_np).to(dev), torch.from_numpy(sh_np).to(dev)

    p_np[:, 0:3] = (np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32) - sc) / ext
    p_np[:, 3:6] = (
        np.column_stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]]).astype(np.float32)
        - math.log(ext)
    )

    # Convert wxyz quaternion -> canonical hemisphere (w >= 0) -> Rodrigues axis-angle [N, 3]
    q = np.column_stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]]).astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    q *= np.where(q[:, 0:1] < 0.0, -1.0, 1.0)
    sin_half = np.linalg.norm(q[:, 1:4], axis=1, keepdims=True)
    ang = 2.0 * np.arctan2(sin_half, np.clip(q[:, 0:1], -1.0, 1.0))
    axis = q[:, 1:4] / np.maximum(sin_half, 1e-12)
    p_np[:, 6:9] = np.where(sin_half > 1e-8, axis * ang, 2.0 * q[:, 1:4]).astype(np.float32)

    p_np[:, 9] = np.clip(arr["opacity"].astype(np.float32), -11.0, 11.0)
    f_dc_np = np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).astype(np.float32)
    p_np[:, 10:13] = np.clip(0.5 + SH_C0 * f_dc_np, -2.5, 3.5)

    # Channel-major f_rest -> sh_rest[N, 8, 3], zero-padding SH2 bands (k=3..7) when SH1 input
    n_rest = sum(1 for pr in props if pr.startswith("f_rest_"))
    if n_rest >= 3:
        n_coeffs = n_rest // 3
        k_max = min(8, n_coeffs)
        for ch in range(3):
            for k in range(k_max):
                sh_np[:, k, ch] = arr[f"f_rest_{ch * n_coeffs + k}"].astype(np.float32)

    return torch.from_numpy(p_np).to(dev), torch.from_numpy(sh_np).to(dev)


def export_come_lite_npz(
    params: torch.Tensor,
    gamma: torch.Tensor,
    scene_center: np.ndarray,
    scene_extent: float,
    npz_path: Path,
    v3_mod: Any,
) -> Path:
    """
    Export Stage 3.0 output contract `.npz` with exact required keys & dtypes:
      `xyz`, `scales`, `quats_wxyz`, `opacity_logit`, `opac`, `normals`,
      `rgb_sh0`, `gamma`, `conf_tilde`, `scene_center`, `scene_extent`.
    """
    p = params.detach().cpu().numpy().astype(np.float32)
    n = int(p.shape[0])
    sc = np.asarray(scene_center, dtype=np.float32).reshape(3)
    ext = float(scene_extent)

    xyz = (p[:, 0:3] * ext + sc[None, :]).astype(np.float32)
    scales = (np.exp(np.clip(p[:, 3:6], -20.0, 20.0)) * ext).astype(np.float32)
    R_world = v3_mod._rodrigues_batch_np(p[:, 6:9])
    quats_wxyz = v3_mod._rotmat_to_quat_wxyz_np(R_world).astype(np.float32)
    quats_wxyz *= np.where(quats_wxyz[:, 0:1] < 0.0, -1.0, 1.0).astype(np.float32)

    opacity_logit = p[:, 9].astype(np.float32)
    opac = (1.0 / (1.0 + np.exp(-np.clip(opacity_logit.astype(np.float64), -60.0, 60.0)))).astype(
        np.float32
    )
    rgb_sh0 = np.clip(p[:, 10:13], 0.0, 1.0).astype(np.float32)

    if n > 0:
        min_ax = np.argmin(scales, axis=1)
        normals = R_world[np.arange(n), :, min_ax].astype(np.float32)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    else:
        normals = np.zeros((0, 3), dtype=np.float32)

    g_np = gamma.detach().cpu().numpy().astype(np.float32).reshape(n)
    conf_tilde = np.exp(np.clip(g_np, -2.5, 2.5)).astype(np.float32)

    out_p = Path(npz_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(out_p),
        xyz=xyz,
        scales=scales,
        quats_wxyz=quats_wxyz,
        opacity_logit=opacity_logit,
        opac=opac,
        normals=normals,
        rgb_sh0=rgb_sh0,
        gamma=g_np,
        conf_tilde=conf_tilde,
        scene_center=sc.astype(np.float32),
        scene_extent=np.float32(ext),
    )
    return out_p


# ---------------------------------------------------------------------------
# Alignment Check & Evaluation Helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def verify_camera_splat_alignment(
    eng: Any,
    params: torch.Tensor,
    sh_rest: torch.Tensor,
    vres_512: dict[str, Any],
    bg_rgb: tuple[float, float, float] = BG_RGB,
    min_alpha_iou: float = 0.70,
) -> dict[str, Any]:
    """
    Render view 0 before training and verify exact camera-splat projection alignment
    (`foreground alpha IoU > 0.70` and exact `w2c_colmap_R` / `C = -R.T @ t` residuals).
    """
    dev = eng.device
    W, H = int(vres_512["W"]), int(vres_512["H"])
    N = int(params.shape[0])
    sh_flat = sh_rest.reshape(N, 24).contiguous() if (sh_rest is not None and sh_rest.numel() > 0) else None

    R0 = vres_512["R"][0:1].to(dev, dtype=torch.float32).contiguous()
    C0 = vres_512["C"][0:1].to(dev, dtype=torch.float32).contiguous()
    K0 = vres_512["K"][0:1].to(dev, dtype=torch.float32).contiguous()

    out_img, out_T = eng.render_views(
        params, sh_flat, R0, C0, K0, W=W, H=H, bg_rgb=bg_rgb, use_sh=(sh_flat is not None)
    )
    gt_pre, gt_a = eng.slice_gt_pair(vres_512, [0], 0, H, 0, W)
    bg_t = torch.tensor(bg_rgb, dtype=torch.float32, device=dev).view(1, 1, 1, 3)
    gt_comp = torch.clamp(gt_pre.float() + (1.0 - gt_a.float()).unsqueeze(-1) * bg_t, 0.0, 1.0)
    pred_comp = torch.clamp(out_img, 0.0, 1.0)
    pred_a = torch.clamp(1.0 - out_T[0], 0.0, 1.0)
    gt_a0 = gt_a[0].float()

    fg_g = gt_a0 >= 0.5
    fg_p = pred_a >= 0.5
    inter = float((fg_g & fg_p).sum().item())
    union = float((fg_g | fg_p).sum().item())
    alpha_iou = 1.0 if union == 0.0 else (inter / union)

    mse = float(torch.mean((pred_comp[0] - gt_comp[0]) ** 2).item())
    psnr_db = -10.0 * math.log10(max(mse, 1e-10))

    del out_img, out_T, gt_pre, gt_a, gt_comp, pred_comp, pred_a, R0, C0, K0
    torch.cuda.empty_cache()

    if alpha_iou <= float(min_alpha_iou):
        raise AssertionError(
            f"Camera-splat projection alignment check FAILED on view 0 ({vres_512['names'][0]}): "
            f"alpha_iou={alpha_iou:.4f} <= {min_alpha_iou:.2f} (psnr={psnr_db:.2f} dB). "
            "Check w2c_colmap_R / C=-R.T@t / PLY world axis conventions."
        )

    result = {
        "view_index": 0,
        "view_name": vres_512["names"][0],
        "res": W,
        "alpha_iou": round(alpha_iou, 5),
        "psnr_db": round(psnr_db, 3),
        "gt_fg_pixels": int(fg_g.sum().item()),
        "pred_fg_pixels": int(fg_p.sum().item()),
        "max_rc_t_err": float(vres_512["max_rc_t_err"]),
        "max_orth_err": float(vres_512["max_orth_err"]),
        "max_eye_err": float(vres_512["max_eye_err"]),
        "passed": True,
    }
    print(
        f"[Alignment Check PASS] view0={result['view_name']} ({W}px) | "
        f"alpha_iou={result['alpha_iou']:.4f} (> {min_alpha_iou:.2f}) | "
        f"psnr={result['psnr_db']:.2f} dB | max|R@C+t|={result['max_rc_t_err']:.2e}",
        flush=True,
    )
    return result


@torch.no_grad()
def compute_splat_stats(params: torch.Tensor, gamma: torch.Tensor) -> dict[str, Any]:
    """Compute opacity distribution and gamma / conf_tilde quantiles."""
    n = int(params.shape[0])
    if n == 0:
        return {
            "n_splats": 0,
            "active_op015": 0,
            "op_med": 0.0,
            "op_med_active": 0.0,
            "op_p25": 0.0,
            "op_p75": 0.0,
            "frac_op_ge_08": 0.0,
            "frac_op_lt_0025": 0.0,
            "gamma_p10": 0.0,
            "gamma_p50": 0.0,
            "gamma_p90": 0.0,
            "gamma_std": 0.0,
            "conf_tilde_p10": 1.0,
            "conf_tilde_p50": 1.0,
            "conf_tilde_p90": 1.0,
        }

    op = torch.sigmoid(params[:, 9]).detach().cpu().numpy().astype(np.float64)
    active = op >= 0.015
    op_act = op[active] if np.any(active) else op
    op_p25, op_med, op_p75 = np.percentile(op, [25.0, 50.0, 75.0])
    op_med_act = float(np.median(op_act))

    g = gamma.detach().cpu().numpy().astype(np.float64)
    gt = np.exp(np.clip(g, -2.5, 2.5))
    g10, g50, g90 = np.percentile(g, [10.0, 50.0, 90.0])
    ct10, ct50, ct90 = np.percentile(gt, [10.0, 50.0, 90.0])

    return {
        "n_splats": n,
        "active_op015": int(np.sum(active)),
        "op_med": round(float(op_med), 5),
        "op_med_active": round(op_med_act, 5),
        "op_p25": round(float(op_p25), 5),
        "op_p75": round(float(op_p75), 5),
        "frac_op_ge_08": round(float(np.mean(op >= 0.8)), 5),
        "frac_op_lt_0025": round(float(np.mean(op < 0.025)), 5),
        "gamma_p10": round(float(g10), 5),
        "gamma_p50": round(float(g50), 5),
        "gamma_p90": round(float(g90), 5),
        "gamma_std": round(float(np.std(g)), 5),
        "conf_tilde_p10": round(float(ct10), 5),
        "conf_tilde_p50": round(float(ct50), 5),
        "conf_tilde_p90": round(float(ct90), 5),
    }


@torch.no_grad()
def evaluate_views_come(
    eng: Any,
    params: torch.Tensor,
    sh_rest: torch.Tensor,
    gamma: torch.Tensor,
    vres: dict[str, Any],
    come_cfg: Any,
    v3_mod: Any,
    solver_mod: Any,
    *,
    bg_rgb: tuple[float, float, float] = BG_RGB,
    alpha_weight: float = 0.35,
    micro_size: int = 4,
) -> dict[str, Any]:
    """
    Evaluate full-frame PSNR, 11x11 Gaussian SSIM, foreground Alpha-IoU, and CoMe
    loss breakdown (`L_normal_var`, `L_color_var`, `L_dist`, `L_dn`, etc.) on a view set.
    """
    dev = eng.device
    W, H = int(vres["W"]), int(vres["H"])
    names = list(vres["names"])
    groups = list(vres["groups"])
    n_views = len(names)
    N = int(params.shape[0])

    kh, kv = v3_mod.make_separable_ssim_kernels(dev)
    bg_t = torch.tensor(bg_rgb, dtype=torch.float32, device=dev).view(1, 1, 1, 3)
    sh_flat = sh_rest.reshape(N, 24).contiguous() if (sh_rest is not None and sh_rest.numel() > 0) else None
    R_gpu = vres["R"].to(dev, dtype=torch.float32)
    C_gpu = vres["C"].to(dev, dtype=torch.float32)
    K_gpu = vres["K"].to(dev, dtype=torch.float32)

    psnrs: list[float] = []
    ssims: list[float] = []
    aious: list[float] = []
    per_view: list[dict[str, Any]] = []

    mb = max(1, int(micro_size))
    for start in range(0, n_views, mb):
        sub_ids = list(range(start, min(start + mb, n_views)))
        gt_pre, gt_a = eng.slice_gt_pair(vres, sub_ids, 0, H, 0, W)
        gt_comp = torch.clamp(gt_pre.float() + (1.0 - gt_a.float()).unsqueeze(-1) * bg_t, 0.0, 1.0)

        out_img, out_T = eng.render_views(
            params,
            sh_flat,
            R_gpu[sub_ids],
            C_gpu[sub_ids],
            K_gpu[sub_ids],
            W=W,
            H=H,
            bg_rgb=bg_rgb,
            use_sh=(sh_flat is not None),
        )
        pred_comp = torch.clamp(out_img, 0.0, 1.0)
        pred_a = torch.clamp(1.0 - out_T, 0.0, 1.0)

        for li, vid in enumerate(sub_ids):
            pc = pred_comp[li]
            pa = pred_a[li]
            gc_i = gt_comp[li]
            ga_i = gt_a[li].float()

            mse = float(torch.mean((pc - gc_i) ** 2).item())
            psnr_i = -10.0 * math.log10(max(mse, 1e-10))

            p_bchw = pc.permute(2, 0, 1).unsqueeze(0).contiguous()
            g_bchw = gc_i.permute(2, 0, 1).unsqueeze(0).contiguous()
            cat_s = torch.cat([p_bchw, g_bchw, p_bchw * p_bchw, g_bchw * g_bchw, p_bchw * g_bchw], dim=0)
            bl_s = v3_mod.sep_gauss_blur(cat_s, kh, kv)
            mu_x, mu_y, mu_xx, mu_yy, mu_xy = bl_s.split(1, dim=0)
            sig_x2 = mu_xx - mu_x * mu_x
            sig_y2 = mu_yy - mu_y * mu_y
            sig_xy = mu_xy - mu_x * mu_y
            num_s = (2.0 * mu_x * mu_y + 1e-4) * (2.0 * sig_xy + 9e-4)
            den_s = torch.clamp((mu_x * mu_x + mu_y * mu_y + 1e-4) * (sig_x2 + sig_y2 + 9e-4), min=1e-12)
            ssim_i = float((num_s / den_s).mean().item())

            fg_g = ga_i >= 0.5
            fg_p = pa >= 0.5
            inter = float((fg_g & fg_p).sum().item())
            union = float((fg_g | fg_p).sum().item())
            aiou_i = 1.0 if union == 0.0 else (inter / union)

            psnrs.append(psnr_i)
            ssims.append(ssim_i)
            aious.append(aiou_i)
            per_view.append(
                {
                    "view_idx": vid,
                    "name": names[vid],
                    "group": groups[vid],
                    "psnr_db": round(psnr_i, 3),
                    "ssim": round(ssim_i, 5),
                    "alpha_iou": round(aiou_i, 5),
                }
            )
        del gt_pre, gt_a, gt_comp, out_img, out_T, pred_comp, pred_a

    # Full-frame CoMe loss breakdown (rois=None for exact unclipped geometry metrics)
    vres_full = dict(vres)
    vres_full["rois"] = None
    come_ret, _ = solver_mod._batch_step_come_oom_safe(
        eng,
        params,
        sh_rest,
        vres_full,
        list(range(n_views)),
        gamma=gamma,
        come_cfg=come_cfg,
        bg_rgb=bg_rgb,
        alpha_weight=alpha_weight,
        use_sh=(sh_flat is not None),
        reg_sh=0.0,
        need_grad=False,
        need_curv=False,
        micro_size=min(mb, n_views),
    )
    bd = {k: float(v) for k, v in come_ret.get("loss_breakdown", {}).items()}

    per_group: dict[str, dict[str, Any]] = {}
    for grp in sorted(set(groups)):
        g_idx = [i for i, g in enumerate(groups) if g == grp]
        per_group[grp] = {
            "n_views": len(g_idx),
            "psnr_db": round(float(np.mean([psnrs[i] for i in g_idx])), 3),
            "ssim": round(float(np.mean([ssims[i] for i in g_idx])), 5),
            "alpha_iou": round(float(np.mean([aious[i] for i in g_idx])), 5),
        }

    del kh, kv
    torch.cuda.empty_cache()

    return {
        "n_views": n_views,
        "eval_res": W,
        "psnr_db": round(float(np.mean(psnrs)), 3),
        "min_psnr_db": round(float(np.min(psnrs)), 3),
        "ssim": round(float(np.mean(ssims)), 5),
        "alpha_iou": round(float(np.mean(aious)), 5),
        "L_normal_var": round(bd.get("nvar", 0.0), 6),
        "L_color_var": round(bd.get("cvar", 0.0), 6),
        "L_dist": round(bd.get("dist", 0.0), 6),
        "L_dn": round(bd.get("dn", 0.0), 6),
        "L_total": round(float(come_ret["loss"]), 6),
        "come_loss_breakdown": bd,
        "per_group": per_group,
        "per_view": per_view,
    }


# ---------------------------------------------------------------------------
# 2-Phase Coarse-to-Fine CoMe-Lite Schedule & Optimization Loop
# ---------------------------------------------------------------------------
def build_tree_come_lite_schedule(
    *,
    phase_a_updates: int = 18,
    phase_b_updates: int = 14,
    lr_gamma: float = 2.0e-2,
    alpha_weight: float = 0.35,
    lam_asym_op: float = 0.05,
    prune_min_op: float = 0.025,
    prune_min_keep: int = 12000,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Build 2-phase CTF CoMe-Lite schedule (512px -> 768px) for Simple Japanese Tree."""
    base_come = {
        "beta_conf": 0.075,
        "lam_cvar": 0.08,
        "lam_nvar": 0.012,
        "lam_dist": 0.020,
        "lam_dn": 0.030,
        "lam_op_ent": 0.006,
        "lam_flat": 0.015,
        "dn_depth_edge_thresh": 0.08,
        "z_near": 0.15,
        "z_far": 4.50,
        "lr_gamma": float(lr_gamma),
    }

    phases = [
        {
            "name": "PhaseA_512",
            "res": 512,
            "max_updates": int(phase_a_updates),
            "group_m": 2,
            "hold": 6,
            "mb_curv": 3,
            "mb_grad": 6,
            "mb_fwd": 9,
            "lam_init": 2.6,
            "lam_min": 1.75,
            "trust_c": [0.00028, 0.011, 0.010, 0.34, 0.035],
            "c_sh": 0.018,
            "rho": 0.25,
            "max_log_scale": -2.60,
            "bg_rgb": BG_RGB,
            "alpha_weight": float(alpha_weight),
            "ramp_start": 0.45,
            "ramp_end": 1.0,
            "come_base": dict(base_come),
            "lam_asym_op": float(lam_asym_op),
            "asym_op_p": 0.11,
            "prune_after": True,
            "prune_min_op": float(prune_min_op),
            "prune_min_keep": int(prune_min_keep),
        },
        {
            "name": "PhaseB_768",
            "res": 768,
            "max_updates": int(phase_b_updates),
            "group_m": 2,
            "hold": 6,
            "mb_curv": 2,
            "mb_grad": 3,
            "mb_fwd": 6,
            "lam_init": 2.2,
            "lam_min": 1.65,
            "trust_c": [0.00024, 0.010, 0.009, 0.30, 0.032],
            "c_sh": 0.016,
            "rho": 0.25,
            "max_log_scale": -2.60,
            "bg_rgb": BG_RGB,
            "alpha_weight": float(alpha_weight),
            "ramp_start": 1.0,
            "ramp_end": 1.0,
            "come_base": dict(base_come),
            "lam_asym_op": float(lam_asym_op),
            "asym_op_p": 0.11,
            "prune_after": True,
            "prune_min_op": float(prune_min_op),
            "prune_min_keep": int(prune_min_keep),
        },
    ]
    return base_come, phases


def _pct_drop(before_val: float, after_val: float) -> float | None:
    if abs(float(before_val)) <= 1e-12:
        return None
    return round((float(before_val) - float(after_val)) / float(before_val) * 100.0, 2)


def run_come_lite(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Stage 3.0 CoMe-Lite consolidation, evaluation, and artifact export."""
    if not torch.cuda.is_available():
        raise RuntimeError("s3_01_come_lite.py requires a CUDA GPU.")

    mods = load_reused_modules()
    v3_mod = mods["v3"]
    come_mod = mods["come"]
    hybrid_mod = mods["hybrid"]
    solver_mod = mods["solver"]

    ComeLossConfig = come_mod.ComeLossConfig
    FastGpuQP2ComeSh2Engine = come_mod.FastGpuQP2ComeSh2Engine
    build_morton_pairs_fast_gpu = v3_mod.build_morton_pairs_fast_gpu
    export_world_ply_sh2 = v3_mod.export_world_ply_sh2
    compute_ply_geometry_stats = v3_mod.compute_ply_geometry_stats
    DecoupledV5AbpgHybridAccelerator = hybrid_mod.DecoupledV5AbpgHybridAccelerator
    AbpgNonMonotoneDampingController = hybrid_mod.AbpgNonMonotoneDampingController
    eval_asym_op_polarization = solver_mod.eval_asym_op_polarization
    make_scaled_come_cfg = solver_mod.make_scaled_come_cfg
    prune_come_state = solver_mod.prune_come_state
    _batch_step_come_oom_safe = solver_mod._batch_step_come_oom_safe

    ply_path = Path(args.ply)
    train_meta_path = Path(args.train_meta)
    holdout_meta_path = Path(args.holdout_meta)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(dev)
    t_total_start = time.perf_counter()

    # 1. Load & validate cameras (strict train/holdout separation)
    train_frames = load_camera_frames(train_meta_path, holdout_only=False)
    holdout_frames = load_camera_frames(holdout_meta_path, holdout_only=True)
    train_names = {fr["name"] for fr in train_frames}
    holdout_names = {fr["name"] for fr in holdout_frames}
    overlap = train_names & holdout_names
    if overlap:
        raise AssertionError(f"Holdout views overlapped with training set: {sorted(overlap)}")

    scene_center, scene_extent = compute_scene_normalization(train_frames)
    n_train = len(train_frames)
    n_holdout = len(holdout_frames)
    print(
        f"[Scene] train={n_train} views, holdout={n_holdout} views ({sorted(holdout_names)}) | "
        f"center={scene_center.round(4).tolist()} extent={scene_extent:.4f}",
        flush=True,
    )

    # 2. Build uniform-res GPU views: 512x512 (train), 768x768 (train), 768x768 (holdout eval-only)
    gpu_views_train_512 = build_uniform_gpu_views(
        train_frames, 512, scene_center, scene_extent, device=dev, pad_tiles=2
    )
    gpu_views_train_768 = build_uniform_gpu_views(
        train_frames, 768, scene_center, scene_extent, device=dev, pad_tiles=2
    )
    gpu_views_holdout_768 = build_uniform_gpu_views(
        holdout_frames, 768, scene_center, scene_extent, device=dev, pad_tiles=2
    )

    # 3. Compile CoMe NVRTC engine and load SH1 PLY -> normalized params[N,13] + zero-padded SH2
    eng = FastGpuQP2ComeSh2Engine()
    params, sh_rest = load_ply_to_norm_tensors(ply_path, scene_center, scene_extent, device=dev)
    n_init = int(params.shape[0])
    gamma = torch.zeros((n_init,), dtype=torch.float32, device=dev)
    m_gamma = torch.zeros_like(gamma)
    v_gamma = torch.zeros_like(gamma)
    gamma_step = 0

    # 4. Pre-training camera-splat projection alignment check on view 0 (assert alpha IoU > 0.70)
    alignment_check = verify_camera_splat_alignment(
        eng, params, sh_rest, gpu_views_train_512, bg_rgb=BG_RGB, min_alpha_iou=0.70
    )

    # 5. Build schedule & evaluate BEFORE metrics (18 train @768px + 2 holdout @768px)
    base_come, phases = build_tree_come_lite_schedule(
        phase_a_updates=args.phase_a_updates,
        phase_b_updates=args.phase_b_updates,
        lr_gamma=args.lr_gamma,
        alpha_weight=args.alpha_weight,
        lam_asym_op=args.lam_asym_op,
        prune_min_op=args.prune_min_op,
        prune_min_keep=args.prune_min_keep,
    )
    full_come_cfg = make_scaled_come_cfg(ComeLossConfig, base_come, 1.0)

    before_splat_stats = compute_splat_stats(params, gamma)
    before_train = evaluate_views_come(
        eng,
        params,
        sh_rest,
        gamma,
        gpu_views_train_768,
        full_come_cfg,
        v3_mod,
        solver_mod,
        bg_rgb=BG_RGB,
        alpha_weight=float(args.alpha_weight),
        micro_size=4,
    )
    before_holdout = evaluate_views_come(
        eng,
        params,
        sh_rest,
        gamma,
        gpu_views_holdout_768,
        full_come_cfg,
        v3_mod,
        solver_mod,
        bg_rgb=BG_RGB,
        alpha_weight=float(args.alpha_weight),
        micro_size=2,
    )
    print(
        f"[BEFORE] N={before_splat_stats['n_splats']:,} | op_med={before_splat_stats['op_med']:.4f} "
        f"(>=0.8: {before_splat_stats['frac_op_ge_08']:.3f}) | "
        f"train@768 PSNR={before_train['psnr_db']:.2f} dB SSIM={before_train['ssim']:.4f} "
        f"IoU={before_train['alpha_iou']:.4f} | "
        f"holdout@768 PSNR={before_holdout['psnr_db']:.2f} dB SSIM={before_holdout['ssim']:.4f} "
        f"IoU={before_holdout['alpha_iou']:.4f}",
        flush=True,
    )

    # 6. 2-Phase CTF CoMe-Lite Optimization (NEVER touches gpu_views_holdout_768)
    train_views_by_res = {512: gpu_views_train_512, 768: gpu_views_train_768}
    all_train_ids = list(range(n_train))
    global_step = 0
    max_kkt = 0.0
    nan_inf_count = 0
    history: list[dict[str, Any]] = []
    phase_summaries: list[dict[str, Any]] = []
    prune_stats_list: list[dict[str, Any]] = []

    t_train_start = time.perf_counter()
    for p_idx, ph in enumerate(phases):
        t_ph_start = time.perf_counter()
        res_px = int(ph["res"])
        vres = train_views_by_res[res_px]
        N = int(params.shape[0])

        cur_max_s = float(params[:, 3:6].max().item()) if N > 0 else -4.0
        max_log_scale = max(float(ph["max_log_scale"]), cur_max_s + 0.05)
        params[:, 3:6] = torch.clamp(params[:, 3:6], -13.0, max_log_scale)
        max_sh_init = float(sh_rest.abs().max().item()) if sh_rest.numel() > 0 else 0.0
        bound_sh = max(0.85, max_sh_init + 0.15)

        bound_lo = torch.tensor(
            [-1e30] * 3 + [-13.0] * 3 + [-1e30] * 3 + [-11.0] + [-2.5] * 3,
            dtype=torch.float32,
            device=dev,
        )
        bound_hi = torch.tensor(
            [+1e30] * 3 + [max_log_scale] * 3 + [+1e30] * 3 + [11.0] + [3.5] * 3,
            dtype=torch.float32,
            device=dev,
        )
        cp, cs, cr, co, cl = ph["trust_c"]
        trust_c = torch.tensor(
            [cp] * 3 + [cs] * 3 + [cr] * 3 + [co] + [cl] * 3,
            dtype=torch.float32,
            device=dev,
        )
        c_sh = float(ph["c_sh"])
        rho = float(ph["rho"])
        bg_rgb: tuple[float, float, float] = tuple(ph["bg_rgb"])  # type: ignore[assignment]
        alpha_weight = float(ph["alpha_weight"])

        pair_i, pair_j, partner_of = build_morton_pairs_fast_gpu(params)
        damp = AbpgNonMonotoneDampingController(
            enable_abpg=True, lam_init=float(ph["lam_init"]), lam_min=float(ph["lam_min"])
        )
        extrap = DecoupledV5AbpgHybridAccelerator(
            params,
            sh_rest,
            bound_lo,
            bound_hi,
            bound_sh=bound_sh,
            enable_geom_v5=True,
            enable_sh_abpg=True,
            enable_adaptive_restart=True,
            enable=True,
        )
        y_curr, y_sh = extrap.reset(params, sh_rest, max_log_scale)

        curv_valid = False
        B_pair_cached: torch.Tensor | None = None
        diag13_cached: torch.Tensor | None = None
        curv_sh_cached: torch.Tensor | None = None
        ema_diag13 = torch.full((N, 13), 1e-9, dtype=torch.float32, device=dev)
        ema_curv_sh = torch.full_like(sh_rest, 1e-5)

        group_m = max(1, int(ph["group_m"]))
        hold = max(group_m, int(ph["hold"]))
        max_groups = max(1, int(ph["max_updates"]) // group_m)
        mb_curv = int(ph["mb_curv"])
        mb_grad = int(ph["mb_grad"])
        mb_fwd = int(ph["mb_fwd"])

        phase_updates = 0
        acc_g, rej_g = 0, 0
        last_same_ramp_f_end: float | None = None
        prev_ramp: float | None = None

        print(
            f"[CoMe-Lite {ph['name']}] res={res_px}px N={N:,} groups={max_groups}x{group_m} "
            f"full_batch={n_train} lr_gamma={ph['come_base']['lr_gamma']:.2e}",
            flush=True,
        )

        for grp_idx in range(max_groups):
            k_step0 = grp_idx * group_m
            if max_groups > 1:
                ramp = float(ph["ramp_start"]) + (
                    float(ph["ramp_end"]) - float(ph["ramp_start"])
                ) * (float(grp_idx) / float(max_groups - 1))
            else:
                ramp = float(ph["ramp_end"])

            come_cfg = make_scaled_come_cfg(ComeLossConfig, ph["come_base"], ramp)
            lam_asym_now = float(ph["lam_asym_op"]) * ramp
            p_asym_now = float(ph["asym_op_p"])

            if k_step0 % hold == 0:
                curv_valid = False
                y_curr, y_sh = extrap.on_new_batch(
                    params, sh_rest, trust_c, c_sh, max_log_scale, allow_carry=(grp_idx > 0)
                )

            if prev_ramp is None or abs(prev_ramp - ramp) > 1e-9:
                last_same_ramp_f_end = None
            prev_ramp = ramp

            x_save = params.clone()
            sh_save = sh_rest.clone()
            gamma_save = gamma.clone()
            mg_save = m_gamma.clone()
            vg_save = v_gamma.clone()
            gs_save = gamma_step
            f_save: float | None = last_same_ramp_f_end

            y_diff_exists = (
                float((y_curr - x_save).abs().max().item()) > 1e-7
                or (sh_save.numel() > 0 and float((y_sh - sh_save).abs().max().item()) > 1e-7)
            )
            if f_save is None and y_diff_exists:
                res_save, mb_fwd = _batch_step_come_oom_safe(
                    eng,
                    x_save,
                    sh_save,
                    vres,
                    all_train_ids,
                    gamma=gamma_save,
                    come_cfg=come_cfg,
                    bg_rgb=bg_rgb,
                    alpha_weight=alpha_weight,
                    use_sh=True,
                    reg_sh=0.0,
                    need_grad=False,
                    need_curv=False,
                    micro_size=mb_fwd,
                )
                l_asym_s, _ = eval_asym_op_polarization(x_save, lam_asym_now, p_asym_now, need_grad=False)
                f_save = float(res_save["loss"]) + l_asym_s

            qp_ok = True
            had_restart = False
            x_end = x_save
            sh_end = sh_save

            for sub in range(group_m):
                need_curv = not curv_valid
                y_eval = y_curr
                y_sh_eval = y_sh
                req_mb = mb_curv if need_curv else mb_grad

                res_bw, used_mb = _batch_step_come_oom_safe(
                    eng,
                    y_eval,
                    y_sh_eval,
                    vres,
                    all_train_ids,
                    gamma=gamma,
                    come_cfg=come_cfg,
                    bg_rgb=bg_rgb,
                    alpha_weight=alpha_weight,
                    use_sh=True,
                    reg_sh=0.0,
                    need_grad=True,
                    need_curv=need_curv,
                    pair_i=pair_i,
                    pair_j=pair_j,
                    partner_of=partner_of,
                    rho_cross=rho,
                    micro_size=req_mb,
                )
                if need_curv:
                    mb_curv = used_mb
                else:
                    mb_grad = used_mb

                if not math.isfinite(float(res_bw["loss"])):
                    nan_inf_count += 1
                    qp_ok = False
                    break

                l_asym_y, g_asym_o = eval_asym_op_polarization(
                    y_eval, lam_asym_now, p_asym_now, need_grad=True
                )
                if g_asym_o is not None:
                    res_bw["grad13"][:, 9] += g_asym_o

                if sub == 0 and f_save is None:
                    f_save = float(res_bw["loss"]) + l_asym_y

                if need_curv:
                    B_pair_cached = res_bw["B_pair"]
                    raw_d13 = _compute_diag13_from_bpair(B_pair_cached, pair_i, pair_j, N)
                    ema_diag13 = torch.maximum(0.88 * ema_diag13, raw_d13 + 1e-9)
                    idx_r = torch.arange(13, device=dev)
                    B_pair_cached[:, idx_r, idx_r] = torch.maximum(
                        B_pair_cached[:, idx_r, idx_r], 0.60 * ema_diag13[pair_i.long()]
                    )
                    valid_j = pair_j >= 0
                    if torch.any(valid_j):
                        vj_idx = torch.nonzero(valid_j, as_tuple=False).squeeze(-1)
                        B_pair_cached[vj_idx[:, None], idx_r[None, :] + 13, idx_r[None, :] + 13] = (
                            torch.maximum(
                                B_pair_cached[
                                    vj_idx[:, None], idx_r[None, :] + 13, idx_r[None, :] + 13
                                ],
                                0.60 * ema_diag13[pair_j[vj_idx].long()],
                            )
                        )
                    diag13_cached = _compute_diag13_from_bpair(B_pair_cached, pair_i, pair_j, N)
                    if res_bw["curv_sh"] is not None:
                        ema_curv_sh = torch.maximum(0.88 * ema_curv_sh, res_bw["curv_sh"] + 1e-5)
                        curv_sh_cached = torch.maximum(res_bw["curv_sh"], 0.60 * ema_curv_sh)
                    else:
                        curv_sh_cached = None
                    curv_valid = True

                step13, _, kkt_val, fail_flag = eng.solve_step(
                    B_pair=B_pair_cached,
                    params=y_eval,
                    grad13=res_bw["grad13"],
                    sh_rest=y_sh_eval,
                    grad_sh=res_bw["grad_sh"],
                    curv_sh=curv_sh_cached,
                    pair_i=pair_i,
                    pair_j=pair_j,
                    trust_c13=trust_c,
                    bound_lo13=bound_lo,
                    bound_hi13=bound_hi,
                    lam=float(damp.lam),
                    trust_c_sh=c_sh,
                    bound_sh=bound_sh,
                    use_sh=False,
                    bregman_op=True,
                )
                sh_next, step_sh = extrap.compute_sh_next(
                    y_sh_eval,
                    res_bw["grad_sh"],
                    curv_sh_cached,
                    lam=float(damp.lam),
                    trust_c_sh=c_sh,
                    use_sh=True,
                )

                phase_updates += 1
                global_step += 1
                max_kkt = max(max_kkt, float(kkt_val))
                if int(fail_flag) != 0:
                    qp_ok = False
                    break

                if res_bw.get("grad_gamma") is not None:
                    gamma_step += 1
                    gamma = eng.update_gamma_adam(
                        gamma,
                        res_bw["grad_gamma"],
                        m_gamma,
                        v_gamma,
                        gamma_step,
                        lr=float(come_cfg.lr_gamma),
                    )

                x_next = y_eval + step13
                x_next[:, 3:6] = torch.clamp(x_next[:, 3:6], -13.0, max_log_scale)
                x_next[:, 9] = torch.clamp(x_next[:, 9], -11.0, 11.0)
                x_next[:, 10:13] = torch.clamp(x_next[:, 10:13], -2.5, 3.5)
                sh_next = torch.clamp(sh_next, -bound_sh, bound_sh) if c_sh > 0.0 else y_sh_eval

                if not (
                    bool(torch.isfinite(x_next).all().item())
                    and bool(torch.isfinite(sh_next).all().item())
                    and bool(torch.isfinite(gamma).all().item())
                ):
                    nan_inf_count += 1
                    qp_ok = False
                    break

                y_curr, y_sh = extrap.update_after_qp_step(
                    x_next=x_next,
                    sh_next=sh_next,
                    y_eval=y_eval,
                    y_sh_eval=y_sh_eval,
                    grad_y=res_bw["grad13"],
                    grad_sh=res_bw["grad_sh"],
                    diag_floor13=diag13_cached,
                    curv_sh=curv_sh_cached,
                    lam=float(damp.lam),
                    trust_c13=trust_c,
                    trust_c_sh=c_sh,
                    step13=step13,
                    step_sh=step_sh,
                    same_batch_next=(sub + 1 < group_m),
                    max_log_scale=max_log_scale,
                    use_sh=True,
                )
                had_restart = had_restart or bool(getattr(extrap, "last_restart_triggered", False))
                x_end = x_next
                sh_end = sh_next

            if qp_ok:
                res_end, mb_fwd = _batch_step_come_oom_safe(
                    eng,
                    x_end,
                    sh_end,
                    vres,
                    all_train_ids,
                    gamma=gamma,
                    come_cfg=come_cfg,
                    bg_rgb=bg_rgb,
                    alpha_weight=alpha_weight,
                    use_sh=True,
                    reg_sh=0.0,
                    need_grad=False,
                    need_curv=False,
                    micro_size=mb_fwd,
                )
                l_asym_e, _ = eval_asym_op_polarization(x_end, lam_asym_now, p_asym_now, need_grad=False)
                f_end = float(res_end["loss"]) + l_asym_e
            else:
                f_end = float("inf")

            assert f_save is not None
            accepted = bool(math.isfinite(f_end) and f_end < f_save)
            if accepted:
                params = x_end
                sh_rest = sh_end
                last_same_ramp_f_end = float(f_end)
                acc_g += 1
            else:
                params = x_save
                sh_rest = sh_save
                gamma.copy_(gamma_save)
                m_gamma.copy_(mg_save)
                v_gamma.copy_(vg_save)
                gamma_step = gs_save
                last_same_ramp_f_end = float(f_save)
                curv_valid = False
                rej_g += 1

            damp.on_group_outcome(
                accepted=accepted,
                end_of_hold=((k_step0 + group_m) % hold == 0),
                had_restart=had_restart,
            )
            y_curr, y_sh = extrap.on_group_outcome(accepted, params, sh_rest)

            op_t = torch.sigmoid(params[:, 9])
            op_med_now = float(torch.median(op_t).item())
            frac_08_now = float((op_t >= 0.8).float().mean().item())
            g_q = torch.quantile(gamma, torch.tensor([0.10, 0.50, 0.90], device=dev)).cpu().tolist()
            wall_now = time.perf_counter() - t_total_start
            history.append(
                {
                    "phase": ph["name"],
                    "res": res_px,
                    "group_idx": grp_idx,
                    "phase_updates": phase_updates,
                    "global_step": global_step,
                    "wall_s": round(wall_now, 3),
                    "ramp": round(ramp, 3),
                    "f_save": round(float(f_save), 6),
                    "f_end": round(float(f_end), 6) if math.isfinite(f_end) else None,
                    "accepted": accepted,
                    "lam": round(float(damp.lam), 4),
                    "op_med": round(op_med_now, 4),
                    "frac_op_ge_08": round(frac_08_now, 4),
                    "gamma_p10": round(float(g_q[0]), 4),
                    "gamma_p50": round(float(g_q[1]), 4),
                    "gamma_p90": round(float(g_q[2]), 4),
                    "n_splats": N,
                }
            )
            print(
                f"  [{ph['name']} g={grp_idx + 1:2d}/{max_groups} upd={phase_updates:2d}] "
                f"{'ACC' if accepted else 'REJ'} f:{f_save:.5f}->{f_end:.5f} | "
                f"op_med={op_med_now:.3f} (>=0.8:{frac_08_now:.2f}) | "
                f"gamma=[{g_q[0]:+.2f},{g_q[1]:+.2f},{g_q[2]:+.2f}] | lam={damp.lam:.2f}",
                flush=True,
            )

        # Release phase curvature/pair buffers before pruning & next phase
        del pair_i, pair_j, partner_of, B_pair_cached, diag13_cached, curv_sh_cached
        del ema_diag13, ema_curv_sh, extrap, y_curr, y_sh
        gc.collect()
        torch.cuda.empty_cache()

        if bool(ph.get("prune_after")):
            params, sh_rest, gamma, m_gamma, v_gamma, pr_st = prune_come_state(
                params,
                sh_rest,
                gamma,
                m_gamma,
                v_gamma,
                min_opacity=float(ph["prune_min_op"]),
                min_keep=int(ph["prune_min_keep"]),
            )
            prune_stats_list.append({"phase": ph["name"], **pr_st})
            print(
                f"  [{ph['name']} Prune] {pr_st['before']:,} -> {pr_st['after']:,} "
                f"(pruned={pr_st['pruned']:,}, min_op={ph['prune_min_op']}, min_keep={ph['prune_min_keep']})",
                flush=True,
            )

        phase_summaries.append(
            {
                "phase": ph["name"],
                "res": res_px,
                "updates": phase_updates,
                "acc_groups": acc_g,
                "rej_groups": rej_g,
                "wall_s": round(time.perf_counter() - t_ph_start, 3),
                "n_splats_end": int(params.shape[0]),
            }
        )

        # Free 512px train views once Phase A completes to keep peak VRAM minimal
        if p_idx == 0 and res_px == 512:
            del train_views_by_res[512], gpu_views_train_512
            gc.collect()
            torch.cuda.empty_cache()

    torch.cuda.synchronize()
    train_wall_s = time.perf_counter() - t_train_start

    # 7. Evaluate AFTER metrics on 18 train @768px & 2 holdout @768px
    after_splat_stats = compute_splat_stats(params, gamma)
    after_train = evaluate_views_come(
        eng,
        params,
        sh_rest,
        gamma,
        gpu_views_train_768,
        full_come_cfg,
        v3_mod,
        solver_mod,
        bg_rgb=BG_RGB,
        alpha_weight=float(args.alpha_weight),
        micro_size=4,
    )
    after_holdout = evaluate_views_come(
        eng,
        params,
        sh_rest,
        gamma,
        gpu_views_holdout_768,
        full_come_cfg,
        v3_mod,
        solver_mod,
        bg_rgb=BG_RGB,
        alpha_weight=float(args.alpha_weight),
        micro_size=2,
    )

    # 8. Export required outputs in stage3_come_mt_dca/
    out_npz = out_dir / "s3_01_come_splats.npz"
    out_ply = out_dir / "s3_01_come_splats.ply"
    out_json = out_dir / "s3_01_come_summary.json"

    export_come_lite_npz(params, gamma, scene_center, scene_extent, out_npz, v3_mod)
    export_world_ply_sh2(params, sh_rest, scene_center, scene_extent, out_ply)
    ply_geom_stats = compute_ply_geometry_stats(out_ply)

    torch.cuda.synchronize()
    total_elapsed_s = time.perf_counter() - t_total_start
    peak_vram_mb = round(torch.cuda.max_memory_allocated(dev) / 1e6, 1)

    deltas = {
        "train_delta_psnr_db": round(after_train["psnr_db"] - before_train["psnr_db"], 4),
        "train_delta_ssim": round(after_train["ssim"] - before_train["ssim"], 5),
        "train_delta_alpha_iou": round(after_train["alpha_iou"] - before_train["alpha_iou"], 5),
        "holdout_delta_psnr_db": round(after_holdout["psnr_db"] - before_holdout["psnr_db"], 4),
        "holdout_delta_ssim": round(after_holdout["ssim"] - before_holdout["ssim"], 5),
        "holdout_delta_alpha_iou": round(
            after_holdout["alpha_iou"] - before_holdout["alpha_iou"], 5
        ),
        "delta_op_med": round(after_splat_stats["op_med"] - before_splat_stats["op_med"], 5),
        "delta_frac_op_ge_08": round(
            after_splat_stats["frac_op_ge_08"] - before_splat_stats["frac_op_ge_08"], 5
        ),
        "train_L_normal_var_drop_pct": _pct_drop(
            before_train["L_normal_var"], after_train["L_normal_var"]
        ),
        "train_L_color_var_drop_pct": _pct_drop(
            before_train["L_color_var"], after_train["L_color_var"]
        ),
        "train_L_dist_drop_pct": _pct_drop(before_train["L_dist"], after_train["L_dist"]),
        "holdout_L_normal_var_drop_pct": _pct_drop(
            before_holdout["L_normal_var"], after_holdout["L_normal_var"]
        ),
        "holdout_L_color_var_drop_pct": _pct_drop(
            before_holdout["L_color_var"], after_holdout["L_color_var"]
        ),
        "holdout_L_dist_drop_pct": _pct_drop(before_holdout["L_dist"], after_holdout["L_dist"]),
    }

    summary = {
        "stage": "stage3_0_come_lite",
        "scene": "simple_japanese_tree",
        "inputs": {
            "ply": str(ply_path),
            "train_meta": str(train_meta_path),
            "holdout_meta": str(holdout_meta_path),
            "n_train_views": n_train,
            "n_holdout_views": n_holdout,
            "holdout_names": sorted(holdout_names),
            "scene_center": scene_center.tolist(),
            "scene_extent": float(scene_extent),
        },
        "outputs": {
            "npz": str(out_npz),
            "ply": str(out_ply),
            "summary_json": str(out_json),
        },
        "config": {
            "bg_rgb": list(BG_RGB),
            "alpha_weight": float(args.alpha_weight),
            "lam_asym_op": float(args.lam_asym_op),
            "asym_op_p": 0.11,
            "prune_min_op": float(args.prune_min_op),
            "prune_min_keep": int(args.prune_min_keep),
            "come_base": base_come,
            "phases": [
                {"name": p["name"], "res": p["res"], "max_updates": p["max_updates"], "group_m": p["group_m"]}
                for p in phases
            ],
        },
        "alignment_check": alignment_check,
        "runtime": {
            "elapsed_s": round(total_elapsed_s, 3),
            "train_wall_s": round(train_wall_s, 3),
            "peak_vram_mb": peak_vram_mb,
            "vram_under_budget": bool(peak_vram_mb < MAX_VRAM_BUDGET_MB),
            "max_kkt": float(max_kkt),
            "nan_inf_count": int(nan_inf_count),
            "global_updates": int(global_step),
        },
        "before": {
            "splats": before_splat_stats,
            "train_18": before_train,
            "holdout_2": before_holdout,
        },
        "after": {
            "splats": after_splat_stats,
            "ply_geometry": ply_geom_stats,
            "train_18": after_train,
            "holdout_2": after_holdout,
        },
        "deltas": deltas,
        "phase_summaries": phase_summaries,
        "prune_stats": prune_stats_list,
        "history": history,
    }

    out_json.write_text(
        json.dumps(_sanitize_json(summary), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[AFTER] N={after_splat_stats['n_splats']:,} | op_med={after_splat_stats['op_med']:.4f} "
        f"(>=0.8: {after_splat_stats['frac_op_ge_08']:.3f}) | "
        f"gamma p10/50/90={after_splat_stats['gamma_p10']:+.3f}/{after_splat_stats['gamma_p50']:+.3f}/"
        f"{after_splat_stats['gamma_p90']:+.3f} | "
        f"train@768 PSNR={after_train['psnr_db']:.2f} dB ({deltas['train_delta_psnr_db']:+.2f}) "
        f"SSIM={after_train['ssim']:.4f} IoU={after_train['alpha_iou']:.4f} | "
        f"holdout@768 PSNR={after_holdout['psnr_db']:.2f} dB ({deltas['holdout_delta_psnr_db']:+.2f}) "
        f"SSIM={after_holdout['ssim']:.4f} IoU={after_holdout['alpha_iou']:.4f} | "
        f"elapsed={total_elapsed_s:.2f}s peak_vram={peak_vram_mb:.1f} MB",
        flush=True,
    )

    del gpu_views_train_768, gpu_views_holdout_768, params, sh_rest, gamma, m_gamma, v_gamma
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 3.0 CoMe-Lite surface consolidation for Simple Japanese Tree."
    )
    ap.add_argument("--ply", type=Path, default=DEFAULT_PLY, help="Input SH1 3DGS PLY path.")
    ap.add_argument(
        "--train-meta", type=Path, default=DEFAULT_TRAIN_META, help="18-view train cameras_meta.json."
    )
    ap.add_argument(
        "--holdout-meta",
        type=Path,
        default=DEFAULT_HOLDOUT_META,
        help="Closeup cameras_meta.json containing 2 eval-only holdout views (is_holdout=true).",
    )
    ap.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for Stage 3.0 artifacts."
    )
    ap.add_argument("--phase-a-updates", type=int, default=18, help="Phase A (512px) update count.")
    ap.add_argument("--phase-b-updates", type=int, default=14, help="Phase B (768px) update count.")
    ap.add_argument("--lr-gamma", type=float, default=2.0e-2, help="Adam LR for per-splat gamma.")
    ap.add_argument("--alpha-weight", type=float, default=0.35, help="Alpha-matte loss weight.")
    ap.add_argument(
        "--lam-asym-op", type=float, default=0.05, help="Asymmetric opacity polarization weight."
    )
    ap.add_argument(
        "--prune-min-op", type=float, default=0.025, help="Ultra-faint floater opacity threshold."
    )
    ap.add_argument(
        "--prune-min-keep", type=int, default=12000, help="Minimum splats to retain when pruning."
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_come_lite(args)


if __name__ == "__main__":
    main()
