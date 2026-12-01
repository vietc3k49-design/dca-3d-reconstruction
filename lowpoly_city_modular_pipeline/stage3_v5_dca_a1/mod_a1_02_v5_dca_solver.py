#!/usr/bin/env python3
"""
Stage 3 v5+DCA (A1) Solver for Lowpoly City 50-View Reconstruction.

Implements:
  - Explicit engine loading from `STAGE3_A1_DIR / "engine"` (`mod_02_nvrtc_bregman_sh2_engine.py`
    and `mod_03_abpg_bregman_v5_hybrid.py`) plus lazy runtime imports from sibling
    `mod_a1_01_scene_and_brush800.py`.
  - Standard 32-byte `.splat` exporter `export_splat_32b_from_tensors(params, scene, splat_path)`
    and `.npz` exporter `export_world_npz_sh2(...)`.
  - Phase configuration builder `build_phase_config(...)` for `P1_V5_ABPG_Bregman_Full50_1024`.
  - Full-batch deterministic Stage 2 v3 refinement `run_v5_dca_refinement(...)` with 0-step
    PLY reload parity verification, Gauss-Newton curvature EMA flooring, warp-parallel
    Bregman-KL Box-QP, Paper-V5 13D geometry acceleration + ABPG-g SH2 acceleration +
    Adaptive Restart, EMA convergence stopping with best-checkpoint restoration, and
    `.ply` / `.splat` / `.npz` / `v5_dca_train_log.json` output persistence.
  - Fast CPU-only `--self-test` verification (zero CUDA calls).
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import gc
import importlib
import importlib.util
import inspect
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


STAGE3_A1_DIR = Path(__file__).resolve().parent
ENGINE_DIR = STAGE3_A1_DIR / "engine"
DEFAULT_CU_PATH = ENGINE_DIR / "gpu_qp2_v3_kernels.cu"

if str(STAGE3_A1_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE3_A1_DIR))

SH_C0 = 0.28209479177387814


# ---------------------------------------------------------------------------
# Engine & Sibling Module Loaders
# ---------------------------------------------------------------------------
def _load_engine_module(mod_name: str, file_path: Path) -> Any:
    """Load an engine module explicitly from `STAGE3_A1_DIR / 'engine'`."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Missing engine module: {file_path}")
    full_name = f"_stage3_a1_engine_{mod_name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not build module spec for {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _get_engine_mod02() -> Any:
    return _load_engine_module("mod_02_nvrtc_bregman_sh2_engine", ENGINE_DIR / "mod_02_nvrtc_bregman_sh2_engine.py")


def _get_engine_mod03() -> Any:
    return _load_engine_module("mod_03_abpg_bregman_v5_hybrid", ENGINE_DIR / "mod_03_abpg_bregman_v5_hybrid.py")


def _import_scene_helpers() -> dict[str, Any]:
    """Lazily import scene & Brush-800 seed helpers from `mod_a1_01_scene_and_brush800.py`."""
    mod01 = importlib.import_module("mod_a1_01_scene_and_brush800")
    required = (
        "load_city_stage2_scene",
        "build_city_gpu_views",
        "run_brush_800_seed",
        "load_ply_to_norm_tensors",
        "prune_seed_tensors",
    )
    missing = [name for name in required if not hasattr(mod01, name)]
    if missing:
        raise ImportError(f"mod_a1_01_scene_and_brush800 is missing required symbol(s): {missing}")
    return {name: getattr(mod01, name) for name in required}


def _call_with_supported_kwargs(fn: Any, *pos_args: Any, **candidate_kwargs: Any) -> Any:
    """Invoke `fn(*pos_args, ...)` passing only keyword arguments accepted by `fn`."""
    sig = inspect.signature(fn)
    params = sig.parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_varkw:
        return fn(*pos_args, **candidate_kwargs)
    filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
    return fn(*pos_args, **filtered)


def _call_load_ply_to_norm_tensors(
    fn: Any,
    ply_path: Path,
    scene: dict[str, Any],
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invoke `load_ply_to_norm_tensors` across compatible sibling signatures."""
    sig = inspect.signature(fn)
    param_names = list(sig.parameters.keys())
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    if has_varkw or "scene" in param_names:
        kwargs: dict[str, Any] = {}
        if "torch_mod" in param_names:
            kwargs["torch_mod"] = torch
        if "device" in param_names:
            kwargs["device"] = device
        elif "dev" in param_names:
            kwargs["dev"] = device
        res = fn(ply_path, scene, **kwargs)
    elif len(param_names) == 4 and param_names[2] in ("torch_mod", "torch"):
        res = fn(ply_path, scene, torch, device)
    elif "scene_center" in param_names and "cam_extent" in param_names:
        kwargs = {
            "scene_center": scene["scene_center"],
            "cam_extent": float(scene["cam_extent"]),
        }
        if "device" in param_names:
            kwargs["device"] = device
        elif "dev" in param_names:
            kwargs["dev"] = device
        res = fn(ply_path, **kwargs)
    else:
        res = _call_with_supported_kwargs(fn, ply_path, scene, torch_mod=torch, device=device, dev=device)

    params, sh_rest = res[0], res[1]
    return params.to(device=device, dtype=torch.float32), sh_rest.to(device=device, dtype=torch.float32)


def _call_prune_seed_tensors(
    fn: Any,
    params: torch.Tensor,
    sh_rest: torch.Tensor,
    min_opacity: float = 0.020,
    min_keep: int = 50000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invoke `prune_seed_tensors` across compatible sibling signatures."""
    res = _call_with_supported_kwargs(
        fn,
        params,
        sh_rest,
        min_opacity=float(min_opacity),
        min_op=float(min_opacity),
        min_seed_op=float(min_opacity),
        opacity_thresh=float(min_opacity),
        min_keep=int(min_keep),
        keep_min=int(min_keep),
        min_splats=int(min_keep),
    )
    if isinstance(res, tuple):
        return res[0].contiguous(), res[1].contiguous()
    raise TypeError(f"Expected tuple from prune_seed_tensors, got {type(res)}")


# ---------------------------------------------------------------------------
# Serialization, Math & Export Helpers
# ---------------------------------------------------------------------------
def _sanitize_json(obj: Any) -> Any:
    """Recursively convert tensors, arrays, Paths, and non-finite floats to JSON-safe values."""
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


def _rodrigues_batch_np(w: np.ndarray) -> np.ndarray:
    """Convert axis-angle vectors `[N, 3]` to rotation matrices `[N, 3, 3]` in NumPy."""
    n = len(w)
    if n == 0:
        return np.empty((0, 3, 3), dtype=np.float32)
    w64 = np.asarray(w, dtype=np.float64)
    th2 = np.sum(w64 * w64, axis=1)
    th = np.sqrt(np.maximum(th2, 1e-12))
    small = th2 < 1e-10
    k = w64 / th[:, None]
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    s = np.sin(th)
    c = np.cos(th)
    omc = 1.0 - c

    R = np.empty((n, 3, 3), dtype=np.float32)
    R[:, 0, 0] = c + kx * kx * omc
    R[:, 0, 1] = kx * ky * omc - kz * s
    R[:, 0, 2] = kx * kz * omc + ky * s
    R[:, 1, 0] = ky * kx * omc + kz * s
    R[:, 1, 1] = c + ky * ky * omc
    R[:, 1, 2] = ky * kz * omc - kx * s
    R[:, 2, 0] = kz * kx * omc - ky * s
    R[:, 2, 1] = kz * ky * omc + kx * s
    R[:, 2, 2] = c + kz * kz * omc

    if np.any(small):
        ws = w64[small]
        Rs = np.zeros((len(ws), 3, 3), dtype=np.float32)
        Rs[:, 0, 0] = 1.0
        Rs[:, 1, 1] = 1.0
        Rs[:, 2, 2] = 1.0
        Rs[:, 0, 1] = -ws[:, 2]
        Rs[:, 0, 2] = ws[:, 1]
        Rs[:, 1, 0] = ws[:, 2]
        Rs[:, 1, 2] = -ws[:, 0]
        Rs[:, 2, 0] = -ws[:, 1]
        Rs[:, 2, 1] = ws[:, 0]
        R[small] = Rs
    return R


def _rotmat_to_quat_wxyz_np(R: np.ndarray) -> np.ndarray:
    """Convert `[N, 3, 3]` rotation matrices to normalized `[N, 4]` `wxyz` quaternions."""
    n = len(R)
    q = np.empty((n, 4), dtype=np.float32)
    if n == 0:
        return q
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    m0 = tr > 0.0
    if np.any(m0):
        s = np.sqrt(np.maximum(tr[m0] + 1.0, 1e-12)) * 2.0
        q[m0, 0] = 0.25 * s
        q[m0, 1] = (R[m0, 2, 1] - R[m0, 1, 2]) / s
        q[m0, 2] = (R[m0, 0, 2] - R[m0, 2, 0]) / s
        q[m0, 3] = (R[m0, 1, 0] - R[m0, 0, 1]) / s
    m1 = (~m0) & (R[:, 0, 0] > R[:, 1, 1]) & (R[:, 0, 0] > R[:, 2, 2])
    if np.any(m1):
        s = np.sqrt(np.maximum(1.0 + R[m1, 0, 0] - R[m1, 1, 1] - R[m1, 2, 2], 1e-12)) * 2.0
        q[m1, 0] = (R[m1, 2, 1] - R[m1, 1, 2]) / s
        q[m1, 1] = 0.25 * s
        q[m1, 2] = (R[m1, 0, 1] + R[m1, 1, 0]) / s
        q[m1, 3] = (R[m1, 0, 2] + R[m1, 2, 0]) / s
    m2 = (~m0) & (~m1) & (R[:, 1, 1] > R[:, 2, 2])
    if np.any(m2):
        s = np.sqrt(np.maximum(1.0 + R[m2, 1, 1] - R[m2, 0, 0] - R[m2, 2, 2], 1e-12)) * 2.0
        q[m2, 0] = (R[m2, 0, 2] - R[m2, 2, 0]) / s
        q[m2, 1] = (R[m2, 0, 1] + R[m2, 1, 0]) / s
        q[m2, 2] = 0.25 * s
        q[m2, 3] = (R[m2, 1, 2] + R[m2, 2, 1]) / s
    m3 = (~m0) & (~m1) & (~m2)
    if np.any(m3):
        s = np.sqrt(np.maximum(1.0 + R[m3, 2, 2] - R[m3, 0, 0] - R[m3, 1, 1], 1e-12)) * 2.0
        q[m3, 0] = (R[m3, 1, 0] - R[m3, 0, 1]) / s
        q[m3, 1] = (R[m3, 0, 2] + R[m3, 2, 0]) / s
        q[m3, 2] = (R[m3, 1, 2] + R[m3, 2, 1]) / s
        q[m3, 3] = 0.25 * s
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    return q


def _extract_scene_norm(scene: dict[str, Any]) -> tuple[np.ndarray, float]:
    sc_raw = scene["scene_center"]
    sc = np.asarray(
        sc_raw.detach().cpu().numpy() if isinstance(sc_raw, torch.Tensor) else sc_raw,
        dtype=np.float32,
    ).reshape(1, 3)
    ext = float(scene["cam_extent"])
    return sc, ext


def export_splat_32b_from_tensors(
    params: torch.Tensor,
    scene: dict[str, Any],
    splat_path: Path | str,
) -> Path:
    """
    Export normalized `[N, 13]` Gaussian parameters to standard 32-byte `.splat`
    binary sorted descending by `opacity * scale_volume`.

    Record layout (32 bytes):
      - `pos`: `float32[3]` world coordinates (`params[:,0:3] * cam_extent + scene_center`)
      - `scale`: `float32[3]` world scales (`exp(params[:,3:6]) * cam_extent`)
      - `rgba`: `uint8[4]` clamped linear DC RGB + `sigmoid(params[:,9])` alpha
      - `rot`: `uint8[4]` packed `rot_wxyz` `(q * 128 + 128).clip(0, 255)`
    """
    p = params.detach().cpu().numpy().astype(np.float32)
    n = int(p.shape[0])
    sc, ext = _extract_scene_norm(scene)

    rec_dtype = np.dtype(
        [
            ("pos", "<f4", (3,)),
            ("scale", "<f4", (3,)),
            ("rgba", "u1", (4,)),
            ("rot", "u1", (4,)),
        ]
    )

    out_path = Path(splat_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if n == 0:
        np.empty((0,), dtype=rec_dtype).tofile(str(out_path))
        return out_path

    pos_world = (p[:, 0:3] * ext + sc).astype(np.float32)
    scales = (np.exp(np.clip(p[:, 3:6], -20.0, 20.0)) * ext).astype(np.float32)

    rgb_lin = np.clip(p[:, 10:13], 0.0, 1.0)
    rgb_u8 = np.clip(np.round(rgb_lin * 255.0), 0, 255).astype(np.uint8)

    op_logit = np.clip(p[:, 9].astype(np.float64), -40.0, 40.0)
    opacity = (1.0 / (1.0 + np.exp(-op_logit))).astype(np.float32)
    alpha_u8 = np.clip(np.round(opacity * 255.0), 0, 255).astype(np.uint8)
    rgba_u8 = np.column_stack([rgb_u8, alpha_u8])

    rot_wxyz = _rotmat_to_quat_wxyz_np(_rodrigues_batch_np(p[:, 6:9]))

    importance = opacity.astype(np.float64) * np.prod(scales.astype(np.float64), axis=1)
    order = np.argsort(-importance, kind="mergesort")

    buf = np.empty(n, dtype=rec_dtype)
    buf["pos"] = pos_world[order].astype("<f4")
    buf["scale"] = scales[order].astype("<f4")
    buf["rgba"] = rgba_u8[order]
    buf["rot"] = np.clip(np.round(rot_wxyz[order] * 128.0 + 128.0), 0, 255).astype(np.uint8)

    buf.tofile(str(out_path))
    return out_path


def export_world_npz_sh2(
    params: torch.Tensor,
    sh_rest: torch.Tensor | None,
    scene: dict[str, Any],
    npz_path: Path | str,
) -> Path:
    """
    Save world-space Gaussian parameters + SH2 coefficients to `.npz` with keys:
    `xyz`, `scales`, `quats_wxyz`, `opacity_logit`, `f_dc`, `f_rest`, `scene_center`, `cam_extent`.
    """
    p = params.detach().cpu().numpy().astype(np.float32)
    n = int(p.shape[0])
    sc, ext = _extract_scene_norm(scene)

    xyz = (p[:, 0:3] * ext + sc).astype(np.float32)
    scales = (np.exp(np.clip(p[:, 3:6], -20.0, 20.0)) * ext).astype(np.float32)
    quats_wxyz = _rotmat_to_quat_wxyz_np(_rodrigues_batch_np(p[:, 6:9])).astype(np.float32)
    opacity_logit = p[:, 9].astype(np.float32)
    f_dc = ((p[:, 10:13] - 0.5) / SH_C0).astype(np.float32)

    if sh_rest is not None and sh_rest.numel() > 0:
        sh_n83 = sh_rest.detach().reshape(n, 8, 3).cpu().numpy().astype(np.float32)
        f_rest = np.transpose(sh_n83, (0, 2, 1)).reshape(n, 24).astype(np.float32)
    else:
        f_rest = np.zeros((n, 24), dtype=np.float32)

    out_path = Path(npz_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(out_path),
        xyz=xyz,
        scales=scales,
        quats_wxyz=quats_wxyz,
        opacity_logit=opacity_logit,
        f_dc=f_dc,
        f_rest=f_rest,
        scene_center=sc.reshape(3).astype(np.float32),
        cam_extent=np.asarray(ext, dtype=np.float32),
    )
    return out_path


# ---------------------------------------------------------------------------
# Phase Configuration & Engine Integration Helpers
# ---------------------------------------------------------------------------
def build_phase_config(
    num_views: int = 50,
    train_res: int = 1024,
    max_updates: int = 42,
    eps: float = 1.6e-2,
    lam_min: float = 1.85,
    min_psnr_db: float | None = None,
    min_updates: int = 12,
    mb: int = 2,
    mb_grad: int = 3,
    mb_fwd: int = 5,
) -> dict[str, Any]:
    """Build the Stage 2 v3 refinement configuration for `P1_V5_ABPG_Bregman_Full50_1024`."""
    res_i = int(train_res)
    return {
        "name": "P1_V5_ABPG_Bregman_Full50_1024",
        "train_res": res_i,
        "use_1536": bool(res_i > 1100),
        "bregman_op": True,
        "enable_geom_v5": True,
        "enable_sh_abpg": True,
        "enable_adaptive_restart": True,
        "use_sh": True,
        "batch_size": int(num_views),
        "hold": 6,
        "group_m": 3,
        "monitor_every": 6,
        "min_updates": int(min_updates),
        "max_updates": int(max_updates),
        "eps": float(eps),
        "patience": 1,
        "min_psnr_db": float(min_psnr_db) if min_psnr_db is not None else None,
        "lam_init": 2.25,
        "lam_min": float(lam_min),
        "c": [0.00024, 0.0095, 0.0085, 0.085, 0.030],
        "c_sh": 0.018,
        "rho": 0.25,
        "max_log_scale": -2.60,
        "mb": int(mb),
        "mb_grad": int(mb_grad),
        "mb_fwd": int(mb_fwd),
        "bg_rgb": (0.12, 0.12, 0.12),
        "alpha_weight": 0.25,
    }


def _select_vres_entry(gpu_views: dict[str, Any], train_res: int = 1024) -> tuple[dict[str, Any], int]:
    """Resolve view dict across nested (`{'1024': ...}`) and flat single-resolution dicts."""
    if not isinstance(gpu_views, dict):
        raise TypeError(f"Expected dict for gpu_views, got {type(gpu_views)}")
    candidates = [str(int(train_res)), "1024", "1536", "768"]
    for key in candidates:
        entry = gpu_views.get(key)
        if isinstance(entry, dict):
            w = int(entry.get("W", int(key)))
            return entry, w
    if "R" in gpu_views and ("K" in gpu_views or f"K_{int(train_res)}" in gpu_views or "K_1536" in gpu_views):
        w = int(gpu_views.get("W", train_res))
        return gpu_views, w
    raise KeyError(
        f"Could not find resolution {train_res} or valid view keys in gpu_views ({list(gpu_views.keys())})."
    )


def _resolve_monitor_and_live_ids(scene: dict[str, Any]) -> tuple[list[int], int, int]:
    """Select stratified monitor view indices and front/bottom live preview indices."""
    v_count = len(scene["names"])
    raw_mon = scene.get("monitor_ids")
    if isinstance(raw_mon, (list, tuple)) and len(raw_mon) > 0:
        monitor_ids = [int(i) for i in raw_mon if 0 <= int(i) < v_count]
    else:
        step = max(1, v_count // 8)
        monitor_ids = list(range(0, v_count, step))[:8]
    if not monitor_ids:
        monitor_ids = [0]

    live_ids = scene.get("live_view_ids")
    if isinstance(live_ids, (list, tuple)) and len(live_ids) >= 2:
        front_id, bot_id = int(live_ids[0]), int(live_ids[1])
    else:
        groups = scene.get("groups") or scene.get("tiers") or []
        front_id = next(
            (i for i in monitor_ids if i < len(groups) and str(groups[i]).lower() in ("tier2_mid", "full_mid", "tier_a_mid", "close_face")),
            monitor_ids[0],
        )
        bot_id = next(
            (i for i in monitor_ids if i < len(groups) and str(groups[i]).lower() in ("tier4_bot", "close_table", "full_low", "tier_d_rim")),
            monitor_ids[-1],
        )

    for req_id in (front_id, bot_id):
        if 0 <= req_id < v_count and req_id not in monitor_ids:
            monitor_ids.append(req_id)
    return monitor_ids, int(front_id), int(bot_id)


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


def _extract_accel_metrics(extrap: Any, damp: Any) -> dict[str, Any]:
    """Extract serializable accelerator and damping metrics cleanly."""
    stats: dict[str, Any] = {}
    if hasattr(extrap, "get_state_stats"):
        raw = extrap.get_state_stats()
        if isinstance(raw, dict):
            stats.update(raw)
    if hasattr(damp, "get_stats"):
        raw_d = damp.get_stats()
        if isinstance(raw_d, dict):
            stats.update(raw_d)
    return {
        "lam": round(float(getattr(damp, "lam", stats.get("lam", 2.25))), 5),
        "G_sh": round(float(stats.get("G_sh", getattr(extrap, "G_sh", 1.0))), 5),
        "theta_sh": round(float(stats.get("theta_sh", getattr(extrap, "theta_sh", 0.0))), 5),
        "abpg_sh_restarts": int(stats.get("abpg_sh_restarts", getattr(extrap, "abpg_sh_restarts", 0))),
        "geom_rs_restarts": int(stats.get("geom_rs_restarts", getattr(extrap, "geom_rs_restarts", 0))),
        "abpg_sh_gain_bumps": int(stats.get("abpg_sh_gain_bumps", getattr(extrap, "abpg_sh_gain_bumps", 0))),
        "mom_scale": round(float(stats.get("mom_scale", getattr(extrap, "mom_scale", 1.0))), 5),
        "total_resets": int(stats.get("total_resets", getattr(extrap, "total_resets", 0))),
    }


def _is_cuda_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )


def _batch_step_oom_safe(
    eng: Any,
    params: torch.Tensor,
    sh_rest: torch.Tensor,
    vres: dict[str, Any],
    batch_ids: list[int],
    *,
    bg_rgb: tuple[float, float, float],
    alpha_weight: float,
    use_sh: bool,
    reg_sh: float,
    need_grad: bool,
    need_curv: bool,
    pair_i: torch.Tensor | None = None,
    pair_j: torch.Tensor | None = None,
    partner_of: torch.Tensor | None = None,
    rho_cross: float = 0.0,
    micro_size: int = 2,
) -> tuple[dict[str, Any], int]:
    """Run `eng.batch_step(...)`, stepping `micro_size` down on CUDA OOM."""
    mb = max(1, int(micro_size))
    while True:
        try:
            res = eng.batch_step(
                params,
                sh_rest,
                vres,
                batch_ids,
                bg_rgb=bg_rgb,
                alpha_weight=alpha_weight,
                use_sh=use_sh,
                reg_sh=reg_sh,
                need_grad=need_grad,
                need_curv=need_curv,
                pair_i=pair_i,
                pair_j=pair_j,
                partner_of=partner_of,
                rho_cross=rho_cross,
                micro_size=mb,
            )
            return res, mb
        except Exception as exc:
            if not _is_cuda_oom(exc) or mb <= 1:
                raise
            next_mb = max(1, mb // 2)
            print(
                f"  [CUDA OOM Guard] batch_step OOM at micro_size={mb}; clearing cache and retrying with micro_size={next_mb}.",
                flush=True,
            )
            gc.collect()
            torch.cuda.empty_cache()
            mb = next_mb


def _eval_monitor_oom_safe(
    eng: Any,
    params: torch.Tensor,
    sh_rest: torch.Tensor,
    vres: dict[str, Any],
    monitor_ids: list[int],
    front_id: int,
    bot_id: int,
    train_res: int,
    use_sh: bool,
    bg_rgb: tuple[float, float, float],
    alpha_weight: float,
    micro_size: int = 4,
) -> tuple[float, float]:
    """Evaluate batched monitor loss & PSNR on GPU, stepping `micro_size` down on CUDA OOM."""
    mb = max(1, int(micro_size))
    while True:
        try:
            mon_loss, mon_psnr, _, _, _ = eng.eval_monitor_batch(
                params=params,
                sh_rest=sh_rest,
                gpu_views=vres,
                monitor_ids=monitor_ids,
                front_id=front_id,
                bot_id=bot_id,
                use_1536=train_res,
                use_sh=use_sh,
                bg_rgb=bg_rgb,
                alpha_weight=alpha_weight,
                micro_size=mb,
            )
            return float(mon_loss), float(mon_psnr)
        except Exception as exc:
            if not _is_cuda_oom(exc) or mb <= 1:
                raise
            next_mb = max(1, mb // 2)
            print(
                f"  [CUDA OOM Guard] eval_monitor_batch OOM at micro_size={mb}; retrying with micro_size={next_mb}.",
                flush=True,
            )
            gc.collect()
            torch.cuda.empty_cache()
            mb = next_mb


# ---------------------------------------------------------------------------
# Main Stage 3b V5+ABPG-g+Bregman Refinement Routine
# ---------------------------------------------------------------------------
def run_v5_dca_refinement(
    seed_ply_path: Path,
    scene: dict[str, Any],
    brush_wall_s: float,
    work_dir: Path = STAGE3_A1_DIR,
    max_updates: int = 42,
    train_res: int = 1024,
    eps: float = 1.6e-2,
    lam_min: float = 1.85,
) -> dict[str, Any]:
    """
    Run Stage 2 v3 full-batch refinement (`V5 + ABPG-g + Bregman-KL`) starting from the
    Brush 800-step seed PLY, verify 0-step PLY reload parity, and save `.ply`, `.splat`,
    `.npz`, and `v5_dca_train_log.json` inside `work_dir`.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("run_v5_dca_refinement requires a CUDA GPU.")

    mod02 = _get_engine_mod02()
    mod03 = _get_engine_mod03()
    scene_helpers = _import_scene_helpers()

    FastGpuQP2BregmanSh2Engine = mod02.FastGpuQP2BregmanSh2Engine
    build_morton_pairs_fast_gpu = mod02.build_morton_pairs_fast_gpu
    export_world_ply_sh2 = mod02.export_world_ply_sh2

    DecoupledV5AbpgHybridAccelerator = mod03.DecoupledV5AbpgHybridAccelerator
    AbpgNonMonotoneDampingController = mod03.AbpgNonMonotoneDampingController
    AdaptiveEmaConvergenceStopper = mod03.AdaptiveEmaConvergenceStopper

    build_city_gpu_views = scene_helpers["build_city_gpu_views"]
    load_ply_to_norm_tensors = scene_helpers["load_ply_to_norm_tensors"]
    prune_seed_tensors = scene_helpers["prune_seed_tensors"]

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    seed_ply_path = Path(seed_ply_path)
    if not seed_ply_path.is_file():
        raise FileNotFoundError(f"Seed PLY does not exist: {seed_ply_path}")

    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(dev)

    eng: Any = None
    gpu_views: dict[str, Any] | None = None
    params: torch.Tensor | None = None
    sh_rest: torch.Tensor | None = None

    try:
        eng = FastGpuQP2BregmanSh2Engine(cu_path=DEFAULT_CU_PATH)
        gpu_views = _call_with_supported_kwargs(
            build_city_gpu_views,
            scene,
            res=int(train_res),
            device="cuda",
            pad_tiles=2,
        )
        vres, active_res = _select_vres_entry(gpu_views, train_res=int(train_res))

        V = len(scene["names"])
        monitor_ids, front_id, bot_id = _resolve_monitor_and_live_ids(scene)
        ph = build_phase_config(
            num_views=V,
            train_res=active_res,
            max_updates=int(max_updates),
            eps=float(eps),
            lam_min=float(lam_min),
        )

        # 1. Load seed PLY, prune ghost splats (op < 0.020, keep >= 50,000), and verify 0-step reload parity
        params_raw, sh_raw = _call_load_ply_to_norm_tensors(load_ply_to_norm_tensors, seed_ply_path, scene, dev)
        n_raw_seed = int(params_raw.shape[0])
        params, sh_rest = _call_prune_seed_tensors(
            prune_seed_tensors,
            params_raw,
            sh_raw,
            min_opacity=0.020,
            min_keep=50000,
        )
        del params_raw, sh_raw
        n_pruned_seed = int(params.shape[0])
        print(
            f"[V5-DCA Seed] Loaded {seed_ply_path.name}: raw={n_raw_seed:,} -> pruned={n_pruned_seed:,} (op>=0.020, min_keep=50k)",
            flush=True,
        )

        pruned_ply_path = work_dir / "city_brush800_seed_pruned.ply"
        pruned_splat_path = work_dir / "city_brush800_seed_pruned.splat"
        export_world_ply_sh2(params, sh_rest, scene["scene_center"], scene["cam_extent"], pruned_ply_path)
        export_splat_32b_from_tensors(params, scene, pruned_splat_path)

        bg_rgb: tuple[float, float, float] = tuple(ph["bg_rgb"])  # type: ignore[assignment]
        alpha_weight = float(ph["alpha_weight"])
        use_sh = bool(ph["use_sh"])

        loss_orig, psnr_orig = _eval_monitor_oom_safe(
            eng, params, sh_rest, vres, monitor_ids, front_id, bot_id, active_res, use_sh, bg_rgb, alpha_weight
        )
        params_rel, sh_rel = _call_load_ply_to_norm_tensors(load_ply_to_norm_tensors, pruned_ply_path, scene, dev)
        loss_rel, psnr_rel = _eval_monitor_oom_safe(
            eng, params_rel, sh_rel, vres, monitor_ids, front_id, bot_id, active_res, use_sh, bg_rgb, alpha_weight
        )
        del params_rel, sh_rel
        torch.cuda.empty_cache()

        parity_loss_diff = abs(float(loss_orig) - float(loss_rel))
        parity_psnr_diff_db = abs(float(psnr_orig) - float(psnr_rel))
        print(
            f"[V5-DCA Parity] 0-step reload check ({len(monitor_ids)} views @{active_res}px): "
            f"loss_orig={loss_orig:.6f} vs loss_rel={loss_rel:.6f} (diff={parity_loss_diff:.2e}), "
            f"psnr_orig={psnr_orig:.4f} vs psnr_rel={psnr_rel:.4f} (diff={parity_psnr_diff_db:.4f} dB)",
            flush=True,
        )
        if not (parity_loss_diff < 1e-4 and parity_psnr_diff_db < 0.01):
            raise AssertionError(
                f"0-step PLY reload parity check failed: loss_diff={parity_loss_diff:.3e}, "
                f"psnr_diff={parity_psnr_diff_db:.4f} dB"
            )

        # 2. Configure bounds, trust radii, Morton pairs, damping & hybrid accelerator
        cur_max_s = float(params[:, 3:6].max().item()) if n_pruned_seed > 0 else -4.0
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

        cp, cs, cr, co, cl = ph["c"]
        trust_c = torch.tensor(
            [cp] * 3 + [cs] * 3 + [cr] * 3 + [co] + [cl] * 3,
            dtype=torch.float32,
            device=dev,
        )
        c_sh = float(ph["c_sh"])
        rho = float(ph["rho"])
        reg_sh = 0.0

        pair_i, pair_j, partner_of = build_morton_pairs_fast_gpu(params)
        N = int(params.shape[0])

        damp = AbpgNonMonotoneDampingController(
            enable_abpg=True,
            lam_init=float(ph["lam_init"]),
            lam_min=float(ph["lam_min"]),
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

        curv_valid = False
        B_pair_cached: torch.Tensor | None = None
        diag13_cached: torch.Tensor | None = None
        curv_sh_cached: torch.Tensor | None = None
        ema_diag13 = torch.full((N, 13), 1e-5, dtype=torch.float32, device=dev)
        ema_curv_sh = torch.full_like(sh_rest, 1e-5)

        y_curr, y_sh = extrap.reset(params, sh_rest, max_log_scale)

        mb_eff = 2 if N <= 300000 else 1
        mb_eff = min(mb_eff, int(ph["mb"]))
        mb_grad = int(ph["mb_grad"]) if N <= 300000 else min(2, int(ph["mb_grad"]))
        mb_fwd = int(ph["mb_fwd"]) if N <= 300000 else min(3, int(ph["mb_fwd"]))

        # 3. Step 0 anchor & EMA Convergence Stopper
        torch.cuda.synchronize()
        t_train_start = time.perf_counter()

        m0_loss, m0_psnr = _eval_monitor_oom_safe(
            eng, params, sh_rest, vres, monitor_ids, front_id, bot_id, active_res, use_sh, bg_rgb, alpha_weight, micro_size=mb_fwd
        )
        min_psnr_db = float(m0_psnr) + 0.25
        stopper = AdaptiveEmaConvergenceStopper(
            phase_name=ph["name"],
            min_updates=int(ph["min_updates"]),
            max_updates=int(ph["max_updates"]),
            eps=float(ph["eps"]),
            patience=int(ph["patience"]),
            ema_alpha=0.88,
            min_psnr_db=min_psnr_db,
        )
        stopper.record_and_check(
            phase_step=0,
            global_step=0,
            wall_s=0.0,
            monitor_loss=m0_loss,
            monitor_psnr=m0_psnr,
            params=params,
            sh_rest=sh_rest,
            n_splats=N,
            acc_groups=0,
            rej_groups=0,
        )

        accel0 = _extract_accel_metrics(extrap, damp)
        history: list[dict[str, Any]] = [
            {
                "step": 0,
                "phase_step": 0,
                "wall_s": 0.0,
                "monitor_loss": round(m0_loss, 6),
                "ema_loss": round(m0_loss, 6),
                "monitor_psnr": round(m0_psnr, 4),
                "n_splats": N,
                "acc_groups": 0,
                "rej_groups": 0,
                "rel_delta_ema": None,
                "consec_eps": 0,
                "is_best": True,
                "best_loss": round(m0_loss, 6),
                "best_psnr": round(m0_psnr, 4),
                "stop_reason": None,
                **accel0,
            }
        ]
        print(
            f"[V5-DCA Init | {ph['name']}] V={V}, N={N:,}, res={active_res}, max_ls={max_log_scale:.3f}, "
            f"bound_sh={bound_sh:.3f} | m0_psnr={m0_psnr:.3f} dB -> min_psnr_db={min_psnr_db:.3f} dB",
            flush=True,
        )

        # 4. Exact Stage 2 v3 full-batch optimization loop
        hold = int(ph["hold"])
        group_m = int(ph["group_m"])
        monitor_every = int(ph["monitor_every"])
        max_groups = max(1, int(ph["max_updates"]) // group_m)
        batch_ids = list(range(V))

        phase_updates = 0
        accepted_groups = 0
        rejected_groups = 0
        max_kkt = 0.0
        next_monitor = monitor_every
        last_monitored_step = 0
        last_mon_loss: float = float(m0_loss)
        last_mon_psnr: float = float(m0_psnr)
        last_same_batch_f_end: float | None = None
        stop_reason: str | None = None

        for grp_idx in range(max_groups):
            k_step0 = grp_idx * group_m
            if k_step0 % hold == 0:
                curv_valid = False
                if grp_idx == 0:
                    y_curr, y_sh = extrap.on_new_batch(
                        params,
                        sh_rest,
                        trust_c,
                        c_sh,
                        max_log_scale,
                        allow_carry=False,
                    )

            x_save = params.clone()
            sh_save = sh_rest.clone()
            f_save: float | None = last_same_batch_f_end

            y_diff_exists = (
                float((y_curr - x_save).abs().max().item()) > 1e-7
                or (sh_save.numel() > 0 and float((y_sh - sh_save).abs().max().item()) > 1e-7)
            )
            if f_save is None and y_diff_exists:
                res_save, mb_fwd = _batch_step_oom_safe(
                    eng,
                    x_save,
                    sh_save,
                    vres,
                    batch_ids,
                    bg_rgb=bg_rgb,
                    alpha_weight=alpha_weight,
                    use_sh=use_sh,
                    reg_sh=reg_sh,
                    need_grad=False,
                    need_curv=False,
                    micro_size=mb_fwd,
                )
                f_save = float(res_save["loss"])

            qp_ok = True
            had_restart = False
            x_end = x_save
            sh_end = sh_save

            for sub in range(group_m):
                need_curv = not curv_valid
                y_eval = y_curr
                y_sh_eval = y_sh
                req_mb = mb_eff if need_curv else mb_grad
                res_bw, used_mb = _batch_step_oom_safe(
                    eng,
                    y_eval,
                    y_sh_eval,
                    vres,
                    batch_ids,
                    bg_rgb=bg_rgb,
                    alpha_weight=alpha_weight,
                    use_sh=use_sh,
                    reg_sh=reg_sh,
                    need_grad=True,
                    need_curv=need_curv,
                    pair_i=pair_i,
                    pair_j=pair_j,
                    partner_of=partner_of,
                    rho_cross=rho,
                    micro_size=req_mb,
                )
                if need_curv:
                    mb_eff = used_mb
                else:
                    mb_grad = used_mb

                if sub == 0 and f_save is None:
                    f_save = float(res_bw["loss"])

                if need_curv:
                    B_pair_cached = res_bw["B_pair"]
                    raw_d13 = _compute_diag13_from_bpair(B_pair_cached, pair_i, pair_j, N)
                    ema_diag13 = torch.maximum(0.88 * ema_diag13, raw_d13 + 1e-6)
                    idx_r = torch.arange(13, device=dev)
                    B_pair_cached[:, idx_r, idx_r] = torch.maximum(
                        B_pair_cached[:, idx_r, idx_r],
                        0.60 * ema_diag13[pair_i.long()],
                    )
                    valid_j = pair_j >= 0
                    if torch.any(valid_j):
                        vj_idx = torch.nonzero(valid_j, as_tuple=False).squeeze(-1)
                        B_pair_cached[vj_idx[:, None], idx_r[None, :] + 13, idx_r[None, :] + 13] = torch.maximum(
                            B_pair_cached[vj_idx[:, None], idx_r[None, :] + 13, idx_r[None, :] + 13],
                            0.60 * ema_diag13[pair_j[vj_idx].long()],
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
                    use_sh=use_sh,
                )

                phase_updates += 1
                max_kkt = max(max_kkt, float(kkt_val))
                if int(fail_flag) != 0:
                    qp_ok = False
                    break

                x_next = y_eval + step13
                x_next[:, 3:6] = torch.clamp(x_next[:, 3:6], -13.0, max_log_scale)
                x_next[:, 9] = torch.clamp(x_next[:, 9], -11.0, 11.0)
                x_next[:, 10:13] = torch.clamp(x_next[:, 10:13], -2.5, 3.5)

                if use_sh and c_sh > 0.0:
                    sh_next = torch.clamp(sh_next, -bound_sh, bound_sh)
                else:
                    sh_next = y_sh_eval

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
                    same_batch_next=True,
                    max_log_scale=max_log_scale,
                    use_sh=use_sh,
                )
                had_restart = had_restart or bool(getattr(extrap, "last_restart_triggered", False))
                x_end = x_next
                sh_end = sh_next

            if qp_ok:
                res_end, mb_fwd = _batch_step_oom_safe(
                    eng,
                    x_end,
                    sh_end,
                    vres,
                    batch_ids,
                    bg_rgb=bg_rgb,
                    alpha_weight=alpha_weight,
                    use_sh=use_sh,
                    reg_sh=reg_sh,
                    need_grad=False,
                    need_curv=False,
                    micro_size=mb_fwd,
                )
                f_end = float(res_end["loss"])
            else:
                f_end = float("inf")

            assert f_save is not None
            accepted = bool(math.isfinite(f_end) and f_end < f_save)
            if accepted:
                params = x_end
                sh_rest = sh_end
                last_same_batch_f_end = float(f_end)
                accepted_groups += 1
            else:
                params = x_save
                sh_rest = sh_save
                last_same_batch_f_end = float(f_save)
                curv_valid = False
                rejected_groups += 1

            damp.on_group_outcome(
                accepted=accepted,
                end_of_hold=((k_step0 + group_m) % hold == 0),
                had_restart=had_restart,
            )
            y_curr, y_sh = extrap.on_group_outcome(accepted, params, sh_rest)

            if phase_updates >= next_monitor:
                while phase_updates >= next_monitor:
                    next_monitor += monitor_every

                torch.cuda.synchronize()
                wall_now = time.perf_counter() - t_train_start
                mon_loss, mon_psnr = _eval_monitor_oom_safe(
                    eng,
                    params,
                    sh_rest,
                    vres,
                    monitor_ids,
                    front_id,
                    bot_id,
                    active_res,
                    use_sh,
                    bg_rgb,
                    alpha_weight,
                    micro_size=mb_fwd,
                )
                stop_res = stopper.record_and_check(
                    phase_step=phase_updates,
                    global_step=phase_updates,
                    wall_s=wall_now,
                    monitor_loss=mon_loss,
                    monitor_psnr=mon_psnr,
                    params=params,
                    sh_rest=sh_rest,
                    n_splats=N,
                    acc_groups=accepted_groups,
                    rej_groups=rejected_groups,
                )
                last_monitored_step = phase_updates
                last_mon_loss = float(mon_loss)
                last_mon_psnr = float(mon_psnr)

                rd_raw = float(stop_res["rel_delta_ema"])
                rd_val = rd_raw if math.isfinite(rd_raw) else None
                acc_stats = _extract_accel_metrics(extrap, damp)
                history.append(
                    {
                        "step": phase_updates,
                        "phase_step": phase_updates,
                        "wall_s": round(wall_now, 3),
                        "monitor_loss": round(mon_loss, 6),
                        "ema_loss": round(float(stop_res["ema_loss"]), 6),
                        "monitor_psnr": round(mon_psnr, 4),
                        "n_splats": N,
                        "acc_groups": accepted_groups,
                        "rej_groups": rejected_groups,
                        "rel_delta_ema": rd_val,
                        "consec_eps": int(stop_res["consecutive_eps"]),
                        "is_best": bool(stop_res["is_best"]),
                        "best_loss": round(float(stop_res["best_loss"]), 6),
                        "best_psnr": round(float(stop_res["best_psnr"]), 4),
                        "stop_reason": stop_res.get("stop_reason"),
                        **acc_stats,
                    }
                )
                rd_str = f"{rd_val:.5f}" if rd_val is not None else "inf"
                print(
                    f"  [V5-DCA upd={phase_updates:3d}/{ph['max_updates']}] t={wall_now:6.2f}s | "
                    f"loss={mon_loss:.5f} (ema={stop_res['ema_loss']:.5f}) | psnr={mon_psnr:.3f} dB | "
                    f"lam={acc_stats['lam']:.3f} G_sh={acc_stats['G_sh']:.3f} "
                    f"rst=({acc_stats['abpg_sh_restarts']},{acc_stats['geom_rs_restarts']}) | "
                    f"rel_d={rd_str} (pat={stop_res['consecutive_eps']}/{ph['patience']})",
                    flush=True,
                )

                if bool(stop_res["should_stop"]):
                    stop_reason = str(stop_res.get("stop_reason") or "epsilon_converged")
                    break

        if phase_updates > last_monitored_step:
            torch.cuda.synchronize()
            wall_now = time.perf_counter() - t_train_start
            mon_loss, mon_psnr = _eval_monitor_oom_safe(
                eng,
                params,
                sh_rest,
                vres,
                monitor_ids,
                front_id,
                bot_id,
                active_res,
                use_sh,
                bg_rgb,
                alpha_weight,
                micro_size=mb_fwd,
            )
            stop_res = stopper.record_and_check(
                phase_step=phase_updates,
                global_step=phase_updates,
                wall_s=wall_now,
                monitor_loss=mon_loss,
                monitor_psnr=mon_psnr,
                params=params,
                sh_rest=sh_rest,
                n_splats=N,
                acc_groups=accepted_groups,
                rej_groups=rejected_groups,
            )
            last_mon_loss = float(mon_loss)
            last_mon_psnr = float(mon_psnr)
            stop_reason = stop_reason or stop_res.get("stop_reason") or "max_updates_cap"
            rd_raw = float(stop_res["rel_delta_ema"])
            history.append(
                {
                    "step": phase_updates,
                    "phase_step": phase_updates,
                    "wall_s": round(wall_now, 3),
                    "monitor_loss": round(mon_loss, 6),
                    "ema_loss": round(float(stop_res["ema_loss"]), 6),
                    "monitor_psnr": round(mon_psnr, 4),
                    "n_splats": N,
                    "acc_groups": accepted_groups,
                    "rej_groups": rejected_groups,
                    "rel_delta_ema": rd_raw if math.isfinite(rd_raw) else None,
                    "consec_eps": int(stop_res["consecutive_eps"]),
                    "is_best": bool(stop_res["is_best"]),
                    "best_loss": round(float(stop_res["best_loss"]), 6),
                    "best_psnr": round(float(stop_res["best_psnr"]), 4),
                    "stop_reason": stop_reason,
                    **_extract_accel_metrics(extrap, damp),
                }
            )
        elif stop_reason is None:
            stop_reason = "max_updates_cap"

        # 5. Restore best checkpoint when best_loss < final_loss, then final opacity prune
        final_loss = float(last_mon_loss)
        if stopper.best_params_cpu is not None and float(stopper.best_loss) < final_loss:
            best_p = stopper.best_params_cpu.to(device=dev, dtype=params.dtype).clone()
            if int(best_p.shape[0]) == int(params.shape[0]):
                params = best_p
                if stopper.best_sh_cpu is not None and int(stopper.best_sh_cpu.shape[0]) == int(sh_rest.shape[0]):
                    sh_rest = stopper.best_sh_cpu.to(device=dev, dtype=sh_rest.dtype).clone()
                print(
                    f"[V5-DCA Restore] Restored best checkpoint from step={stopper.best_step} "
                    f"(best_loss={stopper.best_loss:.6f} < final_loss={final_loss:.6f}, best_psnr={stopper.best_psnr:.3f} dB)",
                    flush=True,
                )

        alive_final = torch.sigmoid(params[:, 9]) >= 0.005
        if int(alive_final.sum().item()) >= 10000:
            params = params[alive_final].contiguous()
            sh_rest = sh_rest[alive_final].contiguous()
        else:
            params = params.contiguous()
            sh_rest = sh_rest.contiguous()

        n_final_splats = int(params.shape[0])
        torch.cuda.synchronize()
        stage3b_v5_s = time.perf_counter() - t_train_start
        total_compute_s = float(brush_wall_s) + stage3b_v5_s
        peak_vram_mb = round(torch.cuda.max_memory_allocated(dev) / 1e6, 1)
        accel_end = _extract_accel_metrics(extrap, damp)
        best_monitor_psnr_db = (
            float(stopper.best_psnr) if math.isfinite(stopper.best_psnr) else float(last_mon_psnr)
        )

        # 6. Export refined .ply, .splat, .npz, and v5_dca_train_log.json
        refined_ply_path = work_dir / "city_v5_dca_a1_refined.ply"
        refined_splat_path = work_dir / "city_v5_dca_a1_refined.splat"
        refined_npz_path = work_dir / "city_v5_dca_a1_refined.npz"
        train_log_path = work_dir / "v5_dca_train_log.json"

        export_world_ply_sh2(params, sh_rest, scene["scene_center"], scene["cam_extent"], refined_ply_path)
        export_splat_32b_from_tensors(params, scene, refined_splat_path)
        export_world_npz_sh2(params, sh_rest, scene, refined_npz_path)

        log_payload: dict[str, Any] = {
            "n_raw_seed": int(n_raw_seed),
            "n_pruned_seed": int(n_pruned_seed),
            "n_final_splats": int(n_final_splats),
            "parity_loss_diff": float(parity_loss_diff),
            "parity_psnr_diff_db": float(parity_psnr_diff_db),
            "stage3a_brush_s": round(float(brush_wall_s), 3),
            "stage3b_v5_s": round(float(stage3b_v5_s), 3),
            "total_compute_s": round(float(total_compute_s), 3),
            "peak_vram_mb": float(peak_vram_mb),
            "max_kkt": float(max_kkt),
            "accepted_groups": int(accepted_groups),
            "rejected_groups": int(rejected_groups),
            "stop_reason": str(stop_reason),
            "m0_psnr_db": round(float(m0_psnr), 4),
            "best_monitor_psnr_db": round(float(best_monitor_psnr_db), 4),
            "accel_end": accel_end,
            "history": history,
            "phase_config": ph,
            "effective_max_log_scale": round(float(max_log_scale), 4),
            "bound_sh": round(float(bound_sh), 4),
            "pruned_seed_ply_path": str(pruned_ply_path),
            "pruned_seed_splat_path": str(pruned_splat_path),
            "refined_ply_path": str(refined_ply_path),
            "refined_splat_path": str(refined_splat_path),
            "refined_npz_path": str(refined_npz_path),
        }
        train_log_path.write_text(
            json.dumps(_sanitize_json(log_payload), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(
            f"[V5-DCA Done] stop={stop_reason} | upd={phase_updates} | splats={n_final_splats:,} | "
            f"m0={m0_psnr:.3f} -> best={best_monitor_psnr_db:.3f} dB | "
            f"v5={stage3b_v5_s:.2f}s (total={total_compute_s:.2f}s) | peak_vram={peak_vram_mb:.1f} MB",
            flush=True,
        )
        return {**log_payload, "train_log_path": str(train_log_path)}
    finally:
        del params, sh_rest, gpu_views, eng
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# CPU-Only Self-Test
# ---------------------------------------------------------------------------
def run_self_test() -> dict[str, Any]:
    """
    Run CPU-only verification of phase config, V5+ABPG-g accelerator, damping controller,
    EMA stopper, `.splat` 32-byte packing roundtrip, and `.npz`/`.ply` exports (zero CUDA calls).
    """
    t0 = time.perf_counter()
    torch.manual_seed(42)

    mod02 = _get_engine_mod02()
    mod03 = _get_engine_mod03()

    DecoupledV5AbpgHybridAccelerator = mod03.DecoupledV5AbpgHybridAccelerator
    AbpgNonMonotoneDampingController = mod03.AbpgNonMonotoneDampingController
    AdaptiveEmaConvergenceStopper = mod03.AdaptiveEmaConvergenceStopper
    export_world_ply_sh2 = mod02.export_world_ply_sh2

    # 1. Verify phase config
    cfg = build_phase_config(num_views=50, train_res=1024, max_updates=42, eps=1.6e-2, lam_min=1.85)
    assert cfg["name"] == "P1_V5_ABPG_Bregman_Full50_1024"
    assert cfg["bregman_op"] is True
    assert cfg["enable_geom_v5"] is True
    assert cfg["enable_sh_abpg"] is True
    assert cfg["enable_adaptive_restart"] is True
    assert cfg["use_sh"] is True
    assert cfg["batch_size"] == 50 and cfg["hold"] == 6 and cfg["group_m"] == 3 and cfg["monitor_every"] == 6
    assert cfg["min_updates"] == 12 and cfg["max_updates"] == 42 and cfg["patience"] == 1
    assert cfg["lam_init"] == 2.25 and cfg["lam_min"] == 1.85
    assert cfg["c"] == [0.00024, 0.0095, 0.0085, 0.085, 0.030] and cfg["c_sh"] == 0.018 and cfg["rho"] == 0.25
    assert cfg["max_log_scale"] == -2.60
    assert cfg["mb"] == 2 and cfg["mb_grad"] == 3 and cfg["mb_fwd"] == 5

    # 2. Synthetic [64, 13] CPU tensors + Accelerator + Damping + Stopper step
    n_splats = 64
    params = torch.zeros((n_splats, 13), dtype=torch.float32, device="cpu")
    params[:, 0:3] = torch.empty((n_splats, 3)).uniform_(-0.5, 0.5)
    params[:, 3:6] = torch.empty((n_splats, 3)).uniform_(-6.0, -3.5)
    params[:, 6:9] = torch.empty((n_splats, 3)).uniform_(-0.4, 0.4)
    params[:, 9] = torch.empty((n_splats,)).uniform_(-1.5, 2.5)
    params[:, 10:13] = torch.empty((n_splats, 3)).uniform_(0.05, 0.95)
    sh_rest = torch.randn((n_splats, 8, 3), dtype=torch.float32, device="cpu") * 0.05

    max_log_scale = float(cfg["max_log_scale"])
    bound_sh = max(0.85, float(sh_rest.abs().max().item()) + 0.15)
    bound_lo = torch.tensor([-1e30] * 3 + [-13.0] * 3 + [-1e30] * 3 + [-11.0] + [-2.5] * 3, dtype=torch.float32)
    bound_hi = torch.tensor([+1e30] * 3 + [max_log_scale] * 3 + [+1e30] * 3 + [11.0] + [3.5] * 3, dtype=torch.float32)
    cp, cs, cr, co, cl = cfg["c"]
    trust_c = torch.tensor([cp] * 3 + [cs] * 3 + [cr] * 3 + [co] + [cl] * 3, dtype=torch.float32)

    damp = AbpgNonMonotoneDampingController(enable_abpg=True, lam_init=2.25, lam_min=1.85)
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
    stopper = AdaptiveEmaConvergenceStopper(
        phase_name=cfg["name"],
        min_updates=12,
        max_updates=42,
        eps=1.6e-2,
        patience=1,
        ema_alpha=0.88,
        min_psnr_db=30.25,
    )

    y_curr, y_sh = extrap.reset(params, sh_rest, max_log_scale)
    y_curr, y_sh = extrap.on_new_batch(params, sh_rest, trust_c, cfg["c_sh"], max_log_scale, allow_carry=False)

    grad13 = torch.randn_like(params) * 1e-3
    diag13 = torch.ones_like(params)
    grad_sh = torch.randn_like(sh_rest) * 1e-3
    curv_sh = torch.ones_like(sh_rest)

    step13 = torch.clamp(-grad13 / ((1.0 + float(damp.lam)) * diag13), -trust_c, trust_c)
    x_next = y_curr + step13
    x_next[:, 3:6] = torch.clamp(x_next[:, 3:6], -13.0, max_log_scale)
    x_next[:, 9] = torch.clamp(x_next[:, 9], -11.0, 11.0)
    x_next[:, 10:13] = torch.clamp(x_next[:, 10:13], -2.5, 3.5)

    sh_next, step_sh = extrap.compute_sh_next(
        y_sh,
        grad_sh,
        curv_sh,
        lam=float(damp.lam),
        trust_c_sh=cfg["c_sh"],
        use_sh=True,
    )
    sh_next = torch.clamp(sh_next, -bound_sh, bound_sh)

    y_next, y_sh_next = extrap.update_after_qp_step(
        x_next=x_next,
        sh_next=sh_next,
        y_eval=y_curr,
        y_sh_eval=y_sh,
        grad_y=grad13,
        grad_sh=grad_sh,
        diag_floor13=diag13,
        curv_sh=curv_sh,
        lam=float(damp.lam),
        trust_c13=trust_c,
        trust_c_sh=cfg["c_sh"],
        step13=step13,
        step_sh=step_sh,
        same_batch_next=True,
        max_log_scale=max_log_scale,
        use_sh=True,
    )
    assert y_next.shape == (n_splats, 13) and y_next.device.type == "cpu" and torch.isfinite(y_next).all()
    assert y_sh_next.shape == (n_splats, 8, 3) and y_sh_next.device.type == "cpu" and torch.isfinite(y_sh_next).all()

    lam_after = damp.on_group_outcome(
        accepted=True,
        end_of_hold=False,
        had_restart=bool(extrap.last_restart_triggered),
    )
    assert math.isfinite(lam_after) and lam_after >= 1.85
    extrap.on_group_outcome(True, x_next, sh_next)

    st0 = stopper.record_and_check(0, 0, 0.05, 0.050, 30.0, params, sh_rest, n_splats, 0, 0)
    st1 = stopper.record_and_check(6, 6, 1.00, 0.040, 31.2, x_next, sh_next, n_splats, 2, 0)
    assert st0["is_best"] is True and st1["is_best"] is True
    assert stopper.best_params_cpu is not None and stopper.best_params_cpu.shape == (n_splats, 13)
    assert stopper.best_sh_cpu is not None and stopper.best_sh_cpu.shape == (n_splats, 8, 3)

    # 3. Verify 32-byte .splat packing roundtrip + .npz + .ply exports on CPU
    scene_syn = {
        "scene_center": np.array([1.25, -0.45, 0.80], dtype=np.float32),
        "cam_extent": 3.5,
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir = Path(tmpdir)
        splat_p = export_splat_32b_from_tensors(params, scene_syn, tmp_dir / "test_roundtrip.splat")
        npz_p = export_world_npz_sh2(params, sh_rest, scene_syn, tmp_dir / "test_roundtrip.npz")
        ply_p = export_world_ply_sh2(params, sh_rest, scene_syn["scene_center"], scene_syn["cam_extent"], tmp_dir / "test_roundtrip.ply")

        assert splat_p.stat().st_size == n_splats * 32
        rec_dtype = np.dtype(
            [("pos", "<f4", (3,)), ("scale", "<f4", (3,)), ("rgba", "u1", (4,)), ("rot", "u1", (4,))]
        )
        packed = np.fromfile(str(splat_p), dtype=rec_dtype)
        assert len(packed) == n_splats

        p_np = params.numpy()
        sc = scene_syn["scene_center"].reshape(1, 3)
        ext = float(scene_syn["cam_extent"])
        exp_pos = p_np[:, 0:3] * ext + sc
        exp_scale = np.exp(p_np[:, 3:6]) * ext
        exp_op = 1.0 / (1.0 + np.exp(-p_np[:, 9]))
        exp_imp = exp_op * np.prod(exp_scale, axis=1)
        exp_order = np.argsort(-exp_imp, kind="mergesort")
        exp_quat = _rotmat_to_quat_wxyz_np(_rodrigues_batch_np(p_np[:, 6:9]))

        packed_imp = (packed["rgba"][:, 3].astype(np.float64) / 255.0) * np.prod(packed["scale"].astype(np.float64), axis=1)
        assert np.all(np.diff(packed_imp) <= 1e-6), "Expected descending importance sort in .splat"
        pos_err = float(np.max(np.abs(packed["pos"] - exp_pos[exp_order])))
        scale_err = float(np.max(np.abs(packed["scale"] - exp_scale[exp_order])))
        q_unpacked = (packed["rot"].astype(np.float32) - 128.0) / 128.0
        q_unpacked /= np.maximum(np.linalg.norm(q_unpacked, axis=1, keepdims=True), 1e-12)
        quat_dot = np.abs(np.sum(q_unpacked * exp_quat[exp_order], axis=1))
        quat_min_dot = float(np.min(quat_dot))
        assert pos_err < 1e-5 and scale_err < 1e-5 and quat_min_dot > 0.999

        with np.load(str(npz_p)) as zf:
            expected_keys = {"xyz", "scales", "quats_wxyz", "opacity_logit", "f_dc", "f_rest", "scene_center", "cam_extent"}
            assert expected_keys.issubset(set(zf.files)), f"Missing npz keys: {expected_keys - set(zf.files)}"
            assert zf["xyz"].shape == (n_splats, 3)
            assert zf["f_rest"].shape == (n_splats, 24)

        assert ply_p.stat().st_size > 100

    assert not torch.cuda.is_initialized(), "CPU-only --self-test must not initialize CUDA!"

    summary = {
        "status": "PASS",
        "cuda_initialized": bool(torch.cuda.is_initialized()),
        "phase_name": cfg["name"],
        "synthetic_splats": n_splats,
        "lam_after_step": round(float(lam_after), 5),
        "splat_bytes": n_splats * 32,
        "splat_pos_max_err": pos_err,
        "splat_scale_max_err": scale_err,
        "splat_quat_min_abs_dot": round(quat_min_dot, 6),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 3 v5+DCA Solver (A1) & CPU Self-Test")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only unit & .splat roundtrip tests.")
    ap.add_argument("--seed-ply", type=str, default=None, help="Path to Brush 800-step seed PLY.")
    ap.add_argument("--brush-wall-s", type=float, default=0.0, help="Elapsed Brush seed wall time in seconds.")
    ap.add_argument("--work-dir", type=str, default=str(STAGE3_A1_DIR), help="Output directory for Stage 3b artifacts.")
    ap.add_argument("--max-updates", type=int, default=42, help="Max Stage 3b updates (default: 42).")
    ap.add_argument("--train-res", type=int, default=1024, help="Training image resolution (default: 1024).")
    ap.add_argument("--eps", type=float, default=1.6e-2, help="EMA convergence threshold eps (default: 0.016).")
    ap.add_argument("--lam-min", type=float, default=1.85, help="ABPG damping floor lam_min (default: 1.85).")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test or (args.seed_ply is None and len(sys.argv) == 1):
        run_self_test()
        return 0

    if not args.seed_ply:
        raise ValueError("--seed-ply is required unless running --self-test.")

    scene_helpers = _import_scene_helpers()
    scene = _call_with_supported_kwargs(scene_helpers["load_city_stage2_scene"])
    run_v5_dca_refinement(
        seed_ply_path=Path(args.seed_ply),
        scene=scene,
        brush_wall_s=float(args.brush_wall_s),
        work_dir=Path(args.work_dir),
        max_updates=int(args.max_updates),
        train_res=int(args.train_res),
        eps=float(args.eps),
        lam_min=float(args.lam_min),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
