#!/usr/bin/env python3
"""
Module B2 (Plan B): Native 1536x1536 V5 + ABPG-g + Bregman-KL GPU-QP2 Stage 2b Solver.

Implements:
  - `load_ply_to_norm_tensors`: Exact normalized `(params [N,13], sh_rest [N,8,3])` loader
    matching `V3_DIR/mod_04_stage2_v3_ab_runner.py`.
  - `run_stage2b_v5_1536_refinement`: Full-36 lossless uint8 `@1536x1536` Stage 2b
    refinement phase (`P1_V5_QP2_Full36_1536`) using `FastGpuQP2BregmanSh2Engine`,
    `DecoupledV5AbpgHybridAccelerator`, `AbpgNonMonotoneDampingController`, and
    `AdaptiveEmaConvergenceStopper`, followed by best-checkpoint restoration, PLY + NPZ
    export, VRAM release, and fair 36-view `@1024px` evaluation of both seed & final PLYs.
  - `--dry-run-test`: CPU-only verification of V3/B1 imports, synthetic 32-splat SH2 PLY
    round-trip precision (`< 1e-5`), V5/ABPG/damping controller CPU instantiation, and cleanup.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import inspect
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch


WORK_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_planB_v5_1536_parts")
V3_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\stage2_v3_bregman_abpg_v5")
NVRTC_DEPTH_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_turbo_sloyd_1280")
DECOMP_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_yolo_dca_3dgs\general_3d_decomp")
YOLO_WEIGHTS_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_yolo_dca_3dgs\weights")
ZOOM_OPT_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_fullbody_zoom_opt")
BRUSH_EXE = Path(r"C:\doan\tools\brush\brush_app.exe")

_C0 = 0.28209479177387814
_PLY_TYPE_MAP: dict[str, str] = {
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
    "uchar": "u1",
    "uint8": "u1",
    "int": "<i4",
    "int32": "<i4",
}

if str(V3_DIR) not in sys.path:
    sys.path.insert(0, str(V3_DIR))

from mod_01_scene_loader_v3 import build_gpu_vram_views_v3
from mod_02_nvrtc_bregman_sh2_engine import (
    FastGpuQP2BregmanSh2Engine,
    build_morton_pairs_fast_gpu,
    compute_ply_geometry_stats,
    evaluate_ply_36views_1024,
    export_world_ply_sh2,
)
from mod_03_abpg_bregman_v5_hybrid import (
    AbpgNonMonotoneDampingController,
    AdaptiveEmaConvergenceStopper,
    DecoupledV5AbpgHybridAccelerator,
)


def _sanitize_json(obj: Any) -> Any:
    """Recursively normalize floats, Paths, and NumPy values for strict JSON output."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _call_with_supported_kwargs(fn: Any, *pos_args: Any, **candidate_kwargs: Any) -> Any:
    """Invoke `fn(*pos_args, ...)` forwarding only accepted keyword parameters."""
    params = inspect.signature(fn).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*pos_args, **candidate_kwargs)
    filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
    return fn(*pos_args, **filtered)


def _load_ply_structured(ply_path: Path) -> tuple[np.ndarray, list[str]]:
    """Read a binary little-endian 3DGS PLY vertex table and property list."""
    p = Path(ply_path)
    with p.open("rb") as f:
        props: list[str] = []
        dtypes: list[tuple[str, str]] = []
        n_verts = 0
        fmt = "binary_little_endian"
        in_vertex = False
        while True:
            raw = f.readline()
            if not raw:
                raise EOFError(f"Unexpected EOF reading PLY header: {p}")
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
                    if ptype not in _PLY_TYPE_MAP:
                        raise ValueError(f"Unsupported PLY property type '{ptype}' in {p}")
                    props.append(pname)
                    dtypes.append((pname, _PLY_TYPE_MAP[ptype]))
            elif ln == "end_header":
                break
        if fmt != "binary_little_endian":
            raise ValueError(f"Unsupported PLY format '{fmt}' in {p}")
        arr = np.fromfile(f, dtype=np.dtype(dtypes), count=n_verts).copy()
    return arr, props


def load_ply_to_norm_tensors(
    ply_path: Path,
    scene: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load world-space SH2 PLY into normalized `(params [N,13], sh_rest [N,8,3])`."""
    arr, props = _load_ply_structured(Path(ply_path))
    n = int(len(arr))
    sc = np.asarray(scene["scene_center"], dtype=np.float32).reshape(1, 3)
    ext = float(scene["cam_extent"])

    p_np = np.zeros((n, 13), dtype=np.float32)
    sh_np = np.zeros((n, 8, 3), dtype=np.float32)
    if n > 0:
        p_np[:, 0:3] = (np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32) - sc) / ext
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
        p_np[:, 10:13] = np.clip(0.5 + _C0 * f_dc_np, -2.5, 3.5)

        n_rest = sum(1 for pr in props if pr.startswith("f_rest_"))
        if n_rest >= 24:
            n_coeffs = n_rest // 3
            for ch in range(3):
                for k in range(8):
                    sh_np[:, k, ch] = arr[f"f_rest_{ch * n_coeffs + k}"].astype(np.float32)

    dev = torch.device(device)
    return torch.from_numpy(p_np).to(dev), torch.from_numpy(sh_np).to(dev)


def _compute_detailed_splat_stats_fallback(
    ply_path: Path,
    scene: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute detailed opacity, millimeter radius, anisotropy, and SH2 stats for a PLY."""
    del scene
    p = Path(ply_path)
    base = compute_ply_geometry_stats(p)
    arr, props = _load_ply_structured(p)
    n = int(len(arr))
    if n == 0:
        return {**base, "ply_mb": round(p.stat().st_size / 1e6, 3), "source": "fallback"}

    op = 1.0 / (1.0 + np.exp(-np.clip(arr["opacity"].astype(np.float64), -40.0, 40.0)))
    active = op >= 0.015
    op_act = op[active] if np.any(active) else op
    op_p10, op_p50, op_p90 = np.percentile(op_act, [10.0, 50.0, 90.0])

    s_log = np.column_stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]]).astype(np.float64)
    s_act = np.exp(np.clip(s_log[active] if np.any(active) else s_log, -30.0, 20.0)) * 1000.0
    rg_mm = (s_act[:, 0] * s_act[:, 1] * s_act[:, 2]) ** (1.0 / 3.0)
    rmin_mm = np.min(s_act, axis=1)
    rmax_mm = np.max(s_act, axis=1)
    aniso = rmax_mm / np.maximum(rmin_mm, 1e-12)

    rest_props = [pr for pr in props if pr.startswith("f_rest_")]
    if rest_props:
        sh_cols = np.column_stack([arr[pr].astype(np.float64) for pr in rest_props])
        sh2_rms = float(np.sqrt(np.mean(sh_cols * sh_cols)))
    else:
        sh2_rms = 0.0

    return {
        **base,
        "active_op005": int(np.sum(op >= 0.005)),
        "active_op05": int(np.sum(op >= 0.05)),
        "active_op50": int(np.sum(op >= 0.50)),
        "ghost_op_lt_02": int(np.sum(op < 0.02)),
        "op_mean": round(float(np.mean(op_act)), 5),
        "op_p10": round(float(op_p10), 5),
        "op_p50": round(float(op_p50), 5),
        "op_p90": round(float(op_p90), 5),
        "rg_mean_mm": round(float(np.mean(rg_mm)), 4),
        "rg_p10_mm": round(float(np.percentile(rg_mm, 10.0)), 4),
        "rg_p90_mm": round(float(np.percentile(rg_mm, 90.0)), 4),
        "rmin_p50_mm": round(float(np.median(rmin_mm)), 4),
        "rmax_p99_mm": round(float(np.percentile(rmax_mm, 99.0)), 4),
        "aniso_p50": round(float(np.median(aniso)), 3),
        "aniso_p90": round(float(np.percentile(aniso, 90.0)), 3),
        "aniso_gt_10_frac": round(float(np.mean(aniso > 10.0)), 5),
        "has_sh2": len(rest_props) >= 24,
        "sh2_rms": round(sh2_rms, 6),
        "ply_mb": round(p.stat().st_size / 1e6, 3),
        "source": "fallback",
    }


def _compute_detailed_splat_stats(ply_path: Path, scene: dict[str, Any]) -> dict[str, Any]:
    """Use `mod_b01_scene_and_fast_densify.compute_detailed_splat_stats` when available."""
    mod_b01_file = WORK_DIR / "mod_b01_scene_and_fast_densify.py"
    if mod_b01_file.is_file():
        if str(WORK_DIR) not in sys.path:
            sys.path.insert(0, str(WORK_DIR))
        mod_b01 = importlib.import_module("mod_b01_scene_and_fast_densify")
        fn = getattr(mod_b01, "compute_detailed_splat_stats", None)
        if callable(fn):
            res = _call_with_supported_kwargs(
                fn,
                Path(ply_path),
                scene=scene,
                cam_extent=scene.get("cam_extent"),
                scene_center=scene.get("scene_center"),
            )
            if isinstance(res, dict):
                return res
    return _compute_detailed_splat_stats_fallback(Path(ply_path), scene)


def _resolve_monitor_and_live_ids(scene: dict[str, Any]) -> tuple[list[int], int, int]:
    """Resolve monitor view indices and front/bottom anchor view IDs."""
    n_views = len(scene["names"])
    raw_mon = scene.get("monitor_ids")
    monitor_ids = [int(i) for i in raw_mon] if raw_mon else list(range(min(8, n_views)))
    live_ids = scene.get("live_view_ids")
    if isinstance(live_ids, (list, tuple)) and len(live_ids) >= 2:
        front_id, bot_id = int(live_ids[0]), int(live_ids[1])
    else:
        groups = scene.get("groups") or scene.get("tiers") or []
        front_id = next(
            (i for i in monitor_ids if i < len(groups) and groups[i] in ("tier2_mid", "full_mid", "close_face")),
            monitor_ids[0],
        )
        bot_id = next(
            (i for i in monitor_ids if i < len(groups) and groups[i] in ("tier4_bot", "close_table", "full_low")),
            monitor_ids[-1],
        )
    for req_id in (front_id, bot_id):
        if req_id not in monitor_ids:
            monitor_ids.append(req_id)
    return monitor_ids, int(front_id), int(bot_id)


def _compute_diag13_from_bpair(
    B_pair: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    n_splats: int,
) -> torch.Tensor:
    """Extract clamped 13D diagonal curvature per splat from coupled 26x26 pair Hessians."""
    diag_pair = torch.clamp(torch.diagonal(B_pair, dim1=1, dim2=2), min=1e-8)
    diag13 = torch.empty((n_splats, 13), dtype=torch.float32, device=B_pair.device)
    diag13[pair_i.long()] = diag_pair[:, 0:13]
    valid_j = pair_j >= 0
    if torch.any(valid_j):
        diag13[pair_j[valid_j].long()] = diag_pair[valid_j, 13:26]
    return diag13


def _apply_ema_curvature_floor(
    B_pair_cached: torch.Tensor,
    curv_sh_raw: torch.Tensor | None,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    ema_diag13: torch.Tensor,
    ema_curv_sh: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Update 0.88 EMA curvature buffers and enforce 0.60 diagonal floor in place."""
    n_splats = int(ema_diag13.shape[0])
    dev = B_pair_cached.device
    raw_d13 = _compute_diag13_from_bpair(B_pair_cached, pair_i, pair_j, n_splats)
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
    diag13_cached = _compute_diag13_from_bpair(B_pair_cached, pair_i, pair_j, n_splats)
    if curv_sh_raw is not None:
        ema_curv_sh = torch.maximum(0.88 * ema_curv_sh, curv_sh_raw + 1e-5)
        curv_sh_cached: torch.Tensor | None = torch.maximum(curv_sh_raw, 0.60 * ema_curv_sh)
    else:
        curv_sh_cached = None
    return diag13_cached, ema_diag13, ema_curv_sh, curv_sh_cached


def _make_history_row(
    step: int,
    wall_s: float,
    mon_loss: float,
    ema_loss: float,
    mon_psnr: float,
    extrap: DecoupledV5AbpgHybridAccelerator,
    damp: AbpgNonMonotoneDampingController,
    rel_delta_ema: float | None,
) -> dict[str, Any]:
    """Construct a standardized Stage 2b monitor history entry."""
    rd = None if (rel_delta_ema is None or not math.isfinite(rel_delta_ema)) else round(float(rel_delta_ema), 6)
    return {
        "step": int(step),
        "wall_s": round(float(wall_s), 3),
        "monitor_loss": round(float(mon_loss), 6),
        "ema_loss": round(float(ema_loss), 6),
        "monitor_psnr": round(float(mon_psnr), 4),
        "lam": round(float(damp.lam), 5),
        "G_sh": round(float(extrap.G_sh), 5),
        "theta_sh": round(float(extrap.theta_sh), 5),
        "secant_brake_frac": round(float(getattr(extrap, "last_secant_brake_frac", 0.0)), 5),
        "rel_delta_ema": rd,
    }


def _restore_best_if_valid_and_better(
    stopper: AdaptiveEmaConvergenceStopper,
    dev: torch.device,
    params: torch.Tensor,
    sh_rest: torch.Tensor,
    last_loss: float | None,
    last_psnr: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Restore CPU best checkpoint onto `dev` when shape-valid, finite, and no worse."""
    bp = stopper.best_params_cpu
    bs = stopper.best_sh_cpu
    if bp is None or bs is None:
        return params, sh_rest
    if bp.shape != params.shape or bs.shape != sh_rest.shape:
        return params, sh_rest
    if not (bool(torch.isfinite(bp).all()) and bool(torch.isfinite(bs).all())):
        return params, sh_rest
    is_better_loss = last_loss is None or float(stopper.best_loss) <= float(last_loss)
    is_better_psnr = last_psnr is None or float(stopper.best_psnr) >= float(last_psnr)
    if not (is_better_loss or is_better_psnr):
        return params, sh_rest
    return stopper.get_best_state_on(dev, params, sh_rest)


def _save_state_npz(
    state_npz_path: Path,
    params_final: torch.Tensor,
    sh_final: torch.Tensor,
    scene: dict[str, Any],
) -> Path:
    """Save normalized `(params_norm, sh_rest, scene_center, cam_extent)` checkpoint."""
    state_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        state_npz_path,
        params_norm=params_final.detach().cpu().numpy().astype(np.float32),
        sh_rest=sh_final.detach().cpu().numpy().astype(np.float32),
        scene_center=np.asarray(scene["scene_center"], dtype=np.float32),
        cam_extent=np.asarray(float(scene["cam_extent"]), dtype=np.float32),
    )
    return state_npz_path


def _eval_ply_1024_with_stats(
    ply_path: Path,
    scene: dict[str, Any],
    dataset_name: str,
) -> tuple[dict[str, Any], float]:
    """Evaluate a PLY across all 36 views at `@1024px` (`bg=0.12`) and attach geometry stats."""
    t0 = time.perf_counter()
    eval_res = evaluate_ply_36views_1024(
        ply_path,
        scene["sparse_txt_dir"],
        scene["images_dir"],
        eval_res=1024,
        bg=0.12,
        dataset=dataset_name,
    )
    geom_stats = compute_ply_geometry_stats(ply_path)
    if "overall" in eval_res and isinstance(eval_res["overall"], dict):
        eval_res["overall"]["geometry_stats"] = geom_stats
    eval_res["geometry_stats"] = geom_stats
    return eval_res, time.perf_counter() - t0


def _run_v5_qp2_phase(
    *,
    phase_name: str,
    use_1536: bool,
    scene: dict[str, Any],
    eng: FastGpuQP2BregmanSh2Engine,
    params: torch.Tensor,
    sh_rest: torch.Tensor,
    trust_c_vals: list[float],
    c_sh: float,
    rho_cross: float,
    lam_init: float,
    lam_min: float,
    min_updates: int,
    max_updates: int,
    eps: float,
    mb: int,
    mb_grad: int,
    mb_fwd: int,
    global_step_offset: int,
    wall_offset_s: float,
    t_qp0: float,
    global_hit_times: dict[Any, dict[str, Any]],
    enforce_nondegrade_init: bool = False,
) -> dict[str, Any]:
    """Execute one sequential zero-paging V5 + ABPG-g + Bregman-KL GPU-QP2 phase."""
    dev = params.device
    n_views = len(scene["names"])
    n_splats = int(params.shape[0])

    t_pack0 = time.perf_counter()
    gpu_views = build_gpu_vram_views_v3(
        scene,
        device=dev,
        include_1536=bool(use_1536),
        include_1024=not bool(use_1536),
        include_768=False,
        pad_tiles_1536=3,
    )
    torch.cuda.synchronize()
    vram_pack_s = time.perf_counter() - t_pack0
    vres = gpu_views["1536" if use_1536 else "1024"]

    max_sh_init = float(sh_rest.abs().max().item()) if sh_rest.numel() > 0 else 0.0
    bound_sh = max(0.85, max_sh_init + 0.15)
    max_s_init = float(params[:, 3:6].max().item()) if n_splats > 0 else -4.0
    max_log_scale = max(-2.60, max_s_init + 0.05)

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
    params = params.clone()
    sh_rest = sh_rest.clone()
    params[:, 3:6] = torch.clamp(params[:, 3:6], -13.0, max_log_scale)

    trust_c = torch.tensor(trust_c_vals, dtype=torch.float32, device=dev)
    bg_rgb = (0.12, 0.12, 0.12)
    alpha_weight = 0.25
    group_m = 3
    hold = 6
    monitor_every = 6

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
    damp = AbpgNonMonotoneDampingController(
        enable_abpg=True,
        lam_init=float(lam_init),
        lam_min=float(lam_min),
    )

    pair_i, pair_j, partner_of = build_morton_pairs_fast_gpu(params)
    ema_diag13 = torch.full((n_splats, 13), 1e-5, dtype=torch.float32, device=dev)
    ema_curv_sh = torch.full_like(sh_rest, 1e-5)
    y_curr, y_sh = extrap.reset(params, sh_rest, max_log_scale)

    mb_eff = 1 if (n_splats > 360000) else max(1, int(mb))
    mb_grad_eff = 1 if (n_splats > 360000) else max(1, int(mb_grad))
    mb_fwd_eff = max(1, int(mb_fwd))

    monitor_ids, front_id, bot_id = _resolve_monitor_and_live_ids(scene)
    m0_loss, m0_psnr, _, _, _ = eng.eval_monitor_batch(
        params=params,
        sh_rest=sh_rest,
        gpu_views=gpu_views,
        monitor_ids=monitor_ids,
        front_id=front_id,
        bot_id=bot_id,
        use_1536=bool(use_1536),
        use_sh=True,
        bg_rgb=bg_rgb,
        alpha_weight=alpha_weight,
        micro_size=mb_fwd_eff,
    )

    params_init_snap = params.clone() if enforce_nondegrade_init else None
    sh_init_snap = sh_rest.clone() if enforce_nondegrade_init else None

    stopper = AdaptiveEmaConvergenceStopper(
        phase_name=phase_name,
        min_updates=int(min_updates),
        max_updates=int(max_updates),
        eps=float(eps),
        patience=1,
        ema_alpha=0.88,
        min_psnr_db=float(m0_psnr) + (0.10 if use_1536 else 0.30),
        global_hit_times=global_hit_times,
    )

    stopper.record_and_check(
        phase_step=0,
        global_step=global_step_offset,
        wall_s=wall_offset_s,
        monitor_loss=m0_loss,
        monitor_psnr=m0_psnr,
        params=params,
        sh_rest=sh_rest,
        n_splats=n_splats,
        acc_groups=0,
        rej_groups=0,
    )

    history_rows: list[dict[str, Any]] = []
    if global_step_offset == 0:
        row0 = _make_history_row(0, wall_offset_s, m0_loss, m0_loss, m0_psnr, extrap, damp, None)
        row0["phase_name"] = phase_name
        row0["phase_step"] = 0
        history_rows.append(row0)

    phase_updates = 0
    accepted_groups = 0
    rejected_groups = 0
    max_kkt_residual = 0.0
    last_monitored_step = 0
    stop_reason: str | None = None
    last_same_batch_f_end: float | None = None
    last_mon_loss: float | None = m0_loss
    last_mon_psnr: float | None = m0_psnr
    curv_valid = False
    B_pair_cached: torch.Tensor | None = None
    diag13_cached: torch.Tensor | None = None
    curv_sh_cached: torch.Tensor | None = None
    x_save: torch.Tensor | None = None
    sh_save: torch.Tensor | None = None
    x_end: torch.Tensor | None = None
    sh_end: torch.Tensor | None = None

    batch_ids = list(range(n_views))
    max_groups = max(1, int(max_updates) // group_m)
    next_monitor = monitor_every

    for grp_idx in range(max_groups):
        k_step0 = grp_idx * group_m
        if k_step0 % hold == 0:
            curv_valid = False
            if grp_idx == 0:
                y_curr, y_sh = extrap.on_new_batch(
                    params, sh_rest, trust_c, c_sh, max_log_scale, allow_carry=False
                )

        x_save = params.clone()
        sh_save = sh_rest.clone()
        f_save: float | None = last_same_batch_f_end
        y_diff = (
            float((y_curr - x_save).abs().max().item()) > 1e-7
            or (sh_save.numel() > 0 and float((y_sh - sh_save).abs().max().item()) > 1e-7)
        )
        if f_save is None and y_diff:
            f_save = float(
                eng.batch_step(
                    x_save,
                    sh_save,
                    vres,
                    batch_ids,
                    bg_rgb=bg_rgb,
                    alpha_weight=alpha_weight,
                    use_sh=True,
                    reg_sh=0.0,
                    need_grad=False,
                    need_curv=False,
                    micro_size=mb_fwd_eff,
                )["loss"]
            )

        qp_ok = True
        had_restart = False
        x_end = x_save
        sh_end = sh_save

        for sub in range(group_m):
            need_curv = not curv_valid
            if need_curv:
                B_pair_cached = None
                diag13_cached = None
                curv_sh_cached = None

            y_eval = y_curr
            y_sh_eval = y_sh
            res_bw = eng.batch_step(
                y_eval,
                y_sh_eval,
                vres,
                batch_ids,
                bg_rgb=bg_rgb,
                alpha_weight=alpha_weight,
                use_sh=True,
                reg_sh=0.0,
                need_grad=True,
                need_curv=need_curv,
                pair_i=pair_i,
                pair_j=pair_j,
                partner_of=partner_of,
                rho_cross=rho_cross,
                micro_size=(mb_eff if need_curv else mb_grad_eff),
            )
            if sub == 0 and f_save is None:
                f_save = float(res_bw["loss"])

            if need_curv:
                B_pair_cached = res_bw["B_pair"]
                assert B_pair_cached is not None
                diag13_cached, ema_diag13, ema_curv_sh, curv_sh_cached = _apply_ema_curvature_floor(
                    B_pair_cached, res_bw["curv_sh"], pair_i, pair_j, ema_diag13, ema_curv_sh
                )
                curv_valid = True

            assert B_pair_cached is not None and diag13_cached is not None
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
            max_kkt_residual = max(max_kkt_residual, float(kkt_val))
            if int(fail_flag) != 0:
                qp_ok = False
                break

            x_next = y_eval + step13
            x_next[:, 3:6] = torch.clamp(x_next[:, 3:6], -13.0, max_log_scale)
            x_next[:, 9] = torch.clamp(x_next[:, 9], -11.0, 11.0)
            x_next[:, 10:13] = torch.clamp(x_next[:, 10:13], -2.5, 3.5)
            sh_next = torch.clamp(sh_next, -bound_sh, bound_sh)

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
                use_sh=True,
            )
            had_restart = had_restart or bool(getattr(extrap, "last_restart_triggered", False))
            x_end = x_next
            sh_end = sh_next

        if qp_ok:
            f_end = float(
                eng.batch_step(
                    x_end,
                    sh_end,
                    vres,
                    batch_ids,
                    bg_rgb=bg_rgb,
                    alpha_weight=alpha_weight,
                    use_sh=True,
                    reg_sh=0.0,
                    need_grad=False,
                    need_curv=False,
                    micro_size=mb_fwd_eff,
                )["loss"]
            )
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
            wall_now = time.perf_counter() - t_qp0
            mon_loss, mon_psnr, _, _, _ = eng.eval_monitor_batch(
                params=params,
                sh_rest=sh_rest,
                gpu_views=gpu_views,
                monitor_ids=monitor_ids,
                front_id=front_id,
                bot_id=bot_id,
                use_1536=bool(use_1536),
                use_sh=True,
                bg_rgb=bg_rgb,
                alpha_weight=alpha_weight,
                micro_size=mb_fwd_eff,
            )
            stop_res = stopper.record_and_check(
                phase_step=phase_updates,
                global_step=global_step_offset + phase_updates,
                wall_s=wall_now,
                monitor_loss=mon_loss,
                monitor_psnr=mon_psnr,
                params=params,
                sh_rest=sh_rest,
                n_splats=n_splats,
                acc_groups=accepted_groups,
                rej_groups=rejected_groups,
            )
            last_monitored_step = phase_updates
            last_mon_loss = mon_loss
            last_mon_psnr = mon_psnr
            row = _make_history_row(
                global_step_offset + phase_updates,
                wall_now,
                mon_loss,
                float(stop_res["ema_loss"]),
                mon_psnr,
                extrap,
                damp,
                float(stop_res["rel_delta_ema"]),
            )
            row["phase_name"] = phase_name
            row["phase_step"] = phase_updates
            history_rows.append(row)
            if bool(stop_res["should_stop"]):
                stop_reason = str(stop_res.get("stop_reason") or "epsilon_converged")
                break

    if phase_updates > last_monitored_step:
        torch.cuda.synchronize()
        wall_now = time.perf_counter() - t_qp0
        mon_loss, mon_psnr, _, _, _ = eng.eval_monitor_batch(
            params=params,
            sh_rest=sh_rest,
            gpu_views=gpu_views,
            monitor_ids=monitor_ids,
            front_id=front_id,
            bot_id=bot_id,
            use_1536=bool(use_1536),
            use_sh=True,
            bg_rgb=bg_rgb,
            alpha_weight=alpha_weight,
            micro_size=mb_fwd_eff,
        )
        stop_res = stopper.record_and_check(
            phase_step=phase_updates,
            global_step=global_step_offset + phase_updates,
            wall_s=wall_now,
            monitor_loss=mon_loss,
            monitor_psnr=mon_psnr,
            params=params,
            sh_rest=sh_rest,
            n_splats=n_splats,
            acc_groups=accepted_groups,
            rej_groups=rejected_groups,
        )
        last_mon_loss = mon_loss
        last_mon_psnr = mon_psnr
        stop_reason = stop_reason or str(stop_res.get("stop_reason") or "max_updates_cap")
        row = _make_history_row(
            global_step_offset + phase_updates,
            wall_now,
            mon_loss,
            float(stop_res["ema_loss"]),
            mon_psnr,
            extrap,
            damp,
            float(stop_res["rel_delta_ema"]),
        )
        row["phase_name"] = phase_name
        row["phase_step"] = phase_updates
        history_rows.append(row)
    elif stop_reason is None:
        stop_reason = "max_updates_cap"

    params, sh_rest = _restore_best_if_valid_and_better(
        stopper, dev, params, sh_rest, last_mon_loss, last_mon_psnr
    )

    if enforce_nondegrade_init and params_init_snap is not None and sh_init_snap is not None:
        final_check_loss = float(stopper.best_loss) if math.isfinite(float(stopper.best_loss)) else float(last_mon_loss or m0_loss)
        if final_check_loss > m0_loss + 1e-9:
            params, sh_rest = params_init_snap, sh_init_snap
            stop_reason = f"{stop_reason}_kept_prev"

    extrap_stats = extrap.get_state_stats()
    damp_stats = damp.get_stats()
    phase_elapsed_s = time.perf_counter() - t_pack0
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(dev)) / 1e6, 1)

    del gpu_views, vres, pair_i, pair_j, partner_of
    del B_pair_cached, diag13_cached, curv_sh_cached, ema_diag13, ema_curv_sh
    del y_curr, y_sh, x_save, sh_save, x_end, sh_end, params_init_snap, sh_init_snap
    del extrap, damp, stopper, bound_lo, bound_hi, trust_c
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "phase_name": phase_name,
        "res": 1536 if use_1536 else 1024,
        "vram_pack_s": round(vram_pack_s, 3),
        "phase_wall_s": round(phase_elapsed_s, 3),
        "updates": int(phase_updates),
        "accepted_groups": int(accepted_groups),
        "rejected_groups": int(rejected_groups),
        "max_kkt_residual": float(max_kkt_residual),
        "stop_reason": str(stop_reason),
        "m0_loss": round(float(m0_loss), 6),
        "m0_psnr": round(float(m0_psnr), 4),
        "end_loss": round(float(last_mon_loss or m0_loss), 6),
        "end_psnr": round(float(last_mon_psnr or m0_psnr), 4),
        "peak_vram_mb": peak_vram_mb,
        "extrap_stats": extrap_stats,
        "damp_stats": damp_stats,
        "history_rows": history_rows,
        "params": params,
        "sh_rest": sh_rest,
    }


def run_stage2b_v5_1536_refinement(
    scene: dict[str, Any],
    seed_ply_path: Path,
    out_dir: Path,
    max_updates: int = 24,
    min_updates: int = 12,
    eps: float = 1.4e-2,
    lam_init: float = 2.25,
    lam_min: float = 1.75,
    mb: int = 3,
    mb_grad: int = 4,
    mb_fwd: int = 6,
) -> dict[str, Any]:
    """
    Run zero-paging 2-phase Full-36 V5 + ABPG-g + Bregman-KL GPU-QP2 Stage 2b refinement:
      - Phase 1: `P1_V5_QP2_Full36_1536_EdgeLock` (6 updates @1536px, mb=1/1/2, frees 1536px views)
      - Phase 2: `P2_V5_QP2_Full36_1024_PeakPSNR` (12-18 updates @1024px, mb=3/4/6, frees 1024px views)
    """
    if not torch.cuda.is_available():
        raise RuntimeError("run_stage2b_v5_1536_refinement requires a CUDA GPU.")

    dev = torch.device("cuda")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_ply = Path(seed_ply_path)
    dataset_name = str(scene.get("dataset", "multiscale36"))

    torch.cuda.reset_peak_memory_stats(dev)
    t_qp0 = time.perf_counter()

    eng = FastGpuQP2BregmanSh2Engine()
    params, sh_rest = load_ply_to_norm_tensors(seed_ply, scene, dev)
    global_hit_times: dict[Any, dict[str, Any]] = {}

    p1_updates = 6
    p2_min_updates = max(6, int(min_updates))
    p2_max_updates = max(p2_min_updates, int(max_updates) - p1_updates)

    p1 = _run_v5_qp2_phase(
        phase_name="P1_V5_QP2_Full36_1536_EdgeLock",
        use_1536=True,
        scene=scene,
        eng=eng,
        params=params,
        sh_rest=sh_rest,
        trust_c_vals=[0.00020] * 3 + [0.0110] * 3 + [0.0095] * 3 + [0.095] + [0.032] * 3,
        c_sh=0.020,
        rho_cross=0.25,
        lam_init=float(lam_init),
        lam_min=float(lam_min),
        min_updates=p1_updates,
        max_updates=p1_updates,
        eps=float(eps),
        mb=1,
        mb_grad=1,
        mb_fwd=2,
        global_step_offset=0,
        wall_offset_s=0.0,
        t_qp0=t_qp0,
        global_hit_times=global_hit_times,
        enforce_nondegrade_init=True,
    )
    params = p1.pop("params")
    sh_rest = p1.pop("sh_rest")

    p2 = _run_v5_qp2_phase(
        phase_name="P2_V5_QP2_Full36_1024_PeakPSNR",
        use_1536=False,
        scene=scene,
        eng=eng,
        params=params,
        sh_rest=sh_rest,
        trust_c_vals=[0.00024] * 3 + [0.0095] * 3 + [0.0085] * 3 + [0.085] + [0.030] * 3,
        c_sh=0.018,
        rho_cross=0.25,
        lam_init=2.15,
        lam_min=float(lam_min),
        min_updates=p2_min_updates,
        max_updates=p2_max_updates,
        eps=float(eps),
        mb=max(1, int(mb)),
        mb_grad=max(1, int(mb_grad)),
        mb_fwd=max(1, int(mb_fwd)),
        global_step_offset=int(p1["updates"]),
        wall_offset_s=float(p1["phase_wall_s"]),
        t_qp0=t_qp0,
        global_hit_times=global_hit_times,
        enforce_nondegrade_init=True,
    )
    params = p2.pop("params")
    sh_rest = p2.pop("sh_rest")

    alive_final = torch.sigmoid(params[:, 9]) >= 0.005
    if int(alive_final.sum().item()) >= 10000:
        params_final = params[alive_final].contiguous()
        sh_final = sh_rest[alive_final].contiguous()
    else:
        params_final = params.contiguous()
        sh_final = sh_rest.contiguous()

    ply_path = export_world_ply_sh2(
        params_final,
        sh_final,
        scene["scene_center"],
        float(scene["cam_extent"]),
        out_dir / "planB_v5_1536.ply",
    )
    state_npz_path = _save_state_npz(
        out_dir / "planB_v5_1536_state.npz",
        params_final,
        sh_final,
        scene,
    )

    torch.cuda.synchronize()
    total_wall_s = time.perf_counter() - t_qp0
    vram_pack_s = float(p1["vram_pack_s"]) + float(p2["vram_pack_s"])
    stage2b_qp_s = max(0.0, total_wall_s - vram_pack_s)
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(dev)) / 1e6, 1)

    total_updates = int(p1["updates"]) + int(p2["updates"])
    accepted_groups = int(p1["accepted_groups"]) + int(p2["accepted_groups"])
    rejected_groups = int(p1["rejected_groups"]) + int(p2["rejected_groups"])
    max_kkt_residual = max(float(p1["max_kkt_residual"]), float(p2["max_kkt_residual"]))
    history = list(p1.pop("history_rows")) + list(p2.pop("history_rows"))
    v5_telemetry = {
        "extrap_stats": p2["extrap_stats"],
        "damp_stats": p2["damp_stats"],
        "phase1_extrap_stats": p1["extrap_stats"],
        "phase1_damp_stats": p1["damp_stats"],
    }

    del eng, params, sh_rest, params_final, sh_final
    gc.collect()
    torch.cuda.empty_cache()

    seed_eval_1024, eval_seed_s = _eval_ply_1024_with_stats(seed_ply, scene, dataset_name)
    final_eval_1024, eval_final_s = _eval_ply_1024_with_stats(ply_path, scene, dataset_name)
    final_splat_stats = _compute_detailed_splat_stats(ply_path, scene)

    total_groups = max(1, accepted_groups + rejected_groups)
    report: dict[str, Any] = {
        "phase_name": "P1_1536_6steps_plus_P2_1024_12to18steps",
        "vram_pack_s": round(vram_pack_s, 3),
        "stage2b_qp_s": round(stage2b_qp_s, 3),
        "eval_seed_s": round(eval_seed_s, 3),
        "eval_final_s": round(eval_final_s, 3),
        "total_updates": int(total_updates),
        "accepted_groups": int(accepted_groups),
        "rejected_groups": int(rejected_groups),
        "rollback_rate_pct": round(100.0 * rejected_groups / total_groups, 2),
        "max_kkt_residual": float(max_kkt_residual),
        "peak_vram_mb": peak_vram_mb,
        "stop_reason": str(p2["stop_reason"]),
        "phase_breakdown": [p1, p2],
        "v5_telemetry": v5_telemetry,
        "history": history,
        "seed_eval_1024": seed_eval_1024,
        "final_eval_1024": final_eval_1024,
        "final_splat_stats": final_splat_stats,
        "ply_path": str(ply_path),
        "state_npz_path": str(state_npz_path),
    }

    report_clean = _sanitize_json(report)
    (out_dir / "stage2b_report.json").write_text(
        json.dumps(report_clean, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report_clean


def run_dry_run_test() -> dict[str, Any]:
    """Run CPU-only verification of imports, 32-splat SH2 PLY round-trip, and V5/ABPG state."""
    t0 = time.perf_counter()
    v3_symbols = {
        "build_gpu_vram_views_v3": build_gpu_vram_views_v3,
        "FastGpuQP2BregmanSh2Engine": FastGpuQP2BregmanSh2Engine,
        "build_morton_pairs_fast_gpu": build_morton_pairs_fast_gpu,
        "export_world_ply_sh2": export_world_ply_sh2,
        "evaluate_ply_36views_1024": evaluate_ply_36views_1024,
        "compute_ply_geometry_stats": compute_ply_geometry_stats,
        "DecoupledV5AbpgHybridAccelerator": DecoupledV5AbpgHybridAccelerator,
        "AbpgNonMonotoneDampingController": AbpgNonMonotoneDampingController,
        "AdaptiveEmaConvergenceStopper": AdaptiveEmaConvergenceStopper,
    }
    for name, obj in v3_symbols.items():
        if obj is None:
            raise ImportError(f"Missing V3 symbol: {name}")

    mod_b01_present = (WORK_DIR / "mod_b01_scene_and_fast_densify.py").is_file()
    mod_b01_verified = False
    if mod_b01_present:
        if str(WORK_DIR) not in sys.path:
            sys.path.insert(0, str(WORK_DIR))
        mod_b01 = importlib.import_module("mod_b01_scene_and_fast_densify")
        mod_b01_verified = callable(getattr(mod_b01, "compute_detailed_splat_stats", None))

    cpu = torch.device("cpu")
    gen = torch.Generator(device="cpu").manual_seed(2026)
    n_test = 32
    scene = {
        "scene_center": np.array([0.05, -0.10, 0.25], dtype=np.float32),
        "cam_extent": 2.4,
    }

    xyz = torch.randn((n_test, 3), generator=gen, dtype=torch.float32) * 0.4
    scales = -7.0 + torch.rand((n_test, 3), generator=gen, dtype=torch.float32) * 3.5
    axes = torch.randn((n_test, 3), generator=gen, dtype=torch.float32)
    axes = axes / torch.clamp(torch.norm(axes, dim=1, keepdim=True), min=1e-6)
    angles = 0.05 + torch.rand((n_test, 1), generator=gen, dtype=torch.float32) * 1.6
    rot_aa = axes * angles
    op_logit = -4.0 + torch.rand((n_test, 1), generator=gen, dtype=torch.float32) * 8.0
    rgb_dc = 0.05 + torch.rand((n_test, 3), generator=gen, dtype=torch.float32) * 0.90
    params = torch.cat([xyz, scales, rot_aa, op_logit, rgb_dc], dim=1).contiguous()
    sh_rest = (-0.6 + torch.rand((n_test, 8, 3), generator=gen, dtype=torch.float32) * 1.2).contiguous()

    tmp_dir_path: Path | None = None
    try:
        tmp_dir = tempfile.mkdtemp(prefix="mod_b02_dryrun_")
        tmp_dir_path = Path(tmp_dir)
        tmp_ply = tmp_dir_path / "synthetic_32_sh2.ply"
        export_world_ply_sh2(params, sh_rest, scene["scene_center"], scene["cam_extent"], tmp_ply)
        params_rt, sh_rt = load_ply_to_norm_tensors(tmp_ply, scene, cpu)

        assert params_rt.shape == (n_test, 13) and sh_rt.shape == (n_test, 8, 3)
        assert params_rt.device.type == "cpu" and sh_rt.device.type == "cpu"
        max_params_err = float((params - params_rt).abs().max().item())
        max_sh_err = float((sh_rest - sh_rt).abs().max().item())
        assert max_params_err < 1e-5, f"params round-trip error too large: {max_params_err}"
        assert max_sh_err < 1e-5, f"sh_rest round-trip error too large: {max_sh_err}"

        splat_stats = _compute_detailed_splat_stats(tmp_ply, scene)

        bound_lo = torch.tensor([-1e30] * 3 + [-13.0] * 3 + [-1e30] * 3 + [-11.0] + [-2.5] * 3, dtype=torch.float32)
        bound_hi = torch.tensor([+1e30] * 3 + [-2.60] * 3 + [+1e30] * 3 + [11.0] + [3.5] * 3, dtype=torch.float32)
        trust_c = torch.tensor([0.00024] * 3 + [0.0110] * 3 + [0.0095] * 3 + [0.095] + [0.032] * 3, dtype=torch.float32)

        extrap = DecoupledV5AbpgHybridAccelerator(
            params_rt,
            sh_rt,
            bound_lo,
            bound_hi,
            bound_sh=0.85,
            enable_geom_v5=True,
            enable_sh_abpg=True,
            enable_adaptive_restart=True,
            enable=True,
        )
        damp = AbpgNonMonotoneDampingController(enable_abpg=True, lam_init=2.25, lam_min=1.75)
        stopper = AdaptiveEmaConvergenceStopper(
            phase_name="P1_V5_QP2_Full36_1536",
            min_updates=12,
            max_updates=24,
            eps=1.4e-2,
            patience=1,
            ema_alpha=0.88,
            min_psnr_db=35.0,
        )

        y_curr, y_sh = extrap.reset(params_rt, sh_rt, -2.60)
        grad_sh = torch.randn_like(y_sh) * 0.01
        curv_sh = torch.full_like(y_sh, 1.0)
        sh_next, step_sh = extrap.compute_sh_next(y_sh, grad_sh, curv_sh, lam=float(damp.lam), trust_c_sh=0.020, use_sh=True)
        step13 = torch.zeros_like(y_curr)
        diag13 = torch.ones_like(y_curr)
        y_curr, y_sh = extrap.update_after_qp_step(
            x_next=y_curr + step13,
            sh_next=sh_next,
            y_eval=y_curr,
            y_sh_eval=y_sh,
            grad_y=torch.zeros_like(y_curr),
            grad_sh=grad_sh,
            diag_floor13=diag13,
            curv_sh=curv_sh,
            lam=float(damp.lam),
            trust_c13=trust_c,
            trust_c_sh=0.020,
            step13=step13,
            step_sh=step_sh,
            same_batch_next=True,
            max_log_scale=-2.60,
            use_sh=True,
        )
        lam_after = damp.on_group_outcome(accepted=True, end_of_hold=False, had_restart=False)
        extrap.on_group_outcome(True, y_curr, sh_next)
        stop_check = stopper.record_and_check(
            phase_step=0,
            global_step=0,
            wall_s=0.0,
            monitor_loss=0.05,
            monitor_psnr=35.5,
            params=params_rt,
            sh_rest=sh_rt,
            n_splats=n_test,
            acc_groups=1,
            rej_groups=0,
        )
    finally:
        if tmp_dir_path is not None and tmp_dir_path.exists():
            shutil.rmtree(tmp_dir_path, ignore_errors=True)

    assert tmp_dir_path is not None and not tmp_dir_path.exists()
    elapsed_s = time.perf_counter() - t0
    return {
        "status": "PASS",
        "v3_imports": sorted(v3_symbols.keys()),
        "mod_b01_present": mod_b01_present,
        "mod_b01_verified": mod_b01_verified,
        "n_test_splats": n_test,
        "max_params_err": max_params_err,
        "max_sh_err": max_sh_err,
        "lam_init": 2.25,
        "lam_after_accept": float(lam_after),
        "G_sh": float(extrap.G_sh),
        "theta_sh": float(extrap.theta_sh),
        "stopper_best_psnr": float(stop_check["best_psnr"]),
        "splat_stats_active_op015": int(splat_stats["active_op015"]),
        "temp_dir_cleaned": True,
        "elapsed_s": round(elapsed_s, 4),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plan B Stage 2b V5+ABPG+Bregman 1536px Solver")
    parser.add_argument(
        "--dry-run-test",
        action="store_true",
        help="Run CPU-only import, synthetic SH2 PLY round-trip, and accelerator dry-run test.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.dry_run_test:
        res = run_dry_run_test()
        print(json.dumps(_sanitize_json(res), indent=2))
        return 0
    print(
        json.dumps(
            {
                "module": Path(__file__).name,
                "exports": ["load_ply_to_norm_tensors", "run_stage2b_v5_1536_refinement"],
                "hint": "Pass --dry-run-test for CPU verification.",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
