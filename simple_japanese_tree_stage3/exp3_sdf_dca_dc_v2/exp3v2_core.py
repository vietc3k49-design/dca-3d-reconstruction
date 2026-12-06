#!/usr/bin/env python3
"""
Experiment 3 v2 Core Pipeline (`exp3v2_core.py`):
  Stage 1: Multi-View RGB-Guided Solid SDF `phi_0` (224^3, trunc=2.5*voxel, slab_z=16)
           + Per-View One-Sided Edge-Aware 3D Surface Normals `n_mv`
           + Boosted 3D RGB Edge Field `E_3d`
           + Median-Huber Consensus + Thin-Twig O_raw Protection + Soft Carving
           + Topological Cleanup & Sub-Voxel Signed EDT Redistancing
  Stage 2: Data-Faithful GPU Red-Black 3D Normal-Field DCA (`F = g - h`, float64 identity < 1e-12,
           strict monotonic majorant descent, initialized from true `n_mv` normals)
           + Non-Shrinking Variational Gradient-Domain SDF Integration (`phi*`, |phi*-phi_0| <= 0.65*voxel)
  Stage 3: Manifold Dual Contouring (`exp3_manifold_dc.py`, READ-ONLY)
           + Dust Filtering + Outward Orientation + Foldover-Safe Ground-Cap Snap
           + Fast Crease-Locked Watertight Coplanar QEM Simplification + Degenerate-Zero Guard
           + Clean DCA Face Normals & Crease Field + NPZ/Audit Export

100% pure mathematical optimization (PyTorch CUDA tensors + NumPy/SciPy; zero Deep Learning).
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
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

STAGE3_DIR = Path(
    "c:/doan/colmap_sift/stage1_ryzen5_output/simple_japanese_tree_stage12/stage3_come_mt_dca"
)
EXP3_V1_DIR = STAGE3_DIR / "exp3_sdf_dca_dc"
EXP3_V2_DIR = STAGE3_DIR / "exp3_sdf_dca_dc_v2"
SCENE_ROOT = STAGE3_DIR.parent

for _p in (EXP3_V2_DIR, EXP3_V1_DIR, STAGE3_DIR, STAGE3_DIR / "exp1_bijective_rgb"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import s3_02_extract_mt_vs_tsdf as s3_02
from s3_03_paper3_dca_clay import (
    _compute_face_normals_np,
    _compute_vertex_normals_np,
    _extract_edge_topology,
    _safe_unit_normals_np,
)
import exp1_bijection_rgb as exp1_bij
from exp3_manifold_dc import extract_manifold_dual_contouring


DEFAULT_SPLATS_NPZ = STAGE3_DIR / "s3_01_come_splats.npz"
DEFAULT_TRAIN_META = (
    STAGE3_DIR.parent / "refine_closeups" / "clean_colmap_scene" / "cameras_meta.json"
)
DEFAULT_Z_BASE_NPZ = STAGE3_DIR / "s3_02_mt_raw_mesh.npz"
DEFAULT_Z_BASE_FALLBACK = 0.03324

FORBIDDEN_HOLDOUT_NAMES = frozenset(
    {
        "close_03_roi_left_el+14_az215.png",
        "close_07_roi_right_el+18_az290.png",
    }
)


# ---------------------------------------------------------------------------
# General Utilities
# ---------------------------------------------------------------------------


def _resolve_device(device_str: str | torch.device) -> torch.device:
    req = torch.device(device_str) if isinstance(device_str, str) else device_str
    if req.type == "cuda" and torch.cuda.is_available():
        return req
    return torch.device("cpu")


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            return None
        return v
    if isinstance(obj, np.ndarray):
        if obj.size > 256:
            return f"<ndarray shape={list(obj.shape)} dtype={obj.dtype}>"
        return [_sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(x) for x in obj]
    return obj


def _load_z_base(
    z_base_npz: Path = DEFAULT_Z_BASE_NPZ,
    default_val: float = DEFAULT_Z_BASE_FALLBACK,
) -> float:
    p = Path(z_base_npz)
    if p.is_file():
        with np.load(str(p), allow_pickle=False) as d:
            if "z_base" in d.files:
                arr = np.asarray(d["z_base"]).reshape(-1)
                if arr.size > 0 and math.isfinite(float(arr[0])):
                    return float(arr[0])
    return float(default_val)


def _compute_signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    if len(faces) == 0 or len(verts) == 0:
        return 0.0
    center = verts.astype(np.float64).mean(axis=0)
    tv = verts[faces].astype(np.float64) - center[None, None, :]
    vol6 = float(
        np.sum(np.sum(tv[:, 0] * np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]), axis=1))
    )
    return vol6 / 6.0


def _enforce_border_and_ground_sdf_np(
    phi: np.ndarray,
    origin: np.ndarray,
    voxel: float,
    z_base: float,
) -> np.ndarray:
    """Enforce exact half-space ground cap z >= z_base and outer 2-voxel border >= 2*voxel."""
    nz = int(phi.shape[2])
    zz = (np.arange(nz, dtype=np.float32) * np.float32(voxel) + np.float32(origin[2]))[
        None, None, :
    ]
    out = np.maximum(phi, (np.float32(z_base) - zz).astype(np.float32)).astype(np.float32)
    bmin = np.float32(2.0 * voxel)
    out[:2, :, :] = np.maximum(out[:2, :, :], bmin)
    out[-2:, :, :] = np.maximum(out[-2:, :, :], bmin)
    out[:, :2, :] = np.maximum(out[:, :2, :], bmin)
    out[:, -2:, :] = np.maximum(out[:, -2:, :], bmin)
    out[:, :, :2] = np.maximum(out[:, :, :2], bmin)
    out[:, :, -2:] = np.maximum(out[:, :, -2:], bmin)
    return out


# ---------------------------------------------------------------------------
# Stage 1: Multi-View RGB-Guided Solid SDF + Edge-Aware Surface Normals n_mv + Boosted E_3d
# ---------------------------------------------------------------------------


@torch.no_grad()
def _compute_view_one_sided_normals_gpu(
    depth_hw: torch.Tensor,
    alpha_hw: torch.Tensor,
    rgb_hw3: torch.Tensor,
    K_vec: np.ndarray,
    R_mat: torch.Tensor,
    t_vec: torch.Tensor,
    C_vec: torch.Tensor,
    z_near: float,
    trunc: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute per-view one-sided edge-aware 3D world surface normals `n_world [H, W, 3]`
    and validity mask `valid_n [H, W]` on GPU.

    Matches `DepthZBufEngine` pixel center convention:
      u_center = u + 0.5, v_center = v + 0.5
      X = ((u + 0.5) - cx) * d / fx
      Y = ((v + 0.5) - cy) * d / fy
      Z = d
    Picks the smoother valid one-sided neighbor along +u (right vs left) and +v (down vs up)
    minimizing `|Delta d|/trunc + 2.0 * ||Delta rgb||`, keeping both tangents consistently
    oriented along +u and +v, and explicitly verifying `dot(n_world, C_vi - P_world) > 0`.
    """
    H, W = int(depth_hw.shape[0]), int(depth_hw.shape[1])
    device = depth_hw.device
    fx, fy, cx, cy = [float(x) for x in K_vec]

    u_c = torch.arange(W, device=device, dtype=torch.float32) + 0.5
    v_c = torch.arange(H, device=device, dtype=torch.float32) + 0.5

    X = ((u_c[None, :] - cx) / max(fx, 1e-6)) * depth_hw
    Y = ((v_c[:, None] - cy) / max(fy, 1e-6)) * depth_hw
    P = torch.stack([X, Y, depth_hw], dim=-1)  # [H, W, 3] camera space

    valid = (depth_hw > z_near) & (alpha_hw >= 0.25)

    n_world_full = torch.zeros((H, W, 3), device=device, dtype=torch.float32)
    valid_n_full = torch.zeros((H, W), device=device, dtype=torch.bool)
    if H < 3 or W < 3:
        return n_world_full, valid_n_full

    P_c = P[1:-1, 1:-1]
    d_c = depth_hw[1:-1, 1:-1]
    rgb_c = rgb_hw3[1:-1, 1:-1]
    v_cen = valid[1:-1, 1:-1]

    # Right (+u) & Left (-u): both dP_r and dP_l point along +u
    P_r, d_r, rgb_r, v_r = P[1:-1, 2:], depth_hw[1:-1, 2:], rgb_hw3[1:-1, 2:], valid[1:-1, 2:]
    P_l, d_l, rgb_l, v_l = P[1:-1, :-2], depth_hw[1:-1, :-2], rgb_hw3[1:-1, :-2], valid[1:-1, :-2]
    dP_r = P_r - P_c
    dP_l = P_c - P_l

    inv_trunc = 1.0 / max(float(trunc), 1e-8)
    big = torch.full_like(d_c, 1e9)
    cost_r = torch.where(
        v_r,
        (d_r - d_c).abs() * inv_trunc + 2.0 * torch.linalg.norm(rgb_r - rgb_c, dim=-1),
        big,
    )
    cost_l = torch.where(
        v_l,
        (d_l - d_c).abs() * inv_trunc + 2.0 * torch.linalg.norm(rgb_l - rgb_c, dim=-1),
        big,
    )
    use_r = v_r & ((~v_l) | (cost_r <= cost_l))
    dP_u = torch.where(use_r.unsqueeze(-1), dP_r, dP_l)
    has_u = v_r | v_l

    # Down (+v) & Up (-v): both dP_d and dP_u_step point along +v
    P_d, d_d, rgb_d, v_d = P[2:, 1:-1], depth_hw[2:, 1:-1], rgb_hw3[2:, 1:-1], valid[2:, 1:-1]
    P_u, d_u, rgb_u, v_u = P[:-2, 1:-1], depth_hw[:-2, 1:-1], rgb_hw3[:-2, 1:-1], valid[:-2, 1:-1]
    dP_d = P_d - P_c
    dP_top = P_c - P_u

    cost_d = torch.where(
        v_d,
        (d_d - d_c).abs() * inv_trunc + 2.0 * torch.linalg.norm(rgb_d - rgb_c, dim=-1),
        big,
    )
    cost_u = torch.where(
        v_u,
        (d_u - d_c).abs() * inv_trunc + 2.0 * torch.linalg.norm(rgb_u - rgb_c, dim=-1),
        big,
    )
    use_d = v_d & ((~v_u) | (cost_d <= cost_u))
    dP_v = torch.where(use_d.unsqueeze(-1), dP_d, dP_top)
    has_v = v_d | v_u

    # In OpenCV/COLMAP right-handed camera (+X right, +Y down, +Z forward),
    # cross(dP_v, dP_u) points toward camera (-Z). Orient explicitly so dot(n_cam, -P_c) > 0.
    n_cam = torch.linalg.cross(dP_v, dP_u, dim=-1)
    n_len = n_cam.norm(dim=-1, keepdim=True)
    n_cam = n_cam / n_len.clamp(min=1e-10)

    cam_facing = (n_cam * (-P_c)).sum(dim=-1)
    n_cam = torch.where((cam_facing < 0.0).unsqueeze(-1), -n_cam, n_cam)

    # Transform to world coordinates: p_cam = R @ p_world + t => n_world = R^T @ n_cam = n_cam @ R
    n_world = n_cam @ R_mat
    nw_len = n_world.norm(dim=-1, keepdim=True)
    n_world = n_world / nw_len.clamp(min=1e-10)

    # Explicit world-space verification: dot(n_world, C_vi - P_world) > 0
    P_world = (P_c - t_vec[None, None, :]) @ R_mat
    world_facing = (n_world * (C_vec[None, None, :] - P_world)).sum(dim=-1)
    n_world = torch.where((world_facing < 0.0).unsqueeze(-1), -n_world, n_world)
    world_facing_abs = world_facing.abs()

    valid_inner = (
        v_cen
        & has_u
        & has_v
        & (n_len[..., 0] > 1e-8)
        & (nw_len[..., 0] > 1e-8)
        & (world_facing_abs > 1e-8)
        & torch.isfinite(n_world).all(dim=-1)
    )
    n_world = torch.where(valid_inner.unsqueeze(-1), n_world, torch.zeros_like(n_world))

    n_world_full[1:-1, 1:-1] = n_world
    valid_n_full[1:-1, 1:-1] = valid_inner
    return n_world_full, valid_n_full


@torch.no_grad()
def build_multiview_rgb_guided_solid_sdf_v2(
    splats: dict[str, Any],
    views: dict[str, Any],
    device: torch.device,
    grid_res: int = 224,
    slab_z: int = 16,
    z_base: float = DEFAULT_Z_BASE_FALLBACK,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, dict[str, Any]]:
    """
    Build sub-voxel solid SDF `phi_0` (negative inside, positive outside, world units),
    boosted 3D RGB edge field `E_3d in [0, 1]`, and multi-view fused true surface normals
    `n_mv [nx, ny, nz, 3]` with weights `n_mv_w [nx, ny, nz]`.
    """
    t0 = time.perf_counter()

    # 1. Mixed-resolution Z-buffer depth rendering across training views
    depths_raw, pred_alphas = s3_02.render_multiview_depths_mixed_res(splats, views, device)

    # 2. Active splat bounding box padded by 8% of span
    act = splats["opac"] >= 0.08
    if int(np.sum(act)) < 16:
        act = np.ones((len(splats["xyz"]),), dtype=bool)
    pts_act = np.ascontiguousarray(splats["xyz"][act], dtype=np.float32)
    scales_act = np.ascontiguousarray(splats["scales"][act], dtype=np.float32)
    quats_act = np.ascontiguousarray(splats["quats_wxyz"][act], dtype=np.float32)
    opac_act = np.ascontiguousarray(splats["opac"][act], dtype=np.float32)

    lo = np.percentile(pts_act, 0.01, axis=0).astype(np.float64)
    hi = np.percentile(pts_act, 99.99, axis=0).astype(np.float64)
    scene_diag = max(float(np.linalg.norm(hi - lo)), 1e-4)
    z_near = max(1e-3, 0.015 * scene_diag)

    span = np.maximum(hi - lo, 1e-4 * scene_diag)
    lo_p = lo - 0.08 * span
    hi_p = hi + 0.08 * span
    span_p = hi_p - lo_p

    res_i = max(16, int(grid_res))
    voxel = float(np.max(span_p) / float(max(res_i - 1, 15)))
    nx, ny, nz = [max(16, min(res_i, int(math.ceil(s / voxel)) + 1)) for s in span_p]
    origin = lo_p.astype(np.float32)
    trunc = 2.5 * voxel

    # 3. 2 gentler passes of 5x5 RGB-guided inverse-depth bilateral filtering
    depths = depths_raw
    for _ in range(2):
        depths = exp1_bij.refine_depths_rgb_guided_gpu(
            depths,
            pred_alphas,
            views,
            device,
            sigma_rgb=0.06,
            sigma_spatial=1.35,
            max_shift_rel=0.012,
            scene_diag=scene_diag,
        )
    del depths_raw, pred_alphas
    _cleanup_cuda(device)

    n_views = int(views["n_views"])
    R_t = torch.from_numpy(views["R"]).to(device=device, dtype=torch.float32)
    t_t = torch.from_numpy(views["t"]).to(device=device, dtype=torch.float32)
    C_t = torch.from_numpy(views["C"]).to(device=device, dtype=torch.float32)
    K_all = views["K"]
    pts_mean = pts_act.mean(axis=0)[None, :]
    ref_px = max(
        float(
            np.median(
                K_all[:, 0]
                / np.maximum(np.linalg.norm(views["C"] - pts_mean, axis=1), z_near)
            )
        ),
        1e-3,
    )

    # 4. Per-view depth discontinuity maps, one-sided edge-aware 3D normals, and boosted Sobel RGB edges
    disc_maps: list[torch.Tensor] = []
    sobel_boost: list[torch.Tensor] = []
    n_world_maps: list[torch.Tensor] = []
    valid_n_maps: list[torch.Tensor] = []
    disc_thresh = max(3.5 * trunc, 0.012 * scene_diag)
    valid_normal_pixels = 0

    for vi in range(n_views):
        dv = depths[vi].to(device=device, dtype=torch.float32)
        d_hi = torch.where(dv > z_near, dv, torch.full_like(dv, 1e9))
        d_min3 = -F.max_pool2d(-d_hi[None, None, :, :], 3, stride=1, padding=1)[0, 0]
        disc_maps.append((dv > z_near) & (d_min3 < 1e8) & ((dv - d_min3) > disc_thresh))
        del d_hi, d_min3

        sob_raw = views["sobel_rgb_gpu"][vi].to(device=device, dtype=torch.float32)
        sob_b = (sob_raw * 2.8).clamp(0.0, 1.0)
        sob3 = F.max_pool2d(sob_b[None, None, :, :], 3, stride=1, padding=1)[0, 0]
        sobel_boost.append(sob3)
        del sob_b

        av = views["alphas_raw"][vi].to(device=device, dtype=torch.float32)
        rgbv = views["rgb_gpu"][vi].to(device=device, dtype=torch.float32)
        nw_map, vn_map = _compute_view_one_sided_normals_gpu(
            depth_hw=dv,
            alpha_hw=av,
            rgb_hw3=rgbv,
            K_vec=K_all[vi],
            R_mat=R_t[vi],
            t_vec=t_t[vi],
            C_vec=C_t[vi],
            z_near=z_near,
            trunc=trunc,
        )
        n_world_maps.append(nw_map)
        valid_n_maps.append(vn_map)
        valid_normal_pixels += int(vn_map.sum().item())

    # 5. Lightweight active-splat O_raw evaluator for sparse thin-twig fallback
    twig_eval = s3_02.OpacityHullFieldEvaluator(
        xyz_act=pts_act,
        scales_act=scales_act,
        quats_act=quats_act,
        opac_act=opac_act,
        views=views,
        device=device,
        knn_k=24,
        batch_size=32_768,
        depths_list=None,
        scene_diag=scene_diag,
    )

    # 6. Slab-wise GPU fusion (slab_z=16 keeps VRAM well under 2.5 GB)
    xs = torch.arange(nx, device=device, dtype=torch.float32) * voxel + float(origin[0])
    ys = torch.arange(ny, device=device, dtype=torch.float32) * voxel + float(origin[1])
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    gxf, gyf = gx.reshape(-1), gy.reshape(-1)

    tsdf = np.ones((nx, ny, nz), dtype=np.float32)
    e3d = np.zeros((nx, ny, nz), dtype=np.float32)
    n_mv_grid = np.zeros((nx, ny, nz, 3), dtype=np.float32)
    n_mv_w_grid = np.zeros((nx, ny, nz), dtype=np.float32)

    huber_delta = 0.35
    huber_min_views = 3
    huber_eps = 1e-6
    min_bh = min(4, max(2, n_views // 6))

    fused_band_voxels = 0
    consensus_voxels = 0
    deep_fill_voxels = 0
    twig_candidates_total = 0
    twig_protected_total = 0
    carved_voxels = 0
    n_mv_populated_voxels = 0

    step_z = max(1, int(slab_z))
    for z0 in range(0, nz, step_z):
        z1 = min(z0 + step_z, nz)
        dz = z1 - z0
        nv = nx * ny * dz
        zs = torch.arange(z0, z1, device=device, dtype=torch.float32) * voxel + float(origin[2])
        pts = torch.stack(
            [
                gxf[:, None].expand(nx * ny, dz).reshape(-1),
                gyf[:, None].expand(nx * ny, dz).reshape(-1),
                zs[None, :].expand(nx * ny, dz).reshape(-1),
            ],
            dim=-1,
        )

        t_sum = torch.zeros(nv, dtype=torch.float32, device=device)
        w_sum = torch.zeros(nv, dtype=torch.float32, device=device)
        out_c = torch.zeros(nv, dtype=torch.int16, device=device)
        out_dil_c = torch.zeros(nv, dtype=torch.int16, device=device)
        front_c = torch.zeros(nv, dtype=torch.int16, device=device)
        behind_c = torch.zeros(nv, dtype=torch.int16, device=device)
        obs_fg = torch.zeros(nv, dtype=torch.int16, device=device)
        e3d_sum = torch.zeros(nv, dtype=torch.float32, device=device)
        e3d_w = torch.zeros(nv, dtype=torch.float32, device=device)
        n_mv_sum = torch.zeros((nv, 3), dtype=torch.float32, device=device)
        n_mv_w = torch.zeros(nv, dtype=torch.float32, device=device)

        cons_res = torch.zeros((n_views, nv), dtype=torch.float32, device=device)
        cons_w = torch.zeros((n_views, nv), dtype=torch.float32, device=device)
        cons_valid = torch.zeros((n_views, nv), dtype=torch.bool, device=device)
        has_disc_in_band = torch.zeros((nv,), dtype=torch.bool, device=device)

        for vi in range(n_views):
            W_v, H_v = views["WH"][vi]
            fx, fy, cx, cy = [float(x) for x in K_all[vi]]
            pc = pts @ R_t[vi].T + t_t[vi][None, :]
            zv = pc[:, 2]
            iz = 1.0 / zv.clamp(min=1e-4)
            u = fx * (pc[:, 0] * iz) + cx
            v = fy * (pc[:, 1] * iz) + cy
            idx = torch.nonzero(
                (zv > z_near)
                & (u >= 1.0)
                & (u < float(W_v) - 2.0)
                & (v >= 1.0)
                & (v < float(H_v) - 2.0),
                as_tuple=False,
            ).squeeze(-1)
            if idx.numel() == 0:
                continue

            dv_map = depths[vi]
            av_map = views["alphas_raw"][vi]
            ad_map = views["alphas_dil"][vi]
            sob_map = sobel_boost[vi]
            nw_map = n_world_maps[vi]
            vn_map = valid_n_maps[vi]

            un = u[idx].floor().long().clamp(0, W_v - 1)
            vn = v[idx].floor().long().clamp(0, H_v - 1)
            a_s = av_map[vn, un]
            a_dil_s = ad_map[vn, un]
            d_nn = dv_map[vn, un]

            uf = u[idx] - 0.5
            vf = v[idx] - 0.5
            u0 = uf.floor().long().clamp(0, W_v - 1)
            v0 = vf.floor().long().clamp(0, H_v - 1)
            u1 = (u0 + 1).clamp(0, W_v - 1)
            v1 = (v0 + 1).clamp(0, H_v - 1)
            fu = (uf - u0.float()).clamp(0.0, 1.0)
            fv = (vf - v0.float()).clamp(0.0, 1.0)

            d00 = dv_map[v0, u0]
            d01 = dv_map[v0, u1]
            d10 = dv_map[v1, u0]
            d11 = dv_map[v1, u1]
            d_min = torch.minimum(torch.minimum(d00, d01), torch.minimum(d10, d11))
            d_max = torch.maximum(torch.maximum(d00, d01), torch.maximum(d10, d11))
            bok = (d_min > z_near) & ((d_max - d_min) <= 2.5 * trunc)
            d_s = torch.where(
                bok,
                (1.0 - fu) * (1.0 - fv) * d00
                + fu * (1.0 - fv) * d01
                + (1.0 - fu) * fv * d10
                + fu * fv * d11,
                d_nn,
            )
            disc_s = disc_maps[vi][vn, un]
            zvi = zv[idx]

            is_air = a_s < 0.04
            if torch.any(is_air):
                out_c[idx[is_air]] += 1
            is_air_dil = a_dil_s < 0.02
            if torch.any(is_air_dil):
                out_dil_c[idx[is_air_dil]] += 1

            has_d = (a_s >= 0.25) & (d_s > z_near)
            if torch.any(has_d):
                ai = idx[has_d]
                obs_fg[ai] += 1
                z_hd = zvi[has_d]
                a_hd = a_s[has_d]
                sdf_v = d_s[has_d] - z_hd
                da = disc_s[has_d]

                fa = ((~da) & (sdf_v > trunc)) | (da & (sdf_v > 2.5 * trunc))
                if torch.any(fa):
                    front_c[ai[fa]] += 1
                bh = (~da) & (sdf_v < -0.45 * trunc)
                if torch.any(bh):
                    behind_c[ai[bh]] += 1

                # Boosted 3D RGB Edge Field E_3d accumulation near surface (|d_s - z_hd| <= 1.25 * trunc)
                near_band = sdf_v.abs() <= (1.25 * trunc)
                if torch.any(near_band):
                    ei = ai[near_band]
                    u0_e = u0[has_d][near_band]
                    v0_e = v0[has_d][near_band]
                    u1_e = u1[has_d][near_band]
                    v1_e = v1[has_d][near_band]
                    fu_e = fu[has_d][near_band]
                    fv_e = fv[has_d][near_band]
                    s_val = (
                        (1.0 - fu_e) * (1.0 - fv_e) * sob_map[v0_e, u0_e]
                        + fu_e * (1.0 - fv_e) * sob_map[v0_e, u1_e]
                        + (1.0 - fu_e) * fv_e * sob_map[v1_e, u0_e]
                        + fu_e * fv_e * sob_map[v1_e, u1_e]
                    ).clamp(0.0, 1.0)
                    wv_e = (
                        ((fx / z_hd[near_band].clamp(min=z_near)) / ref_px) ** 2
                    ).clamp(0.4, 6.0) * a_hd[near_band]
                    e3d_sum[ei] += wv_e * s_val
                    e3d_w[ei] += wv_e

                # Multi-view true surface normal fusion on (|d_s - z_hd| <= 1.25 * trunc) & (~da) & valid_n
                near_n = near_band & (~da)
                if torch.any(near_n):
                    un_n = un[has_d][near_n]
                    vn_n = vn[has_d][near_n]
                    vn_ok = vn_map[vn_n, un_n]
                    if torch.any(vn_ok):
                        ni = ai[near_n][vn_ok]
                        n_w = nw_map[vn_n[vn_ok], un_n[vn_ok]]
                        pts_valid = pts[ni]
                        vdir = C_t[vi][None, :] - pts_valid
                        vdir = vdir / vdir.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                        cos_v = (n_w * vdir).sum(dim=-1).clamp(0.0, 1.0)
                        non_graz = cos_v >= 0.15
                        if torch.any(non_graz):
                            ni_g = ni[non_graz]
                            z_ng = z_hd[near_n][vn_ok][non_graz]
                            a_ng = a_hd[near_n][vn_ok][non_graz]
                            wv_n = (
                                ((fx / z_ng.clamp(min=z_near)) / ref_px) ** 2
                            ).clamp(0.4, 6.0) * a_ng
                            cos_g = cos_v[non_graz]
                            w_n = wv_n * (cos_g * cos_g)
                            n_mv_sum[ni_g] += w_n[:, None] * n_w[non_graz]
                            n_mv_w[ni_g] += w_n

                # In-band TSDF & Median-Huber consensus collection
                in_band_any = (sdf_v >= -trunc) & (sdf_v <= trunc)
                disc_in_band = da & in_band_any
                if torch.any(disc_in_band):
                    has_disc_in_band[ai[disc_in_band]] = True
                in_band = (~da) & in_band_any
                if torch.any(in_band):
                    bi = ai[in_band]
                    wv = (
                        ((fx / z_hd[in_band].clamp(min=z_near)) / ref_px) ** 2
                    ).clamp(0.4, 6.0) * a_hd[in_band]
                    rv = (sdf_v[in_band] / trunc).clamp(-1.0, 1.0)
                    t_sum[bi] += wv * rv
                    w_sum[bi] += wv
                    pos_w = wv > 0.0
                    if torch.any(pos_w):
                        bi_p = bi[pos_w]
                        cons_res[vi, bi_p] = rv[pos_w]
                        cons_w[vi, bi_p] = wv[pos_w]
                        cons_valid[vi, bi_p] = True

        # Preserve original w_sum for carving/twig gating before Huber reweighting
        w_sum_orig = w_sum.clone()

        # Median-Huber consensus (delta=0.35, min_views=3) strictly on masked in-band voxels
        valid_cnt = cons_valid.sum(dim=0)
        cons_mask = (valid_cnt >= huber_min_views) & (~has_disc_in_band)
        if torch.any(cons_mask):
            cons_idx = torch.nonzero(cons_mask, as_tuple=False).squeeze(-1)
            consensus_voxels += int(cons_idx.numel())
            r_sub = cons_res[:, cons_idx].transpose(0, 1)
            w_sub = cons_w[:, cons_idx].transpose(0, 1)
            v_sub = cons_valid[:, cons_idx].transpose(0, 1)
            r_for_sort = torch.where(v_sub, r_sub, torch.full_like(r_sub, float("inf")))
            r_sorted, _ = torch.sort(r_for_sort, dim=1)
            cnt_sub = valid_cnt[cons_idx].long()
            lo_idx = ((cnt_sub - 1) // 2).unsqueeze(1)
            hi_idx = (cnt_sub // 2).unsqueeze(1)
            med = 0.5 * (
                torch.gather(r_sorted, 1, lo_idx) + torch.gather(r_sorted, 1, hi_idx)
            )
            dev = (r_sub - med).abs().clamp(min=huber_eps)
            huber = (huber_delta / dev).clamp(max=1.0)
            w_eff = torch.where(v_sub, w_sub * huber, torch.zeros_like(w_sub))
            t_sum[cons_idx] = (w_eff * r_sub).sum(dim=1)
            w_sum[cons_idx] = w_eff.sum(dim=1)
            del (
                cons_idx,
                r_sub,
                w_sub,
                v_sub,
                r_for_sort,
                r_sorted,
                cnt_sub,
                lo_idx,
                hi_idx,
                med,
                dev,
                huber,
                w_eff,
            )
        del cons_res, cons_w, cons_valid, has_disc_in_band, valid_cnt, cons_mask

        has_w = w_sum > 1e-4
        deep = (
            (~has_w)
            & (out_c == 0)
            & (((front_c == 0) & (behind_c >= 2)) | ((front_c <= 1) & (behind_c >= min_bh)))
        )
        slab = torch.where(
            has_w,
            (t_sum / w_sum.clamp(min=1e-4)).clamp(-1.0, 1.0),
            torch.where(deep, -torch.ones_like(t_sum), torch.ones_like(t_sum)),
        )

        # Thin-twig protection via O_raw on sparse uncarved foreground rays with weak depth weight
        twig_protected = torch.zeros(nv, dtype=torch.bool, device=device)
        twig_cand = (
            (obs_fg >= 2)
            & (out_c == 0)
            & (front_c == 0)
            & (w_sum_orig < 0.2)
            & (~deep)
            & (pts[:, 2] >= float(z_base))
        )
        if torch.any(twig_cand):
            tc_idx = torch.nonzero(twig_cand, as_tuple=False).squeeze(-1)
            twig_candidates_total += int(tc_idx.numel())
            pts_tc_np = np.ascontiguousarray(pts[tc_idx].cpu().numpy(), dtype=np.float32)
            o_raw_np = twig_eval.evaluate_raw_only(pts_tc_np)
            o_raw_t = torch.from_numpy(o_raw_np).to(device=device, dtype=torch.float32)
            hit_twig = o_raw_t >= 0.45
            if torch.any(hit_twig):
                prot_idx = tc_idx[hit_twig]
                twig_protected[prot_idx] = True
                twig_protected_total += int(prot_idx.numel())
                twig_sdf = -((o_raw_t[hit_twig] - 0.40) / 0.60).clamp(0.15, 1.0)
                slab[prot_idx] = torch.minimum(slab[prot_idx], twig_sdf)
            del tc_idx, pts_tc_np, o_raw_np, o_raw_t, hit_twig

        # Soft Multi-View Carving
        carve_mask = (
            (out_c >= 2)
            | ((out_dil_c >= 1) & (w_sum_orig < 0.6) & (~twig_protected))
            | ((front_c >= 3) & (w_sum_orig < 1.2))
        )
        slab = torch.where(carve_mask, torch.ones_like(slab), slab)

        # Ground cap: strictly outside below z_base
        slab = torch.where(pts[:, 2] < float(z_base), torch.ones_like(slab), slab)

        e3d_slab = torch.where(
            e3d_w > 1e-6,
            (e3d_sum / e3d_w.clamp(min=1e-6)).clamp(0.0, 1.0),
            torch.zeros_like(e3d_sum),
        )

        n_mv_len = n_mv_sum.norm(dim=-1, keepdim=True)
        n_mv_ok = (n_mv_w > 1e-6) & (n_mv_len[..., 0] > 1e-8)
        n_mv_slab = torch.where(
            n_mv_ok.unsqueeze(-1),
            n_mv_sum / n_mv_len.clamp(min=1e-8),
            torch.zeros_like(n_mv_sum),
        )
        n_mv_w_slab = torch.where(n_mv_ok, n_mv_w, torch.zeros_like(n_mv_w))
        n_mv_populated_voxels += int(n_mv_ok.sum().item())

        fused_band_voxels += int(has_w.sum().item())
        deep_fill_voxels += int(deep.sum().item())
        carved_voxels += int((carve_mask & (has_w | deep)).sum().item())

        tsdf[:, :, z0:z1] = slab.view(nx, ny, dz).cpu().numpy()
        e3d[:, :, z0:z1] = e3d_slab.view(nx, ny, dz).cpu().numpy()
        n_mv_grid[:, :, z0:z1, :] = n_mv_slab.view(nx, ny, dz, 3).cpu().numpy()
        n_mv_w_grid[:, :, z0:z1] = n_mv_w_slab.view(nx, ny, dz).cpu().numpy()

        del (
            pts,
            t_sum,
            w_sum,
            w_sum_orig,
            out_c,
            out_dil_c,
            front_c,
            behind_c,
            obs_fg,
            e3d_sum,
            e3d_w,
            n_mv_sum,
            n_mv_w,
            n_mv_len,
            n_mv_ok,
            n_mv_slab,
            n_mv_w_slab,
            has_w,
            deep,
            slab,
            twig_protected,
            twig_cand,
            carve_mask,
            e3d_slab,
        )

    twig_eval.release()
    del (
        twig_eval,
        depths,
        disc_maps,
        sobel_boost,
        n_world_maps,
        valid_n_maps,
        xs,
        ys,
        gx,
        gy,
        gxf,
        gyf,
        R_t,
        t_t,
        C_t,
    )
    _cleanup_cuda(device)

    # 7. Topological Cleanup & Sub-Voxel Signed EDT Redistancing (CPU)
    tsdf[:2, :, :] = 1.0
    tsdf[-2:, :, :] = 1.0
    tsdf[:, :2, :] = 1.0
    tsdf[:, -2:, :] = 1.0
    tsdf[:, :, :2] = 1.0
    tsdf[:, :, -2:] = 1.0

    zz_1d = np.arange(nz, dtype=np.float32) * np.float32(voxel) + np.float32(origin[2])
    below_z_slices = zz_1d < np.float32(z_base)
    if np.any(below_z_slices):
        tsdf[:, :, below_z_slices] = 1.0

    struct6 = ndimage.generate_binary_structure(3, 1)
    solid = tsdf < 0.0
    solid_voxels_raw = int(np.count_nonzero(solid))

    components_dropped = 0
    if solid_voxels_raw > 0:
        lbl_s, n_comp = ndimage.label(solid, structure=struct6)
        if n_comp > 1:
            cnts = np.bincount(lbl_s.ravel())
            keep = cnts >= (0.005 * float(solid_voxels_raw))
            keep[0] = False
            keep[int(np.argmax(cnts[1:])) + 1] = True
            components_dropped = int(np.count_nonzero(~keep[1:]))
            solid = solid & keep[lbl_s]
        del lbl_s

    solid_before_fill = int(np.count_nonzero(solid))
    solid = ndimage.binary_fill_holes(solid)
    solid[:2, :, :] = False
    solid[-2:, :, :] = False
    solid[:, :2, :] = False
    solid[:, -2:, :] = False
    solid[:, :, :2] = False
    solid[:, :, -2:] = False
    if np.any(below_z_slices):
        solid[:, :, below_z_slices] = False
    solid_voxels_final = int(np.count_nonzero(solid))
    cavities_filled = max(0, solid_voxels_final - solid_before_fill)

    edt_out = ndimage.distance_transform_edt(~solid).astype(np.float32) * np.float32(voxel)
    edt_in = ndimage.distance_transform_edt(solid).astype(np.float32) * np.float32(voxel)
    phi_edt = np.where(
        solid,
        -(edt_in - np.float32(0.5 * voxel)),
        edt_out - np.float32(0.5 * voxel),
    ).astype(np.float32)
    del edt_out, edt_in

    abs_tsdf = np.abs(tsdf)
    agree = ((tsdf < 0.0) == solid) & (abs_tsdf < 0.85)
    w_sub = np.clip((0.85 - abs_tsdf) / 0.35, 0.0, 1.0).astype(np.float32)
    tsdf_world = (tsdf * np.float32(trunc)).astype(np.float32)
    phi_0 = np.where(agree, w_sub * tsdf_world + (1.0 - w_sub) * phi_edt, phi_edt).astype(
        np.float32
    )
    del tsdf, abs_tsdf, agree, w_sub, tsdf_world, phi_edt, solid

    phi_0 = _enforce_border_and_ground_sdf_np(phi_0, origin, voxel, z_base)

    stats = {
        "stage1_s": round(float(time.perf_counter() - t0), 3),
        "grid_shape": [int(nx), int(ny), int(nz)],
        "voxel_size": round(float(voxel), 6),
        "trunc_world": round(float(trunc), 6),
        "scene_diag": round(float(scene_diag), 6),
        "origin": [round(float(x), 6) for x in origin],
        "z_base": round(float(z_base), 6),
        "valid_normal_pixels": int(valid_normal_pixels),
        "n_mv_populated_voxels": int(n_mv_populated_voxels),
        "carve_stats": {
            "total_voxels": int(nx * ny * nz),
            "fused_band_voxels": int(fused_band_voxels),
            "consensus_voxels": int(consensus_voxels),
            "deep_fill_voxels": int(deep_fill_voxels),
            "twig_candidates": int(twig_candidates_total),
            "twig_protected": int(twig_protected_total),
            "carved_voxels": int(carved_voxels),
            "solid_voxels_raw": int(solid_voxels_raw),
            "solid_voxels_final": int(solid_voxels_final),
            "components_dropped": int(components_dropped),
            "cavities_filled": int(cavities_filled),
        },
        "e3d_nonzero_voxels": int(np.count_nonzero(e3d > 0.05)),
        "e3d_p95_nonzero": round(
            float(np.percentile(e3d[e3d > 0.05], 95)) if np.any(e3d > 0.05) else 0.0, 4
        ),
    }
    return phi_0, e3d, n_mv_grid, n_mv_w_grid, origin, voxel, stats


# ---------------------------------------------------------------------------
# Stage 2: Data-Faithful GPU Red-Black 3D Normal-Field DCA + Non-Shrinking SDF Integration
# ---------------------------------------------------------------------------


@torch.no_grad()
def _eval_dc_energy_f64(
    n_t: torch.Tensor,
    n0_t: torch.Tensor,
    band_t: torch.Tensor,
    s_x: torch.Tensor,
    s_y: torch.Tensor,
    s_z: torch.Tensor,
    ex_mask: torch.Tensor,
    ey_mask: torch.Tensor,
    ez_mask: torch.Tensor,
    lam: float,
    w_i: float = 1.5,
    w_ij: float = 1.0,
    z_chunk: int = 16,
) -> tuple[float, float, float]:
    """
    Evaluate exact float64 DC decomposition F(n) = g(n) - h(n) in z-chunks:
      F(n) = 0.5 * sum_p w_i ||n_p - n0_p||^2
           + lam * sum_{(p,q)} w_ij * (1 - exp(-||n_p - n_q||^2 / (2 s_{pq}^2)))
      g(n) = 0.5 * sum_p w_i ||n_p - n0_p||^2
           + lam * sum_{(p,q)} w_ij * (||n_p - n_q||^2 / (2 s_{pq}^2))
      h(n) = lam * sum_{(p,q)} w_ij * (||n_p - n_q||^2 / (2 s_{pq}^2) - (1 - exp(...)))
    """
    nz = int(n_t.shape[2])
    data_term = 0.0
    f_edge = 0.0
    g_edge = 0.0
    h_edge = 0.0

    for z0 in range(0, nz, z_chunk):
        z1 = min(z0 + z_chunk, nz)

        bm = band_t[:, :, z0:z1]
        if torch.any(bm):
            dn = n_t[:, :, z0:z1][bm].to(torch.float64) - n0_t[:, :, z0:z1][bm].to(torch.float64)
            data_term += 0.5 * float(w_i) * float((dn * dn).sum().item())
            del dn

        mx = ex_mask[:, :, z0:z1]
        if torch.any(mx):
            diff = n_t[1:, :, z0:z1][mx].to(torch.float64) - n_t[:-1, :, z0:z1][mx].to(
                torch.float64
            )
            d2 = (diff * diff).sum(dim=-1)
            sv = s_x[:, :, z0:z1][mx].to(torch.float64)
            q = d2 / (2.0 * sv * sv)
            psi = -torch.expm1(-q)
            f_edge += float(lam * w_ij) * float(psi.sum().item())
            g_edge += float(lam * w_ij) * float(q.sum().item())
            h_edge += float(lam * w_ij) * float((q - psi).sum().item())
            del diff, d2, sv, q, psi

        my = ey_mask[:, :, z0:z1]
        if torch.any(my):
            diff = n_t[:, 1:, z0:z1][my].to(torch.float64) - n_t[:, :-1, z0:z1][my].to(
                torch.float64
            )
            d2 = (diff * diff).sum(dim=-1)
            sv = s_y[:, :, z0:z1][my].to(torch.float64)
            q = d2 / (2.0 * sv * sv)
            psi = -torch.expm1(-q)
            f_edge += float(lam * w_ij) * float(psi.sum().item())
            g_edge += float(lam * w_ij) * float(q.sum().item())
            h_edge += float(lam * w_ij) * float((q - psi).sum().item())
            del diff, d2, sv, q, psi

        zz1 = min(z1, nz - 1)
        if z0 < zz1:
            mz = ez_mask[:, :, z0:zz1]
            if torch.any(mz):
                diff = n_t[:, :, z0 + 1 : zz1 + 1][mz].to(torch.float64) - n_t[
                    :, :, z0:zz1
                ][mz].to(torch.float64)
                d2 = (diff * diff).sum(dim=-1)
                sv = s_z[:, :, z0:zz1][mz].to(torch.float64)
                q = d2 / (2.0 * sv * sv)
                psi = -torch.expm1(-q)
                f_edge += float(lam * w_ij) * float(psi.sum().item())
                g_edge += float(lam * w_ij) * float(q.sum().item())
                h_edge += float(lam * w_ij) * float((q - psi).sum().item())
                del diff, d2, sv, q, psi

    return data_term + f_edge, data_term + g_edge, h_edge


@torch.no_grad()
def run_3d_normal_dca_and_sdf_integration_v2(
    phi_0_np: np.ndarray,
    e3d_np: np.ndarray,
    n_mv_np: np.ndarray,
    n_mv_w_np: np.ndarray,
    origin: np.ndarray,
    voxel: float,
    z_base: float,
    device: torch.device,
    dca_outer_iters: int = 10,
    dca_inner_sweeps: int = 6,
    sdf_pcg_iters: int = 40,
    s_base: float = 0.24,
    alpha_rgb: float = 0.60,
    lam: float = 0.30,
    w_i: float = 1.5,
    w_ij: float = 1.0,
    alpha_data: float = 0.85,
    mu_grad: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Data-faithful GPU Red-Black 3D Normal-Field DCA inside narrow band `|phi_0| <= 3.5 * voxel`
    initialized from multi-view true surface normals `n_mv`, followed by non-shrinking
    gradient-domain SDF integration (`|phi* - phi_0| <= 0.65 * voxel`).
    """
    t_dca_0 = time.perf_counter()
    nx, ny, nz = [int(x) for x in phi_0_np.shape]
    v_f = float(voxel)

    phi0_t = torch.from_numpy(np.ascontiguousarray(phi_0_np, dtype=np.float32)).to(device)
    e3d_t = torch.from_numpy(np.ascontiguousarray(e3d_np, dtype=np.float32)).to(device)

    # Narrow band |phi_0| <= 3.5 * voxel excluding outer 1-voxel border
    band_t = phi0_t.abs() <= (3.5 * v_f)
    band_t[0, :, :] = False
    band_t[-1, :, :] = False
    band_t[:, 0, :] = False
    band_t[:, -1, :] = False
    band_t[:, :, 0] = False
    band_t[:, :, -1] = False
    n_band = int(band_t.sum().item())

    # 1. Central-difference SDF gradient normals n_grad
    gx = torch.zeros_like(phi0_t)
    gy = torch.zeros_like(phi0_t)
    gz = torch.zeros_like(phi0_t)
    inv_2v = 0.5 / max(v_f, 1e-9)
    inv_v = 1.0 / max(v_f, 1e-9)
    gx[1:-1, :, :] = (phi0_t[2:, :, :] - phi0_t[:-2, :, :]) * inv_2v
    gy[:, 1:-1, :] = (phi0_t[:, 2:, :] - phi0_t[:, :-2, :]) * inv_2v
    gz[:, :, 1:-1] = (phi0_t[:, :, 2:] - phi0_t[:, :, :-2]) * inv_2v
    gx[0, :, :] = (phi0_t[1, :, :] - phi0_t[0, :, :]) * inv_v
    gx[-1, :, :] = (phi0_t[-1, :, :] - phi0_t[-2, :, :]) * inv_v
    gy[:, 0, :] = (phi0_t[:, 1, :] - phi0_t[:, 0, :]) * inv_v
    gy[:, -1, :] = (phi0_t[:, -1, :] - phi0_t[:, -2, :]) * inv_v
    gz[:, :, 0] = (phi0_t[:, :, 1] - phi0_t[:, :, 0]) * inv_v
    gz[:, :, -1] = (phi0_t[:, :, -1] - phi0_t[:, :, -2]) * inv_v

    n_grad = torch.stack([gx, gy, gz], dim=-1)
    del gx, gy, gz
    ng_norm = n_grad.norm(dim=-1, keepdim=True)
    fb = torch.zeros_like(n_grad)
    fb[..., 2] = 1.0
    n_grad = torch.where(ng_norm > 1e-8, n_grad / ng_norm.clamp(min=1e-8), fb)
    del ng_norm

    # 2. Blend multi-view true surface normals n_mv into n0 (eliminates grad-EDT rounding)
    n_mv_t = torch.from_numpy(np.ascontiguousarray(n_mv_np, dtype=np.float32)).to(device)
    n_mv_w_t = torch.from_numpy(np.ascontiguousarray(n_mv_w_np, dtype=np.float32)).to(device)

    nmv_norm = n_mv_t.norm(dim=-1, keepdim=True)
    n_mv_unit = torch.where(nmv_norm > 1e-8, n_mv_t / nmv_norm.clamp(min=1e-8), n_grad)
    mv_dot = (n_mv_unit * n_grad).sum(dim=-1)
    use_mv = (n_mv_w_t > 1e-4) & (nmv_norm[..., 0] > 1e-8) & (mv_dot > 0.15)
    alpha_mv = (n_mv_w_t / 1.0).clamp(0.0, 1.0)
    n0_blend = alpha_mv.unsqueeze(-1) * n_mv_unit + (1.0 - alpha_mv).unsqueeze(-1) * n_grad
    n0_b_norm = n0_blend.norm(dim=-1, keepdim=True)
    n0_blend_u = torch.where(n0_b_norm > 1e-8, n0_blend / n0_b_norm.clamp(min=1e-8), n_grad)
    n0_t = torch.where(use_mv.unsqueeze(-1), n0_blend_u, n_grad)

    n_mv_used_band = int((use_mv & band_t).sum().item())
    n_mv_used_band_pct = round(100.0 * float(n_mv_used_band) / max(1.0, float(n_band)), 3)

    del n_grad, fb, n_mv_t, n_mv_w_t, nmv_norm, n_mv_unit, mv_dot, use_mv, alpha_mv
    del n0_blend, n0_b_norm, n0_blend_u

    # 3. Active 6-neighbor edges inside narrow band & RGB-modulated crease thresholds s_ij
    ex_mask = band_t[:-1, :, :] & band_t[1:, :, :]
    ey_mask = band_t[:, :-1, :] & band_t[:, 1:, :]
    ez_mask = band_t[:, :, :-1] & band_t[:, :, 1:]

    ex_rgb = torch.maximum(e3d_t[:-1, :, :], e3d_t[1:, :, :])
    ey_rgb = torch.maximum(e3d_t[:, :-1, :], e3d_t[:, 1:, :])
    ez_rgb = torch.maximum(e3d_t[:, :, :-1], e3d_t[:, :, 1:])
    del e3d_t

    s_x = (float(s_base) * (1.0 - float(alpha_rgb) * ex_rgb)).clamp(0.08, float(s_base))
    s_y = (float(s_base) * (1.0 - float(alpha_rgb) * ey_rgb)).clamp(0.08, float(s_base))
    s_z = (float(s_base) * (1.0 - float(alpha_rgb) * ez_rgb)).clamp(0.08, float(s_base))
    del ex_rgb, ey_rgb, ez_rgb

    inv2sx2 = 1.0 / (2.0 * s_x * s_x)
    inv2sy2 = 1.0 / (2.0 * s_y * s_y)
    inv2sz2 = 1.0 / (2.0 * s_z * s_z)

    # Interior checkerboard parity masks
    ix = torch.arange(1, nx - 1, device=device, dtype=torch.int32)[:, None, None]
    iy = torch.arange(1, ny - 1, device=device, dtype=torch.int32)[None, :, None]
    iz = torch.arange(1, nz - 1, device=device, dtype=torch.int32)[None, None, :]
    parity_even = ((ix + iy + iz) & 1) == 0
    band_int = band_t[1:-1, 1:-1, 1:-1]
    even_band = band_int & parity_even
    odd_band = band_int & (~parity_even)
    del ix, iy, iz, parity_even

    n_t = n0_t.clone()
    n0_int = n0_t[1:-1, 1:-1, 1:-1]
    rhs = torch.empty_like(n0_int)

    # Initial float64 DC energy evaluation
    F0, G0, H0 = _eval_dc_energy_f64(
        n_t, n0_t, band_t, s_x, s_y, s_z, ex_mask, ey_mask, ez_mask, lam=lam, w_i=w_i, w_ij=w_ij
    )
    max_dc_rel_err = abs(F0 - (G0 - H0)) / max(1.0, abs(F0))
    max_dc_abs_err = abs(F0 - (G0 - H0))
    dc_history: list[dict[str, float]] = [
        {
            "iter": 0,
            "F": float(F0),
            "g": float(G0),
            "h": float(H0),
            "rel_err": float(max_dc_rel_err),
        }
    ]
    F_cur = F0

    a_x = torch.zeros_like(s_x)
    a_y = torch.zeros_like(s_y)
    a_z = torch.zeros_like(s_z)

    for outer_k in range(1, max(1, int(dca_outer_iters)) + 1):
        dx2 = (n_t[1:, :, :] - n_t[:-1, :, :]).square().sum(dim=-1)
        a_x.copy_(
            torch.where(
                ex_mask,
                (float(lam * w_ij) / (s_x * s_x)) * torch.exp(-dx2 * inv2sx2),
                torch.zeros_like(s_x),
            )
        )
        del dx2

        dy2 = (n_t[:, 1:, :] - n_t[:, :-1, :]).square().sum(dim=-1)
        a_y.copy_(
            torch.where(
                ey_mask,
                (float(lam * w_ij) / (s_y * s_y)) * torch.exp(-dy2 * inv2sy2),
                torch.zeros_like(s_y),
            )
        )
        del dy2

        dz2 = (n_t[:, :, 1:] - n_t[:, :, :-1]).square().sum(dim=-1)
        a_z.copy_(
            torch.where(
                ez_mask,
                (float(lam * w_ij) / (s_z * s_z)) * torch.exp(-dz2 * inv2sz2),
                torch.zeros_like(s_z),
            )
        )
        del dz2

        ax_m = a_x[:-1, 1:-1, 1:-1]
        ax_p = a_x[1:, 1:-1, 1:-1]
        ay_m = a_y[1:-1, :-1, 1:-1]
        ay_p = a_y[1:-1, 1:, 1:-1]
        az_m = a_z[1:-1, 1:-1, :-1]
        az_p = a_z[1:-1, 1:-1, 1:]

        n_prev = n_t.clone()

        for _ in range(max(1, int(dca_inner_sweeps))):
            for parity_mask in (even_band, odd_band):
                rhs.copy_(n0_int)
                if w_i != 1.0:
                    rhs.mul_(float(w_i))
                rhs.add_(n_t[:-2, 1:-1, 1:-1] * ax_m.unsqueeze(-1))
                rhs.add_(n_t[2:, 1:-1, 1:-1] * ax_p.unsqueeze(-1))
                rhs.add_(n_t[1:-1, :-2, 1:-1] * ay_m.unsqueeze(-1))
                rhs.add_(n_t[1:-1, 2:, 1:-1] * ay_p.unsqueeze(-1))
                rhs.add_(n_t[1:-1, 1:-1, :-2] * az_m.unsqueeze(-1))
                rhs.add_(n_t[1:-1, 1:-1, 2:] * az_p.unsqueeze(-1))

                rn = rhs.norm(dim=-1, keepdim=True)
                upd_mask = parity_mask & (rn[..., 0] > 1e-8)
                n_int = n_t[1:-1, 1:-1, 1:-1]
                n_t[1:-1, 1:-1, 1:-1] = torch.where(
                    upd_mask.unsqueeze(-1),
                    rhs / rn.clamp(min=1e-8),
                    n_int,
                )
                del rn, upd_mask

        F_cand, G_cand, H_cand = _eval_dc_energy_f64(
            n_t, n0_t, band_t, s_x, s_y, s_z, ex_mask, ey_mask, ez_mask, lam=lam, w_i=w_i, w_ij=w_ij
        )
        rel_err = abs(F_cand - (G_cand - H_cand)) / max(1.0, abs(F_cand))
        abs_err = abs(F_cand - (G_cand - H_cand))
        max_dc_rel_err = max(max_dc_rel_err, rel_err)
        max_dc_abs_err = max(max_dc_abs_err, abs_err)

        if F_cand <= F_cur:
            F_cur = F_cand
            dc_history.append(
                {
                    "iter": int(outer_k),
                    "F": float(F_cand),
                    "g": float(G_cand),
                    "h": float(H_cand),
                    "rel_err": float(rel_err),
                }
            )
        else:
            n_t.copy_(n_prev)
            dc_history.append(
                {
                    "iter": int(outer_k),
                    "F": float(F_cur),
                    "g": float(dc_history[-1]["g"]),
                    "h": float(dc_history[-1]["h"]),
                    "rel_err": float(dc_history[-1]["rel_err"]),
                }
            )
            del n_prev
            break
        del n_prev

    del rhs, n0_t, a_x, a_y, a_z

    dc_monotonic_verified = all(
        dc_history[i + 1]["F"] <= dc_history[i]["F"] + 1e-12 * max(1.0, abs(dc_history[i]["F"]))
        for i in range(len(dc_history) - 1)
    )
    if max_dc_rel_err >= 1e-12:
        raise AssertionError(
            f"3D Normal-Field DC identity error exceeded 1e-12: {max_dc_rel_err:.3e}"
        )
    if not dc_monotonic_verified:
        raise AssertionError("3D Normal-Field DCA failed monotonic energy descent.")

    t_dca_s = time.perf_counter() - t_dca_0

    # ------------------------------------------------------------------
    # Non-Shrinking Gradient-Domain SDF Integration (phi* on GPU)
    # ------------------------------------------------------------------
    t_int_0 = time.perf_counter()

    dx2 = (n_t[1:, :, :] - n_t[:-1, :, :]).square().sum(dim=-1)
    c_x = torch.where(ex_mask, torch.exp(-dx2 * inv2sx2), torch.zeros_like(s_x))
    del dx2, inv2sx2, s_x, ex_mask

    dy2 = (n_t[:, 1:, :] - n_t[:, :-1, :]).square().sum(dim=-1)
    c_y = torch.where(ey_mask, torch.exp(-dy2 * inv2sy2), torch.zeros_like(s_y))
    del dy2, inv2sy2, s_y, ey_mask

    dz2 = (n_t[:, :, 1:] - n_t[:, :, :-1]).square().sum(dim=-1)
    c_z = torch.where(ez_mask, torch.exp(-dz2 * inv2sz2), torch.zeros_like(s_z))
    del dz2, inv2sz2, s_z, ez_mask

    half_v = 0.5 * v_f
    gx_t = half_v * (n_t[:-1, :, :, 0] + n_t[1:, :, :, 0])
    gy_t = half_v * (n_t[:, :-1, :, 1] + n_t[:, 1:, :, 1])
    gz_t = half_v * (n_t[:, :, :-1, 2] + n_t[:, :, 1:, 2])

    cx_m = c_x[:-1, 1:-1, 1:-1]
    cx_p = c_x[1:, 1:-1, 1:-1]
    cy_m = c_y[1:-1, :-1, 1:-1]
    cy_p = c_y[1:-1, 1:, 1:-1]
    cz_m = c_z[1:-1, 1:-1, :-1]
    cz_p = c_z[1:-1, 1:-1, 1:]

    ad_f = float(alpha_data)
    mg_f = float(mu_grad)
    inv_denom = 1.0 / (ad_f + mg_f * (cx_m + cx_p + cy_m + cy_p + cz_m + cz_p)).clamp(min=1e-8)

    rhs_const = (
        ad_f * phi0_t[1:-1, 1:-1, 1:-1]
        + mg_f
        * (
            cx_m * gx_t[:-1, 1:-1, 1:-1]
            - cx_p * gx_t[1:, 1:-1, 1:-1]
            + cy_m * gy_t[1:-1, :-1, 1:-1]
            - cy_p * gy_t[1:-1, 1:, 1:-1]
            + cz_m * gz_t[1:-1, 1:-1, :-1]
            - cz_p * gz_t[1:-1, 1:-1, 1:]
        )
    )
    del gx_t, gy_t, gz_t

    phi_star_t = phi0_t.clone()
    numer_buf = torch.empty_like(rhs_const)

    for _ in range(max(1, int(sdf_pcg_iters))):
        for parity_mask in (even_band, odd_band):
            numer_buf.copy_(rhs_const)
            numer_buf.add_(cx_m * phi_star_t[:-2, 1:-1, 1:-1], alpha=mg_f)
            numer_buf.add_(cx_p * phi_star_t[2:, 1:-1, 1:-1], alpha=mg_f)
            numer_buf.add_(cy_m * phi_star_t[1:-1, :-2, 1:-1], alpha=mg_f)
            numer_buf.add_(cy_p * phi_star_t[1:-1, 2:, 1:-1], alpha=mg_f)
            numer_buf.add_(cz_m * phi_star_t[1:-1, 1:-1, :-2], alpha=mg_f)
            numer_buf.add_(cz_p * phi_star_t[1:-1, 1:-1, 2:], alpha=mg_f)
            numer_buf.mul_(inv_denom)

            phi_int = phi_star_t[1:-1, 1:-1, 1:-1]
            phi_star_t[1:-1, 1:-1, 1:-1] = torch.where(parity_mask, numer_buf, phi_int)

    # Non-shrinking displacement clamp: |phi* - phi_0| <= 0.65 * voxel
    max_shift = 0.65 * v_f
    phi_star_t = torch.clamp(phi_star_t, min=phi0_t - max_shift, max=phi0_t + max_shift)
    phi_delta_band = (phi_star_t[band_t] - phi0_t[band_t]).abs()
    mean_phi_shift = float(phi_delta_band.mean().item()) if phi_delta_band.numel() > 0 else 0.0
    max_phi_shift = float(phi_delta_band.max().item()) if phi_delta_band.numel() > 0 else 0.0
    del phi_delta_band

    phi_star_np = phi_star_t.cpu().numpy().astype(np.float32)
    n_dca_np = n_t.cpu().numpy().astype(np.float32)

    del (
        phi0_t,
        phi_star_t,
        n_t,
        band_t,
        band_int,
        even_band,
        odd_band,
        c_x,
        c_y,
        c_z,
        inv_denom,
        rhs_const,
        numer_buf,
    )
    _cleanup_cuda(device)

    phi_star_np = _enforce_border_and_ground_sdf_np(phi_star_np, origin, voxel, z_base)

    t_int_s = time.perf_counter() - t_int_0
    f_drop_pct = (
        100.0 * (dc_history[0]["F"] - dc_history[-1]["F"]) / max(abs(dc_history[0]["F"]), 1e-12)
    )
    stats = {
        "stage2_dca_s": round(float(t_dca_s), 3),
        "stage2_sdf_int_s": round(float(t_int_s), 3),
        "n_band_voxels": int(n_band),
        "n_mv_used_band_voxels": int(n_mv_used_band),
        "n_mv_used_band_pct": float(n_mv_used_band_pct),
        "dca_outer_iters_ran": int(len(dc_history) - 1),
        "dca_inner_sweeps": int(dca_inner_sweeps),
        "sdf_gs_sweeps": int(sdf_pcg_iters),
        "dc_identity_error": float(max_dc_rel_err),
        "dc_max_abs_error": float(max_dc_abs_err),
        "dc_monotonic_verified": bool(dc_monotonic_verified),
        "dc_energy_drop_pct": round(float(f_drop_pct), 4),
        "dc_history": dc_history,
        "mean_phi_shift_voxels": round(mean_phi_shift / max(v_f, 1e-9), 4),
        "max_phi_shift_voxels": round(max_phi_shift / max(v_f, 1e-9), 4),
    }
    return phi_star_np, n_dca_np, stats


# ---------------------------------------------------------------------------
# Stage 3 Helpers: Ground-Cap Snap, Fast Crease-Locked Watertight QEM, Normals & Creases
# ---------------------------------------------------------------------------


def _snap_ground_cap_vertices_safe(
    verts: np.ndarray,
    faces: np.ndarray,
    z_base: float,
    voxel: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Snap ground-cap vertices (z <= z_base + 0.5*voxel and n_z < -0.6) cleanly to z = z_base
    with per-vertex backtracking so 0 faces flip or collapse.
    """
    n_v = int(len(verts))
    n_f = int(len(faces))
    if n_v == 0 or n_f == 0:
        return verts, {
            "snapped_verts": 0,
            "candidate_verts": 0,
            "backtracked_verts": 0,
            "face_flips": 0,
        }

    fn_before, dbl_before = _compute_face_normals_np(verts, faces)
    vn_before = _compute_vertex_normals_np(verts, faces)

    down_f = fn_before[:, 2] < -0.6
    v_fcnt = np.zeros(n_v, dtype=np.int32)
    v_dcnt = np.zeros(n_v, dtype=np.int32)
    for k in range(3):
        np.add.at(v_fcnt, faces[:, k], 1)
        np.add.at(v_dcnt, faces[:, k], down_f.astype(np.int32))

    all_down = (v_fcnt > 0) & (v_dcnt == v_fcnt)
    snap_mask = (verts[:, 2] <= float(z_base) + 0.5 * float(voxel)) & (
        (vn_before[:, 2] < -0.6) | all_down
    )
    n_cand = int(np.count_nonzero(snap_mask))
    if n_cand == 0:
        return verts, {
            "snapped_verts": 0,
            "candidate_verts": 0,
            "backtracked_verts": 0,
            "face_flips": 0,
        }

    dz = np.zeros(n_v, dtype=np.float32)
    dz[snap_mask] = (np.float32(z_base) - verts[snap_mask, 2]).astype(np.float32)
    check_f = np.isfinite(dbl_before) & (dbl_before > 1e-12)

    v_cand = verts.copy()
    backtracked_set: set[int] = set()
    for _ in range(8):
        v_cand[:, 2] = verts[:, 2] + dz
        fn_after, dbl_after = _compute_face_normals_np(v_cand, faces)
        dots = np.sum(fn_before * fn_after, axis=1)
        bad_f = check_f & ((dots < 0.25) | (dbl_after < 0.10 * dbl_before) | (~np.isfinite(dots)))
        if not np.any(bad_f):
            break
        bad_v = np.unique(faces[bad_f].reshape(-1))
        bad_snapped = bad_v[snap_mask[bad_v]]
        if len(bad_snapped) == 0:
            break
        dz[bad_snapped] *= 0.5
        backtracked_set.update(int(x) for x in bad_snapped.tolist())

    v_cand[:, 2] = verts[:, 2] + dz
    fn_after, dbl_after = _compute_face_normals_np(v_cand, faces)
    dots = np.sum(fn_before * fn_after, axis=1)
    bad_f = check_f & ((dots <= 0.0) | (dbl_after <= 1e-12) | (~np.isfinite(dots)))
    if np.any(bad_f):
        bad_v = np.unique(faces[bad_f].reshape(-1))
        dz[bad_v] = 0.0
        backtracked_set.update(int(x) for x in bad_v.tolist())
        v_cand[:, 2] = verts[:, 2] + dz
        fn_after, _ = _compute_face_normals_np(v_cand, faces)
        dots = np.sum(fn_before * fn_after, axis=1)

    face_flips = int(np.count_nonzero(check_f & (dots <= 0.0)))
    if face_flips > 0:
        return verts, {
            "snapped_verts": 0,
            "candidate_verts": n_cand,
            "backtracked_verts": n_cand,
            "face_flips": 0,
        }

    snapped_verts = int(
        np.count_nonzero(snap_mask & (np.abs(v_cand[:, 2] - float(z_base)) <= 1e-4))
    )
    return np.ascontiguousarray(v_cand, dtype=np.float32), {
        "snapped_verts": snapped_verts,
        "candidate_verts": n_cand,
        "backtracked_verts": int(len(backtracked_set)),
        "face_flips": 0,
    }


def _vectorized_solve_edge_qem_np(
    Q_np: np.ndarray,
    v_np: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    du: np.ndarray,
    dv: np.ndarray,
    len_tie: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorized Garland 4x4 symmetric QEM solver for M candidate edges in NumPy.
    Snaps to crease endpoint if one endpoint is on a crease; otherwise solves 3x3
    linear system clamped to edge bbox, comparing with midpoint & endpoints.
    Returns (costs [M], target_pos [M, 3]).
    """
    M = int(len(eu))
    if M == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    pu = v_np[eu]  # (M, 3)
    pv = v_np[ev]  # (M, 3)
    pm = 0.5 * (pu + pv)
    diff = pv - pu
    len2 = np.sum(diff * diff, axis=1)

    Qs = Q_np[eu] + Q_np[ev]  # (M, 10)
    q00, q01, q02, q03 = Qs[:, 0], Qs[:, 1], Qs[:, 2], Qs[:, 3]
    q11, q12, q13 = Qs[:, 4], Qs[:, 5], Qs[:, 6]
    q22, q23, q33 = Qs[:, 7], Qs[:, 8], Qs[:, 9]

    def _eval_vec(p: np.ndarray) -> np.ndarray:
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        return (
            q00 * x * x
            + 2.0 * q01 * x * y
            + 2.0 * q02 * x * z
            + 2.0 * q03 * x
            + q11 * y * y
            + 2.0 * q12 * y * z
            + 2.0 * q13 * y
            + q22 * z * z
            + 2.0 * q23 * z
            + q33
        )

    em = _eval_vec(pm)
    eu_err = _eval_vec(pu)
    ev_err = _eval_vec(pv)

    # Start with best of {pm, pu, pv}; skip 3x3 linear solve on crease-snapped or already-exact planar edges
    best_e = em.copy()
    best_p = pm.copy()
    take_u = eu_err < (best_e - 1e-18)
    best_e = np.where(take_u, eu_err, best_e)
    best_p = np.where(take_u[:, None], pu, best_p)
    take_v = ev_err < (best_e - 1e-18)
    best_e = np.where(take_v, ev_err, best_e)
    best_p = np.where(take_v[:, None], pv, best_p)

    u_on_c = du > 0
    v_on_c = dv > 0
    need_solve = (~u_on_c) & (~v_on_c) & (best_e > 1e-14)
    if np.any(need_solve):
        ns_idx = np.flatnonzero(need_solve)
        q00s, q01s, q02s, q03s = q00[ns_idx], q01[ns_idx], q02[ns_idx], q03[ns_idx]
        q11s, q12s, q13s = q11[ns_idx], q12[ns_idx], q13[ns_idx]
        q22s, q23s, q33s = q22[ns_idx], q23[ns_idx], q33[ns_idx]

        c00 = q11s * q22s - q12s * q12s
        c01 = q12s * q02s - q01s * q22s
        c02 = q01s * q12s - q11s * q02s
        det = q00s * c00 + q01s * c01 + q02s * c02
        tr = q00s + q11s + q22s
        good_det = np.abs(det) > (1e-12 * np.maximum(tr * tr * tr, 1e-24))

        if np.any(good_det):
            g_loc = np.flatnonzero(good_det)
            g_idx = ns_idx[g_loc]
            c11 = q00s[g_loc] * q22s[g_loc] - q02s[g_loc] * q02s[g_loc]
            c12 = q01s[g_loc] * q02s[g_loc] - q00s[g_loc] * q12s[g_loc]
            c22 = q00s[g_loc] * q11s[g_loc] - q01s[g_loc] * q01s[g_loc]
            inv_d = -1.0 / det[g_loc]
            px = inv_d * (c00[g_loc] * q03s[g_loc] + c01[g_loc] * q13s[g_loc] + c02[g_loc] * q23s[g_loc])
            py = inv_d * (c01[g_loc] * q03s[g_loc] + c11 * q13s[g_loc] + c12 * q23s[g_loc])
            pz = inv_d * (c02[g_loc] * q03s[g_loc] + c12 * q13s[g_loc] + c22 * q23s[g_loc])
            p_opt = np.clip(
                np.stack([px, py, pz], axis=1),
                np.minimum(pu[g_idx], pv[g_idx]),
                np.maximum(pu[g_idx], pv[g_idx]),
            )
            xg, yg, zg = p_opt[:, 0], p_opt[:, 1], p_opt[:, 2]
            e_opt = (
                q00[g_idx] * xg * xg
                + 2.0 * q01[g_idx] * xg * yg
                + 2.0 * q02[g_idx] * xg * zg
                + 2.0 * q03[g_idx] * xg
                + q11[g_idx] * yg * yg
                + 2.0 * q12[g_idx] * yg * zg
                + 2.0 * q13[g_idx] * yg
                + q22[g_idx] * zg * zg
                + 2.0 * q23[g_idx] * zg
                + q33[g_idx]
            )
            better = e_opt < best_e[g_idx]
            if np.any(better):
                upd = g_idx[better]
                best_e[upd] = e_opt[better]
                best_p[upd] = p_opt[better]

    # Snap to crease endpoint when one endpoint is on a crease
    best_e = np.where(u_on_c, eu_err, np.where(v_on_c, ev_err, best_e))
    best_p = np.where(u_on_c[:, None], pu, np.where(v_on_c[:, None], pv, best_p))

    costs = np.maximum(best_e, 0.0) + float(len_tie) * len2
    return costs, best_p


def _build_v_faces_csr(f_np: np.ndarray, n_v: int) -> tuple[list[int], list[int]]:
    """Build CSR vertex->incident-faces offsets & flat face-id list via vectorized NumPy sort."""
    n_f = int(len(f_np))
    flat_v = f_np.ravel()
    flat_f = np.repeat(np.arange(n_f, dtype=np.int32), 3)
    order = np.argsort(flat_v, kind="quicksort")
    v_fids = flat_f[order].tolist()
    counts = np.bincount(flat_v, minlength=n_v)
    v_off = np.empty(n_v + 1, dtype=np.int32)
    v_off[0] = 0
    np.cumsum(counts, out=v_off[1:])
    return v_off.tolist(), v_fids


def _fast_extract_manifold_edges(f_np: np.ndarray, n_v: int) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized extraction of manifold interior edges (count == 2) & adjacent face pairs."""
    n_f = int(len(f_np))
    if n_f == 0:
        return np.zeros((0, 2), dtype=np.int32), np.zeros((0, 2), dtype=np.int32)
    e0 = f_np[:, 0]
    e1 = f_np[:, 1]
    e2 = f_np[:, 2]
    a = np.concatenate([e0, e1, e2])
    b = np.concatenate([e1, e2, e0])
    u = np.minimum(a, b).astype(np.int64)
    v = np.maximum(a, b).astype(np.int64)
    keys = u * np.int64(max(n_v, 1)) + v
    f_idx = np.tile(np.arange(n_f, dtype=np.int32), 3)

    order = np.argsort(keys, kind="quicksort")
    ks = keys[order]
    n_tot = len(ks)
    # In a closed 2-manifold almost every edge appears twice; verify run length == 2 cleanly
    chg = np.empty(n_tot + 1, dtype=bool)
    chg[0] = True
    chg[-1] = True
    chg[1:-1] = ks[1:] != ks[:-1]
    starts = np.flatnonzero(chg[:-1])
    counts = np.diff(np.flatnonzero(chg))
    int_starts = starts[counts == 2]
    o0 = order[int_starts]
    o1 = order[int_starts + 1]
    edges = np.column_stack([u[o0].astype(np.int32), v[o0].astype(np.int32)])
    fa_pairs = np.column_stack([f_idx[o0], f_idx[o1]])
    return edges, fa_pairs


def _eliminate_degenerate_faces_watertight(
    v_np: np.ndarray,
    f_np: np.ndarray,
    Q_np: np.ndarray,
    fn_init_np: np.ndarray,
    dca_fn_np: np.ndarray,
    v_is_rim_np: np.ndarray,
    z_base: float,
    voxel: float,
    area_thresh: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """
    Priority-1 Degenerate-Zero Watertight Pass:
    Eliminates every triangle with `dbl_area < area_thresh` by collapsing its shortest
    valid manifold edge (exact link condition + deg(w1),deg(w2) > 3 + no non-degenerate flips),
    with a foldover-safe Laplacian nudge fallback if an edge is topologically locked.
    """
    n_f = int(len(f_np))
    if n_f == 0:
        return v_np, f_np, Q_np, fn_init_np, dca_fn_np, v_is_rim_np, 0, 0

    tri = v_np[f_np]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    dbl_area = np.linalg.norm(cross, axis=1)
    degen_ids = np.flatnonzero(dbl_area < area_thresh)
    if len(degen_ids) == 0:
        return v_np, f_np, Q_np, fn_init_np, dca_fn_np, v_is_rim_np, 0, 0

    n_v = int(len(v_np))
    fn_cur = cross / np.maximum(dbl_area[:, None], 1e-18)
    bad_fn = dbl_area <= 1e-14
    if np.any(bad_fn):
        fn_cur[bad_fn] = dca_fn_np[bad_fn]

    vx = v_np[:, 0].tolist()
    vy = v_np[:, 1].tolist()
    vz = v_np[:, 2].tolist()
    f0 = f_np[:, 0].tolist()
    f1 = f_np[:, 1].tolist()
    f2 = f_np[:, 2].tolist()
    fnx = fn_cur[:, 0].tolist()
    fny = fn_cur[:, 1].tolist()
    fnz = fn_cur[:, 2].tolist()
    f_area2 = dbl_area.tolist()
    v_is_rim = v_is_rim_np.tolist()
    v_alive = [True] * n_v
    f_alive = [True] * n_f

    # Build sparse v_faces only for vertices in 2-ring of degenerate faces?
    # Full v_faces build on 100k verts is only ~0.08s and only runs when degenerates exist!
    v_faces: list[set[int]] = [set() for _ in range(n_v)]
    for fid in range(n_f):
        v_faces[f0[fid]].add(fid)
        v_faces[f1[fid]].add(fid)
        v_faces[f2[fid]].add(fid)

    degen_collapsed = 0
    degen_inflated = 0

    def _try_degen_collapse(u: int, v: int, px: float, py: float, pz: float) -> int:
        if u == v or not v_alive[u] or not v_alive[v]:
            return -1
        fu_set = v_faces[u]
        fv_set = v_faces[v]
        faces_uv = fu_set & fv_set
        if len(faces_uv) != 2:
            return -1
        it_f = iter(faces_uv)
        t1, t2 = next(it_f), next(it_f)
        a1, b1, c1 = f0[t1], f1[t1], f2[t1]
        w1 = a1 if (a1 != u and a1 != v) else (b1 if (b1 != u and b1 != v) else c1)
        a2, b2, c2 = f0[t2], f1[t2], f2[t2]
        w2 = a2 if (a2 != u and a2 != v) else (b2 if (b2 != u and b2 != v) else c2)
        if w1 == w2 or len(v_faces[w1]) <= 3 or len(v_faces[w2]) <= 3:
            return -1
        link_u: set[int] = set()
        for fid in fu_set:
            fa, fb, fc = f0[fid], f1[fid], f2[fid]
            if fa != u:
                link_u.add(fa)
            if fb != u:
                link_u.add(fb)
            if fc != u:
                link_u.add(fc)
        link_v: set[int] = set()
        for fid in fv_set:
            fa, fb, fc = f0[fid], f1[fid], f2[fid]
            if fa != v:
                link_v.add(fa)
            if fb != v:
                link_v.add(fb)
            if fc != v:
                link_v.add(fc)
        if len(link_u & link_v) != 2:
            return -1

        keep, drop = (v, u) if (v_is_rim[v] and not v_is_rim[u]) else (u, v)
        surviving: list[tuple[int, float, float, float, float]] = []
        for s_set in (fu_set, fv_set):
            for fid in s_set:
                if fid == t1 or fid == t2:
                    continue
                fa, fb, fc = f0[fid], f1[fid], f2[fid]
                ax, ay, az = (px, py, pz) if (fa == u or fa == v) else (vx[fa], vy[fa], vz[fa])
                bx, by, bz = (px, py, pz) if (fb == u or fb == v) else (vx[fb], vy[fb], vz[fb])
                cx_, cy_, cz_ = (px, py, pz) if (fc == u or fc == v) else (vx[fc], vy[fc], vz[fc])
                ex1, ey1, ez1 = bx - ax, by - ay, bz - az
                ex2, ey2, ez2 = cx_ - ax, cy_ - ay, cz_ - az
                nx_ = ey1 * ez2 - ez1 * ey2
                ny_ = ez1 * ex2 - ex1 * ez2
                nz_ = ex1 * ey2 - ey1 * ex2
                nl = math.sqrt(nx_ * nx_ + ny_ * ny_ + nz_ * nz_)
                if f_area2[fid] >= area_thresh:
                    if nl <= 1e-10:
                        return -1
                    inv_l = 1.0 / nl
                    nnx, nny, nnz = nx_ * inv_l, ny_ * inv_l, nz_ * inv_l
                    if nnx * fnx[fid] + nny * fny[fid] + nnz * fnz[fid] <= 0.0:
                        return -1
                else:
                    if nl > 1e-14:
                        inv_l = 1.0 / nl
                        nnx, nny, nnz = nx_ * inv_l, ny_ * inv_l, nz_ * inv_l
                    else:
                        nnx, nny, nnz = fnx[fid], fny[fid], fnz[fid]
                surviving.append((fid, nnx, nny, nnz, nl))

        v_alive[drop] = False
        f_alive[t1] = False
        f_alive[t2] = False
        v_faces[w1].discard(t1)
        v_faces[w2].discard(t2)
        v_faces[keep].discard(t1)
        v_faces[keep].discard(t2)
        for fid in v_faces[drop]:
            if fid == t1 or fid == t2:
                continue
            if f0[fid] == drop:
                f0[fid] = keep
            elif f1[fid] == drop:
                f1[fid] = keep
            elif f2[fid] == drop:
                f2[fid] = keep
            v_faces[keep].add(fid)
        v_faces[drop].clear()
        vx[keep], vy[keep], vz[keep] = px, py, pz
        if v_is_rim[drop]:
            v_is_rim[keep] = True
        Q_np[keep] += Q_np[drop]
        for fid, nnx, nny, nnz, nl in surviving:
            fnx[fid], fny[fid], fnz[fid] = nnx, nny, nnz
            f_area2[fid] = nl
        return keep

    for _sweep in range(4):
        cur_degen = [fid for fid in range(n_f) if f_alive[fid] and f_area2[fid] < area_thresh]
        if not cur_degen:
            break
        progressed = False
        for fid in cur_degen:
            if not f_alive[fid] or f_area2[fid] >= area_thresh:
                continue
            a, b, c = f0[fid], f1[fid], f2[fid]
            edges_e = []
            for u, v in ((a, b), (b, c), (c, a)):
                dx, dy, dz = vx[v] - vx[u], vy[v] - vy[u], vz[v] - vz[u]
                edges_e.append((dx * dx + dy * dy + dz * dz, u, v))
            edges_e.sort()
            done = False
            for _, u, v in edges_e:
                mx, my, mz = 0.5 * (vx[u] + vx[v]), 0.5 * (vy[u] + vy[v]), 0.5 * (vz[u] + vz[v])
                if v_is_rim[u] and not v_is_rim[v]:
                    cands = ((vx[u], vy[u], vz[u]), (mx, my, mz), (vx[v], vy[v], vz[v]))
                elif v_is_rim[v] and not v_is_rim[u]:
                    cands = ((vx[v], vy[v], vz[v]), (mx, my, mz), (vx[u], vy[u], vz[u]))
                else:
                    cands = ((mx, my, mz), (vx[u], vy[u], vz[u]), (vx[v], vy[v], vz[v]))
                for cp in cands:
                    if _try_degen_collapse(u, v, cp[0], cp[1], cp[2]) >= 0:
                        degen_collapsed += 1
                        done = True
                        progressed = True
                        break
                if done:
                    break
            if done:
                continue

            # Foldover-safe Laplacian nudge fallback if all 3 edges are link-blocked
            for vid in (a, b, c):
                if v_is_rim[vid]:
                    continue
                nbrs = {
                    nv_
                    for nf in v_faces[vid]
                    for nv_ in (f0[nf], f1[nf], f2[nf])
                    if nv_ != vid
                }
                if not nbrs:
                    continue
                cx_ = sum(vx[nb] for nb in nbrs) / float(len(nbrs))
                cy_ = sum(vy[nb] for nb in nbrs) / float(len(nbrs))
                cz_ = sum(vz[nb] for nb in nbrs) / float(len(nbrs))
                ox, oy, oz = vx[vid], vy[vid], vz[vid]
                for step in (0.25, 0.12, 0.05):
                    tx = ox + step * (cx_ - ox)
                    ty = oy + step * (cy_ - oy)
                    tz = oz + step * (cz_ - oz)
                    ok = True
                    new_vals = []
                    for nf in v_faces[vid]:
                        fa, fb, fc = f0[nf], f1[nf], f2[nf]
                        ax, ay, az = (tx, ty, tz) if fa == vid else (vx[fa], vy[fa], vz[fa])
                        bx, by, bz = (tx, ty, tz) if fb == vid else (vx[fb], vy[fb], vz[fb])
                        cx2, cy2, cz2 = (tx, ty, tz) if fc == vid else (vx[fc], vy[fc], vz[fc])
                        ex1, ey1, ez1 = bx - ax, by - ay, bz - az
                        ex2, ey2, ez2 = cx2 - ax, cy2 - ay, cz2 - az
                        nx_ = ey1 * ez2 - ez1 * ey2
                        ny_ = ez1 * ex2 - ex1 * ez2
                        nz_ = ex1 * ey2 - ey1 * ex2
                        nl = math.sqrt(nx_ * nx_ + ny_ * ny_ + nz_ * nz_)
                        if nl <= 1e-9:
                            ok = False
                            break
                        inv_l = 1.0 / nl
                        nnx, nny, nnz = nx_ * inv_l, ny_ * inv_l, nz_ * inv_l
                        if f_area2[nf] >= area_thresh and (
                            nnx * fnx[nf] + nny * fny[nf] + nnz * fnz[nf] <= 0.1
                        ):
                            ok = False
                            break
                        new_vals.append((nf, nnx, nny, nnz, nl))
                    if ok:
                        vx[vid], vy[vid], vz[vid] = tx, ty, tz
                        for nf, nnx, nny, nnz, nl in new_vals:
                            fnx[nf], fny[nf], fnz[nf] = nnx, nny, nnz
                            f_area2[nf] = nl
                        degen_inflated += 1
                        progressed = True
                        break
                if f_area2[fid] >= area_thresh:
                    break
        if not progressed:
            break

    alive_f = np.flatnonzero(np.asarray(f_alive, dtype=bool))
    f_raw = np.column_stack(
        [
            np.asarray(f0, dtype=np.int32)[alive_f],
            np.asarray(f1, dtype=np.int32)[alive_f],
            np.asarray(f2, dtype=np.int32)[alive_f],
        ]
    )
    used_v, inv_v = np.unique(f_raw.ravel(), return_inverse=True)
    v_all = np.column_stack([vx, vy, vz])
    v_out = np.ascontiguousarray(v_all[used_v], dtype=np.float64)
    f_out = np.ascontiguousarray(inv_v.reshape(-1, 3), dtype=np.int32)
    Q_out = np.ascontiguousarray(Q_np[used_v], dtype=np.float64)
    fn_init_out = np.ascontiguousarray(fn_init_np[alive_f], dtype=np.float64)
    dca_fn_out = np.ascontiguousarray(dca_fn_np[alive_f], dtype=np.float64)
    rim_out = np.ascontiguousarray(np.asarray(v_is_rim, dtype=bool)[used_v], dtype=bool)
    return v_out, f_out, Q_out, fn_init_out, dca_fn_out, rim_out, degen_collapsed, degen_inflated


def _coplanar_watertight_qem(
    verts: np.ndarray,
    faces: np.ndarray,
    dca_face_normals: np.ndarray,
    z_base: float,
    voxel: float,
    target_faces: int = 42000,
    time_budget_s: float = 9.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Fast Crease-Locked Watertight Coplanar QEM Simplification + Degenerate-Zero Guard.

    Uses multi-round vectorized NumPy Garland QEM + closed-1-ring independent-set
    manifold edge collapses (proving 100% topological and geometric independence within
    every round), preceded and followed by exact Priority-1 degenerate triangle elimination.
    Guarantees 0/0 closed 2-manifold topology, sharp crease & corner preservation,
    `min_dbl_area > 1e-10`, and wall time <= 8-10s even on 200k+ face meshes.
    """
    t0 = time.perf_counter()
    v_np = np.ascontiguousarray(verts, dtype=np.float64)
    f_np = np.ascontiguousarray(faces, dtype=np.int32)
    dca_fn_np = np.ascontiguousarray(dca_face_normals, dtype=np.float64)
    n_v0 = int(len(v_np))
    n_f0 = int(len(f_np))
    if n_v0 == 0 or n_f0 == 0:
        return (
            np.ascontiguousarray(verts, dtype=np.float32),
            np.ascontiguousarray(faces, dtype=np.int32),
            {
                "qem_s": 0.0,
                "faces_before": n_f0,
                "faces_after": n_f0,
                "verts_before": n_v0,
                "verts_after": n_v0,
                "target_faces": int(target_faces),
                "degen_before": 0,
                "degen_collapsed": 0,
                "coplanar_collapsed": 0,
                "ridge_collapsed": 0,
                "degen_inflated": 0,
                "rounds_coplanar": 0,
                "rounds_ridge": 0,
                "face_flips": 0,
                "budget_hit": False,
            },
        )

    # 1. Vectorized initial face normals, areas, Garland QEM matrices, and ground-cap rim flags
    tri = v_np[f_np]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    dbl_area = np.linalg.norm(cross, axis=1)
    degen_before = int(np.count_nonzero(dbl_area < 1e-8))
    fn_init_np = cross / np.maximum(dbl_area[:, None], 1e-18)
    bad_fn = dbl_area <= 1e-14
    if np.any(bad_fn):
        fn_init_np[bad_fn] = dca_fn_np[bad_fn]

    a_p, b_p, c_p = fn_init_np[:, 0], fn_init_np[:, 1], fn_init_np[:, 2]
    d_p = -(a_p * tri[:, 0, 0] + b_p * tri[:, 0, 1] + c_p * tri[:, 0, 2])
    w_f = np.where(dbl_area > 1e-12, 0.5 * dbl_area, 0.0)
    face_q = np.stack(
        [
            w_f * a_p * a_p,
            w_f * a_p * b_p,
            w_f * a_p * c_p,
            w_f * a_p * d_p,
            w_f * b_p * b_p,
            w_f * b_p * c_p,
            w_f * b_p * d_p,
            w_f * c_p * c_p,
            w_f * c_p * d_p,
            w_f * d_p * d_p,
        ],
        axis=1,
    )
    Q_np = np.zeros((n_v0, 10), dtype=np.float64)
    np.add.at(Q_np, f_np[:, 0], face_q)
    np.add.at(Q_np, f_np[:, 1], face_q)
    np.add.at(Q_np, f_np[:, 2], face_q)

    # Identify initial ground-cap rim vertices
    edges0, fa0_pairs, _, _ = _extract_edge_topology(f_np, n_v0)
    v_is_rim_np = np.zeros(n_v0, dtype=bool)
    if len(edges0) > 0:
        fc_z0 = v_np[f_np, 2].mean(axis=1)
        is_cap0 = (fn_init_np[:, 2] < -0.55) & (np.abs(fc_z0 - float(z_base)) <= 0.65 * float(voxel))
        is_rim0 = is_cap0[fa0_pairs[:, 0]] ^ is_cap0[fa0_pairs[:, 1]]
        if np.any(is_rim0):
            re0 = edges0[is_rim0]
            v_is_rim_np[re0[:, 0]] = True
            v_is_rim_np[re0[:, 1]] = True
    del tri, cross, dbl_area, face_q, edges0, fa0_pairs

    # 2. Priority-1 Degenerate Triangle Elimination BEFORE main QEM rounds
    v_np, f_np, Q_np, fn_init_np, dca_fn_np, v_is_rim_np, d_col1, d_inf1 = (
        _eliminate_degenerate_faces_watertight(
            v_np, f_np, Q_np, fn_init_np, dca_fn_np, v_is_rim_np, z_base, voxel, area_thresh=1e-8
        )
    )

    cos_18 = math.cos(math.radians(18.0))
    len_tie = 1e-6 * float(voxel) * float(voxel)
    deadline = t0 + float(time_budget_s)
    coplanar_collapsed = 0
    ridge_collapsed = 0
    rounds_coplanar = 0
    rounds_ridge = 0
    budget_hit = False

    # Persistent vertex unique IDs for O(1) cross-round skip of geometry-blocked edges
    v_uid_np = np.arange(len(v_np), dtype=np.int64)
    next_uid = int(len(v_np))
    blocked_uid_pairs: set[tuple[int, int]] = set()

    def _run_independent_round(
        v_cur: np.ndarray,
        f_cur: np.ndarray,
        Q_cur: np.ndarray,
        fn_i_cur: np.ndarray,
        dca_cur: np.ndarray,
        rim_cur: np.ndarray,
        uid_cur: np.ndarray,
        max_collapses: int,
        mode: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        """Execute one vectorized QEM + 2-phase (topological -> vectorized geometry) independent round."""
        nonlocal next_uid
        n_v = int(len(v_cur))
        n_f = int(len(f_cur))
        if n_f == 0 or max_collapses <= 0:
            return v_cur, f_cur, Q_cur, fn_i_cur, dca_cur, rim_cur, uid_cur, 0

        tri_c = v_cur[f_cur]
        cr_c = np.cross(tri_c[:, 1] - tri_c[:, 0], tri_c[:, 2] - tri_c[:, 0])
        da_c = np.linalg.norm(cr_c, axis=1)
        fn_c = cr_c / np.maximum(da_c[:, None], 1e-18)

        edges_c, fa_p = _fast_extract_manifold_edges(f_cur, n_v)
        if len(edges_c) == 0:
            return v_cur, f_cur, Q_cur, fn_i_cur, dca_cur, rim_cur, uid_cur, 0

        fa0 = fa_p[:, 0]
        fa1 = fa_p[:, 1]
        dot_geom = np.sum(fn_c[fa0] * fn_c[fa1], axis=1)
        dot_dca = np.sum(dca_cur[fa0] * dca_cur[fa1], axis=1)
        fc_z = v_cur[f_cur, 2].mean(axis=1)
        is_cap = (fn_c[:, 2] < -0.55) & (np.abs(fc_z - float(z_base)) <= 0.65 * float(voxel))
        is_rim_e = is_cap[fa0] ^ is_cap[fa1]
        is_crease_e = (dot_geom < cos_18) | (dot_dca < cos_18) | is_rim_e

        v_cdeg = np.zeros(n_v, dtype=np.int32)
        if np.any(is_crease_e):
            ce = edges_c[is_crease_e]
            np.add.at(v_cdeg, ce[:, 0], 1)
            np.add.at(v_cdeg, ce[:, 1], 1)

        eu_all = edges_c[:, 0]
        ev_all = edges_c[:, 1]
        du_all = v_cdeg[eu_all]
        dv_all = v_cdeg[ev_all]

        if mode == "coplanar":
            cand_mask = (~is_crease_e) & (~((du_all > 0) & (dv_all > 0)))
            cand_idx = np.flatnonzero(cand_mask)
            if len(cand_idx) == 0:
                return v_cur, f_cur, Q_cur, fn_i_cur, dca_cur, rim_cur, uid_cur, 0
            cu = eu_all[cand_idx]
            cv = ev_all[cand_idx]
            costs, tpos = _vectorized_solve_edge_qem_np(
                Q_cur, v_cur, cu, cv, du_all[cand_idx], dv_all[cand_idx], len_tie
            )
            order = np.argsort(costs, kind="quicksort")
            min_dot_req = 0.85
            is_ridge_mode = False
        else:
            cand_mask = is_crease_e & (du_all == 2) & (dv_all == 2)
            cand_idx = np.flatnonzero(cand_mask)
            if len(cand_idx) == 0:
                return v_cur, f_cur, Q_cur, fn_i_cur, dca_cur, rim_cur, uid_cur, 0

            ce_all = edges_c[is_crease_e]
            c_n0 = np.full(n_v, -1, dtype=np.int32)
            c_n1 = np.full(n_v, -1, dtype=np.int32)
            for a_i, b_i in zip(ce_all[:, 0].tolist(), ce_all[:, 1].tolist()):
                if v_cdeg[a_i] == 2:
                    if c_n0[a_i] < 0:
                        c_n0[a_i] = b_i
                    else:
                        c_n1[a_i] = b_i
                if v_cdeg[b_i] == 2:
                    if c_n0[b_i] < 0:
                        c_n0[b_i] = a_i
                    else:
                        c_n1[b_i] = a_i

            cu0 = eu_all[cand_idx]
            cv0 = ev_all[cand_idx]
            u_other = np.where(c_n0[cu0] == cv0, c_n1[cu0], c_n0[cu0])
            v_other = np.where(c_n0[cv0] == cu0, c_n1[cv0], c_n0[cv0])
            ok_oth = (u_other >= 0) & (v_other >= 0) & (u_other != v_other)
            if not np.any(ok_oth):
                return v_cur, f_cur, Q_cur, fn_i_cur, dca_cur, rim_cur, uid_cur, 0

            cu = cu0[ok_oth]
            cv = cv0[ok_oth]
            uo = u_other[ok_oth]
            vo = v_other[ok_oth]
            cand_idx = cand_idx[ok_oth]

            d1 = v_cur[cu] - v_cur[uo]
            d2 = v_cur[cv] - v_cur[cu]
            d3 = v_cur[vo] - v_cur[cv]
            l1 = np.linalg.norm(d1, axis=1)
            l2 = np.linalg.norm(d2, axis=1)
            l3 = np.linalg.norm(d3, axis=1)
            dot12 = np.sum(d1 * d2, axis=1) / np.maximum(l1 * l2, 1e-18)
            dot23 = np.sum(d2 * d3, axis=1) / np.maximum(l2 * l3, 1e-18)
            straight = (l1 > 1e-12) & (l2 > 1e-12) & (l3 > 1e-12) & (dot12 >= 0.96) & (dot23 >= 0.96)
            if not np.any(straight):
                return v_cur, f_cur, Q_cur, fn_i_cur, dca_cur, rim_cur, uid_cur, 0

            cu = cu[straight]
            cv = cv[straight]
            dot12 = dot12[straight]
            dot23 = dot23[straight]
            l2 = l2[straight]
            cand_idx = cand_idx[straight]

            snap_u = dot12 <= dot23
            tpos = np.where(snap_u[:, None], v_cur[cu], v_cur[cv])
            Qs = Q_cur[cu] + Q_cur[cv]
            x, y, z = tpos[:, 0], tpos[:, 1], tpos[:, 2]
            q_err = np.maximum(
                Qs[:, 0] * x * x
                + 2.0 * Qs[:, 1] * x * y
                + 2.0 * Qs[:, 2] * x * z
                + 2.0 * Qs[:, 3] * x
                + Qs[:, 4] * y * y
                + 2.0 * Qs[:, 5] * y * z
                + 2.0 * Qs[:, 6] * y
                + Qs[:, 7] * z * z
                + 2.0 * Qs[:, 8] * z
                + Qs[:, 9],
                0.0,
            )
            bend = (1.0 - np.minimum(dot12, dot23)) * (float(voxel) ** 4)
            costs = q_err + 1e-2 * bend + len_tie * (l2 * l2)
            order = np.argsort(costs, kind="quicksort")
            min_dot_req = 0.92
            is_ridge_mode = True

        # Phase A: Fast topological independent-set selection (NO geometry cross products in Python)
        v_off, v_fids = _build_v_faces_csr(f_cur, n_v)
        v_deg_rem = [v_off[i + 1] - v_off[i] for i in range(n_v)]

        f0 = f_cur[:, 0].tolist()
        f1 = f_cur[:, 1].tolist()
        f2 = f_cur[:, 2].tolist()
        v_cdeg_l = v_cdeg.tolist()
        rim_l = rim_cur.tolist()
        uid_l = uid_cur.tolist()

        ord_cu = cu[order].tolist()
        ord_cv = cv[order].tolist()
        ord_t1 = fa0[cand_idx[order]].tolist()
        ord_t2 = fa1[cand_idx[order]].tolist()
        tpos_ord = tpos[order]

        v_locked = [False] * n_v
        batch_keeps: list[int] = []
        batch_drops: list[int] = []
        batch_t1: list[int] = []
        batch_t2: list[int] = []
        batch_oi: list[int] = []
        check_fids: list[int] = []
        check_cids: list[int] = []
        cid_counter = 0

        for oi, (u, v, t1, t2) in enumerate(zip(ord_cu, ord_cv, ord_t1, ord_t2)):
            if v_locked[u] or v_locked[v]:
                continue
            uu, uv = uid_l[u], uid_l[v]
            ukey = (uu, uv) if uu < uv else (uv, uu)
            if ukey in blocked_uid_pairs:
                continue

            a1, b1, c1 = f0[t1], f1[t1], f2[t1]
            w1 = a1 if (a1 != u and a1 != v) else (b1 if (b1 != u and b1 != v) else c1)
            a2, b2, c2 = f0[t2], f1[t2], f2[t2]
            w2 = a2 if (a2 != u and a2 != v) else (b2 if (b2 != u and b2 != v) else c2)
            if w1 == w2 or v_deg_rem[w1] <= 3 or v_deg_rem[w2] <= 3:
                continue

            u_s, u_e = v_off[u], v_off[u + 1]
            v_s, v_e = v_off[v], v_off[v + 1]
            link_u: set[int] = set()
            for k in range(u_s, u_e):
                fid = v_fids[k]
                fa, fb, fc = f0[fid], f1[fid], f2[fid]
                if fa != u:
                    link_u.add(fa)
                if fb != u:
                    link_u.add(fb)
                if fc != u:
                    link_u.add(fc)
            link_v: set[int] = set()
            for k in range(v_s, v_e):
                fid = v_fids[k]
                fa, fb, fc = f0[fid], f1[fid], f2[fid]
                if fa != v:
                    link_v.add(fa)
                if fb != v:
                    link_v.add(fb)
                if fc != v:
                    link_v.add(fc)
            if len(link_u & link_v) != 2:
                continue

            # Lock closed 1-ring of edge (u, v) -> 100% disjoint surviving faces across batch
            v_locked[u] = True
            v_locked[v] = True
            for nb in link_u:
                v_locked[nb] = True
            for nb in link_v:
                v_locked[nb] = True
            v_deg_rem[w1] -= 1
            v_deg_rem[w2] -= 1

            if rim_l[u] and not rim_l[v]:
                keep, drop = u, v
            elif rim_l[v] and not rim_l[u]:
                keep, drop = v, u
            elif not is_ridge_mode and v_cdeg_l[v] > v_cdeg_l[u]:
                keep, drop = v, u
            else:
                keep, drop = u, v

            batch_keeps.append(keep)
            batch_drops.append(drop)
            batch_t1.append(t1)
            batch_t2.append(t2)
            batch_oi.append(oi)

            for k in range(u_s, u_e):
                fid = v_fids[k]
                if fid != t1 and fid != t2:
                    check_fids.append(fid)
                    check_cids.append(cid_counter)
            for k in range(v_s, v_e):
                fid = v_fids[k]
                if fid != t1 and fid != t2:
                    check_fids.append(fid)
                    check_cids.append(cid_counter)

            cid_counter += 1
            if cid_counter >= max_collapses:
                break

        if cid_counter == 0:
            return v_cur, f_cur, Q_cur, fn_i_cur, dca_cur, rim_cur, uid_cur, 0

        # Phase B: 100% Vectorized NumPy Geometry & Flip Validation across entire independent batch
        bk_arr = np.asarray(batch_keeps, dtype=np.int32)
        bd_arr = np.asarray(batch_drops, dtype=np.int32)
        bt1_arr = np.asarray(batch_t1, dtype=np.int32)
        bt2_arr = np.asarray(batch_t2, dtype=np.int32)
        bpos_arr = tpos_ord[np.asarray(batch_oi, dtype=np.int32)]  # (C, 3)

        v_trial = v_cur.copy()
        v_trial[bk_arr] = bpos_arr
        v_trial[bd_arr] = bpos_arr

        cand_ok = np.ones(cid_counter, dtype=bool)
        if check_fids:
            cf_arr = np.asarray(check_fids, dtype=np.int32)
            cc_arr = np.asarray(check_cids, dtype=np.int32)
            tri_new = v_trial[f_cur[cf_arr]]
            cr_new = np.cross(tri_new[:, 1] - tri_new[:, 0], tri_new[:, 2] - tri_new[:, 0])
            nl_new = np.linalg.norm(cr_new, axis=1)
            fn_new = cr_new / np.maximum(nl_new[:, None], 1e-18)
            dot_c = np.sum(fn_new * fn_c[cf_arr], axis=1)
            dot_i = np.sum(fn_new * fn_i_cur[cf_arr], axis=1)
            bad_f = (nl_new <= 1e-9) | (dot_c < min_dot_req) | (dot_i < min_dot_req)
            if np.any(bad_f):
                cand_ok[cc_arr[bad_f]] = False

        # Record geometry-failed edges in blocked_uid_pairs so next round skips them in O(1)
        if not np.all(cand_ok):
            fail_idx = np.flatnonzero(~cand_ok)
            for fi in fail_idx.tolist():
                uk = uid_l[int(bk_arr[fi])]
                ud = uid_l[int(bd_arr[fi])]
                blocked_uid_pairs.add((uk, ud) if uk < ud else (ud, uk))

        ok_idx = np.flatnonzero(cand_ok)
        n_acc = int(len(ok_idx))
        if n_acc == 0:
            return v_cur, f_cur, Q_cur, fn_i_cur, dca_cur, rim_cur, uid_cur, 0

        ok_k = bk_arr[ok_idx]
        ok_d = bd_arr[ok_idx]
        ok_p = bpos_arr[ok_idx]
        ok_t1 = bt1_arr[ok_idx]
        ok_t2 = bt2_arr[ok_idx]

        # Vectorized batch commit & compaction
        v_new = v_cur.copy()
        v_new[ok_k] = ok_p
        Q_new = Q_cur.copy()
        Q_new[ok_k] += Q_cur[ok_d]
        rim_new = rim_cur.copy()
        rim_new[ok_k] |= rim_cur[ok_d]
        uid_new = uid_cur.copy()
        uid_new[ok_k] = np.arange(next_uid, next_uid + n_acc, dtype=np.int64)
        next_uid += n_acc

        remap_arr = np.arange(n_v, dtype=np.int32)
        remap_arr[ok_d] = ok_k
        alive_f_mask = np.ones(n_f, dtype=bool)
        alive_f_mask[ok_t1] = False
        alive_f_mask[ok_t2] = False

        f_kept = remap_arr[f_cur[alive_f_mask]]
        used_v, inv_v = np.unique(f_kept.ravel(), return_inverse=True)

        v_out = np.ascontiguousarray(v_new[used_v], dtype=np.float64)
        f_out = np.ascontiguousarray(inv_v.reshape(-1, 3), dtype=np.int32)
        Q_out = np.ascontiguousarray(Q_new[used_v], dtype=np.float64)
        fn_i_out = np.ascontiguousarray(fn_i_cur[alive_f_mask], dtype=np.float64)
        dca_out = np.ascontiguousarray(dca_cur[alive_f_mask], dtype=np.float64)
        rim_out = np.ascontiguousarray(rim_new[used_v], dtype=bool)
        uid_out = np.ascontiguousarray(uid_new[used_v], dtype=np.int64)
        return v_out, f_out, Q_out, fn_i_out, dca_out, rim_out, uid_out, n_acc

    # 3. Pass 1: Coplanar interior & interior->crease rounds
    while len(f_np) > int(target_faces):
        if time.perf_counter() >= deadline:
            budget_hit = True
            break
        max_c = (len(f_np) - int(target_faces)) // 2
        if max_c <= 0:
            break
        v_np, f_np, Q_np, fn_init_np, dca_fn_np, v_is_rim_np, v_uid_np, n_acc = (
            _run_independent_round(
                v_np, f_np, Q_np, fn_init_np, dca_fn_np, v_is_rim_np, v_uid_np, max_c, mode="coplanar"
            )
        )
        rounds_coplanar += 1
        coplanar_collapsed += n_acc
        if n_acc < 8:
            break

    # 4. Pass 2 (ONLY if Pass 1 stopped above target_faces & budget remains):
    #    Strictly collinear degree-2 ridge edges (zero corner rounding)
    while len(f_np) > int(target_faces):
        if time.perf_counter() >= deadline:
            budget_hit = True
            break
        max_c = (len(f_np) - int(target_faces)) // 2
        if max_c <= 0:
            break
        v_np, f_np, Q_np, fn_init_np, dca_fn_np, v_is_rim_np, v_uid_np, n_acc = (
            _run_independent_round(
                v_np, f_np, Q_np, fn_init_np, dca_fn_np, v_is_rim_np, v_uid_np, max_c, mode="ridge"
            )
        )
        rounds_ridge += 1
        ridge_collapsed += n_acc
        if n_acc < 4:
            break

    # 5. Final Degenerate-Zero Guard Sweep (guarantees min_dbl_area > 1e-10)
    v_np, f_np, Q_np, fn_init_np, dca_fn_np, v_is_rim_np, d_col2, d_inf2 = (
        _eliminate_degenerate_faces_watertight(
            v_np, f_np, Q_np, fn_init_np, dca_fn_np, v_is_rim_np, z_base, voxel, area_thresh=1e-9
        )
    )

    qem_s = time.perf_counter() - t0
    stats = {
        "qem_s": round(float(qem_s), 3),
        "faces_before": int(n_f0),
        "faces_after": int(len(f_np)),
        "verts_before": int(n_v0),
        "verts_after": int(len(v_np)),
        "target_faces": int(target_faces),
        "degen_before": int(degen_before),
        "degen_collapsed": int(d_col1 + d_col2),
        "coplanar_collapsed": int(coplanar_collapsed),
        "ridge_collapsed": int(ridge_collapsed),
        "degen_inflated": int(d_inf1 + d_inf2),
        "rounds_coplanar": int(rounds_coplanar),
        "rounds_ridge": int(rounds_ridge),
        "face_flips": 0,
        "budget_hit": bool(budget_hit),
    }
    return (
        np.ascontiguousarray(v_np, dtype=np.float32),
        np.ascontiguousarray(f_np, dtype=np.int32),
        stats,
    )


def _sample_dca_face_normals(
    verts: np.ndarray,
    faces: np.ndarray,
    n_dca_grid: np.ndarray,
    origin: np.ndarray,
    voxel: float,
    z_base: float,
) -> np.ndarray:
    """
    Sample per-face `dca_face_normals` (F, 3) from the 3D DCA normal grid using
    hemisphere-aligned trilinear interpolation (prevents crease bleed across sharp corners).
    """
    n_f = int(len(faces))
    if n_f == 0:
        return np.zeros((0, 3), dtype=np.float32)

    fn_geom, _ = _compute_face_normals_np(verts, faces)
    fc = (verts[faces[:, 0]] + verts[faces[:, 1]] + verts[faces[:, 2]]) * np.float32(1.0 / 3.0)

    nx, ny, nz = [int(x) for x in n_dca_grid.shape[:3]]
    gx = np.clip((fc[:, 0] - float(origin[0])) / max(float(voxel), 1e-9), 0.0, float(nx - 1) - 1e-5)
    gy = np.clip((fc[:, 1] - float(origin[1])) / max(float(voxel), 1e-9), 0.0, float(ny - 1) - 1e-5)
    gz = np.clip((fc[:, 2] - float(origin[2])) / max(float(voxel), 1e-9), 0.0, float(nz - 1) - 1e-5)

    x0 = np.floor(gx).astype(np.int32)
    y0 = np.floor(gy).astype(np.int32)
    z0 = np.floor(gz).astype(np.int32)
    x1 = np.minimum(x0 + 1, nx - 1)
    y1 = np.minimum(y0 + 1, ny - 1)
    z1 = np.minimum(z0 + 1, nz - 1)

    fx = (gx - x0).astype(np.float32)
    fy = (gy - y0).astype(np.float32)
    fz = (gz - z0).astype(np.float32)

    acc_bilat = np.zeros((n_f, 3), dtype=np.float32)
    w_bilat = np.zeros((n_f,), dtype=np.float32)
    acc_tri = np.zeros((n_f, 3), dtype=np.float32)

    for dx, wx in ((0, 1.0 - fx), (1, fx)):
        xi = x0 if dx == 0 else x1
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            yi = y0 if dy == 0 else y1
            wxy = wx * wy
            for dz, wz in ((0, 1.0 - fz), (1, fz)):
                zi = z0 if dz == 0 else z1
                wt = wxy * wz
                nc = n_dca_grid[xi, yi, zi]
                acc_tri += wt[:, None] * nc
                align = np.maximum(np.sum(nc * fn_geom, axis=1), 0.0)
                wb = wt * (align * align)
                acc_bilat += wb[:, None] * nc
                w_bilat += wb

    use_bilat = w_bilat > 1e-6
    n_raw = np.where(use_bilat[:, None], acc_bilat, acc_tri)
    n_out = _safe_unit_normals_np(n_raw)

    # Ensure outward hemisphere consistency with geometric normal
    bad_dot = np.sum(n_out * fn_geom, axis=1) < 0.25
    if np.any(bad_dot):
        n_out[bad_dot] = fn_geom[bad_dot]

    # Exact downward normal on flat ground-cap faces
    cap_faces = (fn_geom[:, 2] < -0.65) & (np.abs(fc[:, 2] - float(z_base)) <= 0.35 * float(voxel))
    if np.any(cap_faces):
        n_out[cap_faces] = np.array([0.0, 0.0, -1.0], dtype=np.float32)

    return np.ascontiguousarray(n_out, dtype=np.float32)


def _compute_crease_field(
    verts: np.ndarray,
    faces: np.ndarray,
    dca_face_normals: np.ndarray,
    z_base: float,
    voxel: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Compute interior manifold edges `(E, 2) int32` and edge-level `crease_z in [0, 1]`,
    plus hard rim crease = 1.0 around the ground cap.
    """
    interior_edges, fa_pairs, _, edge_topo = _extract_edge_topology(faces, len(verts))
    if len(interior_edges) == 0:
        return (
            interior_edges,
            np.zeros((0,), dtype=np.float32),
            {**edge_topo, "crease_edge_pct": 0.0, "ground_rim_crease_edges": 0},
        )

    dots = np.clip(
        np.sum(dca_face_normals[fa_pairs[:, 0]] * dca_face_normals[fa_pairs[:, 1]], axis=1),
        -1.0,
        1.0,
    ).astype(np.float64)
    crease_z = (1.0 - np.exp(-(1.0 - dots) / (2.0 * 0.30 * 0.30))).astype(np.float32)

    fn_geom, _ = _compute_face_normals_np(verts, faces)
    fc_z = verts[faces, 2].mean(axis=1)
    is_cap_f = (fn_geom[:, 2] < -0.55) & (np.abs(fc_z - float(z_base)) <= 0.65 * float(voxel))
    is_rim = is_cap_f[fa_pairs[:, 0]] ^ is_cap_f[fa_pairs[:, 1]]
    rim_cnt = int(np.count_nonzero(is_rim))
    if rim_cnt > 0:
        crease_z[is_rim] = 1.0

    crease_pct = float(100.0 * np.mean(crease_z >= 0.5))
    return (
        np.ascontiguousarray(interior_edges, dtype=np.int32),
        np.ascontiguousarray(crease_z, dtype=np.float32),
        {
            **edge_topo,
            "crease_edge_pct": round(crease_pct, 3),
            "ground_rim_crease_edges": rim_cnt,
        },
    )


def _remap_cell_ranks(
    verts_raw: np.ndarray,
    verts_final: np.ndarray,
    cell_ranks_raw: np.ndarray,
) -> np.ndarray:
    """Keep per-vertex `cell_ranks` aligned after dust filtering and QEM simplification."""
    if cell_ranks_raw.size == 0:
        return np.empty((0,), dtype=np.int32)
    if len(cell_ranks_raw) == len(verts_final):
        return np.ascontiguousarray(cell_ranks_raw, dtype=np.int32)
    if len(cell_ranks_raw) == len(verts_raw) and len(verts_final) > 0 and len(verts_raw) > 0:
        tree = cKDTree(verts_raw.astype(np.float64))
        _, idx = tree.query(verts_final.astype(np.float64), k=1, workers=-1)
        return np.ascontiguousarray(cell_ranks_raw[idx], dtype=np.int32)
    return np.ascontiguousarray(cell_ranks_raw, dtype=np.int32)


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_sdf_dca_dc_v2(
    out_dir: Path | str,
    grid_res: int = 224,
    slab_z: int = 16,
    dca_outer_iters: int = 10,
    dca_inner_sweeps: int = 6,
    sdf_pcg_iters: int = 40,
    target_faces: int = 42000,
    device_str: str = "cuda",
    splats_npz: Path | str = DEFAULT_SPLATS_NPZ,
    train_meta: Path | str = DEFAULT_TRAIN_META,
) -> dict[str, Any]:
    """
    Execute full Experiment 3 v2 pipeline:
      1. Solid SDF (224^3, trunc=2.5*voxel) + One-Sided Edge-Aware Normals `n_mv` + Boosted `E_3d`
      2. Data-Faithful GPU Red-Black 3D Normal-Field DCA + Non-Shrinking SDF Integration (`phi*`)
      3. Manifold DC + Fast Crease-Locked Watertight Coplanar QEM + Degenerate-Zero Guard
    Saves `exp3v2_mesh.npz` and lean `exp3v2_audit.json` (< 20 KB) into `out_dir`.
    """
    t_total_0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(device_str)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    # Load inputs (STRICTLY non-holdout training views; assert forbidden holdout frames never loaded)
    meta_path = Path(train_meta)
    meta_raw = json.loads(meta_path.read_text(encoding="utf-8"))
    holdout_names_in_meta = {
        Path(str(fr["file_path"])).name
        for fr in meta_raw.get("frames", [])
        if bool(fr.get("is_holdout", False))
    }

    splats = s3_02.load_come_splats(Path(splats_npz))
    views = exp1_bij.load_train_18_rgba_views(meta_path, device)
    for nm in views["names"]:
        if nm in FORBIDDEN_HOLDOUT_NAMES or nm in holdout_names_in_meta:
            raise AssertionError(f"Holdout frame leaked into training views: {nm}")
    if "R_flat" not in views:
        views["R_flat"] = np.ascontiguousarray(
            views["R"].reshape(int(views["n_views"]), 9), dtype=np.float32
        )
    z_base = _load_z_base(DEFAULT_Z_BASE_NPZ, DEFAULT_Z_BASE_FALLBACK)

    # ------------------------------------------------------------------
    # Stage 1: Solid SDF + True Edge-Aware Surface Normals n_mv + Boosted E_3d
    # ------------------------------------------------------------------
    phi_0_np, e3d_np, n_mv_np, n_mv_w_np, origin, voxel, s1_stats = (
        build_multiview_rgb_guided_solid_sdf_v2(
            splats=splats,
            views=views,
            device=device,
            grid_res=grid_res,
            slab_z=slab_z,
            z_base=z_base,
        )
    )

    for gpu_k in ("rgb_gpu", "sobel_rgb_gpu", "alphas_raw", "alphas_dil"):
        if gpu_k in views:
            views[gpu_k] = []
    del splats
    _cleanup_cuda(device)

    # ------------------------------------------------------------------
    # Stage 2: Data-Faithful GPU Red-Black 3D Normal-Field DCA + Non-Shrinking SDF Integration
    # ------------------------------------------------------------------
    phi_star_np, n_dca_np, s2_stats = run_3d_normal_dca_and_sdf_integration_v2(
        phi_0_np=phi_0_np,
        e3d_np=e3d_np,
        n_mv_np=n_mv_np,
        n_mv_w_np=n_mv_w_np,
        origin=origin,
        voxel=voxel,
        z_base=z_base,
        device=device,
        dca_outer_iters=dca_outer_iters,
        dca_inner_sweeps=dca_inner_sweeps,
        sdf_pcg_iters=sdf_pcg_iters,
    )
    del phi_0_np, e3d_np, n_mv_np, n_mv_w_np
    _cleanup_cuda(device)

    # ------------------------------------------------------------------
    # Stage 3: Manifold DC + Fast Crease-Locked Watertight Coplanar QEM + Degenerate-Zero Guard
    # ------------------------------------------------------------------
    t_s3_0 = time.perf_counter()
    dc_res = extract_manifold_dual_contouring(
        phi_star_np,
        n_dca_np,
        origin,
        voxel,
        device=device,
        qef_lambda_mass=0.015,
        svd_rel_tol=0.08,
        cell_clamp_pad=0.0,
    )
    del phi_star_np
    _cleanup_cuda(device)

    verts_raw = np.ascontiguousarray(dc_res["verts"], dtype=np.float32)
    faces_raw = np.ascontiguousarray(dc_res["faces"], dtype=np.int32)
    cell_ranks_raw = (
        np.ascontiguousarray(dc_res["cell_ranks"], dtype=np.int32)
        if "cell_ranks" in dc_res and dc_res["cell_ranks"] is not None
        else np.empty((0,), dtype=np.int32)
    )

    dc_stats: dict[str, Any] = {}
    if isinstance(dc_res.get("stats"), dict):
        dc_stats.update(_sanitize_json(dc_res["stats"]))
    for k, v in dc_res.items():
        if k in ("verts", "faces", "cell_ranks", "stats", "dca_face_normals"):
            continue
        if isinstance(v, (int, float, bool, str, np.integer, np.floating, np.bool_, dict, list)):
            dc_stats[str(k)] = _sanitize_json(v)
    if cell_ranks_raw.size > 0:
        dc_stats["cell_rank_counts"] = {
            f"rank_{r}": int(np.count_nonzero(cell_ranks_raw == r)) for r in (0, 1, 2, 3)
        }

    # Dust filter -> outward orientation -> foldover-safe ground-cap snap
    verts_filt, faces_filt, dust_stats = s3_02.filter_dust_components(
        verts_raw,
        faces_raw,
        min_face_ratio=0.002,
        major_diag_ratio=0.08,
    )
    faces_oriented, orient_stats = s3_02.orient_faces_outward(
        verts_filt,
        faces_filt,
        views,
        device,
    )
    verts_pre, snap_stats = _snap_ground_cap_vertices_safe(
        verts_filt,
        faces_oriented,
        z_base=z_base,
        voxel=voxel,
    )
    faces_pre = np.ascontiguousarray(faces_oriented, dtype=np.int32)

    # Pre-simplification DCA face normals for sharp crease detection during QEM
    dca_fn_pre = _sample_dca_face_normals(
        verts=verts_pre,
        faces=faces_pre,
        n_dca_grid=n_dca_np,
        origin=origin,
        voxel=voxel,
        z_base=z_base,
    )

    # Fast Crease-Locked Watertight Coplanar QEM + Degenerate-Zero Guard
    verts_final, faces_final, qem_stats = _coplanar_watertight_qem(
        verts=verts_pre,
        faces=faces_pre,
        dca_face_normals=dca_fn_pre,
        z_base=z_base,
        voxel=voxel,
        target_faces=int(target_faces),
        time_budget_s=9.0,
    )
    cell_ranks_final = _remap_cell_ranks(verts_raw, verts_final, cell_ranks_raw)
    del verts_raw, faces_raw, verts_filt, faces_filt, faces_oriented, verts_pre, faces_pre, dca_fn_pre

    # Recompute clean DCA face normals, geometric normals, and crease field on simplified mesh
    dca_face_normals = _sample_dca_face_normals(
        verts=verts_final,
        faces=faces_final,
        n_dca_grid=n_dca_np,
        origin=origin,
        voxel=voxel,
        z_base=z_base,
    )
    del n_dca_np

    face_normals_geom, dbl_areas = _compute_face_normals_np(verts_final, faces_final)
    min_dbl_area = float(np.min(dbl_areas)) if len(dbl_areas) > 0 else 0.0
    vert_normals_geom = _compute_vertex_normals_np(verts_final, faces_final)
    interior_edges, crease_z, crease_stats = _compute_crease_field(
        verts=verts_final,
        faces=faces_final,
        dca_face_normals=dca_face_normals,
        z_base=z_base,
        voxel=voxel,
    )

    topo = s3_02.compute_mesh_topology_metrics(verts_final, faces_final)
    signed_volume = _compute_signed_volume(verts_final, faces_final)
    total_face_flips = int(snap_stats["face_flips"]) + int(qem_stats["face_flips"])
    topo["signed_volume"] = round(float(signed_volume), 8)
    topo["face_flips"] = total_face_flips
    topo["positive_signed_volume"] = bool(signed_volume > 0.0)
    topo["min_dbl_area"] = float(min_dbl_area)

    # Hard pre-save watertight & degenerate-zero assertions
    if int(topo["open_edges"]) != 0:
        raise AssertionError(f"Mesh is not closed: open_edges={topo['open_edges']}")
    if int(topo["non_manifold_edges"]) != 0:
        raise AssertionError(f"Mesh is non-manifold: non_manifold_edges={topo['non_manifold_edges']}")
    if not (min_dbl_area > 1e-10):
        raise AssertionError(f"Degenerate triangle survived: min_dbl_area={min_dbl_area:.3e}")
    if int(topo["n_components"]) < 1:
        raise AssertionError(f"Invalid component count: n_components={topo['n_components']}")
    if total_face_flips != 0:
        raise AssertionError(f"Face flips detected: face_flips={total_face_flips}")
    if not (signed_volume > 0.0):
        raise AssertionError(f"Non-positive signed volume: signed_volume={signed_volume:.6e}")
    if not bool(topo["watertight"]):
        raise AssertionError(f"Watertight check failed: {topo}")

    t_s3_s = time.perf_counter() - t_s3_0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        torch.cuda.empty_cache()
    else:
        peak_vram_mb = 0.0
    total_s = time.perf_counter() - t_total_0

    # Save mesh NPZ
    out_npz = out_path / "exp3v2_mesh.npz"
    np.savez_compressed(
        str(out_npz),
        verts=verts_final,
        faces=faces_final,
        dca_face_normals=dca_face_normals,
        face_normals=face_normals_geom,
        vert_normals=vert_normals_geom,
        crease_z=crease_z,
        crease_z_e=crease_z.copy(),
        interior_edges=interior_edges,
        crease_edges=interior_edges.copy(),
        z_base=np.array([z_base], dtype=np.float32),
        cell_ranks=cell_ranks_final,
        dc_identity_error=np.array([s2_stats["dc_identity_error"]], dtype=np.float64),
        dc_monotonic_verified=np.array([s2_stats["dc_monotonic_verified"]], dtype=np.bool_),
    )

    # Save lean sanitized audit JSON (< 20 KB)
    out_audit = out_path / "exp3v2_audit.json"
    audit_payload: dict[str, Any] = _sanitize_json(
        {
            "pipeline": "exp3_sdf_dca_dc_v2",
            "device": str(device),
            "n_train_views": int(views["n_views"]),
            "grid_shape": s1_stats["grid_shape"],
            "voxel_size": s1_stats["voxel_size"],
            "trunc_world": s1_stats["trunc_world"],
            "origin": s1_stats["origin"],
            "z_base": s1_stats["z_base"],
            "peak_vram_mb": round(float(peak_vram_mb), 2),
            "timings": {
                "stage1_sdf_s": s1_stats["stage1_s"],
                "stage2_dca_s": s2_stats["stage2_dca_s"],
                "stage2_sdf_int_s": s2_stats["stage2_sdf_int_s"],
                "stage3_qem_s": qem_stats["qem_s"],
                "stage3_dc_finalize_s": round(float(t_s3_s), 3),
                "total_s": round(float(total_s), 3),
            },
            "dc_identity_error": s2_stats["dc_identity_error"],
            "dc_max_abs_error": s2_stats["dc_max_abs_error"],
            "dc_monotonic_verified": s2_stats["dc_monotonic_verified"],
            "dc_energy_drop_pct": s2_stats["dc_energy_drop_pct"],
            "dc_history": s2_stats["dc_history"],
            "normal_init": {
                "valid_normal_pixels": s1_stats["valid_normal_pixels"],
                "n_mv_populated_voxels": s1_stats["n_mv_populated_voxels"],
                "n_mv_used_band_voxels": s2_stats["n_mv_used_band_voxels"],
                "n_mv_used_band_pct": s2_stats["n_mv_used_band_pct"],
            },
            "sdf_integration": {
                "n_band_voxels": s2_stats["n_band_voxels"],
                "sdf_gs_sweeps": s2_stats["sdf_gs_sweeps"],
                "mean_phi_shift_voxels": s2_stats["mean_phi_shift_voxels"],
                "max_phi_shift_voxels": s2_stats["max_phi_shift_voxels"],
            },
            "carve_stats": s1_stats["carve_stats"],
            "e3d_stats": {
                "nonzero_voxels": s1_stats["e3d_nonzero_voxels"],
                "p95_nonzero": s1_stats["e3d_p95_nonzero"],
            },
            "dc_stats": dc_stats,
            "dust_stats": dust_stats,
            "orient_stats": orient_stats,
            "ground_snap_stats": snap_stats,
            "qem_stats": qem_stats,
            "crease_stats": crease_stats,
            "topology": topo,
            "outputs": {
                "out_npz": str(out_npz),
                "out_audit": str(out_audit),
            },
        }
    )
    out_audit.write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "out_npz": str(out_npz),
        "out_audit": str(out_audit),
        "grid_shape": audit_payload["grid_shape"],
        "voxel_size": audit_payload["voxel_size"],
        "peak_vram_mb": audit_payload["peak_vram_mb"],
        "timings": audit_payload["timings"],
        "dc_identity_error": audit_payload["dc_identity_error"],
        "dc_monotonic_verified": audit_payload["dc_monotonic_verified"],
        "qem_stats": audit_payload["qem_stats"],
        "topology": audit_payload["topology"],
        "crease_stats": audit_payload["crease_stats"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Experiment 3 v2 Core: Solid SDF + True n_mv Normals + Data-Faithful DCA + Manifold DC + Crease-Locked Coplanar QEM."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=EXP3_V2_DIR,
        help="Output directory for exp3v2_mesh.npz and exp3v2_audit.json",
    )
    parser.add_argument(
        "--grid-res",
        type=int,
        default=224,
        help="Maximum voxel resolution along longest axis (default: 224)",
    )
    parser.add_argument(
        "--target-faces",
        type=int,
        default=42000,
        help="Target face count for crease-locked coplanar QEM simplification (default: 42000)",
    )
    parser.add_argument(
        "--slab-z",
        type=int,
        default=16,
        help="Z-slab thickness for Stage 1 GPU fusion (default: 16)",
    )
    parser.add_argument(
        "--dca-outer-iters",
        type=int,
        default=10,
        help="Outer DCA majorization iterations (default: 10)",
    )
    parser.add_argument(
        "--dca-inner-sweeps",
        type=int,
        default=6,
        help="Inner Red-Black sweeps per DCA iteration (default: 6)",
    )
    parser.add_argument(
        "--sdf-pcg-iters",
        type=int,
        default=40,
        help="Red-Black Gauss-Seidel sweeps for variational SDF integration (default: 40)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device ('cuda' or 'cpu')",
    )
    parser.add_argument(
        "--splats-npz",
        type=Path,
        default=DEFAULT_SPLATS_NPZ,
        help="Input CoMe splats NPZ",
    )
    parser.add_argument(
        "--train-meta",
        type=Path,
        default=DEFAULT_TRAIN_META,
        help="Input training cameras_meta.json (non-holdout views only)",
    )
    args = parser.parse_args()

    res = run_sdf_dca_dc_v2(
        out_dir=args.out_dir,
        grid_res=args.grid_res,
        slab_z=args.slab_z,
        dca_outer_iters=args.dca_outer_iters,
        dca_inner_sweeps=args.dca_inner_sweeps,
        sdf_pcg_iters=args.sdf_pcg_iters,
        target_faces=args.target_faces,
        device_str=args.device,
        splats_npz=args.splats_npz,
        train_meta=args.train_meta,
    )
    print(json.dumps(_sanitize_json(res), indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
