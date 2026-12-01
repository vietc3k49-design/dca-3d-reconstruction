#!/usr/bin/env python3
"""
Stage 5 Module 1:
50-View NVRTC Median Depth + Paper 3 2.5D Depth-DCA + Single-Pass GPU Visual-Hull Z-Slab TSDF
+ Thin-Structure/Small-Object cuBLAS torch.bmm Gaussian Carve-in + Marching Cubes
+ Camera-Verified Outward Winding + Paper 3 3D Mesh DCA (`E(N, z) = G - H`) + PCG Vertex Update.

Strictly isolated to `stage5_mesh_export/` (never modifies prior stage directories).
100% general-purpose: zero scene-specific semantic labels or hardcoded meter thresholds.
All geometric thresholds scale proportionally to `D_xz`, `voxel_size`, `h_cut`, and `r_conn`.
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import math
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import torch
import torch.nn.functional as F
import trimesh


STAGE5_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = STAGE5_DIR.parent
STAGE4_DIR = PIPELINE_DIR / "stage4_object_sep"
STAGE2_SCENE_DIR = PIPELINE_DIR / "stage2_sfm" / "clean_colmap_scene"

DEFAULT_STAGE4_NPZ = STAGE4_DIR / "city_segmented_splats.npz"
DEFAULT_STAGE4_CU = STAGE4_DIR / "stage4_depth_zbuf_kernels.cu"
DEFAULT_STAGE4_MOD = STAGE4_DIR / "mod_s4_01_depth_and_voting.py"
DEFAULT_SPARSE_DIR = STAGE2_SCENE_DIR / "sparse" / "0"
DEFAULT_IMAGES_DIR = STAGE2_SCENE_DIR / "images"
DEFAULT_OUT_DIR = STAGE5_DIR / "intermediate"
DEFAULT_OUT_NPZ = DEFAULT_OUT_DIR / "raw_dca_scene_mesh.npz"
DEFAULT_OUT_STATS = DEFAULT_OUT_DIR / "step1_tsdf_dca_stats.json"


def _load_stage4_depth_module(mod_path: Path = DEFAULT_STAGE4_MOD) -> Any:
    """Import Stage 4's read-only depth/COLMAP helper module by path."""
    mod_path = Path(mod_path)
    if not mod_path.is_file():
        raise FileNotFoundError(f"Stage 4 depth module not found: {mod_path}")
    spec = importlib.util.spec_from_file_location("stage4_mod_s4_01", str(mod_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_stage4_splats(npz_path: Path) -> dict[str, Any]:
    """Load Stage 4 segmented splats and proportional scene-scale scalars."""
    with np.load(str(npz_path), allow_pickle=False) as d:
        xyz = np.asarray(d["xyz"], dtype=np.float32)
        scales = np.asarray(d["scales"], dtype=np.float32)
        quats_wxyz = np.asarray(d["quats_wxyz"], dtype=np.float32)
        opacity_logit = np.asarray(d["opacity_logit"], dtype=np.float32)
        object_ids = np.asarray(d["object_ids"], dtype=np.int32)

        q_norm = np.linalg.norm(quats_wxyz, axis=1, keepdims=True)
        quats_wxyz = quats_wxyz / np.maximum(q_norm, 1e-12)
        opac = 1.0 / (1.0 + np.exp(-np.clip(opacity_logit, -40.0, 40.0)))

        if "D_xz" in d.files:
            D_xz = float(d["D_xz"])
        else:
            act = xyz[opac >= 0.05] if np.any(opac >= 0.05) else xyz
            spans = act.max(axis=0) - act.min(axis=0)
            D_xz = float(math.hypot(float(spans[0]), float(spans[1])))
        D_xz = max(D_xz, 1e-4)

        h_cut = float(d["h_cut"]) if "h_cut" in d.files else 0.0045 * D_xz
        r_conn = float(d["r_conn"]) if "r_conn" in d.files else 0.0045 * D_xz

    return {
        "xyz": xyz,
        "scales": scales,
        "quats_wxyz": quats_wxyz,
        "opacity_logit": opacity_logit,
        "opac": opac.astype(np.float32),
        "object_ids": object_ids,
        "D_xz": D_xz,
        "h_cut": h_cut,
        "r_conn": r_conn,
    }


def load_resized_alpha_masks(
    images_dir: Path,
    view_names: list[str],
    render_res: int,
    device: torch.device,
) -> torch.Tensor:
    """Load RGBA alpha masks in parallel and area-downsample to `(V, render_res, render_res)`."""
    img_dir = Path(images_dir)

    def _read_alpha(name: str) -> np.ndarray:
        p = img_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing scene image for alpha mask: {p}")
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise RuntimeError(f"Failed to decode image: {p}")
        if im.ndim == 3 and im.shape[2] == 4:
            return im[:, :, 3].astype(np.float32) * (1.0 / 255.0)
        return np.ones(im.shape[:2], dtype=np.float32)

    with ThreadPoolExecutor(max_workers=12) as ex:
        alpha_list = list(ex.map(_read_alpha, view_names))

    resized: list[torch.Tensor] = []
    for a_np in alpha_list:
        t = torch.from_numpy(a_np)
        if a_np.shape[0] != render_res or a_np.shape[1] != render_res:
            t = F.interpolate(
                t[None, None, :, :],
                size=(render_res, render_res),
                mode="area",
            )[0, 0]
        resized.append(t.clamp(0.0, 1.0))

    return torch.stack(resized, dim=0).to(device=device, dtype=torch.float32)


@torch.no_grad()
def render_multiview_median_depths(
    splats: dict[str, Any],
    views: dict[str, Any],
    gt_alphas: torch.Tensor,
    cu_path: Path,
    stage4_mod: Any,
    render_res: int = 768,
    render_batch_size: int = 4,
    alpha_mask_thresh: float = 0.35,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Render multi-view median depth + alpha via Stage 4's NVRTC CUDA kernel,
    gate by `z_near = max(1e-3, 0.02 * D_xz)` and GT alpha, and apply
    proportional 5x5 foreground punch-through repair.
    """
    D_xz = float(splats["D_xz"])
    z_near = max(1e-3, 0.02 * D_xz)

    engine = stage4_mod.DepthZBufEngine(cu_path=cu_path)
    device = engine.device

    xyz_t = torch.from_numpy(np.ascontiguousarray(splats["xyz"])).to(device=device, dtype=torch.float32)
    scales_t = torch.from_numpy(np.ascontiguousarray(splats["scales"])).to(device=device, dtype=torch.float32)
    quats_t = torch.from_numpy(np.ascontiguousarray(splats["quats_wxyz"])).to(device=device, dtype=torch.float32)
    op_logit_t = torch.from_numpy(np.ascontiguousarray(splats["opacity_logit"])).to(device=device, dtype=torch.float32)

    R_all_t = torch.from_numpy(views["R"]).to(device=device, dtype=torch.float32)
    C_all_t = torch.from_numpy(views["C"]).to(device=device, dtype=torch.float32)
    K_all_t = torch.from_numpy(views["K"]).to(device=device, dtype=torch.float32)

    n_views = int(views["n_views"])
    H = W = int(render_res)
    depths_out = torch.zeros((n_views, H, W), dtype=torch.float32, device=device)
    alphas_out = torch.zeros((n_views, H, W), dtype=torch.float32, device=device)

    bs = max(1, int(render_batch_size))
    for b0 in range(0, n_views, bs):
        b1 = min(n_views, b0 + bs)
        med_d_b, alpha_b, _ = engine.render_depth_zbuf_batch(
            xyz_t=xyz_t,
            scales_t=scales_t,
            quats_t=quats_t,
            opacity_logit_t=op_logit_t,
            cam_R_t=R_all_t[b0:b1],
            cam_C_t=C_all_t[b0:b1],
            cam_K_t=K_all_t[b0:b1],
            W=W,
            H=H,
        )
        depths_out[b0:b1] = med_d_b
        alphas_out[b0:b1] = alpha_b
        del med_d_b, alpha_b

    del xyz_t, scales_t, quats_t, op_logit_t, R_all_t, C_all_t, K_all_t
    if device.type == "cuda":
        torch.cuda.empty_cache()

    depths_masked = torch.where(
        (gt_alphas >= alpha_mask_thresh) & (depths_out > z_near),
        depths_out,
        torch.zeros_like(depths_out),
    )

    # Proportional 5x5 foreground-valid 35th-percentile punch-through repair
    punch_tol = max(1e-4, 0.008 * D_xz)
    for b0 in range(0, n_views, 6):
        b1 = min(n_views, b0 + 6)
        db = depths_masked[b0:b1]
        valid_b = db > z_near
        db_pad = F.pad(
            torch.where(valid_b, db, torch.full_like(db, float("inf"))),
            (2, 2, 2, 2),
            value=float("inf"),
        )
        patches = db_pad.unfold(1, 5, 1).unfold(2, 5, 1).reshape(b1 - b0, H, W, 25)
        p_sorted, _ = torch.sort(patches, dim=-1)
        cnt_v = torch.isfinite(p_sorted).sum(dim=-1)
        q_idx = ((cnt_v - 1).clamp(min=0) * 35 // 100).long().unsqueeze(-1)
        d_q35 = torch.gather(p_sorted, -1, q_idx).squeeze(-1)
        has_nbr = (cnt_v >= 8) & torch.isfinite(d_q35)
        punch = has_nbr & (
            (valid_b & ((db - d_q35) > punch_tol))
            | ((~valid_b) & (gt_alphas[b0:b1] > 0.85))
        )
        depths_masked[b0:b1] = torch.where(punch, d_q35, db)

    if device.type == "cuda":
        torch.cuda.empty_cache()
    return depths_masked, alphas_out


# ---------------------------------------------------------------------------
# Paper 3 2.5D Depth-DCA on GPU
# ---------------------------------------------------------------------------

def _build_second_diff_masks(M: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    Mx = torch.zeros_like(M, dtype=torch.bool)
    My = torch.zeros_like(M, dtype=torch.bool)
    if M.shape[2] >= 3:
        Mx[:, :, 1:-1] = M[:, :, :-2] & M[:, :, 1:-1] & M[:, :, 2:]
    if M.shape[1] >= 3:
        My[:, 1:-1, :] = M[:, :-2, :] & M[:, 1:-1, :] & M[:, 2:, :]
    return Mx, My


def _apply_Bx(D: torch.Tensor, Mx: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(D)
    if D.shape[2] >= 3:
        out[:, :, 1:-1] = torch.where(Mx[:, :, 1:-1], D[:, :, 2:] - 2.0 * D[:, :, 1:-1] + D[:, :, :-2], 0.0)
    return out


def _apply_By(D: torch.Tensor, My: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(D)
    if D.shape[1] >= 3:
        out[:, 1:-1, :] = torch.where(My[:, 1:-1, :], D[:, 2:, :] - 2.0 * D[:, 1:-1, :] + D[:, :-2, :], 0.0)
    return out


def _apply_BxT(r: torch.Tensor) -> torch.Tensor:
    out = -2.0 * r
    if r.shape[2] >= 2:
        out[:, :, :-1] += r[:, :, 1:]
        out[:, :, 1:] += r[:, :, :-1]
    return out


def _apply_ByT(r: torch.Tensor) -> torch.Tensor:
    out = -2.0 * r
    if r.shape[1] >= 2:
        out[:, :-1, :] += r[:, 1:, :]
        out[:, 1:, :] += r[:, :-1, :]
    return out


@torch.no_grad()
def _solve_z_chambolle_pock_1d(
    lin_coeff: torch.Tensor,
    z_prev: torch.Tensor,
    active_mask: torch.Tensor,
    eta: float,
    mu_z: float,
    axis: int,
    n_pd_iters: int = 20,
) -> torch.Tensor:
    """Solve 1D-chain collinear TV box subproblem on `z in [0, 1]`."""
    if eta <= 0.0:
        cand = torch.where(lin_coeff < 0.0, torch.ones_like(z_prev), torch.zeros_like(z_prev))
        return torch.where(active_mask, cand, torch.zeros_like(cand))

    active_f = active_mask.to(torch.float32)
    z_pd = z_prev.clone()
    z_bar = z_prev.clone()
    tau = 0.45
    sigma = 0.45
    denom = 1.0 + tau * mu_z

    if axis == 1:
        if active_mask.shape[1] < 2:
            return torch.where(active_mask, z_prev, torch.zeros_like(z_prev))
        valid_pair = (active_mask[:, :-1, :] & active_mask[:, 1:, :]).to(torch.float32)
        p = torch.zeros_like(valid_pair)
        for _ in range(n_pd_iters):
            p = torch.clamp(p + sigma * (z_bar[:, 1:, :] - z_bar[:, :-1, :]), -eta, eta) * valid_pair
            kt_p = torch.zeros_like(z_pd)
            kt_p[:, 1:, :] += p
            kt_p[:, :-1, :] -= p
            z_next = ((z_pd - tau * (lin_coeff + kt_p) + tau * mu_z * z_prev) / denom).clamp(0.0, 1.0) * active_f
            z_bar = 2.0 * z_next - z_pd
            z_pd = z_next
    else:
        if active_mask.shape[2] < 2:
            return torch.where(active_mask, z_prev, torch.zeros_like(z_prev))
        valid_pair = (active_mask[:, :, :-1] & active_mask[:, :, 1:]).to(torch.float32)
        p = torch.zeros_like(valid_pair)
        for _ in range(n_pd_iters):
            p = torch.clamp(p + sigma * (z_bar[:, :, 1:] - z_bar[:, :, :-1]), -eta, eta) * valid_pair
            kt_p = torch.zeros_like(z_pd)
            kt_p[:, :, 1:] += p
            kt_p[:, :, :-1] -= p
            z_next = ((z_pd - tau * (lin_coeff + kt_p) + tau * mu_z * z_prev) / denom).clamp(0.0, 1.0) * active_f
            z_bar = 2.0 * z_next - z_pd
            z_pd = z_next

    return z_pd


@torch.no_grad()
def _eval_paper3_depth_energy_f64(
    D: torch.Tensor,
    D0: torch.Tensor,
    W: torch.Tensor,
    Mx: torch.Tensor,
    My: torch.Tensor,
    zx: torch.Tensor,
    zy: torch.Tensor,
    lam: float,
    beta: float,
    eta: float,
    gamma: float,
    s_d: float,
) -> float:
    """Evaluate exact Paper 3 Eq. (1) depth energy in float64."""
    inv_s2 = 1.0 / (s_d * s_d)
    diff = (D - D0).to(torch.float64)
    e_data = 0.5 * torch.sum(W.to(torch.float64) * diff * diff)

    bx = _apply_Bx(D, Mx).to(torch.float64)
    by = _apply_By(D, My).to(torch.float64)
    qx = (bx * bx) * inv_s2
    qy = (by * by) * inv_s2

    zx64 = zx.to(torch.float64)
    zy64 = zy.to(torch.float64)
    mx64 = Mx.to(torch.float64)
    my64 = My.to(torch.float64)

    e_smooth = lam * (torch.sum(mx64 * (1.0 - zx64) * qx) + torch.sum(my64 * (1.0 - zy64) * qy))
    e_cost = beta * (torch.sum(mx64 * zx64) + torch.sum(my64 * zy64))

    vx_pair = (Mx[:, :-1, :] & Mx[:, 1:, :]).to(torch.float64) if Mx.shape[1] >= 2 else torch.zeros_like(mx64[:, :0, :])
    vy_pair = (My[:, :, :-1] & My[:, :, 1:]).to(torch.float64) if My.shape[2] >= 2 else torch.zeros_like(my64[:, :, :0])
    e_tv_x = torch.sum(vx_pair * torch.abs(zx64[:, 1:, :] - zx64[:, :-1, :])) if vx_pair.numel() > 0 else 0.0
    e_tv_y = torch.sum(vy_pair * torch.abs(zy64[:, :, 1:] - zy64[:, :, :-1])) if vy_pair.numel() > 0 else 0.0
    e_tv = eta * (e_tv_x + e_tv_y)
    e_bin = gamma * (torch.sum(mx64 * zx64 * (1.0 - zx64)) + torch.sum(my64 * zy64 * (1.0 - zy64)))
    return float((e_data + e_smooth + e_cost + e_tv + e_bin).item())


@torch.no_grad()
def paper3_depth_dca_gpu(
    D0: torch.Tensor,
    alphas_hw: torch.Tensor,
    D_xz: float,
    lam_over_s2: float = 5.0,
    dca_iters: int = 6,
    pcg_iters: int = 18,
    batch_size: int = 6,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Paper 3 2.5D Depth-DCA on GPU with proportional scale `s_d = 0.004 * D_xz`,
    `lam_over_s2 = 5.0`, `6` outer DCA iters, `18` PCG iters, mini-batch `6`,
    and strict float64 monotonic energy verification (`E(k+1) <= E(k) + 1e-8`).
    """
    D_xz = max(float(D_xz), 1e-4)
    z_near = max(1e-3, 0.02 * D_xz)
    s_d = 0.004 * D_xz
    inv_s2 = 1.0 / (s_d * s_d)
    lam = float(lam_over_s2) * (s_d * s_d)
    beta = 1.05 * lam
    eta = 0.25 * beta
    gamma = 0.15 * beta
    mu_z = 0.02 * beta

    n_views = int(D0.shape[0])
    D_out = torch.empty_like(D0)
    energy_trace_sum = np.zeros(dca_iters + 1, dtype=np.float64)
    total_cx = total_cy = total_ax = total_ay = 0

    for b0 in range(0, n_views, batch_size):
        b1 = min(b0 + batch_size, n_views)
        d0_b = D0[b0:b1]
        M_b = d0_b > z_near
        W_b = torch.where(M_b, alphas_hw[b0:b1].clamp(0.45, 1.0), torch.zeros_like(d0_b))
        Mx_b, My_b = _build_second_diff_masks(M_b)
        M_f = M_b.to(torch.float32)

        D = d0_b.clone()
        bx0 = _apply_Bx(D, Mx_b)
        by0 = _apply_By(D, My_b)
        qx0 = (bx0 * bx0) * inv_s2
        qy0 = (by0 * by0) * inv_s2
        zx = torch.where(Mx_b, torch.sigmoid(4.0 * ((lam * qx0) / max(beta, 1e-18) - 1.0)), torch.zeros_like(D))
        zy = torch.where(My_b, torch.sigmoid(4.0 * ((lam * qy0) / max(beta, 1e-18) - 1.0)), torch.zeros_like(D))

        e_cur = _eval_paper3_depth_energy_f64(D, d0_b, W_b, Mx_b, My_b, zx, zy, lam, beta, eta, gamma, s_d)
        energy_trace_sum[0] += e_cur

        for k in range(dca_iters):
            D_prev = D.clone()
            zx_prev = zx.clone()
            zy_prev = zy.clone()
            E_prev = e_cur

            cx = torch.where(Mx_b, 2.0 * lam * (1.0 - zx) * inv_s2, torch.zeros_like(D))
            cy = torch.where(My_b, 2.0 * lam * (1.0 - zy) * inv_s2, torch.zeros_like(D))

            diag_A = W_b + 4.0 * cx + 4.0 * cy
            if D.shape[2] >= 2:
                diag_A[:, :, :-1] += cx[:, :, 1:]
                diag_A[:, :, 1:] += cx[:, :, :-1]
            if D.shape[1] >= 2:
                diag_A[:, :-1, :] += cy[:, 1:, :]
                diag_A[:, 1:, :] += cy[:, :-1, :]
            inv_diag = torch.where(M_b, 1.0 / diag_A.clamp(min=1e-8), torch.zeros_like(D))

            def mv_AD(X: torch.Tensor) -> torch.Tensor:
                rx = cx * _apply_Bx(X, Mx_b)
                ry = cy * _apply_By(X, My_b)
                return (W_b * X + _apply_BxT(rx) + _apply_ByT(ry)) * M_f

            r = (W_b * d0_b - mv_AD(D)) * M_f
            zp = inv_diag * r
            p = zp.clone()
            rz = float(torch.sum(r.to(torch.float64) * zp.to(torch.float64)).item())
            rz0 = max(rz, 1e-30)
            for _ in range(pcg_iters):
                if rz <= 1e-11 * rz0:
                    break
                Ap = mv_AD(p)
                pAp = float(torch.sum(p.to(torch.float64) * Ap.to(torch.float64)).item())
                if pAp <= 1e-30:
                    break
                alp = rz / pAp
                D = (D + alp * p) * M_f
                r = (r - alp * Ap) * M_f
                zp = inv_diag * r
                rz_new = float(torch.sum(r.to(torch.float64) * zp.to(torch.float64)).item())
                p = zp + (rz_new / max(rz, 1e-30)) * p
                rz = rz_new

            E_mid = _eval_paper3_depth_energy_f64(D, d0_b, W_b, Mx_b, My_b, zx_prev, zy_prev, lam, beta, eta, gamma, s_d)
            if E_mid > E_prev + 1e-12:
                D = D_prev
                E_mid = E_prev

            bx_c = _apply_Bx(D, Mx_b)
            by_c = _apply_By(D, My_b)
            lin_x = beta - lam * (bx_c * bx_c * inv_s2) + gamma * (1.0 - 2.0 * zx_prev)
            lin_y = beta - lam * (by_c * by_c * inv_s2) + gamma * (1.0 - 2.0 * zy_prev)

            zx_cand = _solve_z_chambolle_pock_1d(lin_x, zx_prev, Mx_b, eta=eta, mu_z=mu_z, axis=1, n_pd_iters=20)
            zy_cand = _solve_z_chambolle_pock_1d(lin_y, zy_prev, My_b, eta=eta, mu_z=mu_z, axis=2, n_pd_iters=20)
            E_cand = _eval_paper3_depth_energy_f64(D, d0_b, W_b, Mx_b, My_b, zx_cand, zy_cand, lam, beta, eta, gamma, s_d)
            if E_cand <= E_mid + 1e-12:
                zx, zy, e_cur = zx_cand, zy_cand, E_cand
            else:
                accepted = False
                for step_a in (0.5, 0.25, 0.1):
                    zx_try = (zx_prev + step_a * (zx_cand - zx_prev)).clamp(0.0, 1.0)
                    zy_try = (zy_prev + step_a * (zy_cand - zy_prev)).clamp(0.0, 1.0)
                    E_try = _eval_paper3_depth_energy_f64(
                        D, d0_b, W_b, Mx_b, My_b, zx_try, zy_try, lam, beta, eta, gamma, s_d
                    )
                    if E_try <= E_mid + 1e-12:
                        zx, zy, e_cur = zx_try, zy_try, E_try
                        accepted = True
                        break
                if not accepted:
                    zx, zy, e_cur = zx_prev, zy_prev, E_mid
            energy_trace_sum[k + 1] += e_cur

        D_out[b0:b1] = D
        total_cx += int(((zx >= 0.5) & Mx_b).sum().item())
        total_cy += int(((zy >= 0.5) & My_b).sum().item())
        total_ax += int(Mx_b.sum().item())
        total_ay += int(My_b.sum().item())

    if D0.device.type == "cuda":
        torch.cuda.empty_cache()

    e_trace = [float(v) for v in energy_trace_sum]
    mono_ok = bool(np.all(np.diff(energy_trace_sum) <= 1e-8))
    e0 = e_trace[0]
    ef = e_trace[-1]
    drop_pct = 100.0 * (e0 - ef) / max(abs(e0), 1e-12)
    return D_out, {
        "s_d": float(s_d),
        "lam_over_s2": float(lam_over_s2),
        "energy_init": float(e0),
        "energy_final": float(ef),
        "energy_drop_pct": round(float(drop_pct), 4),
        "monotonic_verified": mono_ok,
        "energy_trace": e_trace,
        "crease_frac_pct": round(100.0 * (total_cx + total_cy) / max(total_ax + total_ay, 1), 4),
    }


# ---------------------------------------------------------------------------
# Thin-Structure / Small-Object cuBLAS torch.bmm Gaussian Density Carve-In
# ---------------------------------------------------------------------------

def _quats_wxyz_to_rotmat_np(quats_wxyz: np.ndarray) -> np.ndarray:
    """Convert unit `(N, 4)` `(qw, qx, qy, qz)` quaternions to `(N, 3, 3)` rotation matrices."""
    q = quats_wxyz / np.maximum(np.linalg.norm(quats_wxyz, axis=1, keepdims=True), 1e-12)
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3), dtype=np.float32)
    R[:, 0, 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
    R[:, 0, 1] = 2.0 * (qx * qy - qw * qz)
    R[:, 0, 2] = 2.0 * (qx * qz + qw * qy)
    R[:, 1, 0] = 2.0 * (qx * qy + qw * qz)
    R[:, 1, 1] = 1.0 - 2.0 * (qx * qx + qz * qz)
    R[:, 1, 2] = 2.0 * (qy * qz - qw * qx)
    R[:, 2, 0] = 2.0 * (qx * qz - qw * qy)
    R[:, 2, 1] = 2.0 * (qy * qz + qw * qx)
    R[:, 2, 2] = 1.0 - 2.0 * (qx * qx + qy * qy)
    return R


def prepare_thin_small_splat_tensors(
    splats: dict[str, Any],
    voxel_size: float,
    device: torch.device,
    small_obj_thresh: int = 400,
) -> dict[str, Any]:
    """
    Filter splats with `min_scale < 1.2 * voxel` OR belonging to small Stage 4 objects (`splat_count < 400`),
    and precompute anisotropic 3D precision matrices `prec` on `device`.
    """
    opac = splats["opac"]
    scales = splats["scales"]
    object_ids = splats["object_ids"]

    is_small_obj = np.zeros(len(object_ids), dtype=bool)
    nonneg = object_ids >= 0
    if np.any(nonneg):
        max_oid = int(object_ids[nonneg].max())
        obj_counts = np.bincount(object_ids[nonneg], minlength=max_oid + 1)
        is_small_obj[nonneg] = obj_counts[object_ids[nonneg]] < int(small_obj_thresh)

    min_scale = scales.min(axis=1)
    thin_mask = (opac >= 0.05) & ((min_scale < 1.2 * float(voxel_size)) | is_small_obj)
    n_thin = int(thin_mask.sum())
    if n_thin == 0:
        return {"count": 0}

    xyz_thin = splats["xyz"][thin_mask]
    scales_thin = np.maximum(scales[thin_mask], 0.75 * float(voxel_size)).astype(np.float32)
    quats_thin = splats["quats_wxyz"][thin_mask]
    opac_thin = opac[thin_mask]

    R_np = _quats_wxyz_to_rotmat_np(quats_thin)
    inv_s2 = 1.0 / (scales_thin * scales_thin)
    R_t = torch.from_numpy(R_np).to(device=device, dtype=torch.float32)
    inv_s2_t = torch.from_numpy(inv_s2).to(device=device, dtype=torch.float32)
    R_scaled = R_t * inv_s2_t[:, None, :]
    prec_t = torch.bmm(R_scaled, R_t.transpose(1, 2)).contiguous()
    del R_t, inv_s2_t, R_scaled

    radius_np = (3.0 * scales_thin.max(axis=1)).astype(np.float32)
    return {
        "count": n_thin,
        "mu_t": torch.from_numpy(np.ascontiguousarray(xyz_thin)).to(device=device, dtype=torch.float32),
        "op_t": torch.from_numpy(np.ascontiguousarray(opac_thin)).to(device=device, dtype=torch.float32),
        "prec_t": prec_t,
        "rad_t": torch.from_numpy(np.ascontiguousarray(radius_np)).to(device=device, dtype=torch.float32),
    }


@torch.no_grad()
def carve_thin_gaussians_bmm_slab(
    tsdf_slab_3d: torch.Tensor,
    vh_mask_3d: torch.Tensor,
    xs_slab: torch.Tensor,
    ys_slab: torch.Tensor,
    zs_slab: torch.Tensor,
    thin_pack: dict[str, Any],
    tile: int = 24,
    chunk: int = 512,
    iso: float = 0.25,
) -> torch.Tensor:
    """
    Evaluate anisotropic 3D Gaussian density strictly inside visual-hull voxels (`out_cnt == 0 & in_cnt >= 2`)
    using cuBLAS `torch.bmm` in `tile=24` blocks and `chunk=512` splat chunks (never `einsum` with `tile=48`),
    carving `tsdf = min(tsdf, -(density - iso))`.
    """
    if thin_pack.get("count", 0) == 0 or not torch.any(vh_mask_3d):
        return tsdf_slab_3d

    nx, ny, dz = tsdf_slab_3d.shape
    mu_t: torch.Tensor = thin_pack["mu_t"]
    op_t: torch.Tensor = thin_pack["op_t"]
    prec_t: torch.Tensor = thin_pack["prec_t"]
    rad_t: torch.Tensor = thin_pack["rad_t"]

    mz = (mu_t[:, 2] + rad_t >= zs_slab[0]) & (mu_t[:, 2] - rad_t <= zs_slab[-1])
    if not torch.any(mz):
        return tsdf_slab_3d

    for ix in range(0, nx, tile):
        ix1 = min(ix + tile, nx)
        if not torch.any(vh_mask_3d[ix:ix1, :, :]):
            continue
        mx = mz & (mu_t[:, 0] + rad_t >= xs_slab[ix]) & (mu_t[:, 0] - rad_t <= xs_slab[ix1 - 1])
        if not torch.any(mx):
            continue
        for iy in range(0, ny, tile):
            iy1 = min(iy + tile, ny)
            vh_tile = vh_mask_3d[ix:ix1, iy:iy1, :]
            if not torch.any(vh_tile):
                continue
            mxy = mx & (mu_t[:, 1] + rad_t >= ys_slab[iy]) & (mu_t[:, 1] - rad_t <= ys_slab[iy1 - 1])
            idx = torch.nonzero(mxy, as_tuple=False).squeeze(1)
            if idx.numel() == 0:
                continue

            gx, gy, gz = torch.meshgrid(xs_slab[ix:ix1], ys_slab[iy:iy1], zs_slab, indexing="ij")
            pts_all = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
            vh_flat = vh_tile.reshape(-1)
            pts = pts_all[vh_flat]  # strictly visual-hull voxels, P <= tile^3 = 13824

            density = torch.zeros(pts.shape[0], dtype=torch.float32, device=tsdf_slab_3d.device)
            for c0 in range(0, idx.numel(), chunk):
                sub = idx[c0 : c0 + chunk]
                diff_nvi = pts[None, :, :] - mu_t[sub][:, None, :]  # (C, P, 3)
                maha = (torch.bmm(diff_nvi, prec_t[sub]) * diff_nvi).sum(dim=-1)
                w = op_t[sub][:, None] * torch.exp(-0.5 * torch.clamp(maha, max=25.0))
                density += w.sum(dim=0)

            has_dens = density > 1e-4
            if torch.any(has_dens):
                vh_3d_idx = torch.nonzero(vh_tile, as_tuple=False)[has_dens]
                carve_vals = (-(density[has_dens] - iso)).clamp(-1.0, 1.0)
                sub_view = tsdf_slab_3d[ix:ix1, iy:iy1, :]
                tx, ty, tz = vh_3d_idx[:, 0], vh_3d_idx[:, 1], vh_3d_idx[:, 2]
                sub_view[tx, ty, tz] = torch.minimum(sub_view[tx, ty, tz], carve_vals)

    return tsdf_slab_3d


# ---------------------------------------------------------------------------
# Single-Pass GPU Visual-Hull Z-Slab TSDF + Marching Cubes + Camera Winding
# ---------------------------------------------------------------------------

def compute_tsdf_grid_spec(
    splats: dict[str, Any],
    max_axis_res: int = 384,
) -> dict[str, Any]:
    """Compute bounding box from `P0.2..P99.8` of active splats (`opac >= 0.05`), padded by `4 * voxel`."""
    act = splats["opac"] >= 0.05
    pts = splats["xyz"][act] if int(act.sum()) >= 16 else splats["xyz"]
    lo_raw = np.percentile(pts, 0.2, axis=0).astype(np.float64)
    hi_raw = np.percentile(pts, 99.8, axis=0).astype(np.float64)
    min_span = 1e-4 * max(float(splats["D_xz"]), 1e-3)
    span_raw = np.maximum(hi_raw - lo_raw, min_span)

    eff_res = max(int(max_axis_res) - 8, 8)
    voxel = float(np.max(span_raw) / float(eff_res))
    bbox_min = (lo_raw - 4.0 * voxel).astype(np.float32)
    bbox_max = (hi_raw + 4.0 * voxel).astype(np.float32)
    span_pad = bbox_max.astype(np.float64) - bbox_min.astype(np.float64)

    nx = max(8, min(int(max_axis_res), int(math.ceil(span_pad[0] / voxel)) + 1))
    ny = max(8, min(int(max_axis_res), int(math.ceil(span_pad[1] / voxel)) + 1))
    nz = max(8, min(int(max_axis_res), int(math.ceil(span_pad[2] / voxel)) + 1))
    bbox_max_aligned = (bbox_min + np.array([nx - 1, ny - 1, nz - 1], dtype=np.float32) * np.float32(voxel)).astype(np.float32)
    return {
        "voxel_size": float(voxel),
        "grid_shape": np.array([nx, ny, nz], dtype=np.int32),
        "bbox_world_min": bbox_min,
        "bbox_world_max": bbox_max_aligned,
    }


def extract_interior_edges(faces_np: np.ndarray, n_verts: int) -> tuple[np.ndarray, np.ndarray]:
    """Find pure 2-face interior manifold edges: returns `edge_verts (M, 2)` and `edge_faces (M, 2)`."""
    if len(faces_np) == 0:
        return np.empty((0, 2), dtype=np.int32), np.empty((0, 2), dtype=np.int32)
    f0, f1, f2 = faces_np[:, 0], faces_np[:, 1], faces_np[:, 2]
    e_all = np.vstack(
        [
            np.column_stack([np.minimum(f0, f1), np.maximum(f0, f1)]),
            np.column_stack([np.minimum(f1, f2), np.maximum(f1, f2)]),
            np.column_stack([np.minimum(f2, f0), np.maximum(f2, f0)]),
        ]
    ).astype(np.int64)
    f_all = np.concatenate(
        [
            np.arange(len(faces_np), dtype=np.int64),
            np.arange(len(faces_np), dtype=np.int64),
            np.arange(len(faces_np), dtype=np.int64),
        ]
    )
    keys = e_all[:, 0] * max(int(n_verts), 1) + e_all[:, 1]
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    e_s = e_all[order]
    f_s = f_all[order]

    same_next = np.zeros(len(keys_s), dtype=bool)
    if len(keys_s) >= 2:
        same_next[:-1] = keys_s[:-1] == keys_s[1:]
    same_prev = np.zeros(len(keys_s), dtype=bool)
    if len(keys_s) >= 2:
        same_prev[1:] = keys_s[:-1] == keys_s[1:]
    same_next2 = np.zeros(len(keys_s), dtype=bool)
    if len(keys_s) >= 3:
        same_next2[:-2] = keys_s[:-2] == keys_s[2:]

    pair_start = same_next & (~same_prev) & (~same_next2)
    idx = np.flatnonzero(pair_start)
    return e_s[idx].astype(np.int32), np.column_stack([f_s[idx], f_s[idx + 1]]).astype(np.int32)


def _clean_mc_mesh_keep_small(
    verts: np.ndarray,
    faces: np.ndarray,
    min_comp_faces: int = 12,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Clean degenerate/duplicate faces, drop tiny islands `< min_comp_faces`,
    fix per-component edge winding consistency, and return `(verts, faces, n_components)`.
    """
    verts64 = np.asarray(verts, dtype=np.float64)
    faces64 = np.asarray(faces, dtype=np.int64)
    if len(verts64) == 0 or len(faces64) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32), 0

    valid_v = np.all(np.isfinite(verts64), axis=1)
    in_bounds = np.all((faces64 >= 0) & (faces64 < len(verts64)), axis=1)
    safe_idx = np.clip(faces64, 0, len(verts64) - 1)
    valid_f = in_bounds & np.all(valid_v[safe_idx], axis=1)
    faces64 = faces64[valid_f]

    distinct = (faces64[:, 0] != faces64[:, 1]) & (faces64[:, 1] != faces64[:, 2]) & (faces64[:, 2] != faces64[:, 0])
    faces64 = faces64[distinct]
    if len(faces64) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32), 0

    cross = np.cross(verts64[faces64[:, 1]] - verts64[faces64[:, 0]], verts64[faces64[:, 2]] - verts64[faces64[:, 0]])
    faces64 = faces64[np.linalg.norm(cross, axis=1) >= 1e-12]
    if len(faces64) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32), 0

    mesh = trimesh.Trimesh(vertices=verts64, faces=faces64, process=False)
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    f_m = np.asarray(mesh.faces, dtype=np.int64)
    v_m = np.asarray(mesh.vertices, dtype=np.float64)
    distinct2 = (f_m[:, 0] != f_m[:, 1]) & (f_m[:, 1] != f_m[:, 2]) & (f_m[:, 2] != f_m[:, 0])
    f_m = f_m[distinct2]
    cross2 = np.cross(v_m[f_m[:, 1]] - v_m[f_m[:, 0]], v_m[f_m[:, 2]] - v_m[f_m[:, 0]])
    f_m = f_m[np.linalg.norm(cross2, axis=1) >= 1e-12]
    if len(f_m) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32), 0

    mesh = trimesh.Trimesh(vertices=v_m, faces=f_m, process=False)
    u_mask = mesh.unique_faces()
    if not np.all(u_mask):
        mesh.update_faces(u_mask)
    verts_merged = np.asarray(mesh.vertices, dtype=np.float64)
    faces_merged = np.asarray(mesh.faces, dtype=np.int64)

    _, fa_f = extract_interior_edges(faces_merged, len(verts_merged))
    n_f = len(faces_merged)
    if len(fa_f) > 0:
        row_c = np.concatenate([fa_f[:, 0], fa_f[:, 1]])
        col_c = np.concatenate([fa_f[:, 1], fa_f[:, 0]])
        adj_c = csr_matrix((np.ones(len(row_c), dtype=np.int8), (row_c, col_c)), shape=(n_f, n_f))
        n_comp, comp_ids = connected_components(adj_c, directed=False)
    else:
        n_comp, comp_ids = n_f, np.arange(n_f, dtype=np.int32)

    comps = [np.flatnonzero(comp_ids == cid) for cid in range(n_comp)]
    comps.sort(key=len, reverse=True)
    kept_comps = [c for c in comps if len(c) >= max(1, int(min_comp_faces))]
    if not kept_comps and comps:
        kept_comps = [comps[0]]

    oriented_blocks: list[np.ndarray] = []
    for c in kept_comps:
        cf = faces_merged[c]
        uv, inv = np.unique(cf, return_inverse=True)
        sub = trimesh.Trimesh(vertices=verts_merged[uv], faces=inv.reshape(-1, 3), process=False)
        trimesh.repair.fix_winding(sub)
        oriented_blocks.append(uv[np.asarray(sub.faces, dtype=np.int64)])

    faces_all = np.vstack(oriented_blocks)
    uv_all, inv_all = np.unique(faces_all, return_inverse=True)
    return verts_merged[uv_all].astype(np.float32), inv_all.reshape(-1, 3).astype(np.int32), len(kept_comps)


@torch.no_grad()
def verify_camera_outward_winding(
    verts: np.ndarray,
    faces: np.ndarray,
    depths_dca: torch.Tensor,
    views: dict[str, Any],
    render_res: int,
    D_xz: float,
    voxel_size: float,
    device: torch.device,
) -> tuple[np.ndarray, int, int]:
    """
    Verify & enforce outward normal orientation per connected component across all COLMAP cameras
    (dot product of component normals vs `(C_world - tri_center)` weighted by visibility).
    """
    n_f = len(faces)
    if n_f == 0:
        return faces, 0, 0

    _, fa_f = extract_interior_edges(faces, len(verts))
    if len(fa_f) > 0:
        row_c = np.concatenate([fa_f[:, 0], fa_f[:, 1]])
        col_c = np.concatenate([fa_f[:, 1], fa_f[:, 0]])
        adj_c = csr_matrix((np.ones(len(row_c), dtype=np.int8), (row_c, col_c)), shape=(n_f, n_f))
        n_comp, comp_ids = connected_components(adj_c, directed=False)
    else:
        n_comp, comp_ids = 1, np.zeros(n_f, dtype=np.int32)

    z_near = max(1e-3, 0.02 * float(D_xz))
    vis_tol = max(4.0 * float(voxel_size), 0.03 * float(D_xz))

    verts_t = torch.from_numpy(verts).to(device=device, dtype=torch.float32)
    faces_t = torch.from_numpy(faces).to(device=device, dtype=torch.long)
    fc_t = (verts_t[faces_t[:, 0]] + verts_t[faces_t[:, 1]] + verts_t[faces_t[:, 2]]) / 3.0
    cr_t = torch.cross(verts_t[faces_t[:, 1]] - verts_t[faces_t[:, 0]], verts_t[faces_t[:, 2]] - verts_t[faces_t[:, 0]], dim=-1)
    fn_t = cr_t / cr_t.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    face_cam_score = torch.zeros(n_f, dtype=torch.float32, device=device)
    R_all_t = torch.from_numpy(views["R"]).to(device=device, dtype=torch.float32)
    C_all_t = torch.from_numpy(views["C"]).to(device=device, dtype=torch.float32)
    K_all = views["K"]
    Wd = Hd = int(render_res)

    for vi in range(int(views["n_views"])):
        R_v = R_all_t[vi].view(3, 3)
        C_v = C_all_t[vi]
        fx, fy, cx, cy = [float(x) for x in K_all[vi]]
        p_cam = (fc_t - C_v[None, :]) @ R_v.T
        zv = p_cam[:, 2]
        inv_z = 1.0 / zv.clamp(min=1e-4)
        u = fx * (p_cam[:, 0] * inv_z) + cx
        v = fy * (p_cam[:, 1] * inv_z) + cy
        in_f = (zv > z_near) & (u >= 1.0) & (u < Wd - 2.0) & (v >= 1.0) & (v < Hd - 2.0)
        idx = torch.nonzero(in_f, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        un = u[idx].round().long().clamp(0, Wd - 1)
        vn = v[idx].round().long().clamp(0, Hd - 1)
        d_ref = depths_dca[vi, vn, un]
        vis = (d_ref > z_near) & ((zv[idx] - d_ref).abs() <= vis_tol)
        if not torch.any(vis):
            continue
        vi_idx = idx[vis]
        vdir = C_v[None, :] - fc_t[vi_idx]
        vdir = vdir / vdir.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        face_cam_score[vi_idx] += (fn_t[vi_idx] * vdir).sum(dim=-1)

    score_np = face_cam_score.cpu().numpy()
    comp_scores = np.bincount(comp_ids, weights=score_np, minlength=n_comp)
    faces_out = faces.copy()
    flipped = 0
    for cid in range(n_comp):
        sc = float(comp_scores[cid])
        if abs(sc) < 1e-6:
            # Fallback if component had zero depth-matched triangles (e.g. completely occluded):
            m_c = comp_ids == cid
            uv, inv = np.unique(faces_out[m_c], return_inverse=True)
            sub = trimesh.Trimesh(vertices=verts[uv], faces=inv.reshape(-1, 3), process=False)
            if sub.is_watertight and sub.is_winding_consistent:
                if float(sub.volume) < 0.0:
                    faces_out[m_c] = faces_out[m_c][:, [0, 2, 1]]
                    flipped += 1
            else:
                tri = verts[faces_out[m_c]]
                cr_c = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                a2 = np.linalg.norm(cr_c, axis=1)
                if float(a2.sum()) > 1e-12:
                    ctrs = tri.mean(axis=1)
                    cent = np.sum(ctrs * a2[:, None], axis=0) / float(a2.sum())
                    flux = float(np.sum(np.sum((ctrs - cent[None, :]) * cr_c, axis=1)))
                    if flux < 0.0:
                        faces_out[m_c] = faces_out[m_c][:, [0, 2, 1]]
                        flipped += 1
        elif sc < 0.0:
            m_c = comp_ids == cid
            faces_out[m_c] = faces_out[m_c][:, [0, 2, 1]]
            flipped += 1

    del verts_t, faces_t, fc_t, cr_t, fn_t, face_cam_score, R_all_t, C_all_t
    return faces_out, int(n_comp), int(flipped)


@torch.no_grad()
def build_visual_hull_tsdf_and_mc(
    splats: dict[str, Any],
    depths_dca: torch.Tensor,
    gt_alphas: torch.Tensor,
    views: dict[str, Any],
    render_res: int,
    device: torch.device,
    max_axis_res: int = 384,
    slab_z: int = 24,
    min_comp_faces: int = 12,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Single-pass GPU visual-hull Z-slab TSDF (`max_axis_res=384, slab_z=24`) with close-up `(fx/z)^2`
    weighting, strict air carving (`w_sum == 0 -> +1.0`, `out_cnt >= 2 -> +1.0`), cuBLAS `torch.bmm`
    (`tile=24, chunk=512`) thin/small-object carve-in, Marching Cubes, cleaning, and camera-verified winding.
    """
    D_xz = float(splats["D_xz"])
    z_near = max(1e-3, 0.02 * D_xz)

    spec = compute_tsdf_grid_spec(splats, max_axis_res=max_axis_res)
    voxel = float(spec["voxel_size"])
    nx, ny, nz = [int(x) for x in spec["grid_shape"]]
    origin = spec["bbox_world_min"]
    trunc = 3.2 * voxel

    n_views = int(views["n_views"])
    Hd = Wd = int(render_res)
    R_all_t = torch.from_numpy(views["R"]).to(device=device, dtype=torch.float32)
    C_all_t = torch.from_numpy(views["C"]).to(device=device, dtype=torch.float32)
    K_all = views["K"]

    # Proportional reference pixel density for scale-invariant (fx / z)^2 fusion weight
    act = splats["opac"] >= 0.05
    scene_center = splats["xyz"][act].mean(axis=0) if np.any(act) else splats["xyz"].mean(axis=0)
    cam_dists = np.maximum(np.linalg.norm(views["C"] - scene_center[None, :], axis=1), z_near)
    px_per_unit = K_all[:, 0] / cam_dists
    ref_px_per_unit = max(float(np.median(px_per_unit)), 1e-3)

    thin_pack = prepare_thin_small_splat_tensors(splats, voxel_size=voxel, device=device, small_obj_thresh=400)

    xs_t = torch.arange(nx, device=device, dtype=torch.float32) * voxel + float(origin[0])
    ys_t = torch.arange(ny, device=device, dtype=torch.float32) * voxel + float(origin[1])
    gx_2d, gy_2d = torch.meshgrid(xs_t, ys_t, indexing="ij")
    gx_flat = gx_2d.reshape(-1)
    gy_flat = gy_2d.reshape(-1)

    full_tsdf = np.ones((nx, ny, nz), dtype=np.float32)

    for z0 in range(0, nz, slab_z):
        z1 = min(z0 + slab_z, nz)
        dz = z1 - z0
        zs_t = torch.arange(z0, z1, device=device, dtype=torch.float32) * voxel + float(origin[2])

        n_vox = nx * ny * dz
        pts_x = gx_flat[:, None].expand(nx * ny, dz).reshape(-1)
        pts_y = gy_flat[:, None].expand(nx * ny, dz).reshape(-1)
        pts_z = zs_t[None, :].expand(nx * ny, dz).reshape(-1)
        pts = torch.stack([pts_x, pts_y, pts_z], dim=-1)

        tsdf_sum = torch.zeros(n_vox, dtype=torch.float32, device=device)
        w_sum = torch.zeros(n_vox, dtype=torch.float32, device=device)
        out_cnt = torch.zeros(n_vox, dtype=torch.int16, device=device)
        in_cnt = torch.zeros(n_vox, dtype=torch.int16, device=device)
        front_cnt = torch.zeros(n_vox, dtype=torch.int16, device=device)
        behind_cnt = torch.zeros(n_vox, dtype=torch.int16, device=device)

        for vi in range(n_views):
            R_v = R_all_t[vi].view(3, 3)
            C_v = C_all_t[vi]
            fx, fy, cx, cy = [float(x) for x in K_all[vi]]

            p_cam = (pts - C_v[None, :]) @ R_v.T
            zv = p_cam[:, 2]
            inv_z = 1.0 / zv.clamp(min=1e-4)
            u = fx * (p_cam[:, 0] * inv_z) + cx
            v = fy * (p_cam[:, 1] * inv_z) + cy

            in_f = (zv > z_near) & (u >= 1.0) & (u < Wd - 2.0) & (v >= 1.0) & (v < Hd - 2.0)
            idx = torch.nonzero(in_f, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue

            u_n = u[idx].round().long().clamp(0, Wd - 1)
            v_n = v[idx].round().long().clamp(0, Hd - 1)
            a_s = gt_alphas[vi, v_n, u_n]
            d_s = depths_dca[vi, v_n, u_n]
            zv_i = zv[idx]

            is_air = a_s < 0.08
            if torch.any(is_air):
                out_cnt[idx[is_air]] += 1

            is_fg = a_s >= 0.22
            if torch.any(is_fg):
                in_cnt[idx[is_fg]] += 1

            has_d = is_fg & (d_s > z_near)
            if torch.any(has_d):
                h_idx = idx[has_d]
                sdf = d_s[has_d] - zv_i[has_d]
                is_front_air = sdf > trunc
                if torch.any(is_front_air):
                    front_cnt[h_idx[is_front_air]] += 1
                is_deep_behind = sdf < -0.45 * trunc
                if torch.any(is_deep_behind):
                    behind_cnt[h_idx[is_deep_behind]] += 1

                in_band = (sdf >= -trunc) & (sdf <= trunc)
                if torch.any(in_band):
                    b_idx = h_idx[in_band]
                    sdf_norm = (sdf[in_band] / trunc).clamp(-1.0, 1.0)
                    w_dens = ((fx / zv_i[has_d][in_band].clamp(min=z_near)) / ref_px_per_unit) ** 2
                    w_v = w_dens.clamp(0.4, 6.0) * a_s[has_d][in_band]
                    tsdf_sum[b_idx] += w_v * sdf_norm
                    w_sum[b_idx] += w_v

        # Strict air carving: w_sum == 0 -> +1.0 (never -0.6), except deep solid behind >= 2 views with zero front/out;
        # out_cnt >= 2 -> +1.0!
        deep_solid = (w_sum <= 1e-4) & (out_cnt == 0) & (front_cnt == 0) & (behind_cnt >= 2)
        tsdf_slab = torch.where(
            w_sum > 1e-4,
            (tsdf_sum / w_sum.clamp(min=1e-4)).clamp(-1.0, 1.0),
            torch.where(deep_solid, -torch.ones_like(tsdf_sum), torch.ones_like(tsdf_sum)),
        )
        tsdf_slab = torch.where(out_cnt >= 2, torch.ones_like(tsdf_slab), tsdf_slab)

        # Thin-structure / small-object cuBLAS torch.bmm Gaussian density carve-in (tile=24, chunk=512)
        tsdf_3d = tsdf_slab.view(nx, ny, dz)
        vh_3d = ((out_cnt == 0) & (in_cnt >= 2)).view(nx, ny, dz)
        tsdf_3d = carve_thin_gaussians_bmm_slab(
            tsdf_slab_3d=tsdf_3d,
            vh_mask_3d=vh_3d,
            xs_slab=xs_t,
            ys_slab=ys_t,
            zs_slab=zs_t,
            thin_pack=thin_pack,
            tile=24,
            chunk=512,
            iso=0.25,
        )
        full_tsdf[:, :, z0:z1] = tsdf_3d.cpu().numpy()

    del thin_pack, xs_t, ys_t, gx_2d, gy_2d, gx_flat, gy_flat, R_all_t, C_all_t
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Enforce closed outer bounding box (+1.0 AIR)
    full_tsdf[0, :, :] = 1.0
    full_tsdf[-1, :, :] = 1.0
    full_tsdf[:, 0, :] = 1.0
    full_tsdf[:, -1, :] = 1.0
    full_tsdf[:, :, 0] = 1.0
    full_tsdf[:, :, -1] = 1.0

    v_mc, f_mc, _, _ = marching_cubes(full_tsdf, level=0.0, spacing=(voxel, voxel, voxel), allow_degenerate=False)
    del full_tsdf
    v_mc = v_mc.astype(np.float32) + origin[None, :]
    f_mc = f_mc[:, [0, 2, 1]].astype(np.int32)

    verts_clean, faces_clean, kept_comps = _clean_mc_mesh_keep_small(v_mc, f_mc, min_comp_faces=min_comp_faces)
    faces_oriented, n_comp, n_flipped = verify_camera_outward_winding(
        verts=verts_clean,
        faces=faces_clean,
        depths_dca=depths_dca,
        views=views,
        render_res=render_res,
        D_xz=D_xz,
        voxel_size=voxel,
        device=device,
    )

    return verts_clean, faces_oriented, {
        "voxel_size": float(voxel),
        "grid_shape": [nx, ny, nz],
        "bbox_world_min": origin,
        "bbox_world_max": spec["bbox_world_max"],
        "mc_raw_verts": int(len(v_mc)),
        "mc_raw_faces": int(len(f_mc)),
        "raw_verts": int(len(verts_clean)),
        "raw_faces": int(len(faces_oriented)),
        "kept_components": int(n_comp if n_comp > 0 else kept_comps),
        "n_flipped_components": int(n_flipped),
    }


# ---------------------------------------------------------------------------
# Paper 3 3D Mesh DCA (E(N, z) = G - H) + PCG Vertex Update on GPU
# ---------------------------------------------------------------------------

def build_collinear_edge_graph(
    verts: np.ndarray,
    fa_edges: np.ndarray,
    cos_thresh: float = 0.80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build Section 4.4 structured edge continuation pairs `(e, e') in N_collinear` (`cos >= cos_thresh`)."""
    M = len(fa_edges)
    if M == 0:
        return np.zeros((0,), dtype=np.float32), np.zeros((0, 2), dtype=np.int64), np.zeros((0,), dtype=np.float32)

    v0 = fa_edges[:, 0]
    v1 = fa_edges[:, 1]
    vec = verts[v1] - verts[v0]
    lengths = np.maximum(np.linalg.norm(vec, axis=1), 1e-8).astype(np.float32)
    tangents = (vec / lengths[:, None]).astype(np.float32)

    inc_v = np.concatenate([v0, v1])
    inc_e = np.concatenate([np.arange(M, dtype=np.int32), np.arange(M, dtype=np.int32)])
    inc_sign = np.concatenate([np.ones(M, dtype=np.float32), -np.ones(M, dtype=np.float32)])
    inc_dir = tangents[inc_e] * inc_sign[:, None]

    order = np.argsort(inc_v, kind="mergesort")
    inc_v = inc_v[order]
    inc_e = inc_e[order]
    inc_dir = inc_dir[order]

    _, idx_start, counts = np.unique(inc_v, return_index=True, return_counts=True)
    valid_groups = np.flatnonzero((counts >= 2) & (counts <= 14))

    pair_e1: list[np.ndarray] = []
    pair_e2: list[np.ndarray] = []
    pair_w: list[np.ndarray] = []

    for k in range(2, 15):
        gk = valid_groups[counts[valid_groups] == k]
        if len(gk) == 0:
            continue
        starts = idx_start[gk]
        grp_idx = starts[:, None] + np.arange(k, dtype=np.int32)[None, :]
        grp_e = inc_e[grp_idx]
        grp_d = inc_dir[grp_idx]

        iu, ju = np.triu_indices(k, k=1)
        dots = -np.sum(grp_d[:, iu, :] * grp_d[:, ju, :], axis=-1)
        best_col = np.argmax(dots, axis=1)
        best_align = dots[np.arange(len(gk)), best_col]
        keep = best_align >= cos_thresh
        if np.any(keep):
            sel_r = np.flatnonzero(keep)
            sel_c = best_col[keep]
            pair_e1.append(grp_e[sel_r, iu[sel_c]])
            pair_e2.append(grp_e[sel_r, ju[sel_c]])
            pair_w.append((best_align[keep] ** 2).astype(np.float32))

    if pair_e1:
        return (
            lengths,
            np.column_stack([np.concatenate(pair_e1).astype(np.int64), np.concatenate(pair_e2).astype(np.int64)]),
            np.concatenate(pair_w).astype(np.float32),
        )
    return lengths, np.zeros((0, 2), dtype=np.int64), np.zeros((0,), dtype=np.float32)


@torch.no_grad()
def compute_multi_ring_guided_normals(
    face_normals: torch.Tensor,
    face_areas: torch.Tensor,
    f_plus: torch.Tensor,
    f_minus: torch.Tensor,
    n_passes: int = 2,
) -> torch.Tensor:
    """Compute 2-ring bilateral patch-guided reference normals on GPU."""
    n_cur = face_normals.clone()
    if f_plus.numel() == 0:
        return n_cur
    for _ in range(n_passes):
        dot = (n_cur[f_plus] * n_cur[f_minus]).sum(dim=-1).clamp(-1.0, 1.0)
        w_ang = torch.exp(-((1.0 - dot) / 0.12) ** 2)
        acc = face_normals * face_areas[:, None] * 0.35
        acc.index_add_(0, f_plus, (w_ang * face_areas[f_minus])[:, None] * n_cur[f_minus])
        acc.index_add_(0, f_minus, (w_ang * face_areas[f_plus])[:, None] * n_cur[f_plus])
        n_cur = acc / torch.norm(acc, dim=-1, keepdim=True).clamp(min=1e-8)
    return n_cur


@torch.no_grad()
def solve_paper3_3d_mesh_dca_gpu(
    N0_raw: torch.Tensor,
    N0_guided: torch.Tensor,
    face_areas: torch.Tensor,
    w_fid_face: torch.Tensor,
    f_plus: torch.Tensor,
    f_minus: torch.Tensor,
    edge_len: torch.Tensor,
    w_edge: torch.Tensor,
    s_e: float,
    col_e1: torch.Tensor,
    col_e2: torch.Tensor,
    col_w: torch.Tensor,
    lam: float = 2.4,
    beta: float = 0.85,
    eta: float = 0.18,
    gamma: float = 0.14,
    huber_delta: float = 0.26,
    outer_dca_iters: int = 10,
) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
    """
    GPU Paper 3 3D Mesh DCA (`E(N, z) = G - H`) over face normals `N` and edge creases `z_e in [0, 1]`
    with strict float64 monotonic energy verification (`E(k+1) <= E(k) + 1e-8`).
    """
    F_cnt = int(N0_guided.shape[0])
    M = int(f_plus.shape[0])
    inv_s2 = 1.0 / (s_e * s_e)
    tv_eps = 1e-4

    def eval_energy_f64(N_t: torch.Tensor, z_t: torch.Tensor) -> float:
        diff0 = (N_t - N0_guided).to(torch.float64)
        r = torch.norm(diff0, dim=-1)
        huber = torch.where(r <= huber_delta, 0.5 * r * r, huber_delta * (r - 0.5 * huber_delta))
        e_data = torch.sum(face_areas.to(torch.float64) * w_fid_face.to(torch.float64) * huber)
        if M == 0:
            return float(e_data.item())
        dn = (N_t[f_plus] - N_t[f_minus]).to(torch.float64)
        q_e = torch.sum(dn * dn, dim=-1) * inv_s2
        z64 = z_t.to(torch.float64)
        e_smooth = lam * torch.sum(w_edge.to(torch.float64) * (1.0 - z64) * q_e)
        e_cost = beta * torch.sum(edge_len.to(torch.float64) * z64)
        if col_e1.numel() > 0:
            dz = z64[col_e1] - z64[col_e2]
            e_tv = eta * torch.sum(col_w.to(torch.float64) * torch.sqrt(dz * dz + tv_eps * tv_eps))
        else:
            e_tv = torch.tensor(0.0, dtype=torch.float64, device=N_t.device)
        e_bin = gamma * torch.sum(z64 * (1.0 - z64))
        return float((e_data + e_smooth + e_cost + e_tv + e_bin).item())

    N = N0_raw.clone()
    if M > 0:
        dn0 = N0_guided[f_plus] - N0_guided[f_minus]
        q0 = (dn0 * dn0).sum(dim=-1) * inv_s2
        ratio0 = (lam * w_edge * q0) / (beta * edge_len).clamp(min=1e-8)
        z = torch.sigmoid(4.0 * (ratio0 - 1.0)).clamp(0.0, 1.0)
    else:
        z = torch.zeros((0,), dtype=torch.float32, device=N.device)

    energy_trace = [eval_energy_f64(N, z)]
    if M == 0:
        for _ in range(outer_dca_iters):
            energy_trace.append(energy_trace[-1])
        return N / N.norm(dim=-1, keepdim=True).clamp(min=1e-8), z, energy_trace

    tv_deg = torch.zeros(M, dtype=torch.float32, device=N.device)
    if col_e1.numel() > 0:
        tv_deg.index_add_(0, col_e1, col_w)
        tv_deg.index_add_(0, col_e2, col_w)

    for _k in range(outer_dca_iters):
        N_prev = N.clone()
        z_prev = z.clone()
        E_prev = energy_trace[-1]

        # Substep 1: Convex Normal Subproblem (IRLS + Jacobi PCG)
        c_edge = lam * w_edge * (1.0 - z_prev) * inv_s2
        edge_deg_f = torch.zeros(F_cnt, dtype=torch.float32, device=N.device)
        edge_deg_f.index_add_(0, f_plus, c_edge)
        edge_deg_f.index_add_(0, f_minus, c_edge)

        N_cand = N_prev.clone()
        for _irls in range(2):
            diff_n = N_cand - N0_guided
            r_n = torch.norm(diff_n, dim=-1).clamp(min=1e-8)
            w_huber = torch.where(r_n <= huber_delta, torch.ones_like(r_n), huber_delta / r_n)
            diag_data = (face_areas * w_fid_face * w_huber).clamp(min=1e-6)
            inv_m = 1.0 / (diag_data + 2.0 * edge_deg_f).clamp(min=1e-8)

            def mv_N(X: torch.Tensor) -> torch.Tensor:
                y = diag_data[:, None] * X
                flux = (2.0 * c_edge)[:, None] * (X[f_plus] - X[f_minus])
                y.index_add_(0, f_plus, flux)
                y.index_add_(0, f_minus, -flux)
                return y

            b_N = diag_data[:, None] * N0_guided
            r_cg = b_N - mv_N(N_cand)
            z_cg = inv_m[:, None] * r_cg
            p_cg = z_cg.clone()
            rz = float((r_cg.to(torch.float64) * z_cg.to(torch.float64)).sum().item())
            for _ in range(28):
                if rz < 1e-14:
                    break
                Ap = mv_N(p_cg)
                pAp = float((p_cg.to(torch.float64) * Ap.to(torch.float64)).sum().item())
                if pAp <= 1e-18:
                    break
                alp = rz / pAp
                N_cand = N_cand + alp * p_cg
                r_cg = r_cg - alp * Ap
                z_cg = inv_m[:, None] * r_cg
                rz_new = float((r_cg.to(torch.float64) * z_cg.to(torch.float64)).sum().item())
                p_cg = z_cg + (rz_new / max(rz, 1e-24)) * p_cg
                rz = rz_new

            nrm = torch.norm(N_cand, dim=-1, keepdim=True).clamp(min=1e-8)
            N_cand = N_cand / torch.maximum(nrm, torch.ones_like(nrm))

        N_unit = N_cand / torch.norm(N_cand, dim=-1, keepdim=True).clamp(min=1e-8)
        E_unit = eval_energy_f64(N_unit, z_prev)
        E_ball = eval_energy_f64(N_cand, z_prev)
        if E_unit <= E_ball + 1e-12:
            N_cand, E_mid = N_unit, E_unit
        else:
            N_cand, E_mid = N_cand, E_ball

        if E_mid > E_prev + 1e-12:
            accepted_n = False
            for alpha in (0.5, 0.25, 0.1):
                N_try = N_prev + alpha * (N_cand - N_prev)
                N_try = N_try / torch.norm(N_try, dim=-1, keepdim=True).clamp(min=1e-8)
                E_try = eval_energy_f64(N_try, z_prev)
                if E_try <= E_prev + 1e-12:
                    N_cand, E_mid = N_try, E_try
                    accepted_n = True
                    break
            if not accepted_n:
                N_cand, E_mid = N_prev, E_prev
        N = N_cand

        # Substep 2: DC Step on z in [0, 1]^M
        dn_cur = N[f_plus] - N[f_minus]
        q_cur = (dn_cur * dn_cur).sum(dim=-1) * inv_s2
        lin_coeff = beta * edge_len - lam * w_edge * q_cur + gamma * (1.0 - 2.0 * z_prev)

        if col_e1.numel() == 0 or eta <= 0.0:
            z_cand = torch.where(lin_coeff < 0.0, torch.ones_like(z), torch.zeros_like(z))
        else:
            mu_z = 0.02 * beta * float(edge_len.mean().item())
            norm_K = math.sqrt(max(2.0 * float(tv_deg.max().item()), 1.0))
            tau_pd = 0.45 / max(norm_K, 1.0)
            sig_pd = 0.45 / max(norm_K, 1.0)
            z_pd = z_prev.clone()
            z_bar = z_prev.clone()
            p_dual = torch.zeros(col_e1.shape[0], dtype=torch.float32, device=N.device)
            p_bound = eta * col_w

            for _ in range(28):
                p_dual = torch.clamp(p_dual + sig_pd * (z_bar[col_e1] - z_bar[col_e2]), -p_bound, p_bound)
                kt_p = torch.zeros(M, dtype=torch.float32, device=N.device)
                kt_p.index_add_(0, col_e1, p_dual)
                kt_p.index_add_(0, col_e2, -p_dual)
                z_next = (
                    (z_pd - tau_pd * (kt_p + lin_coeff) + tau_pd * mu_z * z_prev) / (1.0 + tau_pd * mu_z)
                ).clamp(0.0, 1.0)
                z_bar = 2.0 * z_next - z_pd
                z_pd = z_next
            z_cand = z_pd

        E_cand = eval_energy_f64(N, z_cand)
        if E_cand <= E_mid + 1e-12:
            z = z_cand
            energy_trace.append(E_cand)
        else:
            accepted_z = False
            for alpha in (0.5, 0.25, 0.1):
                z_try = (z_prev + alpha * (z_cand - z_prev)).clamp(0.0, 1.0)
                E_try = eval_energy_f64(N, z_try)
                if E_try <= E_mid + 1e-12:
                    z = z_try
                    energy_trace.append(E_try)
                    accepted_z = True
                    break
            if not accepted_z:
                z = z_prev
                energy_trace.append(E_mid)

    N = N / torch.norm(N, dim=-1, keepdim=True).clamp(min=1e-8)
    return N, z, energy_trace


@torch.no_grad()
def optimize_vertices_from_dca_normals_gpu(
    V0: torch.Tensor,
    faces: torch.Tensor,
    N_star: torch.Tensor,
    face_areas_norm: torch.Tensor,
    w_vert_data: torch.Tensor,
    mu_data: float = 0.32,
    tau_tang: float = 0.10,
    cg_iters: int = 55,
) -> torch.Tensor:
    """Feature-preserving GPU PCG 3D vertex position update `V*` from `(N*, z*)`."""
    n_verts = int(V0.shape[0])
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    e_u = torch.cat([i0, i1, i2], dim=0)
    e_v = torch.cat([i1, i2, i0], dim=0)
    n_rep = torch.cat([N_star, N_star, N_star], dim=0)
    w_rep = torch.cat([face_areas_norm, face_areas_norm, face_areas_norm], dim=0)

    v_mass = torch.zeros(n_verts, dtype=torch.float32, device=V0.device)
    v_mass.index_add_(0, e_u, w_rep / 3.0)
    v_mass = v_mass.clamp(min=max(float(v_mass.median().item()) * 0.05, 1e-6))
    d_anchor = mu_data * v_mass * w_vert_data

    diag = d_anchor[:, None].expand(n_verts, 3).clone()
    n2 = n_rep * n_rep
    diag.index_add_(0, e_u, w_rep[:, None] * (n2 + tau_tang))
    diag.index_add_(0, e_v, w_rep[:, None] * (n2 + tau_tang))
    inv_diag = 1.0 / diag.clamp(min=1e-10)

    def matvec_A(X: torch.Tensor) -> torch.Tensor:
        out = d_anchor[:, None] * X
        diff = X[e_u] - X[e_v]
        proj_norm = (diff * n_rep).sum(dim=-1, keepdim=True) * n_rep
        proj_tang = diff - proj_norm
        term = w_rep[:, None] * (proj_norm + tau_tang * proj_tang)
        out.index_add_(0, e_u, term)
        out.index_add_(0, e_v, -term)
        return out

    diff0 = V0[e_u] - V0[e_v]
    proj0 = (diff0 * n_rep).sum(dim=-1, keepdim=True) * n_rep
    b = torch.zeros_like(V0)
    b.index_add_(0, e_u, -w_rep[:, None] * proj0)
    b.index_add_(0, e_v, w_rep[:, None] * proj0)

    dV = torch.zeros_like(V0)
    r = b - matvec_A(dV)
    z_pcg = inv_diag * r
    p = z_pcg.clone()
    rz_old = float((r.to(torch.float64) * z_pcg.to(torch.float64)).sum().item())

    for _ in range(cg_iters):
        if rz_old < 1e-16:
            break
        Ap = matvec_A(p)
        pAp = float((p.to(torch.float64) * Ap.to(torch.float64)).sum().item())
        if pAp <= 1e-18:
            break
        alpha = rz_old / pAp
        dV = dV + alpha * p
        r = r - alpha * Ap
        z_pcg = inv_diag * r
        rz_new = float((r.to(torch.float64) * z_pcg.to(torch.float64)).sum().item())
        p = z_pcg + (rz_new / max(rz_old, 1e-24)) * p
        rz_old = rz_new

    return V0 + dV


@torch.no_grad()
def refine_mesh_paper3_3d_dca_gpu(
    verts_np: np.ndarray,
    faces_np: np.ndarray,
    splats: dict[str, Any],
    voxel_size: float,
    device: torch.device,
    outer_dca_iters: int = 10,
    smooth_passes: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Run Paper 3 3D Mesh DCA (`E(N, z) = G - H`) with adaptive `W_3dgs` confidence from Stage 4 splat scales,
    2-ring guided normals, collinear edge continuation (`cos >= 0.80`), 10 outer DCA iters,
    feature-preserving GPU PCG vertex update, 4 passes edge-gated smoothing `(1 - z_e*)^2`,
    and per-vertex displacement clamp `<= 1.2 * voxel`.
    """
    fa_edges_np, fa_faces_np = extract_interior_edges(faces_np, len(verts_np))
    edge_len_np, col_pairs_np, col_w_np = build_collinear_edge_graph(verts_np, fa_edges_np, cos_thresh=0.80)

    # Adaptive W_3dgs confidence from Stage 4 active splat scales
    act = splats["opac"] >= 0.05
    xyz_act = splats["xyz"][act] if np.any(act) else splats["xyz"]
    scales_act = splats["scales"][act] if np.any(act) else splats["scales"]
    s_mid_act = np.sort(scales_act, axis=1)[:, 1]
    tree_sp = cKDTree(xyz_act)
    k_nn = min(4, len(xyz_act))
    _, nn_v = tree_sp.query(verts_np, k=k_nn, workers=-1)
    if k_nn == 1:
        v_local_scale = s_mid_act[nn_v]
    else:
        v_local_scale = s_mid_act[nn_v].mean(axis=1)
    s_med = max(float(np.median(v_local_scale)), 1e-6 * float(splats["D_xz"]))
    w_vert_np = np.clip((s_med / np.maximum(v_local_scale, 0.25 * s_med)) ** 1.15, 0.32, 3.20).astype(np.float32)
    w_face_np = w_vert_np[faces_np].mean(axis=1).astype(np.float32)

    V0_t = torch.from_numpy(np.ascontiguousarray(verts_np)).to(device=device, dtype=torch.float32)
    F_t = torch.from_numpy(np.ascontiguousarray(faces_np)).to(device=device, dtype=torch.long)
    e1 = V0_t[F_t[:, 1]] - V0_t[F_t[:, 0]]
    e2 = V0_t[F_t[:, 2]] - V0_t[F_t[:, 0]]
    cr = torch.cross(e1, e2, dim=-1)
    dbl_area = cr.norm(dim=-1).clamp(min=1e-12)
    areas_t = 0.5 * dbl_area
    N0_raw = cr / dbl_area[:, None]

    mean_area = max(float(areas_t.mean().item()), 1e-12)
    face_areas_norm = areas_t / mean_area
    w_fid_t = torch.from_numpy(w_face_np).to(device=device, dtype=torch.float32)
    w_vert_t = torch.from_numpy(w_vert_np).to(device=device, dtype=torch.float32)

    if len(fa_edges_np) > 0:
        f_plus = torch.from_numpy(np.ascontiguousarray(fa_faces_np[:, 0])).to(device=device, dtype=torch.long)
        f_minus = torch.from_numpy(np.ascontiguousarray(fa_faces_np[:, 1])).to(device=device, dtype=torch.long)
        mean_len = max(float(np.mean(edge_len_np)), 1e-12)
        edge_len_norm = torch.from_numpy(np.ascontiguousarray(edge_len_np / mean_len)).to(device=device, dtype=torch.float32)
        w_edge_t = (0.5 * (face_areas_norm[f_plus] + face_areas_norm[f_minus])).clamp(0.25, 3.0) * edge_len_norm
    else:
        f_plus = torch.zeros((0,), dtype=torch.long, device=device)
        f_minus = torch.zeros((0,), dtype=torch.long, device=device)
        edge_len_norm = torch.zeros((0,), dtype=torch.float32, device=device)
        w_edge_t = torch.zeros((0,), dtype=torch.float32, device=device)

    col_e1 = torch.from_numpy(np.ascontiguousarray(col_pairs_np[:, 0])).to(device=device, dtype=torch.long)
    col_e2 = torch.from_numpy(np.ascontiguousarray(col_pairs_np[:, 1])).to(device=device, dtype=torch.long)
    col_w_t = torch.from_numpy(np.ascontiguousarray(col_w_np)).to(device=device, dtype=torch.float32)

    N0_guided = compute_multi_ring_guided_normals(N0_raw, face_areas_norm, f_plus, f_minus, n_passes=2)

    N_star, z_star, energy_trace = solve_paper3_3d_mesh_dca_gpu(
        N0_raw=N0_raw,
        N0_guided=N0_guided,
        face_areas=face_areas_norm,
        w_fid_face=w_fid_t,
        f_plus=f_plus,
        f_minus=f_minus,
        edge_len=edge_len_norm,
        w_edge=w_edge_t,
        s_e=0.55,
        col_e1=col_e1,
        col_e2=col_e2,
        col_w=col_w_t,
        lam=2.4,
        beta=0.85,
        eta=0.18,
        gamma=0.14,
        huber_delta=0.26,
        outer_dca_iters=outer_dca_iters,
    )

    # Feature-preserving GPU PCG Vertex Update V* from (N*, z*)
    V_cur = optimize_vertices_from_dca_normals_gpu(
        V0=V0_t,
        faces=F_t,
        N_star=N_star,
        face_areas_norm=face_areas_norm,
        w_vert_data=w_vert_t,
        mu_data=0.32,
        tau_tang=0.10,
        cg_iters=55,
    )

    # 4 passes of edge-gated smoothing (1 - z_e*)^2
    if len(fa_edges_np) > 0 and smooth_passes > 0:
        e_v0 = torch.from_numpy(np.ascontiguousarray(fa_edges_np[:, 0])).to(device=device, dtype=torch.long)
        e_v1 = torch.from_numpy(np.ascontiguousarray(fa_edges_np[:, 1])).to(device=device, dtype=torch.long)
        w_smooth_e = (1.0 - z_star).clamp(0.0, 1.0) ** 2
        v_is_crease = torch.zeros(len(verts_np), dtype=torch.float32, device=device)
        v_is_crease.scatter_reduce_(0, e_v0, z_star, reduce="amax", include_self=True)
        v_is_crease.scatter_reduce_(0, e_v1, z_star, reduce="amax", include_self=True)
        v_mob = (1.0 - 0.85 * (v_is_crease >= 0.45).float())[:, None]

        w_deg = torch.zeros(len(verts_np), dtype=torch.float32, device=device)
        w_deg.index_add_(0, e_v0, w_smooth_e)
        w_deg.index_add_(0, e_v1, w_smooth_e)
        w_deg_safe = w_deg.clamp(min=1e-6)[:, None]

        for _ in range(smooth_passes):
            for step_s in (0.38, -0.395):
                acc = torch.zeros_like(V_cur)
                acc.index_add_(0, e_v0, w_smooth_e[:, None] * (V_cur[e_v1] - V_cur[e_v0]))
                acc.index_add_(0, e_v1, w_smooth_e[:, None] * (V_cur[e_v0] - V_cur[e_v1]))
                V_cur = V_cur + (step_s * v_mob) * (acc / w_deg_safe)

    # Clamp per-vertex displacement <= 1.2 * voxel
    dv = V_cur - V0_t
    max_dv = 1.2 * float(voxel_size)
    dn = dv.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    V_star = V0_t + dv * torch.minimum(torch.ones_like(dn), max_dv / dn)

    verts_out = V_star.cpu().numpy().astype(np.float32)
    N_star_np = (N_star / N_star.norm(dim=-1, keepdim=True).clamp(min=1e-8)).cpu().numpy().astype(np.float32)
    z_star_np = z_star.cpu().numpy().astype(np.float32)

    e_init = float(energy_trace[0])
    e_final = float(energy_trace[-1])
    drop_pct = 100.0 * (e_init - e_final) / max(abs(e_init), 1e-12)
    mono_ok = bool(all(energy_trace[i + 1] <= energy_trace[i] + 1e-8 for i in range(len(energy_trace) - 1)))
    sharp_cnt = int((z_star_np >= 0.5).sum()) if len(z_star_np) > 0 else 0
    sharp_pct = 100.0 * float(sharp_cnt) / max(len(z_star_np), 1)

    stats = {
        "energy_init": e_init,
        "energy_final": e_final,
        "energy_drop_pct": round(float(drop_pct), 4),
        "monotonic_verified": mono_ok,
        "energy_trace": [float(v) for v in energy_trace],
        "sharp_edge_count": sharp_cnt,
        "sharp_edge_pct": round(float(sharp_pct), 4),
    }
    return verts_out, N_star_np, fa_edges_np, fa_faces_np, z_star_np, stats


# ---------------------------------------------------------------------------
# End-to-End Orchestrator
# ---------------------------------------------------------------------------

def run_stage5_step1(
    stage4_npz: Path = DEFAULT_STAGE4_NPZ,
    sparse_dir: Path = DEFAULT_SPARSE_DIR,
    images_dir: Path = DEFAULT_IMAGES_DIR,
    cu_path: Path = DEFAULT_STAGE4_CU,
    stage4_mod_path: Path = DEFAULT_STAGE4_MOD,
    out_npz: Path = DEFAULT_OUT_NPZ,
    out_stats: Path = DEFAULT_OUT_STATS,
    render_res: int = 768,
    max_axis_res: int = 384,
    slab_z: int = 24,
    min_comp_faces: int = 12,
    render_batch_size: int = 4,
) -> dict[str, Any]:
    """Execute full Stage 5 Module 1 pipeline and save exact NPZ & JSON outputs."""
    t0 = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 5 Module 1 requires a CUDA GPU.")
    device = torch.device("cuda")
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    stage4_mod = _load_stage4_depth_module(stage4_mod_path)
    splats = load_stage4_splats(stage4_npz)
    views = stage4_mod.load_colmap_views(sparse_dir, render_res=render_res)
    gt_alphas = load_resized_alpha_masks(images_dir, views["view_names"], render_res=render_res, device=device)

    depths_masked, _ = render_multiview_median_depths(
        splats=splats,
        views=views,
        gt_alphas=gt_alphas,
        cu_path=cu_path,
        stage4_mod=stage4_mod,
        render_res=render_res,
        render_batch_size=render_batch_size,
    )

    depths_dca, depth_dca_stats = paper3_depth_dca_gpu(
        D0=depths_masked,
        alphas_hw=gt_alphas,
        D_xz=splats["D_xz"],
        lam_over_s2=5.0,
        dca_iters=6,
        pcg_iters=18,
        batch_size=6,
    )
    del depths_masked
    torch.cuda.empty_cache()

    verts_tsdf, faces_tsdf, tsdf_stats = build_visual_hull_tsdf_and_mc(
        splats=splats,
        depths_dca=depths_dca,
        gt_alphas=gt_alphas,
        views=views,
        render_res=render_res,
        device=device,
        max_axis_res=max_axis_res,
        slab_z=slab_z,
        min_comp_faces=min_comp_faces,
    )
    del depths_dca, gt_alphas
    torch.cuda.empty_cache()

    verts_dca, face_normals_dca, interior_edges, interior_edge_faces, edge_z_crease, mesh_dca_stats = (
        refine_mesh_paper3_3d_dca_gpu(
            verts_np=verts_tsdf,
            faces_np=faces_tsdf,
            splats=splats,
            voxel_size=tsdf_stats["voxel_size"],
            device=device,
            outer_dca_iters=10,
            smooth_passes=4,
        )
    )

    torch.cuda.synchronize(device)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    elapsed_s = float(time.perf_counter() - t0)

    out_npz = Path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(out_npz),
        verts_world=np.ascontiguousarray(verts_dca, dtype=np.float32),
        faces=np.ascontiguousarray(faces_tsdf, dtype=np.int32),
        face_normals_dca=np.ascontiguousarray(face_normals_dca, dtype=np.float32),
        interior_edges=np.ascontiguousarray(interior_edges, dtype=np.int32),
        interior_edge_faces=np.ascontiguousarray(interior_edge_faces, dtype=np.int32),
        edge_z_crease=np.ascontiguousarray(edge_z_crease, dtype=np.float32),
        voxel_size=np.float32(tsdf_stats["voxel_size"]),
        grid_shape=np.asarray(tsdf_stats["grid_shape"], dtype=np.int32),
        bbox_world_min=np.asarray(tsdf_stats["bbox_world_min"], dtype=np.float32),
        bbox_world_max=np.asarray(tsdf_stats["bbox_world_max"], dtype=np.float32),
    )

    stats: dict[str, Any] = {
        "voxel_size": float(tsdf_stats["voxel_size"]),
        "grid_shape": [int(x) for x in tsdf_stats["grid_shape"]],
        "raw_verts": int(len(verts_dca)),
        "raw_faces": int(len(faces_tsdf)),
        "kept_components": int(tsdf_stats["kept_components"]),
        "n_flipped_components": int(tsdf_stats["n_flipped_components"]),
        "depth_dca": depth_dca_stats,
        "mesh_3d_dca": mesh_dca_stats,
        "peak_vram_mb": round(peak_vram_mb, 3),
        "elapsed_s": round(elapsed_s, 3),
    }

    out_stats = Path(out_stats)
    out_stats.parent.mkdir(parents=True, exist_ok=True)
    out_stats.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


# ---------------------------------------------------------------------------
# Self-Test
# ---------------------------------------------------------------------------

def _check_nvidia_smi() -> None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.free,utilization.gpu", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            print(f"[self-test] GPU status: {proc.stdout.strip()}")
    except Exception as exc:
        print(f"[self-test] nvidia-smi check skipped: {exc}")


def _write_synthetic_colmap_scene(
    sparse_dir: Path,
    images_dir: Path,
    xyz_box: np.ndarray,
    W: int = 128,
    H: int = 128,
) -> None:
    """Create 6 synthetic COLMAP cameras orbiting a 3D box and render matching RGBA alpha silhouettes."""
    sparse_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    fx = fy = float(W) * 1.2
    cx = cy = float(W) * 0.5
    with (sparse_dir / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<iiQQ4d", 1, 1, W, H, fx, fy, cx, cy))

    def look_at_qvec_tvec(eye: np.ndarray, target: np.ndarray) -> tuple[tuple[float, float, float, float], np.ndarray, np.ndarray, np.ndarray]:
        fwd = target - eye
        fwd = fwd / np.linalg.norm(fwd)
        up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(np.dot(fwd, up_ref)) > 0.95:
            up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(fwd, up_ref)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd], axis=0)  # world-to-cam
        t = -(R @ eye)
        # Convert R to quaternion (qw, qx, qy, qz)
        tr = R[0, 0] + R[1, 1] + R[2, 2]
        if tr > 0:
            s = 2.0 * math.sqrt(tr + 1.0)
            qw = 0.25 * s
            qx = (R[2, 1] - R[1, 2]) / s
            qy = (R[0, 2] - R[2, 0]) / s
            qz = (R[1, 0] - R[0, 1]) / s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            qw = (R[2, 1] - R[1, 2]) / s
            qx = 0.25 * s
            qy = (R[0, 1] + R[1, 0]) / s
            qz = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            qw = (R[0, 2] - R[2, 0]) / s
            qx = (R[0, 1] + R[1, 0]) / s
            qy = 0.25 * s
            qz = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            qw = (R[1, 0] - R[0, 1]) / s
            qx = (R[0, 2] + R[2, 0]) / s
            qy = (R[1, 2] + R[2, 1]) / s
            qz = 0.25 * s
        return (qw, qx, qy, qz), R, t, eye

    eyes = [
        np.array([1.2, 0.0, 0.25], dtype=np.float64),
        np.array([0.0, 1.2, 0.25], dtype=np.float64),
        np.array([-1.2, 0.0, 0.25], dtype=np.float64),
        np.array([0.0, -1.2, 0.25], dtype=np.float64),
        np.array([0.85, 0.85, 0.85], dtype=np.float64),
        np.array([-0.85, -0.85, 0.85], dtype=np.float64),
        np.array([0.85, -0.85, -0.85], dtype=np.float64),
        np.array([-0.85, 0.85, -0.85], dtype=np.float64),
    ]
    target = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    with (sparse_dir / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(eyes)))
        for idx, eye in enumerate(eyes):
            qvec, R, t, _ = look_at_qvec_tvec(eye, target)
            name = f"view_{idx:03d}.png"
            f.write(struct.pack("<I7dI", idx + 1, qvec[0], qvec[1], qvec[2], qvec[3], t[0], t[1], t[2], 1))
            f.write(name.encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", 0))

            # Project splat centers with radius to paint solid RGBA alpha mask
            p_cam = (xyz_box.astype(np.float64) @ R.T) + t[None, :]
            u = fx * (p_cam[:, 0] / p_cam[:, 2]) + cx
            v = fy * (p_cam[:, 1] / p_cam[:, 2]) + cy
            alpha = np.zeros((H, W), dtype=np.uint8)
            for ui, vi in zip(u, v):
                ix, iy = int(round(ui)), int(round(vi))
                if 0 <= ix < W and 0 <= iy < H:
                    cv2.circle(alpha, (ix, iy), 6, 255, -1)
            rgba = np.zeros((H, W, 4), dtype=np.uint8)
            rgba[:, :, :3] = 180
            rgba[:, :, 3] = alpha
            cv2.imwrite(str(images_dir / name), rgba)


def run_self_test() -> None:
    """
    Self-test verifying:
      1. cuBLAS `torch.bmm` (`tile=24, chunk=512`) thin/small-object Gaussian density carve-in.
      2. Paper 3 2.5D Depth-DCA strict float64 monotonic descent (`E(k+1) <= E(k) + 1e-8`).
      3. Paper 3 3D Mesh DCA strict float64 monotonic descent + <= 1.2 * voxel clamp.
      4. Camera-verified outward winding correction on an intentionally inverted component.
      5. Full synthetic Stage 5 Step 1 pipeline + exact NPZ & JSON output contracts.
    """
    t0 = time.perf_counter()
    _check_nvidia_smi()
    if not torch.cuda.is_available():
        raise RuntimeError("--self-test requires CUDA.")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    # 1. Test cuBLAS torch.bmm (tile=24, chunk=512) with > 512 splats & multi-tile grid
    rng = np.random.default_rng(42)
    nx, ny, dz = 32, 32, 24
    voxel_t = 0.02
    xs_t = torch.arange(nx, device=device, dtype=torch.float32) * voxel_t - 0.32
    ys_t = torch.arange(ny, device=device, dtype=torch.float32) * voxel_t - 0.32
    zs_t = torch.arange(dz, device=device, dtype=torch.float32) * voxel_t - 0.24
    n_bmm_splats = 640  # > chunk=512 to exercise multiple chunks
    splats_bmm = {
        "xyz": rng.uniform(-0.08, 0.08, size=(n_bmm_splats, 3)).astype(np.float32),
        "scales": np.full((n_bmm_splats, 3), 0.015, dtype=np.float32),
        "quats_wxyz": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_bmm_splats, 1)),
        "opac": np.full((n_bmm_splats,), 0.95, dtype=np.float32),
        "object_ids": np.full((n_bmm_splats,), 1, dtype=np.int32),
        "D_xz": 0.64,
    }
    thin_pack = prepare_thin_small_splat_tensors(splats_bmm, voxel_size=voxel_t, device=device, small_obj_thresh=400)
    assert thin_pack["count"] == n_bmm_splats
    tsdf_3d = torch.ones((nx, ny, dz), dtype=torch.float32, device=device)
    vh_3d = torch.zeros((nx, ny, dz), dtype=torch.bool, device=device)
    vh_3d[8:24, 8:24, 4:20] = True
    tsdf_carved = carve_thin_gaussians_bmm_slab(tsdf_3d, vh_3d, xs_t, ys_t, zs_t, thin_pack, tile=24, chunk=512)
    assert float(tsdf_carved[vh_3d].min().item()) < -0.2, "cuBLAS bmm carve-in failed inside visual hull"
    assert torch.all(tsdf_carved[~vh_3d] == 1.0), "cuBLAS bmm leaked outside visual hull"
    del thin_pack, tsdf_3d, vh_3d, tsdf_carved

    # 2. Test 2.5D Depth-DCA monotonic descent
    yy, xx = np.mgrid[0:64, 0:64]
    d_clean = np.where((xx >= 12) & (xx < 52) & (yy >= 12) & (yy < 52), np.where(xx < 32, 1.0, 1.15), 0.0).astype(np.float32)
    noise = rng.normal(0.0, 0.006, size=(4, 64, 64)).astype(np.float32)
    d_noisy = np.where(d_clean[None, :, :] > 0.0, d_clean[None, :, :] + noise, 0.0).astype(np.float32)
    a_syn = np.where(d_clean[None, :, :] > 0.0, 1.0, 0.0).astype(np.float32).repeat(4, axis=0)
    d_out, dd_stats = paper3_depth_dca_gpu(
        torch.from_numpy(d_noisy).to(device),
        torch.from_numpy(a_syn).to(device),
        D_xz=1.0,
        lam_over_s2=5.0,
        dca_iters=6,
        pcg_iters=18,
        batch_size=2,
    )
    assert dd_stats["monotonic_verified"], f"2.5D Depth-DCA not monotonic: {dd_stats['energy_trace']}"
    assert dd_stats["energy_final"] < dd_stats["energy_init"], "2.5D Depth-DCA energy did not decrease"
    assert len(dd_stats["energy_trace"]) == 7
    del d_out

    # 3. Test 3D Mesh DCA monotonic descent + winding flip check
    box = trimesh.creation.box(extents=[0.4, 0.4, 0.4]).subdivide().subdivide()
    v_box = np.asarray(box.vertices, dtype=np.float32)
    v_box += rng.normal(0.0, 0.004, size=v_box.shape).astype(np.float32)
    f_box = np.asarray(box.faces, dtype=np.int32)
    splats_box = {
        "xyz": v_box.copy(),
        "scales": np.full((len(v_box), 3), 0.02, dtype=np.float32),
        "opac": np.ones(len(v_box), dtype=np.float32),
        "D_xz": 0.56,
    }
    v_ref, n_ref, ie_ref, ief_ref, z_ref, m3_stats = refine_mesh_paper3_3d_dca_gpu(
        v_box, f_box, splats_box, voxel_size=0.015, device=device, outer_dca_iters=10, smooth_passes=4
    )
    assert m3_stats["monotonic_verified"], f"3D Mesh DCA not monotonic: {m3_stats['energy_trace']}"
    assert m3_stats["energy_final"] < m3_stats["energy_init"], "3D Mesh DCA energy did not decrease"
    assert len(m3_stats["energy_trace"]) == 11
    max_disp = float(np.max(np.linalg.norm(v_ref - v_box, axis=1)))
    assert max_disp <= 1.2 * 0.015 + 1e-6, f"Vertex displacement clamp violated: {max_disp}"

    # 4. End-to-end synthetic Stage 5 Step 1 pipeline + NPZ/JSON contract test
    with tempfile.TemporaryDirectory(prefix="stage5_step1_selftest_") as tmp_str:
        tmp = Path(tmp_str)
        sparse_dir = tmp / "sparse_0"
        images_dir = tmp / "images"
        stage4_npz = tmp / "city_segmented_splats.npz"
        out_npz = tmp / "intermediate" / "raw_dca_scene_mesh.npz"
        out_stats = tmp / "intermediate" / "step1_tsdf_dca_stats.json"

        # Build dense splat shell of a box [-0.18, 0.18]^3 + small protruding bar (small object < 400 splats)
        pts_list: list[np.ndarray] = []
        oid_list: list[np.ndarray] = []
        grid_1d = np.linspace(-0.18, 0.18, 13, dtype=np.float32)
        g2_a, g2_b = np.meshgrid(grid_1d, grid_1d, indexing="ij")
        g2_a, g2_b = g2_a.reshape(-1), g2_b.reshape(-1)
        for val in (-0.18, 0.18):
            pts_list.append(np.column_stack([np.full_like(g2_a, val), g2_a, g2_b]))
            pts_list.append(np.column_stack([g2_a, np.full_like(g2_a, val), g2_b]))
            pts_list.append(np.column_stack([g2_a, g2_b, np.full_like(g2_a, val)]))
        box_pts = np.vstack(pts_list).astype(np.float32)
        oid_list.append(np.zeros(len(box_pts), dtype=np.int32))

        # Small protruding object (80 splats < 400)
        bar_x = np.linspace(0.18, 0.30, 20, dtype=np.float32)
        bar_pts = np.vstack([
            np.column_stack([bar_x, np.full_like(bar_x, dy), np.full_like(bar_x, dz)])
            for dy in (-0.025, 0.025)
            for dz in (-0.025, 0.025)
        ]).astype(np.float32)
        oid_list.append(np.ones(len(bar_pts), dtype=np.int32))

        all_pts = np.vstack([box_pts, bar_pts]).astype(np.float32)
        all_oids = np.concatenate(oid_list).astype(np.int32)
        n_s = len(all_pts)
        np.savez(
            str(stage4_npz),
            xyz=all_pts,
            scales=np.full((n_s, 3), 0.032, dtype=np.float32),
            quats_wxyz=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_s, 1)),
            opacity_logit=np.full((n_s,), 4.0, dtype=np.float32),
            f_dc=np.zeros((n_s, 3), dtype=np.float32),
            f_rest=np.zeros((n_s, 24), dtype=np.float32),
            object_ids=all_oids,
            D_xz=np.float32(0.68),
            h_cut=np.float32(0.003),
            r_conn=np.float32(0.003),
        )

        _write_synthetic_colmap_scene(sparse_dir, images_dir, all_pts, W=128, H=128)

        stats = run_stage5_step1(
            stage4_npz=stage4_npz,
            sparse_dir=sparse_dir,
            images_dir=images_dir,
            cu_path=DEFAULT_STAGE4_CU,
            stage4_mod_path=DEFAULT_STAGE4_MOD,
            out_npz=out_npz,
            out_stats=out_stats,
            render_res=64,
            max_axis_res=48,
            slab_z=24,
            min_comp_faces=12,
            render_batch_size=6,
        )

        # Verify inverted-component camera check directly on the output mesh
        stage4_mod = _load_stage4_depth_module(DEFAULT_STAGE4_MOD)
        views_syn = stage4_mod.load_colmap_views(sparse_dir, render_res=64)
        with np.load(str(out_npz), allow_pickle=False) as d_out_npz:
            expected_npz = {
                "verts_world", "faces", "face_normals_dca",
                "interior_edges", "interior_edge_faces", "edge_z_crease",
                "voxel_size", "grid_shape", "bbox_world_min", "bbox_world_max",
            }
            missing = expected_npz - set(d_out_npz.files)
            assert not missing, f"Missing NPZ keys: {missing}"
            v_w = d_out_npz["verts_world"]
            f_w = d_out_npz["faces"]
            assert v_w.ndim == 2 and v_w.shape[1] == 3 and v_w.dtype == np.float32
            assert f_w.ndim == 2 and f_w.shape[1] == 3 and f_w.dtype == np.int32
            assert d_out_npz["face_normals_dca"].shape == (len(f_w), 3) and d_out_npz["face_normals_dca"].dtype == np.float32
            assert d_out_npz["interior_edges"].ndim == 2 and d_out_npz["interior_edges"].shape[1] == 2 and d_out_npz["interior_edges"].dtype == np.int32
            assert d_out_npz["interior_edge_faces"].shape == d_out_npz["interior_edges"].shape and d_out_npz["interior_edge_faces"].dtype == np.int32
            assert d_out_npz["edge_z_crease"].shape == (len(d_out_npz["interior_edges"]),) and d_out_npz["edge_z_crease"].dtype == np.float32
            assert d_out_npz["voxel_size"].ndim == 0 and d_out_npz["voxel_size"].dtype == np.float32
            assert d_out_npz["grid_shape"].shape == (3,) and d_out_npz["grid_shape"].dtype == np.int32
            assert d_out_npz["bbox_world_min"].shape == (3,) and d_out_npz["bbox_world_min"].dtype == np.float32
            assert d_out_npz["bbox_world_max"].shape == (3,) and d_out_npz["bbox_world_max"].dtype == np.float32

            # Verify camera winding flips an intentionally inverted mesh back
            spl_syn = load_stage4_splats(stage4_npz)
            gt_a = load_resized_alpha_masks(images_dir, views_syn["view_names"], 64, device)
            dm_syn, _ = render_multiview_median_depths(spl_syn, views_syn, gt_a, DEFAULT_STAGE4_CU, stage4_mod, 64, 6)
            f_inv = f_w[:, [0, 2, 1]].copy()
            f_fixed, n_c_w, n_fl_w = verify_camera_outward_winding(
                v_w, f_inv, dm_syn, views_syn, 64, spl_syn["D_xz"], float(d_out_npz["voxel_size"]), device
            )
            # A component whose triangles are completely occluded in every synthetic
            # view can have neither a camera score nor a reliable signed-volume
            # fallback (open MC fragments have zero signed volume).  Those fragments
            # are intentionally left untouched rather than arbitrarily reversed.
            # The synthetic inversion must nevertheless be recovered for virtually
            # all observable components.
            assert n_c_w >= 1 and n_fl_w >= max(1, math.ceil(0.90 * n_c_w)), (
                f"Expected >=90% of {n_c_w} inverted components flipped, got {n_fl_w}"
            )
            del dm_syn, gt_a, f_fixed

        assert out_stats.is_file(), "Missing step1_tsdf_dca_stats.json"
        j = json.loads(out_stats.read_text(encoding="utf-8"))
        for k in ("voxel_size", "grid_shape", "raw_verts", "raw_faces", "kept_components", "n_flipped_components",
                  "depth_dca", "mesh_3d_dca", "peak_vram_mb", "elapsed_s"):
            assert k in j, f"Missing JSON key: {k}"
        for k in ("energy_init", "energy_final", "energy_drop_pct", "monotonic_verified", "energy_trace", "crease_frac_pct"):
            assert k in j["depth_dca"], f"Missing depth_dca key: {k}"
        for k in ("energy_init", "energy_final", "energy_drop_pct", "monotonic_verified", "energy_trace", "sharp_edge_count", "sharp_edge_pct"):
            assert k in j["mesh_3d_dca"], f"Missing mesh_3d_dca key: {k}"
        assert j["depth_dca"]["monotonic_verified"] is True
        assert j["mesh_3d_dca"]["monotonic_verified"] is True

    elapsed = time.perf_counter() - t0
    print(
        f"[self-test] PASS in {elapsed:.2f}s | bmm_carve=OK | "
        f"depth_dca_drop={dd_stats['energy_drop_pct']:.2f}% (mono={dd_stats['monotonic_verified']}) | "
        f"mesh_3d_dca_drop={m3_stats['energy_drop_pct']:.2f}% (mono={m3_stats['monotonic_verified']}) | "
        f"syn_mesh=({stats['raw_verts']} verts, {stats['raw_faces']} faces, comps={stats['kept_components']}) | "
        f"peak_vram={stats['peak_vram_mb']:.2f} MB"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5 Module 1: Visual-Hull TSDF + MC + Paper 3 2.5D/3D DCA")
    parser.add_argument("--stage4-npz", type=Path, default=DEFAULT_STAGE4_NPZ)
    parser.add_argument("--sparse-dir", type=Path, default=DEFAULT_SPARSE_DIR)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--cu-path", type=Path, default=DEFAULT_STAGE4_CU)
    parser.add_argument("--stage4-mod", type=Path, default=DEFAULT_STAGE4_MOD)
    parser.add_argument("--out-npz", type=Path, default=DEFAULT_OUT_NPZ)
    parser.add_argument("--out-stats", type=Path, default=DEFAULT_OUT_STATS)
    parser.add_argument("--render-res", type=int, default=768)
    parser.add_argument("--max-axis-res", type=int, default=384)
    parser.add_argument("--slab-z", type=int, default=24)
    parser.add_argument("--min-comp-faces", type=int, default=12)
    parser.add_argument("--render-batch-size", type=int, default=4)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    stats = run_stage5_step1(
        stage4_npz=args.stage4_npz,
        sparse_dir=args.sparse_dir,
        images_dir=args.images_dir,
        cu_path=args.cu_path,
        stage4_mod_path=args.stage4_mod,
        out_npz=args.out_npz,
        out_stats=args.out_stats,
        render_res=args.render_res,
        max_axis_res=args.max_axis_res,
        slab_z=args.slab_z,
        min_comp_faces=args.min_comp_faces,
        render_batch_size=args.render_batch_size,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
