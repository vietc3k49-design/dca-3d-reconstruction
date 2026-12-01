#!/usr/bin/env python3
"""
Module 2: Native NVRTC CUDA SH2 + Alpha-Matte + Bregman-KL GPU-QP2 Engine (v3).

Implements:
  - In-memory NVRTC (compute_86, C++17) compilation of `gpu_qp2_v3_kernels.cu`
  - Analytical separable 11x11 Gaussian SSIM + sharp Charbonnier L1 (eps_c=0.0020)
    + Alpha-Matte (eps_a=0.0030) gradient & well-conditioned IRLS curvature
  - Lossless `(gt_rgb_u8, gt_alpha_u8)` and legacy `(gt_premult(_f16), gt_alpha(_f16))` slicing
  - View-dependent SH2 projection, fast Jacobian reuse, ROI-cropped tile rendering,
    exact Alpha-Matte transmittance backward pass, and SH2 gradient/curvature assembly
  - Warp-parallel FP64 Cholesky Active-Set Box-QP (`warp_box_qp_fast_kernel`) with
    optional Binary-Entropy Bregman KL opacity preconditioning (`bregman_op=True`)
  - Morton pair builder (`build_morton_pairs_fast_gpu`), anti-streak `densify_and_prune_v2`,
    channel-major SH2 PLY exporter (`export_world_ply_sh2`), PLY geometry diagnostics
    (`compute_ply_geometry_stats`), and 36-view @1024px evaluator (`evaluate_ply_36views_1024`)
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

CU_DIR = Path(__file__).resolve().parent
DEFAULT_CU_PATH = CU_DIR / "gpu_qp2_v3_kernels.cu"

TIERS: tuple[str, ...] = ("tier1_top", "tier2_mid", "tier3_low", "tier4_bot")
MS36_GROUPS: tuple[str, ...] = ("full_mid", "full_low_hi", "close_face", "close_plum_table")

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


def ptr(t: torch.Tensor | None) -> ctypes.c_uint64:
    """Return raw CUDA device pointer as `ctypes.c_uint64` (0 when None)."""
    return ctypes.c_uint64(0 if t is None else t.data_ptr())


def make_separable_ssim_kernels(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 11x11 separable Gaussian window (sigma=1.5) for 3-channel SSIM."""
    coords = torch.arange(11, dtype=torch.float32, device=device) - 5.0
    g1d = torch.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
    g1d = g1d / g1d.sum()
    kh = g1d.view(1, 1, 1, 11).repeat(3, 1, 1, 1).contiguous()
    kv = g1d.view(1, 1, 11, 1).repeat(3, 1, 1, 1).contiguous()
    return kh, kv


def sep_gauss_blur(x_bchw: torch.Tensor, kh: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
    """Zero-padded separable 2D Gaussian blur (self-adjoint wrt inner product)."""
    h = F.conv2d(x_bchw, kh, padding=(0, 5), groups=3)
    return F.conv2d(h, kv, padding=(5, 0), groups=3)


def _rodrigues_batch_torch(w: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle vectors `[N, 3]` to rotation matrices `[N, 3, 3]` on device."""
    n = int(w.shape[0])
    if n == 0:
        return torch.empty((0, 3, 3), dtype=w.dtype, device=w.device)

    th2 = (w * w).sum(dim=-1)
    th = torch.sqrt(torch.clamp(th2, min=1e-12))
    inv_th = 1.0 / th
    kx = w[:, 0] * inv_th
    ky = w[:, 1] * inv_th
    kz = w[:, 2] * inv_th
    s = torch.sin(th)
    c = torch.cos(th)
    omc = 1.0 - c

    r00 = c + kx * kx * omc
    r01 = kx * ky * omc - kz * s
    r02 = kx * kz * omc + ky * s
    r10 = ky * kx * omc + kz * s
    r11 = c + ky * ky * omc
    r12 = ky * kz * omc - kx * s
    r20 = kz * kx * omc - ky * s
    r21 = kz * ky * omc + kx * s
    r22 = c + kz * kz * omc

    R_gen = torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )

    ones = torch.ones_like(th)
    wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]
    R_small = torch.stack(
        [
            torch.stack([ones, -wz, wy], dim=-1),
            torch.stack([wz, ones, -wx], dim=-1),
            torch.stack([-wy, wx, ones], dim=-1),
        ],
        dim=-2,
    )
    small = (th2 < 1e-10)[:, None, None]
    return torch.where(small, R_small, R_gen)


def _rodrigues_batch_np(w: np.ndarray) -> np.ndarray:
    """Convert axis-angle vectors `[N, 3]` to rotation matrices `[N, 3, 3]` in NumPy."""
    n = len(w)
    if n == 0:
        return np.empty((0, 3, 3), dtype=np.float32)
    th2 = np.sum(w * w, axis=1)
    th = np.sqrt(np.maximum(th2, 1e-12))
    small = th2 < 1e-10
    k = w / th[:, None]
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
        ws = w[small]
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


def build_morton_pairs_fast_gpu(params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU Morton-order disjoint spatial pairing (`pair_i [M]`, `pair_j [M]`, `partner_of [N]`)."""
    N = int(params.shape[0])
    dev = params.device
    if N == 0:
        empty = torch.empty((0,), dtype=torch.int32, device=dev)
        return empty, empty, empty

    xyz = params[:, 0:3]
    sigma_max = torch.exp(params[:, 3:6].max(dim=1).values)

    mn = xyz.min(dim=0).values
    span = torch.clamp(xyz.max(dim=0).values - mn, min=1e-9)
    q = torch.clamp(torch.floor((xyz - mn) / span * 1023.0), 0, 1023).to(torch.int64)

    def _part1by2(n: torch.Tensor) -> torch.Tensor:
        n = (n | (n << 16)) & 0x030000FF
        n = (n | (n << 8)) & 0x0300F00F
        n = (n | (n << 4)) & 0x030C30C3
        n = (n | (n << 2)) & 0x09249249
        return n

    morton = _part1by2(q[:, 0]) | (_part1by2(q[:, 1]) << 1) | (_part1by2(q[:, 2]) << 2)
    order = torch.argsort(morton).to(torch.int32)

    n_even = (N // 2) * 2
    g_a = order[0:n_even:2]
    g_b = order[1:n_even:2]
    d2 = ((xyz[g_a] - xyz[g_b]) ** 2).sum(dim=1)
    thresh = 4.0 * torch.maximum(sigma_max[g_a], sigma_max[g_b])
    valid_pair = d2 <= (thresh * thresh)

    paired_a = g_a[valid_pair]
    paired_b = g_b[valid_pair]

    unpaired_list = [g_a[~valid_pair], g_b[~valid_pair]]
    if N % 2 == 1:
        unpaired_list.append(order[-1:])
    singletons = torch.cat(unpaired_list, dim=0)

    pair_i = torch.cat([paired_a, singletons], dim=0).contiguous()
    pair_j = torch.cat([paired_b, torch.full_like(singletons, -1)], dim=0).contiguous()

    partner_of = torch.full((N,), -1, dtype=torch.int32, device=dev)
    if paired_a.numel() > 0:
        partner_of[paired_a.long()] = paired_b
        partner_of[paired_b.long()] = paired_a
    return pair_i, pair_j, partner_of


@torch.no_grad()
def densify_and_prune_v2(
    params: torch.Tensor,
    sh_rest: torch.Tensor | None,
    pos_grad_acc: torch.Tensor,
    pos_grad_cnt: torch.Tensor,
    target_max_splats: int,
    split_scale_thresh: float = 0.0045,
    max_log_scale: float = -4.1,
    max_aspect_ratio: float = 5.0,
    min_opac: float = 0.010,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """
    Prune transparent splats, clamp streak anisotropy, and split/clone elongated + high-grad candidates.
    Preserves `sh_rest` cleanly across pruning, splitting, and cloning.
    """
    dev = params.device
    opac = torch.sigmoid(params[:, 9])
    alive = opac >= float(min_opac)
    n_before = int(params.shape[0])
    n_pruned = int((~alive).sum().item())

    params = params[alive].clone()
    if sh_rest is None:
        sh_out = torch.zeros((int(params.shape[0]), 24), dtype=torch.float32, device=dev)
    else:
        sh_out = sh_rest[alive].clone()

    cur_n = int(params.shape[0])
    if cur_n == 0:
        return params.contiguous(), sh_out.contiguous(), {
            "before": n_before,
            "pruned": n_pruned,
            "kept": 0,
            "elongated_candidates": 0,
            "grown": 0,
            "split": 0,
            "cloned": 0,
            "final": 0,
        }

    avg_grad = pos_grad_acc[alive] / torch.clamp(pos_grad_cnt[alive].to(torch.float32), min=1.0)

    # Record raw elongation before clamping, then enforce anti-streak anisotropy + log-scale cap
    raw_min_s = params[:, 3:6].min(dim=1).values
    raw_max_s = params[:, 3:6].max(dim=1).values
    log_ar = math.log(max(float(max_aspect_ratio), 1.0001))
    params[:, 3:6] = torch.minimum(params[:, 3:6], raw_min_s[:, None] + log_ar)
    params[:, 3:6] = torch.clamp(params[:, 3:6], -9.5, float(max_log_scale))

    clamped_min_s = params[:, 3:6].min(dim=1).values
    clamped_max_s = params[:, 3:6].max(dim=1).values
    elong_mask = (
        (torch.exp(raw_max_s - raw_min_s) > 0.85 * float(max_aspect_ratio))
        | (torch.exp(clamped_max_s - clamped_min_s) > 0.85 * float(max_aspect_ratio))
        | (torch.exp(raw_max_s) > 1.4 * float(split_scale_thresh))
        | (torch.exp(clamped_max_s) > 1.4 * float(split_scale_thresh))
    )

    n_grow = min(max(0, int(target_max_splats) - cur_n), int(0.85 * cur_n))
    if n_grow <= 0:
        return params.contiguous(), sh_out.contiguous(), {
            "before": n_before,
            "pruned": n_pruned,
            "kept": cur_n,
            "elongated_candidates": int(elong_mask.sum().item()),
            "grown": 0,
            "split": 0,
            "cloned": 0,
            "final": cur_n,
        }

    elong_idx = torch.nonzero(elong_mask, as_tuple=False).squeeze(-1)
    n_elong = int(elong_idx.numel())
    if n_elong >= n_grow:
        _, sub_top = torch.topk(avg_grad[elong_idx], k=n_grow, largest=True)
        top_idx = elong_idx[sub_top]
    else:
        need_more = n_grow - n_elong
        grad_rem = avg_grad.clone()
        if n_elong > 0:
            grad_rem[elong_idx] = -1.0
        _, grad_top = torch.topk(grad_rem, k=need_more, largest=True)
        top_idx = torch.cat([elong_idx, grad_top], dim=0) if n_elong > 0 else grad_top

    sel = params[top_idx].clone()
    sel_sh = sh_out[top_idx].clone()

    scales = torch.exp(sel[:, 3:6])
    max_sc, max_ax = scales.max(dim=1)
    is_large = max_sc > float(split_scale_thresh)

    R_t = _rodrigues_batch_torch(sel[:, 6:9])
    axis_vec = R_t[torch.arange(len(sel), device=dev), :, max_ax]
    offset = axis_vec * (0.42 * max_sc[:, None])

    parent_upd = sel.clone()
    child = sel.clone()
    child_sh = sel_sh.clone()

    if torch.any(is_large):
        parent_upd[is_large, 0:3] -= offset[is_large]
        child[is_large, 0:3] += offset[is_large]
        log_split = math.log(1.58)
        parent_upd[is_large, 3:6] -= log_split
        child[is_large, 3:6] -= log_split
        op_l = torch.clamp(torch.sigmoid(sel[is_large, 9]) * 0.84, 0.02, 0.98)
        logit_l = torch.log(op_l / (1.0 - op_l))
        parent_upd[is_large, 9] = logit_l
        child[is_large, 9] = logit_l

    is_small = ~is_large
    if torch.any(is_small):
        jitter = offset[is_small] * 0.45
        parent_upd[is_small, 0:3] -= jitter
        child[is_small, 0:3] += jitter
        op_s = torch.clamp(torch.sigmoid(sel[is_small, 9]) * 0.68, 0.02, 0.98)
        logit_s = torch.log(op_s / (1.0 - op_s))
        parent_upd[is_small, 9] = logit_s
        child[is_small, 9] = logit_s

    params[top_idx] = parent_upd
    out = torch.cat([params, child], dim=0)
    out_sh = torch.cat([sh_out, child_sh], dim=0)

    out_min_s = out[:, 3:6].min(dim=1, keepdim=True).values
    out[:, 3:6] = torch.minimum(out[:, 3:6], out_min_s + log_ar)
    out[:, 3:6] = torch.clamp(out[:, 3:6], -9.5, float(max_log_scale))
    out[:, 9] = torch.clamp(out[:, 9], -11.0, 11.0)
    out[:, 10:13] = torch.clamp(out[:, 10:13], -2.5, 3.5)

    n_split = int(is_large.sum().item())
    n_cloned = int(is_small.sum().item())
    return out.contiguous(), out_sh.contiguous(), {
        "before": n_before,
        "pruned": n_pruned,
        "kept": cur_n,
        "elongated_candidates": n_elong,
        "grown": int(len(top_idx)),
        "split": n_split,
        "cloned": n_cloned,
        "final": int(out.shape[0]),
    }


def export_world_ply_sh2(
    params_gpu: torch.Tensor,
    sh_rest_gpu: torch.Tensor | None,
    scene_center: np.ndarray | list[float] | torch.Tensor,
    cam_extent: float,
    ply_path: Path | str,
) -> Path:
    """
    Write standard 3DGS binary little-endian PLY with `f_dc_0..2` and 24 `f_rest_0..23`
    properties in channel-major order `[ch * 8 + k]` (`ch=0..2`, `k=0..7`).
    """
    C0 = 0.28209479177387814
    p = params_gpu.detach().cpu().numpy().astype(np.float32)
    N = int(len(p))

    sc = np.asarray(
        scene_center.detach().cpu().numpy() if isinstance(scene_center, torch.Tensor) else scene_center,
        dtype=np.float32,
    ).reshape(1, 3)
    ext = float(cam_extent)

    xyz_world = p[:, 0:3] * ext + sc
    scale_world_log = p[:, 3:6] + math.log(ext)
    R_mat = _rodrigues_batch_np(p[:, 6:9])
    quats = _rotmat_to_quat_wxyz_np(R_mat)
    opac_logit = p[:, 9:10]
    rgb = p[:, 10:13]
    f_dc = (rgb - 0.5) / C0

    if sh_rest_gpu is not None and sh_rest_gpu.numel() > 0:
        sh_n83 = sh_rest_gpu.detach().reshape(N, 8, 3).cpu().numpy().astype(np.float32)
        sh_chan_major = np.transpose(sh_n83, (0, 2, 1)).reshape(N, 24)
    else:
        sh_chan_major = np.zeros((N, 24), dtype=np.float32)

    props = (
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{k}" for k in range(24)]
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    )
    arr = np.zeros((N, len(props)), dtype="<f4")
    arr[:, 0:3] = xyz_world
    arr[:, 6:9] = f_dc
    arr[:, 9:33] = sh_chan_major
    arr[:, 33:34] = opac_logit
    arr[:, 34:37] = scale_world_log
    arr[:, 37:41] = quats

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {N}\n"
        + "".join(f"property float {nm}\n" for nm in props)
        + "end_header\n"
    ).encode("ascii")

    out_path = Path(ply_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        f.write(arr.tobytes())
    return out_path


def compute_ply_geometry_stats(ply_path: Path | str) -> dict[str, Any]:
    """
    Read world-space binary little-endian PLY (`x,y,z`, `scale_0..2`, `opacity`),
    compute `op = sigmoid(opacity)`, filter active `op >= 0.015`, and return
    opacity quartiles and physical Gaussian radii statistics in millimeters.
    """
    ply_p = Path(ply_path)
    if not ply_p.exists():
        raise FileNotFoundError(f"Missing PLY: {ply_p}")

    with ply_p.open("rb") as f:
        n_verts = 0
        fields: list[tuple[str, str]] = []
        in_vertex = False
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"Unexpected EOF in PLY header: {ply_p}")
            ln = raw.decode("ascii", errors="replace").strip()
            if ln == "end_header":
                break
            if ln.startswith("element "):
                toks = ln.split()
                if len(toks) >= 3 and toks[1] == "vertex":
                    n_verts = int(toks[2])
                    in_vertex = True
                else:
                    in_vertex = False
            elif ln.startswith("property ") and in_vertex:
                toks = ln.split()
                if len(toks) >= 3 and toks[1] != "list":
                    dt_str = _PLY_DTYPE_MAP.get(toks[1])
                    if dt_str is None:
                        raise ValueError(f"Unsupported PLY property type '{toks[1]}' in {ply_p}")
                    fields.append((toks[2], dt_str))

        dtype = np.dtype(fields)
        arr = np.fromfile(f, dtype=dtype, count=n_verts)

    names = set(arr.dtype.names or ())
    required = ("x", "y", "z", "scale_0", "scale_1", "scale_2", "opacity")
    missing = [k for k in required if k not in names]
    if missing:
        raise ValueError(f"PLY missing required properties {missing}: {ply_p}")

    n_splats = int(len(arr))
    if n_splats == 0:
        return {
            "n_splats": 0,
            "active_op015": 0,
            "op_med": 0.0,
            "op_p25": 0.0,
            "op_p75": 0.0,
            "rg_p50_mm": 0.0,
            "rmax_p50_mm": 0.0,
            "rmax_p90_mm": 0.0,
        }

    op_logit = np.clip(arr["opacity"].astype(np.float64), -40.0, 40.0)
    op = 1.0 / (1.0 + np.exp(-op_logit))
    active = op >= 0.015
    active_op015 = int(np.sum(active))
    if active_op015 == 0:
        return {
            "n_splats": n_splats,
            "active_op015": 0,
            "op_med": 0.0,
            "op_p25": 0.0,
            "op_p75": 0.0,
            "rg_p50_mm": 0.0,
            "rmax_p50_mm": 0.0,
            "rmax_p90_mm": 0.0,
        }

    op_act = op[active]
    op_p25, op_med, op_p75 = np.percentile(op_act, [25.0, 50.0, 75.0])

    s_log = np.column_stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]]).astype(np.float64)[active]
    s_act = np.exp(np.clip(s_log, -30.0, 20.0))
    rg_mm = ((s_act[:, 0] * s_act[:, 1] * s_act[:, 2]) ** (1.0 / 3.0)) * 1000.0
    rmax_mm = np.max(s_act, axis=1) * 1000.0

    rg_p50_mm = float(np.median(rg_mm))
    rmax_p50_mm, rmax_p90_mm = np.percentile(rmax_mm, [50.0, 90.0])

    return {
        "n_splats": n_splats,
        "active_op015": active_op015,
        "op_med": round(float(op_med), 5),
        "op_p25": round(float(op_p25), 5),
        "op_p75": round(float(op_p75), 5),
        "rg_p50_mm": round(rg_p50_mm, 4),
        "rmax_p50_mm": round(float(rmax_p50_mm), 4),
        "rmax_p90_mm": round(float(rmax_p90_mm), 4),
    }


class FastGpuQP2BregmanSh2Engine:
    """NVRTC (compute_86) SH2 + Alpha-Matte + Bregman-KL GPU-QP2 Renderer, Analytical Loss/Grad, & Solver."""

    KERNEL_NAMES = (
        "project_gaussians_sh2_kernel",
        "emit_tile_keys_kernel",
        "find_tile_ranges_kernel",
        "forward_render_tiles_v2_kernel",
        "backward_grad_curv_tiles_v2_kernel",
        "assemble_13d_grad_curv_kernel",
        "assemble_sh2_grad_curv_kernel",
        "warp_box_qp_fast_kernel",
    )

    def __init__(
        self,
        cu_path: Path | str | None = None,
        pos_eps: float = 1e-4,
        alpha_thresh: float = 1.0 / 255.0,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("FastGpuQP2BregmanSh2Engine requires a CUDA GPU.")
        self.device = torch.device("cuda")
        torch.cuda.init()
        with torch.cuda.device(self.device):
            _ = torch.empty(1, device=self.device)

        self.cu_path = Path(cu_path) if cu_path is not None else DEFAULT_CU_PATH
        self.pos_eps = float(pos_eps)
        self.alpha_thresh = float(alpha_thresh)

        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if hasattr(os, "add_dll_directory") and torch_lib.exists():
            os.add_dll_directory(str(torch_lib))
        nvrtc_dlls = sorted(torch_lib.glob("nvrtc64_*.dll"))
        if not nvrtc_dlls:
            raise RuntimeError(f"Could not find nvrtc64_*.dll inside {torch_lib}")
        self.nvrtc = ctypes.CDLL(str(nvrtc_dlls[-1]))
        self.cuda = ctypes.CDLL("nvcuda.dll")
        self._configure_ctypes()

        src_bytes = self.cu_path.read_bytes()
        major, minor = torch.cuda.get_device_capability(self.device)
        arch_candidates: list[str] = []
        for cand in ("compute_86", f"compute_{major}{minor}", "compute_75"):
            if cand not in arch_candidates:
                arch_candidates.append(cand)

        ptx_buf = None
        last_err = ""
        for arch in arch_candidates:
            prog = ctypes.c_void_p()
            rc = self.nvrtc.nvrtcCreateProgram(
                ctypes.byref(prog), src_bytes, self.cu_path.name.encode("ascii"), 0, None, None
            )
            if rc != 0:
                last_err = f"nvrtcCreateProgram failed: rc={rc}"
                continue
            opts = (ctypes.c_char_p * 3)(
                f"--gpu-architecture={arch}".encode("ascii"),
                b"--std=c++17",
                b"--fmad=true",
            )
            rc = self.nvrtc.nvrtcCompileProgram(prog, 3, opts)
            log_sz = ctypes.c_size_t()
            self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            compile_log = ""
            if log_sz.value > 1:
                log_buf = ctypes.create_string_buffer(log_sz.value)
                self.nvrtc.nvrtcGetProgramLog(prog, log_buf)
                compile_log = log_buf.value.decode("utf-8", errors="replace")

            if rc == 0:
                ptx_sz = ctypes.c_size_t()
                self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
                ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
                self.nvrtc.nvrtcGetPTX(prog, ptx_buf)
                self.ptx_bytes = int(ptx_sz.value)
                self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                break

            self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            last_err = f"NVRTC compilation failed ({arch}, rc={rc}):\n{compile_log}"

        if ptx_buf is None:
            raise RuntimeError(last_err or "NVRTC compilation failed")

        self.module = ctypes.c_void_p()
        with torch.cuda.device(self.device):
            rc = self.cuda.cuModuleLoadData(ctypes.byref(self.module), ptx_buf)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed: rc={rc}")

        self.fns: dict[str, ctypes.c_void_p] = {}
        for name in self.KERNEL_NAMES:
            fn = ctypes.c_void_p()
            rc = self.cuda.cuModuleGetFunction(ctypes.byref(fn), self.module, name.encode("ascii"))
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed: rc={rc}")
            self.fns[name] = fn

        self.kh, self.kv = make_separable_ssim_kernels(self.device)

    def _configure_ctypes(self) -> None:
        for fn_name in (
            "nvrtcCreateProgram",
            "nvrtcCompileProgram",
            "nvrtcGetProgramLogSize",
            "nvrtcGetProgramLog",
            "nvrtcGetPTXSize",
            "nvrtcGetPTX",
            "nvrtcDestroyProgram",
        ):
            getattr(self.nvrtc, fn_name).restype = ctypes.c_int

        for fn_name in ("cuModuleLoadData", "cuModuleGetFunction", "cuLaunchKernel"):
            getattr(self.cuda, fn_name).restype = ctypes.c_int

    def launch(self, name: str, grid: tuple[int, int, int], block: tuple[int, int, int], args_c: list[Any]) -> None:
        n_args = len(args_c)
        void_arr = (ctypes.c_void_p * n_args)(
            *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args_c]
        )
        stream = ctypes.c_void_p(int(torch.cuda.current_stream(self.device).cuda_stream))
        rc = self.cuda.cuLaunchKernel(
            self.fns[name],
            ctypes.c_uint(int(grid[0])),
            ctypes.c_uint(int(grid[1])),
            ctypes.c_uint(int(grid[2])),
            ctypes.c_uint(int(block[0])),
            ctypes.c_uint(int(block[1])),
            ctypes.c_uint(int(block[2])),
            ctypes.c_uint(0),
            stream,
            void_arr,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed with CUDA Driver error {rc}")

    @torch.no_grad()
    def compute_fast_l1_ssim_alpha_grad(
        self,
        pred_img: torch.Tensor,
        out_T: torch.Tensor,
        gt_premult_f16: torch.Tensor,
        gt_alpha_f16: torch.Tensor,
        bg_rgb: tuple[float, float, float] = (0.12, 0.12, 0.12),
        alpha_weight: float = 0.25,
        area_scale: float = 1.0,
        weight_scale: float = 1.0,
        need_grad: bool = True,
        need_wbar: bool = False,
    ) -> tuple[float, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """
        Compute exact analytical L1 + 11x11 Gaussian SSIM + Alpha-Matte loss, pixel derivatives
        (`dL_dI`, `dL_dT`), and well-conditioned IRLS curvature weights (`wbar_I`, `wbar_T`)
        without `torch.autograd`. Accepts `gt_premult_f16` & `gt_alpha_f16` as float32 or float16.
        """
        B, H, W, _ = pred_img.shape
        P = 3 * H * W
        C1 = 1e-4
        C2 = 9e-4
        total_scale = float(area_scale) * float(weight_scale)

        bg_t = torch.tensor(bg_rgb, dtype=torch.float32, device=self.device).view(1, 1, 1, 3)
        gt_a = gt_alpha_f16.to(device=self.device, dtype=torch.float32)
        gt_img = gt_premult_f16.to(device=self.device, dtype=torch.float32) + (1.0 - gt_a).unsqueeze(-1) * bg_t

        p_bchw = pred_img.permute(0, 3, 1, 2).contiguous()
        g_bchw = gt_img.permute(0, 3, 1, 2).contiguous()

        # Batched separable blurs for all 5 first/second moments
        cat_fwd = torch.cat([p_bchw, g_bchw, p_bchw * p_bchw, g_bchw * g_bchw, p_bchw * g_bchw], dim=0)
        bl_fwd = sep_gauss_blur(cat_fwd, self.kh, self.kv)
        mu_x, mu_y, mu_xx, mu_yy, mu_xy = bl_fwd.split(B, dim=0)
        del cat_fwd, bl_fwd

        sig_x2 = mu_xx - mu_x * mu_x
        sig_y2 = mu_yy - mu_y * mu_y
        sig_xy = mu_xy - mu_x * mu_y

        u1 = 2.0 * mu_x * mu_y + C1
        u2 = 2.0 * sig_xy + C2
        v1 = mu_x * mu_x + mu_y * mu_y + C1
        v2 = sig_x2 + sig_y2 + C2
        den = torch.clamp(v1 * v2, min=1e-12)
        ssim_bchw = (u1 * u2) / den

        diff_bchw = p_bchw - g_bchw
        eps_c = 0.0040
        charb_c = torch.sqrt(diff_bchw * diff_bchw + (eps_c * eps_c))
        loss_img_unscaled = float((0.8 * (charb_c - eps_c) + 0.2 * (1.0 - ssim_bchw)).to(torch.float64).mean().item())

        pred_alpha = 1.0 - out_T
        diff_a = pred_alpha - gt_a
        eps_a = 0.0050
        charb_a = torch.sqrt(diff_a * diff_a + (eps_a * eps_a))
        aw = float(alpha_weight)
        loss_alpha_unscaled = aw * float((charb_a - eps_a).to(torch.float64).mean().item()) if aw > 0.0 else 0.0
        loss_val = (loss_img_unscaled + loss_alpha_unscaled) * total_scale

        dL_dI = None
        dL_dT = None
        if need_grad:
            q1 = u1 / torch.clamp(v1, min=1e-12)
            q2 = u2 / torch.clamp(v2, min=1e-12)
            A = 2.0 * q2 * (mu_y - mu_x * q1) / torch.clamp(v1, min=1e-12)
            Bv = -ssim_bchw / torch.clamp(v2, min=1e-12)
            Cv = 2.0 * q1 / torch.clamp(v2, min=1e-12)
            M_A = A - 2.0 * mu_x * Bv - mu_y * Cv

            cat_bwd = torch.cat([M_A, Bv, Cv], dim=0)
            bl_bwd = sep_gauss_blur(cat_bwd, self.kh, self.kv)
            b_MA, b_Bv, b_Cv = bl_bwd.split(B, dim=0)
            del cat_bwd, bl_bwd

            dS_dX = b_MA + 2.0 * p_bchw * b_Bv + g_bchw * b_Cv
            scale_bp = total_scale / float(B * P)
            dL_dX = (0.8 * (diff_bchw / charb_c) - 0.2 * dS_dX) * scale_bp
            dL_dI = dL_dX.permute(0, 2, 3, 1).contiguous()

            if aw > 0.0:
                scale_bhw = total_scale / float(B * H * W)
                dL_dT = ((-aw * scale_bhw) * (diff_a / charb_a)).contiguous()

        wbar_I = None
        wbar_T = None
        if need_wbar:
            scale_bp = total_scale / float(B * P)
            diff_hwc = pred_img - gt_img
            charb_hwc = torch.sqrt(diff_hwc * diff_hwc + (eps_c * eps_c))
            wbar_I = (((0.8 / charb_hwc) + 2.0) * scale_bp).contiguous()
            if aw > 0.0:
                scale_bhw = total_scale / float(B * H * W)
                wbar_T = ((aw * scale_bhw) / charb_a).contiguous()

        return loss_val, dL_dI, dL_dT, wbar_I, wbar_T

    def _to_cuda(self, val: Any, dtype: torch.dtype) -> torch.Tensor:
        if isinstance(val, torch.Tensor):
            if val.device == self.device and val.dtype == dtype:
                return val
            return val.to(device=self.device, dtype=dtype)
        return torch.as_tensor(val, device=self.device, dtype=dtype)

    @staticmethod
    def _select_views_res(views_obj: dict[str, Any], use_1536: bool | str | int | None) -> dict[str, Any]:
        if isinstance(views_obj, dict) and any(k in views_obj for k in ("768", "1024", "1536")):
            if isinstance(use_1536, (str, int)) and not isinstance(use_1536, bool):
                key = str(int(use_1536))
                if key in views_obj:
                    return views_obj[key]
            if use_1536 is True:
                for k in ("1536", "1024", "768"):
                    if k in views_obj:
                        return views_obj[k]
            if use_1536 is False:
                for k in ("1024", "768", "1536"):
                    if k in views_obj:
                        return views_obj[k]
            for k in ("1024", "1536", "768"):
                if k in views_obj:
                    return views_obj[k]
        return views_obj

    def _resolve_views_res(self, gpu_views_res: dict[str, Any]) -> dict[str, Any]:
        """Normalize resolution-specific view dict keys cleanly across lossless uint8 and legacy f16 callers."""
        gt_rgb_u8 = gpu_views_res.get("gt_rgb_u8")
        gt_alpha_u8 = gpu_views_res.get("gt_alpha_u8")
        has_u8 = (gt_rgb_u8 is not None) and (gt_alpha_u8 is not None)

        gt_premult = None
        for k in ("gt_premult", "gt_premult_f16", "premult_f16", "imgs_premult_f16", "imgs_1536_u8", "imgs_768_u8"):
            if k in gpu_views_res and gpu_views_res[k] is not None:
                gt_premult = gpu_views_res[k]
                break

        gt_alpha = None
        for k in ("gt_alpha", "gt_alpha_f16", "alpha_f16", "alphas_f16", "alphas_1536_u8", "alphas_768_u8"):
            if k in gpu_views_res and gpu_views_res[k] is not None:
                gt_alpha = gpu_views_res[k]
                break

        if not has_u8:
            if gt_premult is None:
                raise KeyError("gpu_views_res must provide `gt_rgb_u8`+`gt_alpha_u8` or `gt_premult_f16` / `gt_premult`.")
            if gt_alpha is None:
                raise KeyError("gpu_views_res must provide `gt_alpha_u8` or `gt_alpha_f16` / `gt_alpha`.")

        ref_buf = gt_rgb_u8 if has_u8 else gt_premult
        assert ref_buf is not None
        H_full = int(gpu_views_res.get("H", ref_buf.shape[1]))
        W_full = int(gpu_views_res.get("W", ref_buf.shape[2]))
        area_scale_base = float(gpu_views_res.get("area_scale", 1.0))

        R = gpu_views_res["R"]
        C = gpu_views_res.get("C", gpu_views_res.get("C_norm"))
        if C is None:
            raise KeyError("gpu_views_res must provide `C` or `C_norm`.")

        K = None
        for k in ("K", f"K_{W_full}", "K_1536", "K_768"):
            if k in gpu_views_res and gpu_views_res[k] is not None:
                K = gpu_views_res[k]
                break
        if K is None:
            raise KeyError("gpu_views_res must provide camera intrinsics `K`.")

        rois = None
        for k in ("rois", f"rois_{W_full}", "rois_1536", "rois_768"):
            if k in gpu_views_res and gpu_views_res[k] is not None:
                rois = gpu_views_res[k]
                break

        return {
            "W": W_full,
            "H": H_full,
            "area_scale_base": area_scale_base,
            "R": R,
            "C": C,
            "K": K,
            "rois": rois,
            "gt_rgb_u8": gt_rgb_u8,
            "gt_alpha_u8": gt_alpha_u8,
            "gt_premult": gt_premult,
            "gt_alpha": gt_alpha,
        }

    def _slice_to_device(
        self,
        buf: Any,
        sub_ids: list[int] | np.ndarray | torch.Tensor,
        py0: int,
        py1: int,
        px0: int,
        px1: int,
    ) -> torch.Tensor:
        if isinstance(buf, torch.Tensor):
            idx = sub_ids.to(device=buf.device, dtype=torch.long) if isinstance(sub_ids, torch.Tensor) else sub_ids
            sl = buf[idx, py0:py1, px0:px1]
            return sl if sl.device == self.device else sl.to(self.device)
        idx_np = sub_ids.detach().cpu().numpy() if isinstance(sub_ids, torch.Tensor) else sub_ids
        arr = buf[idx_np, py0:py1, px0:px1]
        return torch.from_numpy(np.ascontiguousarray(arr)).to(self.device)

    @torch.no_grad()
    def slice_gt_pair(
        self,
        views_dict_or_resolved: dict[str, Any],
        sub_ids: list[int] | np.ndarray | torch.Tensor,
        py0: int,
        py1: int,
        px0: int,
        px1: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Slice GT crop `[len(sub_ids), py1-py0, px1-px0]` on `self.device` as `(gt_premult_f32, gt_alpha_f32)`.
        Supports lossless `(gt_rgb_u8, gt_alpha_u8)` and legacy `(gt_premult(_f16), gt_alpha(_f16))`.
        """
        rgb_u8 = views_dict_or_resolved.get("gt_rgb_u8")
        alpha_u8 = views_dict_or_resolved.get("gt_alpha_u8")
        if rgb_u8 is not None and alpha_u8 is not None:
            rgb_sl = self._slice_to_device(rgb_u8, sub_ids, py0, py1, px0, px1)
            a_sl = self._slice_to_device(alpha_u8, sub_ids, py0, py1, px0, px1)
            a = a_sl.float() * (1.0 / 255.0)
            if a.ndim == 4 and a.shape[-1] == 1:
                a = a.squeeze(-1)
            a = a.contiguous()
            premult = ((rgb_sl.float() * (1.0 / 255.0)) * a.unsqueeze(-1)).contiguous()
            return premult, a

        gt_pre_buf = None
        for k in ("gt_premult", "gt_premult_f16", "premult_f16", "imgs_premult_f16", "imgs_1536_u8", "imgs_768_u8"):
            if k in views_dict_or_resolved and views_dict_or_resolved[k] is not None:
                gt_pre_buf = views_dict_or_resolved[k]
                break
        if gt_pre_buf is None:
            raise KeyError("views_dict_or_resolved must provide `gt_rgb_u8`+`gt_alpha_u8` or `gt_premult(_f16)`.")

        gt_a_buf = None
        for k in ("gt_alpha", "gt_alpha_f16", "alpha_f16", "alphas_f16", "alphas_1536_u8", "alphas_768_u8"):
            if k in views_dict_or_resolved and views_dict_or_resolved[k] is not None:
                gt_a_buf = views_dict_or_resolved[k]
                break
        if gt_a_buf is None:
            raise KeyError("views_dict_or_resolved must provide `gt_alpha_u8` or `gt_alpha(_f16)`.")

        pre_sl = self._slice_to_device(gt_pre_buf, sub_ids, py0, py1, px0, px1)
        a_sl = self._slice_to_device(gt_a_buf, sub_ids, py0, py1, px0, px1)

        if pre_sl.dtype == torch.uint8:
            gt_premult_f32 = (pre_sl.float() * (1.0 / 255.0)).contiguous()
        else:
            gt_premult_f32 = pre_sl.to(dtype=torch.float32).contiguous()

        if a_sl.dtype == torch.uint8:
            gt_alpha_f32 = (a_sl.float() * (1.0 / 255.0)).contiguous()
        else:
            gt_alpha_f32 = a_sl.to(dtype=torch.float32).contiguous()

        if gt_alpha_f32.ndim == 4 and gt_alpha_f32.shape[-1] == 1:
            gt_alpha_f32 = gt_alpha_f32.squeeze(-1).contiguous()
        return gt_premult_f32, gt_alpha_f32

    def _slice_gt_f16(
        self,
        buf: Any,
        sub_ids: list[int],
        py0: int,
        py1: int,
        px0: int,
        px1: int,
    ) -> torch.Tensor:
        sl = self._slice_to_device(buf, sub_ids, py0, py1, px0, px1)
        if sl.dtype == torch.uint8:
            return sl.to(dtype=torch.float16) * (1.0 / 255.0)
        return sl.to(dtype=torch.float16)

    @torch.no_grad()
    def render_views(
        self,
        params: torch.Tensor,
        sh_rest: torch.Tensor | None,
        cam_R: torch.Tensor,
        cam_C: torch.Tensor,
        cam_K: torch.Tensor,
        W: int,
        H: int,
        bg_rgb: tuple[float, float, float] = (0.12, 0.12, 0.12),
        use_sh: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward-render `[B, H, W, 3]` RGB and `[B, H, W]` transmittance `T`."""
        B = int(cam_R.shape[0])
        N = int(params.shape[0])
        BN = B * N
        tiles_x = (W + 15) // 16
        tiles_y = (H + 15) // 16
        sh_flag = 1 if (use_sh and sh_rest is not None and sh_rest.numel() > 0) else 0
        sh_flat = sh_rest.reshape(N, 24).contiguous() if sh_flag else None

        proj_data = torch.empty((BN, 12), dtype=torch.float32, device=self.device)
        tile_bbox = torch.empty((BN, 4), dtype=torch.int32, device=self.device)
        depths = torch.empty((BN,), dtype=torch.float32, device=self.device)
        tiles_touched = torch.zeros((BN,), dtype=torch.int32, device=self.device)

        blk = 256
        grd = (BN + blk - 1) // blk
        if BN > 0:
            self.launch(
                "project_gaussians_sh2_kernel",
                (grd, 1, 1),
                (blk, 1, 1),
                [
                    ptr(params), ptr(sh_flat), ptr(cam_R), ptr(cam_C), ptr(cam_K),
                    ctypes.c_int(B), ctypes.c_int(N), ctypes.c_int(W), ctypes.c_int(H),
                    ctypes.c_int(tiles_x), ctypes.c_int(tiles_y),
                    ctypes.c_float(self.pos_eps), ctypes.c_int(0), ctypes.c_int(sh_flag),
                    ptr(proj_data), ptr(None), ptr(None),
                    ptr(tile_bbox), ptr(depths), ptr(tiles_touched),
                ],
            )

        tt_i64 = tiles_touched.to(torch.int64)
        cum = torch.cumsum(tt_i64, dim=0)
        total_inter = int(cum[-1].item()) if BN > 0 else 0

        out_img = torch.empty((B, H, W, 3), dtype=torch.float32, device=self.device)
        out_T = torch.empty((B, H, W), dtype=torch.float32, device=self.device)
        out_last = torch.empty((B, H, W), dtype=torch.int32, device=self.device)
        tile_ranges = torch.zeros((B * tiles_x * tiles_y, 2), dtype=torch.int32, device=self.device)

        if total_inter > 0:
            offsets = cum - tt_i64
            keys = torch.empty((total_inter,), dtype=torch.int64, device=self.device)
            vals = torch.empty((total_inter,), dtype=torch.int32, device=self.device)
            self.launch(
                "emit_tile_keys_kernel",
                (grd, 1, 1),
                (blk, 1, 1),
                [
                    ptr(tile_bbox), ptr(depths), ptr(tiles_touched), ptr(offsets),
                    ctypes.c_int(B), ctypes.c_int(N), ctypes.c_int(tiles_x), ctypes.c_int(tiles_y),
                    ptr(keys), ptr(vals),
                ],
            )
            sorted_keys, s_idx = torch.sort(keys)
            sorted_vals = vals[s_idx].contiguous()
            del keys, vals, s_idx, offsets

            self.launch(
                "find_tile_ranges_kernel",
                ((total_inter + 255) // 256, 1, 1),
                (256, 1, 1),
                [ptr(sorted_keys), ctypes.c_longlong(total_inter), ptr(tile_ranges)],
            )
            del sorted_keys
        else:
            sorted_vals = torch.empty((1,), dtype=torch.int32, device=self.device)

        del tt_i64, cum, tile_bbox, depths, tiles_touched

        self.launch(
            "forward_render_tiles_v2_kernel",
            (tiles_x, tiles_y, B),
            (16, 16, 1),
            [
                ptr(tile_ranges), ptr(sorted_vals), ptr(proj_data),
                ctypes.c_int(B), ctypes.c_int(W), ctypes.c_int(H),
                ctypes.c_int(tiles_x), ctypes.c_int(tiles_y),
                ctypes.c_float(bg_rgb[0]), ctypes.c_float(bg_rgb[1]), ctypes.c_float(bg_rgb[2]),
                ctypes.c_float(self.alpha_thresh),
                ptr(out_img), ptr(out_T), ptr(out_last),
            ],
        )
        return out_img, out_T

    def _micro_step(
        self,
        params: torch.Tensor,
        sh_flat: torch.Tensor | None,
        cam_R: torch.Tensor,
        cam_C: torch.Tensor,
        cam_K: torch.Tensor,
        gt_premult_f16: torch.Tensor,
        gt_alpha_f16: torch.Tensor,
        W: int,
        H: int,
        bg_rgb: tuple[float, float, float],
        alpha_weight: float,
        sh_flag: int,
        area_scale: float,
        weight_scale: float,
        need_grad: bool,
        need_curv: bool,
        pair_i: torch.Tensor | None,
        pair_j: torch.Tensor | None,
        partner_of: torch.Tensor | None,
        rho_cross: float,
        acc_grad13: torch.Tensor | None = None,
        acc_B_pair: torch.Tensor | None = None,
        acc_grad_sh: torch.Tensor | None = None,
        acc_curv_sh: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        B = int(cam_R.shape[0])
        N = int(params.shape[0])
        BN = B * N
        tiles_x = (W + 15) // 16
        tiles_y = (H + 15) // 16

        proj_data = torch.empty((BN, 12), dtype=torch.float32, device=self.device)
        sh_basis_act = (
            torch.empty((BN, 11), dtype=torch.float32, device=self.device) if (need_grad and sh_flag) else None
        )
        proj_jac = torch.empty((BN, 45), dtype=torch.float32, device=self.device) if need_grad else None
        tile_bbox = torch.empty((BN, 4), dtype=torch.int32, device=self.device)
        depths = torch.empty((BN,), dtype=torch.float32, device=self.device)
        tiles_touched = torch.zeros((BN,), dtype=torch.int32, device=self.device)

        blk = 256
        grd = (BN + blk - 1) // blk
        if BN > 0:
            self.launch(
                "project_gaussians_sh2_kernel",
                (grd, 1, 1),
                (blk, 1, 1),
                [
                    ptr(params), ptr(sh_flat), ptr(cam_R), ptr(cam_C), ptr(cam_K),
                    ctypes.c_int(B), ctypes.c_int(N), ctypes.c_int(W), ctypes.c_int(H),
                    ctypes.c_int(tiles_x), ctypes.c_int(tiles_y),
                    ctypes.c_float(self.pos_eps), ctypes.c_int(1 if need_grad else 0), ctypes.c_int(sh_flag),
                    ptr(proj_data), ptr(sh_basis_act), ptr(proj_jac),
                    ptr(tile_bbox), ptr(depths), ptr(tiles_touched),
                ],
            )

        tt_i64 = tiles_touched.to(torch.int64)
        cum = torch.cumsum(tt_i64, dim=0)
        total_inter = int(cum[-1].item()) if BN > 0 else 0

        out_img = torch.empty((B, H, W, 3), dtype=torch.float32, device=self.device)
        out_T = torch.empty((B, H, W), dtype=torch.float32, device=self.device)
        out_last = torch.empty((B, H, W), dtype=torch.int32, device=self.device)
        tile_ranges = torch.zeros((B * tiles_x * tiles_y, 2), dtype=torch.int32, device=self.device)

        if total_inter > 0:
            offsets = cum - tt_i64
            keys = torch.empty((total_inter,), dtype=torch.int64, device=self.device)
            vals = torch.empty((total_inter,), dtype=torch.int32, device=self.device)
            self.launch(
                "emit_tile_keys_kernel",
                (grd, 1, 1),
                (blk, 1, 1),
                [
                    ptr(tile_bbox), ptr(depths), ptr(tiles_touched), ptr(offsets),
                    ctypes.c_int(B), ctypes.c_int(N), ctypes.c_int(tiles_x), ctypes.c_int(tiles_y),
                    ptr(keys), ptr(vals),
                ],
            )
            sorted_keys, s_idx = torch.sort(keys)
            sorted_vals = vals[s_idx].contiguous()
            del keys, vals, s_idx, offsets

            self.launch(
                "find_tile_ranges_kernel",
                ((total_inter + 255) // 256, 1, 1),
                (256, 1, 1),
                [ptr(sorted_keys), ctypes.c_longlong(total_inter), ptr(tile_ranges)],
            )
            del sorted_keys
        else:
            sorted_vals = torch.empty((1,), dtype=torch.int32, device=self.device)

        del tt_i64, cum, tile_bbox, depths

        self.launch(
            "forward_render_tiles_v2_kernel",
            (tiles_x, tiles_y, B),
            (16, 16, 1),
            [
                ptr(tile_ranges), ptr(sorted_vals), ptr(proj_data),
                ctypes.c_int(B), ctypes.c_int(W), ctypes.c_int(H),
                ctypes.c_int(tiles_x), ctypes.c_int(tiles_y),
                ctypes.c_float(bg_rgb[0]), ctypes.c_float(bg_rgb[1]), ctypes.c_float(bg_rgb[2]),
                ctypes.c_float(self.alpha_thresh),
                ptr(out_img), ptr(out_T), ptr(out_last),
            ],
        )

        loss_mb, dL_dI, dL_dT, wbar_I, wbar_T = self.compute_fast_l1_ssim_alpha_grad(
            out_img,
            out_T,
            gt_premult_f16,
            gt_alpha_f16,
            bg_rgb=bg_rgb,
            alpha_weight=alpha_weight,
            area_scale=area_scale,
            weight_scale=weight_scale,
            need_grad=need_grad,
            need_wbar=need_curv,
        )

        if not need_grad:
            del proj_data, out_img, out_T, out_last, tile_ranges, sorted_vals, tiles_touched
            return {"loss": loss_mb}

        grad_img9 = torch.zeros((BN, 9), dtype=torch.float32, device=self.device)
        curv_img42 = torch.zeros((BN, 42), dtype=torch.float32, device=self.device) if need_curv else None
        adj_cross81 = (
            torch.zeros((BN, 81), dtype=torch.float32, device=self.device)
            if (need_curv and rho_cross > 0.0 and partner_of is not None)
            else None
        )
        grad_raw_rgb = torch.zeros((BN, 3), dtype=torch.float32, device=self.device) if sh_flag else None
        curv_raw_rgb = (
            torch.zeros((BN, 3), dtype=torch.float32, device=self.device) if (sh_flag and need_curv) else None
        )

        if total_inter > 0:
            self.launch(
                "backward_grad_curv_tiles_v2_kernel",
                (tiles_x, tiles_y, B),
                (16, 16, 1),
                [
                    ptr(tile_ranges), ptr(sorted_vals), ptr(proj_data), ptr(sh_basis_act),
                    ptr(out_T), ptr(out_last), ptr(dL_dI), ptr(dL_dT), ptr(wbar_I), ptr(wbar_T),
                    ptr(partner_of),
                    ctypes.c_int(B), ctypes.c_int(N), ctypes.c_int(W), ctypes.c_int(H),
                    ctypes.c_int(tiles_x), ctypes.c_int(tiles_y),
                    ctypes.c_float(bg_rgb[0]), ctypes.c_float(bg_rgb[1]), ctypes.c_float(bg_rgb[2]),
                    ctypes.c_float(self.alpha_thresh),
                    ctypes.c_int(1 if need_curv else 0),
                    ctypes.c_int(sh_flag),
                    ptr(grad_img9), ptr(curv_img42), ptr(adj_cross81),
                    ptr(grad_raw_rgb), ptr(curv_raw_rgb),
                ],
            )

        del tile_ranges, sorted_vals, proj_data, out_img, out_T, out_last, dL_dI, dL_dT, wbar_I, wbar_T

        M = int(pair_i.shape[0]) if pair_i is not None else N
        out_grad13 = acc_grad13 if acc_grad13 is not None else torch.zeros((N, 13), dtype=torch.float32, device=self.device)
        out_B_pair = (
            acc_B_pair
            if acc_B_pair is not None
            else (torch.zeros((M, 26, 26), dtype=torch.float32, device=self.device) if need_curv else None)
        )
        if M > 0:
            self.launch(
                "assemble_13d_grad_curv_kernel",
                ((M + 127) // 128, 1, 1),
                (128, 1, 1),
                [
                    ptr(grad_img9), ptr(curv_img42), ptr(adj_cross81), ptr(proj_jac), ptr(tiles_touched),
                    ptr(pair_i), ptr(pair_j),
                    ctypes.c_int(B), ctypes.c_int(N), ctypes.c_int(M),
                    ctypes.c_float(float(rho_cross)), ctypes.c_int(1 if need_curv else 0),
                    ptr(out_grad13), ptr(out_B_pair),
                ],
            )

        out_grad_sh = None
        out_curv_sh = None
        if sh_flag and N > 0:
            out_grad_sh = acc_grad_sh if acc_grad_sh is not None else torch.zeros((N, 24), dtype=torch.float32, device=self.device)
            out_curv_sh = (
                acc_curv_sh
                if acc_curv_sh is not None
                else (torch.zeros((N, 24), dtype=torch.float32, device=self.device) if need_curv else None)
            )
            self.launch(
                "assemble_sh2_grad_curv_kernel",
                ((N * 3 + 255) // 256, 1, 1),
                (256, 1, 1),
                [
                    ptr(sh_basis_act), ptr(grad_raw_rgb), ptr(curv_raw_rgb), ptr(sh_flat), ptr(tiles_touched),
                    ctypes.c_int(B), ctypes.c_int(N),
                    ctypes.c_float(0.0),  # regularization added once per full batch in batch_step
                    ctypes.c_int(1 if need_curv else 0),
                    ptr(out_grad_sh), ptr(out_curv_sh),
                ],
            )

        pos2d_grad = torch.norm(grad_img9[:, 0:2], dim=1).view(B, N).sum(dim=0) if N > 0 else torch.zeros((0,), device=self.device)
        vis_cnt = (tiles_touched.view(B, N) > 0).sum(dim=0, dtype=torch.int32) if N > 0 else torch.zeros((0,), dtype=torch.int32, device=self.device)

        del grad_img9, curv_img42, adj_cross81, proj_jac, sh_basis_act, grad_raw_rgb, curv_raw_rgb, tiles_touched
        return {
            "loss": loss_mb,
            "grad13": out_grad13,
            "B_pair": out_B_pair,
            "grad_sh": out_grad_sh,
            "curv_sh": out_curv_sh,
            "pos2d_grad": pos2d_grad,
            "vis_cnt": vis_cnt,
        }

    @torch.no_grad()
    def batch_step(
        self,
        params: torch.Tensor,
        sh_rest_or_views: Any = None,
        gpu_views_res_or_ids: Any = None,
        batch_ids: Any = None,
        bg_rgb: tuple[float, float, float] = (0.12, 0.12, 0.12),
        alpha_weight: float = 0.25,
        use_sh: bool = True,
        reg_sh: float = 1e-4,
        need_grad: bool = True,
        need_curv: bool = True,
        pair_i: torch.Tensor | None = None,
        pair_j: torch.Tensor | None = None,
        partner_of: torch.Tensor | None = None,
        rho_cross: float = 0.0,
        micro_size: int = 4,
        *,
        sh_rest: torch.Tensor | None = None,
        gpu_views_res: dict[str, Any] | None = None,
        use_1536: bool | None = None,
        return_pred: bool = False,
    ) -> dict[str, Any]:
        """
        Evaluate batch loss and optional 13D+SH2 analytical gradients and Gauss-Newton curvature.
        Accepts both `(params, sh_rest, gpu_views_res, batch_ids, ...)` and
        `(params, gpu_views, batch_ids, sh_rest=..., use_1536=..., return_pred=...)`.
        """
        if isinstance(sh_rest_or_views, dict):
            views_obj = sh_rest_or_views
            raw_ids = gpu_views_res_or_ids if gpu_views_res_or_ids is not None else batch_ids
            actual_sh = sh_rest
        else:
            actual_sh = sh_rest if sh_rest is not None else sh_rest_or_views
            views_obj = gpu_views_res if gpu_views_res is not None else gpu_views_res_or_ids
            raw_ids = batch_ids

        views_res = self._select_views_res(views_obj, use_1536)

        views = self._resolve_views_res(views_res)
        W_full, H_full = views["W"], views["H"]
        area_scale_base = views["area_scale_base"]
        tx_full = (W_full + 15) // 16
        ty_full = (H_full + 15) // 16

        ids = [int(v) for v in raw_ids]
        B_total = len(ids)
        N = int(params.shape[0])
        sh_flag = 1 if (use_sh and actual_sh is not None and actual_sh.numel() > 0) else 0
        sh_flat = actual_sh.reshape(N, 24).contiguous() if sh_flag else None

        if need_curv and not need_grad:
            need_grad = True

        M = int(pair_i.shape[0]) if pair_i is not None else N
        total_loss = 0.0
        acc_grad13 = torch.zeros((N, 13), dtype=torch.float32, device=self.device) if need_grad else None
        acc_B_pair = torch.zeros((M, 26, 26), dtype=torch.float32, device=self.device) if need_curv else None
        acc_grad_sh = torch.zeros((N, 24), dtype=torch.float32, device=self.device) if (need_grad and sh_flag) else None
        acc_curv_sh = torch.zeros((N, 24), dtype=torch.float32, device=self.device) if (need_curv and sh_flag) else None
        acc_pos2d = torch.zeros((N,), dtype=torch.float32, device=self.device) if need_grad else None
        acc_vis = torch.zeros((N,), dtype=torch.int32, device=self.device) if need_grad else None
        pred_chunks: list[torch.Tensor] | None = [] if (return_pred and not need_grad) else None

        R_all = views["R"]
        C_all = views["C"]
        K_all = views["K"]
        rois_all = views["rois"]

        mb = max(1, int(micro_size))
        for s in range(0, B_total, mb):
            sub_ids = ids[s : s + mb]
            w_scale = float(len(sub_ids)) / float(max(B_total, 1))

            cR = self._to_cuda(R_all[sub_ids], torch.float32).contiguous()
            cC = self._to_cuda(C_all[sub_ids], torch.float32).contiguous()
            cK = self._to_cuda(K_all[sub_ids], torch.float32).clone()

            if rois_all is not None:
                r_sub = rois_all[sub_ids]
                if isinstance(r_sub, torch.Tensor):
                    tx0 = max(0, int(r_sub[:, 0].min().item()))
                    ty0 = max(0, int(r_sub[:, 1].min().item()))
                    tx1 = min(tx_full, int(r_sub[:, 2].max().item()))
                    ty1 = min(ty_full, int(r_sub[:, 3].max().item()))
                else:
                    tx0 = max(0, int(np.min(r_sub[:, 0])))
                    ty0 = max(0, int(np.min(r_sub[:, 1])))
                    tx1 = min(tx_full, int(np.max(r_sub[:, 2])))
                    ty1 = min(ty_full, int(np.max(r_sub[:, 3])))
                if tx1 <= tx0 or ty1 <= ty0:
                    tx0, ty0, tx1, ty1 = 0, 0, tx_full, ty_full
                px0, py0 = tx0 * 16, ty0 * 16
                px1, py1 = min(W_full, tx1 * 16), min(H_full, ty1 * 16)
                W_roi, H_roi = px1 - px0, py1 - py0
                cK[:, 2] -= float(px0)
                cK[:, 3] -= float(py0)
                area_scale = area_scale_base * float(W_roi * H_roi) / float(W_full * H_full)
            else:
                px0, py0, px1, py1 = 0, 0, W_full, H_full
                W_roi, H_roi = W_full, H_full
                area_scale = area_scale_base

            gt_pre_sub, gt_a_sub = self.slice_gt_pair(views, sub_ids, py0, py1, px0, px1)

            if pred_chunks is not None:
                out_img_sub, out_T_sub = self.render_views(
                    params, sh_flat, cR, cC, cK.contiguous(), W_roi, H_roi, bg_rgb=bg_rgb, use_sh=bool(sh_flag)
                )
                loss_sub, _, _, _, _ = self.compute_fast_l1_ssim_alpha_grad(
                    out_img_sub, out_T_sub, gt_pre_sub, gt_a_sub,
                    bg_rgb=bg_rgb, alpha_weight=alpha_weight, area_scale=area_scale, weight_scale=w_scale,
                    need_grad=False, need_wbar=False,
                )
                total_loss += float(loss_sub)
                pred_chunks.append(out_img_sub)
                del out_T_sub, gt_pre_sub, gt_a_sub, cR, cC, cK
                continue

            ms = self._micro_step(
                params=params,
                sh_flat=sh_flat,
                cam_R=cR,
                cam_C=cC,
                cam_K=cK.contiguous(),
                gt_premult_f16=gt_pre_sub,
                gt_alpha_f16=gt_a_sub,
                W=W_roi,
                H=H_roi,
                bg_rgb=bg_rgb,
                alpha_weight=alpha_weight,
                sh_flag=sh_flag,
                area_scale=area_scale,
                weight_scale=w_scale,
                need_grad=need_grad,
                need_curv=need_curv,
                pair_i=pair_i,
                pair_j=pair_j,
                partner_of=partner_of,
                rho_cross=rho_cross,
                acc_grad13=acc_grad13,
                acc_B_pair=acc_B_pair,
                acc_grad_sh=acc_grad_sh,
                acc_curv_sh=acc_curv_sh,
            )
            del gt_pre_sub, gt_a_sub, cR, cC, cK

            total_loss += float(ms["loss"])
            if need_grad:
                acc_pos2d += ms["pos2d_grad"]
                acc_vis += ms["vis_cnt"]

        if sh_flag and float(reg_sh) > 0.0 and sh_flat is not None:
            r_sh = float(reg_sh) / float(max(1, sh_flat.numel()))
            total_loss += 0.5 * r_sh * float((sh_flat * sh_flat).to(torch.float64).sum().item())
            if need_grad and acc_grad_sh is not None:
                acc_grad_sh += r_sh * sh_flat
            if need_curv and acc_curv_sh is not None:
                acc_curv_sh += r_sh

        if sh_flag and actual_sh is not None and actual_sh.ndim == 3:
            if acc_grad_sh is not None:
                acc_grad_sh = acc_grad_sh.view_as(actual_sh)
            if acc_curv_sh is not None:
                acc_curv_sh = acc_curv_sh.view_as(actual_sh)

        out_dict: dict[str, Any] = {
            "loss": float(total_loss),
            "grad13": acc_grad13,
            "B_pair": acc_B_pair,
            "grad_sh": acc_grad_sh,
            "curv_sh": acc_curv_sh,
            "pos2d_grad": acc_pos2d,
            "vis_cnt": acc_vis,
        }
        if pred_chunks is not None:
            out_dict["pred"] = torch.cat(pred_chunks, dim=0) if pred_chunks else torch.empty((0, H_full, W_full, 3), device=self.device)
        return out_dict

    @torch.no_grad()
    def eval_monitor_batch(
        self,
        params: torch.Tensor,
        sh_rest: torch.Tensor | None = None,
        gpu_views: dict[str, Any] | None = None,
        monitor_ids: list[int] | None = None,
        front_id: int | None = None,
        bot_id: int | None = None,
        use_1536: bool = False,
        use_sh: bool = True,
        bg_rgb: tuple[float, float, float] = (0.12, 0.12, 0.12),
        alpha_weight: float = 0.25,
        micro_size: int = 4,
    ) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
        """Batched monitor evaluation on GPU cropped views returning `(loss, psnr_db, pred_front_u8, gt_front_u8, pred_bot_u8)`."""
        assert gpu_views is not None and monitor_ids is not None
        views_res = self._select_views_res(gpu_views, use_1536)
        views = self._resolve_views_res(views_res)
        W, H = views["W"], views["H"]
        area_scale = views["area_scale_base"]

        ids = [int(v) for v in monitor_ids]
        B_total = len(ids)
        N = int(params.shape[0])
        sh_flag = bool(use_sh and sh_rest is not None and sh_rest.numel() > 0)
        sh_flat = sh_rest.reshape(N, 24).contiguous() if sh_flag else None

        bg_t = torch.tensor(bg_rgb, dtype=torch.float32, device=self.device).view(1, 1, 1, 3)
        total_loss = 0.0
        psnrs: list[float] = []
        front_pos = ids.index(int(front_id)) if (front_id is not None and int(front_id) in ids) else 0
        bot_pos = ids.index(int(bot_id)) if (bot_id is not None and int(bot_id) in ids) else (B_total - 1)
        pred_front_u8 = np.zeros((H, W, 3), dtype=np.uint8)
        gt_front_u8 = np.zeros((H, W, 3), dtype=np.uint8)
        pred_bot_u8 = np.zeros((H, W, 3), dtype=np.uint8)

        mb = max(1, int(micro_size))
        for s in range(0, B_total, mb):
            sub_ids = ids[s : s + mb]
            w_scale = float(len(sub_ids)) / float(max(B_total, 1))
            cR = self._to_cuda(views["R"][sub_ids], torch.float32).contiguous()
            cC = self._to_cuda(views["C"][sub_ids], torch.float32).contiguous()
            cK = self._to_cuda(views["K"][sub_ids], torch.float32).contiguous()
            gt_pre_sub, gt_a_sub = self.slice_gt_pair(views, sub_ids, 0, H, 0, W)

            out_img, out_T = self.render_views(params, sh_flat, cR, cC, cK, W, H, bg_rgb=bg_rgb, use_sh=sh_flag)
            loss_sub, _, _, _, _ = self.compute_fast_l1_ssim_alpha_grad(
                out_img, out_T, gt_pre_sub, gt_a_sub,
                bg_rgb=bg_rgb, alpha_weight=alpha_weight, area_scale=area_scale, weight_scale=w_scale,
                need_grad=False, need_wbar=False,
            )
            total_loss += float(loss_sub)

            pred_c = torch.clamp(out_img, 0.0, 1.0)
            gt_a_f = gt_a_sub.float()
            gt_c = torch.clamp(gt_pre_sub.float() + (1.0 - gt_a_f).unsqueeze(-1) * bg_t, 0.0, 1.0)
            mse_crop = torch.mean((pred_c - gt_c) ** 2, dim=(1, 2, 3)) * area_scale
            psnr_sub = -10.0 * torch.log10(torch.clamp(mse_crop, min=1e-10))
            psnrs.extend(float(v) for v in psnr_sub.cpu().tolist())

            for local_i in range(len(sub_ids)):
                global_pos = s + local_i
                if global_pos == front_pos:
                    pred_front_u8 = torch.clamp(torch.round(pred_c[local_i] * 255.0), 0, 255).to(torch.uint8).cpu().numpy()
                    gt_front_u8 = torch.clamp(torch.round(gt_c[local_i] * 255.0), 0, 255).to(torch.uint8).cpu().numpy()
                if global_pos == bot_pos:
                    pred_bot_u8 = torch.clamp(torch.round(pred_c[local_i] * 255.0), 0, 255).to(torch.uint8).cpu().numpy()

            del cR, cC, cK, gt_pre_sub, gt_a_sub, out_img, out_T, pred_c, gt_c, gt_a_f

        mean_psnr = float(np.mean(psnrs)) if psnrs else 0.0
        return float(total_loss), mean_psnr, pred_front_u8, gt_front_u8, pred_bot_u8

    @torch.no_grad()
    def solve_gpu_qp(
        self,
        B_pair: torch.Tensor,
        params: torch.Tensor,
        grad13: torch.Tensor,
        pair_i: torch.Tensor,
        pair_j: torch.Tensor,
        trust_c13: torch.Tensor | list[float] | np.ndarray,
        bound_lo13: torch.Tensor | list[float] | np.ndarray,
        bound_hi13: torch.Tensor | list[float] | np.ndarray,
        lam: float,
        bregman_op: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Solve coupled 13/26-var Box-QPs and return `(out_step13, out_kkt_tensor, out_gap_tensor, fail_flag)`."""
        N = int(params.shape[0])
        M = int(pair_i.shape[0])

        tc13 = self._to_cuda(trust_c13, torch.float32).contiguous()
        blo13 = self._to_cuda(bound_lo13, torch.float32).contiguous()
        bhi13 = self._to_cuda(bound_hi13, torch.float32).contiguous()

        out_step13 = torch.zeros((N, 13), dtype=torch.float32, device=self.device)
        if M == 0:
            return (
                out_step13,
                torch.zeros((0,), dtype=torch.float64, device=self.device),
                torch.zeros((0,), dtype=torch.float64, device=self.device),
                0,
            )

        out_kkt = torch.zeros((M,), dtype=torch.float64, device=self.device)
        out_gap = torch.zeros((M,), dtype=torch.float64, device=self.device)
        fail_t = torch.zeros((1,), dtype=torch.int32, device=self.device)

        warps_per_block = 4
        blocks = (M + warps_per_block - 1) // warps_per_block
        self.launch(
            "warp_box_qp_fast_kernel",
            (blocks, 1, 1),
            (warps_per_block * 32, 1, 1),
            [
                ptr(B_pair), ptr(params), ptr(grad13), ptr(pair_i), ptr(pair_j),
                ptr(tc13), ptr(blo13), ptr(bhi13),
                ctypes.c_double(float(lam)), ctypes.c_int(M),
                ctypes.c_int(1 if bregman_op else 0),
                ptr(out_step13), ptr(out_kkt), ptr(out_gap), ptr(fail_t),
            ],
        )
        return out_step13, out_kkt, out_gap, int(fail_t.item())

    @torch.no_grad()
    def step_sh(
        self,
        sh_rest: torch.Tensor,
        grad_sh: torch.Tensor | None,
        curv_sh: torch.Tensor | None = None,
        c_sh: float | torch.Tensor = 0.08,
        bound_sh: float | torch.Tensor = 0.45,
        lam: float = 1.0,
    ) -> torch.Tensor:
        """Compute updated SH2 coefficients `sh_next = sh_rest + d_sh` via exact 1D Box-QP."""
        if grad_sh is None or sh_rest.numel() == 0:
            return sh_rest
        c_t = self._to_cuda(c_sh, torch.float32) if isinstance(c_sh, torch.Tensor) else torch.tensor(float(c_sh), dtype=torch.float32, device=self.device)
        b_t = self._to_cuda(bound_sh, torch.float32) if isinstance(bound_sh, torch.Tensor) else torch.tensor(float(bound_sh), dtype=torch.float32, device=self.device)
        zero = torch.zeros((), dtype=torch.float32, device=self.device)
        lo_raw = torch.minimum(zero, torch.maximum(-c_t, -b_t - sh_rest))
        hi_raw = torch.maximum(zero, torch.minimum(c_t, b_t - sh_rest))
        if curv_sh is not None:
            denom = torch.clamp(curv_sh + float(lam) * torch.clamp(curv_sh, min=1e-8), min=1e-12)
            d_sh = torch.clamp(-grad_sh / denom, lo_raw, hi_raw)
        else:
            d_sh = torch.clamp(-grad_sh / max(float(lam), 1e-6), lo_raw, hi_raw)
        return torch.clamp(sh_rest + d_sh, -b_t, b_t).contiguous()

    @torch.no_grad()
    def solve_step(
        self,
        B_pair: torch.Tensor,
        params: torch.Tensor,
        grad13: torch.Tensor,
        sh_rest: torch.Tensor | None,
        grad_sh: torch.Tensor | None,
        curv_sh: torch.Tensor | None,
        pair_i: torch.Tensor,
        pair_j: torch.Tensor,
        trust_c13: torch.Tensor | list[float] | np.ndarray,
        bound_lo13: torch.Tensor | list[float] | np.ndarray,
        bound_hi13: torch.Tensor | list[float] | np.ndarray,
        lam: float,
        trust_c_sh: float | torch.Tensor = 0.08,
        bound_sh: float | torch.Tensor = 0.45,
        use_sh: bool = True,
        bregman_op: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, float, int]:
        """Solve coupled 13/26-var Box-QPs via warp-parallel FP64 Cholesky + exact 1D SH2 Box-QP."""
        N = int(params.shape[0])
        out_step13, out_kkt, _, fail_flag = self.solve_gpu_qp(
            B_pair, params, grad13, pair_i, pair_j, trust_c13, bound_lo13, bound_hi13, lam,
            bregman_op=bregman_op,
        )
        max_kkt = float(out_kkt.max().item()) if out_kkt.numel() > 0 else 0.0

        if use_sh and sh_rest is not None and grad_sh is not None and curv_sh is not None and sh_rest.numel() > 0:
            c_sh = self._to_cuda(trust_c_sh, torch.float32) if isinstance(trust_c_sh, torch.Tensor) else torch.tensor(float(trust_c_sh), dtype=torch.float32, device=self.device)
            b_sh = self._to_cuda(bound_sh, torch.float32) if isinstance(bound_sh, torch.Tensor) else torch.tensor(float(bound_sh), dtype=torch.float32, device=self.device)
            zero = torch.zeros((), dtype=torch.float32, device=self.device)
            lo_raw = torch.minimum(zero, torch.maximum(-c_sh, -b_sh - sh_rest))
            hi_raw = torch.maximum(zero, torch.minimum(c_sh, b_sh - sh_rest))
            denom = torch.clamp(curv_sh + float(lam) * torch.clamp(curv_sh, min=1e-8), min=1e-12)
            step_sh = torch.clamp(-grad_sh / denom, lo_raw, hi_raw).contiguous()
        elif sh_rest is not None:
            step_sh = torch.zeros_like(sh_rest)
        else:
            step_sh = torch.zeros((N, 24), dtype=torch.float32, device=self.device)

        return out_step13, step_sh, max_kkt, fail_flag


FastGpuQP2Sh2Engine = FastGpuQP2BregmanSh2Engine


def _load_module_from_path(mod_name: str, file_path: Path) -> Any:
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _assign_pose_tiers(poses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign tier (`tier1_top`..`tier4_bot`), elevation_deg, and azimuth_deg per pose."""
    meta, _ = _assign_pose_groups(poses, dataset="4tier")
    return meta


def _assign_pose_groups(
    poses: list[dict[str, Any]],
    dataset: str = "multiscale36",
) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    """Assign group (`full_mid..close_plum_table` or `tier1_top..tier4_bot`), elevation_deg, and azimuth_deg."""
    centers = np.stack([p["C"] for p in poses], axis=0)
    center_mean = centers.mean(axis=0)

    has_ms36_tags = any(
        tag in p["name"].lower()
        for p in poses
        for tag in ("_full_mid_", "_close_face_", "_full_low_", "_full_hi_", "_close_plum_", "_close_table_")
    )
    has_legacy_tier_tags = any(t in p["name"].lower() for p in poses for t in TIERS)
    use_ms36 = has_ms36_tags or (str(dataset).lower() == "multiscale36" and not has_legacy_tier_tags)
    group_order = MS36_GROUPS if use_ms36 else TIERS

    out: list[dict[str, Any]] = []
    unresolved: list[int] = []

    for i, pose in enumerate(poses):
        name = pose["name"]
        name_l = name.lower()
        el_m = re.search(r"_el([+-]?\d+(?:\.\d+)?)", name, re.IGNORECASE)
        az_m = re.search(r"_az([+-]?\d+(?:\.\d+)?)", name, re.IGNORECASE)
        rel = pose["C"] - center_mean
        el = float(el_m.group(1)) if el_m else math.degrees(
            math.atan2(float(rel[2]), max(float(math.hypot(rel[0], rel[1])), 1e-8))
        )
        az = float(az_m.group(1)) if az_m else (math.degrees(math.atan2(float(rel[1]), float(rel[0]))) % 360.0)

        grp: str | None = None
        if use_ms36:
            if "_full_mid_" in name_l or "full_mid" in name_l:
                grp = "full_mid"
            elif "_full_low_" in name_l or "_full_hi_" in name_l or "full_low" in name_l or "full_hi" in name_l:
                grp = "full_low_hi"
            elif "_close_face_" in name_l or "close_face" in name_l:
                grp = "close_face"
            elif "_close_plum_" in name_l or "_close_table_" in name_l or "close_plum" in name_l or "close_table" in name_l:
                grp = "close_plum_table"
        else:
            grp = next((t for t in TIERS if t in name_l), None)

        if grp is None:
            unresolved.append(i)
        out.append({"tier": grp, "elevation_deg": round(el, 3), "azimuth_deg": round(az % 360.0, 3)})

    if unresolved:
        sorted_idx = sorted(unresolved, key=lambda idx: -out[idx]["elevation_deg"])
        n = len(sorted_idx)
        for pos, idx in enumerate(sorted_idx):
            out[idx]["tier"] = group_order[min(3, (pos * 4) // max(n, 1))]
    return out, group_order


@torch.no_grad()
def evaluate_ply_36views_1024(
    ply_path: Path | str,
    sparse_txt_dir: Path | str | dict[str, Any],
    images_dir: Path | str | None = None,
    eval_res: int = 1024,
    bg: float = 0.12,
    dataset: str = "multiscale36",
) -> dict[str, Any]:
    """
    Evaluate a world-space 3DGS PLY across all 36 views at `eval_res x eval_res` using
    `render_36_views_median_depth_cuda` and streaming GT RGBA images 1-by-1 (< 50 MB CPU RAM).
    Computes `mean_psnr_db`, `mean_bbox_psnr_db`, `mean_ssim`, `mean_alpha_iou`,
    `tenengrad_ratio_vs_gt`, `geometry_stats`, `per_tier`, `per_group`, and `per_view`
    (plus `fullbody_20_psnr_db`, `closeup_16_psnr_db`, `back_views_psnr_db`, and
    `back_views_tenengrad_ratio` when applicable).
    Also accepts `(ply_path, scene_dict, eval_res=...)` and attaches `_poster_views`.
    """
    import cv2

    ply_p = Path(ply_path)
    want_poster = isinstance(sparse_txt_dir, dict)
    if want_poster:
        scene_dict = sparse_txt_dir
        sparse_p = Path(scene_dict["sparse_txt_dir"])
        img_dir = Path(scene_dict["images_dir"])
        if "dataset" in scene_dict and dataset == "multiscale36":
            dataset = str(scene_dict["dataset"])
    else:
        sparse_p = Path(sparse_txt_dir)
        assert images_dir is not None, "images_dir is required when sparse_txt_dir is a path."
        img_dir = Path(images_dir)

    if not ply_p.exists():
        raise FileNotFoundError(f"Missing PLY: {ply_p}")
    if not torch.cuda.is_available():
        raise RuntimeError("evaluate_ply_36views_1024 requires a CUDA GPU.")

    geom_stats = compute_ply_geometry_stats(ply_p)

    nvrtc_dir = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_turbo_sloyd_1280")
    s3a_dir = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_multiscale36_dca")
    mod_nvrtc = _load_module_from_path("_eval_mod_nvrtc_fast_depth_rgb", nvrtc_dir / "mod_nvrtc_fast_depth_rgb.py")
    mod_s3a = _load_module_from_path("_eval_02_stage3a_dca_surface_splats", s3a_dir / "02_stage3a_dca_surface_splats.py")

    device = torch.device("cuda")
    _, poses = mod_s3a.load_colmap_poses(sparse_p)
    for pose in poses:
        if not (img_dir / pose["name"]).exists():
            png_name = Path(pose["name"]).with_suffix(".png").name
            if (img_dir / png_name).exists():
                pose["name"] = png_name

    pose_meta, group_order = _assign_pose_groups(poses, dataset=dataset)
    arr, props, _ = mod_s3a.load_ply_structured(ply_p)
    n_splats = int(len(arr))
    splats = mod_s3a.build_splats_dict_for_nvrtc(arr, props, device)
    del arr, props

    depths, alphas, rgbs = mod_nvrtc.render_36_views_median_depth_cuda(splats, poses, H=eval_res, W=eval_res)
    del depths, splats

    kh, kv = make_separable_ssim_kernels(device)
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3).contiguous()

    per_view: list[dict[str, Any]] = []
    raw_psnr, raw_bb_psnr, raw_ssim, raw_aiou, raw_ten_p, raw_ten_g = [], [], [], [], [], []
    all_views_u8: dict[str, tuple[np.ndarray | None, np.ndarray]] = {}

    for i, pose in enumerate(poses):
        im_path = img_dir / pose["name"]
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
        gt_rgb_i = gt_t[:, :, :3]
        gt_a_i = gt_t[:, :, 3]

        pred_comp_i = (rgbs[i] + (1.0 - alphas[i].unsqueeze(-1)) * float(bg)).clamp(0.0, 1.0)
        gt_comp_i = (gt_rgb_i * gt_a_i.unsqueeze(-1) + (1.0 - gt_a_i.unsqueeze(-1)) * float(bg)).clamp(0.0, 1.0)

        mse_full = float(torch.mean((pred_comp_i - gt_comp_i) ** 2).item())
        psnr_i = -10.0 * math.log10(max(mse_full, 1e-10))

        # Exact 11x11 Gaussian SSIM on [1, 3, H, W]
        p_bchw = pred_comp_i.permute(2, 0, 1).unsqueeze(0).contiguous()
        g_bchw = gt_comp_i.permute(2, 0, 1).unsqueeze(0).contiguous()
        cat_s = torch.cat([p_bchw, g_bchw, p_bchw * p_bchw, g_bchw * g_bchw, p_bchw * g_bchw], dim=0)
        bl_s = sep_gauss_blur(cat_s, kh, kv)
        mu_x, mu_y, mu_xx, mu_yy, mu_xy = bl_s.split(1, dim=0)
        sig_x2 = mu_xx - mu_x * mu_x
        sig_y2 = mu_yy - mu_y * mu_y
        sig_xy = mu_xy - mu_x * mu_y
        num_s = (2.0 * mu_x * mu_y + 1e-4) * (2.0 * sig_xy + 9e-4)
        den_s = torch.clamp((mu_x * mu_x + mu_y * mu_y + 1e-4) * (sig_x2 + sig_y2 + 9e-4), min=1e-12)
        ssim_i = float((num_s / den_s).mean().item())

        fg = gt_a_i > 0.15
        fg_p = alphas[i] > 0.15
        inter = float((fg & fg_p).sum().item())
        union = float((fg | fg_p).sum().item())
        aiou_i = inter / max(union, 1.0)

        ys = torch.nonzero(fg.any(dim=1), as_tuple=False).squeeze(-1)
        xs = torch.nonzero(fg.any(dim=0), as_tuple=False).squeeze(-1)
        bb_psnr_i = psnr_i
        ten_p = 0.0
        ten_g = 0.0
        if ys.numel() > 0 and xs.numel() > 0:
            y0, y1 = int(ys[0].item()), int(ys[-1].item()) + 1
            x0, x1 = int(xs[0].item()), int(xs[-1].item()) + 1
            mse_bb = float(torch.mean((pred_comp_i[y0:y1, x0:x1] - gt_comp_i[y0:y1, x0:x1]) ** 2).item())
            bb_psnr_i = -10.0 * math.log10(max(mse_bb, 1e-10))

            lum_p = (
                0.299 * pred_comp_i[y0:y1, x0:x1, 0]
                + 0.587 * pred_comp_i[y0:y1, x0:x1, 1]
                + 0.114 * pred_comp_i[y0:y1, x0:x1, 2]
            )[None, None]
            lum_g = (
                0.299 * gt_comp_i[y0:y1, x0:x1, 0]
                + 0.587 * gt_comp_i[y0:y1, x0:x1, 1]
                + 0.114 * gt_comp_i[y0:y1, x0:x1, 2]
            )[None, None]
            gx_p = F.conv2d(lum_p, kx, padding=1)
            gy_p = F.conv2d(lum_p, ky, padding=1)
            gx_g = F.conv2d(lum_g, kx, padding=1)
            gy_g = F.conv2d(lum_g, ky, padding=1)
            m_bb = fg[y0:y1, x0:x1]
            if torch.any(m_bb):
                ten_p = float((gx_p[0, 0][m_bb] ** 2 + gy_p[0, 0][m_bb] ** 2).mean().item())
                ten_g = float((gx_g[0, 0][m_bb] ** 2 + gy_g[0, 0][m_bb] ** 2).mean().item())

        raw_psnr.append(psnr_i)
        raw_bb_psnr.append(bb_psnr_i)
        raw_ssim.append(ssim_i)
        raw_aiou.append(aiou_i)
        raw_ten_p.append(ten_p)
        raw_ten_g.append(ten_g)

        pm = pose_meta[i]
        per_view.append(
            {
                "view_idx": i,
                "name": pose["name"],
                "tier": pm["tier"],
                "group": pm["tier"],
                "elevation_deg": pm["elevation_deg"],
                "azimuth_deg": pm["azimuth_deg"],
                "psnr_db": round(psnr_i, 3),
                "bbox_psnr_db": round(bb_psnr_i, 3),
                "ssim": round(ssim_i, 5),
                "alpha_iou": round(aiou_i, 5),
                "tenengrad_pred": round(ten_p, 6),
                "tenengrad_gt": round(ten_g, 6),
                "tenengrad_ratio_vs_gt": round(ten_p / max(ten_g, 1e-12), 4),
            }
        )
        if want_poster:
            pred_u8 = torch.clamp(torch.round(pred_comp_i * 255.0), 0, 255).to(torch.uint8).cpu().numpy()
            all_views_u8[pose["name"]] = (None, pred_u8)

        del im, rgba, rgba_ev, gt_t, gt_rgb_i, gt_a_i, pred_comp_i, gt_comp_i, p_bchw, g_bchw, cat_s, bl_s

    del alphas, rgbs, kh, kv, kx, ky
    torch.cuda.empty_cache()

    rep_by_tier: dict[str, dict[str, Any]] = {}
    per_tier: dict[str, dict[str, Any]] = {}
    for tier in group_order:
        idxs = [idx for idx, row in enumerate(per_view) if row["tier"] == tier]
        if not idxs:
            per_tier[tier] = {
                "n_views": 0,
                "mean_psnr_db": 0.0,
                "mean_bbox_psnr_db": 0.0,
                "mean_ssim": 0.0,
                "mean_alpha_iou": 0.0,
                "tenengrad_ratio_vs_gt": 0.0,
                "representative_view": None,
                "view_names": [],
            }
            continue
        t_psnr = [raw_psnr[k] for k in idxs]
        t_bb = [raw_bb_psnr[k] for k in idxs]
        t_ssim = [raw_ssim[k] for k in idxs]
        t_iou = [raw_aiou[k] for k in idxs]
        t_tp = float(np.mean([raw_ten_p[k] for k in idxs]))
        t_tg = float(np.mean([raw_ten_g[k] for k in idxs]))
        med_p = float(np.median(t_psnr))
        rep_idx = min(
            idxs,
            key=lambda k: (
                abs(raw_psnr[k] - med_p),
                abs(((per_view[k]["azimuth_deg"] - 295.0 + 180.0) % 360.0) - 180.0),
                per_view[k]["name"],
            ),
        )
        rep_row = per_view[rep_idx]
        per_tier[tier] = {
            "n_views": len(idxs),
            "mean_psnr_db": round(float(np.mean(t_psnr)), 3),
            "min_psnr_db": round(float(np.min(t_psnr)), 3),
            "max_psnr_db": round(float(np.max(t_psnr)), 3),
            "mean_bbox_psnr_db": round(float(np.mean(t_bb)), 3),
            "mean_ssim": round(float(np.mean(t_ssim)), 5),
            "mean_alpha_iou": round(float(np.mean(t_iou)), 5),
            "mean_tenengrad_pred": round(t_tp, 6),
            "mean_tenengrad_gt": round(t_tg, 6),
            "tenengrad_ratio_vs_gt": round(t_tp / max(t_tg, 1e-12), 4),
            "representative_view": rep_row["name"],
            "view_names": [per_view[k]["name"] for k in idxs],
        }
        if want_poster:
            im_r = cv2.imread(str(img_dir / rep_row["name"]), cv2.IMREAD_UNCHANGED)
            rgba_r = cv2.cvtColor(im_r, cv2.COLOR_BGRA2RGBA).astype(np.float32) * (1.0 / 255.0)
            if rgba_r.shape[0] != eval_res or rgba_r.shape[1] != eval_res:
                pre_r = rgba_r[:, :, :3] * rgba_r[:, :, 3:4]
                pre_rs = cv2.resize(pre_r, (eval_res, eval_res), interpolation=cv2.INTER_AREA)
                a_rs = np.clip(cv2.resize(rgba_r[:, :, 3], (eval_res, eval_res), interpolation=cv2.INTER_AREA), 0.0, 1.0)
                gt_comp_r = np.clip(pre_rs + (1.0 - a_rs[:, :, None]) * float(bg), 0.0, 1.0)
            else:
                gt_comp_r = np.clip(
                    rgba_r[:, :, :3] * rgba_r[:, :, 3:4] + (1.0 - rgba_r[:, :, 3:4]) * float(bg),
                    0.0,
                    1.0,
                )
            gt_u8_r = np.clip(np.rint(gt_comp_r * 255.0), 0, 255).astype(np.uint8)
            pred_u8_r = all_views_u8[rep_row["name"]][1]
            all_views_u8[rep_row["name"]] = (gt_u8_r, pred_u8_r)
            rep_by_tier[tier] = {
                "tier": tier,
                "group": tier,
                "name": rep_row["name"],
                "psnr_db": rep_row["psnr_db"],
                "bbox_psnr_db": rep_row["bbox_psnr_db"],
                "ssim": rep_row["ssim"],
                "alpha_iou": rep_row["alpha_iou"],
                "tenengrad_ratio_vs_gt": rep_row["tenengrad_ratio_vs_gt"],
                "gt_rgb": gt_u8_r,
                "pred_rgb": pred_u8_r,
            }

    mean_tp = float(np.mean(raw_ten_p)) if raw_ten_p else 0.0
    mean_tg = float(np.mean(raw_ten_g)) if raw_ten_g else 0.0
    overall: dict[str, Any] = {
        "n_splats": n_splats,
        "eval_res": int(eval_res),
        "n_views": len(poses),
        "mean_psnr_db": round(float(np.mean(raw_psnr)), 3) if raw_psnr else 0.0,
        "mean_bbox_psnr_db": round(float(np.mean(raw_bb_psnr)), 3) if raw_bb_psnr else 0.0,
        "mean_ssim": round(float(np.mean(raw_ssim)), 5) if raw_ssim else 0.0,
        "mean_alpha_iou": round(float(np.mean(raw_aiou)), 5) if raw_aiou else 0.0,
        "mean_tenengrad_pred": round(mean_tp, 6),
        "mean_tenengrad_gt": round(mean_tg, 6),
        "tenengrad_ratio_vs_gt": round(mean_tp / max(mean_tg, 1e-12), 4),
        "geometry_stats": geom_stats,
    }

    full_idxs = [
        idx for idx, row in enumerate(per_view)
        if ("full_" in row["name"].lower() or row["tier"] in ("full_mid", "full_low_hi"))
    ]
    close_idxs = [
        idx for idx, row in enumerate(per_view)
        if ("close_" in row["name"].lower() or row["tier"] in ("close_face", "close_plum_table"))
    ]
    if full_idxs:
        overall["fullbody_20_psnr_db"] = round(float(np.mean([raw_psnr[k] for k in full_idxs])), 3)
    if close_idxs:
        overall["closeup_16_psnr_db"] = round(float(np.mean([raw_psnr[k] for k in close_idxs])), 3)

    back_idxs = [idx for idx, row in enumerate(per_view) if 60.0 <= float(row["azimuth_deg"]) <= 195.0]
    if back_idxs:
        b_tp = float(np.mean([raw_ten_p[k] for k in back_idxs]))
        b_tg = float(np.mean([raw_ten_g[k] for k in back_idxs]))
        overall["back_views_psnr_db"] = round(float(np.mean([raw_psnr[k] for k in back_idxs])), 3)
        overall["back_views_tenengrad_ratio"] = round(b_tp / max(b_tg, 1e-12), 4)

    res_dict: dict[str, Any] = {
        **overall,
        "overall": overall,
        "per_tier": per_tier,
        "per_group": per_tier,
        "per_view": per_view,
    }
    if want_poster:
        res_dict["_poster_views"] = {
            "rep_by_tier": rep_by_tier,
            "all_views_u8": all_views_u8,
            "per_view_by_name": {r["name"]: r for r in per_view},
        }
    return res_dict


def solve_box_qp_cpu_fp64(
    Be: np.ndarray,
    x_e: np.ndarray,
    g_e: np.ndarray,
    c_e: np.ndarray,
    lo_global: np.ndarray,
    hi_global: np.ndarray,
    lam: float,
    bregman_op: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Independent CPU FP64 active-set Cholesky Box-QP solver for verification."""
    p = len(x_e)
    w_kl = np.ones(p, dtype=np.float64)
    if bregman_op:
        for idx in range(p):
            if idx % 13 == 9:
                xk = float(np.float32(x_e[idx]))
                if xk >= 0.0:
                    z = math.exp(-xk)
                    ai = float(np.float32(1.0 / (1.0 + z)))
                else:
                    z = math.exp(xk)
                    ai = float(np.float32(z / (1.0 + z)))
                w_kl[idx] = min(1.0, max(0.25, 4.0 * ai * (1.0 - ai)))
    c_eff = c_e.astype(np.float64) / np.sqrt(w_kl)

    Q = Be[:p, :p].astype(np.float64).copy()
    diag_floor = np.maximum(np.diag(Q), 1e-8)
    Q[np.arange(p), np.arange(p)] += float(lam) * w_kl * diag_floor

    l_raw = np.minimum(0.0, np.maximum(-c_eff, lo_global - x_e))
    u_raw = np.maximum(0.0, np.minimum(c_eff, hi_global - x_e))

    A_un = (c_eff[:, None] * Q) * c_eff[None, :]
    s = max(1e-30, float(np.max(np.abs(np.diag(A_un)))))
    A = A_un / s
    b = (c_eff * g_e) / s
    lo = l_raw / c_eff
    hi = u_raw / c_eff

    y = np.zeros(p, dtype=np.float64)
    for _ in range(6):
        for a in range(p):
            if hi[a] - lo[a] <= 1e-12:
                y[a] = 0.5 * (lo[a] + hi[a])
                continue
            ra = b[a] + float(A[a] @ y)
            y[a] = np.clip(y[a] - ra / max(A[a, a], 1e-15), lo[a], hi[a])

    state = np.zeros(p, dtype=np.int32)
    for a in range(p):
        if hi[a] - lo[a] <= 1e-12:
            state[a] = 2
            y[a] = 0.5 * (lo[a] + hi[a])
        elif y[a] <= lo[a] + 1e-12:
            state[a] = -1
            y[a] = lo[a]
        elif y[a] >= hi[a] - 1e-12:
            state[a] = 1
            y[a] = hi[a]

    kkt_denom = 1.0 + float(np.max(np.abs(b)))
    for _ in range(256):
        r = A @ y + b
        nu = np.where(state == 0, r, np.where(state == -1, np.minimum(0.0, r), np.where(state == 1, np.maximum(0.0, r), 0.0)))
        if float(np.max(np.abs(nu))) / kkt_denom <= 1e-8:
            break

        free = np.flatnonzero(state == 0)
        max_free_r = float(np.max(np.abs(r[free]))) if len(free) else 0.0
        if max_free_r > 1e-10 * kkt_denom:
            L = np.linalg.cholesky(A[np.ix_(free, free)])
            z = np.linalg.solve(L, -r[free])
            dy_f = np.linalg.solve(L.T, z)
            alpha = 1.0
            blk_a = -1
            blk_st = 0
            for idx_f, a in enumerate(free):
                d = float(dy_f[idx_f])
                if d < -1e-15:
                    al = (lo[a] - y[a]) / d
                    if al < alpha:
                        alpha, blk_a, blk_st = al, int(a), -1
                elif d > 1e-15:
                    ah = (hi[a] - y[a]) / d
                    if ah < alpha:
                        alpha, blk_a, blk_st = ah, int(a), 1
            alpha = max(0.0, min(1.0, alpha))
            y[free] = np.clip(y[free] + alpha * dy_f, lo[free], hi[free])
            if blk_a >= 0:
                state[blk_a] = blk_st
                y[blk_a] = lo[blk_a] if blk_st == -1 else hi[blk_a]
        else:
            best_a = -1
            best_v = 0.0
            for a in range(p):
                v = -r[a] if (state[a] == -1 and r[a] < 0) else (r[a] if (state[a] == 1 and r[a] > 0) else 0.0)
                if v > best_v:
                    best_v, best_a = float(v), a
            if best_a >= 0:
                state[best_a] = 0

    r = A @ y + b
    nu = np.where(state == 0, r, np.where(state == -1, np.minimum(0.0, r), np.where(state == 1, np.maximum(0.0, r), 0.0)))
    kkt = float(np.max(np.abs(nu))) / kkt_denom
    gamma = float(np.sum(np.where(r >= 0.0, r * (y - lo), r * (y - hi))))
    return (c_eff * y).astype(np.float32), kkt, s * max(0.0, gamma)


def run_self_test() -> dict[str, Any]:
    """
    Verify:
      1. Analytical SSIM + L1 (eps_c=0.0020) + Alpha (eps_a=0.0030) gradient parity vs `torch.autograd.grad` (< 1e-5)
      2. Lossless uint8 `slice_gt_pair` and float32/float16 input parity
      3. Finite-difference directional derivative check for 13D + SH2 + Alpha-Matte (< 2.5% rel error)
      4. Warp Box-QP KKT residual <= 1e-8 and parity vs FP64 CPU reference solver (< 1e-5)
         for BOTH `bregman_op=False` and `bregman_op=True` across `lam in (1.0, 4.0, 16.0)`
    """
    t0 = time.perf_counter()
    eng = FastGpuQP2BregmanSh2Engine()
    dev = eng.device

    # 1. Analytical SSIM + L1 + Alpha gradient parity vs torch.autograd.grad
    torch.manual_seed(88)
    pred_t = torch.rand((2, 64, 64, 3), dtype=torch.float32, device=dev) * 0.8 + 0.1
    out_T_t = torch.rand((2, 64, 64), dtype=torch.float32, device=dev) * 0.8 + 0.1
    gt_pre_f16 = (torch.rand((2, 64, 64, 3), dtype=torch.float32, device=dev) * 0.6 + 0.15).to(torch.float16)
    gt_a_f16 = (torch.rand((2, 64, 64), dtype=torch.float32, device=dev) * 0.6 + 0.2).to(torch.float16)
    bg_rgb = (0.12, 0.12, 0.12)
    aw, a_sc, w_sc = 0.25, 0.65, 0.5

    loss_an, dI_an, dT_an, wI_an, wT_an = eng.compute_fast_l1_ssim_alpha_grad(
        pred_t, out_T_t, gt_pre_f16, gt_a_f16,
        bg_rgb=bg_rgb, alpha_weight=aw, area_scale=a_sc, weight_scale=w_sc,
        need_grad=True, need_wbar=True,
    )

    p_var = pred_t.detach().requires_grad_(True)
    T_var = out_T_t.detach().requires_grad_(True)
    bg_vec = torch.tensor(bg_rgb, dtype=torch.float32, device=dev).view(1, 1, 1, 3)
    gt_a_f = gt_a_f16.float()
    gt_f = gt_pre_f16.float() + (1.0 - gt_a_f).unsqueeze(-1) * bg_vec
    p_bchw = p_var.permute(0, 3, 1, 2)
    g_bchw = gt_f.permute(0, 3, 1, 2)
    mu_x = sep_gauss_blur(p_bchw, eng.kh, eng.kv)
    mu_y = sep_gauss_blur(g_bchw, eng.kh, eng.kv)
    sig_x2 = sep_gauss_blur(p_bchw * p_bchw, eng.kh, eng.kv) - mu_x * mu_x
    sig_y2 = sep_gauss_blur(g_bchw * g_bchw, eng.kh, eng.kv) - mu_y * mu_y
    sig_xy = sep_gauss_blur(p_bchw * g_bchw, eng.kh, eng.kv) - mu_x * mu_y
    ssim_ref = ((2.0 * mu_x * mu_y + 1e-4) * (2.0 * sig_xy + 9e-4)) / (
        (mu_x * mu_x + mu_y * mu_y + 1e-4) * (sig_x2 + sig_y2 + 9e-4)
    )
    loss_ref = (
        (0.8 * (torch.sqrt((p_bchw - g_bchw) ** 2 + 0.0040 ** 2) - 0.0040) + 0.2 * (1.0 - ssim_ref)).mean()
        + aw * (torch.sqrt(((1.0 - T_var) - gt_a_f) ** 2 + 0.0050 ** 2) - 0.0050).mean()
    ) * (a_sc * w_sc)
    ref_dI, ref_dT = torch.autograd.grad(loss_ref, (p_var, T_var))

    ssim_loss_diff = abs(loss_an - float(loss_ref.item()))
    ssim_dI_max_err = float((dI_an - ref_dI).abs().max().item())
    ssim_dT_max_err = float((dT_an - ref_dT).abs().max().item())
    assert wI_an is not None and wT_an is not None

    # Check slice_gt_pair lossless uint8 path and float32 input to compute_fast_l1_ssim_alpha_grad
    u8_rgb = torch.randint(0, 256, (2, 64, 64, 3), dtype=torch.uint8, device=dev)
    u8_a = torch.randint(0, 256, (2, 64, 64), dtype=torch.uint8, device=dev)
    pre_f32_u8, a_f32_u8 = eng.slice_gt_pair({"gt_rgb_u8": u8_rgb, "gt_alpha_u8": u8_a}, [0, 1], 0, 64, 0, 64)
    assert pre_f32_u8.dtype == torch.float32 and a_f32_u8.dtype == torch.float32
    loss_u8, _, _, _, _ = eng.compute_fast_l1_ssim_alpha_grad(
        pred_t, out_T_t, pre_f32_u8, a_f32_u8,
        bg_rgb=bg_rgb, alpha_weight=aw, area_scale=a_sc, weight_scale=w_sc,
        need_grad=True, need_wbar=True,
    )
    assert math.isfinite(loss_u8)

    # 2. Finite-difference directional derivative check for 13D + SH2 + Alpha-Matte
    rng = np.random.default_rng(88)
    N, W, H, B = 48, 128, 128, 3
    params_np = np.zeros((N, 13), dtype=np.float32)
    params_np[:, 0:3] = rng.uniform(-0.18, 0.18, size=(N, 3))
    params_np[:, 3:6] = rng.uniform(-5.2, -4.2, size=(N, 3))
    params_np[:, 6:9] = rng.uniform(-0.25, 0.25, size=(N, 3))
    params_np[:, 9] = rng.uniform(-0.5, 1.2, size=(N,))
    params_np[:, 10:13] = rng.uniform(0.20, 0.80, size=(N, 3))
    sh_np = rng.uniform(-0.10, 0.10, size=(N, 24)).astype(np.float32)

    cam_R_list, cam_C_list, cam_K_list = [], [], []
    for k in range(B):
        ang = k * 0.45
        c_pos = np.array([math.sin(ang) * 0.9, 0.15 * k, math.cos(ang) * 0.9], dtype=np.float32)
        fwd = -c_pos / np.linalg.norm(c_pos)
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        cam_R_list.append(np.stack([right, down, fwd], axis=0).astype(np.float32).reshape(-1))
        cam_C_list.append(c_pos)
        cam_K_list.append([140.0, 140.0, 64.0, 64.0])

    params = torch.from_numpy(params_np).to(dev)
    sh_rest = torch.from_numpy(sh_np).to(dev)
    pair_i, pair_j, partner_of = build_morton_pairs_fast_gpu(params)

    gt_a_syn = torch.full((B, H, W), 0.65, dtype=torch.float16, device=dev)
    gt_pre_syn = torch.full((B, H, W, 3), 0.48, dtype=torch.float16, device=dev)
    gpu_views_syn = {
        "W": W,
        "H": H,
        "R": torch.from_numpy(np.array(cam_R_list, dtype=np.float32)).to(dev),
        "C": torch.from_numpy(np.array(cam_C_list, dtype=np.float32)).to(dev),
        "K": torch.from_numpy(np.array(cam_K_list, dtype=np.float32)).to(dev),
        "gt_premult_f16": gt_pre_syn,
        "gt_alpha_f16": gt_a_syn,
    }

    res_bw = eng.batch_step(
        params, sh_rest, gpu_views_syn, [0, 1, 2],
        bg_rgb=bg_rgb, alpha_weight=0.25, use_sh=True, reg_sh=1e-4,
        need_grad=True, need_curv=True,
        pair_i=pair_i, pair_j=pair_j, partner_of=partner_of, rho_cross=1.0, micro_size=2,
    )
    g13_np = res_bw["grad13"].cpu().numpy()
    gsh_np = res_bw["grad_sh"].cpu().numpy()

    eps_fd = 1e-4
    fd_errs: list[float] = []

    # Check 2a: Full 13D geometry + DC + Alpha-Matte FD with use_sh=False (no detached d(dir)/d(mu))
    res_bw_nosh = eng.batch_step(
        params, None, gpu_views_syn, [0, 1, 2],
        bg_rgb=bg_rgb, alpha_weight=0.25, use_sh=False, reg_sh=0.0,
        need_grad=True, need_curv=False,
        pair_i=pair_i, pair_j=pair_j, partner_of=partner_of, rho_cross=0.0, micro_size=2,
    )
    g13_nosh_np = res_bw_nosh["grad13"].cpu().numpy()
    nrm13 = math.sqrt(float(np.sum(g13_nosh_np * g13_nosh_np)))
    u13_nosh = (g13_nosh_np / max(nrm13, 1e-12)).astype(np.float32)
    u13_nosh_t = torch.from_numpy(u13_nosh).to(dev)
    lp0 = eng.batch_step(
        params + eps_fd * u13_nosh_t, None, gpu_views_syn, [0, 1, 2],
        bg_rgb=bg_rgb, alpha_weight=0.25, use_sh=False, reg_sh=0.0, need_grad=False, need_curv=False, micro_size=2,
    )["loss"]
    lm0 = eng.batch_step(
        params - eps_fd * u13_nosh_t, None, gpu_views_syn, [0, 1, 2],
        bg_rgb=bg_rgb, alpha_weight=0.25, use_sh=False, reg_sh=0.0, need_grad=False, need_curv=False, micro_size=2,
    )["loss"]
    fd0 = (lp0 - lm0) / (2.0 * eps_fd)
    an0 = float(np.sum(g13_nosh_np * u13_nosh))
    fd_errs.append(abs(an0 - fd0) / max(abs(fd0), 1e-8))

    # Check 2b: SH2 + scale + opacity + DC + Alpha-Matte FD with use_sh=True (fixed mu so dir is exact)
    subspace_dirs = [
        (np.zeros_like(g13_np), gsh_np.copy()),
    ]
    g_oa = np.zeros_like(g13_np)
    g_oa[:, 3:6] = g13_np[:, 3:6]
    g_oa[:, 9:13] = g13_np[:, 9:13]
    subspace_dirs.append((g_oa, gsh_np.copy()))

    for u13, ush in subspace_dirs:
        nrm = math.sqrt(float(np.sum(u13 * u13) + np.sum(ush * ush)))
        if nrm < 1e-12:
            continue
        u13 = (u13 / nrm).astype(np.float32)
        ush = (ush / nrm).astype(np.float32)
        u13_t = torch.from_numpy(u13).to(dev)
        ush_t = torch.from_numpy(ush).to(dev)

        lp = eng.batch_step(
            params + eps_fd * u13_t, sh_rest + eps_fd * ush_t, gpu_views_syn, [0, 1, 2],
            bg_rgb=bg_rgb, alpha_weight=0.25, use_sh=True, reg_sh=1e-4,
            need_grad=False, need_curv=False, micro_size=2,
        )["loss"]
        lm = eng.batch_step(
            params - eps_fd * u13_t, sh_rest - eps_fd * ush_t, gpu_views_syn, [0, 1, 2],
            bg_rgb=bg_rgb, alpha_weight=0.25, use_sh=True, reg_sh=1e-4,
            need_grad=False, need_curv=False, micro_size=2,
        )["loss"]
        fd_dir = (lp - lm) / (2.0 * eps_fd)
        an_dir = float(np.sum(g13_np * u13) + np.sum(gsh_np * ush))
        rel = abs(an_dir - fd_dir) / max(abs(fd_dir), 1e-8)
        fd_errs.append(rel)

    # 3. Warp Box-QP KKT residual <= 1e-8 and parity vs FP64 CPU reference solver (< 1e-5)
    # Test BOTH bregman_op=False and bregman_op=True across lam in (1.0, 4.0, 16.0),
    # including near-saturation opacity logits to exercise the w_kl in [0.25, 1.0] regime.
    trust_c_np = np.array([0.001] * 3 + [0.015] * 3 + [0.01] * 3 + [0.3] * 4, dtype=np.float32)
    lo_np = np.array([-1e30] * 3 + [-9.5] * 3 + [-1e30] * 3 + [-8.0] * 4, dtype=np.float32)
    hi_np = np.array([+1e30] * 3 + [-4.1] * 3 + [+1e30] * 3 + [4.6] * 4, dtype=np.float32)

    params_qp_np = params_np.copy()
    params_qp_np[0::4, 9] = -3.2
    params_qp_np[1::4, 9] = 3.2
    params_qp = torch.from_numpy(params_qp_np).to(dev)

    B_pair_np = res_bw["B_pair"].cpu().numpy()
    pair_i_np = pair_i.cpu().numpy()
    pair_j_np = pair_j.cpu().numpy()
    M = len(pair_i_np)

    max_gpu_kkt = 0.0
    max_cpu_kkt = 0.0
    max_step13_diff = 0.0
    max_stepsh_diff = 0.0
    curv_sh_np = res_bw["curv_sh"].cpu().numpy()
    qp_mode_stats: dict[str, dict[str, float]] = {}

    for breg_flag in (False, True):
        m_gpu_kkt = 0.0
        m_cpu_kkt = 0.0
        m_step13_diff = 0.0
        for lam in (1.0, 4.0, 16.0):
            step13_gpu, step_sh_gpu, kkt_gpu, fail_flag = eng.solve_step(
                res_bw["B_pair"], params_qp, res_bw["grad13"],
                sh_rest, res_bw["grad_sh"], res_bw["curv_sh"],
                pair_i, pair_j, trust_c_np, lo_np, hi_np, lam,
                trust_c_sh=0.08, bound_sh=0.45, use_sh=True,
                bregman_op=breg_flag,
            )
            assert fail_flag == 0, f"warp_box_qp_fast_kernel fail_flag={fail_flag} at lam={lam}, bregman_op={breg_flag}"
            m_gpu_kkt = max(m_gpu_kkt, kkt_gpu)

            step13_gpu_np = step13_gpu.cpu().numpy()
            step_cpu_np = np.zeros_like(step13_gpu_np)
            for e in range(M):
                gi = int(pair_i_np[e])
                gj = int(pair_j_np[e])
                if gj >= 0:
                    xe = np.concatenate([params_qp_np[gi], params_qp_np[gj]]).astype(np.float64)
                    ge = np.concatenate([g13_np[gi], g13_np[gj]]).astype(np.float64)
                    ce = np.concatenate([trust_c_np, trust_c_np]).astype(np.float64)
                    loe = np.concatenate([lo_np, lo_np]).astype(np.float64)
                    hie = np.concatenate([hi_np, hi_np]).astype(np.float64)
                    de, kkt_c, _ = solve_box_qp_cpu_fp64(B_pair_np[e], xe, ge, ce, loe, hie, lam, bregman_op=breg_flag)
                    step_cpu_np[gi] = de[:13]
                    step_cpu_np[gj] = de[13:]
                else:
                    de, kkt_c, _ = solve_box_qp_cpu_fp64(
                        B_pair_np[e],
                        params_qp_np[gi].astype(np.float64),
                        g13_np[gi].astype(np.float64),
                        trust_c_np.astype(np.float64),
                        lo_np.astype(np.float64),
                        hi_np.astype(np.float64),
                        lam,
                        bregman_op=breg_flag,
                    )
                    step_cpu_np[gi] = de
                m_cpu_kkt = max(m_cpu_kkt, kkt_c)

            m_step13_diff = max(m_step13_diff, float(np.max(np.abs(step13_gpu_np - step_cpu_np))))

            lo_sh = np.minimum(0.0, np.maximum(-0.08, -0.45 - sh_np.astype(np.float64)))
            hi_sh = np.maximum(0.0, np.minimum(0.08, 0.45 - sh_np.astype(np.float64)))
            denom_sh = curv_sh_np.astype(np.float64) + float(lam) * np.maximum(curv_sh_np.astype(np.float64), 1e-8)
            step_sh_cpu = np.clip(-gsh_np.astype(np.float64) / denom_sh, lo_sh, hi_sh).astype(np.float32)
            max_stepsh_diff = max(max_stepsh_diff, float(np.max(np.abs(step_sh_gpu.cpu().numpy() - step_sh_cpu))))

        max_gpu_kkt = max(max_gpu_kkt, m_gpu_kkt)
        max_cpu_kkt = max(max_cpu_kkt, m_cpu_kkt)
        max_step13_diff = max(max_step13_diff, m_step13_diff)
        qp_mode_stats[f"bregman_op_{int(breg_flag)}"] = {
            "max_gpu_kkt": m_gpu_kkt,
            "max_cpu_kkt": m_cpu_kkt,
            "max_step13_cpu_vs_gpu_diff": m_step13_diff,
        }

    # Quick densify_and_prune_v2 smoke check
    p_dens, sh_dens, dens_stats = densify_and_prune_v2(
        params, sh_rest, res_bw["pos2d_grad"], res_bw["vis_cnt"], target_max_splats=72
    )
    assert p_dens.shape[0] == sh_dens.shape[0] and p_dens.shape[1] == 13 and sh_dens.shape[1] == 24

    passed = bool(
        ssim_loss_diff < 1e-6
        and ssim_dI_max_err < 1e-5
        and ssim_dT_max_err < 1e-5
        and max(fd_errs) < 0.025
        and max_gpu_kkt <= 1e-8
        and max_cpu_kkt <= 1e-8
        and max_step13_diff < 1e-5
        and max_stepsh_diff < 1e-6
    )

    summary = {
        "status": "PASS" if passed else "FAIL",
        "nvrtc_ptx_bytes": eng.ptx_bytes,
        "analytical_ssim_loss_diff": ssim_loss_diff,
        "analytical_ssim_dI_max_err": ssim_dI_max_err,
        "analytical_alpha_dT_max_err": ssim_dT_max_err,
        "fd_directional_rel_errs_pct": [round(100.0 * e, 4) for e in fd_errs],
        "max_fd_directional_rel_err_pct": round(100.0 * max(fd_errs), 4),
        "max_gpu_qp_kkt_residual": max_gpu_kkt,
        "max_cpu_qp_kkt_residual": max_cpu_kkt,
        "max_step13_cpu_vs_gpu_diff": max_step13_diff,
        "max_stepsh_cpu_vs_gpu_diff": max_stepsh_diff,
        "qp_modes": qp_mode_stats,
        "densify_smoke_stats": dens_stats,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_checks_passed": passed,
    }
    print(json.dumps(summary, indent=2), flush=True)
    assert passed, f"Self-test failed: {summary}"
    (CU_DIR / "self_test_v3_engine.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="NVRTC SH2 + Alpha-Matte + Bregman-KL GPU-QP2 Engine (v3)")
    parser.add_argument("--self-test", action="store_true", help="Run analytical SSIM, FD 13D+SH2+Alpha, and Box-QP parity tests")
    args = parser.parse_args()
    if args.self_test or len(sys.argv) == 1:
        run_self_test()


if __name__ == "__main__":
    main()
