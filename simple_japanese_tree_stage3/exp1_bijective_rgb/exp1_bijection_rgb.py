#!/usr/bin/env python3
"""
Experiment 1: 2D RGB Guidance & Bidirectional 3DGS <-> Mesh Measurement Module.

Provides:
  1. load_train_18_rgba_views
  2. refine_depths_rgb_guided_gpu
  3. rasterize_mesh_gbuf_gpu
  4. compute_bidirectional_signals_gpu
  5. compute_edge_rgb_scores
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
STAGE3_DIR = SCRIPT_DIR.parent
if str(STAGE3_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE3_DIR))

from s3_02_extract_mt_vs_tsdf import quat_wxyz_to_rotmat_np
from s3_03_paper3_dca_clay import _extract_edge_topology
from s3_04_texture_glb_viewer_qa import _iter_pixel_box_batches


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _compute_sobel_rgb_gpu(
    rgb_hw3: torch.Tensor,
    alpha_hw: torch.Tensor,
    alpha_thresh: float = 0.25,
) -> torch.Tensor:
    """Compute foreground Sobel gradient magnitude on [H, W, 3] RGB tensor, normalized to [0, 1]."""
    device = rgb_hw3.device
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    ).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=torch.float32,
        device=device,
    ).view(1, 1, 3, 3).repeat(3, 1, 1, 1)

    x = rgb_hw3.permute(2, 0, 1).unsqueeze(0).contiguous()  # [1, 3, H, W]
    x_pad = F.pad(x, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(x_pad, kx, groups=3)
    gy = F.conv2d(x_pad, ky, groups=3)
    mag = torch.sqrt((gx * gx + gy * gy).sum(dim=1).clamp(min=0.0))[0]  # [H, W]

    fg_mask = alpha_hw >= alpha_thresh
    mag = torch.where(fg_mask, mag, torch.zeros_like(mag))
    max_v = float(mag.max().item()) if mag.numel() > 0 else 0.0
    if max_v > 1e-8:
        mag = (mag / max_v).clamp(0.0, 1.0)
    else:
        mag = torch.zeros_like(mag)
    return mag.to(dtype=torch.float32)


def _safe_unit_normals_np(vecs: np.ndarray) -> np.ndarray:
    v = np.nan_to_num(np.asarray(vecs, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nrm = np.linalg.norm(v, axis=1, keepdims=True)
    fb = np.zeros_like(v)
    fb[:, 2] = 1.0
    return np.where(nrm > 1e-10, v / np.maximum(nrm, 1e-10), fb).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Load 18 Training RGBA Views (Never Holdout)
# ---------------------------------------------------------------------------


@torch.no_grad()
def load_train_18_rgba_views(
    train_meta_path: Path, device: torch.device
) -> dict[str, Any]:
    """
    Load ONLY non-holdout training views from `cameras_meta.json` (12 whole + 6 closeups).
    Returns all keys expected by `s3_02.render_multiview_depths_mixed_res` plus
    `rgb_gpu`, `sobel_rgb_gpu`, and `rgb_cpu`.
    """
    meta_p = Path(train_meta_path)
    if not meta_p.is_file():
        raise FileNotFoundError(f"Missing cameras_meta.json: {meta_p}")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    frames_raw = meta.get("frames", [])
    if not frames_raw:
        raise RuntimeError(f"No frames found in {meta_p}")

    base_dir = meta_p.parent
    R_list: list[np.ndarray] = []
    t_list: list[np.ndarray] = []
    C_list: list[np.ndarray] = []
    K_list: list[list[float]] = []
    WH_list: list[tuple[int, int]] = []
    is_closeup_list: list[bool] = []
    names: list[str] = []
    alphas_raw_gpu: list[torch.Tensor] = []
    alphas_dil_gpu: list[torch.Tensor] = []
    rgb_gpu_list: list[torch.Tensor] = []
    sobel_rgb_gpu_list: list[torch.Tensor] = []
    rgb_cpu_list: list[np.ndarray] = []

    for fr in frames_raw:
        if bool(fr.get("is_holdout", False)):
            continue

        rel_path = str(fr["file_path"])
        img_path = base_dir / rel_path
        im = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise FileNotFoundError(f"Missing view image: {img_path}")

        W = int(fr["width"])
        H = int(fr["height"])

        if im.ndim == 2:
            rgb_np = np.repeat(im[:, :, None], 3, axis=2).astype(np.float32) * (1.0 / 255.0)
            alpha_np = np.ones(im.shape[:2], dtype=np.float32)
        elif im.shape[2] == 4:
            rgb_np = im[:, :, :3][:, :, ::-1].astype(np.float32) * (1.0 / 255.0)
            alpha_np = im[:, :, 3].astype(np.float32) * (1.0 / 255.0)
        else:
            rgb_np = im[:, :, :3][:, :, ::-1].astype(np.float32) * (1.0 / 255.0)
            alpha_np = np.ones(im.shape[:2], dtype=np.float32)

        if rgb_np.shape[:2] != (H, W):
            rgb_np = cv2.resize(rgb_np, (W, H), interpolation=cv2.INTER_AREA)
        if alpha_np.shape[:2] != (H, W):
            alpha_np = cv2.resize(alpha_np, (W, H), interpolation=cv2.INTER_AREA)

        rgb_np = np.ascontiguousarray(np.clip(rgb_np, 0.0, 1.0), dtype=np.float32)
        alpha_np = np.ascontiguousarray(np.clip(alpha_np, 0.0, 1.0), dtype=np.float32)

        a_t = torch.from_numpy(alpha_np).to(device=device, dtype=torch.float32)
        a_dil = F.max_pool2d(a_t[None, None, :, :], kernel_size=3, stride=1, padding=1)[0, 0]
        rgb_t = torch.from_numpy(rgb_np).to(device=device, dtype=torch.float32)
        sobel_t = _compute_sobel_rgb_gpu(rgb_t, a_t, alpha_thresh=0.25)

        R = np.asarray(fr["w2c_colmap_R"], dtype=np.float64)
        t = np.asarray(fr["w2c_colmap_t"], dtype=np.float64).reshape(3)
        C = -(R.T @ t)
        res = float(np.max(np.abs(R @ C + t)))
        if res > 1e-5:
            raise AssertionError(f"Camera extrinsics mismatch for {rel_path}: max|R@C+t|={res:.3e}")

        fname = Path(rel_path).name
        zoom = fr.get("zoom_scale")
        is_close = (
            bool(fr.get("roi"))
            or ("close" in fname.lower())
            or (zoom is not None and float(zoom) > 1.05)
        )

        R_list.append(R.astype(np.float32))
        t_list.append(t.astype(np.float32))
        C_list.append(C.astype(np.float32))
        K_list.append([float(fr["fl_x"]), float(fr["fl_y"]), float(fr["cx"]), float(fr["cy"])])
        WH_list.append((W, H))
        is_closeup_list.append(bool(is_close))
        names.append(fname)
        alphas_raw_gpu.append(a_t)
        alphas_dil_gpu.append(a_dil)
        rgb_gpu_list.append(rgb_t)
        sobel_rgb_gpu_list.append(sobel_t)
        rgb_cpu_list.append(rgb_np)

    n_views = len(names)
    if n_views == 0:
        raise RuntimeError(f"Zero non-holdout training views loaded from {meta_p}")

    return {
        "n_views": n_views,
        "n_closeups": int(sum(is_closeup_list)),
        "n_whole": int(n_views - sum(is_closeup_list)),
        "names": names,
        "R": np.stack(R_list, axis=0),                             # [V, 3, 3] f32
        "R_flat": np.stack([r.reshape(9) for r in R_list], axis=0),  # [V, 9] f32
        "t": np.stack(t_list, axis=0),                             # [V, 3] f32
        "C": np.stack(C_list, axis=0),                             # [V, 3] f32
        "K": np.asarray(K_list, dtype=np.float32),                 # [V, 4] f32
        "WH": WH_list,                                             # list[(W, H)]
        "is_closeup": np.asarray(is_closeup_list, dtype=bool),
        "alphas_raw": alphas_raw_gpu,                              # list[[H, W] GPU f32]
        "alphas_dil": alphas_dil_gpu,                              # list[[H, W] GPU f32]
        "rgb_gpu": rgb_gpu_list,                                   # list[[H, W, 3] GPU f32]
        "sobel_rgb_gpu": sobel_rgb_gpu_list,                       # list[[H, W] GPU f32]
        "rgb_cpu": rgb_cpu_list,                                   # list[[H, W, 3] CPU f32]
    }


# ---------------------------------------------------------------------------
# 2. Vectorized GPU 5x5 RGB-Guided Inverse-Depth Bilateral Filter
# ---------------------------------------------------------------------------


@torch.no_grad()
def refine_depths_rgb_guided_gpu(
    depths_list: list[torch.Tensor],
    pred_alphas_list: list[torch.Tensor],
    views_18: dict[str, Any],
    device: torch.device,
    sigma_rgb: float = 0.08,
    sigma_spatial: float = 1.45,
    max_shift_rel: float = 0.012,
    scene_diag: float | None = None,
) -> list[torch.Tensor]:
    """
    Vectorized PyTorch GPU 5x5 RGB-guided inverse-depth bilateral filter (`F.unfold` over
    `q = 1 / depth` on `[1, 1, H, W]`). Preserves depth edges across high RGB gradients,
    smooths flat same-color patches, gates strictly to valid foreground (`depth > 1e-4` and
    `alpha >= 0.5`), clamps per-pixel depth shift to `<= max_shift_rel * scene_diag`, and
    preserves exact 0.0 on background/invalid pixels.
    """
    n_views = len(depths_list)
    if n_views == 0:
        return []

    if scene_diag is None or not math.isfinite(float(scene_diag)) or float(scene_diag) <= 0.0:
        C_arr = views_18.get("C")
        if C_arr is not None and len(C_arr) >= 2:
            c_np = np.asarray(C_arr, dtype=np.float32)
            est_diag = float(np.linalg.norm(c_np.max(axis=0) - c_np.min(axis=0)))
        else:
            est_diag = 0.0
        if est_diag <= 1e-4:
            d_samples = []
            for d in depths_list:
                v = d[d > 1e-4]
                if v.numel() > 0:
                    d_samples.append(float(v.median().item()))
            est_diag = float(np.median(d_samples)) if d_samples else 1.0
        scene_diag_f = max(est_diag, 1e-3)
    else:
        scene_diag_f = float(scene_diag)

    max_shift = max(float(max_shift_rel) * scene_diag_f, 0.0)
    inv_2s_rgb = 1.0 / max(2.0 * float(sigma_rgb) * float(sigma_rgb), 1e-12)
    inv_2s_sp = 1.0 / max(2.0 * float(sigma_spatial) * float(sigma_spatial), 1e-12)

    # Precompute 5x5 spatial Gaussian weights [1, 25, 1]
    coords = torch.arange(-2, 3, dtype=torch.float32, device=device)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    w_spatial = torch.exp(-(gx * gx + gy * gy) * inv_2s_sp).reshape(1, 25, 1)

    rgb_list: list[torch.Tensor] = views_18["rgb_gpu"]
    out_depths: list[torch.Tensor] = []

    for v in range(n_views):
        d = depths_list[v].to(device=device, dtype=torch.float32)
        pa = pred_alphas_list[v].to(device=device, dtype=torch.float32)
        rgb = rgb_list[v].to(device=device, dtype=torch.float32)  # [H, W, 3]
        H, W = int(d.shape[0]), int(d.shape[1])

        valid = (d > 1e-4) & (pa >= 0.5) & torch.isfinite(d)
        if not torch.any(valid):
            out_depths.append(torch.zeros((H, W), dtype=torch.float32, device=device))
            continue

        q = torch.where(valid, 1.0 / d.clamp(min=1e-4), torch.zeros_like(d))
        v_f = valid.to(dtype=torch.float32)

        # Unfold 5x5 neighborhoods on [1, C, H, W]
        q_unf = F.unfold(q[None, None, :, :], kernel_size=5, padding=2)          # [1, 25, H*W]
        v_unf = F.unfold(v_f[None, None, :, :], kernel_size=5, padding=2)        # [1, 25, H*W]
        rgb_chw = rgb.permute(2, 0, 1).unsqueeze(0).contiguous()                 # [1, 3, H, W]
        rgb_unf = F.unfold(rgb_chw, kernel_size=5, padding=2).view(1, 3, 25, H * W)
        rgb_ctr = rgb_chw.view(1, 3, 1, H * W)

        diff_rgb = rgb_unf - rgb_ctr                                             # [1, 3, 25, H*W]
        dist_rgb_sq = (diff_rgb * diff_rgb).sum(dim=1)                           # [1, 25, H*W]
        w_rgb = torch.exp(-dist_rgb_sq * inv_2s_rgb)

        w_tot = w_spatial * w_rgb * v_unf                                        # [1, 25, H*W]
        w_sum = w_tot.sum(dim=1).clamp(min=1e-8)                                 # [1, H*W]
        q_filt = (w_tot * q_unf).sum(dim=1) / w_sum                              # [1, H*W]
        q_filt_hw = q_filt.view(H, W)

        d_filt = 1.0 / q_filt_hw.clamp(min=1e-6)
        d_clamped = torch.clamp(d_filt, min=d - max_shift, max=d + max_shift).clamp(min=1e-4)
        d_out = torch.where(valid, d_clamped, torch.zeros_like(d))
        out_depths.append(d_out)

    return out_depths


# ---------------------------------------------------------------------------
# 3. GPU Triangle Z-Buffer G-Buffer Rasterizer
# ---------------------------------------------------------------------------


@torch.no_grad()
def rasterize_mesh_gbuf_gpu(
    verts_t: torch.Tensor,
    faces_t: torch.Tensor,
    R_3x3: torch.Tensor,
    t_3: torch.Tensor,
    K_4: torch.Tensor,
    W: int,
    H: int,
    device: torch.device,
    cos_valid_min: float = 0.12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU triangle Z-buffer rasterizer using 64-bit packed `scatter_reduce_('amin')`.
    `K_4 = [fx, fy, cx, cy]`.

    Returns:
      - `depth_hw`:    [H, W] float32 (0.0 on background)
      - `tri_id_hw`:   [H, W] int64 (-1 on background)
      - `bary_hw3`:    [H, W, 3] float32 perspective-correct barycentric coords (0 on bg)
      - `valid_fg_hw`: [H, W] bool (front-facing with `cos >= cos_valid_min`)
    """
    W_i, H_i = int(W), int(H)
    depth_out = torch.zeros((H_i, W_i), dtype=torch.float32, device=device)
    tri_id_out = torch.full((H_i, W_i), -1, dtype=torch.int64, device=device)
    bary_out = torch.zeros((H_i, W_i, 3), dtype=torch.float32, device=device)
    valid_fg = torch.zeros((H_i, W_i), dtype=torch.bool, device=device)

    verts_g = verts_t.to(device=device, dtype=torch.float32)
    faces_g = faces_t.to(device=device, dtype=torch.int64)
    if faces_g.numel() == 0 or verts_g.numel() == 0 or W_i <= 0 or H_i <= 0:
        return depth_out, tri_id_out, bary_out, valid_fg

    R_t = R_3x3.to(device=device, dtype=torch.float32).reshape(3, 3)
    t_t = t_3.to(device=device, dtype=torch.float32).reshape(3)
    K_t = K_4.to(device=device, dtype=torch.float32).reshape(4)
    fx, fy, cx, cy = (
        float(K_t[0].item()),
        float(K_t[1].item()),
        float(K_t[2].item()),
        float(K_t[3].item()),
    )
    C_t = -(R_t.T @ t_t)

    tri_v = verts_g[faces_g]
    tri_fn = torch.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0], dim=-1)
    tri_fn = tri_fn / tri_fn.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    tri_fc = tri_v.mean(dim=1)

    vdir = C_t[None, :] - tri_fc
    vdir = vdir / vdir.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    cos_f = (tri_fn * vdir).sum(dim=-1)

    p_cam = verts_g @ R_t.T + t_t[None, :]
    zv = p_cam[:, 2]
    px_v = fx * (p_cam[:, 0] / zv.clamp(min=1e-4)) + cx
    py_v = fy * (p_cam[:, 1] / zv.clamp(min=1e-4)) + cy

    f_zv = zv[faces_g]
    f_px = px_v[faces_g]
    f_py = py_v[faces_g]

    x0 = torch.floor(f_px.min(dim=1).values).long().clamp(0, W_i - 1)
    x1 = torch.ceil(f_px.max(dim=1).values).long().clamp(0, W_i - 1)
    y0 = torch.floor(f_py.min(dim=1).values).long().clamp(0, H_i - 1)
    y1 = torch.ceil(f_py.max(dim=1).values).long().clamp(0, H_i - 1)
    bw = (x1 - x0 + 1).clamp(min=0)
    bh = (y1 - y0 + 1).clamp(min=0)
    box_cnt = bw * bh

    keep = (
        (f_zv.min(dim=1).values > 0.05)
        & (cos_f > 0.01)
        & (f_px.max(dim=1).values >= 0.0)
        & (f_px.min(dim=1).values < float(W_i))
        & (f_py.max(dim=1).values >= 0.0)
        & (f_py.min(dim=1).values < float(H_i))
        & (box_cnt > 0)
    )
    valid_fids = torch.nonzero(keep, as_tuple=False).squeeze(-1)
    if valid_fids.numel() == 0:
        return depth_out, tri_id_out, bary_out, valid_fg

    BIG_KEY = 1 << 60
    key_buf = torch.full((H_i * W_i,), BIG_KEY, dtype=torch.int64, device=device)

    small_batches, mega_fids = _iter_pixel_box_batches(box_cnt, valid_fids)

    def _rasterize_subset(
        f_sub: torch.Tensor, px: torch.Tensor, py: torch.Tensor, rep: torch.Tensor
    ) -> None:
        fx_c = px.float() + 0.5
        fy_c = py.float() + 0.5
        ax, ay = f_px[f_sub, 0][rep], f_py[f_sub, 0][rep]
        bx, by = f_px[f_sub, 1][rep], f_py[f_sub, 1][rep]
        cx_t, cy_t = f_px[f_sub, 2][rep], f_py[f_sub, 2][rep]

        v0x, v0y = bx - ax, by - ay
        v1x, v1y = cx_t - ax, cy_t - ay
        v2x, v2y = fx_c - ax, fy_c - ay
        den = v0x * v1y - v1x * v0y
        inv_d = 1.0 / torch.where(den.abs() > 1e-8, den, torch.ones_like(den))
        w1 = (v2x * v1y - v1x * v2y) * inv_d
        w2 = (v0x * v2y - v2x * v0y) * inv_d
        w0 = 1.0 - w1 - w2

        inside = (den.abs() > 1e-8) & (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if torch.any(inside):
            ii = torch.nonzero(inside, as_tuple=False).squeeze(-1)
            rf = f_sub[rep[ii]]
            iz0 = 1.0 / f_zv[rf, 0]
            iz1 = 1.0 / f_zv[rf, 1]
            iz2 = 1.0 / f_zv[rf, 2]
            z_pix = 1.0 / (w0[ii] * iz0 + w1[ii] * iz1 + w2[ii] * iz2).clamp(min=1e-4)
            z_q = (z_pix * 262144.0).round().long().clamp(1, (1 << 34) - 1)
            packed = (z_q << 24) | rf.long()
            flat_idx = py[ii] * W_i + px[ii]
            key_buf.scatter_reduce_(0, flat_idx, packed, reduce="amin", include_self=True)

    for f_sub in small_batches:
        c_sub = box_cnt[f_sub]
        tot_p = int(c_sub.sum().item())
        rep = torch.repeat_interleave(torch.arange(len(f_sub), device=device), c_sub)
        offs = torch.cumsum(c_sub, dim=0) - c_sub
        loc = torch.arange(tot_p, device=device) - offs[rep]
        bw_r = bw[f_sub][rep]
        px = x0[f_sub][rep] + (loc % bw_r)
        py = y0[f_sub][rep] + (loc // bw_r)
        _rasterize_subset(f_sub, px, py, rep)

    for fid in mega_fids:
        f_sub = fid.unsqueeze(0)
        xs = torch.arange(int(x0[fid].item()), int(x1[fid].item()) + 1, device=device)
        ys = torch.arange(int(y0[fid].item()), int(y1[fid].item()) + 1, device=device)
        row_step = max(1, 1_500_000 // max(len(xs), 1))
        for y_s in range(0, len(ys), row_step):
            yy = ys[y_s : y_s + row_step]
            gy, gx = torch.meshgrid(yy, xs, indexing="ij")
            px = gx.reshape(-1)
            py = gy.reshape(-1)
            rep = torch.zeros(len(px), dtype=torch.long, device=device)
            _rasterize_subset(f_sub, px, py, rep)

    hit = key_buf < BIG_KEY
    if torch.any(hit):
        hit_pix = torch.nonzero(hit, as_tuple=False).squeeze(-1)
        kv = key_buf[hit_pix]
        z_hit = (kv >> 24).float() * (1.0 / 262144.0)
        tri_hit = (kv & 0xFFFFFF).long()
        depth_out.view(-1)[hit_pix] = z_hit
        tri_id_out.view(-1)[hit_pix] = tri_hit

        py_h = (hit_pix // W_i).float() + 0.5
        px_h = (hit_pix % W_i).float() + 0.5
        ax, ay = f_px[tri_hit, 0], f_py[tri_hit, 0]
        bx, by = f_px[tri_hit, 1], f_py[tri_hit, 1]
        cx_t, cy_t = f_px[tri_hit, 2], f_py[tri_hit, 2]
        v0x, v0y = bx - ax, by - ay
        v1x, v1y = cx_t - ax, cy_t - ay
        v2x, v2y = px_h - ax, py_h - ay
        den = v0x * v1y - v1x * v0y
        inv_d = 1.0 / torch.where(den.abs() > 1e-8, den, torch.ones_like(den))
        w1 = ((v2x * v1y - v1x * v2y) * inv_d).clamp(0.0, 1.0)
        w2 = ((v0x * v2y - v2x * v0y) * inv_d).clamp(0.0, 1.0)
        w0 = (1.0 - w1 - w2).clamp(0.0, 1.0)

        p0 = w0 / f_zv[tri_hit, 0]
        p1 = w1 / f_zv[tri_hit, 1]
        p2 = w2 / f_zv[tri_hit, 2]
        ps = (p0 + p1 + p2).clamp(min=1e-8)
        b0, b1, b2 = p0 / ps, p1 / ps, p2 / ps

        bary_flat = bary_out.view(-1, 3)
        bary_flat[hit_pix, 0] = b0
        bary_flat[hit_pix, 1] = b1
        bary_flat[hit_pix, 2] = b2
        valid_fg.view(-1)[hit_pix] = cos_f[tri_hit] >= float(cos_valid_min)

    return depth_out, tri_id_out, bary_out, valid_fg


# ---------------------------------------------------------------------------
# 4. Bidirectional 3DGS <-> Mesh & 18-View RGB/Depth Signal Measurement
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_bidirectional_signals_gpu(
    verts_np: np.ndarray,
    faces_np: np.ndarray,
    come_splats: dict[str, Any],
    views_18: dict[str, Any],
    depths_3dgs: list[torch.Tensor],
    device: torch.device,
    min_opac: float = 0.08,
    k_nn: int = 16,
) -> dict[str, Any]:
    """
    Compute bidirectional geometric & photometric signals between 3DGS splats and Mesh:
      - Reverse (Mesh -> 3DGS): Mahalanobis distance, Gaussian opacity support, weighted
        splat normal & anchor, orphan face mask.
      - Forward (3DGS -> Mesh): active splat-to-face Euclidean distance & per-vertex support.
      - 18-View GPU Rasterization: per-face depth error, per-vertex camera-ray depth pull,
        per-face RGB mean/variance, and cached per-view mesh depth / tri_id buffers.
    """
    verts = np.ascontiguousarray(verts_np, dtype=np.float32)
    faces = np.ascontiguousarray(faces_np, dtype=np.int32)
    n_v = int(len(verts))
    n_f = int(len(faces))
    if n_v == 0 or n_f == 0:
        raise ValueError("Input mesh must have non-zero vertices and faces.")

    # Face centroids & unit normals
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    face_centroids = ((v0 + v1 + v2) * (1.0 / 3.0)).astype(np.float32)
    face_normals = _safe_unit_normals_np(np.cross(v1 - v0, v2 - v0))
    scene_diag = max(float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))), 1e-3)

    # Extract active splats
    xyz_all = np.ascontiguousarray(come_splats["xyz"], dtype=np.float32)
    scales_all = np.maximum(np.ascontiguousarray(come_splats["scales"], dtype=np.float32), 1e-6)
    quats_all = np.ascontiguousarray(come_splats["quats_wxyz"], dtype=np.float32)
    if "opac" in come_splats:
        opac_all = np.clip(np.asarray(come_splats["opac"], dtype=np.float32).reshape(-1), 0.0, 1.0)
    else:
        op_logit = np.asarray(come_splats["opacity_logit"], dtype=np.float32).reshape(-1)
        opac_all = (1.0 / (1.0 + np.exp(-np.clip(op_logit, -40.0, 40.0)))).astype(np.float32)

    act_mask = opac_all >= float(min_opac)
    if not np.any(act_mask):
        act_mask = np.ones(len(xyz_all), dtype=bool)

    xyz_act = np.ascontiguousarray(xyz_all[act_mask], dtype=np.float32)
    scales_act = np.ascontiguousarray(scales_all[act_mask], dtype=np.float32)
    quats_act = np.ascontiguousarray(quats_all[act_mask], dtype=np.float32)
    opac_act = np.ascontiguousarray(opac_all[act_mask], dtype=np.float32)
    R_act = quat_wxyz_to_rotmat_np(quats_act)  # [N_act, 3, 3]

    if "normals" in come_splats and come_splats["normals"] is not None:
        nrm_act = _safe_unit_normals_np(np.asarray(come_splats["normals"], dtype=np.float32)[act_mask])
    else:
        # Shortest scale axis of each Gaussian ellipsoid
        min_ax = np.argmin(scales_act, axis=1)
        nrm_act = R_act[np.arange(len(xyz_act)), :, min_ax]
        nrm_act = _safe_unit_normals_np(nrm_act)

    n_act = int(len(xyz_act))
    K = min(int(k_nn), n_act)

    # ------------------------------------------------------------------
    # (A) Reverse: Mesh -> 3DGS (cKDTree + Batched GPU Mahalanobis)
    # ------------------------------------------------------------------
    tree_splats = cKDTree(xyz_act)
    dists_rev, idx_rev = tree_splats.query(face_centroids, k=K, workers=-1)
    if K == 1:
        dists_rev = dists_rev[:, None]
        idx_rev = idx_rev[:, None]
    dists_rev = np.asarray(dists_rev, dtype=np.float32)
    idx_rev = np.asarray(idx_rev, dtype=np.int64)
    rev_euc_dist = np.ascontiguousarray(dists_rev[:, 0], dtype=np.float32)

    xyz_act_t = torch.from_numpy(xyz_act).to(device=device, dtype=torch.float32)
    scales_act_t = torch.from_numpy(scales_act).to(device=device, dtype=torch.float32)
    R_act_t = torch.from_numpy(R_act).to(device=device, dtype=torch.float32)
    opac_act_t = torch.from_numpy(opac_act).to(device=device, dtype=torch.float32)
    nrm_act_t = torch.from_numpy(nrm_act).to(device=device, dtype=torch.float32)

    rev_opac_support = np.empty((n_f,), dtype=np.float32)
    rev_mahal_dist = np.empty((n_f,), dtype=np.float32)
    rev_splat_normal = np.empty((n_f, 3), dtype=np.float32)
    rev_anchor_pos = np.empty((n_f, 3), dtype=np.float32)

    batch_size = 32768
    for b0 in range(0, n_f, batch_size):
        b1 = min(b0 + batch_size, n_f)
        xf_b = torch.from_numpy(face_centroids[b0:b1]).to(device=device, dtype=torch.float32)
        fn_b = torch.from_numpy(face_normals[b0:b1]).to(device=device, dtype=torch.float32)
        idx_b = torch.from_numpy(idx_rev[b0:b1]).to(device=device, dtype=torch.int64)
        d_b = torch.from_numpy(dists_rev[b0:b1]).to(device=device, dtype=torch.float32)

        mu_k = xyz_act_t[idx_b]      # [B, K, 3]
        s_k = scales_act_t[idx_b]    # [B, K, 3]
        R_k = R_act_t[idx_b]         # [B, K, 3, 3]
        op_k = opac_act_t[idx_b]     # [B, K]
        n_k = nrm_act_t[idx_b]       # [B, K, 3]

        dx = xf_b[:, None, :] - mu_k  # [B, K, 3]
        # L_k (x_f - mu_k) = diag(1/s_k) @ R_k^T @ dx
        local = torch.einsum("bkij,bki->bkj", R_k, dx)
        scaled = local / s_k.clamp(min=1e-6)
        m2 = (scaled * scaled).sum(dim=-1).clamp(min=0.0)  # [B, K]

        g_val = torch.exp((-0.5 * m2).clamp(min=-80.0, max=0.0))
        contrib = (op_k * g_val).clamp(0.0, 1.0 - 1e-7)
        opac_sup_b = 1.0 - torch.prod(1.0 - contrib, dim=-1)
        mahal_b = torch.sqrt(m2.min(dim=-1).values.clamp(min=0.0))

        w = op_k * g_val
        w_sum = w.sum(dim=-1, keepdim=True)
        w_fb = 1.0 / (d_b + 1e-6)
        w_eff = torch.where(w_sum > 1e-8, w, w_fb)
        w_eff_sum = w_eff.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        # Sign-align splat normals with face normal
        dot_fn = (n_k * fn_b[:, None, :]).sum(dim=-1, keepdim=True)
        n_aligned = torch.where(dot_fn >= 0.0, n_k, -n_k)
        n_w = (w_eff[:, :, None] * n_aligned).sum(dim=1)
        n_w_norm = n_w.norm(dim=-1, keepdim=True)
        n_out = torch.where(n_w_norm > 1e-8, n_w / n_w_norm.clamp(min=1e-8), fn_b)

        anchor_out = (w_eff[:, :, None] * mu_k).sum(dim=1) / w_eff_sum

        rev_opac_support[b0:b1] = opac_sup_b.cpu().numpy()
        rev_mahal_dist[b0:b1] = mahal_b.cpu().numpy()
        rev_splat_normal[b0:b1] = n_out.cpu().numpy()
        rev_anchor_pos[b0:b1] = anchor_out.cpu().numpy()

    del xyz_act_t, scales_act_t, R_act_t, opac_act_t, nrm_act_t

    is_orphan_face = (rev_opac_support < 0.15) | (rev_mahal_dist > 3.5)

    # ------------------------------------------------------------------
    # (B) Forward: 3DGS -> Mesh (cKDTree to face centroids)
    # ------------------------------------------------------------------
    tree_faces = cKDTree(face_centroids)
    fwd_dists, nearest_fid = tree_faces.query(xyz_act, k=1, workers=-1)
    fwd_euc_dist = np.ascontiguousarray(fwd_dists, dtype=np.float32)
    nearest_fid = np.asarray(nearest_fid, dtype=np.int64)

    s_mean = np.maximum(scales_act.mean(axis=1), 1e-5)
    splat_sup_w = opac_act * np.exp(-0.5 * np.minimum((fwd_euc_dist / s_mean) ** 2, 50.0))
    splat_sup_third = (splat_sup_w * (1.0 / 3.0)).astype(np.float32)
    fwd_support_weight = np.zeros((n_v,), dtype=np.float32)
    np.add.at(fwd_support_weight, faces[nearest_fid, 0], splat_sup_third)
    np.add.at(fwd_support_weight, faces[nearest_fid, 1], splat_sup_third)
    np.add.at(fwd_support_weight, faces[nearest_fid, 2], splat_sup_third)

    # ------------------------------------------------------------------
    # (C) 18-View GPU Rasterization: Mesh <-> 2D RGB + 3DGS Depth
    # ------------------------------------------------------------------
    verts_t = torch.from_numpy(verts).to(device=device, dtype=torch.float32)
    faces_t = torch.from_numpy(faces).to(device=device, dtype=torch.int64)

    f_derr_abs_sum = torch.zeros((n_f,), dtype=torch.float32, device=device)
    f_derr_sgn_sum = torch.zeros((n_f,), dtype=torch.float32, device=device)
    f_derr_cnt = torch.zeros((n_f,), dtype=torch.float32, device=device)

    v_pull_sum = torch.zeros((n_v, 3), dtype=torch.float32, device=device)
    v_pull_cnt = torch.zeros((n_v,), dtype=torch.float32, device=device)

    f_rgb_sum = torch.zeros((n_f, 3), dtype=torch.float32, device=device)
    f_rgb_sq_sum = torch.zeros((n_f, 3), dtype=torch.float32, device=device)
    f_rgb_cnt = torch.zeros((n_f,), dtype=torch.float32, device=device)

    view_depth_mesh_hw: list[torch.Tensor] = []
    view_tri_id_hw: list[torch.Tensor] = []

    n_views = int(views_18["n_views"])
    max_depth_diff = 0.12 * scene_diag

    for v in range(n_views):
        R_t = torch.from_numpy(views_18["R"][v]).to(device=device, dtype=torch.float32)
        t_t = torch.from_numpy(views_18["t"][v]).to(device=device, dtype=torch.float32)
        K_t = torch.from_numpy(views_18["K"][v]).to(device=device, dtype=torch.float32)
        W_v, H_v = int(views_18["WH"][v][0]), int(views_18["WH"][v][1])
        fx_v, fy_v, cx_v, cy_v = (
            float(K_t[0].item()),
            float(K_t[1].item()),
            float(K_t[2].item()),
            float(K_t[3].item()),
        )

        depth_m, tri_id, bary, valid_fg = rasterize_mesh_gbuf_gpu(
            verts_t, faces_t, R_t, t_t, K_t, W_v, H_v, device=device
        )
        view_depth_mesh_hw.append(depth_m)
        view_tri_id_hw.append(tri_id.to(dtype=torch.int32))

        hit_fg = valid_fg & (tri_id >= 0)
        if not torch.any(hit_fg):
            continue

        # Accumulate per-face RGB statistics on foreground pixels
        rgb_v = views_18["rgb_gpu"][v].to(device=device, dtype=torch.float32)
        alpha_v = views_18["alphas_raw"][v].to(device=device, dtype=torch.float32)
        valid_rgb = hit_fg & (alpha_v >= 0.5)
        if torch.any(valid_rgb):
            fids_rgb = tri_id[valid_rgb]
            pix_rgb = rgb_v[valid_rgb]  # [P, 3]
            f_rgb_sum.index_add_(0, fids_rgb, pix_rgb)
            f_rgb_sq_sum.index_add_(0, fids_rgb, pix_rgb * pix_rgb)
            f_rgb_cnt.index_add_(
                0, fids_rgb, torch.ones((len(fids_rgb),), dtype=torch.float32, device=device)
            )

        # Accumulate depth errors & per-vertex camera-ray depth pull
        if v < len(depths_3dgs) and depths_3dgs[v] is not None:
            d_gs = depths_3dgs[v].to(device=device, dtype=torch.float32)
            diff = depth_m - d_gs
            valid_d = hit_fg & (depth_m > 1e-4) & (d_gs > 1e-4) & (diff.abs() < max_depth_diff)
            if torch.any(valid_d):
                py_d, px_d = torch.nonzero(valid_d, as_tuple=True)
                fids_d = tri_id[py_d, px_d]
                d_s = diff[py_d, px_d]
                d_a = d_s.abs()
                ones_d = torch.ones_like(d_a)

                f_derr_abs_sum.index_add_(0, fids_d, d_a)
                f_derr_sgn_sum.index_add_(0, fids_d, d_s)
                f_derr_cnt.index_add_(0, fids_d, ones_d)

                # Unit camera ray in world coordinates: ray_world = R^T @ ray_cam = ray_cam @ R
                rx = (px_d.float() + 0.5 - cx_v) / max(fx_v, 1e-6)
                ry = (py_d.float() + 0.5 - cy_v) / max(fy_v, 1e-6)
                rz = torch.ones_like(rx)
                ray_cam = torch.stack([rx, ry, rz], dim=-1)
                ray_cam = ray_cam / ray_cam.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                ray_world = ray_cam @ R_t  # [P, 3]
                pull_vec = ray_world * d_s[:, None]  # ray_dir * (z_mesh - z_3dgs)

                bary_d = bary[py_d, px_d]  # [P, 3]
                fv_d = faces_t[fids_d]     # [P, 3]
                for corner in range(3):
                    wc = bary_d[:, corner]
                    vid = fv_d[:, corner]
                    v_pull_sum.index_add_(0, vid, pull_vec * wc[:, None])
                    v_pull_cnt.index_add_(0, vid, wc)

    # Finalize per-face & per-vertex tensors to CPU numpy
    d_obs = f_derr_cnt > 0.5
    depth_err_abs = torch.where(d_obs, f_derr_abs_sum / f_derr_cnt.clamp(min=1.0), torch.zeros_like(f_derr_abs_sum))
    depth_err_signed = torch.where(d_obs, f_derr_sgn_sum / f_derr_cnt.clamp(min=1.0), torch.zeros_like(f_derr_sgn_sum))

    v_obs = v_pull_cnt > 1e-6
    vert_depth_pull = torch.where(
        v_obs[:, None],
        v_pull_sum / v_pull_cnt[:, None].clamp(min=1e-6),
        torch.zeros_like(v_pull_sum),
    )

    rgb_obs = f_rgb_cnt > 0.5
    rgb_mean_t = torch.where(
        rgb_obs[:, None],
        f_rgb_sum / f_rgb_cnt[:, None].clamp(min=1.0),
        torch.zeros_like(f_rgb_sum),
    )
    rgb_sq_mean_t = torch.where(
        rgb_obs[:, None],
        f_rgb_sq_sum / f_rgb_cnt[:, None].clamp(min=1.0),
        torch.zeros_like(f_rgb_sq_sum),
    )
    rgb_var_t = torch.where(
        rgb_obs,
        (rgb_sq_mean_t - rgb_mean_t * rgb_mean_t).clamp(min=0.0).mean(dim=-1),
        torch.zeros_like(f_rgb_cnt),
    )

    depth_err_abs_np = depth_err_abs.cpu().numpy().astype(np.float32)
    depth_err_signed_np = depth_err_signed.cpu().numpy().astype(np.float32)
    face_depth_obs_count_np = f_derr_cnt.cpu().numpy().astype(np.float32)
    vert_depth_pull_np = vert_depth_pull.cpu().numpy().astype(np.float32)
    rgb_mean_np = rgb_mean_t.cpu().numpy().astype(np.float32)
    rgb_var_np = rgb_var_t.cpu().numpy().astype(np.float32)
    face_rgb_obs_count_np = f_rgb_cnt.cpu().numpy().astype(np.float32)

    obs_derr = depth_err_abs_np[face_depth_obs_count_np > 0.5]
    if len(obs_derr) > 0:
        depth_err_mean = float(np.mean(obs_derr))
        depth_err_p95 = float(np.percentile(obs_derr, 95))
    else:
        depth_err_mean = 0.0
        depth_err_p95 = 0.0

    summary = {
        "rev_dist_p50": float(np.percentile(rev_euc_dist, 50)),
        "rev_dist_p95": float(np.percentile(rev_euc_dist, 95)),
        "rev_dist_mean": float(np.mean(rev_euc_dist)),
        "rev_mahal_p50": float(np.percentile(rev_mahal_dist, 50)),
        "rev_mahal_p95": float(np.percentile(rev_mahal_dist, 95)),
        "rev_opac_support_mean": float(np.mean(rev_opac_support)),
        "orphan_face_pct": float(100.0 * np.mean(is_orphan_face)),
        "fwd_dist_p50": float(np.percentile(fwd_euc_dist, 50)),
        "fwd_dist_p95": float(np.percentile(fwd_euc_dist, 95)),
        "fwd_dist_mean": float(np.mean(fwd_euc_dist)),
        "depth_err_mean": depth_err_mean,
        "depth_err_p95": depth_err_p95,
    }

    return {
        "rev_opac_support": rev_opac_support,
        "rev_mahal_dist": rev_mahal_dist,
        "rev_euc_dist": rev_euc_dist,
        "rev_splat_normal": rev_splat_normal,
        "rev_anchor_pos": rev_anchor_pos,
        "is_orphan_face": is_orphan_face,
        "fwd_euc_dist": fwd_euc_dist,
        "fwd_support_weight": fwd_support_weight,
        "depth_err_abs": depth_err_abs_np,
        "depth_err_signed": depth_err_signed_np,
        "face_depth_obs_count": face_depth_obs_count_np,
        "vert_depth_pull": vert_depth_pull_np,
        "rgb_mean": rgb_mean_np,
        "rgb_var": rgb_var_np,
        "face_rgb_obs_count": face_rgb_obs_count_np,
        "view_depth_mesh_hw": view_depth_mesh_hw,
        "view_tri_id_hw": view_tri_id_hw,
        "scene_diag": scene_diag,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# 5. Edge RGB Crease Score (Face Color Contrast + Projected 18-View Sobel)
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_edge_rgb_scores(
    f_plus: np.ndarray,
    f_minus: np.ndarray,
    verts_np: np.ndarray,
    faces_np: np.ndarray,
    views_18: dict[str, Any],
    bidir_out: dict[str, Any],
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """
    Compute per-interior-edge RGB discontinuity score `rgb_edge_score[M]` in `[0, 1]`
    combining:
      (a) adjacent face color difference `||rgb_mean[f_plus] - rgb_mean[f_minus]||`, and
      (b) 18-view projected Sobel RGB magnitude sampled along each shared edge's endpoints
          and midpoint where visible in the rasterized G-buffer (`tri_id_hw` matches
          `f_plus` or `f_minus`).
    Returns `(rgb_edge_score [M] f32, rgb_crease_frac float)`.
    """
    fp = np.asarray(f_plus, dtype=np.int64).reshape(-1)
    fm = np.asarray(f_minus, dtype=np.int64).reshape(-1)
    M = int(len(fp))
    if M == 0:
        return np.zeros((0,), dtype=np.float32), 0.0

    verts = np.ascontiguousarray(verts_np, dtype=np.float32)
    faces = np.ascontiguousarray(faces_np, dtype=np.int32)

    # (a) Adjacent face RGB color contrast
    rgb_mean = np.asarray(bidir_out["rgb_mean"], dtype=np.float32)
    rgb_obs = np.asarray(
        bidir_out.get("face_rgb_obs_count", np.ones((len(rgb_mean),), dtype=np.float32)),
        dtype=np.float32,
    )
    has_color = (rgb_obs[fp] > 0.5) & (rgb_obs[fm] > 0.5)
    color_diff = np.linalg.norm(rgb_mean[fp] - rgb_mean[fm], axis=1).astype(np.float32)
    color_score = np.where(has_color, np.clip(color_diff / 0.35, 0.0, 1.0), 0.0).astype(np.float32)

    # Extract shared edge endpoints (va, vb) for each (f_plus, f_minus) pair
    fv_p = faces[fp]  # [M, 3]
    fv_m = faces[fm]  # [M, 3]
    shared_mask = (fv_p[:, :, None] == fv_m[:, None, :]).any(axis=2)  # [M, 3]
    shared_cnt = shared_mask.sum(axis=1)
    good_e = shared_cnt == 2

    p0 = np.empty((M, 3), dtype=np.float32)
    p2 = np.empty((M, 3), dtype=np.float32)
    if np.any(good_e):
        fv_good = fv_p[good_e]
        m_good = shared_mask[good_e]
        shared_v = fv_good[m_good].reshape(-1, 2)
        p0[good_e] = verts[shared_v[:, 0]]
        p2[good_e] = verts[shared_v[:, 1]]
    if np.any(~good_e):
        bad = ~good_e
        p0[bad] = verts[fv_p[bad]].mean(axis=1)
        p2[bad] = verts[fv_m[bad]].mean(axis=1)
    p1 = 0.5 * (p0 + p2)

    # [M, 3, 3] -> sample points (endpoint0, midpoint, endpoint1)
    pts_np = np.stack([p0, p1, p2], axis=1).astype(np.float32)
    pts_t = torch.from_numpy(pts_np).to(device=device, dtype=torch.float32)  # [M, 3, 3]
    fp_t = torch.from_numpy(fp).to(device=device, dtype=torch.int32)[:, None]  # [M, 1]
    fm_t = torch.from_numpy(fm).to(device=device, dtype=torch.int32)[:, None]  # [M, 1]

    # (b) 18-view projected Sobel RGB magnitude gated by G-buffer visibility
    sobel_sum = torch.zeros((M,), dtype=torch.float32, device=device)
    sobel_cnt = torch.zeros((M,), dtype=torch.float32, device=device)

    n_views = int(views_18["n_views"])
    tri_id_list: list[torch.Tensor] | None = bidir_out.get("view_tri_id_hw")
    sobel_list: list[torch.Tensor] = views_18["sobel_rgb_gpu"]

    verts_t = None
    faces_t = None
    if tri_id_list is None:
        verts_t = torch.from_numpy(verts).to(device=device, dtype=torch.float32)
        faces_t = torch.from_numpy(faces).to(device=device, dtype=torch.int64)

    pts_flat = pts_t.view(-1, 3)  # [3*M, 3]

    for v in range(n_views):
        R_t = torch.from_numpy(views_18["R"][v]).to(device=device, dtype=torch.float32)
        t_t = torch.from_numpy(views_18["t"][v]).to(device=device, dtype=torch.float32)
        K_t = torch.from_numpy(views_18["K"][v]).to(device=device, dtype=torch.float32)
        W_v, H_v = int(views_18["WH"][v][0]), int(views_18["WH"][v][1])
        fx_v, fy_v, cx_v, cy_v = (
            float(K_t[0].item()),
            float(K_t[1].item()),
            float(K_t[2].item()),
            float(K_t[3].item()),
        )

        if tri_id_list is not None:
            tri_hw = tri_id_list[v].to(device=device, dtype=torch.int32)
        else:
            assert verts_t is not None and faces_t is not None
            _, tri_64, _, _ = rasterize_mesh_gbuf_gpu(
                verts_t, faces_t, R_t, t_t, K_t, W_v, H_v, device=device
            )
            tri_hw = tri_64.to(dtype=torch.int32)

        sobel_hw = sobel_list[v].to(device=device, dtype=torch.float32)

        p_cam = (pts_flat @ R_t.T + t_t[None, :]).view(M, 3, 3)
        z = p_cam[:, :, 2]
        px = fx_v * (p_cam[:, :, 0] / z.clamp(min=1e-4)) + cx_v
        py = fy_v * (p_cam[:, :, 1] / z.clamp(min=1e-4)) + cy_v

        in_bounds = (z > 0.05) & (px >= 0.0) & (px < float(W_v)) & (py >= 0.0) & (py < float(H_v))
        if not torch.any(in_bounds):
            continue

        px_i = px.long().clamp(0, W_v - 1)
        py_i = py.long().clamp(0, H_v - 1)

        # Check exact pixel + 2x2 floor/ceil neighborhood for edge boundary visibility
        px0 = torch.floor(px - 0.5).long().clamp(0, W_v - 1)
        px1 = (px0 + 1).clamp(0, W_v - 1)
        py0 = torch.floor(py - 0.5).long().clamp(0, H_v - 1)
        py1 = (py0 + 1).clamp(0, H_v - 1)

        t_c = tri_hw[py_i, px_i]
        t_00 = tri_hw[py0, px0]
        t_01 = tri_hw[py0, px1]
        t_10 = tri_hw[py1, px0]
        t_11 = tri_hw[py1, px1]

        vis = in_bounds & (
            (t_c == fp_t)
            | (t_c == fm_t)
            | (t_00 == fp_t)
            | (t_00 == fm_t)
            | (t_01 == fp_t)
            | (t_01 == fm_t)
            | (t_10 == fp_t)
            | (t_10 == fm_t)
            | (t_11 == fp_t)
            | (t_11 == fm_t)
        )
        if not torch.any(vis):
            continue

        sob_vals = sobel_hw[py_i, px_i]
        vis_f = vis.to(dtype=torch.float32)
        sobel_sum += (sob_vals * vis_f).sum(dim=1)
        sobel_cnt += vis_f.sum(dim=1)

    has_sobel = (sobel_cnt > 0.5).cpu().numpy()
    sobel_score = (sobel_sum / sobel_cnt.clamp(min=1.0)).clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
    sobel_score = np.where(has_sobel, sobel_score, 0.0).astype(np.float32)

    both = has_color & has_sobel
    only_color = has_color & (~has_sobel)
    only_sobel = (~has_color) & has_sobel

    rgb_edge_score = np.zeros((M,), dtype=np.float32)
    rgb_edge_score[both] = 0.5 * color_score[both] + 0.5 * sobel_score[both]
    rgb_edge_score[only_color] = color_score[only_color]
    rgb_edge_score[only_sobel] = sobel_score[only_sobel]
    rgb_edge_score = np.clip(rgb_edge_score, 0.0, 1.0).astype(np.float32)

    rgb_crease_frac = float(np.mean(rgb_edge_score >= 0.35))
    return rgb_edge_score, rgb_crease_frac


# ---------------------------------------------------------------------------
# Synthetic Self-Test
# ---------------------------------------------------------------------------


def _build_synthetic_icosphere(subdiv: int = 2, radius: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight unit-radius icosphere for self-testing."""
    t = (1.0 + math.sqrt(5.0)) * 0.5
    verts = np.array(
        [
            [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
            [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
            [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
        ],
        dtype=np.float32,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=np.int32,
    )
    for _ in range(subdiv):
        v_list = verts.tolist()
        mid_cache: dict[tuple[int, int], int] = {}

        def _mid(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key in mid_cache:
                return mid_cache[key]
            m = 0.5 * (np.asarray(v_list[a]) + np.asarray(v_list[b]))
            m = m / max(float(np.linalg.norm(m)), 1e-8)
            idx = len(v_list)
            v_list.append(m.tolist())
            mid_cache[key] = idx
            return idx

        new_faces = []
        for a, b, c in faces:
            ab = _mid(int(a), int(b))
            bc = _mid(int(b), int(c))
            ca = _mid(int(c), int(a))
            new_faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        verts = np.asarray(v_list, dtype=np.float32)
        faces = np.asarray(new_faces, dtype=np.int32)
    return (verts * float(radius)).astype(np.float32), faces


def _look_at_w2c(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV/COLMAP convention w2c (+Z forward, +X right, +Y down)."""
    z_axis = target - eye
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, up)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R = np.stack([x_axis, y_axis, z_axis], axis=0).astype(np.float64)
    t = -(R @ eye.astype(np.float64))
    return R, t


def _run_self_test() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[self-test] Running on device: {device}")

    verts, faces = _build_synthetic_icosphere(subdiv=2, radius=1.0)
    n_v, n_f = len(verts), len(faces)
    print(f"[self-test] Synthetic mesh: V={n_v}, F={n_f}")

    # Build synthetic splats on face centroids + vertices
    rng = np.random.default_rng(42)
    fc = verts[faces].mean(axis=1)
    xyz_sp = np.vstack([verts, fc]).astype(np.float32)
    xyz_sp += rng.normal(0.0, 0.01, size=xyz_sp.shape).astype(np.float32)
    n_sp = len(xyz_sp)
    scales_sp = np.full((n_sp, 3), 0.12, dtype=np.float32)
    quats_sp = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n_sp, 1))
    opac_sp = np.full((n_sp,), 0.85, dtype=np.float32)
    nrm_sp = _safe_unit_normals_np(xyz_sp)
    come_splats = {
        "xyz": xyz_sp,
        "scales": scales_sp,
        "quats_wxyz": quats_sp,
        "opac": opac_sp,
        "normals": nrm_sp,
    }

    # Create 4 synthetic train views + 1 holdout view in a temp directory
    verts_t = torch.from_numpy(verts).to(device=device, dtype=torch.float32)
    faces_t = torch.from_numpy(faces).to(device=device, dtype=torch.int64)
    W, H = 128, 128
    fx = fy = 140.0
    cx = cy = 64.0
    K_np = np.array([fx, fy, cx, cy], dtype=np.float32)
    K_t = torch.from_numpy(K_np).to(device=device)

    angles = [0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi, 0.25 * math.pi]
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    target = np.zeros(3, dtype=np.float64)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        img_dir = tmp_p / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        frames = []
        synth_depths_train: list[torch.Tensor] = []
        synth_alphas_train: list[torch.Tensor] = []

        for idx, ang in enumerate(angles):
            is_holdout = idx == 4
            eye = np.array([3.0 * math.cos(ang), 3.0 * math.sin(ang), 0.8], dtype=np.float64)
            R, t = _look_at_w2c(eye, target, up)
            R_t = torch.from_numpy(R.astype(np.float32)).to(device=device)
            t_t = torch.from_numpy(t.astype(np.float32)).to(device=device)

            depth_m, tri_id, bary, valid_fg = rasterize_mesh_gbuf_gpu(
                verts_t, faces_t, R_t, t_t, K_t, W, H, device=device
            )
            assert depth_m.shape == (H, W) and depth_m.dtype == torch.float32
            assert tri_id.shape == (H, W) and tri_id.dtype == torch.int64
            assert bary.shape == (H, W, 3) and bary.dtype == torch.float32
            assert valid_fg.shape == (H, W) and valid_fg.dtype == torch.bool
            assert torch.all(torch.isfinite(depth_m)) and torch.all(torch.isfinite(bary))
            assert torch.any(valid_fg), f"View {idx} has zero foreground pixels"

            # Paint two-tone hemisphere RGB (top red, bottom blue) so edges have clear contrast
            hit = (tri_id >= 0).cpu().numpy()
            rgba = np.zeros((H, W, 4), dtype=np.uint8)
            tri_np = tri_id.cpu().numpy()
            top_faces = (fc[:, 2] >= 0.0)
            is_top = np.zeros((H, W), dtype=bool)
            is_top[hit] = top_faces[tri_np[hit]]
            # OpenCV writes BGRA
            rgba[hit & is_top] = [30, 40, 220, 255]
            rgba[hit & (~is_top)] = [220, 120, 30, 255]

            rel_name = f"images/view_{idx:02d}.png"
            cv2.imwrite(str(tmp_p / rel_name), rgba)

            frames.append(
                {
                    "file_path": rel_name,
                    "width": W,
                    "height": H,
                    "fl_x": fx,
                    "fl_y": fy,
                    "cx": cx,
                    "cy": cy,
                    "w2c_colmap_R": R.tolist(),
                    "w2c_colmap_t": t.tolist(),
                    "is_holdout": is_holdout,
                }
            )
            if not is_holdout:
                noise = torch.randn_like(depth_m) * 0.005
                d_noisy = torch.where(depth_m > 1e-4, (depth_m + noise).clamp(min=1e-4), torch.zeros_like(depth_m))
                synth_depths_train.append(d_noisy)
                synth_alphas_train.append((depth_m > 1e-4).to(dtype=torch.float32))

        meta_path = tmp_p / "cameras_meta.json"
        meta_path.write_text(json.dumps({"frames": frames}, indent=2), encoding="utf-8")

        # 1. Test load_train_18_rgba_views (must exclude holdout -> 4 views)
        views = load_train_18_rgba_views(meta_path, device=device)
        assert views["n_views"] == 4, f"Expected 4 train views, got {views['n_views']}"
        for req_k in (
            "n_views", "names", "R", "R_flat", "t", "C", "K", "WH", "is_closeup",
            "alphas_raw", "alphas_dil", "rgb_gpu", "sobel_rgb_gpu", "rgb_cpu",
        ):
            assert req_k in views, f"Missing key {req_k} in views dict"
        assert len(views["rgb_gpu"]) == 4 and views["rgb_gpu"][0].shape == (H, W, 3)
        assert len(views["sobel_rgb_gpu"]) == 4 and views["sobel_rgb_gpu"][0].shape == (H, W)
        assert len(views["rgb_cpu"]) == 4 and views["rgb_cpu"][0].shape == (H, W, 3)
        for s_t in views["sobel_rgb_gpu"]:
            assert torch.all(torch.isfinite(s_t))
            assert float(s_t.min().item()) >= 0.0 and float(s_t.max().item()) <= 1.0 + 1e-6

        # 2. Test refine_depths_rgb_guided_gpu
        refined = refine_depths_rgb_guided_gpu(
            synth_depths_train, synth_alphas_train, views, device=device, scene_diag=2.0
        )
        assert len(refined) == 4
        for d_raw, d_ref, a_p in zip(synth_depths_train, refined, synth_alphas_train):
            assert d_ref.shape == d_raw.shape and torch.all(torch.isfinite(d_ref))
            bg = (d_raw <= 1e-4) | (a_p < 0.5)
            assert torch.all(d_ref[bg] == 0.0), "Background pixels must remain exact 0.0"
            fg = ~bg
            max_delta = float((d_ref[fg] - d_raw[fg]).abs().max().item())
            assert max_delta <= 0.012 * 2.0 + 1e-5, f"Depth shift exceeded clamp: {max_delta}"

        # 3. Test compute_bidirectional_signals_gpu
        bidir = compute_bidirectional_signals_gpu(
            verts, faces, come_splats, views, refined, device=device
        )
        expected_summary_keys = {
            "rev_dist_p50", "rev_dist_p95", "rev_dist_mean",
            "rev_mahal_p50", "rev_mahal_p95", "rev_opac_support_mean",
            "orphan_face_pct", "fwd_dist_p50", "fwd_dist_p95", "fwd_dist_mean",
            "depth_err_mean", "depth_err_p95",
        }
        assert set(bidir["summary"].keys()) == expected_summary_keys
        for k, val in bidir["summary"].items():
            assert math.isfinite(val), f"Non-finite summary[{k}]={val}"
        assert bidir["rev_opac_support"].shape == (n_f,)
        assert bidir["rev_mahal_dist"].shape == (n_f,)
        assert bidir["rev_euc_dist"].shape == (n_f,)
        assert bidir["rev_splat_normal"].shape == (n_f, 3)
        assert bidir["rev_anchor_pos"].shape == (n_f, 3)
        assert bidir["is_orphan_face"].shape == (n_f,) and bidir["is_orphan_face"].dtype == np.bool_
        assert bidir["fwd_euc_dist"].shape == (n_sp,)
        assert bidir["fwd_support_weight"].shape == (n_v,)
        assert bidir["depth_err_abs"].shape == (n_f,)
        assert bidir["depth_err_signed"].shape == (n_f,)
        assert bidir["vert_depth_pull"].shape == (n_v, 3)
        assert bidir["rgb_mean"].shape == (n_f, 3)
        assert bidir["rgb_var"].shape == (n_f,)
        for arr_k in (
            "rev_opac_support", "rev_mahal_dist", "rev_euc_dist", "rev_splat_normal",
            "rev_anchor_pos", "fwd_euc_dist", "fwd_support_weight", "depth_err_abs",
            "depth_err_signed", "vert_depth_pull", "rgb_mean", "rgb_var",
        ):
            assert np.all(np.isfinite(bidir[arr_k])), f"Non-finite values in bidir['{arr_k}']"

        # 4. Test compute_edge_rgb_scores
        _, fa_pairs, _, topo = _extract_edge_topology(faces, n_v)
        assert topo["interior_edges"] > 0
        f_plus = fa_pairs[:, 0]
        f_minus = fa_pairs[:, 1]
        edge_scores, crease_frac = compute_edge_rgb_scores(
            f_plus, f_minus, verts, faces, views, bidir, device=device
        )
        assert edge_scores.shape == (len(f_plus),) and edge_scores.dtype == np.float32
        assert np.all(np.isfinite(edge_scores))
        assert float(edge_scores.min()) >= 0.0 and float(edge_scores.max()) <= 1.0 + 1e-6
        assert 0.0 <= crease_frac <= 1.0 and crease_frac > 0.0, (
            f"Expected positive crease_frac on two-tone sphere, got {crease_frac}"
        )

    dt = time.perf_counter() - t0
    print(
        f"[self-test] PASS in {dt:.2f}s | summary={json.dumps(bidir['summary'], indent=2)} | "
        f"rgb_crease_frac={crease_frac:.4f}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Experiment 1: RGB Guidance & Bidirectional 3DGS<->Mesh Module")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic CUDA self-test")
    args = parser.parse_args()
    if args.self_test:
        return _run_self_test()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
