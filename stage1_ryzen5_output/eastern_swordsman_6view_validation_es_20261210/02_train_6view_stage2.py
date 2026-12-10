#!/usr/bin/env python3
"""
Step 2 (4-View Orthogonal Ablation, 0% AI — Pure Native CUDA GPU-QP2):
Trains and compares two Stage 2 3DGS reconstructions from 4 orthogonal 1536x1536 RGBA views:
  - `--mode baseline`  : Unregularized 4-view GPU-QP2 (`bg=(0,0,0)`, no connectivity/hull clamping)
                         from `init_baseline_visual_hull.npz` -> `gs_out/baseline_4view_stage2.ply`
  - `--mode connected` : Dual-bg alternating macro-block GPU-QP2 (`bg=(0,0,0) <-> (1,1,1)`) with
                         superellipse shell/SDF, k-NN smoothness, and silhouette regularizers
                         from `init_connected_superellipse.npz` -> `gs_out/connected_4view_stage2.ply`
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
import torch.nn.functional as F

OUT_DIR = Path(__file__).resolve().parent
CAP_DIR = OUT_DIR / "capture_1536"
META_JSON = CAP_DIR / "cameras_meta.json"
GS_OUT_DIR = OUT_DIR / "gs_out"
VAL_META_PATH = Path(r"C:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_uniform36_4tier\gt_eval\cameras_meta.json")
VAL_CAP_DIR = VAL_META_PATH.parent.parent / "capture_1536"
VAL_VIEW_INDICES = (6, 9, 10, 13, 16, 18)
VAL_CHECK_EVERY = 20
VAL_MIN_UPDATES = 120
VAL_PATIENCE = 4
VAL_MAX_UPDATES = 400

PAPER2_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\lego_gpu_qp2_paper2")
for _p in (str(PAPER2_DIR), str(OUT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nvrtc_gpu_qp2 import (
    NativeCudaKernels,
    GpuQP2RendererAndSolver,
    compute_loss_and_pixel_grad,
    make_separable_ssim_kernels,
    sep_gauss_blur,
    ptr,
)

_lego_mod = importlib.import_module("02_train_lego_gpu_qp2")
build_morton_pairs_fast_gpu = _lego_mod.build_morton_pairs_fast_gpu
adaptive_densify_and_prune = _lego_mod.adaptive_densify_and_prune
export_world_ply = _lego_mod.export_world_ply
rodrigues_batch_np = _lego_mod.rodrigues_batch_np


def normals_to_rodrigues_np(normals: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Compute minimal Rodrigues vectors aligning each Gaussian's thin local axis to outward normal."""
    n_pts = len(normals)
    nrm = np.asarray(normals, dtype=np.float64)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)

    sc = np.asarray(scale, dtype=np.float64)
    if sc.ndim == 1:
        sc = np.repeat(sc[:, None], 3, axis=1)

    a_vec = np.zeros((n_pts, 3), dtype=np.float64)
    sc_min = sc.min(axis=1)
    sc_max = sc.max(axis=1)
    aniso = sc_min < (0.9 * np.maximum(sc_max, 1e-12))
    min_ax = np.argmin(sc, axis=1)
    for i in range(n_pts):
        ax = int(min_ax[i]) if aniso[i] else 2
        a_vec[i, ax] = 1.0

    cr = np.cross(a_vec, nrm)
    s = np.linalg.norm(cr, axis=1)
    c = np.clip(np.sum(a_vec * nrm, axis=1), -1.0, 1.0)

    w = np.zeros((n_pts, 3), dtype=np.float32)
    mask_rot = s > 1e-6
    if np.any(mask_rot):
        theta = np.arctan2(s[mask_rot], c[mask_rot])
        axis = cr[mask_rot] / s[mask_rot, None]
        w[mask_rot] = (axis * theta[:, None]).astype(np.float32)

    mask_anti = (~mask_rot) & (c < 0.0)
    if np.any(mask_anti):
        a_sub = a_vec[mask_anti]
        ref = np.where(np.abs(a_sub[:, 0:1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
        perp = np.cross(a_sub, ref)
        perp = perp / np.maximum(np.linalg.norm(perp, axis=1, keepdims=True), 1e-12)
        w[mask_anti] = (perp * math.pi).astype(np.float32)

    return w


def build_params_from_init_npz(npz_data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
    """Convert world-space init .npz arrays into normalized 13-param GPU-QP2 tensor on CPU."""
    scene_center = np.asarray(npz_data["scene_center"], dtype=np.float32).reshape(3)
    cam_extent = float(np.asarray(npz_data["cam_extent"], dtype=np.float64).item())

    xyz = np.asarray(npz_data["xyz"], dtype=np.float32)
    N = int(xyz.shape[0])
    xyz_norm = (xyz - scene_center[None, :]) / cam_extent

    sc = np.asarray(npz_data["scale"], dtype=np.float32)
    if sc.ndim == 1:
        sc = np.repeat(sc[:, None], 3, axis=1)
    log_scale_norm = np.log(np.maximum(sc, 1e-8) / cam_extent)

    op_raw = np.asarray(npz_data["opacity"], dtype=np.float32).reshape(-1)
    if float(op_raw.min()) >= 0.0 and float(op_raw.max()) <= 1.0:
        op_c = np.clip(op_raw, 1e-4, 1.0 - 1e-4)
        op_logit = np.log(op_c / (1.0 - op_c))
    else:
        op_logit = op_raw

    rgb_raw = np.asarray(npz_data["rgb"], dtype=np.float32)
    if float(rgb_raw.max()) > 1.5:
        rgb_raw = rgb_raw / 255.0
    rgb_c = np.clip(rgb_raw, 0.01, 0.99)
    rgb_logit = np.log(rgb_c / (1.0 - rgb_c))

    if "normals" in npz_data:
        w_init = normals_to_rodrigues_np(npz_data["normals"], sc)
    else:
        w_init = np.zeros((N, 3), dtype=np.float32)

    params0 = np.zeros((N, 13), dtype=np.float32)
    params0[:, 0:3] = xyz_norm
    params0[:, 3:6] = log_scale_norm
    params0[:, 6:9] = w_init
    params0[:, 9] = op_logit
    params0[:, 10:13] = rgb_logit
    return params0, scene_center, cam_extent


def _downsample_rgba_premult(rgba_f32: np.ndarray, size: int) -> np.ndarray:
    """Premultiplied area downsample preventing black-edge halo on white/gray backgrounds."""
    pre = rgba_f32[:, :, :3] * rgba_f32[:, :, 3:4]
    pre_s = cv2.resize(pre, (size, size), interpolation=cv2.INTER_AREA)
    a_s = np.clip(cv2.resize(rgba_f32[:, :, 3], (size, size), interpolation=cv2.INTER_AREA), 0.0, 1.0)
    rgb_s = np.where(a_s[:, :, None] > 1e-4, np.clip(pre_s / np.maximum(a_s[:, :, None], 1e-4), 0.0, 1.0), 0.0)
    return np.dstack([rgb_s, a_s]).astype(np.float32)


def _compute_tight_roi_tiles(alpha_hw: np.ndarray, W: int, H: int, pad_tiles: int = 2) -> list[int]:
    tx_max, ty_max = (W + 15) // 16, (H + 15) // 16
    ys, xs = np.nonzero(alpha_hw > 0.005)
    if len(xs) == 0:
        return [0, 0, tx_max, ty_max]
    x0 = max(0, int(xs.min() // 16) - pad_tiles)
    y0 = max(0, int(ys.min() // 16) - pad_tiles)
    x1 = min(tx_max, int(xs.max() // 16) + 1 + pad_tiles)
    y1 = min(ty_max, int(ys.max() // 16) + 1 + pad_tiles)
    return [x0, y0, x1, y1]


def load_4view_scene(scene_center: np.ndarray, cam_extent: float, dev: torch.device) -> dict[str, Any]:
    """Load the 4 orthogonal 1536x1536 RGBA views, extrinsics, multi-res intrinsics, ROIs, and dilated alphas."""
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    frames = sorted(meta["frames"], key=lambda fr: int(fr["view_index"]))
    assert len(frames) == 6, f"Expected 6 two-height views, found {len(frames)}"

    R_list, C_list, K1536_list = [], [], []
    rgba768_list, rgba1024_list, alpha1536_list = [], [], []
    roi768_list, roi1024_list = [], []
    names = []

    for fr in frames:
        img_path = CAP_DIR / fr["file_path"]
        bgra = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if bgra is None or bgra.shape[2] != 4:
            raise FileNotFoundError(f"Expected 4-channel RGBA image at {img_path}")
        rgba_1536 = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA).astype(np.float32) * (1.0 / 255.0)
        h0, w0 = rgba_1536.shape[:2]
        assert (w0, h0) == (1536, 1536), f"Unexpected input resolution {(w0, h0)} for {img_path}"

        rgba_768 = _downsample_rgba_premult(rgba_1536, 768)
        rgba_1024 = _downsample_rgba_premult(rgba_1536, 1024)

        alpha1536_list.append(rgba_1536[:, :, 3])
        rgba768_list.append(rgba_768)
        rgba1024_list.append(rgba_1024)
        roi768_list.append(_compute_tight_roi_tiles(rgba_768[:, :, 3], 768, 768, pad_tiles=2))
        roi1024_list.append(_compute_tight_roi_tiles(rgba_1024[:, :, 3], 1024, 1024, pad_tiles=2))

        R_w2c = np.asarray(fr["w2c_colmap_R"], dtype=np.float32).reshape(9)
        eye = np.asarray(fr["eye"], dtype=np.float64).reshape(3)
        C_norm = ((eye - scene_center.astype(np.float64)) / cam_extent).astype(np.float32)
        K_1536 = np.array([fr["fl_x"], fr["fl_y"], fr["cx"], fr["cy"]], dtype=np.float32)

        R_list.append(R_w2c)
        C_list.append(C_norm)
        K1536_list.append(K_1536)
        names.append(str(fr["label"]))

    K_1536_arr = np.stack(K1536_list, axis=0)
    alphas_1536_t = torch.from_numpy(np.stack(alpha1536_list, axis=0)).to(dev, dtype=torch.float32)
    alphas_4_dilated_gpu = F.max_pool2d(
        alphas_1536_t.unsqueeze(1), kernel_size=5, stride=1, padding=2
    ).squeeze(1).contiguous()
    del alphas_1536_t

    return {
        "names": names,
        "frames_meta": frames,
        "R": np.stack(R_list, axis=0),
        "C": np.stack(C_list, axis=0),
        "K_1536": K_1536_arr,
        "K_1024": (K_1536_arr * (1024.0 / 1536.0)).astype(np.float32),
        "K_768": (K_1536_arr * (768.0 / 1536.0)).astype(np.float32),
        "rgba_1024": np.stack(rgba1024_list, axis=0),
        "rgba_768": np.stack(rgba768_list, axis=0),
        "rois_1024": np.array(roi1024_list, dtype=np.int32),
        "rois_768": np.array(roi768_list, dtype=np.int32),
        "alphas_4_dilated_gpu": alphas_4_dilated_gpu,
    }


def ray_variance_loss(mom, valid, coefficient):
    # Conditional variance of T_i*alpha_i contributions; 30 mm dead band in world units.
    a = mom[...,0].clamp_min(0.20)
    variance = (mom[...,2]/a - (mom[...,1]/a).square()).clamp_min(0.0)
    mask = valid & (mom[...,0].detach() >= 0.20)
    width2 = (0.030/(2*6.28))**2
    return coefficient * ((variance-width2).clamp_min(0.0)*mask).sum() / valid.sum().clamp_min(1)


def bregman_kl(pred, target, coefficient, grad, curv):
    # Shifted generalized KL in I(target || prediction), not a probability normalization.
    eps = 0.05
    p, q = pred + eps, target + eps
    weight = coefficient / p.numel()
    loss = weight * (q*(q.log()-p.log()) - q + p).sum()
    return float(loss.item()), weight*(1-q/p) if grad else None, weight*q/p.square() if curv else None


class DualBgGpuQP2Trainer:
    """Micro-batched (`mb=2`) native CUDA GPU-QP2 trainer supporting arbitrary background `bg=(r,g,b)`."""

    def __init__(self, kernels: NativeCudaKernels, W: int, H: int, pos_eps: float = 1e-4):
        self.k = kernels
        self.W = int(W)
        self.H = int(H)
        self.tiles_x = (self.W + 15) // 16
        self.tiles_y = (self.H + 15) // 16
        self.pos_eps = float(pos_eps)
        self.dev = torch.device("cuda")
        self.kh, self.kv = make_separable_ssim_kernels(self.dev)
        self.alpha_thresh = 1.0 / 255.0
        self.ray_weight = 0.0
        self.kl_weight = 0.0

    def _ray_moments(self, proj, depths, touched, ranges, indices, B):
        # Keep the exact renderer's depth sorting, premultiplied visibility and early stop.
        # Valid depths are expressed in camera extent units; encoding z/2 safely inside (0,1).
        z0 = torch.where(touched > 0, depths, 1.0) * 0.5
        z = z0.clamp(0.025, 0.975)
        moment_proj = proj.clone()
        moment_proj[:, 6] = 1.0
        moment_proj[:, 7] = z
        moment_proj[:, 8] = z.square()
        chw = (B, self.H, self.W)
        moments = torch.zeros((*chw, 3), device=self.dev)
        mt = torch.ones(chw, device=self.dev)
        ml = torch.full(chw, -1, dtype=torch.int32, device=self.dev)
        self.k.launch("forward_render_tiles_kernel", (self.tiles_x, self.tiles_y, B), (16,16,1), [
            ptr(ranges), ptr(indices), ptr(moment_proj), ctypes.c_int(B), ctypes.c_int(self.W),
            ctypes.c_int(self.H), ctypes.c_int(self.tiles_x), ctypes.c_int(self.tiles_y),
            ctypes.c_float(0), ctypes.c_float(0), ctypes.c_float(0), ctypes.c_float(self.alpha_thresh),
            ptr(moments), ptr(mt), ptr(ml)])
        return moments, mt, ml, moment_proj, z, ((z0 > 0.025) & (z0 < 0.975))

    def _micro_step(
        self,
        params: torch.Tensor,
        cam_R: torch.Tensor,
        cam_C: torch.Tensor,
        cam_K: torch.Tensor,
        roi_tiles_cpu: np.ndarray,
        gt_rgba_cpu: np.ndarray | None,
        bg: tuple[float, float, float],
        need_grad: bool,
        need_curv: bool,
        pair_i: torch.Tensor | None,
        pair_j: torch.Tensor | None,
        partner_of: torch.Tensor | None,
        rho_cross: float,
        weight_scale: float,
        dual_bg: bool = False,
    ) -> dict[str, Any]:
        B = int(cam_R.shape[0])
        N = int(params.shape[0])
        BN = B * N
        roi_tiles = torch.from_numpy(roi_tiles_cpu).to(self.dev)

        proj_data = torch.empty((BN, 9), dtype=torch.float32, device=self.dev)
        proj_jac = torch.empty((BN, 45), dtype=torch.float32, device=self.dev) if need_grad else None
        tile_bbox = torch.empty((BN, 4), dtype=torch.int32, device=self.dev)
        depths = torch.empty((BN,), dtype=torch.float32, device=self.dev)
        tiles_touched = torch.zeros((BN,), dtype=torch.int32, device=self.dev)

        blk = 256
        grd = (BN + blk - 1) // blk
        self.k.launch(
            "project_gaussians_fd_kernel",
            (grd, 1, 1),
            (blk, 1, 1),
            [
                ptr(params), ptr(cam_R), ptr(cam_C), ptr(cam_K), ptr(roi_tiles),
                ctypes.c_int(B), ctypes.c_int(N), ctypes.c_int(self.W), ctypes.c_int(self.H),
                ctypes.c_int(self.tiles_x), ctypes.c_int(self.tiles_y),
                ctypes.c_float(self.pos_eps), ctypes.c_int(1 if need_grad else 0),
                ptr(proj_data), ptr(proj_jac), ptr(tile_bbox), ptr(depths), ptr(tiles_touched),
            ],
        )

        tt_i64 = tiles_touched.to(torch.int64)
        cum = torch.cumsum(tt_i64, dim=0)
        total_inter = int(cum[-1].item()) if BN > 0 else 0

        out_img = torch.zeros((B, self.H, self.W, 3), dtype=torch.float32, device=self.dev)
        out_T = torch.ones((B, self.H, self.W), dtype=torch.float32, device=self.dev)
        out_last = torch.full((B, self.H, self.W), -1, dtype=torch.int32, device=self.dev)
        tile_ranges = torch.zeros((B * self.tiles_x * self.tiles_y, 2), dtype=torch.int32, device=self.dev)

        if total_inter > 0:
            offsets = cum - tt_i64
            keys = torch.empty((total_inter,), dtype=torch.int64, device=self.dev)
            vals = torch.empty((total_inter,), dtype=torch.int32, device=self.dev)
            self.k.launch(
                "emit_tile_keys_kernel",
                (grd, 1, 1),
                (blk, 1, 1),
                [
                    ptr(tile_bbox), ptr(depths), ptr(tiles_touched), ptr(offsets),
                    ctypes.c_int(B), ctypes.c_int(N), ctypes.c_int(self.tiles_x), ctypes.c_int(self.tiles_y),
                    ptr(keys), ptr(vals),
                ],
            )
            s_idx = torch.argsort(keys)
            sorted_keys = keys[s_idx].contiguous()
            sorted_vals = vals[s_idx].contiguous()
            del keys, vals, s_idx

            self.k.launch(
                "find_tile_ranges_kernel",
                ((total_inter + 255) // 256, 1, 1),
                (256, 1, 1),
                [ptr(sorted_keys), ctypes.c_longlong(total_inter), ptr(tile_ranges)],
            )
            del sorted_keys
        else:
            sorted_vals = torch.empty((1,), dtype=torch.int32, device=self.dev)

        bg_r, bg_g, bg_b = (0.0, 0.0, 0.0) if dual_bg else (float(bg[0]), float(bg[1]), float(bg[2]))
        self.k.launch(
            "forward_render_tiles_kernel",
            (self.tiles_x, self.tiles_y, B),
            (16, 16, 1),
            [
                ptr(tile_ranges), ptr(sorted_vals), ptr(proj_data),
                ctypes.c_int(B), ctypes.c_int(self.W), ctypes.c_int(self.H),
                ctypes.c_int(self.tiles_x), ctypes.c_int(self.tiles_y),
                ctypes.c_float(bg_r), ctypes.c_float(bg_g), ctypes.c_float(bg_b),
                ctypes.c_float(self.alpha_thresh),
                ptr(out_img), ptr(out_T), ptr(out_last),
            ],
        )

        if gt_rgba_cpu is None:
            return {"pred": out_img, "transmittance": out_T}

        tx0, ty0 = int(roi_tiles_cpu[:, 0].min()), int(roi_tiles_cpu[:, 1].min())
        tx1, ty1 = int(roi_tiles_cpu[:, 2].max()), int(roi_tiles_cpu[:, 3].max())
        px0, py0 = max(0, tx0 * 16), max(0, ty0 * 16)
        px1, py1 = min(self.W, tx1 * 16), min(self.H, ty1 * 16)
        if px1 <= px0 or py1 <= py0:
            px0, py0, px1, py1 = 0, 0, self.W, self.H

        pred_sub = out_img[:, py0:py1, px0:px1, :]
        gt_rgba_sub = torch.from_numpy(gt_rgba_cpu[:, py0:py1, px0:px1, :]).to(self.dev, dtype=torch.float32)
        gt_a = gt_rgba_sub[:, :, :, 3:4]
        gt_fg = gt_rgba_sub[:, :, :, :3] * gt_a
        area_ratio = float((py1 - py0) * (px1 - px0)) / float(self.H * self.W)

        ray_ctx = None
        ray_loss = 0.0
        extra_xyz = None
        if self.ray_weight and total_inter > 0:
            moments, mt, ml, moment_proj, z, z_live = self._ray_moments(
                proj_data, depths, tiles_touched, tile_ranges, sorted_vals, B
            )
            valid = (-F.max_pool2d(-gt_a.permute(0,3,1,2), 5, 1, 2)[:,0] >= 0.98)
            sl = (slice(None), slice(py0,py1), slice(px0,px1))
            with torch.set_grad_enabled(need_grad):
                mom = moments[sl].detach().requires_grad_(need_grad)
                ray = ray_variance_loss(mom, valid, self.ray_weight * weight_scale)
                ray_loss = float(ray.item())
                if need_grad:
                    (grad_mom,) = torch.autograd.grad(ray, mom)
                    d_ray = torch.zeros_like(moments)
                    d_ray[sl] = grad_mom
                    ray_ctx = (moment_proj, mt, ml, d_ray, z, z_live)
        if dual_bg:
            # Exact analytical identity: I(white) = I(black) + T
            pred_wht_sub = pred_sub + out_T[:, py0:py1, px0:px1].unsqueeze(-1)
            gt_wht_sub = gt_fg + (1.0 - gt_a)
            del gt_rgba_sub, gt_a

            gt_b_bchw = gt_fg.permute(0, 3, 1, 2).contiguous()
            gt_mu_b = sep_gauss_blur(gt_b_bchw, self.kh, self.kv)
            gt_sig2_b = sep_gauss_blur(gt_b_bchw * gt_b_bchw, self.kh, self.kv) - gt_mu_b * gt_mu_b

            gt_w_bchw = gt_wht_sub.permute(0, 3, 1, 2).contiguous()
            gt_mu_w = sep_gauss_blur(gt_w_bchw, self.kh, self.kv)
            gt_sig2_w = sep_gauss_blur(gt_w_bchw * gt_w_bchw, self.kh, self.kv) - gt_mu_w * gt_mu_w

            loss_b, dL_b, wbar_b = compute_loss_and_pixel_grad(
                pred_sub, gt_fg, gt_mu_b, gt_sig2_b, self.kh, self.kv, need_grad=need_grad, need_wbar=need_curv
            )
            loss_w, dL_w, wbar_w = compute_loss_and_pixel_grad(
                pred_wht_sub, gt_wht_sub, gt_mu_w, gt_sig2_w, self.kh, self.kv, need_grad=need_grad, need_wbar=need_curv
            )
            if self.kl_weight:
                dl, dg, dh = bregman_kl(pred_sub, gt_fg, self.kl_weight, need_grad, need_curv)
                loss_b += dl
                if need_grad: dL_b = dL_b + dg
                if need_curv: wbar_b = wbar_b + dh
                dl, dg, dh = bregman_kl(pred_wht_sub, gt_wht_sub, self.kl_weight, need_grad, need_curv)
                loss_w += dl
                if need_grad: dL_w = dL_w + dg
                if need_curv: wbar_w = wbar_w + dh
            loss_weighted = 0.5 * (loss_b + loss_w) * area_ratio * weight_scale + ray_loss
            if not need_grad:
                return {"loss": loss_weighted, "pred": out_img}

            scale_half = 0.5 * area_ratio * weight_scale
            dL_full_b = torch.zeros_like(out_img)
            dL_full_b[:, py0:py1, px0:px1, :] = dL_b * scale_half
            dL_full_w = torch.zeros_like(out_img)
            dL_full_w[:, py0:py1, px0:px1, :] = dL_w * scale_half

            wbar_full_b = wbar_full_w = None
            if need_curv:
                wbar_full_b = torch.zeros_like(out_img)
                wbar_full_b[:, py0:py1, px0:px1, :] = wbar_b * scale_half
                wbar_full_w = torch.zeros_like(out_img)
                wbar_full_w[:, py0:py1, px0:px1, :] = wbar_w * scale_half
        else:
            bg_t = torch.tensor([bg_r, bg_g, bg_b], dtype=torch.float32, device=self.dev).view(1, 1, 1, 3)
            gt_sub = gt_fg + (1.0 - gt_a) * bg_t
            del gt_rgba_sub, gt_a

            gt_sub_bchw = gt_sub.permute(0, 3, 1, 2).contiguous()
            gt_mu = sep_gauss_blur(gt_sub_bchw, self.kh, self.kv)
            gt_sig2 = sep_gauss_blur(gt_sub_bchw * gt_sub_bchw, self.kh, self.kv) - gt_mu * gt_mu

            loss_sub, dL_sub, wbar_sub = compute_loss_and_pixel_grad(
                pred_sub, gt_sub, gt_mu, gt_sig2, self.kh, self.kv, need_grad=need_grad, need_wbar=need_curv
            )
            loss_weighted = loss_sub * area_ratio * weight_scale
            if not need_grad:
                return {"loss": loss_weighted, "pred": out_img}

            dL_full = torch.zeros_like(out_img)
            dL_full[:, py0:py1, px0:px1, :] = dL_sub * (area_ratio * weight_scale)

            wbar_full = None
            if need_curv:
                wbar_full = torch.zeros_like(out_img)
                wbar_full[:, py0:py1, px0:px1, :] = wbar_sub * (area_ratio * weight_scale)

        grad_img9 = torch.zeros((BN, 9), dtype=torch.float32, device=self.dev)
        curv_img42 = torch.zeros((BN, 42), dtype=torch.float32, device=self.dev) if need_curv else None
        adj_cross81 = (
            torch.zeros((BN, 81), dtype=torch.float32, device=self.dev)
            if (need_curv and rho_cross > 0.0)
            else None
        )

        if total_inter > 0:
            if dual_bg:
                for bg_c, dL_c, wbar_c in (
                    ((0.0, 0.0, 0.0), dL_full_b, wbar_full_b),
                    ((1.0, 1.0, 1.0), dL_full_w, wbar_full_w),
                ):
                    self.k.launch(
                        "backward_grad_curv_tiles_kernel",
                        (self.tiles_x, self.tiles_y, B),
                        (16, 16, 1),
                        [
                            ptr(tile_ranges), ptr(sorted_vals), ptr(proj_data),
                            ptr(out_T), ptr(out_last), ptr(dL_c), ptr(wbar_c), ptr(partner_of),
                            ctypes.c_int(B), ctypes.c_int(N), ctypes.c_int(self.W), ctypes.c_int(self.H),
                            ctypes.c_int(self.tiles_x), ctypes.c_int(self.tiles_y),
                            ctypes.c_float(bg_c[0]), ctypes.c_float(bg_c[1]), ctypes.c_float(bg_c[2]),
                            ctypes.c_float(self.alpha_thresh),
                            ctypes.c_int(1 if need_curv else 0),
                            ptr(grad_img9), ptr(curv_img42), ptr(adj_cross81),
                        ],
                    )
            else:
                self.k.launch(
                    "backward_grad_curv_tiles_kernel",
                    (self.tiles_x, self.tiles_y, B),
                    (16, 16, 1),
                    [
                        ptr(tile_ranges), ptr(sorted_vals), ptr(proj_data),
                        ptr(out_T), ptr(out_last), ptr(dL_full), ptr(wbar_full), ptr(partner_of),
                        ctypes.c_int(B), ctypes.c_int(N), ctypes.c_int(self.W), ctypes.c_int(self.H),
                        ctypes.c_int(self.tiles_x), ctypes.c_int(self.tiles_y),
                        ctypes.c_float(bg_r), ctypes.c_float(bg_g), ctypes.c_float(bg_b),
                        ctypes.c_float(self.alpha_thresh),
                        ctypes.c_int(1 if need_curv else 0),
                        ptr(grad_img9), ptr(curv_img42), ptr(adj_cross81),
                    ],
                )

        if ray_ctx is not None:
            mp, mt, ml, dr, z, live = ray_ctx
            rg = torch.zeros_like(grad_img9)
            self.k.launch("backward_grad_curv_tiles_kernel", (self.tiles_x,self.tiles_y,B), (16,16,1), [
                ptr(tile_ranges), ptr(sorted_vals), ptr(mp), ptr(mt), ptr(ml), ptr(dr), ptr(None),
                ptr(partner_of), ctypes.c_int(B), ctypes.c_int(N), ctypes.c_int(self.W), ctypes.c_int(self.H),
                ctypes.c_int(self.tiles_x), ctypes.c_int(self.tiles_y), ctypes.c_float(0), ctypes.c_float(0),
                ctypes.c_float(0), ctypes.c_float(self.alpha_thresh), ctypes.c_int(0),
                ptr(rg), ptr(None), ptr(None)])
            grad_img9[:, :6] += rg[:, :6]
            # The CUDA raster adjoint returns logit-color gradients. Undo the sigmoid
            # factors for channels z and z², then apply dz/d(camera_z) and camera rotation.
            z2 = z.square()
            dz = rg[:,7] / (z*(1-z)) + 2*z*rg[:,8] / (z2*(1-z2))
            extra_xyz = ((0.5*dz*live).view(B,N,1) * cam_R.reshape(B,3,3)[:,2,None,:]).sum(0)

        M = int(pair_i.shape[0])
        out_grad13 = torch.zeros((N, 13), dtype=torch.float32, device=self.dev)
        out_B_pair = torch.zeros((M, 26, 26), dtype=torch.float32, device=self.dev) if need_curv else None
        self.k.launch(
            "assemble_13d_grad_curv_kernel",
            ((M + 127) // 128, 1, 1),
            (128, 1, 1),
            [
                ptr(grad_img9), ptr(curv_img42), ptr(adj_cross81), ptr(proj_jac), ptr(tiles_touched),
                ptr(pair_i), ptr(pair_j),
                ctypes.c_int(B), ctypes.c_int(N), ctypes.c_int(M),
                ctypes.c_float(rho_cross), ctypes.c_int(1 if need_curv else 0),
                ptr(out_grad13), ptr(out_B_pair),
            ],
        )

        if extra_xyz is not None:
            out_grad13[:, :3] += extra_xyz
        pos2d_grad = torch.norm(grad_img9[:, 0:2], dim=1).view(B, N).sum(dim=0)
        vis_cnt = (tiles_touched.view(B, N) > 0).sum(dim=0)
        return {
            "loss": loss_weighted,
            "grad13": out_grad13,
            "B_pair": out_B_pair,
            "pos2d_grad": pos2d_grad,
            "vis_cnt": vis_cnt,
        }

    def batch_step(
        self,
        params: torch.Tensor,
        scene_pack: dict[str, Any],
        batch_ids: list[int],
        res_size: int,
        bg: tuple[float, float, float],
        need_grad: bool,
        need_curv: bool,
        pair_i: torch.Tensor | None = None,
        pair_j: torch.Tensor | None = None,
        partner_of: torch.Tensor | None = None,
        rho_cross: float = 0.0,
        micro_size: int = 2,
        dual_bg: bool = False,
    ) -> dict[str, Any]:
        B_total = len(batch_ids)
        N = int(params.shape[0])
        K_key = f"K_{res_size}"
        img_key = f"rgba_{res_size}"
        roi_key = f"rois_{res_size}"

        total_loss = 0.0
        acc_grad13 = torch.zeros((N, 13), dtype=torch.float32, device=self.dev) if need_grad else None
        acc_B_pair = torch.zeros((int(pair_i.shape[0]), 26, 26), dtype=torch.float32, device=self.dev) if need_curv else None
        acc_pos2d = torch.zeros((N,), dtype=torch.float32, device=self.dev) if need_grad else None
        acc_vis = torch.zeros((N,), dtype=torch.int32, device=self.dev) if need_grad else None

        for s in range(0, B_total, micro_size):
            sub_ids = batch_ids[s : s + micro_size]
            w_scale = float(len(sub_ids)) / float(B_total)
            cR = torch.from_numpy(scene_pack["R"][sub_ids]).to(self.dev)
            cC = torch.from_numpy(scene_pack["C"][sub_ids]).to(self.dev)
            cK = torch.from_numpy(scene_pack[K_key][sub_ids]).to(self.dev)
            rois_cpu = scene_pack[roi_key][sub_ids]
            rgba_cpu = scene_pack[img_key][sub_ids]

            ms = self._micro_step(
                params, cR, cC, cK, rois_cpu, rgba_cpu, bg=bg,
                need_grad=need_grad, need_curv=need_curv,
                pair_i=pair_i, pair_j=pair_j, partner_of=partner_of,
                rho_cross=rho_cross, weight_scale=w_scale, dual_bg=dual_bg,
            )
            total_loss += ms["loss"]
            if need_grad:
                acc_grad13 += ms["grad13"]
                acc_pos2d += ms["pos2d_grad"]
                acc_vis += ms["vis_cnt"]
            if need_curv:
                acc_B_pair += ms["B_pair"]

        return {
            "loss": total_loss,
            "grad13": acc_grad13,
            "B_pair": acc_B_pair,
            "pos2d_grad": acc_pos2d,
            "vis_cnt": acc_vis,
        }


@torch.no_grad()
def evaluate_4views_1024(
    eng1024: DualBgGpuQP2Trainer,
    params: torch.Tensor,
    scene_pack: dict[str, Any],
    bg: tuple[float, float, float],
    dev: torch.device,
) -> tuple[float, float, list[dict[str, Any]]]:
    """Evaluate 4-view 1024x1024 PSNR and SSIM composited over background `bg`."""
    full_roi = np.array([[0, 0, eng1024.tiles_x, eng1024.tiles_y]], dtype=np.int32)
    bg_t = torch.tensor(bg, dtype=torch.float32, device=dev).view(1, 1, 3)

    psnrs: list[float] = []
    ssims: list[float] = []
    per_view: list[dict[str, Any]] = []

    for idx, nm in enumerate(scene_pack["names"]):
        cR = torch.from_numpy(scene_pack["R"][idx : idx + 1]).to(dev)
        cC = torch.from_numpy(scene_pack["C"][idx : idx + 1]).to(dev)
        cK = torch.from_numpy(scene_pack["K_1024"][idx : idx + 1]).to(dev)
        pred = eng1024._micro_step(
            params, cR, cC, cK, full_roi, None, bg=bg,
            need_grad=False, need_curv=False, pair_i=None, pair_j=None, partner_of=None,
            rho_cross=0.0, weight_scale=1.0,
        )["pred"][0].clamp(0.0, 1.0)

        gt_rgba = torch.from_numpy(scene_pack["rgba_1024"][idx]).to(dev, dtype=torch.float32)
        gt_a = gt_rgba[:, :, 3:4]
        gt_comp = gt_rgba[:, :, :3] * gt_a + (1.0 - gt_a) * bg_t

        mse = float(torch.mean((pred - gt_comp) ** 2).item())
        psnr = -10.0 * math.log10(max(mse, 1e-10))

        p_bchw = pred.unsqueeze(0).permute(0, 3, 1, 2).contiguous()
        g_bchw = gt_comp.unsqueeze(0).permute(0, 3, 1, 2).contiguous()
        mu_x = sep_gauss_blur(p_bchw, eng1024.kh, eng1024.kv)
        mu_y = sep_gauss_blur(g_bchw, eng1024.kh, eng1024.kv)
        sig_x2 = sep_gauss_blur(p_bchw * p_bchw, eng1024.kh, eng1024.kv) - mu_x * mu_x
        sig_y2 = sep_gauss_blur(g_bchw * g_bchw, eng1024.kh, eng1024.kv) - mu_y * mu_y
        sig_xy = sep_gauss_blur(p_bchw * g_bchw, eng1024.kh, eng1024.kv) - mu_x * mu_y
        num = (2.0 * mu_x * mu_y + 1e-4) * (2.0 * sig_xy + 9e-4)
        den = (mu_x * mu_x + mu_y * mu_y + 1e-4) * (sig_x2 + sig_y2 + 9e-4)
        ssim = float((num / den).mean().item())

        psnrs.append(psnr)
        ssims.append(ssim)
        per_view.append({"label": nm, "psnr_db": round(psnr, 4), "ssim": round(ssim, 6)})

    return float(np.mean(psnrs)), float(np.mean(ssims)), per_view


def load_validation_scene(scene_center: np.ndarray, cam_extent: float) -> dict[str, Any]:
    """Load evaluation-only cameras/images. These are never passed to the optimizer."""
    meta = json.loads(VAL_META_PATH.read_text(encoding="utf-8"))
    by_idx = {int(fr["view_index"]): fr for fr in meta["frames"]}
    frames = [by_idx[i] for i in VAL_VIEW_INDICES]
    names, Rs, Cs, Ks, rgba = [], [], [], [], []
    for fr in frames:
        rel = Path(fr["file_path"])
        path = VAL_CAP_DIR / rel
        bgra = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
            raise FileNotFoundError(f"Expected evaluation RGBA image: {path}")
        image = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA).astype(np.float32) / 255.0
        rgba.append(_downsample_rgba_premult(image, 1024))
        Rs.append(np.asarray(fr["w2c_colmap_R"], np.float32).reshape(9))
        eye = np.asarray(fr["eye"], np.float64).reshape(3)
        Cs.append(((eye - scene_center.astype(np.float64)) / cam_extent).astype(np.float32))
        Ks.append(np.asarray([fr["fl_x"], fr["fl_y"], fr["cx"], fr["cy"]], np.float32) * (1024.0 / 1536.0))
        names.append(f"view_{int(fr['view_index']):03d}_{fr.get('label','eval')}")
    rgba_np = np.stack(rgba).astype(np.float32)
    return {
        "names": names,
        "R": np.stack(Rs).astype(np.float32),
        "C": np.stack(Cs).astype(np.float32),
        "K_1024": np.stack(Ks).astype(np.float32),
        "rgba_1024": rgba_np,
        "rois_1024": np.asarray([_compute_tight_roi_tiles(im[..., 3], 1024, 1024, pad_tiles=2) for im in rgba_np], np.int32),
    }


@torch.no_grad()
def evaluate_heldout_1024(
    eng: DualBgGpuQP2Trainer,
    params: torch.Tensor,
    scene_pack: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    """RGB/SSIM and alpha-IoU on evaluation-only views, with no gradient path."""
    full_roi = np.asarray([[0, 0, eng.tiles_x, eng.tiles_y]], dtype=np.int32)
    bg = 0.12
    psnrs, ssims, ious, per_view = [], [], [], []
    for idx, name in enumerate(scene_pack["names"]):
        pred_pack = eng._micro_step(
            params,
            torch.from_numpy(scene_pack["R"][idx:idx+1]).to(dev),
            torch.from_numpy(scene_pack["C"][idx:idx+1]).to(dev),
            torch.from_numpy(scene_pack["K_1024"][idx:idx+1]).to(dev),
            full_roi, None, bg=(0.0, 0.0, 0.0), need_grad=False, need_curv=False,
            pair_i=None, pair_j=None, partner_of=None, rho_cross=0.0, weight_scale=1.0,
        )
        pred_fg = pred_pack["pred"][0].clamp(0.0, 1.0)
        alpha = (1.0 - pred_pack["transmittance"][0]).clamp(0.0, 1.0)
        gt = torch.from_numpy(scene_pack["rgba_1024"][idx]).to(dev, dtype=torch.float32)
        gt_alpha = gt[..., 3]
        pred_comp = pred_fg + (1.0 - alpha[..., None]) * bg
        gt_comp = gt[..., :3] * gt_alpha[..., None] + (1.0 - gt_alpha[..., None]) * bg
        mse = float(torch.mean((pred_comp - gt_comp) ** 2).item())
        psnr = -10.0 * math.log10(max(mse, 1e-10))
        p = pred_comp.unsqueeze(0).permute(0, 3, 1, 2).contiguous()
        g = gt_comp.unsqueeze(0).permute(0, 3, 1, 2).contiguous()
        mux, muy = sep_gauss_blur(p, eng.kh, eng.kv), sep_gauss_blur(g, eng.kh, eng.kv)
        sx = sep_gauss_blur(p*p, eng.kh, eng.kv) - mux*mux
        sy = sep_gauss_blur(g*g, eng.kh, eng.kv) - muy*muy
        sxy = sep_gauss_blur(p*g, eng.kh, eng.kv) - mux*muy
        ssim = float((((2*mux*muy+1e-4)*(2*sxy+9e-4))/((mux*mux+muy*muy+1e-4)*(sx+sy+9e-4))).mean().item())
        pm, gm = alpha >= 0.5, gt_alpha >= 0.5
        iou = float((pm & gm).sum().item() / max(1, (pm | gm).sum().item()))
        psnrs.append(psnr); ssims.append(ssim); ious.append(iou)
        per_view.append({"name": name, "psnr_db": round(psnr, 4), "ssim": round(ssim, 6), "alpha_iou": round(iou, 6)})
    return {
        "mean_psnr_db": float(np.mean(psnrs)), "mean_ssim": float(np.mean(ssims)),
        "mean_alpha_iou": float(np.mean(ious)), "worst_view_psnr_db": float(np.min(psnrs)),
        "worst_view_alpha_iou": float(np.min(ious)), "per_view": per_view,
    }


def make_rho_sampler(state_ctx: dict[str, Any]) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build GPU trilinear sampler returning superellipse radial coordinate `rho` at normalized `xyz`."""
    rho_11xyz = state_ctx["rho_grid"]
    origin_t = state_ctx["origin"]
    span_t = torch.clamp(state_ctx["span"], min=1e-8)
    center_t = state_ctx["scene_center"]
    cam_extent_f = float(state_ctx["cam_extent_f"])

    @torch.no_grad()
    def sample_rho(xyz_norm: torch.Tensor) -> torch.Tensor:
        xyz_w = xyz_norm * cam_extent_f + center_t.unsqueeze(0)
        norm = 2.0 * ((xyz_w - origin_t.unsqueeze(0)) / span_t.unsqueeze(0)) - 1.0
        in_box = (norm.abs() <= 1.0).all(dim=-1)
        g_zyx = norm[:, (2, 1, 0)].view(1, int(xyz_w.shape[0]), 1, 1, 3)
        vals = F.grid_sample(
            rho_11xyz, g_zyx, mode="bilinear", padding_mode="border", align_corners=True
        )[0, 0, :, 0, 0]
        return torch.where(in_box, vals, torch.full_like(vals, 2.0))

    return sample_rho


@torch.no_grad()
def bounded_surface_densify(
    params: torch.Tensor,
    pos_grad_acc: torch.Tensor,
    pos_grad_cnt: torch.Tensor,
    target_max_splats: int,
    split_scale_thresh: float,
    bound_lo13: torch.Tensor,
    bound_hi13: torch.Tensor,
    sample_rho_fn: Callable[[torch.Tensor], torch.Tensor],
    min_opac: float = 0.008,
) -> torch.Tensor:
    """Grow up to `target_max_splats` splitting/cloning ONLY splats whose centers satisfy `rho <= 1.0`."""
    alive = torch.sigmoid(params[:, 9]) >= min_opac
    params = params[alive].contiguous()
    pos_grad_acc = pos_grad_acc[alive].contiguous()
    pos_grad_cnt = pos_grad_cnt[alive].contiguous()

    cur_n = int(params.shape[0])
    room = max(0, target_max_splats - cur_n)
    if room <= 0 or cur_n == 0:
        return torch.clamp(params, bound_lo13, bound_hi13).contiguous()

    rho_vals = sample_rho_fn(params[:, 0:3])
    in_mask = rho_vals <= 1.0
    n_in = int(in_mask.sum().item())
    if n_in == 0:
        return torch.clamp(params, bound_lo13, bound_hi13).contiguous()

    grown_in = adaptive_densify_and_prune(
        params[in_mask].contiguous(),
        pos_grad_acc[in_mask].contiguous(),
        pos_grad_cnt[in_mask].contiguous(),
        target_max_splats=n_in + room,
        split_scale_thresh=split_scale_thresh,
        min_opac=0.0,
    )
    parents_in = grown_in[:n_in]
    children = grown_in[n_in:]
    if len(children) > 0:
        children = torch.clamp(children, bound_lo13, bound_hi13)
        child_ok = sample_rho_fn(children[:, 0:3]) <= 1.0
        children = children[child_ok]

    out = torch.cat([params[~in_mask], parents_in, children], dim=0)
    return torch.clamp(out, bound_lo13, bound_hi13).contiguous()


def _refresh_knn_world(params: torch.Tensor, state_ctx: dict[str, Any], reg_mod: Any) -> torch.Tensor:
    xyz_world = params[:, 0:3] * float(state_ctx["cam_extent_f"]) + state_ctx["scene_center"].unsqueeze(0)
    return reg_mod.refresh_knn_graph(xyz_world, k=8)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 4-View Orthogonal GPU-QP2 Ablation Trainer")
    parser.add_argument("--mode", type=str, required=True, choices=["baseline", "connected"])
    args = parser.parse_args()
    mode = str(args.mode)

    dev = torch.device("cuda")
    GS_OUT_DIR.mkdir(parents=True, exist_ok=True)

    if mode == "baseline":
        npz_path = OUT_DIR / "init_baseline_visual_hull.npz"
        reg_mod = None
    else:
        npz_path = OUT_DIR / "init_connected_superellipse.npz"
        reg_mod = importlib.import_module("mod_4view_regularizers")

    if not npz_path.exists():
        raise FileNotFoundError(f"Missing initialization file: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as fz:
        init_npz = {k: fz[k] for k in fz.files}

    params0_np, scene_center, cam_extent = build_params_from_init_npz(init_npz)
    scene = load_4view_scene(scene_center, cam_extent, dev)
    val_scene = load_validation_scene(scene_center, cam_extent)
    params = torch.from_numpy(params0_np).to(dev)

    kernels = NativeCudaKernels()
    eng768 = DualBgGpuQP2Trainer(kernels, 768, 768)
    eng1024 = DualBgGpuQP2Trainer(kernels, 1024, 1024)
    qp_runner = GpuQP2RendererAndSolver(kernels, 1024, 1024)

    state_ctx: dict[str, Any] | None = None
    knn_idx: torch.Tensor | None = None
    sample_rho_fn: Callable[[torch.Tensor], torch.Tensor] | None = None
    last_proj_report: dict[str, Any] | None = None

    if mode == "connected":
        bbox_lo_norm = ((np.asarray(init_npz["bbox_lo"], dtype=np.float32).reshape(3) - scene_center) / cam_extent).tolist()
        bbox_hi_norm = ((np.asarray(init_npz["bbox_hi"], dtype=np.float32).reshape(3) - scene_center) / cam_extent).tolist()
        median_nn_world = float(np.asarray(init_npz["median_nn"], dtype=np.float64).item())
        median_nn_norm = median_nn_world / cam_extent
        s_lo = math.log(max(0.07 * median_nn_norm, 1e-6))
        s_hi = math.log(max(2.20 * median_nn_norm, 2e-6))

        bound_lo = torch.tensor(bbox_lo_norm + [s_lo] * 3 + [-1e30] * 3 + [-6.0] + [-4.6] * 3, dtype=torch.float32, device=dev)
        bound_hi = torch.tensor(bbox_hi_norm + [s_hi] * 3 + [+1e30] * 3 + [4.6] + [4.6] * 3, dtype=torch.float32, device=dev)
        params = torch.clamp(params, bound_lo, bound_hi).contiguous()

        state_ctx = reg_mod.build_state_ctx(
            init_npz, scene["frames_meta"], scene["alphas_4_dilated_gpu"], dev
        )
        sample_rho_fn = make_rho_sampler(state_ctx)
        params, last_proj_report = reg_mod.enforce_connectivity_and_shell_projection(
            params, state_ctx, scene["frames_meta"], scene["alphas_4_dilated_gpu"], step_idx=0
        )
        params = torch.clamp(params, bound_lo, bound_hi).contiguous()
        knn_idx = _refresh_knn_world(params, state_ctx, reg_mod)

        phases = [
            {"name": "Conn-768-P1a",    "res": 768,  "updates": 40, "mb": 2, "c": [0.0050, 0.080, 0.050, 0.50, 0.50], "rho": 1.0, "grow": 54000, "polish": False},
            {"name": "Conn-768-P1b",    "res": 768,  "updates": 80, "mb": 2, "c": [0.0035, 0.060, 0.035, 0.40, 0.40], "rho": 1.0, "grow": 0,     "polish": False},
            {"name": "Conn-1024-P2a",   "res": 1024, "updates": 240, "mb": 2, "c": [0.0022, 0.035, 0.022, 0.30, 0.30], "rho": 0.0, "grow": 0,     "polish": False},
            {"name": "Conn-1024-Polish","res": 1024, "updates": 40, "mb": 2, "c": [0.00015,0.020, 0.015, 0.25, 0.25], "rho": 0.0, "grow": 0,     "polish": True},
        ]
    else:
        bound_lo = torch.tensor([-1e30] * 3 + [-9.2] * 3 + [-1e30] * 3 + [-8.0] * 4, dtype=torch.float32, device=dev)
        bound_hi = torch.tensor([+1e30] * 3 + [-1.6] * 3 + [+1e30] * 3 + [4.6] * 4, dtype=torch.float32, device=dev)
        params = torch.clamp(params, bound_lo, bound_hi).contiguous()

        phases = [
            {"name": "Base-768-P1a",  "res": 768,  "updates": 36, "mb": 2, "c": [0.0060, 0.10, 0.060, 0.50, 0.50], "rho": 1.0, "grow": 40000, "polish": False},
            {"name": "Base-768-P1b",  "res": 768,  "updates": 36, "mb": 2, "c": [0.0060, 0.10, 0.060, 0.50, 0.50], "rho": 1.0, "grow": 48000, "polish": False},
            {"name": "Base-1024-P2",  "res": 1024, "updates": 72, "mb": 2, "c": [0.0025, 0.04, 0.025, 0.30, 0.30], "rho": 0.0, "grow": 0,     "polish": False},
        ]

    print(
        f"[Init mode={mode}] N={int(params.shape[0]):,d} | cam_extent={cam_extent:.3f} | "
        f"total_updates={sum(p['updates'] for p in phases)}",
        flush=True,
    )

    batch_ids = list(range(len(scene["names"])))
    assert len(batch_ids) == 6
    hold = 4
    group_m = 2

    torch.cuda.synchronize()
    t_train_start = time.perf_counter()

    scheduled_updates = 0
    total_attempted = 0
    total_groups = 0
    total_accepted_groups = 0
    total_rejected_groups = 0
    max_kkt_observed = 0.0
    timeline: list[dict[str, Any]] = []
    validation_history: list[dict[str, Any]] = []
    best_validation: dict[str, Any] | None = None
    best_params_cpu: np.ndarray | None = None
    best_step = 0
    previous_validation: dict[str, Any] | None = None
    plateau_checks = 0
    degradation_checks = 0
    stop_training = False
    stop_reason = "max_updates_guard"

    pair_i, pair_j, partner_of = build_morton_pairs_fast_gpu(params)
    curv_valid = False
    B_photo_cached: torch.Tensor | None = None

    for ph in phases:
        active = mode == "connected" and ph["name"] != "Conn-768-P1a"
        for engine in (eng768, eng1024):
            engine.ray_weight = float(os.environ.get("SWORD_RAY_WEIGHT", "0")) if active else 0.0
            engine.kl_weight = float(os.environ.get("SWORD_KL_WEIGHT", "0")) if active else 0.0
        print(f"[Experiment {ph['name']}] ray={eng768.ray_weight} KL={eng768.kl_weight}", flush=True)
        res_size = int(ph["res"])
        eng = eng1024 if res_size == 1024 else eng768
        cp, cs, cr, co, cl = ph["c"]
        trust_c = torch.tensor([cp] * 3 + [cs] * 3 + [cr] * 3 + [co] + [cl] * 3, dtype=torch.float32, device=dev)
        rho_cross = float(ph["rho"])

        N = int(params.shape[0])
        pos_grad_acc = torch.zeros((N,), dtype=torch.float32, device=dev)
        pos_grad_cnt = torch.zeros((N,), dtype=torch.int32, device=dev)
        lam = 1.0
        curv_valid = False
        B_photo_cached = None

        n_groups = ph["updates"] // group_m
        is_polish = bool(ph.get("polish", False))
        use_dual_bg = (mode == "connected")
        bg = (0.0, 0.0, 0.0)
        for grp_idx in range(n_groups):
            k_step0 = grp_idx * group_m

            if k_step0 % hold == 0:
                curv_valid = False
                B_photo_cached = None
                if mode == "connected":
                    knn_idx = _refresh_knn_world(params, state_ctx, reg_mod)

            x_save = params.clone()
            E_save: float | None = None
            qp_ok = True

            for sub in range(group_m):
                need_curv = not curv_valid
                res_bw = eng.batch_step(
                    params, scene, batch_ids, res_size=res_size, bg=bg,
                    need_grad=True, need_curv=need_curv,
                    pair_i=pair_i, pair_j=pair_j, partner_of=partner_of,
                    rho_cross=rho_cross, micro_size=ph["mb"], dual_bg=use_dual_bg,
                )
                if need_curv:
                    B_photo_cached = res_bw["B_pair"]
                    curv_valid = True

                grad13 = res_bw["grad13"]
                B_step = B_photo_cached.clone()

                if mode == "connected":
                    reg_out = reg_mod.compute_all_regularizers(params, state_ctx, knn_idx)
                    if sub == 0:
                        E_save = float(res_bw["loss"]) + float(reg_out["loss_total"])
                    reg_mod.inject_reg_into_qp(grad13, B_step, pair_i, pair_j, reg_out["grad13"], reg_out["H_diag13"])
                else:
                    if sub == 0:
                        E_save = float(res_bw["loss"])

                pos_grad_acc += res_bw["pos2d_grad"]
                pos_grad_cnt += res_bw["vis_cnt"]

                step13, kkt_res, _, fail_flag = qp_runner.solve_gpu_qp(
                    B_step, params, grad13, pair_i, pair_j, trust_c, bound_lo, bound_hi, lam
                )
                del B_step
                total_attempted += 1
                max_kkt_observed = max(max_kkt_observed, float(kkt_res.max().item()))
                if fail_flag != 0:
                    qp_ok = False
                    break

                params = torch.clamp(params + step13, bound_lo, bound_hi)

            if qp_ok:
                f_end = eng.batch_step(
                    params, scene, batch_ids, res_size=res_size, bg=bg,
                    need_grad=False, need_curv=False, micro_size=ph["mb"], dual_bg=use_dual_bg,
                )["loss"]
                if mode == "connected":
                    reg_end = reg_mod.compute_all_regularizers(params, state_ctx, knn_idx)
                    E_end = float(f_end) + float(reg_end["loss_total"])
                else:
                    E_end = float(f_end)
            else:
                E_end = float("inf")

            total_groups += 1
            if math.isfinite(E_end) and E_save is not None and E_end <= E_save:
                total_accepted_groups += 1
                if (k_step0 + group_m) % hold == 0:
                    lam = max(1.0, lam * 0.5)
            else:
                params = x_save
                lam = min(1e6, lam * 4.0)
                curv_valid = False
                B_photo_cached = None
                total_rejected_groups += 1

            scheduled_updates += group_m

            is_phase_end = (grp_idx == n_groups - 1)
            if mode == "connected" and not is_polish and ((scheduled_updates % 20 == 0) or (ph["name"] == "Conn-1024-P2a" and is_phase_end)):
                if is_phase_end and ph["grow"] > 0:
                    params = bounded_surface_densify(
                        params, pos_grad_acc, pos_grad_cnt,
                        target_max_splats=ph["grow"],
                        split_scale_thresh=1.30 * (float(state_ctx["median_nn_f"]) / cam_extent),
                        bound_lo13=bound_lo, bound_hi13=bound_hi,
                        sample_rho_fn=sample_rho_fn,
                    )
                if ph["name"] == "Conn-1024-P2a" and is_phase_end:
                    params, last_proj_report = reg_mod.enforce_connectivity_and_shell_projection(
                        params, state_ctx, scene["frames_meta"], scene["alphas_4_dilated_gpu"], scheduled_updates
                    )
                    alive_p2 = torch.sigmoid(params[:, 9]) >= 0.015
                    params = params[alive_p2].contiguous()
                    params, last_proj_report = reg_mod.enforce_connectivity_and_shell_projection(
                        params, state_ctx, scene["frames_meta"], scene["alphas_4_dilated_gpu"], scheduled_updates
                    )
                else:
                    params, last_proj_report = reg_mod.enforce_connectivity_and_shell_projection(
                        params, state_ctx, scene["frames_meta"], scene["alphas_4_dilated_gpu"], scheduled_updates
                    )
                params = torch.clamp(params, bound_lo, bound_hi).contiguous()
                curv_valid = False
                B_photo_cached = None
                pair_i, pair_j, partner_of = build_morton_pairs_fast_gpu(params)
                knn_idx = _refresh_knn_world(params, state_ctx, reg_mod)
                pos_grad_acc = torch.zeros((len(params),), dtype=torch.float32, device=dev)
                pos_grad_cnt = torch.zeros((len(params),), dtype=torch.int32, device=dev)
                torch.cuda.empty_cache()

            if mode == "connected" and scheduled_updates >= VAL_MIN_UPDATES and scheduled_updates % VAL_CHECK_EVERY == 0:
                val = evaluate_heldout_1024(eng1024, params, val_scene, dev)
                record = {"step": scheduled_updates, **val}
                validation_history.append(record)
                print(
                    f"[HELDOUT] step={scheduled_updates} PSNR={val['mean_psnr_db']:.4f}dB "
                    f"SSIM={val['mean_ssim']:.5f} IoU={val['mean_alpha_iou']:.5f} "
                    f"worstPSNR={val['worst_view_psnr_db']:.3f} worstIoU={val['worst_view_alpha_iou']:.4f}",
                    flush=True,
                )
                if best_validation is None:
                    save_best = True
                else:
                    not_worse = (
                        val["mean_alpha_iou"] >= best_validation["mean_alpha_iou"] - 0.003
                        and val["worst_view_alpha_iou"] >= best_validation["worst_view_alpha_iou"] - 0.005
                    )
                    save_best = not_worse and (
                        val["mean_psnr_db"] > best_validation["mean_psnr_db"]
                        or (abs(val["mean_psnr_db"] - best_validation["mean_psnr_db"]) <= 0.1
                            and (val["mean_ssim"] > best_validation["mean_ssim"]
                                 or val["mean_alpha_iou"] > best_validation["mean_alpha_iou"]))
                    )
                if save_best:
                    best_validation = val
                    best_params_cpu = params.detach().cpu().numpy().copy()
                    best_step = scheduled_updates
                    np.savez_compressed(GS_OUT_DIR / "best_validation_params.npz", params=best_params_cpu, step=np.int32(best_step))
                if previous_validation is not None:
                    dp = val["mean_psnr_db"] - previous_validation["mean_psnr_db"]
                    ds = val["mean_ssim"] - previous_validation["mean_ssim"]
                    di = val["mean_alpha_iou"] - previous_validation["mean_alpha_iou"]
                    if dp < 0.1 and ds < 0.001 and di < 0.001:
                        plateau_checks += 1
                    else:
                        plateau_checks = 0
                    if best_validation is not None and (
                        val["mean_psnr_db"] < best_validation["mean_psnr_db"] - 0.25
                        or val["mean_alpha_iou"] < best_validation["mean_alpha_iou"] - 0.003
                    ):
                        degradation_checks += 1
                    else:
                        degradation_checks = 0
                    if degradation_checks >= 2:
                        stop_training = True
                        stop_reason = "validation_degradation_two_checks"
                    elif plateau_checks >= VAL_PATIENCE:
                        stop_training = True
                        stop_reason = "validation_plateau_patience"
                previous_validation = val
                if stop_training:
                    print(f"[EARLY STOP] step={scheduled_updates} reason={stop_reason}; best_step={best_step}", flush=True)
                    break

        if stop_training:
            break

        if mode == "baseline" and ph["grow"] > 0:
            params = adaptive_densify_and_prune(
                params, pos_grad_acc, pos_grad_cnt,
                target_max_splats=ph["grow"], split_scale_thresh=0.006,
            )
            params = torch.clamp(params, bound_lo, bound_hi).contiguous()
            curv_valid = False
            B_photo_cached = None
            pair_i, pair_j, partner_of = build_morton_pairs_fast_gpu(params)
            torch.cuda.empty_cache()

        torch.cuda.synchronize()
        elapsed_so_far = time.perf_counter() - t_train_start
        psnr_blk, ssim_blk, _ = evaluate_4views_1024(eng1024, params, scene, (0.0, 0.0, 0.0), dev)
        peak_vram_now = round(torch.cuda.max_memory_allocated() / 1e6, 2)
        timeline.append({
            "phase": ph["name"],
            "res": res_size,
            "scheduled_updates": scheduled_updates,
            "n_gaussians": int(params.shape[0]),
            "accepted_groups": total_accepted_groups,
            "rejected_groups": total_rejected_groups,
            "elapsed_s": round(elapsed_so_far, 2),
            "psnr_4view_1024_black": round(psnr_blk, 3),
            "ssim_4view_1024_black": round(ssim_blk, 5),
            "peak_vram_mb": peak_vram_now,
        })
        print(
            f"[{ph['name']}] upd={scheduled_updates:3d} | t={elapsed_so_far:6.2f}s | N={int(params.shape[0]):6,d} | "
            f"acc={total_accepted_groups}/{total_groups} | 6v-1024 PSNR={psnr_blk:.3f} dB SSIM={ssim_blk:.4f} | "
            f"VRAM={peak_vram_now:.1f} MB",
            flush=True,
        )

    final_reg_breakdown: dict[str, float] | None = None
    if mode == "connected":
        if best_params_cpu is not None:
            params = torch.from_numpy(best_params_cpu).to(dev)
        params_final = torch.clamp(params, bound_lo, bound_hi).contiguous()
        knn_idx = _refresh_knn_world(params_final, state_ctx, reg_mod)
        final_reg_breakdown = reg_mod.compute_all_regularizers(params_final, state_ctx, knn_idx)["breakdown"]
    else:
        alive_final = torch.sigmoid(params[:, 9]) >= 0.015
        params_final = params[alive_final].contiguous()

    torch.cuda.synchronize()
    total_train_s = time.perf_counter() - t_train_start
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / 1e6, 2)

    psnr_blk, ssim_blk, pv_blk = evaluate_4views_1024(eng1024, params_final, scene, (0.0, 0.0, 0.0), dev)
    psnr_stu, ssim_stu, pv_stu = evaluate_4views_1024(eng1024, params_final, scene, (0.12, 0.12, 0.12), dev)

    ply_name = "baseline_4view_stage2.ply" if mode == "baseline" else "connected_4view_stage2.ply"
    ply_path = GS_OUT_DIR / ply_name
    export_world_ply(params_final, scene_center, cam_extent, ply_path)

    metrics_name = "metrics_baseline_train.json" if mode == "baseline" else "metrics_connected_train.json"
    metrics_obj: dict[str, Any] = {
        "mode": mode,
        "input_views": scene["names"],
        "ray_weight": float(os.environ.get("SWORD_RAY_WEIGHT", "0")),
        "kl_weight": float(os.environ.get("SWORD_KL_WEIGHT", "0")),
        "elapsed_s": round(total_train_s, 3),
        "peak_vram_mb": peak_vram_mb,
        "n_final_splats": int(params_final.shape[0]),
        "psnr_4view_1024": round(psnr_blk, 4),
        "ssim_4view_1024": round(ssim_blk, 6),
        "psnr_4view_1024_studio": round(psnr_stu, 4),
        "ssim_4view_1024_studio": round(ssim_stu, 6),
        "accepted_groups": total_accepted_groups,
        "rejected_groups": total_rejected_groups,
        "total_groups": total_groups,
        "total_attempted_updates": total_attempted,
        "max_kkt": max_kkt_observed,
        "ply_path": str(ply_path),
        "per_view_black_1024": pv_blk,
        "per_view_studio_1024": pv_stu,
        "timeline": timeline,
        "validation": {
            "source_meta": str(VAL_META_PATH),
            "view_indices": list(VAL_VIEW_INDICES),
            "input_images_used_for_gradients": scene["names"],
            "validation_views_used_for_gradients": False,
            "check_every_updates": VAL_CHECK_EVERY,
            "minimum_updates": VAL_MIN_UPDATES,
            "plateau_patience": VAL_PATIENCE,
            "max_updates_guard": VAL_MAX_UPDATES,
            "stop_reason": stop_reason,
            "last_step": scheduled_updates,
            "best_step": best_step,
            "best_metrics": best_validation,
            "history": validation_history,
        },
    }
    if final_reg_breakdown is not None:
        metrics_obj["final_reg_breakdown"] = final_reg_breakdown
    if last_proj_report is not None:
        metrics_obj["final_proj_report"] = last_proj_report

    (OUT_DIR / metrics_name).write_text(json.dumps(metrics_obj, indent=2), encoding="utf-8")

    print(
        f"\n[DONE mode={mode}] t={total_train_s:.2f}s | N={int(params_final.shape[0]):,d} | "
        f"Black PSNR={psnr_blk:.3f} dB SSIM={ssim_blk:.4f} | Studio(0.12) PSNR={psnr_stu:.3f} dB SSIM={ssim_stu:.4f} | "
        f"acc={total_accepted_groups}/{total_groups} | max_kkt={max_kkt_observed:.2e} | VRAM={peak_vram_mb:.1f} MB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
