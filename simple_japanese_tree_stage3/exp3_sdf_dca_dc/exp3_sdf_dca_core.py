#!/usr/bin/env python3
"""
Direction A Core Pipeline (`exp3_sdf_dca_core.py`):
  Stage 1: Multi-View RGB-Guided Solid SDF `phi_0` (192^3, slab_z=16) + 3D RGB Edge Field `E_3d`
           + Median-Huber Multi-View Consensus + Thin-Twig O_raw Protection + Soft Carving
           + Topological Cleanup & Sub-Voxel Signed EDT Redistancing
  Stage 2: GPU Red-Black Checkerboard 3D Normal-Field DCA (`F = g - h`, float64 identity < 1e-12,
           exact monotonic majorant descent) + Variational Gradient-Domain SDF Integration (`phi*`)
  Stage 3: Manifold Dual Contouring + Dust Filtering + Outward Orientation
           + Foldover-Safe Ground-Cap Snap + DCA Face Normals & Crease Field + NPZ/Audit Export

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

EXP3_DIR = Path(__file__).resolve().parent
STAGE3_DIR = Path(
    "c:/doan/colmap_sift/stage1_ryzen5_output/simple_japanese_tree_stage12/stage3_come_mt_dca"
)
SCENE_ROOT = STAGE3_DIR.parent

for _p in (EXP3_DIR, STAGE3_DIR, STAGE3_DIR / "exp1_bijective_rgb"):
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

try:
    from exp3_manifold_dc import extract_manifold_dual_contouring
except ImportError:
    extract_manifold_dual_contouring = None  # type: ignore[assignment]


DEFAULT_SPLATS_NPZ = STAGE3_DIR / "s3_01_come_splats.npz"
DEFAULT_TRAIN_META = (
    SCENE_ROOT / "refine_closeups" / "clean_colmap_scene" / "cameras_meta.json"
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
# Stage 1: Multi-View RGB-Guided Solid SDF (phi_0) & 3D RGB Edge Field (E_3d)
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_multiview_rgb_guided_solid_sdf(
    splats: dict[str, Any],
    views: dict[str, Any],
    device: torch.device,
    grid_res: int = 192,
    slab_z: int = 16,
    z_base: float = DEFAULT_Z_BASE_FALLBACK,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, dict[str, Any]]:
    """
    Build sub-voxel-accurate solid SDF `phi_0` (negative inside, positive outside, world units)
    and 3D RGB edge field `E_3d in [0, 1]` on a padded grid up to `grid_res^3`.
    """
    t0 = time.perf_counter()

    # 1. Mixed-resolution Z-buffer depth rendering across 18 training views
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
    trunc = 3.5 * voxel

    # 3. 3 passes of 5x5 RGB-guided inverse-depth bilateral filtering
    depths = depths_raw
    for _ in range(3):
        depths = exp1_bij.refine_depths_rgb_guided_gpu(
            depths,
            pred_alphas,
            views,
            device,
            sigma_rgb=0.07,
            sigma_spatial=1.45,
            max_shift_rel=0.015,
            scene_diag=scene_diag,
        )
    del depths_raw, pred_alphas
    _cleanup_cuda(device)

    n_views = int(views["n_views"])
    R_t = torch.from_numpy(views["R"]).to(device=device, dtype=torch.float32)
    t_t = torch.from_numpy(views["t"]).to(device=device, dtype=torch.float32)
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

    # 4. Per-view depth discontinuity maps & 3x3 max-pooled Sobel RGB edge maps
    disc_maps: list[torch.Tensor] = []
    sobel_max3: list[torch.Tensor] = []
    disc_thresh = max(3.5 * trunc, 0.012 * scene_diag)
    for vi in range(n_views):
        dv = depths[vi].to(device=device, dtype=torch.float32)
        d_hi = torch.where(dv > z_near, dv, torch.full_like(dv, 1e9))
        d_min3 = -F.max_pool2d(-d_hi[None, None, :, :], 3, stride=1, padding=1)[0, 0]
        disc_maps.append((dv > z_near) & (d_min3 < 1e8) & ((dv - d_min3) > disc_thresh))
        del d_hi, d_min3

        sob = views["sobel_rgb_gpu"][vi].to(device=device, dtype=torch.float32)
        sob3 = F.max_pool2d(sob[None, None, :, :], 3, stride=1, padding=1)[0, 0]
        sobel_max3.append(sob3)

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
            sob_map = sobel_max3[vi]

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

                # 3D RGB Edge Field E_3d accumulation near the surface (|d_s - z| <= 1.5 * trunc)
                near_e = sdf_v.abs() <= (1.5 * trunc)
                if torch.any(near_e):
                    ei = ai[near_e]
                    u0_e = u0[has_d][near_e]
                    v0_e = v0[has_d][near_e]
                    u1_e = u1[has_d][near_e]
                    v1_e = v1[has_d][near_e]
                    fu_e = fu[has_d][near_e]
                    fv_e = fv[has_d][near_e]
                    s_val = (
                        (1.0 - fu_e) * (1.0 - fv_e) * sob_map[v0_e, u0_e]
                        + fu_e * (1.0 - fv_e) * sob_map[v0_e, u1_e]
                        + (1.0 - fu_e) * fv_e * sob_map[v1_e, u0_e]
                        + fu_e * fv_e * sob_map[v1_e, u1_e]
                    ).clamp(0.0, 1.0)
                    wv_e = (
                        ((fx / z_hd[near_e].clamp(min=z_near)) / ref_px) ** 2
                    ).clamp(0.4, 6.0) * a_hd[near_e]
                    e3d_sum[ei] += wv_e * s_val
                    e3d_w[ei] += wv_e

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

        # Soft Multi-View Carving (eliminates pinholes while preserving canopy gaps)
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

        fused_band_voxels += int(has_w.sum().item())
        deep_fill_voxels += int(deep.sum().item())
        carved_voxels += int((carve_mask & (has_w | deep)).sum().item())

        tsdf[:, :, z0:z1] = slab.view(nx, ny, dz).cpu().numpy()
        e3d[:, :, z0:z1] = e3d_slab.view(nx, ny, dz).cpu().numpy()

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
            has_w,
            deep,
            slab,
            twig_protected,
            twig_cand,
            carve_mask,
            e3d_slab,
        )

    twig_eval.release()
    del twig_eval, depths, disc_maps, sobel_max3, xs, ys, gx, gy, gxf, gyf, R_t, t_t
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

    # Fill enclosed internal cavities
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

    # Signed Euclidean distance in world units (half-voxel interface shift for unit |grad|)
    edt_out = ndimage.distance_transform_edt(~solid).astype(np.float32) * np.float32(voxel)
    edt_in = ndimage.distance_transform_edt(solid).astype(np.float32) * np.float32(voxel)
    phi_edt = np.where(
        solid,
        -(edt_in - np.float32(0.5 * voxel)),
        edt_out - np.float32(0.5 * voxel),
    ).astype(np.float32)
    del edt_out, edt_in

    # Sub-voxel narrow-band blend preserving exact TSDF zero crossing
    abs_tsdf = np.abs(tsdf)
    agree = ((tsdf < 0.0) == solid) & (abs_tsdf < 0.85)
    w_sub = np.clip((0.85 - abs_tsdf) / 0.35, 0.0, 1.0).astype(np.float32)
    tsdf_world = (tsdf * np.float32(trunc)).astype(np.float32)
    phi_0 = np.where(agree, w_sub * tsdf_world + (1.0 - w_sub) * phi_edt, phi_edt).astype(
        np.float32
    )
    del tsdf, abs_tsdf, agree, w_sub, tsdf_world, phi_edt, solid

    # Re-enforce exact analytical ground cap half-space and outer 2-voxel border
    phi_0 = _enforce_border_and_ground_sdf_np(phi_0, origin, voxel, z_base)

    stats = {
        "stage1_s": round(float(time.perf_counter() - t0), 3),
        "grid_shape": [int(nx), int(ny), int(nz)],
        "voxel_size": round(float(voxel), 6),
        "trunc_world": round(float(trunc), 6),
        "scene_diag": round(float(scene_diag), 6),
        "origin": [round(float(x), 6) for x in origin],
        "z_base": round(float(z_base), 6),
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
    return phi_0, e3d, origin, voxel, stats


# ---------------------------------------------------------------------------
# Stage 2: GPU Red-Black 3D Normal-Field DCA + Variational SDF Integration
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
    w_i: float = 1.0,
    w_ij: float = 1.0,
    z_chunk: int = 16,
) -> tuple[float, float, float]:
    """
    Evaluate exact float64 DC decomposition F(n) = g(n) - h(n) in z-chunks (zero VRAM spike):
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

        # Data term on band voxels in [z0, z1)
        bm = band_t[:, :, z0:z1]
        if torch.any(bm):
            dn = n_t[:, :, z0:z1][bm].to(torch.float64) - n0_t[:, :, z0:z1][bm].to(torch.float64)
            data_term += 0.5 * float(w_i) * float((dn * dn).sum().item())
            del dn

        # +x edges in [z0, z1)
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

        # +y edges in [z0, z1)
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

        # +z edges starting in [z0, min(z1, nz - 1))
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

    F_val = data_term + f_edge
    G_val = data_term + g_edge
    H_val = h_edge
    return F_val, G_val, H_val


@torch.no_grad()
def run_3d_normal_dca_and_sdf_integration(
    phi_0_np: np.ndarray,
    e3d_np: np.ndarray,
    origin: np.ndarray,
    voxel: float,
    z_base: float,
    device: torch.device,
    dca_outer_iters: int = 12,
    dca_inner_sweeps: int = 8,
    sdf_pcg_iters: int = 50,
    s_base: float = 0.48,
    alpha_rgb: float = 0.65,
    lam: float = 1.6,
    alpha_data: float = 0.15,
    mu_grad: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    GPU Red-Black Checkerboard 3D Normal-Field DCA (`F = g - h`) inside narrow band
    `|phi_0| <= 4 * voxel`, followed by crease-aware Variational Gradient-Domain SDF Integration.
    """
    t_dca_0 = time.perf_counter()
    nx, ny, nz = [int(x) for x in phi_0_np.shape]
    v_f = float(voxel)

    phi0_t = torch.from_numpy(np.ascontiguousarray(phi_0_np, dtype=np.float32)).to(device)
    e3d_t = torch.from_numpy(np.ascontiguousarray(e3d_np, dtype=np.float32)).to(device)

    # Active narrow band excluding outer 1-voxel border
    band_t = phi0_t.abs() <= (4.0 * v_f)
    band_t[0, :, :] = False
    band_t[-1, :, :] = False
    band_t[:, 0, :] = False
    band_t[:, -1, :] = False
    band_t[:, :, 0] = False
    band_t[:, :, -1] = False
    n_band = int(band_t.sum().item())

    # Initial unit normals n0 via central differences of phi_0 on GPU
    gx = torch.zeros_like(phi0_t)
    gy = torch.zeros_like(phi0_t)
    gz = torch.zeros_like(phi0_t)
    inv_2v = 0.5 / max(v_f, 1e-9)
    gx[1:-1, :, :] = (phi0_t[2:, :, :] - phi0_t[:-2, :, :]) * inv_2v
    gy[:, 1:-1, :] = (phi0_t[:, 2:, :] - phi0_t[:, :-2, :]) * inv_2v
    gz[:, :, 1:-1] = (phi0_t[:, :, 2:] - phi0_t[:, :, :-2]) * inv_2v
    # One-sided differences on boundary planes
    gx[0, :, :] = (phi0_t[1, :, :] - phi0_t[0, :, :]) / max(v_f, 1e-9)
    gx[-1, :, :] = (phi0_t[-1, :, :] - phi0_t[-2, :, :]) / max(v_f, 1e-9)
    gy[:, 0, :] = (phi0_t[:, 1, :] - phi0_t[:, 0, :]) / max(v_f, 1e-9)
    gy[:, -1, :] = (phi0_t[:, -1, :] - phi0_t[:, -2, :]) / max(v_f, 1e-9)
    gz[:, :, 0] = (phi0_t[:, :, 1] - phi0_t[:, :, 0]) / max(v_f, 1e-9)
    gz[:, :, -1] = (phi0_t[:, :, -1] - phi0_t[:, :, -2]) / max(v_f, 1e-9)

    n0_t = torch.stack([gx, gy, gz], dim=-1)  # [nx, ny, nz, 3]
    del gx, gy, gz
    n0_norm = n0_t.norm(dim=-1, keepdim=True)
    fb = torch.zeros_like(n0_t)
    fb[..., 2] = 1.0
    n0_t = torch.where(n0_norm > 1e-8, n0_t / n0_norm.clamp(min=1e-8), fb)
    del n0_norm, fb

    # Active 6-neighbor edges inside band and RGB-modulated crease thresholds s_ij
    ex_mask = band_t[:-1, :, :] & band_t[1:, :, :]
    ey_mask = band_t[:, :-1, :] & band_t[:, 1:, :]
    ez_mask = band_t[:, :, :-1] & band_t[:, :, 1:]

    ex_rgb = torch.maximum(e3d_t[:-1, :, :], e3d_t[1:, :, :])
    ey_rgb = torch.maximum(e3d_t[:, :-1, :], e3d_t[:, 1:, :])
    ez_rgb = torch.maximum(e3d_t[:, :, :-1], e3d_t[:, :, 1:])
    del e3d_t

    s_x = (float(s_base) * (1.0 - float(alpha_rgb) * ex_rgb)).clamp(0.12, float(s_base))
    s_y = (float(s_base) * (1.0 - float(alpha_rgb) * ey_rgb)).clamp(0.12, float(s_base))
    s_z = (float(s_base) * (1.0 - float(alpha_rgb) * ez_rgb)).clamp(0.12, float(s_base))
    del ex_rgb, ey_rgb, ez_rgb

    inv2sx2 = 1.0 / (2.0 * s_x * s_x)
    inv2sy2 = 1.0 / (2.0 * s_y * s_y)
    inv2sz2 = 1.0 / (2.0 * s_z * s_z)

    # Interior checkerboard parity masks (on [1:-1, 1:-1, 1:-1])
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

    w_i = 1.0
    w_ij = 1.0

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

    # Preallocate majorant edge weight arrays
    a_x = torch.zeros_like(s_x)
    a_y = torch.zeros_like(s_y)
    a_z = torch.zeros_like(s_z)

    for outer_k in range(1, max(1, int(dca_outer_iters)) + 1):
        # Compute fixed MM edge weights a_{pq} = lam * (w_ij / s^2) * exp(-||n_p - n_q||^2 / (2 s^2))
        dx2 = (n_t[1:, :, :] - n_t[:-1, :, :]).square().sum(dim=-1)
        a_x.copy_(torch.where(ex_mask, (float(lam * w_ij) / (s_x * s_x)) * torch.exp(-dx2 * inv2sx2), torch.zeros_like(s_x)))
        del dx2

        dy2 = (n_t[:, 1:, :] - n_t[:, :-1, :]).square().sum(dim=-1)
        a_y.copy_(torch.where(ey_mask, (float(lam * w_ij) / (s_y * s_y)) * torch.exp(-dy2 * inv2sy2), torch.zeros_like(s_y)))
        del dy2

        dz2 = (n_t[:, :, 1:] - n_t[:, :, :-1]).square().sum(dim=-1)
        a_z.copy_(torch.where(ez_mask, (float(lam * w_ij) / (s_z * s_z)) * torch.exp(-dz2 * inv2sz2), torch.zeros_like(s_z)))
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

        # Strict float64 monotonicity guard against float32 convergence floor jitter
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

    # Verify DC identity and monotonic descent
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
    # Variational Gradient-Domain SDF Integration (phi* on GPU)
    # ------------------------------------------------------------------
    t_int_0 = time.perf_counter()

    # Final DCA edge smoothness weights c_{pq} = exp(-||n_p - n_q||^2 / (2 s_{pq}^2))
    dx2 = (n_t[1:, :, :] - n_t[:-1, :, :]).square().sum(dim=-1)
    c_x = torch.where(ex_mask, torch.exp(-dx2 * inv2sx2), torch.zeros_like(s_x))
    del dx2, inv2sx2, s_x, ex_mask

    dy2 = (n_t[:, 1:, :] - n_t[:, :-1, :]).square().sum(dim=-1)
    c_y = torch.where(ey_mask, torch.exp(-dy2 * inv2sy2), torch.zeros_like(s_y))
    del dy2, inv2sy2, s_y, ey_mask

    dz2 = (n_t[:, :, 1:] - n_t[:, :, :-1]).square().sum(dim=-1)
    c_z = torch.where(ez_mask, torch.exp(-dz2 * inv2sz2), torch.zeros_like(s_z))
    del dz2, inv2sz2, s_z, ez_mask

    # Target directional derivatives g_target_d = 0.5 * voxel * (n_dca[p, d] + n_dca[p + e_d, d])
    half_v = 0.5 * v_f
    gx_t = half_v * (n_t[:-1, :, :, 0] + n_t[1:, :, :, 0])
    gy_t = half_v * (n_t[:, :-1, :, 1] + n_t[:, 1:, :, 1])
    gz_t = half_v * (n_t[:, :, :-1, 2] + n_t[:, :, 1:, 2])

    # Precompute constant denominator & constant right-hand-side gradient divergence term on [1:-1, 1:-1, 1:-1]
    cx_m = c_x[:-1, 1:-1, 1:-1]
    cx_p = c_x[1:, 1:-1, 1:-1]
    cy_m = c_y[1:-1, :-1, 1:-1]
    cy_p = c_y[1:-1, 1:, 1:-1]
    cz_m = c_z[1:-1, 1:-1, :-1]
    cz_p = c_z[1:-1, 1:-1, 1:]

    ad_f = float(alpha_data)
    mg_f = float(mu_grad)
    inv_denom = 1.0 / (ad_f + mg_f * (cx_m + cx_p + cy_m + cy_p + cz_m + cz_p)).clamp(min=1e-8)

    # Constant part of numer_p:
    #   alpha_data * phi0_p + mu_grad * sum_d [ c_d(p-e_d) * g_d(p-e_d) - c_d(p) * g_d(p) ]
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

    # Clamp displacement from phi_0 to +/- 1.15 * voxel
    max_shift = 1.15 * v_f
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

    # Re-enforce exact analytical ground cap and outer 2-voxel border
    phi_star_np = _enforce_border_and_ground_sdf_np(phi_star_np, origin, voxel, z_base)

    t_int_s = time.perf_counter() - t_int_0
    f_drop_pct = (
        100.0 * (dc_history[0]["F"] - dc_history[-1]["F"]) / max(abs(dc_history[0]["F"]), 1e-12)
    )
    stats = {
        "stage2_dca_s": round(float(t_dca_s), 3),
        "stage2_sdf_int_s": round(float(t_int_s), 3),
        "n_band_voxels": int(n_band),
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
# Stage 3 Helpers: Ground-Cap Snap, DCA Face Normals, Crease Field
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

    # Also check vertices whose incident faces are all downward-facing (n_z < -0.6)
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

    # Final hard guard: revert any still-offending vertex completely so face_flips == 0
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
        # Ultra-safe fallback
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
                nc = n_dca_grid[xi, yi, zi]  # (F, 3)
                acc_tri += wt[:, None] * nc
                align = np.maximum(np.sum(nc * fn_geom, axis=1), 0.0)
                wb = wt * (align * align)
                acc_bilat += wb[:, None] * nc
                w_bilat += wb

    use_bilat = w_bilat > 1e-6
    n_raw = np.where(use_bilat[:, None], acc_bilat, acc_tri)
    n_out = _safe_unit_normals_np(n_raw)

    # Ensure outward hemisphere consistency with geometric normal
    neg_dot = np.sum(n_out * fn_geom, axis=1) < 0.0
    if np.any(neg_dot):
        n_out[neg_dot] = fn_geom[neg_dot]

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
    Compute interior manifold edges `(E, 2) int32` and edge-level `crease_z in [0, 1]`:
      crease_z = 1 - exp(-(1 - cos(theta_dca)) / (2 * 0.30^2))
    (which equals 0.50 at ~28.9 deg), plus hard rim crease = 1.0 around the ground cap.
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

    # Mark sharp rim edges between bottom ground cap and vertical trunk side faces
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
    """Keep per-vertex `cell_ranks` aligned if dust filtering removed vertices."""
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
def run_sdf_dca_dc(
    out_dir: Path | str,
    grid_res: int = 192,
    slab_z: int = 16,
    dca_outer_iters: int = 12,
    dca_inner_sweeps: int = 8,
    sdf_pcg_iters: int = 50,
    device_str: str = "cuda",
    splats_npz: Path | str = DEFAULT_SPLATS_NPZ,
    train_meta: Path | str = DEFAULT_TRAIN_META,
) -> dict[str, Any]:
    """
    Execute full Direction A pipeline:
      1. Multi-View RGB-Guided Solid SDF (phi_0) + 3D RGB Edge Field (E_3d)
      2. GPU Red-Black Checkerboard 3D Normal-Field DCA + Variational SDF Integration (phi*)
      3. Manifold Dual Contouring + Dust Filtering + Outward Orientation + Ground-Cap Snap
    Saves `exp3_sdf_dca_dc_mesh.npz` and `exp3_audit.json` into `out_dir` and returns
    a lightweight JSON-clean summary dict.
    """
    t_total_0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(device_str)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    # Load inputs (STRICTLY non-holdout training views)
    splats = s3_02.load_come_splats(Path(splats_npz))
    views = exp1_bij.load_train_18_rgba_views(Path(train_meta), device)
    for nm in views["names"]:
        if nm in FORBIDDEN_HOLDOUT_NAMES:
            raise RuntimeError(f"Holdout frame leaked into training views: {nm}")
    if "R_flat" not in views:
        views["R_flat"] = np.ascontiguousarray(
            views["R"].reshape(int(views["n_views"]), 9), dtype=np.float32
        )
    z_base = _load_z_base(DEFAULT_Z_BASE_NPZ, DEFAULT_Z_BASE_FALLBACK)

    # ------------------------------------------------------------------
    # Stage 1: Multi-View RGB-Guided Solid SDF & E_3d
    # ------------------------------------------------------------------
    phi_0_np, e3d_np, origin, voxel, s1_stats = build_multiview_rgb_guided_solid_sdf(
        splats=splats,
        views=views,
        device=device,
        grid_res=grid_res,
        slab_z=slab_z,
        z_base=z_base,
    )

    # Release heavy per-view GPU image/alpha tensors before Stage 2 & Stage 3
    for gpu_k in ("rgb_gpu", "sobel_rgb_gpu", "alphas_raw", "alphas_dil"):
        if gpu_k in views:
            views[gpu_k] = []
    del splats
    _cleanup_cuda(device)

    # ------------------------------------------------------------------
    # Stage 2: GPU Red-Black 3D Normal-Field DCA + SDF Integration
    # ------------------------------------------------------------------
    phi_star_np, n_dca_np, s2_stats = run_3d_normal_dca_and_sdf_integration(
        phi_0_np=phi_0_np,
        e3d_np=e3d_np,
        origin=origin,
        voxel=voxel,
        z_base=z_base,
        device=device,
        dca_outer_iters=dca_outer_iters,
        dca_inner_sweeps=dca_inner_sweeps,
        sdf_pcg_iters=sdf_pcg_iters,
    )
    del phi_0_np, e3d_np
    _cleanup_cuda(device)

    # ------------------------------------------------------------------
    # Stage 3: Manifold Dual Contouring & Mesh Finalization
    # ------------------------------------------------------------------
    t_s3_0 = time.perf_counter()
    dc_fn = extract_manifold_dual_contouring
    if dc_fn is None:
        from exp3_manifold_dc import extract_manifold_dual_contouring as dc_fn

    dc_res = dc_fn(phi_star_np, n_dca_np, origin, voxel, device=device)
    del phi_star_np
    _cleanup_cuda(device)

    verts_raw = np.ascontiguousarray(dc_res["verts"], dtype=np.float32)
    faces_raw = np.ascontiguousarray(dc_res["faces"], dtype=np.int32)
    cell_ranks_raw = (
        np.ascontiguousarray(dc_res["cell_ranks"], dtype=np.int32)
        if "cell_ranks" in dc_res and dc_res["cell_ranks"] is not None
        else np.empty((0,), dtype=np.int32)
    )

    # Extract lightweight scalar/dict stats from dc_res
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

    # Filter dust components & enforce outward orientation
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

    # Foldover-safe ground-cap vertex snapping
    verts_final, snap_stats = _snap_ground_cap_vertices_safe(
        verts_filt,
        faces_oriented,
        z_base=z_base,
        voxel=voxel,
    )
    faces_final = np.ascontiguousarray(faces_oriented, dtype=np.int32)
    cell_ranks_final = _remap_cell_ranks(verts_raw, verts_final, cell_ranks_raw)

    # Preserve exact Hermite-edge DCA face normals from Manifold DC when available,
    # falling back to hemisphere-aligned trilinear sampling from n_dca_np.
    dc_fn_raw = dc_res.get("dca_face_normals")
    face_normals_geom, _ = _compute_face_normals_np(verts_final, faces_final)
    if (
        dc_fn_raw is not None
        and isinstance(dc_fn_raw, np.ndarray)
        and dc_fn_raw.ndim == 2
        and dc_fn_raw.shape[1] == 3
        and len(dc_fn_raw) == len(faces_raw)
        and len(faces_final) > 0
    ):
        if len(faces_final) == len(faces_raw):
            dca_face_normals = _safe_unit_normals_np(dc_fn_raw)
        else:
            fc_raw = verts_raw[faces_raw].mean(axis=1).astype(np.float64)
            fc_filt = verts_filt[faces_filt].mean(axis=1).astype(np.float64)
            _, f_idx = cKDTree(fc_raw).query(fc_filt, k=1, workers=-1)
            dca_face_normals = _safe_unit_normals_np(dc_fn_raw[f_idx])
        # Align sign with outward geometric normals & set exact downward normal on flat ground cap
        neg_dot = np.sum(dca_face_normals * face_normals_geom, axis=1) < 0.0
        if np.any(neg_dot):
            dca_face_normals[neg_dot] = -dca_face_normals[neg_dot]
        fc_final = verts_final[faces_final].mean(axis=1)
        cap_faces = (face_normals_geom[:, 2] < -0.65) & (
            np.abs(fc_final[:, 2] - float(z_base)) <= 0.35 * float(voxel)
        )
        if np.any(cap_faces):
            dca_face_normals[cap_faces] = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        dca_face_normals = np.ascontiguousarray(dca_face_normals, dtype=np.float32)
    else:
        dca_face_normals = _sample_dca_face_normals(
            verts=verts_final,
            faces=faces_final,
            n_dca_grid=n_dca_np,
            origin=origin,
            voxel=voxel,
            z_base=z_base,
        )
    del verts_raw, faces_raw, verts_filt, faces_filt, faces_oriented, n_dca_np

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
    topo["signed_volume"] = round(float(signed_volume), 8)
    topo["face_flips"] = int(snap_stats["face_flips"])
    topo["positive_signed_volume"] = bool(signed_volume > 0.0)

    t_s3_s = time.perf_counter() - t_s3_0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        torch.cuda.empty_cache()
    else:
        peak_vram_mb = 0.0
    total_s = time.perf_counter() - t_total_0

    # Save mesh NPZ (preserving all required keys + downstream aliases)
    out_npz = out_path / "exp3_sdf_dca_dc_mesh.npz"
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

    # Save compact sanitized audit JSON (< 20 KB)
    out_audit = out_path / "exp3_audit.json"
    audit_payload: dict[str, Any] = _sanitize_json(
        {
            "pipeline": "exp3_sdf_dca_dc_direction_a",
            "device": str(device),
            "n_train_views": int(views["n_views"]),
            "grid_shape": s1_stats["grid_shape"],
            "voxel_size": s1_stats["voxel_size"],
            "origin": s1_stats["origin"],
            "z_base": s1_stats["z_base"],
            "peak_vram_mb": round(float(peak_vram_mb), 2),
            "timings": {
                "stage1_sdf_s": s1_stats["stage1_s"],
                "stage2_dca_s": s2_stats["stage2_dca_s"],
                "stage2_sdf_int_s": s2_stats["stage2_sdf_int_s"],
                "stage3_dc_finalize_s": round(float(t_s3_s), 3),
                "total_s": round(float(total_s), 3),
            },
            "dc_identity_error": s2_stats["dc_identity_error"],
            "dc_max_abs_error": s2_stats["dc_max_abs_error"],
            "dc_monotonic_verified": s2_stats["dc_monotonic_verified"],
            "dc_energy_drop_pct": s2_stats["dc_energy_drop_pct"],
            "dc_history": s2_stats["dc_history"],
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
        "topology": audit_payload["topology"],
        "crease_stats": audit_payload["crease_stats"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Direction A Core: Multi-View RGB-Guided Solid SDF + 3D Normal-Field DCA + Manifold DC."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=EXP3_DIR,
        help="Output directory for exp3_sdf_dca_dc_mesh.npz and exp3_audit.json",
    )
    parser.add_argument(
        "--grid-res",
        type=int,
        default=192,
        help="Maximum voxel resolution along longest axis (default: 192)",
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
        default=12,
        help="Outer DCA majorization iterations (default: 12)",
    )
    parser.add_argument(
        "--dca-inner-sweeps",
        type=int,
        default=8,
        help="Inner Red-Black sweeps per DCA iteration (default: 8)",
    )
    parser.add_argument(
        "--sdf-pcg-iters",
        type=int,
        default=50,
        help="Red-Black Gauss-Seidel sweeps for variational SDF integration (default: 50)",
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
        help="Input training cameras_meta.json (18 non-holdout views)",
    )
    args = parser.parse_args()

    res = run_sdf_dca_dc(
        out_dir=args.out_dir,
        grid_res=args.grid_res,
        slab_z=args.slab_z,
        dca_outer_iters=args.dca_outer_iters,
        dca_inner_sweeps=args.dca_inner_sweeps,
        sdf_pcg_iters=args.sdf_pcg_iters,
        device_str=args.device,
        splats_npz=args.splats_npz,
        train_meta=args.train_meta,
    )
    print(json.dumps(_sanitize_json(res), indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
