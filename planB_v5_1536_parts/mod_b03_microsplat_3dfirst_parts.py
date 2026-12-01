#!/usr/bin/env python3
"""Module B03: Micro-Splat 3D-First Object/Part Decomposition (Plan B v5 1536px).

Quantizes trained Stage 2b micro-splats (`planB_v5_1536.ply`) into a tight 256^3
occupied micro-voxel surface graph, renders 20 full-body median-depth + studio-gray
views via NVRTC, extracts class-agnostic 2D mask proposals (`fastsam-s`, `yolo11n-seg`),
runs 3D Co-Mask Graph Grouping (`mod_g03_general_3d_grouping`), transfers part IDs
back to every micro-splat, and polishes boundaries with 3D kNN CIE-Lab smoothing.
"""

from __future__ import annotations

import argparse
import heapq
import importlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label as ndimage_label
from scipy.spatial import cKDTree

# Frozen Cross-Module Contracts
WORK_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_planB_v5_1536_parts")
V3_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\stage2_v3_bregman_abpg_v5")
NVRTC_DEPTH_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_turbo_sloyd_1280")
DECOMP_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_yolo_dca_3dgs\general_3d_decomp")
YOLO_WEIGHTS_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_yolo_dca_3dgs\weights")
ZOOM_OPT_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_fullbody_zoom_opt")
S3A_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_multiscale36_dca")

for _p in (str(NVRTC_DEPTH_DIR), str(DECOMP_DIR), str(S3A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mod_g02_pluggable_yolo_backends import run_2d_proposals  # noqa: E402
from mod_g03_general_3d_grouping import (  # noqa: E402
    OBJECT_PALETTE_RGB,
    decompose_3d_instances_general,
)
from mod_nvrtc_fast_depth_rgb import render_36_views_median_depth_cuda  # noqa: E402

__all__ = [
    "WORK_DIR",
    "V3_DIR",
    "NVRTC_DEPTH_DIR",
    "DECOMP_DIR",
    "YOLO_WEIGHTS_DIR",
    "ZOOM_OPT_DIR",
    "build_micro_voxel_surface_data",
    "polish_microsplat_labels_knn",
    "run_stage3_microsplat_3dfirst",
]

SH_C0 = 0.28209479177387814

BACKEND_GROUP_PARAMS: dict[str, dict[str, float]] = {
    "fastsam-s": {"merge_tau": 0.34, "asym_weight": 0.55, "min_obj_ratio": 0.004},
    "yolo11n-seg": {"merge_tau": 0.28, "asym_weight": 0.65, "min_obj_ratio": 0.015},
    "yoloe-pf": {"merge_tau": 0.30, "asym_weight": 0.55, "min_obj_ratio": 0.004},
}


def _rgb01_to_lab_f32(rgb: np.ndarray) -> np.ndarray:
    """Convert `(N, 3)` RGB in `[0, 1]` (or `uint8`) to standard CIE-Lab `float32`."""
    arr = np.asarray(rgb)
    if arr.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if np.issubdtype(arr.dtype, np.uint8):
        rgb_f = arr.astype(np.float32) * (1.0 / 255.0)
    else:
        rgb_f = np.clip(arr.astype(np.float32), 0.0, 1.0)
    return cv2.cvtColor(rgb_f.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)


def _resolve_device(device: str) -> torch.device:
    """Resolve requested device string safely, falling back to CPU when CUDA is unavailable."""
    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device)
    return torch.device("cpu")


def _pack_pose_tensors(
    cam_poses: list[dict[str, Any]],
    H: int,
    W: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Extract w2c `(R, t)`, camera centers `C`, and intrinsics scaled to `(W, H)`."""
    R_list, t_list, C_list = [], [], []
    fx_list, fy_list, cx_list, cy_list = [], [], [], []
    for pose in cam_poses:
        if "R" in pose and "t" in pose:
            R = np.asarray(pose["R"], dtype=np.float32).reshape(3, 3)
            t = np.asarray(pose["t"], dtype=np.float32).reshape(3)
        elif "w2c" in pose:
            w2c = np.asarray(pose["w2c"], dtype=np.float32).reshape(4, 4)
            R = w2c[:3, :3]
            t = w2c[:3, 3]
        elif "c2w" in pose:
            c2w = np.asarray(pose["c2w"], dtype=np.float32).reshape(4, 4)
            R = c2w[:3, :3].T
            t = -(R @ c2w[:3, 3])
        else:
            raise KeyError("Pose dict must contain ('R', 't'), 'w2c', or 'c2w'.")

        C = np.asarray(pose["C"], dtype=np.float32).reshape(3) if "C" in pose else (-R.T @ t).astype(np.float32)
        cam = pose.get("cam", pose)
        if "K" in cam:
            K = np.asarray(cam["K"], dtype=np.float64).reshape(3, 3)
            fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        else:
            fx = float(cam["fx"])
            fy = float(cam.get("fy", fx))
            orig_w0 = float(cam.get("w", cam.get("width", pose.get("w", W))))
            orig_h0 = float(cam.get("h", cam.get("height", pose.get("h", H))))
            cx = float(cam.get("cx", 0.5 * orig_w0))
            cy = float(cam.get("cy", 0.5 * orig_h0))

        orig_w = float(cam.get("w", cam.get("width", pose.get("w", W))))
        orig_h = float(cam.get("h", cam.get("height", pose.get("h", H))))
        if orig_w > 0.0 and orig_h > 0.0 and (orig_w != float(W) or orig_h != float(H)):
            sx = float(W) / orig_w
            sy = float(H) / orig_h
            fx *= sx
            cx *= sx
            fy *= sy
            cy *= sy

        R_list.append(R)
        t_list.append(t)
        C_list.append(C)
        fx_list.append(fx)
        fy_list.append(fy)
        cx_list.append(cx)
        cy_list.append(cy)

    return {
        "R": torch.from_numpy(np.stack(R_list, axis=0)).to(device),
        "t": torch.from_numpy(np.stack(t_list, axis=0)).to(device),
        "C": torch.from_numpy(np.stack(C_list, axis=0)).to(device),
        "fx": torch.tensor(fx_list, dtype=torch.float32, device=device),
        "fy": torch.tensor(fy_list, dtype=torch.float32, device=device),
        "cx": torch.tensor(cx_list, dtype=torch.float32, device=device),
        "cy": torch.tensor(cy_list, dtype=torch.float32, device=device),
    }


def _compute_zbuffer_visibility(
    surf_xyz: np.ndarray,
    cams: dict[str, torch.Tensor],
    depths_np: np.ndarray,
    alphas_np: np.ndarray,
    z_tol: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(V, M)` Z-buffer visibility against rendered `(depths, alphas)` and view rays."""
    V, H, W = int(depths_np.shape[0]), int(depths_np.shape[1]), int(depths_np.shape[2])
    M = int(surf_xyz.shape[0])

    xyz_t = torch.from_numpy(surf_xyz).to(device=device, dtype=torch.float32)
    depths_t = torch.from_numpy(np.asarray(depths_np, dtype=np.float32)).to(device)
    alphas_t = torch.from_numpy(np.asarray(alphas_np, dtype=np.float32)).to(device)

    vis_t = torch.zeros((V, M), dtype=torch.bool, device=device)
    u_out = torch.zeros((V, M), dtype=torch.int16, device=device)
    v_out = torch.zeros((V, M), dtype=torch.int16, device=device)
    ray_sum = torch.zeros((M, 3), dtype=torch.float32, device=device)

    R, t, C = cams["R"], cams["t"], cams["C"]
    fx, fy, cx, cy = cams["fx"], cams["fy"], cams["cx"], cams["cy"]
    inf_val = 1e9

    for v in range(V):
        xc = xyz_t @ R[v].T + t[v].unsqueeze(0)
        z = xc[:, 2]
        valid_z = z > 1e-4
        safe_z = torch.where(valid_z, z, torch.ones_like(z))
        u = torch.floor(fx[v] * (xc[:, 0] / safe_z) + cx[v]).to(torch.int64)
        pv = torch.floor(fy[v] * (xc[:, 1] / safe_z) + cy[v]).to(torch.int64)
        in_b = valid_z & (u >= 0) & (u < W) & (pv >= 0) & (pv < H)

        u_cl = u.clamp(0, W - 1)
        v_cl = pv.clamp(0, H - 1)
        u_out[v] = u_cl.to(torch.int16)
        v_out[v] = v_cl.to(torch.int16)

        if not bool(in_b.any()):
            continue

        valid_idx = torch.nonzero(in_b, as_tuple=False).squeeze(1)
        flat_px = v_cl[valid_idx] * W + u_cl[valid_idx]
        z_valid = z[valid_idx]

        # Voxel self-Z-buffer + rendered median-depth map Z-buffer with 3x3 min-pooling.
        zbuf_vox = torch.full((H * W,), inf_val, dtype=torch.float32, device=device)
        zbuf_vox.scatter_reduce_(0, flat_px, z_valid, reduce="amin", include_self=True)
        d_ref = torch.where(
            (depths_t[v] > 1e-4) & (alphas_t[v] >= 0.20),
            depths_t[v],
            torch.full((H, W), inf_val, dtype=torch.float32, device=device),
        )
        z_comb = torch.minimum(zbuf_vox.view(1, 1, H, W), d_ref.view(1, 1, H, W))
        z_front_2d = -F.max_pool2d(-z_comb, kernel_size=3, stride=1, padding=1)[0, 0]

        z_front = z_front_2d[v_cl[valid_idx], u_cl[valid_idx]]
        in_fg = alphas_t[v, v_cl[valid_idx], u_cl[valid_idx]] >= 0.20
        is_vis = in_fg & (z_valid <= (z_front + float(z_tol)))
        vis_t[v, valid_idx] = is_vis

        if bool(is_vis.any()):
            vis_m = valid_idx[is_vis]
            dirs = C[v].unsqueeze(0) - xyz_t[vis_m]
            dirs = dirs / torch.linalg.norm(dirs, dim=-1, keepdim=True).clamp(min=1e-6)
            ray_sum[vis_m] += dirs

    # Fallback ray direction for any voxel unseen by all cameras: point toward nearest camera.
    ray_norm = torch.linalg.norm(ray_sum, dim=-1, keepdim=True)
    unseen = (ray_norm[:, 0] <= 1e-6)
    if bool(unseen.any()):
        u_pts = xyz_t[unseen]
        dists_c = torch.cdist(u_pts, C)
        nearest_c = C[torch.argmin(dists_c, dim=1)]
        u_dirs = nearest_c - u_pts
        ray_sum[unseen] = u_dirs / torch.linalg.norm(u_dirs, dim=-1, keepdim=True).clamp(min=1e-6)
        ray_norm = torch.linalg.norm(ray_sum, dim=-1, keepdim=True)

    ray_dir = ray_sum / ray_norm.clamp(min=1e-6)
    return (
        vis_t.detach().cpu().numpy(),
        u_out.detach().cpu().numpy(),
        v_out.detach().cpu().numpy(),
        ray_dir.detach().cpu().numpy().astype(np.float32),
    )


def _estimate_surface_normals(surf_xyz: np.ndarray, ray_dir: np.ndarray) -> np.ndarray:
    """Estimate smooth outward surface normals via local kNN PCA oriented by camera rays."""
    M = int(surf_xyz.shape[0])
    if M < 4:
        nrm = ray_dir.copy()
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True).clip(min=1e-6)
        return nrm.astype(np.float32)

    k_nbr = min(12, M)
    tree = cKDTree(surf_xyz)
    _, nn_idx = tree.query(surf_xyz, k=k_nbr, workers=-1)
    pts = surf_xyz[nn_idx]  # (M, k, 3)
    centered = pts - pts.mean(axis=1, keepdims=True)
    cov = np.einsum("mki,mkj->mij", centered, centered) / float(max(k_nbr - 1, 1))
    evals, evecs = np.linalg.eigh(cov)  # ascending eigenvalues
    n_pca = evecs[:, :, 0].astype(np.float32)

    dot = np.sum(n_pca * ray_dir, axis=-1, keepdims=True)
    n_pca = np.where(dot < 0.0, -n_pca, n_pca)

    # Blend toward camera ray on thin 1D ridges or grazing edges where PCA is ill-conditioned.
    lam0 = np.maximum(evals[:, 0], 0.0)
    lam1 = np.maximum(evals[:, 1], 1e-12)
    is_planar = (lam0 < 0.35 * lam1) & (np.abs(dot[:, 0]) > 0.15)
    w_pca = np.where(is_planar, 0.85, 0.20).astype(np.float32)[:, None]
    normals = w_pca * n_pca + (1.0 - w_pca) * ray_dir
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True).clip(min=1e-6)
    return normals.astype(np.float32)


def _build_sv_26_edges(
    surf_ijk: np.ndarray,
    sv_ids: np.ndarray,
    grid_res: int,
    n_sv: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build unique undirected 26-neighbor supervoxel edges and border voxel-pair counts."""
    G = int(grid_res)
    if surf_ijk.shape[0] == 0 or n_sv <= 1:
        return np.zeros((0, 2), dtype=np.int32), np.zeros((0,), dtype=np.int32)

    vol_sv = np.full((G, G, G), -1, dtype=np.int32)
    si, sj, sk = surf_ijk[:, 0], surf_ijk[:, 1], surf_ijk[:, 2]
    vol_sv[si, sj, sk] = sv_ids

    u_list, v_list = [], []
    half_offsets = [
        (ox, oy, oz)
        for ox in (-1, 0, 1)
        for oy in (-1, 0, 1)
        for oz in (-1, 0, 1)
        if (ox > 0) or (ox == 0 and oy > 0) or (ox == 0 and oy == 0 and oz > 0)
    ]
    for ox, oy, oz in half_offsets:
        ni, nj, nk = si + ox, sj + oy, sk + oz
        in_b = (ni >= 0) & (ni < G) & (nj >= 0) & (nj < G) & (nk >= 0) & (nk < G)
        if not np.any(in_b):
            continue
        src = sv_ids[in_b]
        dst = vol_sv[ni[in_b], nj[in_b], nk[in_b]]
        diff = (dst >= 0) & (src != dst)
        if np.any(diff):
            a, b = src[diff], dst[diff]
            u_list.append(np.minimum(a, b))
            v_list.append(np.maximum(a, b))

    if not u_list:
        return np.zeros((0, 2), dtype=np.int32), np.zeros((0,), dtype=np.int32)

    all_u = np.concatenate(u_list).astype(np.int64)
    all_v = np.concatenate(v_list).astype(np.int64)
    keys = all_u * int(n_sv) + all_v
    uniq_k, counts = np.unique(keys, return_counts=True)
    eu = (uniq_k // int(n_sv)).astype(np.int32)
    ev = (uniq_k % int(n_sv)).astype(np.int32)
    return np.stack([eu, ev], axis=-1), counts.astype(np.int32)


def _compute_sv_descriptors(
    vox_sv: np.ndarray,
    surf_xyz: np.ndarray,
    surf_lab: np.ndarray,
    surf_rgb_u8: np.ndarray,
    surf_norm: np.ndarray,
    n_sv: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate per-supervoxel size, position, Lab, uint8 RGB, and normalized normal."""
    sv_size = np.bincount(vox_sv, minlength=n_sv).astype(np.int32)
    safe_sz = sv_size.astype(np.float32).clip(min=1.0)
    sv_pos = np.stack(
        [np.bincount(vox_sv, weights=surf_xyz[:, d], minlength=n_sv) / safe_sz for d in range(3)],
        axis=-1,
    ).astype(np.float32)
    sv_lab = np.stack(
        [np.bincount(vox_sv, weights=surf_lab[:, d], minlength=n_sv) / safe_sz for d in range(3)],
        axis=-1,
    ).astype(np.float32)
    sv_rgb_f = np.stack(
        [np.bincount(vox_sv, weights=surf_rgb_u8[:, d].astype(np.float32), minlength=n_sv) / safe_sz for d in range(3)],
        axis=-1,
    )
    sv_rgb = np.clip(np.rint(sv_rgb_f), 0, 255).astype(np.uint8)
    sv_norm = np.stack(
        [np.bincount(vox_sv, weights=surf_norm[:, d], minlength=n_sv) / safe_sz for d in range(3)],
        axis=-1,
    ).astype(np.float32)
    sv_norm /= np.linalg.norm(sv_norm, axis=-1, keepdims=True).clip(min=1e-6)
    return sv_size, sv_pos, sv_lab, sv_rgb, sv_norm


def _cap_supervoxels_to_max(
    vox_sv: np.ndarray,
    surf_ijk: np.ndarray,
    surf_xyz: np.ndarray,
    surf_lab: np.ndarray,
    surf_rgb_u8: np.ndarray,
    surf_norm: np.ndarray,
    grid_res: int,
    max_sv: int,
) -> np.ndarray:
    """Merge smallest appearance-closest 26-connected supervoxels until `S <= max_sv`."""
    S = int(vox_sv.max()) + 1
    if S <= max_sv:
        return vox_sv

    sv_size, sv_pos, sv_lab, _, sv_norm = _compute_sv_descriptors(
        vox_sv, surf_xyz, surf_lab, surf_rgb_u8, surf_norm, S
    )
    edges, _ = _build_sv_26_edges(surf_ijk, vox_sv, grid_res, S)

    active = np.ones(S, dtype=bool)
    parent = np.arange(S, dtype=np.int32)
    version = np.zeros(S, dtype=np.int32)
    sz = sv_size.astype(np.int64).copy()
    pos = sv_pos.astype(np.float64).copy()
    lab = sv_lab.astype(np.float64).copy()
    nrm = sv_norm.astype(np.float64).copy()

    adj: list[set[int]] = [set() for _ in range(S)]
    for u_i, v_i in edges:
        u, v = int(u_i), int(v_i)
        adj[u].add(v)
        adj[v].add(u)

    def _pair_cost(a: int, b: int) -> float:
        d_lab2 = float(np.sum((lab[a] - lab[b]) ** 2)) / (22.0 * 22.0)
        cos_n = max(0.0, float(np.dot(nrm[a], nrm[b])))
        return (d_lab2 + 0.85 * (1.0 - cos_n) + 1e-4) * math.sqrt(float(min(sz[a], sz[b])))

    heap: list[tuple[float, int, int, int, int]] = []
    for u_i, v_i in edges:
        u, v = int(u_i), int(v_i)
        if u > v:
            u, v = v, u
        heapq.heappush(heap, (_pair_cost(u, v), u, v, 0, 0))

    n_active = S
    while n_active > max_sv and heap:
        _, u, v, vu, vv = heapq.heappop(heap)
        if not (active[u] and active[v]):
            continue
        if version[u] != vu or version[v] != vv or v not in adj[u]:
            continue
        if sz[v] > sz[u]:
            u, v = v, u
        tot = float(sz[u] + sz[v])
        pos[u] = (pos[u] * sz[u] + pos[v] * sz[v]) / tot
        lab[u] = (lab[u] * sz[u] + lab[v] * sz[v]) / tot
        nrm_u = nrm[u] * sz[u] + nrm[v] * sz[v]
        nrm[u] = nrm_u / max(float(np.linalg.norm(nrm_u)), 1e-8)
        sz[u] += sz[v]
        active[v] = False
        parent[v] = u
        version[u] += 1
        n_active -= 1

        adj[u].discard(v)
        for nb in list(adj[v]):
            adj[nb].discard(v)
            if nb != u and active[nb]:
                adj[u].add(nb)
                adj[nb].add(u)
        adj[v].clear()
        for nb in adj[u]:
            if active[nb]:
                a, b = (u, nb) if u < nb else (nb, u)
                va = int(version[u]) if a == u else int(version[nb])
                vb = int(version[nb]) if a == u else int(version[u])
                heapq.heappush(heap, (_pair_cost(a, b), a, b, va, vb))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    resolved = np.array([_find(i) for i in range(S)], dtype=np.int32)
    _, compact = np.unique(resolved[vox_sv], return_inverse=True)
    compact = compact.astype(np.int32)
    S_cur = int(compact.max()) + 1

    # Rare fallback when > max_sv disconnected 26-CC specks exist: absorb smallest islands.
    if S_cur > max_sv:
        cur_sz, cur_pos, cur_lab, _, _ = _compute_sv_descriptors(
            compact, surf_xyz, surf_lab, surf_rgb_u8, surf_norm, S_cur
        )
        order_small = np.argsort(cur_sz, kind="mergesort")
        n_drop = S_cur - max_sv
        drop_ids = set(int(x) for x in order_small[:n_drop])
        keep_ids = np.array([i for i in range(S_cur) if i not in drop_ids], dtype=np.int32)
        if keep_ids.size > 0:
            tree_k = cKDTree(cur_pos[keep_ids])
            k_cand = min(4, keep_ids.size)
            drop_arr = np.array(sorted(drop_ids), dtype=np.int32)
            _, nn = tree_k.query(cur_pos[drop_arr], k=k_cand)
            if k_cand == 1:
                nn = nn[:, None]
            remap_arr = np.arange(S_cur, dtype=np.int32)
            for row_i, sid in enumerate(drop_arr):
                cands = keep_ids[nn[row_i]]
                best_c = int(cands[int(np.argmin(np.linalg.norm(cur_lab[cands] - cur_lab[sid], axis=-1)))])
                remap_arr[int(sid)] = best_c
            _, compact = np.unique(remap_arr[compact], return_inverse=True)
            compact = compact.astype(np.int32)

    return compact


def _build_micro_supervoxels_and_graph(
    surf_ijk: np.ndarray,
    surf_xyz: np.ndarray,
    surf_norm: np.ndarray,
    surf_lab: np.ndarray,
    surf_rgb_u8: np.ndarray,
    grid_res: int,
    voxel_size: float,
    max_sv: int = 600,
    n_slic_iters: int = 5,
) -> dict[str, Any]:
    """Build strictly 26-connected micro-supervoxels (`S <= max_sv`) and adjacency graph."""
    M = int(surf_ijk.shape[0])
    G = int(grid_res)
    if M == 0:
        return {
            "num_supervoxels": 0,
            "voxel_to_sv": np.zeros((0,), dtype=np.int32),
            "sv_size": np.zeros((0,), dtype=np.int32),
            "sv_pos": np.zeros((0, 3), dtype=np.float32),
            "sv_lab": np.zeros((0, 3), dtype=np.float32),
            "sv_rgb": np.zeros((0, 3), dtype=np.uint8),
            "sv_norm": np.zeros((0, 3), dtype=np.float32),
            "edges": np.zeros((0, 2), dtype=np.int32),
            "edge_border": np.zeros((0,), dtype=np.int32),
        }

    # Select finest coarse stride whose initial occupied seed count leaves headroom below max_sv.
    target_s0 = max(1, int(0.85 * max_sv))
    stride = max(2, G // 64)
    uniq_cells = np.zeros((0,), dtype=np.int64)
    inv_cell = np.zeros((M,), dtype=np.int64)
    cg = G
    while True:
        cg = (G + stride - 1) // stride
        c_ijk = surf_ijk // stride
        c_flat = (c_ijk[:, 0].astype(np.int64) * cg + c_ijk[:, 1].astype(np.int64)) * cg + c_ijk[:, 2].astype(np.int64)
        uniq_cells, inv_cell = np.unique(c_flat, return_inverse=True)
        if uniq_cells.size <= target_s0 or stride >= G:
            break
        stride += 1

    S0 = int(uniq_cells.shape[0])
    cell_counts = np.bincount(inv_cell, minlength=S0).astype(np.float32).clip(min=1.0)
    seed_pos = np.stack(
        [np.bincount(inv_cell, weights=surf_xyz[:, d], minlength=S0) / cell_counts for d in range(3)], axis=-1
    ).astype(np.float32)
    seed_lab = np.stack(
        [np.bincount(inv_cell, weights=surf_lab[:, d], minlength=S0) / cell_counts for d in range(3)], axis=-1
    ).astype(np.float32)
    seed_norm = np.stack(
        [np.bincount(inv_cell, weights=surf_norm[:, d], minlength=S0) / cell_counts for d in range(3)], axis=-1
    ).astype(np.float32)
    seed_norm /= np.linalg.norm(seed_norm, axis=-1, keepdims=True).clip(min=1e-6)

    cell_to_seed = np.full((cg, cg, cg), -1, dtype=np.int32)
    cell_to_seed[uniq_cells // (cg * cg), (uniq_cells // cg) % cg, uniq_cells % cg] = np.arange(S0, dtype=np.int32)

    cand_seeds = np.full((M, 27), -1, dtype=np.int32)
    ci0, cj0, ck0 = c_ijk[:, 0], c_ijk[:, 1], c_ijk[:, 2]
    c_slot = 0
    for ox in (-1, 0, 1):
        ni = ci0 + ox
        ok_i = (ni >= 0) & (ni < cg)
        for oy in (-1, 0, 1):
            nj = cj0 + oy
            ok_ij = ok_i & (nj >= 0) & (nj < cg)
            for oz in (-1, 0, 1):
                nk = ck0 + oz
                ok = ok_ij & (nk >= 0) & (nk < cg)
                if np.any(ok):
                    cand_seeds[ok, c_slot] = cell_to_seed[ni[ok], nj[ok], nk[ok]]
                c_slot += 1

    R_space = float(stride) * float(voxel_size)
    inv_r2 = 1.0 / max(R_space * R_space, 1e-8)
    inv_c2 = 1.2 / (22.0 * 22.0)
    w_norm = 0.85

    vox_sv = inv_cell.astype(np.int32)
    valid_cand = cand_seeds >= 0
    safe_cand = np.where(valid_cand, cand_seeds, 0)

    for _ in range(int(n_slic_iters)):
        best_d = np.full(M, 1e9, dtype=np.float32)
        best_s = vox_sv.copy()
        for k in range(27):
            vk = valid_cand[:, k]
            if not np.any(vk):
                continue
            sk = safe_cand[vk, k]
            dp = surf_xyz[vk] - seed_pos[sk]
            dc = surf_lab[vk] - seed_lab[sk]
            dn = np.sum(surf_norm[vk] * seed_norm[sk], axis=-1).clip(0.0, 1.0)
            dist = np.sum(dp * dp, axis=-1) * inv_r2 + np.sum(dc * dc, axis=-1) * inv_c2 + w_norm * (1.0 - dn)
            better = dist < best_d[vk]
            if np.any(better):
                upd_idx = np.nonzero(vk)[0][better]
                best_d[upd_idx] = dist[better]
                best_s[upd_idx] = sk[better]
        vox_sv = best_s

        cnt = np.bincount(vox_sv, minlength=S0).astype(np.float32)
        non_empty = cnt > 0
        safe_cnt = cnt.clip(min=1.0)
        for d in range(3):
            seed_pos[non_empty, d] = (np.bincount(vox_sv, weights=surf_xyz[:, d], minlength=S0) / safe_cnt)[non_empty]
            seed_lab[non_empty, d] = (np.bincount(vox_sv, weights=surf_lab[:, d], minlength=S0) / safe_cnt)[non_empty]
            seed_norm[non_empty, d] = (np.bincount(vox_sv, weights=surf_norm[:, d], minlength=S0) / safe_cnt)[non_empty]
        seed_norm /= np.linalg.norm(seed_norm, axis=-1, keepdims=True).clip(min=1e-6)

    # Enforce strict 26-connectivity per supervoxel so labels never bridge across empty space.
    order = np.argsort(vox_sv, kind="mergesort")
    _, splits = np.unique(vox_sv[order], return_index=True)
    groups = np.split(order, splits[1:])

    new_vox_sv = np.full(M, -1, dtype=np.int32)
    next_id = 0
    struct26 = np.ones((3, 3, 3), dtype=np.int32)
    for grp in groups:
        if grp.size == 1:
            new_vox_sv[grp[0]] = next_id
            next_id += 1
            continue
        pts = surf_ijk[grp]
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        local_vol = np.zeros(tuple((hi - lo) + 1), dtype=bool)
        rel = pts - lo
        local_vol[rel[:, 0], rel[:, 1], rel[:, 2]] = True
        cc, n_cc = ndimage_label(local_vol, structure=struct26)
        if n_cc == 1:
            new_vox_sv[grp] = next_id
            next_id += 1
        else:
            lbls = cc[rel[:, 0], rel[:, 1], rel[:, 2]]
            for c in range(1, n_cc + 1):
                new_vox_sv[grp[lbls == c]] = next_id
                next_id += 1

    # Absorb tiny slivers along existing 26-neighbor edges.
    min_sv_voxels = 4 if M >= 4000 else 2
    edges_raw, _ = _build_sv_26_edges(surf_ijk, new_vox_sv, G, next_id)
    sv_counts = np.bincount(new_vox_sv, minlength=next_id)
    if np.any(sv_counts < min_sv_voxels) and edges_raw.shape[0] > 0:
        safe_c = sv_counts.astype(np.float32).clip(min=1.0)
        tmp_lab = np.stack(
            [np.bincount(new_vox_sv, weights=surf_lab[:, d], minlength=next_id) / safe_c for d in range(3)], axis=-1
        )
        adj_raw: list[list[int]] = [[] for _ in range(next_id)]
        for a_i, b_i in edges_raw:
            adj_raw[int(a_i)].append(int(b_i))
            adj_raw[int(b_i)].append(int(a_i))
        parent = np.arange(next_id, dtype=np.int32)

        def _find_p(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = int(parent[x])
            return x

        for sid in np.argsort(sv_counts):
            sid_i = int(sid)
            if sv_counts[sid_i] >= min_sv_voxels or sv_counts[sid_i] == 0:
                continue
            r_sid = _find_p(sid_i)
            best_nbr, best_dist = -1, 1e9
            for nb in adj_raw[sid_i]:
                r_nb = _find_p(nb)
                if r_nb == r_sid:
                    continue
                d_lab = float(np.linalg.norm(tmp_lab[r_sid] - tmp_lab[r_nb]))
                if d_lab < best_dist:
                    best_dist = d_lab
                    best_nbr = r_nb
            if best_nbr >= 0:
                parent[r_sid] = best_nbr
                sv_counts[best_nbr] += sv_counts[r_sid]
                sv_counts[r_sid] = 0
        resolved = np.array([_find_p(i) for i in range(next_id)], dtype=np.int32)
        new_vox_sv = resolved[new_vox_sv]

    _, final_vox_sv = np.unique(new_vox_sv, return_inverse=True)
    final_vox_sv = final_vox_sv.astype(np.int32)
    final_vox_sv = _cap_supervoxels_to_max(
        final_vox_sv, surf_ijk, surf_xyz, surf_lab, surf_rgb_u8, surf_norm, G, max_sv=int(max_sv)
    )

    S = int(final_vox_sv.max()) + 1
    edges, edge_border = _build_sv_26_edges(surf_ijk, final_vox_sv, G, S)
    sv_size, sv_pos, sv_lab, sv_rgb, sv_norm = _compute_sv_descriptors(
        final_vox_sv, surf_xyz, surf_lab, surf_rgb_u8, surf_norm, S
    )
    return {
        "num_supervoxels": S,
        "voxel_to_sv": final_vox_sv,
        "sv_size": sv_size,
        "sv_pos": sv_pos,
        "sv_lab": sv_lab,
        "sv_rgb": sv_rgb,
        "sv_norm": sv_norm,
        "edges": edges,
        "edge_border": edge_border,
    }


def build_micro_voxel_surface_data(
    xyz_world: np.ndarray,
    rgb_dc: np.ndarray,
    opacity: np.ndarray,
    cam_poses: list[dict[str, Any]],
    depths: np.ndarray,
    alphas: np.ndarray,
    rgbs: np.ndarray,
    grid_res: int = 256,
    max_sv: int = 600,
    device: str = "cpu",
) -> tuple[dict[str, Any], np.ndarray]:
    """Quantize micro-splats into an occupied 3D surface grid with Z-buffer visibility and supervoxels.

    Returns `(surface_data, splat_to_vox)` where `surface_data` matches all keys required by
    `mod_g03_general_3d_grouping.decompose_3d_instances_general` and `splat_to_vox` maps every
    input micro-splat `0..N-1` (`int32`) to its quantized occupied surface voxel `0..M_surf-1`.
    """
    t0 = time.perf_counter()
    dev = _resolve_device(device)
    G = int(grid_res)

    xyz = np.asarray(xyz_world, dtype=np.float32)
    N = int(xyz.shape[0])
    opac = np.asarray(opacity, dtype=np.float32).reshape(-1)
    rgb_arr = np.asarray(rgb_dc)
    rgb_f = (
        rgb_arr.astype(np.float32) * (1.0 / 255.0)
        if np.issubdtype(rgb_arr.dtype, np.uint8)
        else np.clip(rgb_arr.astype(np.float32), 0.0, 1.0)
    )

    if N == 0:
        empty_sv = _build_micro_supervoxels_and_graph(
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint8),
            grid_res=G,
            voxel_size=1.0,
            max_sv=max_sv,
        )
        return (
            {
                "grid_res": G,
                "cube_min": np.zeros(3, dtype=np.float32),
                "voxel_size": 1.0,
                "bbox_min": np.zeros(3, dtype=np.float32),
                "bbox_max": np.zeros(3, dtype=np.float32),
                "surf_ijk": np.zeros((0, 3), dtype=np.int32),
                "surf_xyz": np.zeros((0, 3), dtype=np.float32),
                "surf_norm": np.zeros((0, 3), dtype=np.float32),
                "surf_rgb_512": np.zeros((0, 3), dtype=np.uint8),
                "surf_lab": np.zeros((0, 3), dtype=np.float32),
                "vis": np.zeros((len(cam_poses), 0), dtype=bool),
                "u_px": np.zeros((len(cam_poses), 0), dtype=np.int16),
                "v_px": np.zeros((len(cam_poses), 0), dtype=np.int16),
                "sv": empty_sv,
            },
            np.zeros((0,), dtype=np.int32),
        )

    active_mask = opac >= 0.05
    if int(np.count_nonzero(active_mask)) >= 1000:
        active_idx = np.nonzero(active_mask)[0]
    else:
        active_idx = np.arange(N, dtype=np.int64)

    xyz_act = xyz[active_idx]
    b_min = xyz_act.min(axis=0).astype(np.float32)
    b_max = xyz_act.max(axis=0).astype(np.float32)
    span = np.maximum(b_max - b_min, 1e-5)
    cube_size = float(np.max(span)) * 1.002
    center = 0.5 * (b_min + b_max)
    cube_min = (center - 0.5 * cube_size).astype(np.float32)
    voxel_size = cube_size / float(G)
    bbox_diag = float(np.linalg.norm(span))

    ijk_act = np.clip(np.floor((xyz_act - cube_min[None, :]) / voxel_size).astype(np.int32), 0, G - 1)
    flat_key = ijk_act[:, 0].astype(np.int64) * (G * G) + ijk_act[:, 1].astype(np.int64) * G + ijk_act[:, 2].astype(np.int64)
    uniq_keys, act_to_vox = np.unique(flat_key, return_inverse=True)
    M_surf = int(uniq_keys.shape[0])

    surf_ijk = np.stack(
        [uniq_keys // (G * G), (uniq_keys // G) % G, uniq_keys % G], axis=-1
    ).astype(np.int32)

    w_act = np.maximum(opac[active_idx], 1e-4).astype(np.float32)
    w_sum = np.bincount(act_to_vox, weights=w_act, minlength=M_surf).astype(np.float32).clip(min=1e-8)
    surf_xyz = np.stack(
        [np.bincount(act_to_vox, weights=w_act * xyz_act[:, d], minlength=M_surf) / w_sum for d in range(3)],
        axis=-1,
    ).astype(np.float32)

    rgb_act = rgb_f[active_idx]
    surf_rgb_f = np.stack(
        [np.bincount(act_to_vox, weights=w_act * rgb_act[:, d], minlength=M_surf) / w_sum for d in range(3)],
        axis=-1,
    ).astype(np.float32)
    surf_rgb_f = np.clip(surf_rgb_f, 0.0, 1.0)
    surf_rgb_u8 = np.clip(np.rint(surf_rgb_f * 255.0), 0, 255).astype(np.uint8)
    surf_lab = _rgb01_to_lab_f32(surf_rgb_f)

    # Map every micro-splat 0..N-1 to an occupied surface cell (low-opacity splats via nearest cKDTree).
    splat_to_vox = np.empty(N, dtype=np.int32)
    splat_to_vox[active_idx] = act_to_vox.astype(np.int32)
    if active_idx.size < N:
        inactive_mask = np.ones(N, dtype=bool)
        inactive_mask[active_idx] = False
        tree_vox = cKDTree(surf_xyz)
        _, nn_vox = tree_vox.query(xyz[inactive_mask], k=1, workers=-1)
        splat_to_vox[inactive_mask] = nn_vox.astype(np.int32)

    depths_np = np.asarray(depths, dtype=np.float32)
    alphas_np = np.asarray(alphas, dtype=np.float32)
    _ = rgbs  # retained in signature for multi-view surface API parity
    H, W = int(depths_np.shape[1]), int(depths_np.shape[2])

    cams = _pack_pose_tensors(cam_poses, H=H, W=W, device=dev)
    z_tol = max(2.2 * float(voxel_size), 0.016 * float(bbox_diag))
    vis_np, u_px_np, v_px_np, ray_dir = _compute_zbuffer_visibility(
        surf_xyz, cams, depths_np, alphas_np, z_tol=z_tol, device=dev
    )
    surf_norm = _estimate_surface_normals(surf_xyz, ray_dir)

    sv_data = _build_micro_supervoxels_and_graph(
        surf_ijk=surf_ijk,
        surf_xyz=surf_xyz,
        surf_norm=surf_norm,
        surf_lab=surf_lab,
        surf_rgb_u8=surf_rgb_u8,
        grid_res=G,
        voxel_size=voxel_size,
        max_sv=int(max_sv),
    )

    if dev.type == "cuda":
        del cams
        torch.cuda.empty_cache()

    elapsed_s = time.perf_counter() - t0
    surface_data: dict[str, Any] = {
        "grid_res": G,
        "cube_min": cube_min,
        "voxel_size": float(voxel_size),
        "bbox_min": b_min,
        "bbox_max": b_max,
        "surf_ijk": surf_ijk,
        "surf_xyz": surf_xyz,
        "surf_norm": surf_norm,
        "surf_rgb": surf_rgb_f,
        "surf_rgb_512": surf_rgb_u8,
        "surf_lab": surf_lab,
        "vis": vis_np,
        "u_px": u_px_np,
        "v_px": v_px_np,
        "sv": sv_data,
        "stats": {
            "grid_res": G,
            "num_splats": N,
            "active_splats": int(active_idx.size),
            "surface_voxels": M_surf,
            "num_supervoxels": int(sv_data["num_supervoxels"]),
            "num_graph_edges": int(sv_data["edges"].shape[0]),
            "z_tol": round(float(z_tol), 5),
            "elapsed_s": round(float(elapsed_s), 3),
        },
    }
    return surface_data, splat_to_vox


def polish_microsplat_labels_knn(
    xyz_world: np.ndarray,
    rgb_dc: np.ndarray,
    inst_raw: np.ndarray,
    k: int = 12,
    agree_frac: float = 0.70,
) -> np.ndarray:
    """Smooth isolated boundary micro-splats using 3D kNN agreement and CIE-Lab color closeness."""
    xyz = np.asarray(xyz_world, dtype=np.float32)
    lbl = np.asarray(inst_raw, dtype=np.int32).copy()
    N = int(xyz.shape[0])
    if N <= 2 or k <= 0:
        return lbl
    max_lbl = int(lbl.max())
    if max_lbl <= 1:
        return lbl

    k_q = min(int(k) + 1, N)
    if k_q <= 1:
        return lbl

    tree = cKDTree(xyz)
    _, nn_all = tree.query(xyz, k=k_q, workers=-1)
    nbr = nn_all[:, 1:]  # (N, k_eff)
    nbr_lbl = lbl[nbr]

    is_bnd = np.any(nbr_lbl != lbl[:, None], axis=1)
    bnd_idx = np.nonzero(is_bnd)[0]
    if bnd_idx.size == 0:
        return lbl

    lab = _rgb01_to_lab_f32(rgb_dc)
    inst_lab = np.zeros((max_lbl + 1, 3), dtype=np.float32)
    for oid in range(1, max_lbl + 1):
        mask_o = lbl == oid
        if np.any(mask_o):
            inst_lab[oid] = np.median(lab[mask_o], axis=0)

    # Chunk boundary splats so pairwise (chunk, k_eff, k_eff) comparisons stay tiny in RAM.
    chunk = 32768
    lab_margin = 12.0
    updates: list[tuple[np.ndarray, np.ndarray]] = []
    for s in range(0, int(bnd_idx.size), chunk):
        g_idx = bnd_idx[s : s + chunk]
        b_lbl = nbr_lbl[g_idx]  # (B, k_eff)
        b_cur = lbl[g_idx]
        B = int(g_idx.shape[0])

        matches = (b_lbl[:, :, None] == b_lbl[:, None, :]) & (b_lbl[:, :, None] > 0)
        counts = matches.sum(axis=2)
        best_pos = np.argmax(counts, axis=1)
        maj_lbl = b_lbl[np.arange(B), best_pos]
        maj_cnt = counts[np.arange(B), best_pos]

        valid_cnt = np.maximum((b_lbl > 0).sum(axis=1), 1)
        cand_mask = (
            (maj_lbl > 0)
            & (maj_lbl != b_cur)
            & ((maj_cnt.astype(np.float32) / valid_cnt.astype(np.float32)) >= float(agree_frac))
        )
        if not np.any(cand_mask):
            continue

        c_loc = np.nonzero(cand_mask)[0]
        c_g = g_idx[c_loc]
        c_nbr_idx = nbr[c_g]
        c_nbr_lbl = b_lbl[c_loc]
        c_maj = maj_lbl[c_loc]
        c_cur = b_cur[c_loc]

        maj_mask = c_nbr_lbl == c_maj[:, None]
        maj_w = maj_mask.astype(np.float32)
        maj_lab = (lab[c_nbr_idx] * maj_w[:, :, None]).sum(axis=1) / maj_w.sum(axis=1, keepdims=True).clip(min=1.0)

        cur_mask = c_nbr_lbl == c_cur[:, None]
        cur_cnt = cur_mask.sum(axis=1)
        cur_w = cur_mask.astype(np.float32)
        cur_nbr_lab = (lab[c_nbr_idx] * cur_w[:, :, None]).sum(axis=1) / cur_w.sum(axis=1, keepdims=True).clip(min=1.0)
        cur_ref_lab = np.where((cur_cnt > 0)[:, None], cur_nbr_lab, inst_lab[c_cur])

        d_new = np.linalg.norm(lab[c_g] - maj_lab, axis=-1)
        d_cur = np.linalg.norm(lab[c_g] - cur_ref_lab, axis=-1)
        accept = d_new <= (d_cur + lab_margin)
        if np.any(accept):
            updates.append((c_g[accept], c_maj[accept]))

    for u_idx, u_lbl in updates:
        lbl[u_idx] = u_lbl
    return lbl


def _extract_fullbody_poses_from_scene(scene: dict[str, Any]) -> tuple[list[int], list[dict[str, Any]]]:
    """Select the 20 full-body view indices (`_full_`, fallback first 20) and pose dicts."""
    names = list(scene["names"])
    full_ids = [i for i, nm in enumerate(names) if "_full_" in nm]
    if not full_ids:
        full_ids = list(range(min(20, len(names))))

    if "poses" in scene:
        return full_ids, [scene["poses"][i] for i in full_ids]

    W0 = int(scene.get("W", 1536))
    H0 = int(scene.get("H", 1536))
    K_key = "K_1536" if "K_1536" in scene else "K"
    poses: list[dict[str, Any]] = []
    for i in full_ids:
        R_i = np.asarray(scene["R"][i], dtype=np.float32).reshape(3, 3)
        if "t" in scene:
            t_i = np.asarray(scene["t"][i], dtype=np.float32).reshape(3)
            C_i = (-R_i.T @ t_i).astype(np.float32)
        elif "C_world" in scene:
            C_i = np.asarray(scene["C_world"][i], dtype=np.float32).reshape(3)
            t_i = (-R_i @ C_i).astype(np.float32)
        else:
            C_i = (
                np.asarray(scene["C"][i], dtype=np.float32).reshape(3) * float(scene["cam_extent"])
                + np.asarray(scene["scene_center"], dtype=np.float32).reshape(3)
            )
            t_i = (-R_i @ C_i).astype(np.float32)

        fx, fy, cx, cy = [float(x) for x in scene[K_key][i]]
        poses.append(
            {
                "name": names[i],
                "R": R_i,
                "t": t_i,
                "C": C_i,
                "cam": {"w": W0, "h": H0, "fx": fx, "fy": fy, "cx": cx, "cy": cy},
            }
        )
    return full_ids, poses


def _load_ply_structured_local(path: Path) -> tuple[np.ndarray, list[str]]:
    """Read binary little-endian 3DGS PLY vertex table and float property list."""
    with Path(path).open("rb") as f:
        props: list[str] = []
        n_verts = 0
        while True:
            raw = f.readline()
            if not raw:
                raise EOFError(f"Unexpected EOF reading PLY header in {path}")
            ln = raw.decode("ascii", errors="replace").strip()
            if ln.startswith("element vertex "):
                n_verts = int(ln.split()[2])
            elif ln.startswith("property float "):
                props.append(ln.split()[2])
            elif ln == "end_header":
                break
        dtype = np.dtype([(p, "<f4") for p in props])
        arr = np.fromfile(f, dtype=dtype, count=n_verts).copy()
    return arr, props


def run_stage3_microsplat_3dfirst(
    scene: dict[str, Any],
    ply_path: Path,
    state_npz_path: Path,
    out_dir: Path,
    depth_res: int = 512,
    grid_res: int = 256,
    backends: tuple[str, ...] = ("fastsam-s", "yolo11n-seg"),
) -> dict[str, Any]:
    """Run Stage 3 3D-First micro-splat part decomposition and export canonical NPZ + JSON report."""
    t_total0 = time.perf_counter()
    ply_p = Path(ply_path)
    state_p = Path(state_npz_path)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    with np.load(state_p) as st:
        params_norm = np.asarray(st["params_norm"], dtype=np.float32)
        sh_rest = np.asarray(st["sh_rest"], dtype=np.float32)
        scene_center = np.asarray(st["scene_center"], dtype=np.float32).reshape(3)
        cam_extent = float(np.asarray(st["cam_extent"]).item())

    arr, props = _load_ply_structured_local(ply_p)
    N = int(len(arr))
    if N != int(params_norm.shape[0]):
        raise ValueError(f"Splat count mismatch: ply={N} vs state_npz={params_norm.shape[0]}")

    xyz_world = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32)
    opacity = 1.0 / (1.0 + np.exp(-arr["opacity"].astype(np.float32)))
    rgb_dc = np.clip(
        0.5 + SH_C0 * np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).astype(np.float32),
        0.0,
        1.0,
    )

    _, full_poses = _extract_fullbody_poses_from_scene(scene)
    dev = _resolve_device("cuda")
    if dev.type != "cuda":
        raise RuntimeError("run_stage3_microsplat_3dfirst requires CUDA for NVRTC depth rendering.")

    s3a_mod = importlib.import_module("02_stage3a_dca_surface_splats")
    t_ren0 = time.perf_counter()
    splats = s3a_mod.build_splats_dict_for_nvrtc(arr, props, dev)
    depths_t, alphas_t, rgbs_t = render_36_views_median_depth_cuda(
        splats, full_poses, H=int(depth_res), W=int(depth_res)
    )
    torch.cuda.synchronize(dev)
    depth_render_s = time.perf_counter() - t_ren0

    depths_np = depths_t.detach().cpu().numpy().astype(np.float32)
    alphas_np = alphas_t.detach().cpu().numpy().astype(np.float32)
    rgbs_np = rgbs_t.detach().cpu().numpy().astype(np.float32)
    del splats, depths_t, alphas_t, rgbs_t
    torch.cuda.empty_cache()

    studio_rgb = np.clip(rgbs_np + (1.0 - alphas_np[..., None]) * 0.72, 0.0, 1.0)
    studio_bgr_u8 = np.clip(np.rint(studio_rgb[..., ::-1] * 255.0), 0, 255).astype(np.uint8)
    studio_bgrs_w = [np.ascontiguousarray(studio_bgr_u8[v]) for v in range(len(full_poses))]
    fg_masks_w = alphas_np >= 0.25

    t_vox0 = time.perf_counter()
    surface_data, splat_to_vox = build_micro_voxel_surface_data(
        xyz_world=xyz_world,
        rgb_dc=rgb_dc,
        opacity=opacity,
        cam_poses=full_poses,
        depths=depths_np,
        alphas=alphas_np,
        rgbs=rgbs_np,
        grid_res=int(grid_res),
        max_sv=600,
        device="cuda",
    )
    micro_voxel_graph_s = time.perf_counter() - t_vox0

    inst_by_backend: dict[str, np.ndarray] = {}
    meta_by_backend: dict[str, list[dict[str, Any]]] = {}
    backend_reports: dict[str, dict[str, Any]] = {}
    timings_2d: dict[str, float] = {}
    timings_3d: dict[str, float] = {}
    micro_polish_s = 0.0

    for b_key in backends:
        gp = BACKEND_GROUP_PARAMS.get(b_key, {"merge_tau": 0.30, "asym_weight": 0.55, "min_obj_ratio": 0.004})

        t_2d0 = time.perf_counter()
        prop_data = run_2d_proposals(
            backend=b_key,
            studio_bgrs_w=studio_bgrs_w,
            fg_masks_w=fg_masks_w,
            weights_dir=YOLO_WEIGHTS_DIR,
            device="cuda",
        )
        timings_2d[b_key] = time.perf_counter() - t_2d0

        t_3d0 = time.perf_counter()
        grp_data = decompose_3d_instances_general(
            surface_data=surface_data,
            proposals_data=prop_data,
            merge_tau=gp["merge_tau"],
            asym_weight=gp["asym_weight"],
            min_obj_ratio=gp["min_obj_ratio"],
            device="cuda",
        )
        timings_3d[b_key] = time.perf_counter() - t_3d0

        t_pol0 = time.perf_counter()
        inst_raw = grp_data["vox_inst"][splat_to_vox].astype(np.int32)
        inst_pol = polish_microsplat_labels_knn(xyz_world, rgb_dc, inst_raw, k=12, agree_frac=0.70)
        micro_polish_s += time.perf_counter() - t_pol0

        splat_counts: dict[str, int] = {}
        enriched_meta: list[dict[str, Any]] = []
        for om in grp_data["object_meta"]:
            oid = int(om["object_id"])
            scnt = int(np.count_nonzero(inst_pol == oid))
            splat_counts[str(oid)] = scnt
            om_copy = dict(om)
            om_copy["splat_count"] = scnt
            om_copy["splat_pct"] = round(100.0 * float(scnt) / float(max(N, 1)), 2)
            enriched_meta.append(om_copy)

        inst_by_backend[b_key] = inst_pol
        meta_by_backend[b_key] = enriched_meta
        backend_reports[b_key] = {
            "backend": b_key,
            "num_objects": int(grp_data["num_objects"]),
            "object_meta": enriched_meta,
            "splat_counts_per_part": splat_counts,
            "model_stats": prop_data["model_stats"],
            "grouping_stats": grp_data["stats"],
        }

    default_inst = np.ones((N,), dtype=np.int32)
    inst_fastsam = inst_by_backend.get("fastsam-s", default_inst)
    inst_yolo11n = inst_by_backend.get("yolo11n-seg", default_inst)
    meta_fastsam = meta_by_backend.get("fastsam-s", [])
    meta_yolo11n = meta_by_backend.get("yolo11n-seg", [])

    palette_rgb = np.asarray(OBJECT_PALETTE_RGB, dtype=np.uint8)
    npz_path = out_p / "planB_v5_1536_parts.npz"
    np.savez_compressed(
        npz_path,
        params_norm=params_norm,
        sh_rest=sh_rest,
        scene_center=scene_center,
        cam_extent=np.float32(cam_extent),
        instance_id_fastsam=inst_fastsam,
        instance_id_yolo11n=inst_yolo11n,
        part_meta_fastsam_json=np.array(json.dumps(meta_fastsam, ensure_ascii=False)),
        part_meta_yolo11n_json=np.array(json.dumps(meta_yolo11n, ensure_ascii=False)),
        palette_rgb=palette_rgb,
    )

    total_s = time.perf_counter() - t_total0
    report_path = out_p / "stage3_parts_report.json"
    report: dict[str, Any] = {
        "num_splats": N,
        "num_views_used": len(full_poses),
        "depth_res": int(depth_res),
        "grid_res": int(grid_res),
        "surface_voxels": int(surface_data["surf_xyz"].shape[0]),
        "num_supervoxels": int(surface_data["sv"]["num_supervoxels"]),
        "timings": {
            "depth_render_s": round(float(depth_render_s), 3),
            "micro_voxel_graph_s": round(float(micro_voxel_graph_s), 3),
            "fastsam_2d_s": round(float(timings_2d.get("fastsam-s", 0.0)), 3),
            "fastsam_3d_s": round(float(timings_3d.get("fastsam-s", 0.0)), 3),
            "yolo11n_2d_s": round(float(timings_2d.get("yolo11n-seg", 0.0)), 3),
            "yolo11n_3d_s": round(float(timings_3d.get("yolo11n-seg", 0.0)), 3),
            "micro_polish_s": round(float(micro_polish_s), 3),
            "total_s": round(float(total_s), 3),
        },
        "backends": backend_reports,
        "outputs": {
            "parts_npz": str(npz_path),
            "report_json": str(report_path),
        },
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _make_synthetic_sphere_box_scene() -> dict[str, Any]:
    """Generate 2,000 synthetic 3D surface points (sphere + box) and 4 pinhole views on CPU."""
    rng = np.random.default_rng(42)

    # 1,000 points on sphere surface centered at (-0.65, 0, 0), r=0.35
    u = rng.normal(size=(1000, 3)).astype(np.float32)
    u /= np.linalg.norm(u, axis=-1, keepdims=True).clip(min=1e-8)
    pts_sphere = u * 0.35 + np.array([-0.65, 0.0, 0.0], dtype=np.float32)
    rgb_sphere = np.clip(np.array([0.15, 0.65, 0.95], dtype=np.float32) + rng.normal(0.0, 0.015, (1000, 3)), 0.0, 1.0)

    # 1,000 points on 6 box faces centered at (+0.65, 0, 0), half-extent=0.30
    pts_box = rng.uniform(-0.30, 0.30, size=(1000, 3)).astype(np.float32)
    face_axis = np.arange(1000) % 3
    face_sign = np.where((np.arange(1000) // 3) % 2 == 0, 0.30, -0.30).astype(np.float32)
    pts_box[np.arange(1000), face_axis] = face_sign
    pts_box += np.array([0.65, 0.0, 0.0], dtype=np.float32)
    rgb_box = np.clip(np.array([0.95, 0.55, 0.10], dtype=np.float32) + rng.normal(0.0, 0.015, (1000, 3)), 0.0, 1.0)

    xyz_world = np.vstack([pts_sphere, pts_box]).astype(np.float32)
    rgb_dc = np.vstack([rgb_sphere, rgb_box]).astype(np.float32)
    opacity = np.full((2000,), 0.95, dtype=np.float32)
    # Mark 20 points per cluster as low-opacity to exercise cKDTree nearest-voxel assignment.
    opacity[:20] = 0.01
    opacity[1000:1020] = 0.01
    gt_cluster = np.concatenate([np.ones(1000, dtype=np.int32), np.full(1000, 2, dtype=np.int32)])

    H = W = 128
    fx = fy = 128.0
    cx = cy = 64.0
    cam_poses: list[dict[str, Any]] = []
    depths = np.zeros((4, H, W), dtype=np.float32)
    alphas = np.zeros((4, H, W), dtype=np.float32)
    rgbs = np.zeros((4, H, W, 3), dtype=np.float32)
    per_view_proposals: list[dict[str, Any]] = []

    az_list = (25.0, 115.0, 205.0, 295.0)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    offsets_2d = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if dy * dy + dx * dx <= 5]

    for v, az_deg in enumerate(az_list):
        az = math.radians(az_deg)
        el = math.radians(15.0)
        C = np.array(
            [2.6 * math.cos(el) * math.cos(az), 2.6 * math.cos(el) * math.sin(az), 2.6 * math.sin(el)],
            dtype=np.float32,
        )
        fwd = -C / np.linalg.norm(C)
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd], axis=0).astype(np.float32)
        t = (-R @ C).astype(np.float32)
        cam_poses.append(
            {"name": f"syn_{v:02d}", "R": R, "t": t, "C": C, "cam": {"w": W, "h": H, "fx": fx, "fy": fy, "cx": cx, "cy": cy}}
        )

        xc = xyz_world @ R.T + t[None, :]
        z = xc[:, 2]
        ui = np.floor(fx * (xc[:, 0] / z) + cx).astype(np.int32)
        vi = np.floor(fy * (xc[:, 1] / z) + cy).astype(np.int32)

        z_sph = np.full((H, W), np.inf, dtype=np.float32)
        z_box = np.full((H, W), np.inf, dtype=np.float32)
        c_sph = np.zeros((H, W, 3), dtype=np.float32)
        c_box = np.zeros((H, W, 3), dtype=np.float32)

        for dy, dx in offsets_2d:
            px = ui + dx
            py = vi + dy
            ok = (z > 0.1) & (px >= 0) & (px < W) & (py >= 0) & (py < H)
            ok_s = ok & (gt_cluster == 1)
            if np.any(ok_s):
                idx_s = np.nonzero(ok_s)[0]
                for idx_pt in idx_s:
                    yy, xx, zz = int(py[idx_pt]), int(px[idx_pt]), float(z[idx_pt])
                    if zz < z_sph[yy, xx]:
                        z_sph[yy, xx] = zz
                        c_sph[yy, xx] = rgb_dc[idx_pt]
            ok_b = ok & (gt_cluster == 2)
            if np.any(ok_b):
                idx_b = np.nonzero(ok_b)[0]
                for idx_pt in idx_b:
                    yy, xx, zz = int(py[idx_pt]), int(px[idx_pt]), float(z[idx_pt])
                    if zz < z_box[yy, xx]:
                        z_box[yy, xx] = zz
                        c_box[yy, xx] = rgb_dc[idx_pt]

        z_min = np.minimum(z_sph, z_box)
        fg = np.isfinite(z_min)
        depths[v] = np.where(fg, z_min, 0.0)
        alphas[v] = fg.astype(np.float32)
        sph_front = np.isfinite(z_sph) & (z_sph <= z_box + 1e-4)
        box_front = np.isfinite(z_box) & (z_box < z_sph - 1e-4)
        rgbs[v, sph_front] = c_sph[sph_front]
        rgbs[v, box_front] = c_box[box_front]

        masks_list = [m for m in (sph_front, box_front) if int(m.sum()) >= 20]
        if masks_list:
            masks_arr = np.stack(masks_list, axis=0).astype(bool)
            scores_arr = np.full((len(masks_list),), 0.95, dtype=np.float32)
            areas_arr = np.array([int(m.sum()) for m in masks_list], dtype=np.int32)
            names_list = ["segment"] * len(masks_list)
        else:
            masks_arr = np.zeros((0, H, W), dtype=bool)
            scores_arr = np.zeros((0,), dtype=np.float32)
            areas_arr = np.zeros((0,), dtype=np.int32)
            names_list = []
        per_view_proposals.append(
            {"masks": masks_arr, "scores": scores_arr, "areas": areas_arr, "raw_names": names_list}
        )

    proposals_data = {
        "backend": "fastsam-s",
        "display_label": "Mock FastSAM-s",
        "mode": "class_agnostic",
        "per_view_proposals": per_view_proposals,
        "model_stats": {"backend": "fastsam-s", "infer_sec": 0.0},
    }
    return {
        "xyz_world": xyz_world,
        "rgb_dc": rgb_dc,
        "opacity": opacity,
        "gt_cluster": gt_cluster,
        "cam_poses": cam_poses,
        "depths": depths,
        "alphas": alphas,
        "rgbs": rgbs,
        "proposals_data": proposals_data,
    }


def _run_dry_run_test() -> dict[str, Any]:
    """Verify CPU surface quantization, 3D grouping (`num_objects == 2`), kNN polish, and IO schema."""
    t0 = time.perf_counter()
    syn = _make_synthetic_sphere_box_scene()

    surface_data, splat_to_vox = build_micro_voxel_surface_data(
        xyz_world=syn["xyz_world"],
        rgb_dc=syn["rgb_dc"],
        opacity=syn["opacity"],
        cam_poses=syn["cam_poses"],
        depths=syn["depths"],
        alphas=syn["alphas"],
        rgbs=syn["rgbs"],
        grid_res=48,
        max_sv=600,
        device="cpu",
    )

    required_surf_keys = {"grid_res", "voxel_size", "surf_ijk", "surf_xyz", "surf_norm", "surf_lab", "vis", "u_px", "v_px", "sv"}
    required_sv_keys = {"num_supervoxels", "voxel_to_sv", "sv_size", "sv_pos", "sv_lab", "sv_norm", "edges", "edge_border"}
    assert required_surf_keys.issubset(surface_data.keys()), f"Missing surface keys: {required_surf_keys - set(surface_data.keys())}"
    assert required_sv_keys.issubset(surface_data["sv"].keys()), f"Missing sv keys: {required_sv_keys - set(surface_data['sv'].keys())}"
    assert 0 < int(surface_data["sv"]["num_supervoxels"]) <= 600
    assert splat_to_vox.shape == (2000,) and splat_to_vox.dtype == np.int32
    assert int(splat_to_vox.min()) >= 0 and int(splat_to_vox.max()) < int(surface_data["surf_xyz"].shape[0])

    grp_data = decompose_3d_instances_general(
        surface_data=surface_data,
        proposals_data=syn["proposals_data"],
        merge_tau=0.34,
        asym_weight=0.55,
        min_obj_ratio=0.004,
        device="cpu",
    )
    assert int(grp_data["num_objects"]) == 2, f"Expected num_objects==2, got {grp_data['num_objects']}"

    inst_raw = grp_data["vox_inst"][splat_to_vox].astype(np.int32)
    # Inject 6 isolated wrong labels to verify polish_microsplat_labels_knn restores them.
    noisy = inst_raw.copy()
    flip_idx = np.array([50, 150, 250, 1050, 1150, 1250], dtype=np.int64)
    noisy[flip_idx] = 3 - noisy[flip_idx]
    polished = polish_microsplat_labels_knn(syn["xyz_world"], syn["rgb_dc"], noisy, k=12, agree_frac=0.70)
    assert np.array_equal(polished[flip_idx], inst_raw[flip_idx]), "kNN polish did not restore flipped isolated points"
    assert set(np.unique(polished).tolist()) == {1, 2}

    # Verify canonical NPZ + JSON schema serialization in a temporary directory and auto-clean.
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        npz_p = tmp / "planB_v5_1536_parts.npz"
        np.savez_compressed(
            npz_p,
            params_norm=np.zeros((2000, 13), dtype=np.float32),
            sh_rest=np.zeros((2000, 8, 3), dtype=np.float32),
            scene_center=np.zeros((3,), dtype=np.float32),
            cam_extent=np.float32(1.0),
            instance_id_fastsam=polished,
            instance_id_yolo11n=polished,
            part_meta_fastsam_json=np.array(json.dumps(grp_data["object_meta"])),
            part_meta_yolo11n_json=np.array(json.dumps(grp_data["object_meta"])),
            palette_rgb=np.asarray(OBJECT_PALETTE_RGB, dtype=np.uint8),
        )
        with np.load(npz_p) as loaded:
            expected_npz = {
                "params_norm",
                "sh_rest",
                "scene_center",
                "cam_extent",
                "instance_id_fastsam",
                "instance_id_yolo11n",
                "part_meta_fastsam_json",
                "part_meta_yolo11n_json",
                "palette_rgb",
            }
            assert expected_npz.issubset(loaded.files)

    elapsed_s = time.perf_counter() - t0
    return {
        "status": "PASS",
        "num_splats": 2000,
        "surface_voxels": int(surface_data["surf_xyz"].shape[0]),
        "num_supervoxels": int(surface_data["sv"]["num_supervoxels"]),
        "num_objects": int(grp_data["num_objects"]),
        "splat_counts_per_part": {
            "1": int(np.count_nonzero(polished == 1)),
            "2": int(np.count_nonzero(polished == 2)),
        },
        "elapsed_s": round(float(elapsed_s), 4),
    }


def main() -> None:
    """CLI entrypoint for `mod_b03_microsplat_3dfirst_parts.py`."""
    parser = argparse.ArgumentParser(description="Module B03: Micro-Splat 3D-First Part Decomposition")
    parser.add_argument("--dry-run-test", action="store_true", help="Run CPU synthetic 2-cluster verification")
    args = parser.parse_args()

    if args.dry_run_test:
        res = _run_dry_run_test()
        print(json.dumps(res, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
