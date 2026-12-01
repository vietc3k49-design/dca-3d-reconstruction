#!/usr/bin/env python3
"""
Stage 5 Module 2: Crease-Snapped Modular Split, Support-Plane Bottom-Cap Closing,
Planar-Aware QEM Decimation, and Crease-Preserving Triangle-to-Quad Remeshing.

All geometry operates in raw COLMAP world space with zero scene-specific semantic
hardcoding; every spatial threshold scales proportionally to voxel_size, h_cut,
r_conn, and D_xz.
"""

from __future__ import annotations

import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import json
import math
import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyfqmr
import torch
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import triangulate as shapely_triangulate
from skimage.measure import marching_cubes

DEFAULT_STAGE5_DIR = Path(
    r"C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage5_mesh_export"
)
DEFAULT_STAGE4_DIR = Path(
    r"C:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage4_object_sep"
)

TIER_NAME_TO_INT = {
    "support": 0,
    "grounded": 1,
    "elevated": 2,
}


def _scalar(arr: Any) -> float:
    return float(np.asarray(arr, dtype=np.float64).reshape(-1)[0])


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x.astype(np.float64, copy=False), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def normalize_rows(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    safe = np.where(norms > eps, norms, 1.0)
    out = v / safe
    out = np.where(norms > eps, out, 0.0)
    return out


def compute_signed_height_world(
    pts_world: np.ndarray,
    R_align: np.ndarray,
    support_plane_normal_yup: np.ndarray,
    support_plane_d_yup: float,
) -> np.ndarray:
    """p_yup = p_world @ R_align.T; h = p_yup @ n_sup_yup + d_sup_yup."""
    pts_f64 = np.asarray(pts_world, dtype=np.float64)
    R_f64 = np.asarray(R_align, dtype=np.float64)
    n_yup = np.asarray(support_plane_normal_yup, dtype=np.float64).reshape(3)
    p_yup = pts_f64 @ R_f64.T
    return p_yup @ n_yup + float(support_plane_d_yup)


def support_normal_world(
    R_align: np.ndarray,
    support_plane_normal_yup: np.ndarray,
) -> np.ndarray:
    """n_sup_world = R_align.T @ support_plane_normal_yup (normalized)."""
    n_w = np.asarray(R_align, dtype=np.float64).T @ np.asarray(
        support_plane_normal_yup, dtype=np.float64
    ).reshape(3)
    norm = float(np.linalg.norm(n_w))
    if norm > 1e-12:
        n_w = n_w / norm
    return n_w


def build_support_plane_basis(n_sup_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return right-handed orthonormal (t1, t2) spanning the support plane."""
    n = np.asarray(n_sup_world, dtype=np.float64).reshape(3)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(ref, n))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    t1 = np.cross(ref, n)
    t1 /= max(float(np.linalg.norm(t1)), 1e-12)
    t2 = np.cross(n, t1)
    t2 /= max(float(np.linalg.norm(t2)), 1e-12)
    return t1, t2


def compute_face_geometry(
    verts_world: np.ndarray,
    faces: np.ndarray,
    fallback_normals: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute face centroids (F,3), unit normals (F,3), and areas (F,)."""
    v0 = verts_world[faces[:, 0]].astype(np.float64, copy=False)
    v1 = verts_world[faces[:, 1]].astype(np.float64, copy=False)
    v2 = verts_world[faces[:, 2]].astype(np.float64, copy=False)
    centroids = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norms
    fn = np.zeros_like(cross, dtype=np.float64)
    valid = norms > 1e-14
    fn[valid] = cross[valid] / norms[valid, None]
    if fallback_normals is not None and not np.all(valid):
        fb = normalize_rows(np.asarray(fallback_normals, dtype=np.float64))
        fn[~valid] = fb[~valid]
    return centroids, fn, areas


# ---------------------------------------------------------------------------
# 1. Crease-Snapped Per-Object Face ID Transfer
# ---------------------------------------------------------------------------
def _aggregate_knn_votes(
    nbr_ids: np.ndarray,
    nbr_weights: np.ndarray,
    favor_zero_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Vectorized k-NN weighted majority vote per face without allocating (F, K).
    nbr_ids: (F, k) int32
    nbr_weights: (F, k) float64
    """
    F, k = nbr_ids.shape
    if F == 0:
        return np.zeros((0,), dtype=np.int32)

    # Sum weights across duplicate object_ids within each row's k neighbors
    match = nbr_ids[:, :, None] == nbr_ids[:, None, :]  # (F, k, k)
    slot_scores = np.sum(
        np.where(match, nbr_weights[:, None, :], 0.0), axis=2
    )  # (F, k)

    # Zero out duplicate slots beyond first occurrence so argmax is deterministic
    first_occ = np.ones((F, k), dtype=bool)
    for j in range(1, k):
        first_occ[:, j] = ~np.any(nbr_ids[:, :j] == nbr_ids[:, j : j + 1], axis=1)
    slot_scores = np.where(first_occ, slot_scores, -1.0)

    best_slot = np.argmax(slot_scores, axis=1)
    best_oid = nbr_ids[np.arange(F), best_slot].astype(np.int32)
    best_score = slot_scores[np.arange(F), best_slot]

    # Fallback to nearest neighbor if all Gaussian weights underflowed to 0
    zero_vote = best_score <= 0.0
    if np.any(zero_vote):
        best_oid[zero_vote] = nbr_ids[zero_vote, 0]

    if favor_zero_mask is not None and np.any(favor_zero_mask):
        # Strongly favor object_id == 0 on low horizontal faces (< 0.45 * h_cut)
        fz = favor_zero_mask
        row_total = np.sum(nbr_weights[fz], axis=1)
        has_zero = nbr_ids[fz] == 0
        zero_score = np.sum(np.where(has_zero, nbr_weights[fz], 0.0), axis=1)
        # Prior boost 2.5x total neighbor weight (or tiny floor if far away)
        boosted_zero = zero_score + 2.5 * np.maximum(row_total, 1e-6)
        non_zero_scores = np.where(nbr_ids[fz] != 0, slot_scores[fz], -1.0)
        max_non_zero = np.max(non_zero_scores, axis=1)
        pick_zero = boosted_zero >= max_non_zero
        fz_idx = np.flatnonzero(fz)
        best_oid[fz_idx[pick_zero]] = 0

    return best_oid


def transfer_face_object_ids(
    verts_world: np.ndarray,
    faces: np.ndarray,
    face_normals_dca: np.ndarray,
    interior_edge_faces: np.ndarray,
    edge_z_crease: np.ndarray,
    voxel_size: float,
    splat_xyz: np.ndarray,
    splat_opacity_logit: np.ndarray,
    splat_object_ids: np.ndarray,
    R_align: np.ndarray,
    support_plane_normal_yup: np.ndarray,
    support_plane_d_yup: float,
    h_cut: float,
    r_conn: float,
    k_nn: int = 7,
    crease_threshold: float = 0.50,
    smooth_passes: int = 3,
) -> np.ndarray:
    """
    Transfer Stage 4 splat object IDs onto raw DCA mesh faces via height/normal-aware
    k-NN Gaussian voting followed by crease-gated face-adjacency majority smoothing.
    """
    F = len(faces)
    if F == 0:
        return np.zeros((0,), dtype=np.int32)

    fc_world, fn_world, _ = compute_face_geometry(
        verts_world, faces, fallback_normals=face_normals_dca
    )
    h_fc = compute_signed_height_world(
        fc_world, R_align, support_plane_normal_yup, support_plane_d_yup
    )
    n_sup_w = support_normal_world(R_align, support_plane_normal_yup)
    horiz_cos = np.abs(fn_world @ n_sup_w)

    op_all = sigmoid_np(splat_opacity_logit)
    active_mask = op_all >= 0.05
    if not np.any(active_mask):
        active_mask = np.ones(len(splat_xyz), dtype=bool)

    pts_act = np.asarray(splat_xyz[active_mask], dtype=np.float64)
    op_act = op_all[active_mask]
    oids_act = np.asarray(splat_object_ids[active_mask], dtype=np.int32)

    tree_all = cKDTree(pts_act)

    above_mask = active_mask & (splat_object_ids > 0)
    if not np.any(above_mask):
        above_mask = splat_object_ids > 0
    has_above = bool(np.any(above_mask))

    sigma = max(1.5 * float(voxel_size), 1e-8)
    inv_2sig2 = 1.0 / (2.0 * sigma * sigma)

    k_all = min(k_nn, len(pts_act))
    dists_all, idx_all = tree_all.query(fc_world, k=k_all, workers=-1)
    if k_all == 1:
        dists_all = dists_all[:, None]
        idx_all = idx_all[:, None]

    nbr_ids = oids_act[idx_all]
    nbr_weights = op_act[idx_all] * np.exp(-(dists_all * dists_all) * inv_2sig2)

    # Above-support override: if h_fc > 1.2 * h_cut and dist to nearest above-support <= 2.5 * r_conn
    if has_above:
        pts_above = np.asarray(splat_xyz[above_mask], dtype=np.float64)
        op_above = op_all[above_mask]
        oids_above = np.asarray(splat_object_ids[above_mask], dtype=np.int32)
        tree_above = cKDTree(pts_above)

        high_mask = h_fc > (1.2 * float(h_cut))
        if np.any(high_mask):
            high_idx = np.flatnonzero(high_mask)
            d_near_above, _ = tree_above.query(fc_world[high_idx], k=1, workers=-1)
            use_above = d_near_above <= (2.5 * float(r_conn))
            if np.any(use_above):
                target_faces = high_idx[use_above]
                k_ab = min(k_nn, len(pts_above))
                d_ab, i_ab = tree_above.query(fc_world[target_faces], k=k_ab, workers=-1)
                if k_ab == 1:
                    d_ab = d_ab[:, None]
                    i_ab = i_ab[:, None]
                w_ab = op_above[i_ab] * np.exp(-(d_ab * d_ab) * inv_2sig2)
                ids_ab = oids_above[i_ab]
                if k_ab < k_all:
                    # Pad remaining slots with 0 weight if needed
                    pad_w = np.zeros((len(target_faces), k_all - k_ab), dtype=np.float64)
                    pad_i = np.repeat(ids_ab[:, :1], k_all - k_ab, axis=1)
                    w_ab = np.concatenate([w_ab, pad_w], axis=1)
                    ids_ab = np.concatenate([ids_ab, pad_i], axis=1)
                nbr_ids[target_faces] = ids_ab[:, :k_all]
                nbr_weights[target_faces] = w_ab[:, :k_all]

    favor_zero = (h_fc < (0.45 * float(h_cut))) & (horiz_cos > 0.82)
    face_obj_id = _aggregate_knn_votes(nbr_ids, nbr_weights, favor_zero_mask=favor_zero)

    # Crease-gated face-adjacency majority smoothing (only across edge_z_crease < 0.50)
    if len(interior_edge_faces) > 0 and smooth_passes > 0:
        ief = np.asarray(interior_edge_faces, dtype=np.int32)
        ezc = np.asarray(edge_z_crease, dtype=np.float64)
        smooth_edges = (
            (ezc < crease_threshold)
            & (ief[:, 0] >= 0)
            & (ief[:, 1] >= 0)
            & (ief[:, 0] < F)
            & (ief[:, 1] < F)
            & (ief[:, 0] != ief[:, 1])
        )
        e_f0 = ief[smooth_edges, 0]
        e_f1 = ief[smooth_edges, 1]
        if len(e_f0) > 0:
            self_faces = np.arange(F, dtype=np.int32)
            all_src = np.concatenate([self_faces, e_f0, e_f1])
            # Self-weight slightly > 1.0 breaks exact neighbor ties in favor of current label
            all_wts = np.concatenate(
                [
                    np.full(F, 1.05, dtype=np.float64),
                    np.ones(len(e_f0), dtype=np.float64),
                    np.ones(len(e_f1), dtype=np.float64),
                ]
            )
            for _ in range(smooth_passes):
                all_lbl = np.concatenate(
                    [face_obj_id, face_obj_id[e_f1], face_obj_id[e_f0]]
                )
                order = np.lexsort((all_lbl, all_src))
                s_src = all_src[order]
                s_lbl = all_lbl[order]
                s_wt = all_wts[order]

                # Group consecutive identical (face, label) pairs
                pair_change = np.empty(len(s_src), dtype=bool)
                pair_change[0] = True
                pair_change[1:] = (s_src[1:] != s_src[:-1]) | (s_lbl[1:] != s_lbl[:-1])
                grp_starts = np.flatnonzero(pair_change)
                grp_faces = s_src[grp_starts]
                grp_lbls = s_lbl[grp_starts]
                grp_wts = np.add.reduceat(s_wt, grp_starts)

                # Pick max-weight label per face (grp_faces is sorted ascending, covers 0..F-1)
                face_change = np.empty(len(grp_faces), dtype=bool)
                face_change[0] = True
                face_change[1:] = grp_faces[1:] != grp_faces[:-1]
                f_starts = np.flatnonzero(face_change)
                max_w_per_face = np.maximum.reduceat(grp_wts, f_starts)
                face_group_ids = np.cumsum(face_change) - 1
                is_best = grp_wts == max_w_per_face[face_group_ids]
                # First matching best label per face
                best_grp_idx = np.flatnonzero(is_best)
                best_faces = grp_faces[best_grp_idx]
                first_best = np.empty(len(best_faces), dtype=bool)
                first_best[0] = True
                first_best[1:] = best_faces[1:] != best_faces[:-1]
                chosen_idx = best_grp_idx[first_best]
                face_obj_id[grp_faces[chosen_idx]] = grp_lbls[chosen_idx]

    return face_obj_id


# ---------------------------------------------------------------------------
# 2. Mesh Cleaning & Per-Object Extraction + cuBLAS torch.bmm Local Fallback
# ---------------------------------------------------------------------------
def clean_indexed_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    min_cross_norm: float = 1e-14,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove non-finite, degenerate, zero-area, and duplicate faces; compact vertices."""
    if len(verts) == 0 or len(faces) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    verts_f64 = np.asarray(verts, dtype=np.float64)
    faces_i32 = np.asarray(faces, dtype=np.int32)

    valid_idx = (
        (faces_i32[:, 0] >= 0)
        & (faces_i32[:, 1] >= 0)
        & (faces_i32[:, 2] >= 0)
        & (faces_i32[:, 0] < len(verts_f64))
        & (faces_i32[:, 1] < len(verts_f64))
        & (faces_i32[:, 2] < len(verts_f64))
    )
    faces_i32 = faces_i32[valid_idx]
    if len(faces_i32) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    vert_finite = np.all(np.isfinite(verts_f64), axis=1)
    face_finite = (
        vert_finite[faces_i32[:, 0]]
        & vert_finite[faces_i32[:, 1]]
        & vert_finite[faces_i32[:, 2]]
    )
    faces_i32 = faces_i32[face_finite]
    if len(faces_i32) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    non_deg = (
        (faces_i32[:, 0] != faces_i32[:, 1])
        & (faces_i32[:, 1] != faces_i32[:, 2])
        & (faces_i32[:, 2] != faces_i32[:, 0])
    )
    faces_i32 = faces_i32[non_deg]
    if len(faces_i32) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    v0 = verts_f64[faces_i32[:, 0]]
    v1 = verts_f64[faces_i32[:, 1]]
    v2 = verts_f64[faces_i32[:, 2]]
    cross_norm = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    faces_i32 = faces_i32[cross_norm > min_cross_norm]
    if len(faces_i32) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    # Deduplicate undirected triangles (preserving winding of first occurrence)
    sorted_tris = np.sort(faces_i32, axis=1)
    _, uniq_idx = np.unique(sorted_tris, axis=0, return_index=True)
    uniq_idx.sort()
    faces_i32 = faces_i32[uniq_idx]

    # Compact vertices
    used_verts, inverse = np.unique(faces_i32.ravel(), return_inverse=True)
    verts_clean = verts_f64[used_verts].astype(np.float32)
    faces_clean = inverse.reshape(-1, 3).astype(np.int32)
    return verts_clean, faces_clean


def _quats_wxyz_to_rotmat_torch(quats_wxyz: torch.Tensor) -> torch.Tensor:
    q = quats_wxyz / torch.clamp(torch.linalg.norm(quats_wxyz, dim=-1, keepdim=True), min=1e-12)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = torch.stack(
        [
            1.0 - 2.0 * (yy + zz),
            2.0 * (xy - wz),
            2.0 * (xz + wy),
            2.0 * (xy + wz),
            1.0 - 2.0 * (xx + zz),
            2.0 * (yz - wx),
            2.0 * (xz - wy),
            2.0 * (yz + wx),
            1.0 - 2.0 * (xx + yy),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)
    return R


def synthesize_local_fallback_mesh(
    splat_xyz_obj: np.ndarray,
    splat_scales_obj: np.ndarray,
    splat_quats_wxyz_obj: np.ndarray,
    splat_opacity_logit_obj: np.ndarray,
    voxel_size: float,
    device: str = "cuda",
    grid_res: int = 24,
    tile: int = 24,
    chunk: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Synthesize a closed outward-oriented micro-mesh on a padded 24x24x24 grid around
    an object's splats using cuBLAS torch.bmm (tile=24, chunk=512, NEVER einsum).
    """
    op_all = sigmoid_np(splat_opacity_logit_obj)
    active = op_all >= 0.05
    if np.count_nonzero(active) < 3:
        active = np.ones(len(splat_xyz_obj), dtype=bool)

    xyz = np.asarray(splat_xyz_obj[active], dtype=np.float32)
    scales = np.asarray(splat_scales_obj[active], dtype=np.float32)
    quats = np.asarray(splat_quats_wxyz_obj[active], dtype=np.float32)
    op = np.asarray(op_all[active], dtype=np.float32)

    if len(xyz) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    bmin = xyz.min(axis=0).astype(np.float64)
    bmax = xyz.max(axis=0).astype(np.float64)
    ext = np.maximum(bmax - bmin, float(voxel_size))
    pad = np.maximum(2.5 * float(voxel_size), 0.30 * ext)
    gmin = bmin - pad
    gmax = bmax + pad
    gext = np.maximum(gmax - gmin, 1e-6)
    step = gext / float(grid_res - 1)
    min_scale = max(0.55 * float(np.max(step)), 1e-6)

    gx = np.linspace(gmin[0], gmax[0], grid_res, dtype=np.float32)
    gy = np.linspace(gmin[1], gmax[1], grid_res, dtype=np.float32)
    gz = np.linspace(gmin[2], gmax[2], grid_res, dtype=np.float32)
    XX, YY, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")
    grid_pts = np.stack([XX, YY, ZZ], axis=-1).reshape(-1, 3)  # (N_pts, 3)

    use_dev = torch.device(
        "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    )

    with torch.no_grad():
        means_t = torch.from_numpy(xyz).to(use_dev, dtype=torch.float32)
        scales_t = torch.clamp(
            torch.from_numpy(scales).to(use_dev, dtype=torch.float32), min=min_scale
        )
        quats_t = torch.from_numpy(quats).to(use_dev, dtype=torch.float32)
        op_t = torch.from_numpy(op).to(use_dev, dtype=torch.float32)

        R_t = _quats_wxyz_to_rotmat_torch(quats_t)  # (S, 3, 3)
        inv_std_t = 1.0 / scales_t  # (S, 3)
        # R_scaled[s] = R[s] * inv_std[s][None, :] so (p - mu)^T @ R_scaled = ((p-mu)^T R) / scale
        R_scaled_t = R_t * inv_std_t[:, None, :]

        pts_t = torch.from_numpy(grid_pts).to(use_dev, dtype=torch.float32)
        n_pts = pts_t.shape[0]
        n_splats = means_t.shape[0]
        # Process points in tile-sized strips (tile * grid_res = 24*24 = 576 points per tile slice)
        pts_batch_size = max(tile, min(tile * tile, n_pts))
        rho_flat = torch.zeros((n_pts,), dtype=torch.float32, device=use_dev)

        for p0 in range(0, n_pts, pts_batch_size):
            p1 = min(p0 + pts_batch_size, n_pts)
            p_sub = pts_t[p0:p1]  # (P, 3)
            acc = torch.zeros((p1 - p0,), dtype=torch.float32, device=use_dev)
            for s0 in range(0, n_splats, chunk):
                s1 = min(s0 + chunk, n_splats)
                diff = p_sub[None, :, :] - means_t[s0:s1, None, :]  # (C, P, 3)
                # cuBLAS torch.bmm (NEVER einsum)
                mahal_vec = torch.bmm(diff, R_scaled_t[s0:s1])  # (C, P, 3)
                maha2 = (mahal_vec * mahal_vec).sum(dim=-1)  # (C, P)
                contrib = op_t[s0:s1, None] * torch.exp(-0.5 * maha2)
                acc += contrib.sum(dim=0)
            rho_flat[p0:p1] = acc

        vol = rho_flat.reshape(grid_res, grid_res, grid_res).cpu().numpy().astype(np.float32)

    if use_dev.type == "cuda":
        del means_t, scales_t, quats_t, op_t, R_t, inv_std_t, R_scaled_t, pts_t, rho_flat
        torch.cuda.empty_cache()

    rho_max = float(vol.max())
    if rho_max <= 1e-7:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    iso_level = min(0.30, 0.35 * rho_max)
    # Clamp outer 1-voxel shell below iso_level so marching_cubes produces a closed surface
    shell_cap = 0.25 * iso_level
    vol[0, :, :] = np.minimum(vol[0, :, :], shell_cap)
    vol[-1, :, :] = np.minimum(vol[-1, :, :], shell_cap)
    vol[:, 0, :] = np.minimum(vol[:, 0, :], shell_cap)
    vol[:, -1, :] = np.minimum(vol[:, -1, :], shell_cap)
    vol[:, :, 0] = np.minimum(vol[:, :, 0], shell_cap)
    vol[:, :, -1] = np.minimum(vol[:, :, -1], shell_cap)

    if float(vol.max()) <= iso_level:
        iso_level = 0.5 * float(vol.max())
    if iso_level <= 1e-8:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    mc_verts, mc_faces, _, _ = marching_cubes(
        vol, level=iso_level, spacing=tuple(step.astype(np.float64))
    )
    verts_w = (mc_verts + gmin[None, :]).astype(np.float32)
    faces_i = mc_faces.astype(np.int32)
    verts_w, faces_i = clean_indexed_mesh(verts_w, faces_i)
    if len(faces_i) == 0:
        return verts_w, faces_i

    # Ensure outward winding (positive signed volume)
    tv = verts_w[faces_i].astype(np.float64)
    signed_vol = float(
        np.sum(np.sum(tv[:, 0] * np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]), axis=1))
        / 6.0
    )
    if signed_vol < 0.0:
        faces_i = faces_i[:, [0, 2, 1]]

    return verts_w, faces_i


# ---------------------------------------------------------------------------
# 3. Support-Plane Bottom-Cap Closing
# ---------------------------------------------------------------------------
def _trace_boundary_loops(
    verts_world: np.ndarray,
    boundary_edges: np.ndarray,
    close_dist_thresh: float,
) -> list[list[int]]:
    """
    Trace connected closed boundary edge loops (>= 3 vertices).
    Bridges near-loop open chain endpoints within close_dist_thresh.
    """
    if len(boundary_edges) == 0:
        return []

    adj: dict[int, list[int]] = defaultdict(list)
    edge_counts: dict[tuple[int, int], int] = defaultdict(int)
    for u_raw, v_raw in boundary_edges:
        u, v = int(u_raw), int(v_raw)
        if u == v:
            continue
        key = (u, v) if u < v else (v, u)
        edge_counts[key] += 1
        adj[u].append(v)
        adj[v].append(u)

    def _consume_edge(a: int, b: int) -> bool:
        key = (a, b) if a < b else (b, a)
        if edge_counts.get(key, 0) > 0:
            edge_counts[key] -= 1
            return True
        return False

    def _has_edge(a: int, b: int) -> bool:
        key = (a, b) if a < b else (b, a)
        return edge_counts.get(key, 0) > 0

    def _next_neighbor(curr: int, prev: int | None) -> int | None:
        cands = [nb for nb in adj[curr] if _has_edge(curr, nb)]
        if not cands:
            return None
        if len(cands) == 1 or prev is None:
            return cands[0]
        # Prefer straightest continuation at branch/pinch vertices
        d_in = verts_world[curr].astype(np.float64) - verts_world[prev].astype(np.float64)
        n_in = float(np.linalg.norm(d_in))
        if n_in < 1e-12:
            return cands[0]
        d_in /= n_in
        best_nb = cands[0]
        best_cos = -2.0
        for nb in cands:
            d_out = verts_world[nb].astype(np.float64) - verts_world[curr].astype(np.float64)
            n_out = float(np.linalg.norm(d_out))
            c = float(np.dot(d_in, d_out / n_out)) if n_out > 1e-12 else -1.0
            if c > best_cos:
                best_cos = c
                best_nb = nb
        return best_nb

    closed_loops: list[list[int]] = []
    open_chains: list[list[int]] = []

    # Start from degree-1 open endpoints first so open chains trace end-to-end cleanly
    deg1_verts = [v for v, nbs in adj.items() if len(nbs) == 1]
    for start in deg1_verts:
        while True:
            nb0 = _next_neighbor(start, None)
            if nb0 is None:
                break
            _consume_edge(start, nb0)
            chain = [start, nb0]
            prev, curr = start, nb0
            while True:
                if curr == start:
                    chain.pop()
                    if len(chain) >= 3:
                        closed_loops.append(chain)
                    break
                nxt = _next_neighbor(curr, prev)
                if nxt is None:
                    open_chains.append(chain)
                    break
                _consume_edge(curr, nxt)
                if nxt in chain:
                    # Extract pinched sub-cycle cleanly and keep prefix if any
                    idx = chain.index(nxt)
                    sub = chain[idx:]
                    if len(sub) >= 3:
                        closed_loops.append(sub)
                    if idx >= 1:
                        open_chains.append(chain[: idx + 1])
                    break
                chain.append(nxt)
                prev, curr = curr, nxt

    # Trace remaining edges (closed cycles)
    all_keys = sorted(edge_counts.keys())
    for key in all_keys:
        while edge_counts[key] > 0:
            u, v = key
            _consume_edge(u, v)
            chain = [u, v]
            prev, curr = u, v
            while True:
                nxt = _next_neighbor(curr, prev)
                if nxt is None:
                    # Try extending backward from u if open
                    open_chains.append(chain)
                    break
                _consume_edge(curr, nxt)
                if nxt == chain[0]:
                    if len(chain) >= 3:
                        closed_loops.append(chain)
                    break
                if nxt in chain:
                    idx = chain.index(nxt)
                    sub = chain[idx:]
                    if len(sub) >= 3:
                        closed_loops.append(sub)
                    chain = chain[: idx + 1]
                    if len(chain) <= 1:
                        break
                    prev = chain[-2]
                    curr = chain[-1]
                    continue
                chain.append(nxt)
                prev, curr = curr, nxt

    # Stitch/close near-loop open chains whose endpoints lie within close_dist_thresh
    if open_chains:
        # Greedily merge open chains with close endpoints
        merged = True
        while merged and len(open_chains) > 1:
            merged = False
            best_pair = None
            best_d = close_dist_thresh
            for i in range(len(open_chains)):
                ci = open_chains[i]
                for j in range(i + 1, len(open_chains)):
                    cj = open_chains[j]
                    options = [
                        (ci[-1], cj[0], False, False),
                        (ci[-1], cj[-1], False, True),
                        (ci[0], cj[0], True, False),
                        (ci[0], cj[-1], True, True),
                    ]
                    for a, b, rev_i, rev_j in options:
                        d = float(np.linalg.norm(verts_world[a] - verts_world[b]))
                        if d <= best_d:
                            best_d = d
                            best_pair = (i, j, rev_i, rev_j)
            if best_pair is not None:
                i, j, rev_i, rev_j = best_pair
                ci = list(reversed(open_chains[i])) if rev_i else list(open_chains[i])
                cj = list(reversed(open_chains[j])) if rev_j else list(open_chains[j])
                if ci[-1] == cj[0]:
                    new_chain = ci + cj[1:]
                else:
                    new_chain = ci + cj
                open_chains.pop(j)
                open_chains.pop(i)
                open_chains.append(new_chain)
                merged = True

        for ch in open_chains:
            if len(ch) >= 3:
                d_end = float(np.linalg.norm(verts_world[ch[0]] - verts_world[ch[-1]]))
                if d_end <= close_dist_thresh:
                    closed_loops.append(ch)

    # Deduplicate consecutive identical vertex IDs in each loop
    cleaned: list[list[int]] = []
    for lp in closed_loops:
        dedup: list[int] = []
        for vid in lp:
            if not dedup or dedup[-1] != vid:
                dedup.append(vid)
        if len(dedup) >= 2 and dedup[0] == dedup[-1]:
            dedup.pop()
        if len(dedup) >= 3:
            cleaned.append(dedup)
    return cleaned


def _point_in_tri_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    c1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    c2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0])
    c3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0])
    return (c1 >= -1e-12) and (c2 >= -1e-12) and (c3 >= -1e-12)


def _ear_clip_2d(pts2d: np.ndarray) -> list[tuple[int, int, int]] | None:
    """
    Robust 2D ear-clipping for a CCW simple polygon.
    Returns list of index triples into pts2d, or None if polygon is self-intersecting/degenerate.
    """
    n = len(pts2d)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]

    rem = list(range(n))
    tris: list[tuple[int, int, int]] = []
    guard = 0
    max_steps = n * n + 8

    while len(rem) > 3 and guard < max_steps:
        guard += 1
        m = len(rem)
        best_ear = -1
        best_score = -1.0

        for idx in range(m):
            i_prev = rem[(idx - 1) % m]
            i_curr = rem[idx]
            i_next = rem[(idx + 1) % m]
            a, b, c = pts2d[i_prev], pts2d[i_curr], pts2d[i_next]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-14:
                continue

            contains_other = False
            for j in range(m):
                jv = rem[j]
                if jv == i_prev or jv == i_curr or jv == i_next:
                    continue
                if _point_in_tri_2d(pts2d[jv], a, b, c):
                    contains_other = True
                    break
            if contains_other:
                continue

            # Favor well-shaped ears (area / perimeter^2)
            p_len = (
                float(np.linalg.norm(b - a))
                + float(np.linalg.norm(c - b))
                + float(np.linalg.norm(a - c))
            )
            score = cross / max(p_len * p_len, 1e-24)
            if score > best_score:
                best_score = score
                best_ear = idx

        if best_ear < 0:
            return None

        i_prev = rem[(best_ear - 1) % m]
        i_curr = rem[best_ear]
        i_next = rem[(best_ear + 1) % m]
        tris.append((i_prev, i_curr, i_next))
        rem.pop(best_ear)

    if len(rem) == 3:
        tris.append((rem[0], rem[1], rem[2]))
    return tris


def _triangulate_loop_2d(
    pts2d: np.ndarray,
    loop_vids: list[int],
    verts_list: list[np.ndarray],
    t1: np.ndarray,
    t2: np.ndarray,
    n_sup_world: np.ndarray,
    d_sup_yup: float,
    h_cap: float,
) -> list[tuple[int, int, int]]:
    """
    Triangulate a CCW 2D loop using ear-clipping with shapely / centroid-fan fallback.
    Returns triangles in CCW 2D order (normal +n_sup_world); caller flips to -n_sup_world.
    """
    L = len(loop_vids)
    if L < 3:
        return []
    if L == 3:
        return [(loop_vids[0], loop_vids[1], loop_vids[2])]

    ec = _ear_clip_2d(pts2d)
    if ec is not None and len(ec) == L - 2:
        return [(loop_vids[a], loop_vids[b], loop_vids[c]) for a, b, c in ec]

    # Fallback 1: shapely polygon triangulation
    try:
        poly = Polygon(pts2d)
        if not poly.is_valid:
            poly = poly.buffer(0.0)
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        if not poly.is_empty and poly.area > 1e-14:
            raw_tris = shapely_triangulate(poly)
            kept = [t for t in raw_tris if poly.contains(t.representative_point())]
            if kept:
                # Map 2D vertices back to loop_vids or create Steiner vert at h_cap
                tree2d = cKDTree(pts2d)
                bbox_diag = float(np.linalg.norm(pts2d.max(axis=0) - pts2d.min(axis=0)))
                snap_tol = max(1e-6 * bbox_diag, 1e-9)
                extra_map: dict[tuple[float, float], int] = {}
                out_tris: list[tuple[int, int, int]] = []
                for tri in kept:
                    coords = list(tri.exterior.coords)[:3]
                    tri_vids: list[int] = []
                    for cx, cy in coords:
                        d, idx = tree2d.query([cx, cy])
                        if d <= snap_tol:
                            tri_vids.append(loop_vids[int(idx)])
                        else:
                            key = (round(float(cx), 9), round(float(cy), 9))
                            if key not in extra_map:
                                p3 = (
                                    float(cx) * t1
                                    + float(cy) * t2
                                    + (float(h_cap) - float(d_sup_yup)) * n_sup_world
                                ).astype(np.float32)
                                extra_map[key] = len(verts_list)
                                verts_list.append(p3)
                            tri_vids.append(extra_map[key])
                    if len(set(tri_vids)) == 3:
                        # Ensure CCW in 2D
                        p_a = (float(np.dot(verts_list[tri_vids[0]], t1)), float(np.dot(verts_list[tri_vids[0]], t2)))
                        p_b = (float(np.dot(verts_list[tri_vids[1]], t1)), float(np.dot(verts_list[tri_vids[1]], t2)))
                        p_c = (float(np.dot(verts_list[tri_vids[2]], t1)), float(np.dot(verts_list[tri_vids[2]], t2)))
                        cr = (p_b[0] - p_a[0]) * (p_c[1] - p_a[1]) - (p_b[1] - p_a[1]) * (p_c[0] - p_a[0])
                        if cr < 0.0:
                            tri_vids = [tri_vids[0], tri_vids[2], tri_vids[1]]
                        out_tris.append((tri_vids[0], tri_vids[1], tri_vids[2]))
                if out_tris:
                    return out_tris
    except Exception:
        pass

    # Fallback 2: Centroid fan at plane height h_cap
    centroid_uv = pts2d.mean(axis=0)
    p_center = (
        float(centroid_uv[0]) * t1
        + float(centroid_uv[1]) * t2
        + (float(h_cap) - float(d_sup_yup)) * n_sup_world
    ).astype(np.float32)
    c_vid = len(verts_list)
    verts_list.append(p_center)
    fan_tris: list[tuple[int, int, int]] = []
    for i in range(L):
        a = loop_vids[i]
        b = loop_vids[(i + 1) % L]
        if a != b:
            fan_tris.append((c_vid, a, b))
    return fan_tris


def close_bottom_caps_for_grounded_object(
    verts_world: np.ndarray,
    faces: np.ndarray,
    R_align: np.ndarray,
    support_plane_normal_yup: np.ndarray,
    support_plane_d_yup: float,
    h_cut: float,
    voxel_size: float,
) -> tuple[np.ndarray, np.ndarray, bool, int]:
    """
    Close open boundary edge loops near the support plane (h <= 3.5*h_cut + 2.5*voxel_size)
    on a grounded object, orienting cap triangles toward -n_sup_world.
    """
    if len(faces) == 0:
        return verts_world, faces, False, 0

    # Map undirected boundary edge -> directed half-edge (u, v) in existing mesh
    dir_edge_map: dict[tuple[int, int], tuple[int, int]] = {}
    for fi in range(len(faces)):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            dir_edge_map[key] = (u, v)

    # Find open boundary edges (used by exactly 1 face)
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    all_edges = np.concatenate([e01, e12, e20], axis=0)
    sorted_edges = np.sort(all_edges, axis=1)
    uniq_edges, counts = np.unique(sorted_edges, axis=0, return_counts=True)
    bnd_edges = uniq_edges[counts == 1]
    if len(bnd_edges) == 0:
        return verts_world, faces, False, 0

    h_verts = compute_signed_height_world(
        verts_world, R_align, support_plane_normal_yup, support_plane_d_yup
    )
    h_mids = 0.5 * (h_verts[bnd_edges[:, 0]] + h_verts[bnd_edges[:, 1]])
    max_h = 3.5 * float(h_cut) + 2.5 * float(voxel_size)
    low_bnd_edges = bnd_edges[h_mids <= max_h]
    if len(low_bnd_edges) < 3:
        return verts_world, faces, False, 0

    loops = _trace_boundary_loops(
        verts_world, low_bnd_edges, close_dist_thresh=4.0 * float(voxel_size)
    )
    if not loops:
        return verts_world, faces, False, 0

    n_sup_w = support_normal_world(R_align, support_plane_normal_yup)
    t1, t2 = build_support_plane_basis(n_sup_w)

    verts_list = [v.copy() for v in verts_world.astype(np.float32)]
    cap_faces: list[tuple[int, int, int]] = []

    def _orient_patch_tri(p: int, q: int, r: int) -> tuple[int, int, int]:
        # Orient opposite to any existing boundary half-edge on (p, q) or (q, r)
        for u, v in ((p, q), (q, r), (r, p)):
            key = (u, v) if u < v else (v, u)
            if key in dir_edge_map:
                eu, ev = dir_edge_map[key]
                # Existing face uses (eu -> ev); cap triangle must use (ev -> eu)
                if (u, v) == (eu, ev):
                    return (p, r, q)
                return (p, q, r)
        return (p, q, r)

    for lp in loops:
        # Collapse vertical / 2D-coincident consecutive edge steps via valid 3D patch tris
        pts3d_init = np.asarray([verts_list[vid] for vid in lp], dtype=np.float64)
        pts2d_init = np.stack([pts3d_init @ t1, pts3d_init @ t2], axis=1)
        diag2d = float(np.linalg.norm(pts2d_init.max(axis=0) - pts2d_init.min(axis=0)))
        tol2d = max(1e-5 * diag2d, 1e-8)

        changed = True
        while changed and len(lp) > 3:
            changed = False
            for idx in range(len(lp)):
                a = lp[idx]
                b = lp[(idx + 1) % len(lp)]
                c = lp[(idx + 2) % len(lp)]
                pa = np.array([float(np.dot(verts_list[a], t1)), float(np.dot(verts_list[a], t2))])
                pb = np.array([float(np.dot(verts_list[b], t1)), float(np.dot(verts_list[b], t2))])
                if float(np.linalg.norm(pb - pa)) <= tol2d:
                    if len({a, b, c}) == 3:
                        tri_p = _orient_patch_tri(a, b, c)
                        cap_faces.append(tri_p)
                        # Record new boundary edge (a, c) orientation for chained vertical folds
                        dir_edge_map[(a, c) if a < c else (c, a)] = (
                            (c, a) if tri_p in ((a, c, b), (b, a, c), (c, b, a)) else (a, c)
                        )
                    lp.pop((idx + 1) % len(lp))
                    changed = True
                    break

        if len(lp) < 3:
            continue

        pts3d = np.asarray([verts_list[vid] for vid in lp], dtype=np.float64)
        u = pts3d @ t1
        v = pts3d @ t2
        pts2d = np.stack([u, v], axis=1)

        # Signed 2D shoelace area
        area2 = 0.5 * float(
            np.sum(pts2d[:, 0] * np.roll(pts2d[:, 1], -1) - np.roll(pts2d[:, 0], -1) * pts2d[:, 1])
        )
        if abs(area2) < 1e-14:
            continue

        # Orient CCW in (t1, t2) for triangulation
        if area2 < 0.0:
            lp = list(reversed(lp))
            pts2d = pts2d[::-1].copy()

        lp_h = h_verts[np.asarray(lp, dtype=np.int32)]
        p25_h = float(np.percentile(lp_h, 25.0))
        h_cap = min(max(0.0, p25_h), float(h_cut))

        ccw_tris = _triangulate_loop_2d(
            pts2d,
            lp,
            verts_list,
            t1,
            t2,
            n_sup_w,
            support_plane_d_yup,
            h_cap,
        )
        for a, b, c in ccw_tris:
            # Flip (a, b, c) -> (a, c, b) so triangle normal points toward -n_sup_world (downward)
            va = verts_list[a].astype(np.float64)
            vb = verts_list[c].astype(np.float64)
            vc = verts_list[b].astype(np.float64)
            tri_n = np.cross(vb - va, vc - va)
            if float(np.dot(tri_n, n_sup_w)) > 0.0:
                cap_faces.append((a, b, c))
            else:
                cap_faces.append((a, c, b))

    if not cap_faces:
        return verts_world, faces, False, 0

    new_verts = np.asarray(verts_list, dtype=np.float32)
    new_faces = np.vstack([faces.astype(np.int32), np.asarray(cap_faces, dtype=np.int32)])
    new_verts, new_faces = clean_indexed_mesh(new_verts, new_faces)
    return new_verts, new_faces, True, len(cap_faces)


# ---------------------------------------------------------------------------
# 4. Planar-Aware QEM Decimation Target Allocation & Execution
# ---------------------------------------------------------------------------
def allocate_qem_targets(
    object_ids: list[int],
    raw_tris: list[int],
    areas: list[float],
    sharp_crease_ratios: list[float],
    scene_target_tris: int = 110_000,
) -> list[int]:
    """
    Allocate per-object decimation triangle budgets proportional to
    (A_i ** 0.65) * (1.0 + 1.5 * c_i), clamped to [12_000, 36_000] for id=0 and
    [24, 5_500] for non-base objects, never exceeding raw_tris.
    """
    n = len(object_ids)
    targets = [0] * n
    scene_target = max(85_000, min(155_000, int(scene_target_tris)))

    weights = np.zeros(n, dtype=np.float64)
    min_bounds = np.zeros(n, dtype=np.int64)
    max_bounds = np.zeros(n, dtype=np.int64)

    for i, oid in enumerate(object_ids):
        rt = int(raw_tris[i])
        if rt <= 0:
            continue
        area = max(float(areas[i]), 1e-12)
        c_i = max(0.0, min(1.0, float(sharp_crease_ratios[i])))
        weights[i] = (area ** 0.65) * (1.0 + 1.5 * c_i)
        if oid == 0:
            lo, hi = 12_000, 36_000
        else:
            lo, hi = 24, 5_500
        max_bounds[i] = min(rt, hi)
        min_bounds[i] = min(rt, lo)

    if np.sum(max_bounds) == 0:
        return targets

    # Water-filling proportional allocation within [min_bounds, max_bounds]
    alloc = np.zeros(n, dtype=np.float64)
    active = max_bounds > 0
    # If total capacity is below scene_target, objects get max_bounds
    if np.sum(max_bounds) <= scene_target:
        return [int(x) for x in max_bounds]

    # Iterative clamped proportional distribution
    remaining = float(scene_target)
    fixed = np.zeros(n, dtype=bool)
    fixed[~active] = True
    for _ in range(8):
        free = ~fixed
        if not np.any(free):
            break
        w_free = weights[free]
        w_sum = float(np.sum(w_free))
        if w_sum <= 0.0:
            prop = np.full(np.count_nonzero(free), remaining / np.count_nonzero(free))
        else:
            prop = remaining * (w_free / w_sum)

        free_idx = np.flatnonzero(free)
        clamped_any = False
        for k_idx, idx in enumerate(free_idx):
            val = prop[k_idx]
            if val <= min_bounds[idx]:
                alloc[idx] = float(min_bounds[idx])
                fixed[idx] = True
                remaining -= alloc[idx]
                clamped_any = True
            elif val >= max_bounds[idx]:
                alloc[idx] = float(max_bounds[idx])
                fixed[idx] = True
                remaining -= alloc[idx]
                clamped_any = True
        if not clamped_any:
            alloc[free_idx] = prop
            break

    for i in range(n):
        if max_bounds[i] > 0:
            t_i = int(round(alloc[i]))
            t_i = max(int(min_bounds[i]), min(int(max_bounds[i]), t_i))
            targets[i] = t_i
    return targets


def decimate_submesh_qem(
    verts_world: np.ndarray,
    faces: np.ndarray,
    target_tris: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Decimate submesh using pyfqmr.Simplify and clean degenerate/duplicate faces."""
    if len(faces) == 0 or len(faces) <= target_tris or target_tris <= 0:
        return clean_indexed_mesh(verts_world, faces)

    simp = pyfqmr.Simplify()
    simp.setMesh(verts_world.astype(np.float64), faces.astype(np.int32))
    simp.simplify_mesh(
        target_count=int(target_tris),
        aggressiveness=7.0,
        preserve_border=True,
        verbose=0,
    )
    v_out, f_out, _ = simp.getMesh()
    v_clean, f_clean = clean_indexed_mesh(v_out, f_out)
    if len(f_clean) == 0 and len(faces) > 0:
        # Guard against complete collapse on tiny submeshes
        return clean_indexed_mesh(verts_world, faces)
    return v_clean, f_clean


# ---------------------------------------------------------------------------
# 5. Crease-Preserving Triangle-to-Quad Pairing (tri_to_quad_remesh)
# ---------------------------------------------------------------------------
def tri_to_quad_remesh(
    verts_world: np.ndarray,
    faces: np.ndarray,
    max_dihedral_deg: float = 18.0,
    min_angle_deg: float = 22.0,
    max_angle_deg: float = 158.0,
    max_aspect: float = 6.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Greedily pair coplanar adjacent triangles into convex quads across interior edges.

    Returns:
        tri_quad_edge_mask: (F, 3) uint8, 1=visible edge, 0=hidden quad diagonal
        quad_indices: (Q, 4) int32
        res_tri_indices: (R, 3) int32
        face_used: (F,) bool
    Satisfies strictly: 2 * Q + R == F.
    """
    F = len(faces)
    tri_quad_edge_mask = np.ones((F, 3), dtype=np.uint8)
    if F == 0:
        return (
            tri_quad_edge_mask,
            np.zeros((0, 4), dtype=np.int32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0,), dtype=bool),
        )

    verts_f64 = np.asarray(verts_world, dtype=np.float64)
    _, fn_world, _ = compute_face_geometry(verts_f64, faces)

    # Map undirected edges -> list of (face_idx, slot_k, u, v, opp)
    edge_map: dict[tuple[int, int], list[tuple[int, int, int, int, int]]] = defaultdict(list)
    for f in range(F):
        v0, v1, v2 = int(faces[f, 0]), int(faces[f, 1]), int(faces[f, 2])
        tri_edges = (
            (0, v0, v1, v2),
            (1, v1, v2, v0),
            (2, v2, v0, v1),
        )
        for k, u, v, opp in tri_edges:
            key = (u, v) if u < v else (v, u)
            edge_map[key].append((f, k, u, v, opp))

    cos_thresh = math.cos(math.radians(max_dihedral_deg))
    candidates: list[tuple[float, int, int, int, int, int, int, int, int]] = []

    for entries in edge_map.values():
        if len(entries) != 2:
            continue
        (f0, k0, u0, v0, opp0), (f1, k1, u1, v1, opp1) = entries
        if f0 == f1:
            continue
        # Consistent manifold orientation requires opposite half-edge directions: u0==v1 and v0==u1
        if not (u0 == v1 and v0 == u1):
            continue

        n0 = fn_world[f0]
        n1 = fn_world[f1]
        dot_n = max(-1.0, min(1.0, float(np.dot(n0, n1))))
        if dot_n < cos_thresh:
            continue
        dihedral_deg = math.degrees(math.acos(dot_n))
        if dihedral_deg > max_dihedral_deg:
            continue

        n_avg = n0 + n1
        n_avg_norm = float(np.linalg.norm(n_avg))
        if n_avg_norm < 1e-12:
            continue
        n_avg /= n_avg_norm

        # Consistent CCW quad loop: (u0, opp1, v0, opp0)
        q_idx = (u0, opp1, v0, opp0)
        if len(set(q_idx)) != 4:
            continue
        pts = verts_f64[list(q_idx)]  # (4, 3)

        # Edge vectors & lengths
        edges_vec = np.roll(pts, -1, axis=0) - pts  # p_{i+1} - p_i
        edge_lens = np.linalg.norm(edges_vec, axis=1)
        diag0 = float(np.linalg.norm(pts[2] - pts[0]))
        diag1 = float(np.linalg.norm(pts[3] - pts[1]))
        all_dims = [float(edge_lens[0]), float(edge_lens[1]), float(edge_lens[2]), float(edge_lens[3]), diag0, diag1]
        min_dim = min(all_dims)
        max_dim = max(all_dims)
        if min_dim <= 1e-12:
            continue
        if (max_dim / min_dim) >= max_aspect:
            continue

        # Check strict convexity and interior angles in [22, 158] deg
        valid_quad = True
        angles = []
        for i in range(4):
            v_prev = pts[(i - 1) % 4] - pts[i]
            v_next = pts[(i + 1) % 4] - pts[i]
            lp = float(np.linalg.norm(v_prev))
            ln = float(np.linalg.norm(v_next))
            if lp <= 1e-12 or ln <= 1e-12:
                valid_quad = False
                break
            # CCW convexity: cross(p_i - p_{i-1}, p_{i+1} - p_i) . n_avg > 0
            # Since p_i - p_{i-1} = -v_prev, cross(-v_prev, v_next) = cross(v_next, v_prev)
            turn = float(np.dot(np.cross(v_next, v_prev), n_avg))
            if turn <= 1e-14 * lp * ln:
                valid_quad = False
                break
            c_ang = max(-1.0, min(1.0, float(np.dot(v_prev, v_next)) / (lp * ln)))
            ang = math.degrees(math.acos(c_ang))
            if ang < min_angle_deg or ang > max_angle_deg:
                valid_quad = False
                break
            angles.append(ang)

        if not valid_quad:
            continue

        max_dev = max(abs(a - 90.0) for a in angles)
        angle_regularity = max(0.0, 1.0 - max_dev / 90.0)
        quality = (1.0 - dihedral_deg / max_dihedral_deg) + 0.5 * angle_regularity
        candidates.append((quality, f0, k0, f1, k1, q_idx[0], q_idx[1], q_idx[2], q_idx[3]))

    candidates.sort(key=lambda item: item[0], reverse=True)

    face_used = np.zeros(F, dtype=bool)
    quads: list[tuple[int, int, int, int]] = []
    for _, f0, k0, f1, k1, qa, qb, qc, qd in candidates:
        if face_used[f0] or face_used[f1]:
            continue
        face_used[f0] = True
        face_used[f1] = True
        tri_quad_edge_mask[f0, k0] = 0
        tri_quad_edge_mask[f1, k1] = 0
        quads.append((qa, qb, qc, qd))

    res_tris = faces[~face_used].astype(np.int32)
    quad_arr = (
        np.asarray(quads, dtype=np.int32)
        if quads
        else np.zeros((0, 4), dtype=np.int32)
    )
    assert 2 * len(quad_arr) + len(res_tris) == F, (
        f"Quad+Tri invariant broken: 2*{len(quad_arr)} + {len(res_tris)} != {F}"
    )
    assert int(np.count_nonzero(tri_quad_edge_mask == 0)) == 2 * len(quad_arr), (
        "tri_quad_edge_mask hidden diagonal count mismatch"
    )
    return tri_quad_edge_mask, quad_arr, res_tris, face_used


# ---------------------------------------------------------------------------
# End-to-End Stage 5 Module 2 Pipeline
# ---------------------------------------------------------------------------
def run_stage5_modular_split_cap_qem(
    raw_mesh_path: Path,
    splats_path: Path,
    manifest_path: Path,
    out_npz_path: Path,
    out_stats_path: Path,
    device: str = "cuda",
    scene_target_tris: int = 110_000,
) -> dict[str, Any]:
    t0 = time.perf_counter()

    raw = np.load(raw_mesh_path)
    verts_raw = np.asarray(raw["verts_world"], dtype=np.float32)
    faces_raw = np.asarray(raw["faces"], dtype=np.int32)
    fn_dca_raw = np.asarray(raw["face_normals_dca"], dtype=np.float32)
    ief_raw = np.asarray(raw["interior_edge_faces"], dtype=np.int32)
    ezc_raw = np.asarray(raw["edge_z_crease"], dtype=np.float32)
    voxel_size = _scalar(raw["voxel_size"])

    splats = np.load(splats_path)
    splat_xyz = np.asarray(splats["xyz"], dtype=np.float32)
    splat_scales = np.asarray(splats["scales"], dtype=np.float32)
    splat_quats = np.asarray(splats["quats_wxyz"], dtype=np.float32)
    splat_op_logit = np.asarray(splats["opacity_logit"], dtype=np.float32)
    splat_oids = np.asarray(splats["object_ids"], dtype=np.int32)
    n_sup_yup = np.asarray(splats["support_plane_normal_yup"], dtype=np.float64).reshape(3)
    d_sup_yup = _scalar(splats["support_plane_d_yup"])
    h_cut = _scalar(splats["h_cut"])
    r_conn = _scalar(splats["r_conn"])
    R_align = np.asarray(splats["R_align"], dtype=np.float64).reshape(3, 3)

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    manifest_objs = sorted(manifest["objects"], key=lambda o: int(o["object_id"]))
    K = len(manifest_objs)
    obj_ids_list = [int(o["object_id"]) for o in manifest_objs]
    oid_to_slot = {oid: i for i, oid in enumerate(obj_ids_list)}

    # Step 1: Crease-snapped per-object face ID transfer
    face_obj_id_raw = transfer_face_object_ids(
        verts_world=verts_raw,
        faces=faces_raw,
        face_normals_dca=fn_dca_raw,
        interior_edge_faces=ief_raw,
        edge_z_crease=ezc_raw,
        voxel_size=voxel_size,
        splat_xyz=splat_xyz,
        splat_opacity_logit=splat_op_logit,
        splat_object_ids=splat_oids,
        R_align=R_align,
        support_plane_normal_yup=n_sup_yup,
        support_plane_d_yup=d_sup_yup,
        h_cut=h_cut,
        r_conn=r_conn,
    )

    # Pre-group raw faces and interior edges by object slot for fast extraction
    face_slots = np.array([oid_to_slot.get(int(oid), -1) for oid in face_obj_id_raw], dtype=np.int32)
    obj_raw_face_lists: list[list[int]] = [[] for _ in range(K)]
    for fi, sl in enumerate(face_slots):
        if sl >= 0:
            obj_raw_face_lists[sl].append(fi)

    obj_edge_total = np.zeros(K, dtype=np.int64)
    obj_edge_sharp = np.zeros(K, dtype=np.int64)
    if len(ief_raw) > 0:
        valid_e = (
            (ief_raw[:, 0] >= 0)
            & (ief_raw[:, 1] >= 0)
            & (ief_raw[:, 0] < len(faces_raw))
            & (ief_raw[:, 1] < len(faces_raw))
        )
        s0 = face_slots[ief_raw[valid_e, 0]]
        s1 = face_slots[ief_raw[valid_e, 1]]
        same_obj = (s0 >= 0) & (s0 == s1)
        same_slots = s0[same_obj]
        sharp_flags = (ezc_raw[valid_e][same_obj] >= 0.5).astype(np.int64)
        np.add.at(obj_edge_total, same_slots, 1)
        np.add.at(obj_edge_sharp, same_slots, sharp_flags)

    # Pre-group splats by object slot
    splat_slots = np.array([oid_to_slot.get(int(oid), -1) for oid in splat_oids], dtype=np.int32)
    obj_splat_lists: list[list[int]] = [[] for _ in range(K)]
    for si, sl in enumerate(splat_slots):
        if sl >= 0:
            obj_splat_lists[sl].append(si)

    # Step 2 & 3: Extract submeshes, apply cuBLAS fallback if needed, and bottom-cap grounded objs
    sub_verts: list[np.ndarray] = []
    sub_faces: list[np.ndarray] = []
    raw_tris_list: list[int] = []
    areas_list: list[float] = []
    crease_ratios_list: list[float] = []
    is_capped_list: list[bool] = []
    cap_tris_list: list[int] = []
    used_fallback_list: list[bool] = []

    for i, obj in enumerate(manifest_objs):
        oid = int(obj["object_id"])
        tier = str(obj["elevation_tier"])
        splat_count = int(obj["splat_count"])
        f_idx = np.asarray(obj_raw_face_lists[i], dtype=np.int32)

        if len(f_idx) > 0:
            f_sub_raw = faces_raw[f_idx]
            used_v, inv = np.unique(f_sub_raw.ravel(), return_inverse=True)
            v_obj = verts_raw[used_v].astype(np.float32)
            f_obj = inv.reshape(-1, 3).astype(np.int32)
            v_obj, f_obj = clean_indexed_mesh(v_obj, f_obj)
        else:
            v_obj = np.zeros((0, 3), dtype=np.float32)
            f_obj = np.zeros((0, 3), dtype=np.int32)

        used_fb = False
        if len(f_obj) < 12 and splat_count >= 20 and len(obj_splat_lists[i]) > 0:
            s_idx = np.asarray(obj_splat_lists[i], dtype=np.int32)
            fb_v, fb_f = synthesize_local_fallback_mesh(
                splat_xyz[s_idx],
                splat_scales[s_idx],
                splat_quats[s_idx],
                splat_op_logit[s_idx],
                voxel_size=voxel_size,
                device=device,
                grid_res=24,
                tile=24,
                chunk=512,
            )
            if len(fb_f) > len(f_obj):
                v_obj, f_obj = fb_v, fb_f
                used_fb = True

        is_capped = False
        cap_tris = 0
        if oid > 0 and tier == "grounded" and len(f_obj) > 0:
            v_obj, f_obj, is_capped, cap_tris = close_bottom_caps_for_grounded_object(
                v_obj,
                f_obj,
                R_align=R_align,
                support_plane_normal_yup=n_sup_yup,
                support_plane_d_yup=d_sup_yup,
                h_cut=h_cut,
                voxel_size=voxel_size,
            )

        _, _, f_areas = compute_face_geometry(v_obj, f_obj) if len(f_obj) > 0 else (None, None, np.zeros(0))
        area_w = float(np.sum(f_areas))
        c_ratio = (
            float(obj_edge_sharp[i]) / float(obj_edge_total[i])
            if (not used_fb and obj_edge_total[i] > 0)
            else 0.0
        )

        sub_verts.append(v_obj)
        sub_faces.append(f_obj)
        raw_tris_list.append(int(len(f_obj)))
        areas_list.append(area_w)
        crease_ratios_list.append(c_ratio)
        is_capped_list.append(is_capped)
        cap_tris_list.append(int(cap_tris))
        used_fallback_list.append(used_fb)

    # Step 4: Planar-aware QEM decimation
    targets = allocate_qem_targets(
        object_ids=obj_ids_list,
        raw_tris=raw_tris_list,
        areas=areas_list,
        sharp_crease_ratios=crease_ratios_list,
        scene_target_tris=scene_target_tris,
    )

    # Step 5: Decimate & tri-to-quad pairing per object, then pack globally
    all_verts: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    all_face_oid: list[np.ndarray] = []
    all_edge_mask: list[np.ndarray] = []
    all_quads: list[np.ndarray] = []
    all_quad_oid: list[np.ndarray] = []
    all_res_tris: list[np.ndarray] = []
    all_restri_oid: list[np.ndarray] = []

    obj_vert_offsets = np.zeros(K + 1, dtype=np.int32)
    obj_face_offsets = np.zeros(K + 1, dtype=np.int32)
    obj_quad_offsets = np.zeros(K + 1, dtype=np.int32)
    obj_restri_offsets = np.zeros(K + 1, dtype=np.int32)

    v_cursor = 0
    f_cursor = 0
    q_cursor = 0
    r_cursor = 0
    obj_stats: list[dict[str, Any]] = []

    for i, obj in enumerate(manifest_objs):
        oid = int(obj["object_id"])
        v_dec, f_dec = decimate_submesh_qem(sub_verts[i], sub_faces[i], targets[i])
        edge_mask, quads_loc, res_tris_loc, _ = tri_to_quad_remesh(v_dec, f_dec)

        nv = int(len(v_dec))
        nf = int(len(f_dec))
        nq = int(len(quads_loc))
        nr = int(len(res_tris_loc))

        if nv > 0 and nf > 0:
            all_verts.append(v_dec.astype(np.float32))
            all_faces.append(f_dec.astype(np.int32) + v_cursor)
            all_face_oid.append(np.full(nf, oid, dtype=np.int32))
            all_edge_mask.append(edge_mask.astype(np.uint8))
            if nq > 0:
                all_quads.append(quads_loc.astype(np.int32) + v_cursor)
                all_quad_oid.append(np.full(nq, oid, dtype=np.int32))
            if nr > 0:
                all_res_tris.append(res_tris_loc.astype(np.int32) + v_cursor)
                all_restri_oid.append(np.full(nr, oid, dtype=np.int32))
            v_cursor += nv
            f_cursor += nf
            q_cursor += nq
            r_cursor += nr

        obj_vert_offsets[i + 1] = v_cursor
        obj_face_offsets[i + 1] = f_cursor
        obj_quad_offsets[i + 1] = q_cursor
        obj_restri_offsets[i + 1] = r_cursor

        q_pct = (100.0 * (2 * nq) / nf) if nf > 0 else 0.0
        obj_stats.append(
            {
                "object_id": oid,
                "label": str(obj["label"]),
                "elevation_tier": str(obj["elevation_tier"]),
                "splat_count": int(obj["splat_count"]),
                "raw_tris": int(raw_tris_list[i]),
                "decimated_tris": nf,
                "quads": nq,
                "res_tris": nr,
                "quad_face_pct": round(q_pct, 4),
                "is_bottom_capped": bool(is_capped_list[i]),
                "bottom_cap_tris": int(cap_tris_list[i]),
                "used_local_fallback": bool(used_fallback_list[i]),
                "area_world": round(float(areas_list[i]), 8),
                "sharp_crease_ratio": round(float(crease_ratios_list[i]), 6),
            }
        )

    verts_out = np.vstack(all_verts).astype(np.float32) if all_verts else np.zeros((0, 3), dtype=np.float32)
    faces_out = np.vstack(all_faces).astype(np.int32) if all_faces else np.zeros((0, 3), dtype=np.int32)
    face_oid_out = np.concatenate(all_face_oid).astype(np.int32) if all_face_oid else np.zeros((0,), dtype=np.int32)
    edge_mask_out = np.vstack(all_edge_mask).astype(np.uint8) if all_edge_mask else np.zeros((0, 3), dtype=np.uint8)
    quads_out = np.vstack(all_quads).astype(np.int32) if all_quads else np.zeros((0, 4), dtype=np.int32)
    quad_oid_out = np.concatenate(all_quad_oid).astype(np.int32) if all_quad_oid else np.zeros((0,), dtype=np.int32)
    res_tris_out = np.vstack(all_res_tris).astype(np.int32) if all_res_tris else np.zeros((0, 3), dtype=np.int32)
    restri_oid_out = np.concatenate(all_restri_oid).astype(np.int32) if all_restri_oid else np.zeros((0,), dtype=np.int32)

    assert 2 * len(quads_out) + len(res_tris_out) == len(faces_out)

    obj_ids_arr = np.asarray(obj_ids_list, dtype=np.int32)
    obj_labels_arr = np.asarray([str(o["label"])[:64] for o in manifest_objs], dtype="<U64")
    obj_tiers_arr = np.asarray(
        [TIER_NAME_TO_INT[str(o["elevation_tier"])] for o in manifest_objs], dtype=np.int32
    )
    obj_bottom_capped_arr = np.asarray([1 if c else 0 for c in is_capped_list], dtype=np.uint8)
    obj_used_fallback_arr = np.asarray([1 if fb else 0 for fb in used_fallback_list], dtype=np.uint8)

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz_path,
        verts_world=verts_out,
        faces=faces_out,
        face_obj_id=face_oid_out,
        tri_quad_edge_mask=edge_mask_out,
        quad_indices=quads_out,
        quad_obj_id=quad_oid_out,
        res_tri_indices=res_tris_out,
        res_tri_obj_id=restri_oid_out,
        obj_ids=obj_ids_arr,
        obj_labels=obj_labels_arr,
        obj_tiers=obj_tiers_arr,
        obj_vert_offsets=obj_vert_offsets,
        obj_face_offsets=obj_face_offsets,
        obj_quad_offsets=obj_quad_offsets,
        obj_restri_offsets=obj_restri_offsets,
        obj_bottom_capped=obj_bottom_capped_arr,
        obj_used_fallback=obj_used_fallback_arr,
    )

    elapsed_s = time.perf_counter() - t0
    total_raw = sum(raw_tris_list)
    total_dec = int(len(faces_out))
    total_q = int(len(quads_out))
    total_r = int(len(res_tris_out))
    summary = {
        "total_objects_input": int(K),
        "objects_with_mesh": int(sum(1 for s in obj_stats if s["decimated_tris"] > 0)),
        "total_raw_tris": int(total_raw),
        "total_decimated_tris": int(total_dec),
        "total_quads": int(total_q),
        "total_res_tris": int(total_r),
        "quad_face_pct": round((100.0 * (2 * total_q) / total_dec) if total_dec > 0 else 0.0, 4),
        "bottom_capped_count": int(sum(1 for c in is_capped_list if c)),
        "total_bottom_cap_tris": int(sum(cap_tris_list)),
        "fallback_count": int(sum(1 for fb in used_fallback_list if fb)),
        "elapsed_s": round(elapsed_s, 4),
    }

    stats_payload = {"summary": summary, "objects": obj_stats}
    out_stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_stats_path, "w", encoding="utf-8") as f:
        json.dump(stats_payload, f, indent=2)

    return stats_payload


# ---------------------------------------------------------------------------
# Mandatory --self-test
# ---------------------------------------------------------------------------
def _make_subdivided_box(
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    n_sub: tuple[int, int, int],
    skip_bottom: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build an outward-oriented triangulated box (optionally open-bottom)."""
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    nx, ny, nz = n_sub

    verts: list[list[float]] = []
    faces: list[list[int]] = []

    def add_grid_face(
        origin: np.ndarray,
        du: np.ndarray,
        dv: np.ndarray,
        nu: int,
        nv: int,
        flip: bool = False,
    ) -> None:
        base = len(verts)
        for iu in range(nu + 1):
            for iv in range(nv + 1):
                p = origin + (iu / nu) * du + (iv / nv) * dv
                verts.append([float(p[0]), float(p[1]), float(p[2])])
        for iu in range(nu):
            for iv in range(nv):
                a = base + iu * (nv + 1) + iv
                b = base + (iu + 1) * (nv + 1) + iv
                c = base + (iu + 1) * (nv + 1) + (iv + 1)
                d = base + iu * (nv + 1) + (iv + 1)
                if not flip:
                    faces.append([a, b, c])
                    faces.append([a, c, d])
                else:
                    faces.append([a, c, b])
                    faces.append([a, d, c])

    dx = np.array([x1 - x0, 0.0, 0.0])
    dy = np.array([0.0, y1 - y0, 0.0])
    dz = np.array([0.0, 0.0, z1 - z0])

    # +Z top (normal +Z)
    add_grid_face(np.array([x0, y0, z1]), dx, dy, nx, ny, flip=False)
    # -Z bottom (normal -Z)
    if not skip_bottom:
        add_grid_face(np.array([x0, y0, z0]), dx, dy, nx, ny, flip=True)
    # +Y front (normal +Y)
    add_grid_face(np.array([x0, y1, z0]), dx, dz, nx, nz, flip=True)
    # -Y back (normal -Y)
    add_grid_face(np.array([x0, y0, z0]), dx, dz, nx, nz, flip=False)
    # +X right (normal +X)
    add_grid_face(np.array([x1, y0, z0]), dy, dz, ny, nz, flip=False)
    # -X left (normal -X)
    add_grid_face(np.array([x0, y0, z0]), dy, dz, ny, nz, flip=True)

    v_arr = np.asarray(verts, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    # Merge seam vertices between faces so interior edges are manifold
    rounded = np.round(v_arr.astype(np.float64), 6)
    _, uniq_idx, inv = np.unique(rounded, axis=0, return_index=True, return_inverse=True)
    v_merged = v_arr[uniq_idx]
    f_merged = inv[f_arr].astype(np.int32)
    return v_merged, f_merged


def _build_interior_edge_info(
    verts: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, fn, _ = compute_face_geometry(verts, faces)
    edge_map: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(faces):
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            key = (u, v) if u < v else (v, u)
            edge_map[key].append(fi)
    ie, ief, ezc = [], [], []
    for (u, v), flist in edge_map.items():
        if len(flist) == 2:
            f0, f1 = flist
            ie.append([u, v])
            ief.append([f0, f1])
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(fn[f0], fn[f1]))))))
            ezc.append(1.0 if ang >= 35.0 else 0.0)
    return (
        np.asarray(ie, dtype=np.int32),
        np.asarray(ief, dtype=np.int32),
        np.asarray(ezc, dtype=np.float32),
    )


def run_self_test(device: str = "cuda") -> None:
    print("[SELF-TEST] Starting Stage 5 Module 2 self-test...")

    # 1. Verify Coordinate & Plane Math identities explicitly
    rng = np.random.default_rng(42)
    # Use a realistic COLMAP->Y-up rotation matrix (X->X, Z->Y, -Y->Z with small tilt)
    theta = 0.02
    R_align = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.sin(theta), math.cos(theta)],
            [0.0, -math.cos(theta), math.sin(theta)],
        ],
        dtype=np.float64,
    )
    n_sup_yup = np.array([-0.01, 0.9998, 0.017], dtype=np.float64)
    n_sup_yup /= np.linalg.norm(n_sup_yup)
    d_sup_yup = 0.00837
    pts_w = rng.uniform(-0.4, 0.4, size=(64, 3))
    pts_yup = pts_w @ R_align.T
    h_yup = pts_yup @ n_sup_yup + d_sup_yup
    n_sup_w = support_normal_world(R_align, n_sup_yup)
    h_world_equiv = pts_w @ n_sup_w + d_sup_yup
    max_h_err = float(np.max(np.abs(h_yup - h_world_equiv)))
    assert max_h_err < 1e-12, f"Plane math mismatch: {max_h_err}"
    print(f"[SELF-TEST] Coordinate/plane identity verified (max error = {max_h_err:.3e})")

    # For simple synthetic geometry test, set R_align so world +Z is up (+Y in Y-up)
    R_test = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64
    )
    n_yup_test = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    d_yup_test = 0.0
    voxel_size = 0.005
    h_cut = 0.004
    r_conn = 0.004
    D_xz = 1.0

    # Build synthetic scene:
    # obj 0: support slab [-0.4,-0.4,-0.04] to [0.4,0.4,0.0]
    v0, f0 = _make_subdivided_box((-0.4, -0.4, -0.04), (0.4, 0.4, 0.0), (10, 10, 2), skip_bottom=False)
    # obj 1: grounded open-bottom box [0.05, 0.05, 0.0] to [0.25, 0.25, 0.20] (high subdiv so pyfqmr runs!)
    v1, f1 = _make_subdivided_box((0.05, 0.05, 0.0), (0.25, 0.25, 0.20), (26, 26, 26), skip_bottom=True)
    # obj 2: elevated cube [-0.25, -0.25, 0.12] to [-0.10, -0.10, 0.27]
    v2, f2 = _make_subdivided_box((-0.25, -0.25, 0.12), (-0.10, -0.10, 0.27), (6, 6, 6), skip_bottom=False)
    # obj 3: tiny 30-splat pole (no mesh triangles in raw DCA mesh -> triggers cuBLAS fallback!)

    verts_all = np.vstack([v0, v1, v2]).astype(np.float32)
    faces_all = np.vstack([f0, f1 + len(v0), f2 + len(v0) + len(v1)]).astype(np.int32)
    _, fn_all, _ = compute_face_geometry(verts_all, faces_all)
    ie_all, ief_all, ezc_all = _build_interior_edge_info(verts_all, faces_all)

    # Generate dense splats on surfaces of obj 0, 1, 2 + 30 splats for tiny pole obj 3
    def sample_splats(v_box: np.ndarray, f_box: np.ndarray, count: int, oid: int):
        fc, _, fa = compute_face_geometry(v_box, f_box)
        probs = fa / np.sum(fa)
        chosen = rng.choice(len(f_box), size=count, p=probs)
        bary = rng.dirichlet([1.0, 1.0, 1.0], size=count)
        pts = (
            bary[:, 0:1] * v_box[f_box[chosen, 0]]
            + bary[:, 1:2] * v_box[f_box[chosen, 1]]
            + bary[:, 2:3] * v_box[f_box[chosen, 2]]
        ).astype(np.float32)
        oids = np.full(count, oid, dtype=np.int32)
        return pts, oids

    p0, id0 = sample_splats(v0, f0, 1200, 0)
    p1, id1 = sample_splats(v1, f1, 1500, 1)
    p2, id2 = sample_splats(v2, f2, 600, 2)
    # Tiny 30-splat pole at (-0.20, 0.20, 0.01..0.11)
    pole_z = np.linspace(0.01, 0.11, 30, dtype=np.float32)
    p3 = np.stack(
        [
            np.full(30, -0.20, dtype=np.float32) + rng.normal(0, 0.002, 30).astype(np.float32),
            np.full(30, 0.20, dtype=np.float32) + rng.normal(0, 0.002, 30).astype(np.float32),
            pole_z,
        ],
        axis=1,
    )
    id3 = np.full(30, 3, dtype=np.int32)

    splat_xyz = np.vstack([p0, p1, p2, p3]).astype(np.float32)
    splat_oids = np.concatenate([id0, id1, id2, id3]).astype(np.int32)
    N_sp = len(splat_xyz)
    splat_scales = np.full((N_sp, 3), 0.004, dtype=np.float32)
    splat_scales[splat_oids == 3] = 0.006
    splat_quats = np.zeros((N_sp, 4), dtype=np.float32)
    splat_quats[:, 0] = 1.0
    splat_op_logit = np.full(N_sp, 3.0, dtype=np.float32)  # sigmoid ~ 0.95

    manifest = {
        "objects": [
            {"object_id": 0, "label": "obj_000_base_support", "elevation_tier": "support", "splat_count": len(p0)},
            {"object_id": 1, "label": "obj_001", "elevation_tier": "grounded", "splat_count": len(p1)},
            {"object_id": 2, "label": "obj_002", "elevation_tier": "elevated", "splat_count": len(p2)},
            {"object_id": 3, "label": "obj_003", "elevation_tier": "grounded", "splat_count": len(p3)},
        ]
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        raw_path = tmp / "raw_dca_scene_mesh.npz"
        splats_path = tmp / "city_segmented_splats.npz"
        manifest_path = tmp / "objects_manifest.json"
        out_npz = tmp / "modular_objects_mesh.npz"
        out_stats = tmp / "step2_modular_qem_stats.json"

        np.savez_compressed(
            raw_path,
            verts_world=verts_all,
            faces=faces_all,
            face_normals_dca=fn_all.astype(np.float32),
            interior_edges=ie_all,
            interior_edge_faces=ief_all,
            edge_z_crease=ezc_all,
            voxel_size=np.float32(voxel_size),
            grid_shape=np.array([128, 128, 64], dtype=np.int32),
            bbox_world_min=verts_all.min(axis=0),
            bbox_world_max=verts_all.max(axis=0),
        )
        np.savez_compressed(
            splats_path,
            xyz=splat_xyz,
            scales=splat_scales,
            quats_wxyz=splat_quats,
            opacity_logit=splat_op_logit,
            object_ids=splat_oids,
            support_plane_normal_yup=n_yup_test.astype(np.float32),
            support_plane_d_yup=np.float32(d_yup_test),
            h_cut=np.float32(h_cut),
            r_conn=np.float32(r_conn),
            R_align=R_test.astype(np.float32),
            scene_center_world=np.zeros(3, dtype=np.float32),
            norm_scale=np.float32(1.0),
            D_xz=np.float32(D_xz),
        )
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f)

        stats = run_stage5_modular_split_cap_qem(
            raw_mesh_path=raw_path,
            splats_path=splats_path,
            manifest_path=manifest_path,
            out_npz_path=out_npz,
            out_stats_path=out_stats,
            device=device,
            scene_target_tris=110_000,
        )

        # Verify output schema & invariants
        with np.load(out_npz) as out:
            expected_keys = {
                "verts_world",
                "faces",
                "face_obj_id",
                "tri_quad_edge_mask",
                "quad_indices",
                "quad_obj_id",
                "res_tri_indices",
                "res_tri_obj_id",
                "obj_ids",
                "obj_labels",
                "obj_tiers",
                "obj_vert_offsets",
                "obj_face_offsets",
                "obj_quad_offsets",
                "obj_restri_offsets",
                "obj_bottom_capped",
                "obj_used_fallback",
            }
            assert set(out.files) == expected_keys, f"Unexpected npz keys: {set(out.files) ^ expected_keys}"

            F_out = len(out["faces"])
            Q_out = len(out["quad_indices"])
            R_out = len(out["res_tri_indices"])
            assert 2 * Q_out + R_out == F_out, f"2*Q + R != F ({2*Q_out} + {R_out} != {F_out})"
            assert out["tri_quad_edge_mask"].shape == (F_out, 3)
            assert out["tri_quad_edge_mask"].dtype == np.uint8
            assert set(np.unique(out["tri_quad_edge_mask"]).tolist()).issubset({0, 1})
            assert int(np.count_nonzero(out["tri_quad_edge_mask"] == 0)) == 2 * Q_out

            # Check object 1 (open-bottom high-res box): bottom capped AND pyfqmr decimated!
            o1 = stats["objects"][1]
            assert o1["is_bottom_capped"] is True and o1["bottom_cap_tris"] > 0, f"obj 1 not capped: {o1}"
            assert o1["decimated_tris"] < o1["raw_tris"], f"obj 1 not decimated: {o1}"
            # Check obj 1 watertightness (0 open boundary edges after bottom cap!)
            f1_slice = out["faces"][out["obj_face_offsets"][1] : out["obj_face_offsets"][2]]
            e1 = np.concatenate([f1_slice[:, [0, 1]], f1_slice[:, [1, 2]], f1_slice[:, [2, 0]]], axis=0)
            _, e1_counts = np.unique(np.sort(e1, axis=1), axis=0, return_counts=True)
            assert int(np.count_nonzero(e1_counts == 1)) == 0, f"obj 1 still has {np.count_nonzero(e1_counts==1)} open boundary edges!"

            # Check object 3 (tiny 30-splat pole): cuBLAS torch.bmm fallback triggered & closed!
            o3 = stats["objects"][3]
            assert o3["used_local_fallback"] is True and o3["decimated_tris"] > 0, f"obj 3 fallback failed: {o3}"
            f3_slice = out["faces"][out["obj_face_offsets"][3] : out["obj_face_offsets"][4]]
            e3 = np.concatenate([f3_slice[:, [0, 1]], f3_slice[:, [1, 2]], f3_slice[:, [2, 0]]], axis=0)
            _, e3_counts = np.unique(np.sort(e3, axis=1), axis=0, return_counts=True)
            assert int(np.count_nonzero(e3_counts == 1)) == 0, "obj 3 fallback mesh is not closed!"

            # Check quad face percentage > 50%
            q_pct = stats["summary"]["quad_face_pct"]
            assert q_pct > 50.0, f"quad_face_pct too low: {q_pct}"

        print("[SELF-TEST] Summary:", json.dumps(stats["summary"], indent=2))
        print("[SELF-TEST] Per-object:")
        for o in stats["objects"]:
            print(" ", o)
        print("[SELF-TEST] ALL CHECKS PASSED!")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 5 Module 2: Modular Split, Bottom-Cap, QEM, Tri-to-Quad")
    p.add_argument("--stage5-dir", type=Path, default=DEFAULT_STAGE5_DIR)
    p.add_argument("--stage4-dir", type=Path, default=DEFAULT_STAGE4_DIR)
    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--target-tris", type=int, default=110_000)
    p.add_argument("--self-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test(device=args.device)
        return

    raw_mesh = args.stage5_dir / "intermediate" / "raw_dca_scene_mesh.npz"
    splats = args.stage4_dir / "city_segmented_splats.npz"
    manifest = args.stage4_dir / "objects_manifest.json"
    out_npz = args.stage5_dir / "intermediate" / "modular_objects_mesh.npz"
    out_stats = args.stage5_dir / "intermediate" / "step2_modular_qem_stats.json"

    stats = run_stage5_modular_split_cap_qem(
        raw_mesh_path=raw_mesh,
        splats_path=splats,
        manifest_path=manifest,
        out_npz_path=out_npz,
        out_stats_path=out_stats,
        device=args.device,
        scene_target_tris=args.target_tris,
    )
    print(json.dumps(stats["summary"], indent=2))


if __name__ == "__main__":
    main()
