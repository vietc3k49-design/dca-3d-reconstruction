#!/usr/bin/env python3
"""
Experiment 2: RGB-Guided Planar Facet Segmentation + 3DGS-Anchored Plane Projection
+ Interior-Priority Watertight Planar QEM Simplification.

Public entrypoint:
    run_rgb_planar_post(cleaned_npz, splats_npz, train_meta, device, out_dir, target_faces=30000)

Pipeline:
    1. Load cleaned watertight mesh, CoMe 3DGS splats, 18 training RGBA views,
       3DGS multi-view depths, and camera poses.
    2. Stage A (RGB-Guided Paper 3 DCA):
       - Run Stage 2A Paper 3 DCA (`outer_dca_iters=12, n_outer_passes=6, taubin_iters=2`).
       - Compute bidirectional 3DGS<->Mesh signals & per-edge RGB crease scores.
       - Refine `dca_face_normals` and `crease_z` with RGB-modulated `s_e`
         (verifying `dc_identity_error < 1e-12` and `dc_monotonic_verified == True`).
    3. Stage B (2D RGB + DCA-Normal Planar Facet Segmentation & 3DGS-Anchored Plane Fit):
       - Reserve facet 0 for the flat base cap (`n=[0,0,-1], d=-z_base`).
       - BFS region growing on non-base, non-twig faces joining edge `(f+, f-)` iff:
         angle < 16 deg, `||rgb_mean[f+] - rgb_mean[f-]|| < 0.09` (if both seen;
         fallback angle < 12 deg if unseen), `rgb_edge_score < 0.45`, `crease_z < 0.5`.
       - 4 VSA/Lloyd refinement iterations with combined normal + plane distance + RGB cost.
       - Absorb small planar patches (< 18 faces) into best compatible neighbor.
       - Agglomerative global merging of adjacent facets (`angle < 13 deg`,
         `||rgb_a - rgb_b|| < 0.08`, mutual plane RMS `< 0.008 * bbox_diag`).
       - Compact facet labels and fit ONE shared Huber PCA plane per surviving facet over
         the combined weighted point cloud `[face_centroids, rev_anchor_pos]`.
    4. Stage C (Seam Straightening + Strong QEF Plane Projection).
    5. Stage D (Interior-Priority Watertight Planar QEM + Facet-Sharp DCA Normals)
       with strict `0/0` watertightness, 1 connected component, and 0 face flips.
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from collections import deque
import heapq
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
STAGE3_DIR = SCRIPT_DIR.parent
EXP1_DIR = STAGE3_DIR / "exp1_bijective_rgb"
V4_DIR = STAGE3_DIR / "stage3_v4_planar"

for _p in (STAGE3_DIR, EXP1_DIR, V4_DIR):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

from s3_02_extract_mt_vs_tsdf import load_come_splats, render_multiview_depths_mixed_res
import s3_03_paper3_dca_clay as clay
from exp1_bijection_rgb import (
    compute_bidirectional_signals_gpu,
    compute_edge_rgb_scores,
    load_train_18_rgba_views,
)
import s3_v4_02_global_planar as v4_planar


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _ensure_views_alphas_dil(views_18: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Ensure `views_18['alphas_dil']` exists for `render_multiview_depths_mixed_res`."""
    if "alphas_dil" not in views_18 or len(views_18["alphas_dil"]) != int(views_18["n_views"]):
        dil_list: list[torch.Tensor] = []
        for a_t in views_18["alphas_raw"]:
            a_g = a_t.to(device=device, dtype=torch.float32)
            a_dil = F.max_pool2d(a_g[None, None, :, :], kernel_size=3, stride=1, padding=1)[0, 0]
            dil_list.append(a_dil)
        views_18["alphas_dil"] = dil_list
    return views_18


def _compute_facet_rgb_stats(
    facet_ids: np.ndarray,
    n_facets: int,
    face_areas: np.ndarray,
    rgb_mean: np.ndarray,
    rgb_seen: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute area-weighted mean RGB and observation flag per facet."""
    facet_rgb = np.zeros((n_facets, 3), dtype=np.float64)
    facet_has_rgb = np.zeros((n_facets,), dtype=bool)
    if n_facets <= 0 or len(facet_ids) == 0:
        return facet_rgb, facet_has_rgb

    valid = (facet_ids >= 0) & rgb_seen
    if not np.any(valid):
        return facet_rgb, facet_has_rgb

    idx = np.flatnonzero(valid)
    lbl = facet_ids[idx]
    w = face_areas[idx].astype(np.float64)
    w_sum = np.bincount(lbl, weights=w, minlength=n_facets)
    for c in range(3):
        c_sum = np.bincount(lbl, weights=w * rgb_mean[idx, c].astype(np.float64), minlength=n_facets)
        facet_rgb[:, c] = np.where(w_sum > 1e-15, c_sum / np.maximum(w_sum, 1e-15), 0.0)
    facet_has_rgb = w_sum > 1e-15
    return facet_rgb, facet_has_rgb


def _refine_dca_with_rgb_edges_gpu(
    verts_2a: np.ndarray,
    faces_2a: np.ndarray,
    edges_2a: np.ndarray,
    fa_pairs: np.ndarray,
    come_splats: dict[str, Any],
    rgb_edge_score: np.ndarray,
    z_base: float | None,
    device: torch.device,
    outer_dca_iters: int = 12,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Re-solve Paper 3 Normal-Crease DCA on `(verts_2a, faces_2a)` with RGB-modulated
    per-edge angular scale `s_e` (tighter `s_e` across high RGB edges to sharpen creases,
    slightly relaxed `s_e` across uniform-color interiors to flatten orange-peel bumps).
    """
    n_e = int(len(edges_2a))
    n_f = int(len(faces_2a))

    splat_xyz = come_splats["xyz"]
    splat_conf = come_splats["conf_tilde"]
    splat_scales = come_splats.get("scales", None)
    _, w_face_splat, _ = clay._compute_adaptive_confidence_from_splats(
        verts=verts_2a,
        faces=faces_2a,
        splat_xyz=splat_xyz,
        splat_conf=splat_conf,
        splat_scales=splat_scales,
    )
    edge_len_np, col_pairs_np, col_w_np = clay.build_collinear_edge_graph(
        verts_2a, edges_2a, cos_thresh=0.80
    )

    V_t = torch.from_numpy(np.ascontiguousarray(verts_2a, dtype=np.float32)).to(device)
    F_t = torch.from_numpy(np.ascontiguousarray(faces_2a, dtype=np.int64)).to(device)
    fp_t = (
        torch.from_numpy(np.ascontiguousarray(fa_pairs[:, 0], dtype=np.int64)).to(device)
        if n_e > 0
        else torch.zeros((0,), dtype=torch.long, device=device)
    )
    fm_t = (
        torch.from_numpy(np.ascontiguousarray(fa_pairs[:, 1], dtype=np.int64)).to(device)
        if n_e > 0
        else torch.zeros((0,), dtype=torch.long, device=device)
    )

    N0_raw_t, face_areas_t = clay._compute_face_normals_and_areas_gpu(V_t, F_t)
    mean_area = max(float(face_areas_t.mean().item()), 1e-12)
    face_areas_norm = face_areas_t / mean_area

    if n_e > 0:
        med_len = max(float(np.median(edge_len_np)), 1e-12)
        edge_len_norm = torch.from_numpy(
            np.ascontiguousarray(edge_len_np / med_len, dtype=np.float32)
        ).to(device)
    else:
        edge_len_norm = torch.zeros((0,), dtype=torch.float32, device=device)

    w_fid_t = torch.from_numpy(np.ascontiguousarray(w_face_splat, dtype=np.float32)).to(device)
    col_e1_t = torch.from_numpy(np.ascontiguousarray(col_pairs_np[:, 0], dtype=np.int64)).to(device)
    col_e2_t = torch.from_numpy(np.ascontiguousarray(col_pairs_np[:, 1], dtype=np.int64)).to(device)
    col_w_raw_t = torch.from_numpy(np.ascontiguousarray(col_w_np, dtype=np.float32)).to(device)

    w_edge_sec8, s_e_sec8, col_w_sec8, sec8_stats = clay._compute_edge_length_normalized_weights(
        edge_len_norm=edge_len_norm,
        face_areas_norm=face_areas_norm,
        f_plus=fp_t,
        f_minus=fm_t,
        col_e1=col_e1_t,
        col_e2=col_e2_t,
        col_w=col_w_raw_t,
        s_e_base=0.42,
    )

    if n_e > 0:
        rgb_e_t = torch.from_numpy(np.ascontiguousarray(rgb_edge_score, dtype=np.float32)).to(device)
        rgb_e_t = rgb_e_t.clamp(0.0, 1.0)
        # Modulate s_e: uniform color (rgb=0) -> 1.10x smoother; strong RGB edge (rgb=1) -> 0.45x sharper crease
        s_e_rgb = (s_e_sec8 * (1.10 - 0.65 * rgb_e_t).clamp(min=0.38, max=1.15)).to(torch.float32)
    else:
        s_e_rgb = s_e_sec8

    N0_guided_t = clay.compute_multi_ring_guided_normals(
        N0_raw_t, face_areas_norm, fp_t, fm_t, n_passes=2, sigma_cos=0.13
    )

    N_star_t, z_star_t, dca_diag = clay.solve_paper3_dca_normals_and_creases_gpu(
        N0_raw=N0_raw_t,
        N0_guided=N0_guided_t,
        face_areas=face_areas_norm,
        w_fid_face=w_fid_t,
        f_plus=fp_t,
        f_minus=fm_t,
        edge_len=edge_len_norm,
        w_edge=w_edge_sec8,
        s_e=s_e_rgb,
        col_e1=col_e1_t,
        col_e2=col_e2_t,
        col_w=col_w_sec8,
        lam=4.60,
        beta=3.90,
        eta=0.40,
        gamma=0.30,
        huber_delta=0.22,
        outer_dca_iters=int(outer_dca_iters),
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    dc_err = float(dca_diag["dc_identity_error"])
    dc_mono = bool(dca_diag["dc_monotonic_verified"])
    if not (dc_err < 1e-12 and dc_mono):
        raise AssertionError(
            f"RGB-guided Paper 3 DCA failed DC verification: "
            f"dc_identity_error={dc_err:.3e}, dc_monotonic_verified={dc_mono}"
        )

    dca_normals = clay._safe_unit_normals_np(N_star_t.cpu().numpy().astype(np.float32))
    crease_z = z_star_t.cpu().numpy().astype(np.float32)

    # Lock base cap normals to exact [0, 0, -1]
    if z_base is not None and math.isfinite(float(z_base)) and n_f > 0:
        fn_geo, _ = clay._compute_face_normals_np(verts_2a, faces_2a)
        z_span = max(float(verts_2a[:, 2].max() - verts_2a[:, 2].min()), 1e-6)
        fc_z = verts_2a[faces_2a, 2].mean(axis=1)
        all_on_base = np.all(
            np.abs(verts_2a[faces_2a, 2] - float(z_base)) <= max(1.5e-3 * z_span, 5e-4),
            axis=1,
        )
        is_cap = all_on_base | ((fc_z <= float(z_base) + 0.015 * z_span) & (fn_geo[:, 2] < -0.65))
        if np.any(is_cap):
            dca_normals[is_cap] = np.array([0.0, 0.0, -1.0], dtype=np.float32)

    s_e_rgb_min = float(s_e_rgb.min().item()) if n_e > 0 else 0.42
    s_e_rgb_max = float(s_e_rgb.max().item()) if n_e > 0 else 0.42

    del (
        V_t, F_t, fp_t, fm_t, N0_raw_t, face_areas_t, face_areas_norm, edge_len_norm,
        w_fid_t, col_e1_t, col_e2_t, col_w_raw_t, w_edge_sec8, s_e_sec8, col_w_sec8,
        s_e_rgb, N0_guided_t, N_star_t, z_star_t,
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()

    diag_summary = {
        "dc_identity_error": dc_err,
        "dc_monotonic_verified": dc_mono,
        "crease_edges_ge_05": int(np.count_nonzero(crease_z >= 0.5)),
        "s_e_rgb_min": round(s_e_rgb_min, 4),
        "s_e_rgb_max": round(s_e_rgb_max, 4),
        "sec8_stats": sec8_stats,
    }
    return dca_normals, crease_z, diag_summary


# ---------------------------------------------------------------------------
# Stage B: 2D RGB + DCA-Normal Planar Facet Segmentation & 3DGS-Anchored Fit
# ---------------------------------------------------------------------------


def _run_stage_b_rgb_planar_segmentation(
    verts: np.ndarray,
    faces: np.ndarray,
    dca_normals: np.ndarray,
    fa_pairs: np.ndarray,
    crease_z: np.ndarray,
    rgb_edge_score: np.ndarray,
    bidir: dict[str, Any],
    z_base: float | None,
) -> dict[str, Any]:
    """
    Stage B:
      1. Detect base cap (reserved facet 0) and thin-twig protected faces.
      2. BFS region growing using DCA normals + 2D RGB mean + RGB edge score + crease_z.
      3. 4 VSA/Lloyd refinement iterations with combined normal + plane distance + RGB affinity.
      4. Absorb small planar patches (< 18 faces) into best neighbor matching RGB & plane.
      5. Agglomerative global merging of adjacent facets (`angle < 13 deg`,
         `||rgb_a - rgb_b|| < 0.08`, mutual plane RMS `< 0.008 * bbox_diag`).
      6. Compact labels via `v4_planar._compact_facet_labels` and fit ONE shared
         3DGS-anchored Huber PCA plane per surviving facet over `[face_centroids, rev_anchor_pos]`.
    """
    t0 = time.perf_counter()
    n_v = int(len(verts))
    n_f = int(len(faces))
    bbox_diag = max(float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))), 1e-6)

    f_nbr, f_edge = v4_planar._build_face_adjacency(faces, n_v, fa_pairs)
    is_base_face, is_twig_protected, fn_geo, face_areas, face_centroids = (
        v4_planar._detect_base_cap_and_twig_masks(
            verts, faces, dca_normals, fa_pairs, f_nbr, f_edge, crease_z, z_base
        )
    )
    n_dca = clay._safe_unit_normals_np(dca_normals).astype(np.float64)
    total_area = max(float(np.sum(face_areas)), 1e-12)

    has_base_facet = bool(z_base is not None and math.isfinite(float(z_base)) and np.any(is_base_face))
    non_base_min_id = 1 if has_base_facet else 0
    eligible = (~is_base_face) & (~is_twig_protected) & (face_areas > 1e-12)

    rgb_mean = np.asarray(bidir["rgb_mean"], dtype=np.float64)
    rgb_obs = np.asarray(bidir["face_rgb_obs_count"], dtype=np.float64)
    rgb_seen = rgb_obs > 0.5
    rev_anchor_pos = np.asarray(bidir["rev_anchor_pos"], dtype=np.float64)
    rev_opac_support = np.clip(np.asarray(bidir["rev_opac_support"], dtype=np.float64), 0.0, 1.0)

    # ------------------------------------------------------------------
    # B-1: BFS Region Growing on non-base, non-twig faces
    # ------------------------------------------------------------------
    cos_16 = math.cos(math.radians(16.0))
    cos_12 = math.cos(math.radians(12.0))
    cos_cone = math.cos(math.radians(26.0))

    if len(fa_pairs) > 0:
        f0 = fa_pairs[:, 0]
        f1 = fa_pairs[:, 1]
        dots_e = np.sum(n_dca[f0] * n_dca[f1], axis=1)
        both_seen = rgb_seen[f0] & rgb_seen[f1]
        rgb_diff_e = np.linalg.norm(rgb_mean[f0] - rgb_mean[f1], axis=1)
        cond_seen = both_seen & (dots_e >= cos_16) & (rgb_diff_e < 0.09)
        cond_unseen = (~both_seen) & (dots_e >= cos_12)
        can_join_edge = (
            eligible[f0]
            & eligible[f1]
            & (crease_z < 0.5)
            & (rgb_edge_score < 0.45)
            & (cond_seen | cond_unseen)
        )
    else:
        can_join_edge = np.zeros((0,), dtype=bool)

    facet_ids = np.full(n_f, -1, dtype=np.int32)
    next_id = 0
    if has_base_facet:
        facet_ids[is_base_face] = 0
        next_id = 1

    visited = np.zeros(n_f, dtype=bool)
    visited[~eligible] = True

    elig_idx = np.flatnonzero(eligible)
    ordered_seeds = elig_idx[np.argsort(-face_areas[elig_idx], kind="mergesort")]

    for seed_raw in ordered_seeds:
        seed = int(seed_raw)
        if visited[seed]:
            continue
        visited[seed] = True
        patch = [seed]
        w_n = float(face_areas[seed])
        n_acc = n_dca[seed] * w_n
        if rgb_seen[seed]:
            w_rgb = w_n
            rgb_acc = rgb_mean[seed] * w_n
        else:
            w_rgb = 0.0
            rgb_acc = np.zeros(3, dtype=np.float64)

        q = deque([seed])
        while q:
            cur = q.popleft()
            n_len = float(np.linalg.norm(n_acc))
            n_mean = n_acc / n_len if n_len > 1e-12 else n_dca[cur]
            has_p_rgb = w_rgb > 1e-15
            rgb_p = rgb_acc / w_rgb if has_p_rgb else None

            for slot in range(3):
                nb = int(f_nbr[cur, slot])
                if nb < 0 or visited[nb]:
                    continue
                e_id = int(f_edge[cur, slot])
                if e_id < 0 or not can_join_edge[e_id]:
                    continue
                n_nb = n_dca[nb]
                if float(np.dot(n_mean, n_nb)) < cos_cone:
                    continue
                if has_p_rgb and rgb_seen[nb] and rgb_p is not None:
                    if float(np.linalg.norm(rgb_p - rgb_mean[nb])) >= 0.14:
                        continue
                visited[nb] = True
                patch.append(nb)
                w_nb = float(face_areas[nb])
                w_n += w_nb
                n_acc = n_acc + n_nb * w_nb
                if rgb_seen[nb]:
                    w_rgb += w_nb
                    rgb_acc = rgb_acc + rgb_mean[nb] * w_nb
                q.append(nb)

        if len(patch) >= 4:
            facet_ids[patch] = next_id
            next_id += 1

    n_facets = next_id
    n_initial_bfs_facets = n_facets

    # ------------------------------------------------------------------
    # B-2: 4 VSA / Lloyd Refinement Iterations (Normal + Plane Dist + RGB)
    # ------------------------------------------------------------------
    cos_admit_dca = math.cos(math.radians(22.0))
    cos_admit_geo = math.cos(math.radians(34.0))
    cos_cross_crease = math.cos(math.radians(13.0))
    max_assign_dist = 0.011 * bbox_diag
    max_cross_crease_dist = 0.005 * bbox_diag
    dist_scale = max(0.0055 * bbox_diag, 1e-5)

    valid_nbr = f_nbr >= 0
    safe_nbr = np.maximum(f_nbr, 0)
    safe_edge = np.maximum(f_edge, 0)
    if len(fa_pairs) > 0:
        nbr_is_barrier = np.where(
            valid_nbr & (f_edge >= 0),
            (crease_z[safe_edge] >= 0.5) | (rgb_edge_score[safe_edge] >= 0.45),
            False,
        )
    else:
        nbr_is_barrier = np.zeros((n_f, 3), dtype=bool)

    facet_normals, facet_offsets, facet_rms, facet_planarity, facet_areas = (
        v4_planar._fit_all_facet_planes(
            facet_ids, face_centroids, face_areas, n_dca, n_facets, has_base_facet, z_base
        )
    )
    facet_rgb, facet_has_rgb = _compute_facet_rgb_stats(
        facet_ids, n_facets, face_areas, rgb_mean, rgb_seen
    )

    for _vsa_it in range(4):
        if n_facets <= non_base_min_id:
            break
        nb_lbl = np.where(valid_nbr, facet_ids[safe_nbr], -1)
        if has_base_facet:
            nb_lbl = np.where(nb_lbl == 0, -1, nb_lbl)
        cands = np.column_stack([facet_ids, nb_lbl])  # (F, 4)
        diff_from_self = np.any(nb_lbl != facet_ids[:, None], axis=1)
        has_any_cand = np.any(cands >= non_base_min_id, axis=1)
        bnd_idx = np.flatnonzero(eligible & diff_from_self & has_any_cand)

        if len(bnd_idx) > 0:
            c_b = cands[bnd_idx]  # (B, 4)
            is_cv = c_b >= non_base_min_id
            safe_c = np.where(is_cv, c_b, 0)

            n_cand = facet_normals[safe_c]  # (B, 4, 3)
            d_cand = facet_offsets[safe_c]  # (B, 4)
            rgb_cand = facet_rgb[safe_c]    # (B, 4, 3)
            has_rgb_cand = facet_has_rgb[safe_c]  # (B, 4)

            cent_b = face_centroids[bnd_idx]
            ndca_b = n_dca[bnd_idx]
            ngeo_b = fn_geo[bnd_idx]
            rgb_b = rgb_mean[bnd_idx]
            seen_b = rgb_seen[bnd_idx][:, None]

            dot_dca = np.einsum("bkd,bd->bk", n_cand, ndca_b)
            dot_geo = np.einsum("bkd,bd->bk", n_cand, ngeo_b)
            dist_p = np.abs(np.einsum("bkd,bd->bk", n_cand, cent_b) - d_cand)

            both_rgb = seen_b & has_rgb_cand
            rgb_dist = np.linalg.norm(rgb_cand - rgb_b[:, None, :], axis=2)

            crossed = np.column_stack(
                [np.zeros(len(bnd_idx), dtype=bool), nbr_is_barrier[bnd_idx]]
            )
            crossed = crossed & (c_b != facet_ids[bnd_idx, None])

            admit_geom = (
                is_cv
                & (dot_dca >= cos_admit_dca)
                & (dot_geo >= cos_admit_geo)
                & (dist_p <= max_assign_dist)
            )
            admit_bar = (~crossed) | (
                (dot_dca >= cos_cross_crease) & (dist_p <= max_cross_crease_dist)
            )
            admit_rgb = (~both_rgb) | (rgb_dist <= 0.14)
            admit = admit_geom & admit_bar & admit_rgb

            rgb_term = np.where(both_rgb, 0.65 * ((rgb_dist / 0.09) ** 2), 0.0)
            cost = (
                1.0 * (1.0 - dot_dca)
                + 0.35 * (1.0 - dot_geo)
                + 0.45 * ((dist_p / dist_scale) ** 2)
                + rgb_term
            )
            cost[:, 0] *= 0.94  # mild hysteresis to prevent boundary ping-pong
            cost = np.where(admit, cost, 1e9)

            best_col = np.argmin(cost, axis=1)
            best_cost = cost[np.arange(len(bnd_idx)), best_col]
            best_lbl = np.where(best_cost < 1e8, c_b[np.arange(len(bnd_idx)), best_col], -1)
            facet_ids[bnd_idx] = best_lbl.astype(np.int32)

        facet_ids, n_facets = v4_planar._compact_facet_labels(facet_ids, has_base_facet, is_base_face)
        facet_normals, facet_offsets, facet_rms, facet_planarity, facet_areas = (
            v4_planar._fit_all_facet_planes(
                facet_ids, face_centroids, face_areas, n_dca, n_facets, has_base_facet, z_base
            )
        )
        facet_rgb, facet_has_rgb = _compute_facet_rgb_stats(
            facet_ids, n_facets, face_areas, rgb_mean, rgb_seen
        )

    n_post_vsa_facets = n_facets

    # ------------------------------------------------------------------
    # B-3: Absorb Small Planar Patches (< 18 faces) into Best Neighbor
    # ------------------------------------------------------------------
    small_face_thresh = 18
    cos_absorb = math.cos(math.radians(22.0))
    max_absorb_rms = 0.012 * bbox_diag
    n_absorbed = 0

    for _abs_pass in range(2):
        if n_facets <= non_base_min_id or len(fa_pairs) == 0:
            break
        counts_k = np.bincount(np.maximum(facet_ids, 0), minlength=n_facets)
        if np.any(facet_ids < 0):
            # Correct bin 0 count if -1 was mapped to 0
            counts_k[0] = int(np.count_nonzero(facet_ids == 0))

        # Build facet adjacency map
        f_adj_map: dict[int, set[int]] = {k: set() for k in range(non_base_min_id, n_facets)}
        la_e = facet_ids[fa_pairs[:, 0]]
        lb_e = facet_ids[fa_pairs[:, 1]]
        adj_m = (la_e >= non_base_min_id) & (lb_e >= non_base_min_id) & (la_e != lb_e)
        if np.any(adj_m):
            pairs_ab = np.unique(
                np.column_stack([np.minimum(la_e[adj_m], lb_e[adj_m]), np.maximum(la_e[adj_m], lb_e[adj_m])]),
                axis=0,
            )
            for a_i, b_i in pairs_ab:
                f_adj_map[int(a_i)].add(int(b_i))
                f_adj_map[int(b_i)].add(int(a_i))

        small_ks = [
            k for k in range(non_base_min_id, n_facets) if 0 < int(counts_k[k]) < small_face_thresh
        ]
        small_ks.sort(key=lambda k: int(counts_k[k]))

        pass_absorbed = 0
        for k in small_ks:
            f_k = np.flatnonzero(facet_ids == k)
            if len(f_k) == 0 or len(f_k) >= small_face_thresh:
                continue
            w_k = face_areas[f_k]
            w_k_sum = max(float(np.sum(w_k)), 1e-15)
            pts_k = face_centroids[f_k]

            best_nb = -1
            best_score = 1e9
            for nb in f_adj_map.get(k, ()):
                if nb == k or int(counts_k[nb]) <= len(f_k):
                    continue
                dot_kn = float(np.dot(facet_normals[k], facet_normals[nb]))
                if dot_kn < cos_absorb:
                    continue
                if facet_has_rgb[k] and facet_has_rgb[nb]:
                    rgb_d = float(np.linalg.norm(facet_rgb[k] - facet_rgb[nb]))
                    if rgb_d >= 0.12:
                        continue
                else:
                    rgb_d = 0.0
                res_k = pts_k @ facet_normals[nb] - facet_offsets[nb]
                rms_to_nb = float(np.sqrt(np.sum(w_k * res_k * res_k) / w_k_sum))
                if rms_to_nb > max_absorb_rms:
                    continue
                sc = (1.0 - dot_kn) + 0.5 * ((rms_to_nb / dist_scale) ** 2) + 0.65 * ((rgb_d / 0.09) ** 2)
                if sc < best_score:
                    best_score = sc
                    best_nb = nb

            if best_nb >= non_base_min_id:
                facet_ids[f_k] = best_nb
                counts_k[best_nb] += len(f_k)
                counts_k[k] = 0
                pass_absorbed += 1

        n_absorbed += pass_absorbed
        facet_ids, n_facets = v4_planar._compact_facet_labels(facet_ids, has_base_facet, is_base_face)
        facet_normals, facet_offsets, facet_rms, facet_planarity, facet_areas = (
            v4_planar._fit_all_facet_planes(
                facet_ids, face_centroids, face_areas, n_dca, n_facets, has_base_facet, z_base
            )
        )
        facet_rgb, facet_has_rgb = _compute_facet_rgb_stats(
            facet_ids, n_facets, face_areas, rgb_mean, rgb_seen
        )
        if pass_absorbed == 0:
            break

    # Drop remaining tiny (< 6 faces) or strongly non-planar fragments
    min_patch_area = 0.00020 * total_area
    max_patch_rms = 0.014 * bbox_diag
    max_patch_planarity = 0.32
    for k in range(non_base_min_id, n_facets):
        cnt_k = int(np.count_nonzero(facet_ids == k))
        if (
            cnt_k < 6
            or facet_areas[k] < min_patch_area
            or facet_rms[k] > max_patch_rms
            or facet_planarity[k] > max_patch_planarity
        ):
            facet_ids[facet_ids == k] = -1

    facet_ids, n_facets = v4_planar._compact_facet_labels(facet_ids, has_base_facet, is_base_face)
    facet_normals, facet_offsets, facet_rms, facet_planarity, facet_areas = (
        v4_planar._fit_all_facet_planes(
            facet_ids, face_centroids, face_areas, n_dca, n_facets, has_base_facet, z_base
        )
    )
    facet_rgb, facet_has_rgb = _compute_facet_rgb_stats(
        facet_ids, n_facets, face_areas, rgb_mean, rgb_seen
    )
    n_post_absorb_facets = n_facets

    # ------------------------------------------------------------------
    # B-4: Agglomerative Global Merging of Adjacent Facets
    #   angle < 13 deg, ||rgb_a - rgb_b|| < 0.08, mutual plane RMS < 0.008 * bbox_diag
    # ------------------------------------------------------------------
    merge_angle_deg = 13.0
    merge_cos = math.cos(math.radians(merge_angle_deg))
    merge_rgb_thresh = 0.08
    merge_rms_thresh = 0.008 * bbox_diag

    k_faces: dict[int, np.ndarray] = {}
    valid_f = np.flatnonzero(facet_ids >= non_base_min_id)
    if len(valid_f) > 0:
        lbl_v = facet_ids[valid_f]
        ord_v = np.argsort(lbl_v, kind="mergesort")
        s_lbl = lbl_v[ord_v]
        s_f = valid_f[ord_v]
        uniq_k, starts, counts = np.unique(s_lbl, return_index=True, return_counts=True)
        for k_raw, s0, cnt in zip(uniq_k, starts, counts):
            k_faces[int(k_raw)] = s_f[s0 : s0 + cnt]

    active_ks = sorted(k_faces.keys())
    active_set = set(active_ks)
    k_ver = {k: 0 for k in active_ks}
    k_n = {k: facet_normals[k].copy() for k in active_ks}
    k_d = {k: float(facet_offsets[k]) for k in active_ks}
    k_rgb = {k: facet_rgb[k].copy() for k in active_ks}
    k_has_rgb = {k: bool(facet_has_rgb[k]) for k in active_ks}
    k_adj: dict[int, set[int]] = {k: set() for k in active_ks}

    cand_pairs: set[tuple[int, int]] = set()
    if len(fa_pairs) > 0:
        la = facet_ids[fa_pairs[:, 0]]
        lb = facet_ids[fa_pairs[:, 1]]
        adj_m = (la >= non_base_min_id) & (lb >= non_base_min_id) & (la != lb)
        if np.any(adj_m):
            pairs_ab = np.unique(
                np.column_stack([np.minimum(la[adj_m], lb[adj_m]), np.maximum(la[adj_m], lb[adj_m])]),
                axis=0,
            )
            for a_i, b_i in pairs_ab:
                ka, kb = int(a_i), int(b_i)
                if ka in active_set and kb in active_set:
                    cand_pairs.add((ka, kb))
                    k_adj[ka].add(kb)
                    k_adj[kb].add(ka)

    def _eval_merge_pair(ka: int, kb: int) -> tuple[float, np.ndarray, float] | None:
        dot_ab = float(np.dot(k_n[ka], k_n[kb]))
        if dot_ab < merge_cos:
            return None
        if k_has_rgb[ka] and k_has_rgb[kb]:
            rgb_d = float(np.linalg.norm(k_rgb[ka] - k_rgb[kb]))
            if rgb_d >= merge_rgb_thresh:
                return None
        else:
            rgb_d = 0.0

        fa_arr = k_faces[ka]
        fb_arr = k_faces[kb]
        f_union = np.concatenate([fa_arr, fb_arr])
        w_u = face_areas[f_union]
        pts_u = face_centroids[f_union]
        ref_n = np.sum(n_dca[f_union] * w_u[:, None], axis=0)
        n_ab, d_ab, _, rms_u = v4_planar._fit_huber_pca_plane(pts_u, w_u, ref_n, n_irls=3)
        if rms_u >= merge_rms_thresh:
            return None

        wa = face_areas[fa_arr]
        res_a = face_centroids[fa_arr] @ n_ab - d_ab
        rms_a = float(np.sqrt(np.sum(wa * res_a * res_a) / max(float(np.sum(wa)), 1e-15)))
        if rms_a >= merge_rms_thresh:
            return None

        wb = face_areas[fb_arr]
        res_b = face_centroids[fb_arr] @ n_ab - d_ab
        rms_b = float(np.sqrt(np.sum(wb * res_b * res_b) / max(float(np.sum(wb)), 1e-15)))
        if rms_b >= merge_rms_thresh:
            return None

        mutual_rms = max(rms_a, rms_b, rms_u)
        ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, dot_ab))))
        score = (
            (mutual_rms / max(merge_rms_thresh, 1e-9))
            + 0.50 * (ang_deg / merge_angle_deg)
            + 0.50 * (rgb_d / merge_rgb_thresh)
        )
        return score, n_ab, d_ab

    merge_heap: list[tuple[float, int, int, int, int]] = []
    for ka, kb in sorted(cand_pairs):
        ev = _eval_merge_pair(ka, kb)
        if ev is not None:
            heapq.heappush(merge_heap, (ev[0], ka, kb, k_ver[ka], k_ver[kb]))

    n_merges = 0
    while merge_heap:
        _, ka, kb, va, vb = heapq.heappop(merge_heap)
        if ka not in active_set or kb not in active_set:
            continue
        if k_ver[ka] != va or k_ver[kb] != vb:
            continue
        ev = _eval_merge_pair(ka, kb)
        if ev is None:
            continue
        _, n_ab, d_ab = ev
        if len(k_faces[kb]) > len(k_faces[ka]):
            ka, kb = kb, ka
        k_faces[ka] = np.concatenate([k_faces[ka], k_faces[kb]])
        k_n[ka] = n_ab
        k_d[ka] = d_ab

        # Recompute merged facet RGB
        fk_u = k_faces[ka]
        s_u = rgb_seen[fk_u]
        if np.any(s_u):
            fk_s = fk_u[s_u]
            ws = face_areas[fk_s]
            k_rgb[ka] = np.sum(rgb_mean[fk_s] * ws[:, None], axis=0) / max(float(np.sum(ws)), 1e-15)
            k_has_rgb[ka] = True
        else:
            k_has_rgb[ka] = False

        k_ver[ka] += 1
        active_set.remove(kb)
        del k_faces[kb]

        for nb in list(k_adj[kb]):
            k_adj[nb].discard(kb)
            if nb != ka and nb in active_set:
                k_adj[ka].add(nb)
                k_adj[nb].add(ka)
        k_adj[ka].discard(kb)
        del k_adj[kb]

        for nb in sorted(k_adj[ka]):
            if nb not in active_set:
                continue
            p_lo, p_hi = (ka, nb) if ka < nb else (nb, ka)
            ev2 = _eval_merge_pair(p_lo, p_hi)
            if ev2 is not None:
                heapq.heappush(merge_heap, (ev2[0], p_lo, p_hi, k_ver[p_lo], k_ver[p_hi]))
        n_merges += 1

    facet_ids_merged = np.full(n_f, -1, dtype=np.int32)
    if has_base_facet:
        facet_ids_merged[is_base_face] = 0
    for k in sorted(active_set):
        facet_ids_merged[k_faces[k]] = k

    # Compact labels via v4_planar._compact_facet_labels
    facet_ids, n_facets = v4_planar._compact_facet_labels(
        facet_ids_merged, has_base_facet, is_base_face
    )

    # ------------------------------------------------------------------
    # B-5: Fit ONE Shared 3DGS-Anchored Plane (n_k, d_k) per Surviving Facet
    # ------------------------------------------------------------------
    facet_normals = np.zeros((n_facets, 3), dtype=np.float64)
    facet_normals[:, 2] = 1.0
    facet_offsets = np.zeros((n_facets,), dtype=np.float64)
    facet_rms_combined = np.zeros((n_facets,), dtype=np.float64)
    facet_rms_mesh = np.zeros((n_facets,), dtype=np.float64)
    facet_areas_out = np.zeros((n_facets,), dtype=np.float64)

    for k in range(n_facets):
        mask_k = np.flatnonzero(facet_ids == k)
        if len(mask_k) == 0:
            continue
        w_mesh = face_areas[mask_k].astype(np.float64)
        a_sum = float(np.sum(w_mesh))
        facet_areas_out[k] = a_sum

        if has_base_facet and k == 0 and z_base is not None:
            facet_normals[0] = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            facet_offsets[0] = -float(z_base)
            res_m = face_centroids[mask_k] @ facet_normals[0] - facet_offsets[0]
            rms_m = float(np.sqrt(np.sum(w_mesh * res_m * res_m) / max(a_sum, 1e-15)))
            facet_rms_combined[0] = rms_m
            facet_rms_mesh[0] = rms_m
            continue

        pts_k = np.vstack([face_centroids[mask_k], rev_anchor_pos[mask_k]]).astype(np.float64)
        w_gs = (0.85 * w_mesh * rev_opac_support[mask_k]).astype(np.float64)
        w_k = np.concatenate([w_mesh, w_gs])
        ref_n = np.sum(n_dca[mask_k] * w_mesh[:, None], axis=0)

        n_k, d_k, _, rms_comb = v4_planar._fit_huber_pca_plane(pts_k, w_k, ref_n, n_irls=4)
        facet_normals[k] = n_k
        facet_offsets[k] = d_k
        facet_rms_combined[k] = rms_comb

        res_m = face_centroids[mask_k] @ n_k - d_k
        facet_rms_mesh[k] = float(np.sqrt(np.sum(w_mesh * res_m * res_m) / max(a_sum, 1e-15)))

    planar_mask = facet_ids >= 0
    planar_area_pct = 100.0 * float(np.sum(face_areas[planar_mask])) / total_area
    tot_fa = max(float(np.sum(facet_areas_out)), 1e-15)
    mean_rms_combined = float(np.sum(facet_rms_combined * facet_areas_out) / tot_fa) if n_facets > 0 else 0.0
    mean_rms_mesh = float(np.sum(facet_rms_mesh * facet_areas_out) / tot_fa) if n_facets > 0 else 0.0

    return {
        "facet_ids": np.ascontiguousarray(facet_ids, dtype=np.int32),
        "facet_normals": np.ascontiguousarray(facet_normals, dtype=np.float64),
        "facet_offsets": np.ascontiguousarray(facet_offsets, dtype=np.float64),
        "has_base_facet": has_base_facet,
        "is_base_face": is_base_face,
        "is_twig_protected": is_twig_protected,
        "summary": {
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "bbox_diag": round(bbox_diag, 6),
            "has_base_facet": has_base_facet,
            "base_cap_faces": int(np.count_nonzero(is_base_face)),
            "twig_protected_faces": int(np.count_nonzero(is_twig_protected)),
            "initial_bfs_facets": int(n_initial_bfs_facets),
            "post_vsa_facets": int(n_post_vsa_facets),
            "small_patches_absorbed": int(n_absorbed),
            "post_absorb_facets": int(n_post_absorb_facets),
            "agglomerative_merges": int(n_merges),
            "final_facets": int(n_facets),
            "planar_faces": int(np.count_nonzero(planar_mask)),
            "non_planar_faces": int(np.count_nonzero(~planar_mask)),
            "planar_area_pct": round(planar_area_pct, 2),
            "plane_rms_3dgs_anchored": round(mean_rms_combined, 6),
            "plane_rms_mesh_before_qef": round(mean_rms_mesh, 6),
        },
    }


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------


def run_rgb_planar_post(
    cleaned_npz: Path,
    splats_npz: Path,
    train_meta: Path,
    device: torch.device,
    out_dir: Path,
    target_faces: int = 30000,
) -> dict[str, Any]:
    """
    Run Experiment 2 RGB-Guided Planar Post-Processing on a cleaned watertight mesh.

    Saves:
      - `out_dir / 'exp2_planar_mesh.npz'`
      - `out_dir / 'exp2_planar_audit.json'`

    Returns:
      `{'out_npz': str(out_npz), 'mesh_npz': str(out_npz), 'dc_identity_error': dc_err,
        'mesh': mesh, 'audit': audit}`
    """
    t_total_start = time.perf_counter()
    cleaned_p = Path(cleaned_npz)
    splats_p = Path(splats_npz)
    meta_p = Path(train_meta)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # ------------------------------------------------------------------
    # 1. Load Inputs
    # ------------------------------------------------------------------
    t_load0 = time.perf_counter()
    if not cleaned_p.is_file():
        raise FileNotFoundError(f"Missing cleaned mesh NPZ: {cleaned_p}")
    with np.load(str(cleaned_p), allow_pickle=False) as d:
        verts_in = np.ascontiguousarray(d["verts"], dtype=np.float32)
        faces_in = np.ascontiguousarray(d["faces"], dtype=np.int32)
        if "z_base" in d.files:
            zb_raw = float(np.asarray(d["z_base"]).reshape(-1)[0])
            z_base_hint = zb_raw if math.isfinite(zb_raw) else 0.03324
        else:
            z_base_hint = 0.03324

    come_splats = load_come_splats(splats_p)
    views_18 = _ensure_views_alphas_dil(load_train_18_rgba_views(meta_p, device), device)
    depths_3dgs, _ = render_multiview_depths_mixed_res(come_splats, views_18, device, batch_size=2)
    train_poses = clay._load_camera_frames(meta_p)
    t_load = round(time.perf_counter() - t_load0, 3)

    # ------------------------------------------------------------------
    # 2. Stage A: RGB-Guided Paper 3 DCA
    # ------------------------------------------------------------------
    t_a0 = time.perf_counter()
    res_2a = v4_planar.run_stage_2a_paper3_dca(
        verts_in,
        faces_in,
        come_splats,
        z_base_hint,
        device,
        outer_dca_iters=12,
        n_outer_passes=6,
        taubin_iters=2,
    )
    dc_err_2a = float(res_2a["summary"]["dc_identity_error"])
    dc_mono_2a = bool(res_2a["summary"]["dc_monotonic_verified"])
    if not (dc_err_2a < 1e-12 and dc_mono_2a):
        raise AssertionError(
            f"Stage 2A Paper 3 DCA failed DC verification: "
            f"dc_identity_error={dc_err_2a:.3e}, dc_monotonic_verified={dc_mono_2a}"
        )

    verts_2a = res_2a["verts_dca"]
    faces_2a = res_2a["faces"]
    edges_2a = res_2a["crease_edges"]
    fa_pairs = res_2a["fa_pairs"]
    z_base = res_2a["z_base"] if res_2a["z_base"] is not None else z_base_hint

    bidir = compute_bidirectional_signals_gpu(
        verts_2a, faces_2a, come_splats, views_18, depths_3dgs, device
    )
    rgb_edge_score, rgb_crease_frac = compute_edge_rgb_scores(
        fa_pairs[:, 0], fa_pairs[:, 1], verts_2a, faces_2a, views_18, bidir, device
    )

    # Free heavy per-view GPU buffers before Stage A-2 / C / D to keep VRAM low
    bidir.pop("view_depth_mesh_hw", None)
    bidir.pop("view_tri_id_hw", None)
    del depths_3dgs, views_18
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dca_normals, crease_z, rgb_dca_diag = _refine_dca_with_rgb_edges_gpu(
        verts_2a=verts_2a,
        faces_2a=faces_2a,
        edges_2a=edges_2a,
        fa_pairs=fa_pairs,
        come_splats=come_splats,
        rgb_edge_score=rgb_edge_score,
        z_base=z_base,
        device=device,
        outer_dca_iters=12,
    )
    dc_err = max(dc_err_2a, float(rgb_dca_diag["dc_identity_error"]))
    dc_mono_ok = bool(dc_mono_2a and rgb_dca_diag["dc_monotonic_verified"])
    t_stage_a = round(time.perf_counter() - t_a0, 3)

    # ------------------------------------------------------------------
    # 3. Stage B: 2D RGB + DCA-Normal Planar Facet Segmentation & 3DGS-Anchored Fit
    # ------------------------------------------------------------------
    t_b0 = time.perf_counter()
    res_b = _run_stage_b_rgb_planar_segmentation(
        verts=verts_2a,
        faces=faces_2a,
        dca_normals=dca_normals,
        fa_pairs=fa_pairs,
        crease_z=crease_z,
        rgb_edge_score=rgb_edge_score,
        bidir=bidir,
        z_base=z_base,
    )
    facet_ids = res_b["facet_ids"]
    facet_normals = res_b["facet_normals"]
    facet_offsets = res_b["facet_offsets"]
    has_base_facet = bool(res_b["has_base_facet"])
    is_base_face = res_b["is_base_face"]
    is_twig_protected = res_b["is_twig_protected"]
    t_stage_b = round(time.perf_counter() - t_b0, 3)

    # ------------------------------------------------------------------
    # 4. Stage C: Seam Straightening + Strong QEF Plane Projection
    # ------------------------------------------------------------------
    t_c0 = time.perf_counter()
    res_2c = v4_planar.run_stage_2c_seam_straightening(
        verts_2a,
        faces_2a,
        dca_normals,
        facet_ids,
        facet_normals,
        facet_offsets,
        has_base_facet,
        is_base_face,
        is_twig_protected,
        z_base,
    )
    res_2d = v4_planar.run_stage_2d_qef_vertex_placement(
        verts_2a,
        res_2c["faces"],
        res_2c["facet_ids"],
        res_2c["facet_normals"],
        res_2c["facet_offsets"],
        has_base_facet,
        is_base_face,
        z_base,
        device,
        train_poses=train_poses,
        max_disp_ratio=0.0085,
        max_edge_disp_mult=1.10,
        disp_strength=1.0,
        qef_passes=4,
        tangential_iters=2,
    )
    t_stage_c = round(time.perf_counter() - t_c0, 3)

    # ------------------------------------------------------------------
    # 5. Stage D: Interior-Priority Watertight Planar QEM + Facet-Sharp DCA Normals
    # ------------------------------------------------------------------
    t_d0 = time.perf_counter()
    res_2e = v4_planar.run_stage_2e_watertight_planar_qem(
        res_2d["verts"],
        res_2c["faces"],
        res_2c["facet_ids"],
        res_2c["facet_normals"],
        res_2c["facet_offsets"],
        res_2c["dca_face_normals"],
        has_base_facet,
        z_base,
        train_poses=train_poses,
        device=device,
        target_faces=int(target_faces),
        max_qem_err_ratio=0.0028,
        crease_angle_deg=25.0,
    )

    mesh: dict[str, Any] = res_2e["mesh"]
    fids_final = np.asarray(mesh["facet_ids"], dtype=np.int32)
    fn_facets_unit = clay._safe_unit_normals_np(np.asarray(mesh["facet_normals"], dtype=np.float32))
    if has_base_facet and len(fn_facets_unit) > 0:
        fn_facets_unit[0] = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    mesh["facet_normals"] = np.ascontiguousarray(fn_facets_unit, dtype=np.float32)

    dca_n_final = np.array(mesh["dca_face_normals"], dtype=np.float32, copy=True)
    planar_final = fids_final >= 0
    if np.any(planar_final):
        dca_n_final[planar_final] = fn_facets_unit[fids_final[planar_final]]
    if has_base_facet:
        base_final = fids_final == 0
        if np.any(base_final):
            dca_n_final[base_final] = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    mesh["dca_face_normals"] = np.ascontiguousarray(
        clay._safe_unit_normals_np(dca_n_final), dtype=np.float32
    )

    # Strict topology & zero-flip verification
    verts_final = mesh["verts"]
    faces_final = mesh["faces"]
    _, _, _, topo_final = clay._extract_edge_topology(faces_final, len(verts_final))
    n_components_final, _ = clay._compute_face_components(faces_final, len(verts_final))
    face_flips_2d = int(res_2d["summary"].get("face_flips", 0))

    if (
        topo_final["open_edges"] != 0
        or topo_final["non_manifold_edges"] != 0
        or int(n_components_final) != 1
        or face_flips_2d != 0
    ):
        raise RuntimeError(
            f"Exp 2 topology/flip invariant violated: open_edges={topo_final['open_edges']}, "
            f"non_manifold_edges={topo_final['non_manifold_edges']}, "
            f"n_components={n_components_final}, face_flips={face_flips_2d}"
        )

    t_stage_d = round(time.perf_counter() - t_d0, 3)
    t_total = round(time.perf_counter() - t_total_start, 3)
    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)
        if device.type == "cuda"
        else 0.0
    )

    # Save mesh NPZ & audit JSON
    out_npz = out_p / "exp2_planar_mesh.npz"
    mesh_save = dict(mesh)
    mesh_save["dc_identity_error"] = np.float64(dc_err)
    np.savez_compressed(str(out_npz), **mesh_save)

    audit: dict[str, Any] = {
        "out_npz": str(out_npz),
        "target_faces": int(target_faces),
        "timings_s": {
            "load": t_load,
            "stage_a": t_stage_a,
            "stage_b": t_stage_b,
            "stage_c": t_stage_c,
            "stage_d": t_stage_d,
            "total": t_total,
        },
        "dc_identity_error": dc_err,
        "dc_monotonic_verified": dc_mono_ok,
        "peak_vram_mb": peak_vram_mb,
        "topology": {
            "verts": int(len(verts_final)),
            "faces": int(len(faces_final)),
            "open_edges": int(topo_final["open_edges"]),
            "non_manifold_edges": int(topo_final["non_manifold_edges"]),
            "interior_edges": int(topo_final["interior_edges"]),
            "n_components": int(n_components_final),
            "face_flips": int(face_flips_2d),
            "watertight": True,
        },
        "rms_summary": {
            "stage_b_plane_rms_3dgs_anchored": res_b["summary"]["plane_rms_3dgs_anchored"],
            "stage_b_plane_rms_mesh_before_qef": res_b["summary"]["plane_rms_mesh_before_qef"],
            "stage_c_qef_rms_before": res_2d["summary"]["plane_rms_before"],
            "stage_c_qef_rms_after": res_2d["summary"]["plane_rms_after"],
            "stage_c_qef_rms_drop_pct": res_2d["summary"]["plane_rms_drop_pct"],
            "stage_d_final_planar_rms": res_2e["summary"]["final_planar_rms"],
        },
        "stage_a": {
            "stage_2a": res_2a["summary"],
            "bidir_summary": bidir["summary"],
            "rgb_crease_frac": round(float(rgb_crease_frac), 4),
            "rgb_dca": rgb_dca_diag,
        },
        "stage_b": res_b["summary"],
        "stage_c": {
            "seam_straightening": res_2c["summary"],
            "qef_placement": res_2d["summary"],
        },
        "stage_d": res_2e["summary"],
    }

    audit_path = out_p / "exp2_planar_audit.json"
    audit_path.write_text(
        json.dumps(v4_planar._sanitize_json(audit), indent=2),
        encoding="utf-8",
    )

    return {
        "out_npz": str(out_npz),
        "mesh_npz": str(out_npz),
        "dc_identity_error": dc_err,
        "mesh": mesh,
        "audit": audit,
    }
