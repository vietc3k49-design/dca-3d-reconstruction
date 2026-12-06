#!/usr/bin/env python3
"""
Stage 3 v4 - Step 2: Global Planar Facet Reconstruction + Watertight Planar-Aware Simplification.

Pipeline Stages:
  2A. Paper 3 Normal-Crease DCA on the cleaned watertight mesh (`v4_01_cleaned_mesh.npz`):
      - Adaptive splat confidence weights & collinear edge graph (from `s3_03_paper3_dca_clay.py`)
      - GPU Paper 3 DCA (`outer_dca_iters=12`), 6-pass vertex integration (`n_outer_passes=6`),
        gentle edge-locked Taubin, and flat trunk base-cap snap.
  2B. Global Planar Facet Segmentation & Merging:
      - Protect thin twigs/branches via local curvature/area/planarity criteria and lock
        the flat base cap as dedicated facet 0 with plane n = [0, 0, -1], d = -z_base
        (plane convention: n_k . x = d_k, signed distance = n_k . x - d_k).
      - Region-grow initial facets using `dca_face_normals` (angle < 12 deg, crease_z < 0.5),
        followed by 6-8 VSA/Lloyd iterations fitting area-weighted Huber PCA planes and
        reassigning boundary faces.
      - Agglomerative global plane merging on (n_k, d_k) among adjacent/nearby patches
        (angle < 13 deg, mutual plane RMS < 0.006 * bbox_diag).
  2C. Facet Boundary Seam Straightening:
      - Single-face ear relabeling when 2+ edges touch a neighbor facet with better plane fit.
      - Manifold-safe edge flips aligning facet boundary edges with n_A x n_B (0 flips, 0 non-manifold).
  2D. Global Regularized QEF / Plane-Intersection Vertex Placement:
      - Per-vertex near-parallel incident plane deduplication (< 15 deg).
      - Truncated SVD QEF (sigma_rel_thresh=0.10) with Tikhonov pull toward v0
        (1 plane -> projection, 2 planes -> crease line, >=3 planes -> corner intersection).
      - 4 progressive QEF projection passes with GPU 18-View Silhouette Guard (1-px eroded
        safety margin, 6-step binary search) and planar-aware foldover backtracking
        (dot(n_new, n_cur) >= 0.10, dot(n_new, n_facet_k) >= 0.30, 0 flips, base z locked)
        + 2 in-plane / along-crease tangential smoothing passes with exact re-projection.
  2E. Watertight Planar-Aware Edge-Collapse QEM + Post-2E Planar Cleanup:
      - Fast priority-queue manifold-safe edge collapse (`len(nbr(u) & nbr(v)) == 2`,
        0 flips, sliver/fold guard `q >= 0.14`, same-facet dihedral `<= 88 deg`) targeting
        `--target-faces` (default 28,000) with convex-hull straight crease collapses,
        moderate smooth-trunk collapses, and post-2E `rank 1` projection + interior planar flips.
  Gate & Auto-Fallback:
      - Evaluates 18 train views with `clay_capture` + `compare_captures` against
        `../s3_03_clay_dca_mesh.npz` (and records 2 holdout views) across 3 tiers
        (`primary`, `moderate`, `conservative`).

Outputs (in --out-dir):
  - v4_02_planar_mesh.npz  (contract keys: verts, faces, vert_normals, face_normals,
                            dca_face_normals, crease_z, crease_edges, facet_ids,
                            facet_normals, facet_offsets, is_planar_face, z_base)
  - v4_02_planar_summary.json
"""

from __future__ import annotations

import argparse
from collections import deque
import gc
import heapq
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PARENT_STAGE_DIR = SCRIPT_DIR.parent
BASE_SCENE_DIR = PARENT_STAGE_DIR.parent
if str(PARENT_STAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_STAGE_DIR))

import s3_03_paper3_dca_clay as clay
from s3_03_mesh_improvement_audit import compare_captures
from s3_03_planar_upgrade import clay_capture


# ---------------------------------------------------------------------------
# Basic Geometry, Topology & Plane Helpers
# ---------------------------------------------------------------------------

def _safe_unit_f64(vecs: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    v = np.nan_to_num(np.asarray(vecs, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    safe = np.where(norms > eps, norms, 1.0)
    out = np.where(norms > eps, v / safe, 0.0)
    return out, norms[..., 0]


def _compute_face_geom_f64(
    verts: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    if len(f) == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
        )
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    nrm, dbl_area = _safe_unit_f64(cr, eps=1e-15)
    fallback = np.zeros_like(nrm)
    fallback[:, 2] = 1.0
    nrm = np.where((dbl_area > 1e-15)[:, None], nrm, fallback)
    areas = 0.5 * dbl_area
    centroids = (v0 + v1 + v2) * (1.0 / 3.0)
    return nrm, areas, centroids


def _compute_vertex_mean_edge_len(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    n_v = int(len(verts))
    if n_v == 0 or len(faces) == 0:
        return np.ones((n_v,), dtype=np.float64)
    v = np.asarray(verts, dtype=np.float64)
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    l01 = np.linalg.norm(v[i1] - v[i0], axis=1)
    l12 = np.linalg.norm(v[i2] - v[i1], axis=1)
    l20 = np.linalg.norm(v[i0] - v[i2], axis=1)
    acc = np.zeros(n_v, dtype=np.float64)
    cnt = np.zeros(n_v, dtype=np.float64)
    for a, b, ln in ((i0, i1, l01), (i1, i2, l12), (i2, i0, l20)):
        np.add.at(acc, a, ln)
        np.add.at(acc, b, ln)
        np.add.at(cnt, a, 1.0)
        np.add.at(cnt, b, 1.0)
    med = float(np.median(np.concatenate([l01, l12, l20]))) if len(l01) else 1e-3
    return np.where(cnt > 0.5, acc / np.maximum(cnt, 1.0), max(med, 1e-6))


def _build_face_adjacency(
    faces: np.ndarray, n_verts: int, fa_pairs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build per-face neighbor table `f_nbr` (F, 3) and corresponding interior edge index
    `f_edge` (F, 3) matching `fa_pairs` order. Missing/boundary slots hold -1.
    """
    n_f = int(len(faces))
    f_nbr = np.full((n_f, 3), -1, dtype=np.int32)
    f_edge = np.full((n_f, 3), -1, dtype=np.int32)
    if len(fa_pairs) == 0 or n_f == 0:
        return f_nbr, f_edge

    # Map each half-edge (f, local_slot) to its interior edge id via sorted undirected keys.
    e_local = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    u = np.minimum(e_local[:, 0], e_local[:, 1]).astype(np.int64)
    v = np.maximum(e_local[:, 0], e_local[:, 1]).astype(np.int64)
    keys = u * int(max(n_verts, 1)) + v
    f_ids = np.tile(np.arange(n_f, dtype=np.int32), 3)
    slots = np.repeat(np.arange(3, dtype=np.int32), n_f)

    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    fs = f_ids[order]
    ss = slots[order]

    uniq_mask = np.r_[True, ks[1:] != ks[:-1]]
    starts = np.flatnonzero(uniq_mask)
    counts = np.diff(np.r_[starts, len(ks)])
    int_starts = starts[counts == 2]
    if len(int_starts) != len(fa_pairs):
        raise ValueError(
            f"Interior edge count mismatch ({len(int_starts)} vs {len(fa_pairs)})"
        )

    e_idx = np.arange(len(int_starts), dtype=np.int32)
    f0 = fs[int_starts]
    s0 = ss[int_starts]
    f1 = fs[int_starts + 1]
    s1 = ss[int_starts + 1]

    f_nbr[f0, s0] = f1
    f_edge[f0, s0] = e_idx
    f_nbr[f1, s1] = f0
    f_edge[f1, s1] = e_idx
    return f_nbr, f_edge


def _fit_huber_pca_plane(
    points: np.ndarray,
    weights: np.ndarray,
    ref_normal: np.ndarray,
    n_irls: int = 4,
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """
    Fit an area-weighted IRLS Huber PCA plane `n . x = d`.

    Returns:
        normal: (3,) float64 unit normal aligned with `ref_normal`
        offset_d: float64 plane offset `d = n . origin`
        eigvals: (3,) float64 ascending eigenvalues (l0 <= l1 <= l2)
        rms: float64 weighted RMS point-to-plane distance
    """
    pts = np.asarray(points, dtype=np.float64)
    w0 = np.maximum(np.asarray(weights, dtype=np.float64), 1e-12)
    ref = np.asarray(ref_normal, dtype=np.float64)
    ref_n = float(np.linalg.norm(ref))
    ref = ref / ref_n if ref_n > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    if len(pts) < 3:
        w_sum = float(np.sum(w0))
        origin = np.sum(pts * w0[:, None], axis=0) / max(w_sum, 1e-12) if len(pts) else np.zeros(3)
        d_val = float(np.dot(ref, origin))
        res = (pts @ ref - d_val) if len(pts) else np.zeros(1)
        rms = float(np.sqrt(np.sum(w0 * res * res) / max(w_sum, 1e-12))) if len(pts) else 0.0
        return ref, d_val, np.zeros(3, dtype=np.float64), rms

    w = w0.copy()
    normal = ref.copy()
    origin = np.zeros(3, dtype=np.float64)
    eigvals = np.zeros(3, dtype=np.float64)

    for _ in range(int(n_irls)):
        w_sum = float(np.sum(w))
        if w_sum <= 1e-15:
            break
        origin = np.sum(pts * w[:, None], axis=0) / w_sum
        centered = pts - origin[None, :]
        cov = (centered * w[:, None]).T @ centered / w_sum
        eigvals, eigvecs = np.linalg.eigh(cov)
        cand = eigvecs[:, 0]
        if float(np.dot(cand, ref)) < 0.0:
            cand = -cand
        normal = cand

        dists = np.abs(centered @ normal)
        mad = 1.4826 * float(np.median(dists))
        delta = max(1.345 * mad, 1e-5)
        huber = np.where(dists <= delta, 1.0, delta / np.maximum(dists, 1e-12))
        w = w0 * huber

    n_norm = float(np.linalg.norm(normal))
    normal = normal / n_norm if n_norm > 1e-12 else ref.copy()
    if float(np.dot(normal, ref)) < 0.0:
        normal = -normal

    w_sum = float(np.sum(w))
    origin = np.sum(pts * w[:, None], axis=0) / max(w_sum, 1e-15)
    d_val = float(np.dot(normal, origin))

    w0_sum = float(np.sum(w0))
    res0 = pts @ normal - d_val
    rms = float(np.sqrt(np.sum(w0 * res0 * res0) / max(w0_sum, 1e-15)))
    return normal, d_val, np.maximum(eigvals, 0.0), rms


def _sanitize_json(obj: Any) -> Any:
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
        return [_sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(x) for x in obj]
    return obj


# ---------------------------------------------------------------------------
# Stage 2A: Paper 3 DCA on Cleaned Mesh
# ---------------------------------------------------------------------------

def run_stage_2a_paper3_dca(
    verts_in: np.ndarray,
    faces_in: np.ndarray,
    splats: dict[str, np.ndarray],
    z_base_hint: float | None,
    device: torch.device,
    *,
    outer_dca_iters: int = 12,
    n_outer_passes: int = 6,
    taubin_iters: int = 2,
) -> dict[str, Any]:
    """
    Stage 2A: Run Paper 3 Full-3D Normal-Crease DCA on the cleaned watertight mesh
    using `s3_03_paper3_dca_clay.py` GPU primitives.
    """
    t0 = time.perf_counter()
    verts_clean, faces_clean, dropped_deg = clay._sanitize_input_mesh(verts_in, faces_in)
    n_v = int(len(verts_clean))
    n_f = int(len(faces_clean))
    edges, fa_pairs, boundary_verts, topo_in = clay._extract_edge_topology(faces_clean, n_v)
    n_e = int(len(edges))

    splat_xyz = splats["xyz"]
    splat_conf = splats["conf_tilde"]
    splat_scales = splats.get("scales", None)

    w_vert_splat, w_face_splat, conf_stats = clay._compute_adaptive_confidence_from_splats(
        verts=verts_clean,
        faces=faces_clean,
        splat_xyz=splat_xyz,
        splat_conf=splat_conf,
        splat_scales=splat_scales,
    )
    edge_len_np, col_pairs_np, col_w_np = clay.build_collinear_edge_graph(
        verts_clean, edges, cos_thresh=0.80
    )
    fn_raw_np, _ = clay._compute_face_normals_np(verts_clean, faces_clean)
    thin_boost_np, v_local_len_np = clay._compute_thin_curvature_fidelity_boost(
        n_verts=n_v,
        edges=edges,
        fa_pairs=fa_pairs,
        edge_len_np=edge_len_np,
        face_normals_raw=fn_raw_np,
    )

    V0_t = torch.from_numpy(verts_clean.copy()).to(device)
    F_t = torch.from_numpy(faces_clean.astype(np.int64)).to(device)
    fp_t = (
        torch.from_numpy(fa_pairs[:, 0].astype(np.int64)).to(device)
        if n_e > 0
        else torch.zeros((0,), dtype=torch.long, device=device)
    )
    fm_t = (
        torch.from_numpy(fa_pairs[:, 1].astype(np.int64)).to(device)
        if n_e > 0
        else torch.zeros((0,), dtype=torch.long, device=device)
    )

    N0_raw_t, face_areas_t = clay._compute_face_normals_and_areas_gpu(V0_t, F_t)
    mean_area = max(float(face_areas_t.mean().item()), 1e-12)
    face_areas_norm = face_areas_t / mean_area
    if n_e > 0:
        med_len = max(float(np.median(edge_len_np)), 1e-12)
        edge_len_norm = torch.from_numpy(
            np.ascontiguousarray(edge_len_np / med_len, dtype=np.float32)
        ).to(device)
    else:
        med_len = 1.0
        edge_len_norm = torch.zeros((0,), dtype=torch.float32, device=device)

    w_fid_t = torch.from_numpy(w_face_splat.copy()).to(device)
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
        s_e=s_e_sec8,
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

    w_vert_pcg = (w_vert_splat * thin_boost_np).astype(np.float32)
    w_vert_t = torch.from_numpy(w_vert_pcg).to(device)
    thin_boost_t = torch.from_numpy(thin_boost_np).to(device)
    v_loc_len_t = torch.from_numpy(v_local_len_np).to(device)

    vert_int_diag: dict[str, Any] = {}
    V_snapped_t = clay.optimize_vertices_from_dca_normals_gpu(
        V0=V0_t,
        faces=F_t,
        N_star=N_star_t,
        face_areas=face_areas_norm,
        w_vert_data=w_vert_t,
        v_local_edge_len=v_loc_len_t,
        mu_data=0.65,
        mu_data_flat=0.12,
        thin_boost=thin_boost_t,
        tau_tang=0.12,
        cg_iters=65,
        max_edge_frac=0.30,
        max_cum_edge_frac=0.55,
        n_outer_passes=int(n_outer_passes),
        f_plus=fp_t,
        f_minus=fm_t,
        z_star=z_star_t,
        diag_out=vert_int_diag,
    )

    edges_t = (
        torch.from_numpy(edges.astype(np.int64)).to(device)
        if n_e > 0
        else torch.zeros((0, 2), dtype=torch.long, device=device)
    )
    bverts_t = torch.from_numpy(boundary_verts).to(device)

    V_taubin_t, taubin_max_disp = clay.apply_gentle_edge_locked_taubin_gpu(
        V_in=V_snapped_t,
        fa_edges_t=edges_t,
        z_star_t=z_star_t,
        w_vert_data=w_vert_t,
        v_local_edge_len=v_loc_len_t,
        boundary_verts_t=bverts_t,
        crease_lock_thresh=0.50,
        n_iters=int(taubin_iters),
        lam_tb=0.22,
        mu_tb=-0.228,
        faces_t=F_t,
        f_plus_t=fp_t,
        f_minus_t=fm_t,
        V_ref_t=V0_t,
    )

    V_star_t, z_star_t, base_cap_info = clay._snap_flat_trunk_base_cap_gpu(
        V_in=V_taubin_t,
        faces=F_t,
        fa_pairs_np=fa_pairs,
        z_star_t=z_star_t,
        z_base_hint=z_base_hint,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    verts_after_raw = V_star_t.cpu().numpy().astype(np.float32)
    z_star_np = z_star_t.cpu().numpy().astype(np.float32)
    N_star_np = clay._safe_unit_normals_np(N_star_t.cpu().numpy().astype(np.float32))

    del (
        V0_t, F_t, fp_t, fm_t, N0_raw_t, face_areas_t, face_areas_norm, edge_len_norm,
        w_fid_t, col_e1_t, col_e2_t, col_w_raw_t, w_edge_sec8, s_e_sec8, col_w_sec8,
        N0_guided_t, N_star_t, z_star_t, w_vert_t, thin_boost_t, v_loc_len_t,
        V_snapped_t, edges_t, bverts_t, V_taubin_t, V_star_t,
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()

    V_dca, repaired_tris = clay._guard_nondegenerate_vertices(verts_clean, verts_after_raw, faces_clean)
    z_base_resolved: float | None = base_cap_info.get("base_cap_z", None)
    if z_base_resolved is None and z_base_hint is not None and math.isfinite(float(z_base_hint)):
        z_base_resolved = float(z_base_hint)

    # Lock N_star on flat base cap faces to [0, 0, -1]
    if z_base_resolved is not None and n_f > 0:
        fn_dca, _ = clay._compute_face_normals_np(V_dca, faces_clean)
        z_span = max(float(V_dca[:, 2].max() - V_dca[:, 2].min()), 1e-6)
        fc_z = V_dca[faces_clean, 2].mean(axis=1)
        all_on_base = np.all(
            np.abs(V_dca[faces_clean, 2] - z_base_resolved) <= max(1.5e-3 * z_span, 5e-4),
            axis=1,
        )
        is_cap = all_on_base | ((fc_z <= z_base_resolved + 0.015 * z_span) & (fn_dca[:, 2] < -0.65))
        if np.any(is_cap):
            N_star_np[is_cap] = np.array([0.0, 0.0, -1.0], dtype=np.float32)

    dca_quality = clay._compute_dca_quality_stats(
        verts_before=verts_clean,
        verts_after=V_dca,
        faces_before=faces_clean,
        faces_after=faces_clean,
        fa_pairs_before=fa_pairs,
        z_star_before=z_star_np,
        N_star=N_star_np,
    )

    return {
        "verts_dca": np.ascontiguousarray(V_dca, dtype=np.float32),
        "faces": np.ascontiguousarray(faces_clean, dtype=np.int32),
        "dca_face_normals": np.ascontiguousarray(N_star_np, dtype=np.float32),
        "crease_z": np.ascontiguousarray(z_star_np, dtype=np.float32),
        "crease_edges": np.ascontiguousarray(edges, dtype=np.int32),
        "fa_pairs": np.ascontiguousarray(fa_pairs, dtype=np.int32),
        "thin_boost": thin_boost_np,
        "z_base": z_base_resolved,
        "summary": {
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "dropped_degenerate_input": int(dropped_deg),
            "input_topology": topo_in,
            "outer_dca_iters": int(outer_dca_iters),
            "n_outer_passes": int(n_outer_passes),
            "taubin_iters": int(taubin_iters),
            "taubin_max_disp_world": round(float(taubin_max_disp), 6),
            "repaired_near_degenerate_tris": int(repaired_tris),
            "dc_identity_error": float(dca_diag["dc_identity_error"]),
            "dc_monotonic_verified": bool(dca_diag["dc_monotonic_verified"]),
            "confidence_stats": conf_stats,
            "section8_edge_norm": sec8_stats,
            "vertex_integration_guard": vert_int_diag,
            "base_cap_info": base_cap_info,
            "quality": dca_quality,
        },
    }


# ---------------------------------------------------------------------------
# Stage 2B: Global Planar Facet Segmentation & Merging
# ---------------------------------------------------------------------------

def _detect_base_cap_and_twig_masks(
    verts: np.ndarray,
    faces: np.ndarray,
    dca_normals: np.ndarray,
    fa_pairs: np.ndarray,
    f_nbr: np.ndarray,
    f_edge: np.ndarray,
    crease_z: np.ndarray,
    z_base: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Stage 2B(a): Identify dedicated flat base cap faces and protect thin twig/branch
    triangles using local curvature (median incident dihedral), face area, edge length,
    and DCA-vs-geometric normal consistency.
    """
    n_f = int(len(faces))
    fn_geo, face_areas, face_centroids = _compute_face_geom_f64(verts, faces)
    n_dca, _ = _safe_unit_f64(dca_normals)

    v = np.asarray(verts, dtype=np.float64)
    z_min = float(v[:, 2].min())
    z_max = float(v[:, 2].max())
    z_span = max(z_max - z_min, 1e-6)

    is_base_face = np.zeros(n_f, dtype=bool)
    if z_base is not None and math.isfinite(float(z_base)):
        tol_z = max(1.5e-3 * z_span, 5e-4)
        all_on_base = np.all(np.abs(v[faces, 2] - float(z_base)) <= tol_z, axis=1)
        near_down = (
            (face_centroids[:, 2] <= float(z_base) + 0.015 * z_span)
            & (fn_geo[:, 2] < -0.70)
            & (n_dca[:, 2] < -0.70)
        )
        is_base_face = all_on_base | near_down

    # Per-face mean edge length
    l01 = np.linalg.norm(v[faces[:, 1]] - v[faces[:, 0]], axis=1)
    l12 = np.linalg.norm(v[faces[:, 2]] - v[faces[:, 1]], axis=1)
    l20 = np.linalg.norm(v[faces[:, 0]] - v[faces[:, 2]], axis=1)
    f_edge_len = (l01 + l12 + l20) * (1.0 / 3.0)
    med_edge_len = max(float(np.median(f_edge_len)), 1e-6)
    med_area = max(float(np.median(face_areas[face_areas > 1e-12])) if np.any(face_areas > 1e-12) else 1e-6, 1e-12)

    # Compute per-edge dihedral angles (geometric and DCA) and project onto (F, 3)
    if len(fa_pairs) > 0:
        dots_geo = np.clip(np.sum(fn_geo[fa_pairs[:, 0]] * fn_geo[fa_pairs[:, 1]], axis=1), -1.0, 1.0)
        dots_dca = np.clip(np.sum(n_dca[fa_pairs[:, 0]] * n_dca[fa_pairs[:, 1]], axis=1), -1.0, 1.0)
        edge_dih_geo = np.degrees(np.arccos(dots_geo))
        edge_dih_dca = np.degrees(np.arccos(dots_dca))

        valid_e = f_edge >= 0
        safe_e = np.maximum(f_edge, 0)
        f_dih_geo = np.where(valid_e, edge_dih_geo[safe_e], 0.0)
        f_dih_dca = np.where(valid_e, edge_dih_dca[safe_e], 0.0)
        f_cz = np.where(valid_e, crease_z[safe_e], 0.0)
    else:
        f_dih_geo = np.zeros((n_f, 3), dtype=np.float64)
        f_dih_dca = np.zeros((n_f, 3), dtype=np.float64)
        f_cz = np.zeros((n_f, 3), dtype=np.float64)

    # Median of 3 edge dihedrals distinguishes thin curved tubes (at least 2 curved edges)
    # from flat facets bordering a single sharp crease (only 1 high-dihedral edge).
    med_dih_geo = np.median(f_dih_geo, axis=1)
    med_dih_dca = np.median(f_dih_dca, axis=1)
    n_sharp_edges = np.sum(f_cz >= 0.5, axis=1)
    geo_dca_dot = np.sum(fn_geo * n_dca, axis=1)

    is_twig_protected = (~is_base_face) & (
        ((med_dih_dca > 16.0) & (med_dih_geo > 20.0))
        | ((geo_dca_dot < math.cos(math.radians(36.0))) & (med_dih_geo > 22.0))
        | (
            (face_areas < 0.25 * med_area)
            & (f_edge_len < 0.78 * med_edge_len)
            & (med_dih_geo > 20.0)
        )
        | ((n_sharp_edges >= 3) & (face_areas < 0.50 * med_area))
    )

    return is_base_face, is_twig_protected, fn_geo, face_areas, face_centroids


def _fit_all_facet_planes(
    facet_ids: np.ndarray,
    face_centroids: np.ndarray,
    face_areas: np.ndarray,
    dca_normals: np.ndarray,
    n_facets: int,
    has_base_facet: bool,
    z_base: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit area-weighted Huber PCA planes `(n_k, d_k)` for every facet `0..n_facets-1`.
    Facet 0 is locked to `n=[0,0,-1], d=-z_base` when `has_base_facet` is True.

    Returns:
        normals: (K, 3) float64
        offsets: (K,) float64 (`n_k . x = d_k`)
        rms_arr: (K,) float64
        planarity_ratio: (K,) float64 (`sqrt(l0) / max(sqrt(l1), 1e-8)`)
        areas_k: (K,) float64
    """
    normals = np.zeros((n_facets, 3), dtype=np.float64)
    normals[:, 2] = 1.0
    offsets = np.zeros((n_facets,), dtype=np.float64)
    rms_arr = np.zeros((n_facets,), dtype=np.float64)
    planarity_ratio = np.zeros((n_facets,), dtype=np.float64)
    areas_k = np.zeros((n_facets,), dtype=np.float64)

    valid = facet_ids >= 0
    if not np.any(valid):
        return normals, offsets, rms_arr, planarity_ratio, areas_k

    idx_valid = np.flatnonzero(valid)
    lbl_valid = facet_ids[idx_valid]
    order = np.argsort(lbl_valid, kind="mergesort")
    sorted_lbl = lbl_valid[order]
    sorted_f = idx_valid[order]

    uniq_k, starts, counts = np.unique(sorted_lbl, return_index=True, return_counts=True)
    for k_raw, s0, cnt in zip(uniq_k, starts, counts):
        k = int(k_raw)
        if k < 0 or k >= n_facets:
            continue
        f_idx = sorted_f[s0 : s0 + cnt]
        w_f = face_areas[f_idx]
        a_sum = float(np.sum(w_f))
        areas_k[k] = a_sum

        if has_base_facet and k == 0 and z_base is not None:
            normals[0] = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            offsets[0] = -float(z_base)
            res = face_centroids[f_idx] @ normals[0] - offsets[0]
            rms_arr[0] = float(np.sqrt(np.sum(w_f * res * res) / max(a_sum, 1e-15)))
            planarity_ratio[0] = 0.0
            continue

        ref_n = np.sum(dca_normals[f_idx] * w_f[:, None], axis=0)
        n_k, d_k, eigvals, rms_k = _fit_huber_pca_plane(
            face_centroids[f_idx], w_f, ref_n, n_irls=4
        )
        normals[k] = n_k
        offsets[k] = d_k
        rms_arr[k] = rms_k
        planarity_ratio[k] = float(
            math.sqrt(max(eigvals[0], 0.0)) / max(math.sqrt(max(eigvals[1], 0.0)), 1e-8)
        )

    return normals, offsets, rms_arr, planarity_ratio, areas_k


def _split_drifting_component_bfs(
    comp_faces: np.ndarray,
    f_nbr: np.ndarray,
    f_edge: np.ndarray,
    crease_z: np.ndarray,
    dca_normals: np.ndarray,
    face_areas: np.ndarray,
    step_cos: float,
    cone_cos: float,
) -> list[np.ndarray]:
    """Sub-split a region-grown component whose normals drift beyond `cone_cos`."""
    in_comp = set(int(f) for f in comp_faces)
    # Seed deterministically from largest-area faces first
    ordered_seeds = comp_faces[np.argsort(-face_areas[comp_faces], kind="mergesort")]
    visited: set[int] = set()
    patches: list[np.ndarray] = []

    for seed_raw in ordered_seeds:
        seed = int(seed_raw)
        if seed in visited:
            continue
        visited.add(seed)
        patch = [seed]
        w_sum = float(face_areas[seed])
        n_acc = dca_normals[seed] * w_sum
        q = deque([seed])
        while q:
            cur = q.popleft()
            n_cur = dca_normals[cur]
            n_norm = float(np.linalg.norm(n_acc))
            n_mean = n_acc / n_norm if n_norm > 1e-12 else n_cur
            for slot in range(3):
                nb = int(f_nbr[cur, slot])
                if nb < 0 or nb in visited or nb not in in_comp:
                    continue
                e_id = int(f_edge[cur, slot])
                if e_id >= 0 and crease_z[e_id] >= 0.5:
                    continue
                n_nb = dca_normals[nb]
                if float(np.dot(n_cur, n_nb)) < step_cos:
                    continue
                if float(np.dot(n_mean, n_nb)) < cone_cos:
                    continue
                visited.add(nb)
                patch.append(nb)
                w_nb = float(face_areas[nb])
                w_sum += w_nb
                n_acc = n_acc + n_nb * w_nb
                q.append(nb)
        patches.append(np.asarray(patch, dtype=np.int32))
    return patches


def _compact_facet_labels(
    facet_ids: np.ndarray,
    has_base_facet: bool,
    is_base_face: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Compact active facet IDs to contiguous `0..K-1`, keeping base cap at `0` if present."""
    out = np.full(len(facet_ids), -1, dtype=np.int32)
    next_id = 0
    if has_base_facet and np.any(is_base_face):
        out[is_base_face] = 0
        next_id = 1
    non_base_mask = (facet_ids >= (1 if has_base_facet else 0)) & (~is_base_face)
    if np.any(non_base_mask):
        uniq = np.unique(facet_ids[non_base_mask])
        remap = np.full(int(uniq.max()) + 1, -1, dtype=np.int32)
        remap[uniq] = np.arange(next_id, next_id + len(uniq), dtype=np.int32)
        out[non_base_mask] = remap[facet_ids[non_base_mask]]
        next_id += len(uniq)
    return out, next_id


def _prune_and_split_disconnected_facets(
    facet_ids: np.ndarray,
    fa_pairs: np.ndarray,
    face_areas: np.ndarray,
    min_patch_area: float,
    min_patch_faces: int,
    has_base_facet: bool,
    is_base_face: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Keep each non-base facet connected during VSA and drop sub-threshold fragments to -1."""
    n_f = int(len(facet_ids))
    out = np.full(n_f, -1, dtype=np.int32)
    next_id = 0
    if has_base_facet and np.any(is_base_face):
        out[is_base_face] = 0
        next_id = 1

    eligible = (facet_ids >= (1 if has_base_facet else 0)) & (~is_base_face)
    if not np.any(eligible) or len(fa_pairs) == 0:
        return out, next_id

    f0 = fa_pairs[:, 0]
    f1 = fa_pairs[:, 1]
    same = eligible[f0] & eligible[f1] & (facet_ids[f0] == facet_ids[f1])
    if np.any(same):
        row = np.concatenate([f0[same], f1[same]])
        col = np.concatenate([f1[same], f0[same]])
        adj = csr_matrix((np.ones(len(row), dtype=np.uint8), (row, col)), shape=(n_f, n_f))
        n_c, c_id = connected_components(adj, directed=False)
    else:
        n_c = n_f
        c_id = np.arange(n_f, dtype=np.int32)

    elig_idx = np.flatnonzero(eligible)
    c_elig = c_id[elig_idx]
    c_areas = np.bincount(c_elig, weights=face_areas[elig_idx], minlength=n_c)
    c_counts = np.bincount(c_elig, minlength=n_c)
    keep_c = (c_areas >= min_patch_area) & (c_counts >= min_patch_faces)
    kept_ids = np.flatnonzero(keep_c)
    if len(kept_ids) > 0:
        remap = np.full(n_c, -1, dtype=np.int32)
        remap[kept_ids] = np.arange(next_id, next_id + len(kept_ids), dtype=np.int32)
        out[elig_idx] = remap[c_elig]
        next_id += len(kept_ids)
    return out, next_id


def run_stage_2b_global_planar_segmentation(
    verts: np.ndarray,
    faces: np.ndarray,
    dca_normals: np.ndarray,
    fa_pairs: np.ndarray,
    crease_z: np.ndarray,
    z_base: float | None,
    *,
    grow_angle_deg: float = 12.0,
    min_patch_area_ratio: float = 0.00025,
    min_patch_faces: int = 6,
    vsa_iters: int = 7,
    merge_angle_deg: float = 13.0,
    merge_rms_ratio: float = 0.006,
) -> dict[str, Any]:
    """
    Stage 2B: Global Planar Facet Segmentation (region growing + VSA/Lloyd) +
    Agglomerative Global Plane Merging with thin-twig protection and base-cap locking.
    """
    t0 = time.perf_counter()
    n_v = int(len(verts))
    n_f = int(len(faces))
    bbox_diag = max(float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))), 1e-6)

    f_nbr, f_edge = _build_face_adjacency(faces, n_v, fa_pairs)
    is_base_face, is_twig_protected, fn_geo, face_areas, face_centroids = (
        _detect_base_cap_and_twig_masks(
            verts, faces, dca_normals, fa_pairs, f_nbr, f_edge, crease_z, z_base
        )
    )
    n_dca, _ = _safe_unit_f64(dca_normals)

    total_area = max(float(np.sum(face_areas)), 1e-12)
    min_patch_area = float(min_patch_area_ratio) * total_area
    has_base_facet = bool(z_base is not None and np.any(is_base_face))
    eligible = (~is_base_face) & (~is_twig_protected) & (face_areas > 1e-12)

    # --- 2B(b-1): Initial region growing using dca_face_normals (angle < 12 deg, crease_z < 0.5) ---
    step_cos = math.cos(math.radians(float(grow_angle_deg)))
    cone_cos = math.cos(math.radians(max(float(grow_angle_deg) * 1.65, 18.0)))

    facet_ids = np.full(n_f, -1, dtype=np.int32)
    next_id = 0
    if has_base_facet:
        facet_ids[is_base_face] = 0
        next_id = 1

    if len(fa_pairs) > 0 and np.any(eligible):
        f0 = fa_pairs[:, 0]
        f1 = fa_pairs[:, 1]
        dots_e = np.sum(n_dca[f0] * n_dca[f1], axis=1)
        link = eligible[f0] & eligible[f1] & (crease_z < 0.5) & (dots_e >= step_cos)
        if np.any(link):
            row = np.concatenate([f0[link], f1[link]])
            col = np.concatenate([f1[link], f0[link]])
            adj = csr_matrix((np.ones(len(row), dtype=np.uint8), (row, col)), shape=(n_f, n_f))
            n_c, c_id = connected_components(adj, directed=False)
        else:
            n_c = n_f
            c_id = np.arange(n_f, dtype=np.int32)

        elig_idx = np.flatnonzero(eligible)
        c_elig = c_id[elig_idx]
        order = np.argsort(c_elig, kind="mergesort")
        s_c = c_elig[order]
        s_f = elig_idx[order]
        _, starts, counts = np.unique(s_c, return_index=True, return_counts=True)

        for s0, cnt in zip(starts, counts):
            if cnt < min_patch_faces:
                continue
            comp_f = s_f[s0 : s0 + cnt]
            comp_area = float(np.sum(face_areas[comp_f]))
            if comp_area < min_patch_area:
                continue
            # Check if the connected component drifts gradually across a curved region
            mean_n = np.sum(n_dca[comp_f] * face_areas[comp_f, None], axis=0)
            mn_norm = float(np.linalg.norm(mean_n))
            mean_n = mean_n / mn_norm if mn_norm > 1e-12 else n_dca[comp_f[0]]
            min_dot = float(np.min(n_dca[comp_f] @ mean_n))
            if min_dot < cone_cos and cnt > min_patch_faces * 2:
                sub_patches = _split_drifting_component_bfs(
                    comp_f, f_nbr, f_edge, crease_z, n_dca, face_areas, step_cos, cone_cos
                )
            else:
                sub_patches = [comp_f]

            for sp in sub_patches:
                if len(sp) >= min_patch_faces and float(np.sum(face_areas[sp])) >= min_patch_area:
                    facet_ids[sp] = next_id
                    next_id += 1

    n_initial_facets = next_id

    # --- 2B(b-2): VSA / Lloyd iterations (Huber PCA plane fit + boundary face reassignment) ---
    cos_admit_dca = math.cos(math.radians(22.0))
    cos_admit_geo = math.cos(math.radians(34.0))
    cos_cross_crease = math.cos(math.radians(13.0))
    max_assign_dist = 0.010 * bbox_diag
    max_cross_crease_dist = 0.0045 * bbox_diag
    dist_scale = max(0.0055 * bbox_diag, 1e-5)

    n_facets = next_id
    facet_normals, facet_offsets, facet_rms, facet_planarity, facet_areas = _fit_all_facet_planes(
        facet_ids, face_centroids, face_areas, n_dca, n_facets, has_base_facet, z_base
    )

    non_base_min_id = 1 if has_base_facet else 0
    valid_nbr = f_nbr >= 0
    safe_nbr = np.maximum(f_nbr, 0)
    safe_edge = np.maximum(f_edge, 0)
    nbr_is_crease = np.where(valid_nbr & (f_edge >= 0), crease_z[safe_edge] >= 0.5, False)

    for _it in range(int(vsa_iters)):
        if n_facets <= non_base_min_id:
            break
        nb_lbl = np.where(valid_nbr, facet_ids[safe_nbr], -1)
        # Disallow non-base faces from stealing base facet 0
        if has_base_facet:
            nb_lbl = np.where(nb_lbl == 0, -1, nb_lbl)
        cands = np.column_stack([facet_ids, nb_lbl])  # (F, 4)
        diff_from_self = np.any(nb_lbl != facet_ids[:, None], axis=1)
        has_any_cand = np.any(cands >= non_base_min_id, axis=1)
        bnd_idx = np.flatnonzero(eligible & diff_from_self & has_any_cand)

        if len(bnd_idx) > 0:
            c_b = cands[bnd_idx]  # (B, 4)
            is_cand_valid = c_b >= non_base_min_id
            safe_c = np.where(is_cand_valid, c_b, 0)

            n_cand = facet_normals[safe_c]  # (B, 4, 3)
            d_cand = facet_offsets[safe_c]  # (B, 4)

            cent_b = face_centroids[bnd_idx]  # (B, 3)
            ndca_b = n_dca[bnd_idx]  # (B, 3)
            ngeo_b = fn_geo[bnd_idx]  # (B, 3)

            dot_dca = np.einsum("bkd,bd->bk", n_cand, ndca_b)
            dot_geo = np.einsum("bkd,bd->bk", n_cand, ngeo_b)
            dist_p = np.abs(np.einsum("bkd,bd->bk", n_cand, cent_b) - d_cand)

            # Column 0 is current facet (no crease crossed); columns 1..3 correspond to nbr slots 0..2
            crossed_crease = np.column_stack(
                [np.zeros(len(bnd_idx), dtype=bool), nbr_is_crease[bnd_idx]]
            )
            # If candidate equals current facet, it does not cross a crease
            crossed_crease = crossed_crease & (c_b != facet_ids[bnd_idx, None])

            admit_normal = (
                is_cand_valid
                & (dot_dca >= cos_admit_dca)
                & (dot_geo >= cos_admit_geo)
                & (dist_p <= max_assign_dist)
            )
            admit_crease = (
                (~crossed_crease)
                | ((dot_dca >= cos_cross_crease) & (dist_p <= max_cross_crease_dist))
            )
            admit = admit_normal & admit_crease

            # Cohen-Steiner L^{2,1} normal error + plane distance penalty + mild hysteresis on self
            cost = (
                1.0 * (1.0 - dot_dca)
                + 0.35 * (1.0 - dot_geo)
                + 0.45 * ((dist_p / dist_scale) ** 2)
            )
            cost[:, 0] *= 0.94  # mild hysteresis to avoid ping-ponging on boundary ties
            cost = np.where(admit, cost, 1e9)

            best_col = np.argmin(cost, axis=1)
            best_cost = cost[np.arange(len(bnd_idx)), best_col]
            best_lbl = np.where(best_cost < 1e8, c_b[np.arange(len(bnd_idx)), best_col], -1)
            facet_ids[bnd_idx] = best_lbl.astype(np.int32)

        # Keep facets connected and prune tiny fragments
        facet_ids, n_facets = _prune_and_split_disconnected_facets(
            facet_ids,
            fa_pairs,
            face_areas,
            min_patch_area,
            min_patch_faces,
            has_base_facet,
            is_base_face,
        )
        facet_normals, facet_offsets, facet_rms, facet_planarity, facet_areas = (
            _fit_all_facet_planes(
                facet_ids, face_centroids, face_areas, n_dca, n_facets, has_base_facet, z_base
            )
        )

    # Filter out non-planar curved/tubular patches after VSA
    max_patch_rms = 0.012 * bbox_diag
    max_patch_planarity = 0.30
    for k in range(non_base_min_id, n_facets):
        if (
            facet_areas[k] < min_patch_area
            or facet_rms[k] > max_patch_rms
            or facet_planarity[k] > max_patch_planarity
        ):
            facet_ids[facet_ids == k] = -1

    facet_ids, n_facets = _compact_facet_labels(facet_ids, has_base_facet, is_base_face)
    facet_normals, facet_offsets, facet_rms, facet_planarity, facet_areas = _fit_all_facet_planes(
        facet_ids, face_centroids, face_areas, n_dca, n_facets, has_base_facet, z_base
    )
    n_pre_merge_facets = n_facets

    # --- 2B(c): Global Plane Merging (agglomerative on (n_k, d_k)) ---
    merge_cos = math.cos(math.radians(float(merge_angle_deg)))
    merge_rms_thresh = float(merge_rms_ratio) * bbox_diag
    nearby_radius = 0.08 * bbox_diag

    # Pre-collect face lists, centroids, and bboxes per non-base facet
    k_faces: dict[int, np.ndarray] = {}
    k_centroid: dict[int, np.ndarray] = {}
    k_bmin: dict[int, np.ndarray] = {}
    k_bmax: dict[int, np.ndarray] = {}

    valid_f = np.flatnonzero(facet_ids >= non_base_min_id)
    if len(valid_f) > 0:
        lbl_v = facet_ids[valid_f]
        ord_v = np.argsort(lbl_v, kind="mergesort")
        s_lbl = lbl_v[ord_v]
        s_f = valid_f[ord_v]
        uniq_k, starts, counts = np.unique(s_lbl, return_index=True, return_counts=True)
        for k_raw, s0, cnt in zip(uniq_k, starts, counts):
            k = int(k_raw)
            f_arr = s_f[s0 : s0 + cnt]
            k_faces[k] = f_arr
            w_f = face_areas[f_arr]
            pts = face_centroids[f_arr]
            k_centroid[k] = np.sum(pts * w_f[:, None], axis=0) / max(float(np.sum(w_f)), 1e-15)
            k_bmin[k] = pts.min(axis=0)
            k_bmax[k] = pts.max(axis=0)

    # Candidate pairs: adjacent facets + nearby facets (via bbox-expanded cKDTree)
    cand_pairs: set[tuple[int, int]] = set()
    if len(fa_pairs) > 0:
        la = facet_ids[fa_pairs[:, 0]]
        lb = facet_ids[fa_pairs[:, 1]]
        adj_m = (la >= non_base_min_id) & (lb >= non_base_min_id) & (la != lb)
        if np.any(adj_m):
            a_arr = np.minimum(la[adj_m], lb[adj_m])
            b_arr = np.maximum(la[adj_m], lb[adj_m])
            pairs_ab = np.unique(np.column_stack([a_arr, b_arr]), axis=0)
            for a_i, b_i in pairs_ab:
                cand_pairs.add((int(a_i), int(b_i)))

    active_ks = sorted(k_faces.keys())
    if len(active_ks) >= 2:
        cents_arr = np.vstack([k_centroid[k] for k in active_ks])
        # Use bounding sphere radius + nearby_radius for safe nearby search
        radii = np.array(
            [0.5 * float(np.linalg.norm(k_bmax[k] - k_bmin[k])) for k in active_ks],
            dtype=np.float64,
        )
        max_query_r = min(float(np.percentile(radii, 90)) * 2.0 + nearby_radius, 0.35 * bbox_diag)
        tree = cKDTree(cents_arr)
        for i_idx, pairs_j in enumerate(tree.query_ball_tree(tree, r=max_query_r)):
            ka = active_ks[i_idx]
            for j_idx in pairs_j:
                if j_idx <= i_idx:
                    continue
                kb = active_ks[j_idx]
                # Require bbox gap <= nearby_radius AND normal alignment before plane RMS check
                gap = np.maximum(0.0, np.maximum(k_bmin[ka] - k_bmax[kb], k_bmin[kb] - k_bmax[ka]))
                if float(np.linalg.norm(gap)) <= nearby_radius:
                    if float(np.dot(facet_normals[ka], facet_normals[kb])) >= merge_cos:
                        cand_pairs.add((ka, kb))

    # Agglomerative priority-queue merging
    active_set = set(active_ks)
    k_ver = {k: 0 for k in active_ks}
    k_n = {k: facet_normals[k].copy() for k in active_ks}
    k_d = {k: float(facet_offsets[k]) for k in active_ks}
    k_adj: dict[int, set[int]] = {k: set() for k in active_ks}
    for ka, kb in cand_pairs:
        k_adj[ka].add(kb)
        k_adj[kb].add(ka)

    def _eval_merge_pair(ka: int, kb: int) -> tuple[float, np.ndarray, float] | None:
        dot_ab = float(np.dot(k_n[ka], k_n[kb]))
        if dot_ab < merge_cos:
            return None
        fa_arr = k_faces[ka]
        fb_arr = k_faces[kb]
        f_union = np.concatenate([fa_arr, fb_arr])
        w_u = face_areas[f_union]
        pts_u = face_centroids[f_union]
        ref_n = np.sum(n_dca[f_union] * w_u[:, None], axis=0)
        n_ab, d_ab, _, rms_u = _fit_huber_pca_plane(pts_u, w_u, ref_n, n_irls=3)
        if rms_u >= merge_rms_thresh:
            return None
        # Check mutual RMS of both patches individually to the combined plane
        res_a = face_centroids[fa_arr] @ n_ab - d_ab
        wa = face_areas[fa_arr]
        rms_a = float(np.sqrt(np.sum(wa * res_a * res_a) / max(float(np.sum(wa)), 1e-15)))
        if rms_a >= merge_rms_thresh:
            return None
        res_b = face_centroids[fb_arr] @ n_ab - d_ab
        wb = face_areas[fb_arr]
        rms_b = float(np.sqrt(np.sum(wb * res_b * res_b) / max(float(np.sum(wb)), 1e-15)))
        if rms_b >= merge_rms_thresh:
            return None
        mutual_rms = max(rms_a, rms_b, rms_u)
        ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, dot_ab))))
        score = (mutual_rms / max(merge_rms_thresh, 1e-9)) + 0.5 * (ang_deg / max(merge_angle_deg, 1e-6))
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
        # Merge smaller patch into larger patch (tie-break by smaller id)
        if len(k_faces[kb]) > len(k_faces[ka]):
            ka, kb = kb, ka
        k_faces[ka] = np.concatenate([k_faces[ka], k_faces[kb]])
        k_n[ka] = n_ab
        k_d[ka] = d_ab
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

    # Rebuild facet_ids from merged clusters
    facet_ids_merged = np.full(n_f, -1, dtype=np.int32)
    if has_base_facet:
        facet_ids_merged[is_base_face] = 0
    for k in sorted(active_set):
        facet_ids_merged[k_faces[k]] = k

    facet_ids, n_facets = _compact_facet_labels(facet_ids_merged, has_base_facet, is_base_face)
    facet_normals, facet_offsets, facet_rms, facet_planarity, facet_areas = _fit_all_facet_planes(
        facet_ids, face_centroids, face_areas, n_dca, n_facets, has_base_facet, z_base
    )

    # 1 final gentle boundary settling pass onto merged planes
    if n_facets > non_base_min_id:
        nb_lbl = np.where(valid_nbr, facet_ids[safe_nbr], -1)
        if has_base_facet:
            nb_lbl = np.where(nb_lbl == 0, -1, nb_lbl)
        cands = np.column_stack([facet_ids, nb_lbl])
        bnd_idx = np.flatnonzero(
            eligible & np.any(nb_lbl != facet_ids[:, None], axis=1) & np.any(cands >= non_base_min_id, axis=1)
        )
        if len(bnd_idx) > 0:
            c_b = cands[bnd_idx]
            is_cv = c_b >= non_base_min_id
            safe_c = np.where(is_cv, c_b, 0)
            n_cand = facet_normals[safe_c]
            d_cand = facet_offsets[safe_c]
            dot_dca = np.einsum("bkd,bd->bk", n_cand, n_dca[bnd_idx])
            dot_geo = np.einsum("bkd,bd->bk", n_cand, fn_geo[bnd_idx])
            dist_p = np.abs(np.einsum("bkd,bd->bk", n_cand, face_centroids[bnd_idx]) - d_cand)
            admit = is_cv & (dot_dca >= cos_admit_dca) & (dot_geo >= cos_admit_geo) & (dist_p <= max_assign_dist)
            cost = 1.0 * (1.0 - dot_dca) + 0.35 * (1.0 - dot_geo) + 0.45 * ((dist_p / dist_scale) ** 2)
            cost[:, 0] *= 0.95
            cost = np.where(admit, cost, 1e9)
            best_col = np.argmin(cost, axis=1)
            best_cost = cost[np.arange(len(bnd_idx)), best_col]
            facet_ids[bnd_idx] = np.where(
                best_cost < 1e8, c_b[np.arange(len(bnd_idx)), best_col], facet_ids[bnd_idx]
            ).astype(np.int32)

        facet_ids, n_facets = _compact_facet_labels(facet_ids, has_base_facet, is_base_face)
        facet_normals, facet_offsets, facet_rms, facet_planarity, facet_areas = _fit_all_facet_planes(
            facet_ids, face_centroids, face_areas, n_dca, n_facets, has_base_facet, z_base
        )

    planar_mask = facet_ids >= 0
    planar_area_pct = 100.0 * float(np.sum(face_areas[planar_mask])) / total_area
    mean_planar_rms = (
        float(np.sum(facet_rms * facet_areas) / max(float(np.sum(facet_areas)), 1e-15))
        if n_facets > 0
        else 0.0
    )

    return {
        "facet_ids": facet_ids.astype(np.int32),
        "facet_normals": facet_normals.astype(np.float64),
        "facet_offsets": facet_offsets.astype(np.float64),
        "has_base_facet": has_base_facet,
        "is_base_face": is_base_face,
        "is_twig_protected": is_twig_protected,
        "summary": {
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "bbox_diag": round(bbox_diag, 6),
            "total_area": round(total_area, 6),
            "min_patch_area": round(min_patch_area, 6),
            "has_base_facet": has_base_facet,
            "base_cap_faces": int(np.count_nonzero(is_base_face)),
            "twig_protected_faces": int(np.count_nonzero(is_twig_protected)),
            "initial_facets": int(n_initial_facets),
            "pre_merge_facets": int(n_pre_merge_facets),
            "global_merges": int(n_merges),
            "final_facets": int(n_facets),
            "planar_faces": int(np.count_nonzero(planar_mask)),
            "non_planar_faces": int(np.count_nonzero(~planar_mask)),
            "planar_area_pct": round(planar_area_pct, 2),
            "area_weighted_plane_rms_before_qef": round(mean_planar_rms, 6),
        },
    }


# ---------------------------------------------------------------------------
# Stage 2C: Facet Boundary Seam Straightening
# ---------------------------------------------------------------------------

def _oriented_edge_opposite(tri: np.ndarray, u: int, v: int) -> tuple[int, int]:
    """
    Given triangle `tri = (a, b, c)` containing edge `(u, v)`, return `(direction, opp)`
    where `direction = +1` if `u -> v` is cyclic in `tri`, `-1` if `v -> u` is cyclic,
    and `opp` is the third vertex.
    """
    a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
    if a == u and b == v:
        return 1, c
    if b == u and c == v:
        return 1, a
    if c == u and a == v:
        return 1, b
    if a == v and b == u:
        return -1, c
    if b == v and c == u:
        return -1, a
    if c == v and a == u:
        return -1, b
    return 0, -1


def run_stage_2c_seam_straightening(
    verts: np.ndarray,
    faces: np.ndarray,
    dca_normals: np.ndarray,
    facet_ids: np.ndarray,
    facet_normals: np.ndarray,
    facet_offsets: np.ndarray,
    has_base_facet: bool,
    is_base_face: np.ndarray,
    is_twig_protected: np.ndarray,
    z_base: float | None,
    *,
    ear_passes: int = 4,
    flip_passes: int = 2,
) -> dict[str, Any]:
    """
    Stage 2C: Fix staircase zig-zag faces along facet boundaries via:
      1. Single-face ear relabeling when 2+ edges touch a neighbor facet and plane fit improves.
      2. Manifold-safe edge flips aligning boundary edges with `n_A x n_B` (0 flips, 0 non-manifold).
    """
    t0 = time.perf_counter()
    n_v = int(len(verts))
    faces_out = faces.copy().astype(np.int32)
    fids = facet_ids.copy().astype(np.int32)
    n_dca = clay._safe_unit_normals_np(dca_normals).astype(np.float64)
    v64 = np.asarray(verts, dtype=np.float64)
    bbox_diag = max(float(np.linalg.norm(v64.max(axis=0) - v64.min(axis=0))), 1e-6)
    dist_scale = max(0.0055 * bbox_diag, 1e-5)
    non_base_min_id = 1 if has_base_facet else 0

    fn_geo, face_areas, face_centroids = _compute_face_geom_f64(v64, faces_out)
    edges, fa_pairs, _, _ = clay._extract_edge_topology(faces_out, n_v)
    f_nbr, _ = _build_face_adjacency(faces_out, n_v, fa_pairs)

    # --- 2C-1: Single-face ear relabeling ---
    total_ears_relabeled = 0
    fn_k = facet_normals.copy()
    fd_k = facet_offsets.copy()
    max_ear_dist = 0.009 * bbox_diag
    cos_ear_dca = math.cos(math.radians(24.0))

    for _ in range(int(ear_passes)):
        valid_n = f_nbr >= 0
        nb_l = np.where(valid_n, fids[np.maximum(f_nbr, 0)], -1)
        l0, l1, l2 = nb_l[:, 0], nb_l[:, 1], nb_l[:, 2]

        # Majority neighbor label when at least 2 of 3 neighbors share the same label
        maj = np.full(len(faces_out), -2, dtype=np.int32)
        m01 = (l0 == l1) & (l0 >= non_base_min_id)
        m12 = (l1 == l2) & (l1 >= non_base_min_id)
        m20 = (l2 == l0) & (l2 >= non_base_min_id)
        maj[m01] = l0[m01]
        maj[m12] = l1[m12]
        maj[m20] = l2[m20]

        all_three = (l0 == l1) & (l1 == l2) & (l0 >= non_base_min_id)
        cand = (~is_base_face) & (~is_twig_protected) & (maj >= non_base_min_id) & (maj != fids)
        c_idx = np.flatnonzero(cand)
        if len(c_idx) == 0:
            break

        cur_l = fids[c_idx]
        new_l = maj[c_idx]
        cent_c = face_centroids[c_idx]
        ndca_c = n_dca[c_idx]
        ngeo_c = fn_geo[c_idx]

        n_new = fn_k[new_l]
        d_new = fd_k[new_l]
        dist_new = np.abs(np.sum(n_new * cent_c, axis=1) - d_new)
        dot_dca_new = np.sum(n_new * ndca_c, axis=1)
        dot_geo_new = np.sum(n_new * ngeo_c, axis=1)
        cost_new = (
            1.0 * (1.0 - dot_dca_new)
            + 0.35 * (1.0 - dot_geo_new)
            + 0.60 * ((dist_new / dist_scale) ** 2)
        )

        # Current cost (infinite if currently -1)
        has_cur = cur_l >= non_base_min_id
        safe_cur = np.where(has_cur, cur_l, non_base_min_id)
        n_cur = fn_k[safe_cur]
        d_cur = fd_k[safe_cur]
        dist_cur = np.abs(np.sum(n_cur * cent_c, axis=1) - d_cur)
        dot_dca_cur = np.sum(n_cur * ndca_c, axis=1)
        dot_geo_cur = np.sum(n_cur * ngeo_c, axis=1)
        cost_cur = np.where(
            has_cur,
            1.0 * (1.0 - dot_dca_cur)
            + 0.35 * (1.0 - dot_geo_cur)
            + 0.60 * ((dist_cur / dist_scale) ** 2),
            1e9,
        )

        admit = (dist_new <= max_ear_dist) & (dot_dca_new >= cos_ear_dca)
        improves = (cost_new < cost_cur) | all_three[c_idx]
        accept = admit & improves
        if not np.any(accept):
            break
        acc_idx = c_idx[accept]
        fids[acc_idx] = new_l[accept]
        total_ears_relabeled += int(len(acc_idx))

    # Refit planes after ear relabeling
    fids, n_facets = _compact_facet_labels(fids, has_base_facet, is_base_face)
    fn_k, fd_k, _, _, _ = _fit_all_facet_planes(
        fids, face_centroids, face_areas, n_dca, n_facets, has_base_facet, z_base
    )

    # --- 2C-2: Manifold-safe edge flips aligning boundary edges with n_A x n_B ---
    total_edges_flipped = 0
    sin_min_crease = math.sin(math.radians(10.0))
    max_mid_shift = 0.008 * bbox_diag

    for _fp in range(int(flip_passes)):
        edges, fa_pairs, _, topo_pre = clay._extract_edge_topology(faces_out, n_v)
        if len(edges) == 0 or topo_pre["non_manifold_edges"] > 0:
            break

        # Build exact existing edge set for O(1) duplicate-edge guard
        e_u = np.minimum(edges[:, 0], edges[:, 1]).astype(np.int64)
        e_v = np.maximum(edges[:, 0], edges[:, 1]).astype(np.int64)
        stride = int(max(n_v, 1))
        edge_set = set((e_u * stride + e_v).tolist())

        # Filter to boundary edges between two distinct non-base planar facets
        f0_all = fa_pairs[:, 0]
        f1_all = fa_pairs[:, 1]
        la_all = fids[f0_all]
        lb_all = fids[f1_all]
        cand_e = np.flatnonzero(
            (la_all >= non_base_min_id)
            & (lb_all >= non_base_min_id)
            & (la_all != lb_all)
        )
        if len(cand_e) == 0:
            break

        # Precompute crease directions n_A x n_B for candidate boundary edges
        cross_ab = np.cross(fn_k[la_all[cand_e]], fn_k[lb_all[cand_e]])
        cross_norm = np.linalg.norm(cross_ab, axis=1)
        valid_dir = cross_norm >= sin_min_crease
        cand_e = cand_e[valid_dir]
        if len(cand_e) == 0:
            break
        dir_ab_all = cross_ab[valid_dir] / cross_norm[valid_dir, None]

        touched_faces: set[int] = set()
        pass_flips = 0

        for idx_c, eid in enumerate(cand_e):
            f0 = int(f0_all[eid])
            f1 = int(f1_all[eid])
            if f0 in touched_faces or f1 in touched_faces:
                continue
            u = int(edges[eid, 0])
            v = int(edges[eid, 1])

            d0, opp0 = _oriented_edge_opposite(faces_out[f0], u, v)
            d1, opp1 = _oriented_edge_opposite(faces_out[f1], u, v)
            if d0 == 0 or d1 == 0 or d0 == d1 or opp0 < 0 or opp1 < 0 or opp0 == opp1:
                continue

            # Ensure (u -> v) is in f0_ord and (v -> u) is in f1_ord
            if d0 == 1:
                uu, vv, a, b = u, v, opp0, opp1
            else:
                uu, vv, a, b = v, u, opp0, opp1

            # Manifold guard: flipped edge (a, b) must not already exist
            ab_lo, ab_hi = (a, b) if a < b else (b, a)
            ab_key = ab_lo * stride + ab_hi
            if ab_key in edge_set:
                continue

            # Alignment check with crease line n_A x n_B
            dir_ab = dir_ab_all[idx_c]
            vec_curr = v64[vv] - v64[uu]
            len_curr = float(np.linalg.norm(vec_curr))
            vec_flip = v64[b] - v64[a]
            len_flip = float(np.linalg.norm(vec_flip))
            if len_curr <= 1e-10 or len_flip <= 1e-10:
                continue
            align_curr = abs(float(np.dot(vec_curr / len_curr, dir_ab)))
            align_flip = abs(float(np.dot(vec_flip / len_flip, dir_ab)))
            if align_flip <= align_curr + 0.12:
                continue

            # Midpoint drift guard (prevents silhouette bridging across concave corners)
            mid_shift = float(np.linalg.norm(0.5 * (v64[a] + v64[b]) - 0.5 * (v64[uu] + v64[vv])))
            if mid_shift > max_mid_shift:
                continue

            # Old triangle geometry
            cr_old0 = np.cross(v64[vv] - v64[uu], v64[a] - v64[uu])
            cr_old1 = np.cross(v64[uu] - v64[vv], v64[b] - v64[vv])
            da_old0 = float(np.linalg.norm(cr_old0))
            da_old1 = float(np.linalg.norm(cr_old1))
            if da_old0 <= 1e-11 or da_old1 <= 1e-11:
                continue
            n_avg = cr_old0 / da_old0 + cr_old1 / da_old1
            na_norm = float(np.linalg.norm(n_avg))
            if na_norm <= 1e-11:
                continue
            n_avg /= na_norm

            # Replacement triangles preserving outward winding: t0=(a, uu, b), t1=(b, vv, a)
            cr_t0 = np.cross(v64[uu] - v64[a], v64[b] - v64[a])
            cr_t1 = np.cross(v64[vv] - v64[b], v64[a] - v64[b])
            da_t0 = float(np.linalg.norm(cr_t0))
            da_t1 = float(np.linalg.norm(cr_t1))
            min_old_da = min(da_old0, da_old1)
            if da_t0 < max(0.18 * min_old_da, 1e-10) or da_t1 < max(0.18 * min_old_da, 1e-10):
                continue

            n_t0 = cr_t0 / da_t0
            n_t1 = cr_t1 / da_t1
            if float(np.dot(n_t0, n_avg)) < 0.20 or float(np.dot(n_t1, n_avg)) < 0.20:
                continue

            # Assign distinct labels from {A, B} to (t0, t1) minimizing normal + plane fit error
            la_id = int(fids[f0])
            lb_id = int(fids[f1])
            c_t0 = (v64[a] + v64[uu] + v64[b]) * (1.0 / 3.0)
            c_t1 = (v64[b] + v64[vv] + v64[a]) * (1.0 / 3.0)

            def _tri_plane_cost(n_tri: np.ndarray, c_tri: np.ndarray, k_id: int) -> tuple[float, float]:
                dot_k = float(np.dot(n_tri, fn_k[k_id]))
                dist_k = abs(float(np.dot(fn_k[k_id], c_tri)) - float(fd_k[k_id]))
                return (1.0 - dot_k) + 0.6 * ((dist_k / dist_scale) ** 2), dot_k

            c0a, d0a = _tri_plane_cost(n_t0, c_t0, la_id)
            c1b, d1b = _tri_plane_cost(n_t1, c_t1, lb_id)
            c0b, d0b = _tri_plane_cost(n_t0, c_t0, lb_id)
            c1a, d1a = _tri_plane_cost(n_t1, c_t1, la_id)

            if c0a + c1b <= c0b + c1a:
                new_l0, new_l1, dot0, dot1 = la_id, lb_id, d0a, d1b
            else:
                new_l0, new_l1, dot0, dot1 = lb_id, la_id, d0b, d1a

            if dot0 < 0.45 or dot1 < 0.45:
                continue

            # Commit manifold-safe flip
            uv_lo, uv_hi = (uu, vv) if uu < vv else (vv, uu)
            edge_set.discard(uv_lo * stride + uv_hi)
            edge_set.add(ab_key)

            faces_out[f0] = (a, uu, b)
            faces_out[f1] = (b, vv, a)
            fids[f0] = new_l0
            fids[f1] = new_l1
            n_dca[f0] = fn_k[new_l0]
            n_dca[f1] = fn_k[new_l1]
            touched_faces.add(f0)
            touched_faces.add(f1)
            pass_flips += 1

        total_edges_flipped += pass_flips
        if pass_flips == 0:
            break

    # Final plane refit & topology verification
    _, face_areas_post, face_centroids_post = _compute_face_geom_f64(v64, faces_out)
    fids, n_facets = _compact_facet_labels(fids, has_base_facet, is_base_face)
    fn_k, fd_k, _, _, _ = _fit_all_facet_planes(
        fids, face_centroids_post, face_areas_post, n_dca, n_facets, has_base_facet, z_base
    )
    _, _, _, topo_post = clay._extract_edge_topology(faces_out, n_v)
    if topo_post["open_edges"] != 0 or topo_post["non_manifold_edges"] != 0:
        raise RuntimeError(f"Stage 2C seam straightening broke manifold topology: {topo_post}")

    return {
        "faces": np.ascontiguousarray(faces_out, dtype=np.int32),
        "facet_ids": np.ascontiguousarray(fids, dtype=np.int32),
        "facet_normals": np.ascontiguousarray(fn_k, dtype=np.float64),
        "facet_offsets": np.ascontiguousarray(fd_k, dtype=np.float64),
        "dca_face_normals": np.ascontiguousarray(n_dca, dtype=np.float32),
        "summary": {
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "ears_relabeled": int(total_ears_relabeled),
            "boundary_edges_flipped": int(total_edges_flipped),
            "facets_after_seam": int(n_facets),
            "topology_after_seam": topo_post,
        },
    }


# ---------------------------------------------------------------------------
# Stage 2D: GPU 18-View Silhouette Guard, Planar-Aware Foldover Guard & QEF
# ---------------------------------------------------------------------------

_TWO_SQRT3 = 2.0 * math.sqrt(3.0)


def _compute_mesh_planar_quality_stats(
    verts: np.ndarray,
    faces: np.ndarray,
    facet_ids: np.ndarray,
    fa_pairs: np.ndarray,
) -> dict[str, Any]:
    """Compute triangle mean-ratio quality `q` and geometric dihedral diagnostics."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    if len(f) == 0:
        return {
            "tri_q_lt_010_pct": 0.0,
            "tri_q_min": 1.0,
            "tri_q_median": 1.0,
            "dih_gt_90_pct": 0.0,
            "planar_dih_lt_5_pct": 100.0,
            "planar_dih_gt_45_count": 0,
        }

    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    e01 = v1 - v0
    e12 = v2 - v1
    e20 = v0 - v2
    cr = np.cross(e01, v2 - v0)
    dbl_area = np.linalg.norm(cr, axis=1)
    l2_sum = (
        np.einsum("ij,ij->i", e01, e01)
        + np.einsum("ij,ij->i", e12, e12)
        + np.einsum("ij,ij->i", e20, e20)
    )
    q = np.where(l2_sum > 1e-18, (_TWO_SQRT3 * dbl_area) / np.maximum(l2_sum, 1e-18), 0.0)
    q = np.clip(q, 0.0, 1.0)
    q_lt_010_pct = 100.0 * float(np.count_nonzero(q < 0.10)) / float(len(f))

    fn = np.where((dbl_area > 1e-15)[:, None], cr / np.maximum(dbl_area, 1e-15)[:, None], 0.0)
    if len(fa_pairs) > 0:
        fp0 = fa_pairs[:, 0]
        fp1 = fa_pairs[:, 1]
        dots = np.clip(np.einsum("ij,ij->i", fn[fp0], fn[fp1]), -1.0, 1.0)
        dih_deg = np.degrees(np.arccos(dots))
        dih_gt_90_pct = 100.0 * float(np.count_nonzero(dih_deg > 90.0)) / float(len(fa_pairs))
        l0 = facet_ids[fp0]
        l1 = facet_ids[fp1]
        same_planar = (l0 >= 0) & (l0 == l1)
        if np.any(same_planar):
            p_dih = dih_deg[same_planar]
            planar_dih_lt_5_pct = 100.0 * float(np.count_nonzero(p_dih < 5.0)) / float(len(p_dih))
            planar_dih_gt_45_count = int(np.count_nonzero(p_dih > 45.0))
        else:
            planar_dih_lt_5_pct = 100.0
            planar_dih_gt_45_count = 0
    else:
        dih_gt_90_pct = 0.0
        planar_dih_lt_5_pct = 100.0
        planar_dih_gt_45_count = 0

    return {
        "tri_q_lt_010_pct": round(q_lt_010_pct, 3),
        "tri_q_min": round(float(np.min(q)), 5),
        "tri_q_median": round(float(np.median(q)), 5),
        "dih_gt_90_pct": round(dih_gt_90_pct, 3),
        "planar_dih_lt_5_pct": round(planar_dih_lt_5_pct, 2),
        "planar_dih_gt_45_count": planar_dih_gt_45_count,
    }


def _preload_train_silhouette_masks_gpu(
    train_poses: list[dict[str, Any]] | None,
    device: torch.device,
) -> list[dict[str, Any]]:
    """
    Preload GT foreground binary masks (`gt_alpha >= 0.5`) and 1-px eroded safety masks
    onto `device` for all training camera poses. Reuses already-preloaded GPU entries.
    """
    if not train_poses:
        return []

    erode_kernel = np.ones((3, 3), dtype=np.uint8)
    views: list[dict[str, Any]] = []
    for pose in train_poses:
        if (
            "fg_mask_t" in pose
            and "fg_eroded_t" in pose
            and "R_t" in pose
            and "t_t" in pose
            and pose["fg_mask_t"].device.type == device.type
        ):
            views.append(pose)
            continue

        if "gt_alpha" in pose and pose["gt_alpha"] is not None:
            gt_alpha = np.asarray(pose["gt_alpha"], dtype=np.float32)
            fg_u8 = (gt_alpha >= 0.5).astype(np.uint8)
        else:
            with Image.open(pose["image_path"]) as img:
                rgba = np.asarray(img.convert("RGBA"))
            fg_u8 = (rgba[:, :, 3] >= 128).astype(np.uint8)

        H_img, W_img = int(fg_u8.shape[0]), int(fg_u8.shape[1])
        fg_eroded_u8 = cv2.erode(fg_u8, erode_kernel, iterations=1)
        views.append(
            {
                "name": str(pose.get("name", f"view_{len(views)}")),
                "width": int(pose.get("width", W_img)),
                "height": int(pose.get("height", H_img)),
                "fl_x": float(pose["fl_x"]),
                "fl_y": float(pose["fl_y"]),
                "cx": float(pose["cx"]),
                "cy": float(pose["cy"]),
                "R_t": torch.as_tensor(pose["R"], dtype=torch.float32, device=device),
                "t_t": torch.as_tensor(pose["t"], dtype=torch.float32, device=device),
                "fg_mask_t": torch.from_numpy(fg_u8 > 0).to(device=device, dtype=torch.bool),
                "fg_eroded_t": torch.from_numpy(fg_eroded_u8 > 0).to(device=device, dtype=torch.bool),
            }
        )
    return views


@torch.no_grad()
def _train_contour_vertices(
    verts: np.ndarray, faces: np.ndarray, views: list[dict[str, Any]], device: torch.device
) -> np.ndarray:
    """Protect visible apparent contours of the mesh and observed canopy gaps."""
    from s3_04_texture_glb_viewer_qa import rasterize_view_zbuf_and_uv_gpu

    vertices = torch.as_tensor(verts, dtype=torch.float32, device=device)
    edges, face_pairs, _, _ = clay._extract_edge_topology(faces, len(verts))
    normals, _, centers = _compute_face_geom_f64(verts, faces)
    faces_t = torch.as_tensor(faces, dtype=torch.long, device=device)
    edges_t = torch.as_tensor(edges, dtype=torch.long, device=device)
    pairs_t = torch.as_tensor(face_pairs, dtype=torch.long, device=device)
    normals_t = torch.as_tensor(normals, dtype=torch.float32, device=device)
    centers_t = torch.as_tensor(centers, dtype=torch.float32, device=device)
    locked = torch.zeros(len(verts), dtype=torch.bool, device=device)
    empty_uvs = torch.zeros((len(verts), 2), dtype=torch.float32, device=device)
    depth_tolerance = 3.0 * float(np.median(np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1)))
    kernel = np.ones((5, 5), dtype=np.uint8)
    for view in views:
        rotation, translation = view["R_t"], view["t_t"]
        camera_center = -(translation @ rotation)
        w, h = view["width"], view["height"]
        pose = {
            "W": w, "H": h, "w": w, "h": h,
            "fx": view["fl_x"], "fy": view["fl_y"], "cx": view["cx"], "cy": view["cy"],
            "R": rotation.cpu().numpy(), "t": translation.cpu().numpy(), "C": camera_center.cpu().numpy(),
        }
        depth, _, _ = rasterize_view_zbuf_and_uv_gpu(vertices, empty_uvs, faces_t, pose, device)
        observed = view["fg_mask_t"].cpu().numpy().astype(np.uint8)
        rendered = (depth > 0).cpu().numpy().astype(np.uint8)
        contour = np.zeros((h, w), dtype=np.uint8)
        for mask in (observed, rendered):
            contour |= cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, kernel, borderType=cv2.BORDER_REPLICATE)
        contour_t = torch.as_tensor(contour > 0, device=device)
        cam = vertices @ rotation.T + translation
        z = cam[:, 2]
        x = torch.floor(view["fl_x"] * cam[:, 0] / z.clamp_min(1e-4) + view["cx"]).long()
        y = torch.floor(view["fl_y"] * cam[:, 1] / z.clamp_min(1e-4) + view["cy"]).long()
        in_frame = (z > 1e-3) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        near_boundary = in_frame & contour_t[y.clamp(0, h - 1), x.clamp(0, w - 1)]
        front = ((camera_center - centers_t) * normals_t).sum(dim=1) > 0
        crosses = front[pairs_t[:, 0]] != front[pairs_t[:, 1]]
        contour_candidates = torch.unique(edges_t[crosses & near_boundary[edges_t].any(dim=1)])
        sample_x = x[contour_candidates]
        sample_y = y[contour_candidates]
        sample_z = z[contour_candidates]
        offsets = torch.arange(-2, 3, device=device)
        depth_near = depth[
            (sample_y[:, None, None] + offsets[None, :, None]).clamp(0, h - 1),
            (sample_x[:, None, None] + offsets[None, None, :]).clamp(0, w - 1),
        ]
        seen = ((depth_near > 0) & ((depth_near - sample_z[:, None, None]).abs() <= depth_tolerance)).any(dim=(1, 2))
        visible = torch.zeros_like(locked)
        visible[contour_candidates] = seen & near_boundary[contour_candidates]
        boundary_edges = edges_t[crosses & visible[edges_t].any(dim=1)]
        locked[boundary_edges.reshape(-1)] = True
    return locked.cpu().numpy()


@torch.no_grad()
def _clamp_displacement_to_train_silhouettes_gpu(
    V_cur_t: torch.Tensor,
    dV_t: torch.Tensor,
    sil_views: list[dict[str, Any]] | None,
    *,
    V_fg_ref_t: torch.Tensor | None = None,
    n_steps: int = 6,
) -> tuple[torch.Tensor, int]:
    """
    Fast vectorized GPU 18-View Silhouette Guard.

    Projects `V_fg_ref_t` (defaults to `V_cur_t`) and `V_cur_t + dV_t` into every training
    camera using the exact pinhole projection of `rasterize_mesh_clay_cuda`. For any vertex
    where `V_cur_t + dV_t` lands outside the 1-px eroded GT foreground mask in ANY view
    where `V_fg_ref_t` was foreground (`gt_alpha >= 0.5`), binary-searches `t in [0, 1]`
    (`n_steps=6`) and clamps `dV[vi] *= t`.
    """
    if not sil_views or V_cur_t.numel() == 0:
        return dV_t, 0

    device = V_cur_t.device
    moving_mask = (dV_t * dV_t).sum(dim=-1) > 1e-16
    if not torch.any(moving_mask):
        return dV_t, 0

    moving_idx = torch.nonzero(moving_mask, as_tuple=False).squeeze(-1)
    V_ref_all = V_fg_ref_t if V_fg_ref_t is not None else V_cur_t
    V_ref_mov = V_ref_all[moving_idx]
    V_cur_mov = V_cur_t[moving_idx]
    dV_mov = dV_t[moving_idx]
    V_full_mov = V_cur_mov + dV_mov

    n_mov = int(moving_idx.numel())
    viol_full = torch.zeros((n_mov,), dtype=torch.bool, device=device)
    v0_fg_per_view: list[torch.Tensor] = []

    for sv in sil_views:
        R_t = sv["R_t"]
        t_t = sv["t_t"]
        fx = float(sv["fl_x"])
        fy = float(sv["fl_y"])
        cx = float(sv["cx"])
        cy = float(sv["cy"])
        W = int(sv["width"])
        H = int(sv["height"])
        fg_mask_t = sv["fg_mask_t"]
        fg_eroded_t = sv["fg_eroded_t"]

        # Exact rasterize_mesh_clay_cuda pinhole projection for reference v0
        v_cam0 = V_ref_mov @ R_t.T + t_t[None, :]
        z0 = v_cam0[:, 2]
        inv_z0 = 1.0 / z0.clamp(min=1e-4)
        px0 = torch.floor(fx * (v_cam0[:, 0] * inv_z0) + cx).long()
        py0 = torch.floor(fy * (v_cam0[:, 1] * inv_z0) + cy).long()
        in_b0 = (z0 > 1e-3) & (px0 >= 0) & (px0 < W) & (py0 >= 0) & (py0 < H)
        v0_fg = in_b0 & fg_mask_t[py0.clamp(0, H - 1), px0.clamp(0, W - 1)]
        v0_fg_per_view.append(v0_fg)

        if not torch.any(v0_fg):
            continue

        # Exact pinhole projection for candidate V_cur + dV
        v_cam1 = V_full_mov @ R_t.T + t_t[None, :]
        z1 = v_cam1[:, 2]
        inv_z1 = 1.0 / z1.clamp(min=1e-4)
        px1 = torch.floor(fx * (v_cam1[:, 0] * inv_z1) + cx).long()
        py1 = torch.floor(fy * (v_cam1[:, 1] * inv_z1) + cy).long()
        in_b1 = (z1 > 1e-3) & (px1 >= 0) & (px1 < W) & (py1 >= 0) & (py1 < H)
        p1_safe = (~in_b1) | fg_mask_t[py1.clamp(0, H - 1), px1.clamp(0, W - 1)]
        viol_full |= v0_fg & (~p1_safe)

    viol_loc = torch.nonzero(viol_full, as_tuple=False).squeeze(-1)
    n_clamped = int(viol_loc.numel())
    if n_clamped == 0:
        return dV_t, 0

    V_cur_sub = V_cur_mov[viol_loc]
    dV_sub = dV_mov[viol_loc]
    v0_fg_sub = [fg0[viol_loc] for fg0 in v0_fg_per_view]

    lo = torch.zeros((n_clamped,), dtype=torch.float32, device=device)
    hi = torch.ones((n_clamped,), dtype=torch.float32, device=device)
    for _ in range(int(n_steps)):
        mid = 0.5 * (lo + hi)
        V_mid = V_cur_sub + mid[:, None] * dV_sub
        viol_mid = torch.zeros((n_clamped,), dtype=torch.bool, device=device)
        for sv, fg0_s in zip(sil_views, v0_fg_sub):
            if not torch.any(fg0_s):
                continue
            R_t = sv["R_t"]
            t_t = sv["t_t"]
            fx = float(sv["fl_x"])
            fy = float(sv["fl_y"])
            cx = float(sv["cx"])
            cy = float(sv["cy"])
            W = int(sv["width"])
            H = int(sv["height"])
            fg_mask_t = sv["fg_mask_t"]

            v_cam = V_mid @ R_t.T + t_t[None, :]
            zm = v_cam[:, 2]
            inv_zm = 1.0 / zm.clamp(min=1e-4)
            pxm = torch.floor(fx * (v_cam[:, 0] * inv_zm) + cx).long()
            pym = torch.floor(fy * (v_cam[:, 1] * inv_zm) + cy).long()
            in_bm = (zm > 1e-3) & (pxm >= 0) & (pxm < W) & (pym >= 0) & (pym < H)
            pm_safe = (~in_bm) | fg_mask_t[pym.clamp(0, H - 1), pxm.clamp(0, W - 1)]
            viol_mid |= fg0_s & (~pm_safe)
        lo = torch.where(viol_mid, lo, mid)
        hi = torch.where(viol_mid, mid, hi)

    dV_out = dV_t.clone()
    dV_out[moving_idx[viol_loc]] = lo[:, None] * dV_sub
    return dV_out, n_clamped


@torch.no_grad()
def _apply_planar_foldover_safe_displacement_gpu(
    V_base: torch.Tensor,
    dV_init: torch.Tensor,
    faces: torch.Tensor,
    n_cur: torch.Tensor,
    area_cur: torch.Tensor,
    n_orig: torch.Tensor,
    area_orig: torch.Tensor,
    is_planar_f: torch.Tensor,
    n_facet_f: torch.Tensor,
    *,
    min_dot_cur: float = 0.10,
    min_dot_facet: float = 0.30,
    min_dot_nonplanar_orig: float = 0.30,
    min_dot_planar_orig: float = 0.02,
    min_area_ratio_planar: float = 0.08,
    min_area_ratio_nonplanar: float = 0.15,
    damp_factor: float = 0.40,
    max_rounds: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    Planar-aware foldover-safe GPU displacement guard (strictly 0 face flips):
      - All faces: `dot(n_new, n_cur) >= min_dot_cur` (0.10) and `dot(n_new, n_orig) > 0`.
      - Planar faces (`facet_id >= 0`): `dot(n_new, n_facet_k) >= min_dot_facet` (0.30)
        instead of checking against old bumpy `n_orig`, allowing bumpy triangles to flatten.
      - Non-planar faces (`facet_id < 0`): `dot(n_new, n_orig) >= min_dot_nonplanar_orig`.
    """
    n_verts = int(V_base.shape[0])
    if faces.numel() == 0:
        return V_base + dV_init, dV_init, 0

    dV = torch.nan_to_num(dV_init, nan=0.0, posinf=0.0, neginf=0.0)
    check_cur = area_cur > 5e-12
    check_orig = area_orig > 5e-12
    non_planar_f = ~is_planar_f

    # Precompute current alignments so dV == 0 is always guaranteed feasible
    dot_cur_orig = (n_cur * n_orig).sum(dim=-1)
    dot_cur_fk = (n_cur * n_facet_f).sum(dim=-1)
    eff_min_dot_fk = torch.minimum(
        torch.full_like(dot_cur_fk, float(min_dot_facet)), dot_cur_fk - 1e-4
    )
    eff_min_dot_orig_p = torch.minimum(
        torch.full_like(dot_cur_orig, float(min_dot_planar_orig)), dot_cur_orig - 1e-4
    )
    eff_min_dot_orig_np = torch.minimum(
        torch.full_like(dot_cur_orig, float(min_dot_nonplanar_orig)), dot_cur_orig - 1e-4
    )
    eff_min_area_p = torch.minimum(float(min_area_ratio_planar) * area_orig, 0.5 * area_cur)
    eff_min_area_np = torch.minimum(float(min_area_ratio_nonplanar) * area_orig, 0.5 * area_cur)

    def _find_bad_faces(V_try: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_new, area_new = clay._compute_face_normals_and_areas_gpu(V_try, faces)
        dot_cur = (n_new * n_cur).sum(dim=-1)
        dot_orig = (n_new * n_orig).sum(dim=-1)
        dot_fk = (n_new * n_facet_f).sum(dim=-1)

        bad = (~torch.isfinite(dot_cur)) | (~torch.isfinite(dot_orig)) | (~torch.isfinite(area_new))
        bad = bad | (check_cur & ((dot_cur < float(min_dot_cur)) | (area_new <= 1e-12)))
        bad = bad | (check_orig & (dot_orig <= 0.0))

        bad_p = is_planar_f & (
            (check_cur & ((dot_fk < eff_min_dot_fk) | (area_new < float(min_area_ratio_planar) * area_cur)))
            | (check_orig & ((dot_orig < eff_min_dot_orig_p) | (area_new < eff_min_area_p)))
        )
        bad_np = non_planar_f & (
            (check_cur & (area_new < float(min_area_ratio_nonplanar) * area_cur))
            | (check_orig & ((dot_orig < eff_min_dot_orig_np) | (area_new < eff_min_area_np)))
        )
        bad = bad | bad_p | bad_np
        flipped = (
            (check_cur & ((~torch.isfinite(dot_cur)) | (dot_cur <= 0.0)))
            | (check_orig & ((~torch.isfinite(dot_orig)) | (dot_orig <= 0.0)))
        )
        return bad, flipped

    for _ in range(int(max_rounds)):
        V_try = V_base + dV
        bad_f, _ = _find_bad_faces(V_try)
        if not torch.any(bad_f):
            return V_try, dV, 0
        bad_v_mask = torch.zeros(n_verts, dtype=torch.bool, device=V_base.device)
        bad_v_mask[faces[bad_f].reshape(-1)] = True
        dV = torch.where(bad_v_mask[:, None], dV * float(damp_factor), dV)

    for _ in range(10):
        V_try = V_base + dV
        bad_f, flipped_f = _find_bad_faces(V_try)
        if not torch.any(bad_f):
            return V_try, dV, 0
        bad_v_mask = torch.zeros(n_verts, dtype=torch.bool, device=V_base.device)
        bad_v_mask[faces[bad_f].reshape(-1)] = True
        movable = bad_v_mask & (dV.abs().sum(dim=-1) > 0.0)
        if not torch.any(movable):
            n_flips = int(flipped_f.sum().item())
            if n_flips > 0:
                return V_base.clone(), torch.zeros_like(dV), 0
            return V_try, dV, 0
        dV = torch.where(bad_v_mask[:, None], torch.zeros_like(dV), dV)

    V_try = V_base + dV
    _, flipped_f = _find_bad_faces(V_try)
    if int(flipped_f.sum().item()) > 0:
        return V_base.clone(), torch.zeros_like(dV), 0
    return V_try, dV, 0


def _dedup_incident_planes(
    planes: list[tuple[int, float, np.ndarray, float]],
    cos_parallel: float,
    has_base_facet: bool,
) -> list[tuple[np.ndarray, float, float, bool]]:
    """
    Deduplicate near-parallel incident planes (< 15 deg) sorted by descending weight.
    Each input item is `(facet_id, area_weight, normal, offset_d)`.
    Returns list of `(unit_normal, offset_d, weight, is_base)`.
    """
    # Always keep base cap facet 0 first if present
    planes.sort(key=lambda item: (0 if (has_base_facet and item[0] == 0) else 1, -item[1]))
    clusters: list[list[Any]] = []
    for fid, w, n, d in planes:
        is_b = bool(has_base_facet and fid == 0)
        merged = False
        for cl in clusters:
            dot_val = float(np.dot(n, cl[0]))
            if abs(dot_val) >= cos_parallel:
                if cl[3]:
                    # Keep exact base cap plane, just accumulate weight
                    cl[2] += w
                else:
                    sign = 1.0 if dot_val >= 0.0 else -1.0
                    w_tot = cl[2] + w
                    n_mix = cl[0] * cl[2] + (sign * n) * w
                    n_len = float(np.linalg.norm(n_mix))
                    if n_len > 1e-12:
                        cl[0] = n_mix / n_len
                        cl[1] = (cl[1] * cl[2] + (sign * d) * w) / w_tot
                    cl[2] = w_tot
                merged = True
                break
        if not merged:
            clusters.append([n.copy(), float(d), float(w), is_b])
    return [(cl[0], cl[1], cl[2], cl[3]) for cl in clusters]


def run_stage_2d_qef_vertex_placement(
    verts_in: np.ndarray,
    faces: np.ndarray,
    facet_ids: np.ndarray,
    facet_normals: np.ndarray,
    facet_offsets: np.ndarray,
    has_base_facet: bool,
    is_base_face: np.ndarray,
    z_base: float | None,
    device: torch.device,
    *,
    train_poses: list[dict[str, Any]] | None = None,
    locked_verts: np.ndarray | None = None,
    parallel_angle_deg: float = 15.0,
    sigma_rel_thresh: float = 0.10,
    tikhonov_lam: float = 1.5e-3,
    max_disp_ratio: float = 0.0065,
    max_edge_disp_mult: float = 0.90,
    disp_strength: float = 1.0,
    qef_passes: int = 4,
    tangential_iters: int = 2,
) -> dict[str, Any]:
    """
    Stage 2D: 4-Pass Progressive Global Regularized QEF / Plane-Intersection Vertex Placement
    with GPU 18-View Silhouette Guard & Planar-Aware Foldover Backtracking (0 flips, base z
    locked to Stage 2A) + 2-Pass Re-Projected In-Plane / Along-Crease Tangential Smoothing.
    """
    t0 = time.perf_counter()
    v0 = np.asarray(verts_in, dtype=np.float64)
    n_v = int(len(v0))
    n_f = int(len(faces))
    bbox_diag = max(float(np.linalg.norm(v0.max(axis=0) - v0.min(axis=0))), 1e-6)
    _, face_areas, _ = _compute_face_geom_f64(v0, faces)
    v_edge_len = _compute_vertex_mean_edge_len(v0, faces)

    sil_views = _preload_train_silhouette_masks_gpu(train_poses, device)

    base_vert_mask = np.zeros(n_v, dtype=bool)
    if has_base_facet and np.any(is_base_face):
        base_vert_mask[faces[is_base_face].reshape(-1)] = True

    # Aggregate unique (vertex, facet_id) pairs with incident face area weights
    planar_f = np.flatnonzero(facet_ids >= 0)
    v_rank = np.zeros(n_v, dtype=np.int8)  # 0=twig, 1=plane, 2=crease, 3=corner
    v_plane_n = np.zeros((n_v, 3), dtype=np.float64)
    v_plane_d = np.zeros((n_v,), dtype=np.float64)
    v_crease_t = np.zeros((n_v, 3), dtype=np.float64)
    v_crease_p0 = v0.copy()
    v_target_qef = v0.copy()
    dV_qef = np.zeros((n_v, 3), dtype=np.float64)

    if len(planar_f) > 0:
        pf_v = faces[planar_f].reshape(-1).astype(np.int64)
        pf_k = np.repeat(facet_ids[planar_f].astype(np.int64), 3)
        pf_w = np.repeat(face_areas[planar_f] * (1.0 / 3.0), 3)

        n_k_stride = int(len(facet_normals)) + 1
        vk_keys = pf_v * n_k_stride + pf_k
        uniq_vk, inv = np.unique(vk_keys, return_inverse=True)
        w_vk = np.bincount(inv, weights=pf_w, minlength=len(uniq_vk))
        u_v = (uniq_vk // n_k_stride).astype(np.int32)
        u_k = (uniq_vk % n_k_stride).astype(np.int32)

        # Group by vertex (u_v is already sorted because uniq_vk is sorted)
        v_uniq, v_starts, v_counts = np.unique(u_v, return_index=True, return_counts=True)

        # Fast vectorized path for vertices touching exactly 1 planar facet
        one_m = v_counts == 1
        if np.any(one_m):
            v1 = v_uniq[one_m]
            k1 = u_k[v_starts[one_m]]
            n1 = facet_normals[k1]
            d1 = facet_offsets[k1]
            res1 = d1 - np.sum(n1 * v0[v1], axis=1)
            dV_qef[v1] = res1[:, None] * n1
            v_target_qef[v1] = v0[v1] + dV_qef[v1]
            v_rank[v1] = 1
            v_plane_n[v1] = n1
            v_plane_d[v1] = d1

        # Exact regularized QEF via truncated SVD for vertices touching >= 2 facets
        multi_idx = np.flatnonzero(v_counts >= 2)
        cos_par = math.cos(math.radians(float(parallel_angle_deg)))
        lam_t = float(tikhonov_lam)
        sig_rel = float(sigma_rel_thresh)

        for mi in multi_idx:
            vi = int(v_uniq[mi])
            s0 = int(v_starts[mi])
            cnt = int(v_counts[mi])
            ks = u_k[s0 : s0 + cnt]
            ws = w_vk[s0 : s0 + cnt]

            raw_planes = [
                (int(ks[j]), float(ws[j]), facet_normals[int(ks[j])], float(facet_offsets[int(ks[j])]))
                for j in range(cnt)
            ]
            dedup = _dedup_incident_planes(raw_planes, cos_par, has_base_facet)
            m = len(dedup)
            if m == 1:
                n_j, d_j, _, _ = dedup[0]
                res = d_j - float(np.dot(n_j, v0[vi]))
                dV_qef[vi] = res * n_j
                v_target_qef[vi] = v0[vi] + dV_qef[vi]
                v_rank[vi] = 1
                v_plane_n[vi] = n_j
                v_plane_d[vi] = d_j
                continue

            w_sum = sum(item[2] for item in dedup)
            w_inv = 1.0 / max(w_sum, 1e-15)
            A = np.empty((m, 3), dtype=np.float64)
            b = np.empty((m,), dtype=np.float64)
            for j, (n_j, d_j, w_j, _) in enumerate(dedup):
                sw = math.sqrt(max(w_j * w_inv, 1e-8))
                A[j] = sw * n_j
                b[j] = sw * (d_j - float(np.dot(n_j, v0[vi])))

            U, S, Vt = np.linalg.svd(A, full_matrices=True)
            s0_val = float(S[0]) if len(S) > 0 else 0.0
            if s0_val <= 1e-10:
                continue

            dx = np.zeros(3, dtype=np.float64)
            dx_exact = np.zeros(3, dtype=np.float64)
            eff_rank = 0
            for p in range(len(S)):
                sp = float(S[p])
                if sp >= sig_rel * s0_val and sp > 1e-8:
                    ub = float(np.dot(U[:, p], b))
                    coeff = (sp / (sp * sp + lam_t)) * ub
                    dx += coeff * Vt[p]
                    dx_exact += (ub / sp) * Vt[p]
                    eff_rank += 1

            dV_qef[vi] = dx
            v_target_qef[vi] = v0[vi] + dx
            v_rank[vi] = min(eff_rank, 3)
            if eff_rank == 1:
                n_r1 = Vt[0]
                if float(np.dot(n_r1, dedup[0][0])) < 0.0:
                    n_r1 = -n_r1
                v_plane_n[vi] = n_r1
                v_plane_d[vi] = float(np.dot(n_r1, v0[vi] + dx_exact))
            elif eff_rank == 2:
                # 1D nullspace direction is Vt[2], aligned with crease line n_1 x n_2
                t_dir = Vt[2]
                t_norm = float(np.linalg.norm(t_dir))
                if t_norm > 1e-10:
                    v_crease_t[vi] = t_dir / t_norm
                # Store exact 2-plane intersection anchor (fallback to regularized target if ill-conditioned)
                if float(np.linalg.norm(dx_exact)) <= 2.5 * float(max_disp_ratio) * bbox_diag:
                    v_crease_p0[vi] = v0[vi] + dx_exact
                else:
                    v_crease_p0[vi] = v0[vi] + dx

    rank1_m = v_rank == 1
    rank2_m = v_rank == 2
    rank3_m = v_rank == 3
    rank23_m = rank2_m | rank3_m

    # Per-rank cumulative displacement bounds:
    # - rank 1 interior planar: min(0.012 * bbox_diag, 2.2 * v_edge_len)
    # - rank 2/3 crease/corner: bounded by max_disp_ratio * bbox_diag (and edge mult) + 18-view sil guard
    strength_f = max(float(disp_strength), 0.05)
    max_disp_v = np.minimum(
        float(max_disp_ratio) * bbox_diag,
        float(max_edge_disp_mult) * v_edge_len,
    ) * strength_f
    if np.any(rank1_m):
        max_disp_v[rank1_m] = (
            np.minimum(0.012 * bbox_diag, 2.2 * v_edge_len[rank1_m])
            * min(1.0, max(strength_f, 0.55))
        )

    # Apply disp_strength to rank 2/3 target intersection points (rank 1 targets exact plane)
    if np.any(rank23_m):
        v_target_qef[rank23_m] = v0[rank23_m] + float(disp_strength) * dV_qef[rank23_m]

    # Prepare GPU tensors for progressive QEF passes + planar-aware foldover guard
    V0_t = torch.from_numpy(v0.astype(np.float32)).to(device)
    F_t = torch.from_numpy(faces.astype(np.int64)).to(device)
    n_orig_t, area_orig_t = clay._compute_face_normals_and_areas_gpu(V0_t, F_t)

    is_planar_f_np = facet_ids >= 0
    is_planar_f_t = torch.from_numpy(is_planar_f_np).to(device=device, dtype=torch.bool)
    n_facet_f_np = np.zeros((n_f, 3), dtype=np.float32)
    if n_f > 0 and len(facet_normals) > 0:
        safe_fids = np.maximum(facet_ids, 0)
        n_facet_f_np = facet_normals[safe_fids].astype(np.float32)
    n_facet_f_t = torch.from_numpy(n_facet_f_np).to(device)

    V_cur_t = V0_t.clone()
    total_sil_clamped = 0
    n_flips_qef = 0

    n_passes_qef = max(int(qef_passes), 1)
    if n_passes_qef == 4:
        pass_fracs = (0.45, 0.72, 0.90, 1.00)
    else:
        pass_fracs = tuple(min(1.0, float(i + 1) / float(n_passes_qef)) for i in range(n_passes_qef))

    for frac in pass_fracs:
        v_cur = V_cur_t.cpu().numpy().astype(np.float64)
        dV_step = np.zeros_like(v_cur)

        if np.any(rank1_m):
            n1 = v_plane_n[rank1_m]
            d1 = v_plane_d[rank1_m]
            res1 = d1 - np.sum(n1 * v_cur[rank1_m], axis=1)
            dV_step[rank1_m] = (float(frac) * res1)[:, None] * n1
        if np.any(rank23_m):
            dV_step[rank23_m] = float(frac) * (v_target_qef[rank23_m] - v_cur[rank23_m])

        # Lock base cap vertices strictly at their Stage 2A snapped z (never overwrite outside foldover!)
        if has_base_facet and np.any(base_vert_mask):
            dV_step[base_vert_mask, 2] = 0.0

        # Cumulative displacement clamp relative to v0
        dv_cum = (v_cur + dV_step) - v0
        c_norm = np.linalg.norm(dv_cum, axis=1)
        c_scale = np.minimum(1.0, max_disp_v / np.maximum(c_norm, 1e-12))
        dv_cum *= c_scale[:, None]
        if has_base_facet and np.any(base_vert_mask):
            dv_cum[base_vert_mask, 2] = 0.0
        if locked_verts is not None:
            dv_cum[locked_verts] = 0.0
        dV_step = (v0 + dv_cum) - v_cur

        dV_step_t = torch.from_numpy(dV_step.astype(np.float32)).to(device)
        if sil_views:
            dV_step_t, n_sc = _clamp_displacement_to_train_silhouettes_gpu(
                V_cur_t, dV_step_t, sil_views, V_fg_ref_t=V0_t, n_steps=6
            )
            total_sil_clamped += n_sc

        n_cur_t, area_cur_t = clay._compute_face_normals_and_areas_gpu(V_cur_t, F_t)
        V_next_t, _, n_fl_p = _apply_planar_foldover_safe_displacement_gpu(
            V_base=V_cur_t,
            dV_init=dV_step_t,
            faces=F_t,
            n_cur=n_cur_t,
            area_cur=area_cur_t,
            n_orig=n_orig_t,
            area_orig=area_orig_t,
            is_planar_f=is_planar_f_t,
            n_facet_f=n_facet_f_t,
            min_dot_cur=0.10,
            min_dot_facet=0.30,
            min_dot_nonplanar_orig=0.30,
            min_dot_planar_orig=0.02,
            min_area_ratio_planar=0.08,
            min_area_ratio_nonplanar=0.15,
            damp_factor=0.40,
            max_rounds=8,
        )
        n_flips_qef += int(n_fl_p)
        V_cur_t = V_next_t

    # --- 2 gentle in-plane / along-crease tangential smoothing passes with exact re-projection ---
    edges_i, fa_pairs_i, _, _ = clay._extract_edge_topology(faces, n_v)
    eu = edges_i[:, 0] if len(edges_i) > 0 else np.zeros((0,), dtype=np.int32)
    ev = edges_i[:, 1] if len(edges_i) > 0 else np.zeros((0,), dtype=np.int32)

    deg = np.zeros(n_v, dtype=np.float64)
    if len(eu) > 0:
        np.add.at(deg, eu, 1.0)
        np.add.at(deg, ev, 1.0)
    deg_safe = np.maximum(deg, 1.0)

    max_tang_step = 0.35 * v_edge_len
    for _ti in range(int(tangential_iters)):
        if len(eu) == 0:
            break
        v_cur = V_cur_t.cpu().numpy().astype(np.float64)
        nbr_sum = np.zeros_like(v_cur)
        np.add.at(nbr_sum, eu, v_cur[ev])
        np.add.at(nbr_sum, ev, v_cur[eu])
        lap = np.where((deg > 0.5)[:, None], nbr_sum / deg_safe[:, None] - v_cur, 0.0)

        v_cand = v_cur.copy()
        if np.any(rank1_m):
            l1 = lap[rank1_m]
            n1 = v_plane_n[rank1_m]
            d1 = v_plane_d[rank1_m]
            step1 = 0.30 * (l1 - np.sum(l1 * n1, axis=1, keepdims=True) * n1)
            s1_norm = np.linalg.norm(step1, axis=1)
            step1 *= np.minimum(1.0, max_tang_step[rank1_m] / np.maximum(s1_norm, 1e-12))[:, None]
            vc1 = v_cur[rank1_m] + step1
            # Re-project rank 1 strictly back onto n_k . x = d_k
            vc1 = vc1 + (d1 - np.sum(n1 * vc1, axis=1))[:, None] * n1
            # Orthogonal clamp: bound total ||vc1 - v0|| <= max_disp_v without pulling off plane
            dv1 = vc1 - v0[rank1_m]
            dn1 = np.sum(dv1 * n1, axis=1, keepdims=True) * n1
            dt1 = dv1 - dn1
            dn1_sq = np.sum(dn1 * dn1, axis=1)
            max_r1_sq = max_disp_v[rank1_m] ** 2
            max_t1 = np.sqrt(np.maximum(max_r1_sq - dn1_sq, 0.0))
            dt1_norm = np.linalg.norm(dt1, axis=1)
            dt1 *= np.minimum(1.0, max_t1 / np.maximum(dt1_norm, 1e-12))[:, None]
            # Keep normal component within max_disp_v if v0 was far from plane
            dn1_norm = np.linalg.norm(dn1, axis=1)
            dn1 *= np.minimum(1.0, max_disp_v[rank1_m] / np.maximum(dn1_norm, 1e-12))[:, None]
            v_cand[rank1_m] = v0[rank1_m] + dn1 + dt1

        if np.any(rank2_m):
            l2 = lap[rank2_m]
            t2 = v_crease_t[rank2_m]
            p0_2 = v_crease_p0[rank2_m]
            step2 = 0.25 * (np.sum(l2 * t2, axis=1, keepdims=True) * t2)
            s2_norm = np.linalg.norm(step2, axis=1)
            step2 *= np.minimum(1.0, max_tang_step[rank2_m] / np.maximum(s2_norm, 1e-12))[:, None]
            vc2 = v_cur[rank2_m] + step2
            # Re-project rank 2 back onto 2-plane intersection line when not silhouette-locked away
            vc2_proj = p0_2 + np.sum((vc2 - p0_2) * t2, axis=1, keepdims=True) * t2
            cur_line_dist = np.linalg.norm(
                v_cur[rank2_m] - (p0_2 + np.sum((v_cur[rank2_m] - p0_2) * t2, axis=1, keepdims=True) * t2),
                axis=1,
            )
            near_line = cur_line_dist <= 0.35 * v_edge_len[rank2_m]
            vc2 = np.where(near_line[:, None], vc2_proj, vc2)
            # Orthogonal clamp: bound ||vc2 - v0|| <= max_disp_v without pulling off crease line
            dv2 = vc2 - v0[rank2_m]
            dt2_s = np.sum(dv2 * t2, axis=1, keepdims=True)
            dt2 = dt2_s * t2
            dp2 = dv2 - dt2
            dp2_norm = np.linalg.norm(dp2, axis=1)
            dp2 *= np.minimum(1.0, max_disp_v[rank2_m] / np.maximum(dp2_norm, 1e-12))[:, None]
            dp2_sq = np.sum(dp2 * dp2, axis=1)
            max_t2 = np.sqrt(np.maximum(max_disp_v[rank2_m] ** 2 - dp2_sq, 0.0))
            dt2_norm = np.linalg.norm(dt2, axis=1)
            dt2 *= np.minimum(1.0, max_t2 / np.maximum(dt2_norm, 1e-12))[:, None]
            v_cand[rank2_m] = v0[rank2_m] + dp2 + dt2

        d_tang = v_cand - v_cur
        if has_base_facet and np.any(base_vert_mask):
            d_tang[base_vert_mask, 2] = 0.0
        if locked_verts is not None:
            d_tang[locked_verts] = 0.0

        d_tang_t = torch.from_numpy(d_tang.astype(np.float32)).to(device)
        if sil_views:
            d_tang_t, n_sc = _clamp_displacement_to_train_silhouettes_gpu(
                V_cur_t, d_tang_t, sil_views, V_fg_ref_t=V0_t, n_steps=6
            )
            total_sil_clamped += n_sc

        n_cur_t, area_cur_t = clay._compute_face_normals_and_areas_gpu(V_cur_t, F_t)
        V_next_t, _, _ = _apply_planar_foldover_safe_displacement_gpu(
            V_base=V_cur_t,
            dV_init=d_tang_t,
            faces=F_t,
            n_cur=n_cur_t,
            area_cur=area_cur_t,
            n_orig=n_orig_t,
            area_orig=area_orig_t,
            is_planar_f=is_planar_f_t,
            n_facet_f=n_facet_f_t,
            min_dot_cur=0.10,
            min_dot_facet=0.30,
            min_dot_nonplanar_orig=0.30,
            min_dot_planar_orig=0.02,
            min_area_ratio_planar=0.08,
            min_area_ratio_nonplanar=0.15,
            damp_factor=0.40,
            max_rounds=6,
        )
        V_cur_t = V_next_t

    verts_out = V_cur_t.cpu().numpy().astype(np.float32)
    del V0_t, F_t, n_orig_t, area_orig_t, is_planar_f_t, n_facet_f_t, V_cur_t
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Diagnostics: measure plane RMS before vs after QEF + zero-flip + dihedral <5 deg check
    fn_before, a_before, c_before = _compute_face_geom_f64(v0, faces)
    fn_after, a_after, c_after = _compute_face_geom_f64(verts_out, faces)
    flips_total = int(np.count_nonzero(np.sum(fn_before * fn_after, axis=1) <= 0.0))
    disp_actual = np.linalg.norm(verts_out.astype(np.float64) - v0, axis=1)
    q_stats = _compute_mesh_planar_quality_stats(verts_out, faces, facet_ids, fa_pairs_i)

    if len(planar_f) > 0:
        pf_n = facet_normals[facet_ids[planar_f]]
        pf_d = facet_offsets[facet_ids[planar_f]]
        res_b = np.sum(pf_n * c_before[planar_f], axis=1) - pf_d
        res_a = np.sum(pf_n * c_after[planar_f], axis=1) - pf_d
        w_p = a_before[planar_f]
        w_p_sum = max(float(np.sum(w_p)), 1e-15)
        rms_before = float(np.sqrt(np.sum(w_p * res_b * res_b) / w_p_sum))
        rms_after = float(np.sqrt(np.sum(w_p * res_a * res_a) / w_p_sum))
        rms_drop_pct = 100.0 * (rms_before - rms_after) / max(rms_before, 1e-12)
    else:
        rms_before = rms_after = rms_drop_pct = 0.0

    return {
        "verts": np.ascontiguousarray(verts_out, dtype=np.float32),
        "summary": {
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "disp_strength": round(float(disp_strength), 4),
            "max_disp_ratio": round(float(max_disp_ratio), 5),
            "qef_passes": int(n_passes_qef),
            "silhouette_guard_views": len(sil_views),
            "silhouette_guard_clamped_events": int(total_sil_clamped),
            "rank0_twig_verts": int(np.count_nonzero(v_rank == 0)),
            "rank1_plane_verts": int(np.count_nonzero(v_rank == 1)),
            "rank2_crease_verts": int(np.count_nonzero(v_rank == 2)),
            "rank3_corner_verts": int(np.count_nonzero(v_rank == 3)),
            "mean_disp_world": round(float(np.mean(disp_actual)), 6),
            "p95_disp_world": round(float(np.percentile(disp_actual, 95)), 6),
            "max_disp_world": round(float(np.max(disp_actual)), 6),
            "plane_rms_before": round(rms_before, 6),
            "plane_rms_after": round(rms_after, 6),
            "plane_rms_drop_pct": round(rms_drop_pct, 2),
            "face_flips": flips_total,
            "qef_backtrack_flips": int(n_flips_qef),
            **q_stats,
        },
    }


# ---------------------------------------------------------------------------
# Stage 2E: Watertight Planar-Aware Edge-Collapse QEM
# ---------------------------------------------------------------------------

def _add_plane_quadric(q: list[float], nx: float, ny: float, nz: float, d_neg: float, w: float) -> None:
    """Accumulate `w * p p^T` for plane `nx*x + ny*y + nz*z + d_neg = 0` into 10-float quadric `q`."""
    wnx = w * nx
    wny = w * ny
    wnz = w * nz
    wd = w * d_neg
    q[0] += wnx * nx
    q[1] += wnx * ny
    q[2] += wnx * nz
    q[3] += wnx * d_neg
    q[4] += wny * ny
    q[5] += wny * nz
    q[6] += wny * d_neg
    q[7] += wnz * nz
    q[8] += wnz * d_neg
    q[9] += wd * d_neg


def _eval_quadric(
    a00: float, a01: float, a02: float, a03: float,
    a11: float, a12: float, a13: float,
    a22: float, a23: float, a33: float,
    x: float, y: float, z: float,
) -> float:
    val = (
        a00 * x * x
        + 2.0 * a01 * x * y
        + 2.0 * a02 * x * z
        + 2.0 * a03 * x
        + a11 * y * y
        + 2.0 * a12 * y * z
        + 2.0 * a13 * y
        + a22 * z * z
        + 2.0 * a23 * z
        + a33
    )
    return val if val > 0.0 else 0.0


def _solve_3x3_sym(
    a00: float, a01: float, a02: float, a03: float,
    a11: float, a12: float, a13: float,
    a22: float, a23: float,
) -> tuple[float, float, float] | None:
    """Solve symmetric 3x3 system `A p = -b` via exact Cramer's rule; returns None if ill-conditioned."""
    c00 = a11 * a22 - a12 * a12
    c01 = a02 * a12 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    det = a00 * c00 + a01 * c01 + a02 * c02
    trace = abs(a00) + abs(a11) + abs(a22)
    if trace <= 1e-18 or abs(det) <= 1e-10 * (trace * trace * trace):
        return None
    c11 = a00 * a22 - a02 * a02
    c12 = a01 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a01
    inv_det = -1.0 / det
    px = (c00 * a03 + c01 * a13 + c02 * a23) * inv_det
    py = (c01 * a03 + c11 * a13 + c12 * a23) * inv_det
    pz = (c02 * a03 + c12 * a13 + c22 * a23) * inv_det
    return px, py, pz


def _project_point_to_two_planes(
    px: float, py: float, pz: float,
    n1: tuple[float, float, float], d1: float,
    n2: tuple[float, float, float], d2: float,
) -> tuple[float, float, float]:
    """Project point `(px, py, pz)` onto intersection line of `n1 . x = d1` and `n2 . x = d2`."""
    n1x, n1y, n1z = n1
    n2x, n2y, n2z = n2
    dot12 = n1x * n2x + n1y * n2y + n1z * n2z
    denom = 1.0 - dot12 * dot12
    if denom <= 0.04:
        # Near-parallel: project onto plane 1
        r1 = d1 - (n1x * px + n1y * py + n1z * pz)
        return px + r1 * n1x, py + r1 * n1y, pz + r1 * n1z
    r1 = d1 - (n1x * px + n1y * py + n1z * pz)
    r2 = d2 - (n2x * px + n2y * py + n2z * pz)
    inv_d = 1.0 / denom
    c1 = (r1 - dot12 * r2) * inv_d
    c2 = (r2 - dot12 * r1) * inv_d
    return (
        px + c1 * n1x + c2 * n2x,
        py + c1 * n1y + c2 * n2y,
        pz + c1 * n1z + c2 * n2z,
    )


def _tri_quality_scalar(
    ax: float, ay: float, az: float,
    bx: float, by: float, bz: float,
    cx: float, cy: float, cz: float,
) -> tuple[float, float, float, float, float]:
    """Return `(nx, ny, nz, dbl_area, q)` for triangle `(A, B, C)`."""
    e1x, e1y, e1z = bx - ax, by - ay, bz - az
    e2x, e2y, e2z = cx - ax, cy - ay, cz - az
    e3x, e3y, e3z = cx - bx, cy - by, cz - bz
    nx = e1y * e2z - e1z * e2y
    ny = e1z * e2x - e1x * e2z
    nz = e1x * e2y - e1y * e2x
    da = math.sqrt(nx * nx + ny * ny + nz * nz)
    l2 = (e1x * e1x + e1y * e1y + e1z * e1z) + (e2x * e2x + e2y * e2y + e2z * e2z) + (
        e3x * e3x + e3y * e3y + e3z * e3z
    )
    q = (_TWO_SQRT3 * da / l2) if l2 > 1e-18 else 0.0
    return nx, ny, nz, da, q


def _post_2e_planar_cleanup(
    verts_in: np.ndarray,
    faces_in: np.ndarray,
    fids_in: np.ndarray,
    facet_normals_in: np.ndarray,
    facet_offsets_in: np.ndarray,
    has_base_facet: bool,
    sil_views: list[dict[str, Any]] | None,
    device: torch.device,
    *,
    flip_passes: int = 2,
    locked_verts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """
    Fast post-2E planar cleanup pass:
      1. Strictly project surviving `rank 1` interior planar vertices onto their exact
         facet planes (0 flips + 18-view silhouette guard).
      2. Perform manifold-safe interior planar edge flips on edges within the same facet
         with `dihedral > 45 deg` or improving `min(q)` (0 flips, 0 non-manifold).
    """
    verts_cur = np.asarray(verts_in, dtype=np.float32).copy()
    faces_cur = np.asarray(faces_in, dtype=np.int32).copy()
    n_v = int(len(verts_cur))
    n_f = int(len(faces_cur))
    if n_v == 0 or n_f == 0 or len(facet_normals_in) == 0:
        return verts_cur, faces_cur, {"post2e_rank1_verts": 0, "post2e_sil_clamped": 0, "post2e_flipped_edges": 0}

    fn_k64 = np.asarray(facet_normals_in, dtype=np.float64)
    fd_k64 = np.asarray(facet_offsets_in, dtype=np.float64)
    v64 = verts_cur.astype(np.float64)
    bbox_diag = max(float(np.linalg.norm(v64.max(axis=0) - v64.min(axis=0))), 1e-6)
    v_edge_len = _compute_vertex_mean_edge_len(v64, faces_cur)

    # Identify surviving rank 1 interior planar vertices (touching ONLY one facet k >= 0)
    f_v = faces_cur.reshape(-1)
    f_k = np.repeat(fids_in, 3)
    v_min_k = np.full(n_v, 1_000_000_000, dtype=np.int32)
    v_max_k = np.full(n_v, -1_000_000_000, dtype=np.int32)
    np.minimum.at(v_min_k, f_v, f_k)
    np.maximum.at(v_max_k, f_v, f_k)
    rank1_m = (v_min_k >= 0) & (v_min_k == v_max_k)
    if locked_verts is not None:
        rank1_m &= ~locked_verts
    n_rank1 = int(np.count_nonzero(rank1_m))

    base_vert_mask = np.zeros(n_v, dtype=bool)
    if has_base_facet:
        is_base_f = fids_in == 0
        if np.any(is_base_f):
            base_vert_mask[faces_cur[is_base_f].reshape(-1)] = True

    n_sil_clamped = 0
    if n_rank1 > 0:
        dV = np.zeros((n_v, 3), dtype=np.float64)
        k1 = v_min_k[rank1_m]
        n1 = fn_k64[k1]
        d1 = fd_k64[k1]
        res1 = d1 - np.sum(n1 * v64[rank1_m], axis=1)
        dV[rank1_m] = res1[:, None] * n1
        if has_base_facet and np.any(base_vert_mask):
            dV[base_vert_mask, 2] = 0.0

        max_d = np.minimum(0.012 * bbox_diag, 2.2 * v_edge_len)
        dn = np.linalg.norm(dV, axis=1)
        dV *= np.minimum(1.0, max_d / np.maximum(dn, 1e-12))[:, None]

        V_t = torch.from_numpy(verts_cur).to(device)
        F_t = torch.from_numpy(faces_cur.astype(np.int64)).to(device)
        dV_t = torch.from_numpy(dV.astype(np.float32)).to(device)
        if sil_views:
            dV_t, n_sil_clamped = _clamp_displacement_to_train_silhouettes_gpu(
                V_t, dV_t, sil_views, V_fg_ref_t=V_t, n_steps=6
            )

        n_orig_t, area_orig_t = clay._compute_face_normals_and_areas_gpu(V_t, F_t)
        is_planar_f_t = torch.from_numpy(fids_in >= 0).to(device=device, dtype=torch.bool)
        n_facet_f_t = torch.from_numpy(
            fn_k64[np.maximum(fids_in, 0)].astype(np.float32)
        ).to(device)

        V_proj_t, _, _ = _apply_planar_foldover_safe_displacement_gpu(
            V_base=V_t,
            dV_init=dV_t,
            faces=F_t,
            n_cur=n_orig_t,
            area_cur=area_orig_t,
            n_orig=n_orig_t,
            area_orig=area_orig_t,
            is_planar_f=is_planar_f_t,
            n_facet_f=n_facet_f_t,
            min_dot_cur=0.10,
            min_dot_facet=0.30,
            min_dot_nonplanar_orig=0.30,
            min_dot_planar_orig=0.02,
            min_area_ratio_planar=0.08,
            min_area_ratio_nonplanar=0.15,
            damp_factor=0.40,
            max_rounds=8,
        )
        verts_cur = V_proj_t.cpu().numpy().astype(np.float32)
        del V_t, F_t, dV_t, n_orig_t, area_orig_t, is_planar_f_t, n_facet_f_t, V_proj_t
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Part 2: Manifold-safe interior planar edge flips within the same facet
    v64 = verts_cur.astype(np.float64)
    total_flipped = 0
    stride = int(max(n_v, 1))
    cos_85 = math.cos(math.radians(85.0))

    for _ in range(int(flip_passes)):
        edges_p, fa_pairs_p, _, topo_p = clay._extract_edge_topology(faces_cur, n_v)
        if len(edges_p) == 0 or topo_p["non_manifold_edges"] > 0:
            break

        e_u = np.minimum(edges_p[:, 0], edges_p[:, 1]).astype(np.int64)
        e_v = np.maximum(edges_p[:, 0], edges_p[:, 1]).astype(np.int64)
        edge_set = set((e_u * stride + e_v).tolist())

        f0_all = fa_pairs_p[:, 0]
        f1_all = fa_pairs_p[:, 1]
        l0_all = fids_in[f0_all]
        l1_all = fids_in[f1_all]
        cand_e = np.flatnonzero((l0_all >= 0) & (l0_all == l1_all))
        if len(cand_e) == 0:
            break

        touched_faces: set[int] = set()
        pass_flips = 0
        for eid in cand_e:
            f0 = int(f0_all[eid])
            f1 = int(f1_all[eid])
            if f0 in touched_faces or f1 in touched_faces:
                continue
            u = int(edges_p[eid, 0])
            v = int(edges_p[eid, 1])

            d0, opp0 = _oriented_edge_opposite(faces_cur[f0], u, v)
            d1, opp1 = _oriented_edge_opposite(faces_cur[f1], u, v)
            if d0 == 0 or d1 == 0 or d0 == d1 or opp0 < 0 or opp1 < 0 or opp0 == opp1:
                continue
            if locked_verts is not None and any(locked_verts[k] for k in (u, v, opp0, opp1)):
                continue
            if d0 == 1:
                uu, vv, a, b = u, v, opp0, opp1
            else:
                uu, vv, a, b = v, u, opp0, opp1

            ab_lo, ab_hi = (a, b) if a < b else (b, a)
            ab_key = ab_lo * stride + ab_hi
            if ab_key in edge_set:
                continue

            ax, ay, az = float(v64[a, 0]), float(v64[a, 1]), float(v64[a, 2])
            bx, by, bz = float(v64[b, 0]), float(v64[b, 1]), float(v64[b, 2])
            ux, uy, uz = float(v64[uu, 0]), float(v64[uu, 1]), float(v64[uu, 2])
            vx_, vy_, vz_ = float(v64[vv, 0]), float(v64[vv, 1]), float(v64[vv, 2])

            o0x, o0y, o0z, da_o0, q_o0 = _tri_quality_scalar(ux, uy, uz, vx_, vy_, vz_, ax, ay, az)
            o1x, o1y, o1z, da_o1, q_o1 = _tri_quality_scalar(vx_, vy_, vz_, ux, uy, uz, bx, by, bz)
            if da_o0 <= 1e-12 or da_o1 <= 1e-12:
                continue
            dot_old = max(-1.0, min(1.0, (o0x * o1x + o0y * o1y + o0z * o1z) / (da_o0 * da_o1)))
            dih_old = math.degrees(math.acos(dot_old))
            min_q_old = min(q_o0, q_o1)

            # Replacement triangles preserving outward winding: t0=(a, uu, b), t1=(b, vv, a)
            n0x, n0y, n0z, da_n0, q_n0 = _tri_quality_scalar(ax, ay, az, ux, uy, uz, bx, by, bz)
            n1x, n1y, n1z, da_n1, q_n1 = _tri_quality_scalar(bx, by, bz, vx_, vy_, vz_, ax, ay, az)
            if da_n0 <= 1e-11 or da_n1 <= 1e-11:
                continue

            k_f = int(l0_all[eid])
            knx, kny, knz = float(fn_k64[k_f, 0]), float(fn_k64[k_f, 1]), float(fn_k64[k_f, 2])
            if (n0x * knx + n0y * kny + n0z * knz) / da_n0 < 0.50:
                continue
            if (n1x * knx + n1y * kny + n1z * knz) / da_n1 < 0.50:
                continue

            dot_new = max(-1.0, min(1.0, (n0x * n1x + n0y * n1y + n0z * n1z) / (da_n0 * da_n1)))
            if dot_new < cos_85:
                continue
            dih_new = math.degrees(math.acos(dot_new))
            min_q_new = min(q_n0, q_n1)

            fix_fold = (dih_old > 45.0) and (dih_new < dih_old - 5.0) and (min_q_new >= min(0.10, min_q_old))
            improve_q = (min_q_new > min_q_old + 0.04) and (dih_new <= max(dih_old + 2.0, 10.0))
            if not (fix_fold or improve_q):
                continue

            uv_lo, uv_hi = (uu, vv) if uu < vv else (vv, uu)
            edge_set.discard(uv_lo * stride + uv_hi)
            edge_set.add(ab_key)
            faces_cur[f0] = (a, uu, b)
            faces_cur[f1] = (b, vv, a)
            touched_faces.add(f0)
            touched_faces.add(f1)
            pass_flips += 1

        total_flipped += pass_flips
        if pass_flips == 0:
            break

    return verts_cur, faces_cur, {
        "post2e_rank1_verts": n_rank1,
        "post2e_sil_clamped": int(n_sil_clamped),
        "post2e_flipped_edges": int(total_flipped),
    }


def run_stage_2e_watertight_planar_qem(
    verts_in: np.ndarray,
    faces_in: np.ndarray,
    facet_ids_in: np.ndarray,
    facet_normals_in: np.ndarray,
    facet_offsets_in: np.ndarray,
    dca_normals_in: np.ndarray,
    has_base_facet: bool,
    z_base: float | None,
    *,
    train_poses: list[dict[str, Any]] | None = None,
    device: torch.device | None = None,
    locked_verts: np.ndarray | None = None,
    target_faces: int = 28000,
    max_qem_err_ratio: float = 0.0022,
    crease_angle_deg: float = 25.0,
) -> dict[str, Any]:
    """
    Stage 2E: Fast priority-queue watertight manifold-safe planar-aware QEM edge collapse
    + fast post-2E planar cleanup pass.

    Guarantees:
      - Exact closed 2-manifold link condition (`len(nbr(u) & nbr(v)) == 2`,
        `len(shared_faces) == 2`, `deg(w) >= 4` for `w in common`).
      - Zero face flips, sliver guard (`q >= 0.14` / `>= 0.18` on twigs), and same-facet
        `<= 88 deg` dihedral fold guard.
      - Zero open edges and zero non-manifold edges after simplification.
      - Straight crease boundary collapses constrained to convex hull of `(u, v)`.
      - Post-2E exact `rank 1` plane projection (0 flips + silhouette check) and
        manifold-safe interior planar edge flips.
    """
    t0 = time.perf_counter()
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sil_views = _preload_train_silhouette_masks_gpu(train_poses, dev)

    v64 = np.asarray(verts_in, dtype=np.float64)
    f32 = np.asarray(faces_in, dtype=np.int32)
    fids_in = np.asarray(facet_ids_in, dtype=np.int32)
    fn_k_arr = np.asarray(facet_normals_in, dtype=np.float64)
    fd_k_arr = np.asarray(facet_offsets_in, dtype=np.float64)
    n_dca_in = clay._safe_unit_normals_np(dca_normals_in).astype(np.float64)

    n_v = int(len(v64))
    n_f = int(len(f32))
    bbox_diag = max(float(np.linalg.norm(v64.max(axis=0) - v64.min(axis=0))), 1e-6)
    edges_init, fa_pairs_init, _, topo_in = clay._extract_edge_topology(f32, n_v)
    if topo_in["open_edges"] != 0 or topo_in["non_manifold_edges"] != 0:
        raise RuntimeError(f"Stage 2E requires watertight manifold input, got {topo_in}")

    # Convert to pure-Python scalar arrays/sets for fast O(deg) inner collapse loop
    vx = v64[:, 0].tolist()
    vy = v64[:, 1].tolist()
    vz = v64[:, 2].tolist()
    f_v0 = f32[:, 0].tolist()
    f_v1 = f32[:, 1].tolist()
    f_v2 = f32[:, 2].tolist()
    f_facet = fids_in.tolist()
    f_alive = bytearray(b"\x01") * n_f
    v_alive = bytearray(b"\x01") * n_v
    v_ver = [0] * n_v

    v_faces: list[set[int]] = [set() for _ in range(n_v)]
    v_nbrs: list[set[int]] = [set() for _ in range(n_v)]
    for fi in range(n_f):
        a = f_v0[fi]
        b = f_v1[fi]
        c = f_v2[fi]
        v_faces[a].add(fi)
        v_faces[b].add(fi)
        v_faces[c].add(fi)
        v_nbrs[a].add(b)
        v_nbrs[a].add(c)
        v_nbrs[b].add(a)
        v_nbrs[b].add(c)
        v_nbrs[c].add(a)
        v_nbrs[c].add(b)

    fn_k_tup = [
        (float(fn_k_arr[k, 0]), float(fn_k_arr[k, 1]), float(fn_k_arr[k, 2]))
        for k in range(len(fn_k_arr))
    ]
    fd_k_list = [float(x) for x in fd_k_arr.tolist()]

    # Build Garland-Heckbert vertex quadrics (normalized by total face area)
    fn_geo, f_areas, _ = _compute_face_geom_f64(v64, f32)
    mean_area = max(float(np.mean(f_areas)) if n_f > 0 else 1e-6, 1e-12)
    edge_lens = np.linalg.norm(v64[edges_init[:, 1]] - v64[edges_init[:, 0]], axis=1) if len(edges_init) else np.ones(1)
    med_edge_len = max(float(np.median(edge_lens)), 1e-6)

    Q: list[list[float]] = [[0.0] * 10 for _ in range(n_v)]
    for fi in range(n_f):
        w_f = max(float(f_areas[fi]) / mean_area, 0.05)
        k = f_facet[fi]
        if k >= 0:
            nx, ny, nz = fn_k_tup[k]
            d_neg = -fd_k_list[k]
        else:
            nx = float(fn_geo[fi, 0])
            ny = float(fn_geo[fi, 1])
            nz = float(fn_geo[fi, 2])
            a0 = f_v0[fi]
            d_neg = -(nx * vx[a0] + ny * vy[a0] + nz * vz[a0])
        _add_plane_quadric(Q[f_v0[fi]], nx, ny, nz, d_neg, w_f)
        _add_plane_quadric(Q[f_v1[fi]], nx, ny, nz, d_neg, w_f)
        _add_plane_quadric(Q[f_v2[fi]], nx, ny, nz, d_neg, w_f)

    # Add perpendicular preservation planes along facet boundaries, sharp creases (>25 deg), and base rim
    cos_crease = math.cos(math.radians(float(crease_angle_deg)))
    for ei in range(len(edges_init)):
        u = int(edges_init[ei, 0])
        v = int(edges_init[ei, 1])
        fa = int(fa_pairs_init[ei, 0])
        fb = int(fa_pairs_init[ei, 1])
        ka = f_facet[fa]
        kb = f_facet[fb]
        dot_ab = float(
            fn_geo[fa, 0] * fn_geo[fb, 0]
            + fn_geo[fa, 1] * fn_geo[fb, 1]
            + fn_geo[fa, 2] * fn_geo[fb, 2]
        )
        is_rim = has_base_facet and ((ka == 0) != (kb == 0))
        is_bnd = (ka != kb) or (dot_ab < cos_crease)
        if not is_bnd:
            continue
        ex = vx[v] - vx[u]
        ey = vy[v] - vy[u]
        ez = vz[v] - vz[u]
        elen = math.sqrt(ex * ex + ey * ey + ez * ez)
        if elen <= 1e-10:
            continue
        anx = float(fn_geo[fa, 0] + fn_geo[fb, 0])
        any_ = float(fn_geo[fa, 1] + fn_geo[fb, 1])
        anz = float(fn_geo[fa, 2] + fn_geo[fb, 2])
        wx = ey * anz - ez * any_
        wy = ez * anx - ex * anz
        wz = ex * any_ - ey * anx
        wn = math.sqrt(wx * wx + wy * wy + wz * wz)
        if wn <= 1e-10:
            continue
        wx /= wn
        wy /= wn
        wz /= wn
        wd_neg = -(wx * vx[u] + wy * vy[u] + wz * vz[u])
        w_wall = (28.0 if is_rim else (10.0 if dot_ab < cos_crease else 6.0)) * (elen / med_edge_len)
        _add_plane_quadric(Q[u], wx, wy, wz, wd_neg, w_wall)
        _add_plane_quadric(Q[v], wx, wy, wz, wd_neg, w_wall)

    # Dynamic per-vertex facet classification
    # Feature class hierarchy (higher = more constrained):
    #   0: interior planar (touches exactly 1 facet k >= 0)
    #   1: straight facet boundary (touches exactly 2 non-base planar facets)
    #   2: base rim (touches base facet 0 + 1 side facet)
    #   3: corner (touches >= 3 planar facets, or sharp crease bend)
    #   4: twig / non-planar (touches facet == -1)
    v_fset: list[tuple[int, ...]] = [()] * n_v
    v_cls = [0] * n_v

    def _classify_vertex(vi: int) -> None:
        fs = set()
        for fi in v_faces[vi]:
            fs.add(f_facet[fi])
        ft = tuple(sorted(fs))
        v_fset[vi] = ft
        if -1 in fs:
            v_cls[vi] = 4
        elif len(fs) <= 1:
            v_cls[vi] = 0
        elif len(fs) == 2:
            if has_base_facet and 0 in fs:
                v_cls[vi] = 2
            else:
                v_cls[vi] = 1
        else:
            v_cls[vi] = 3

    for vi in range(n_v):
        _classify_vertex(vi)

    # Geometry & QEM guard thresholds
    max_plane_dev = 0.0028 * bbox_diag
    max_collapse_step = max(0.25 * bbox_diag, 12.0 * med_edge_len)
    max_bnd_collapse_step = max(0.15 * bbox_diag, 8.0 * med_edge_len)
    max_twig_step = 2.2 * med_edge_len
    max_qem_cost = (float(max_qem_err_ratio) * bbox_diag) ** 2
    cos_bnd_straight = math.cos(math.radians(22.0))
    cos_rim_straight = math.cos(math.radians(10.0))
    cos_88 = math.cos(math.radians(88.0))

    def _is_boundary_vertex_straight(vi: int, fpair: tuple[int, int], cos_lim: float) -> bool:
        """Check whether the two boundary edges incident to `vi` between facets `fpair` are nearly collinear."""
        bnd_dirs: list[tuple[float, float, float]] = []
        ux, uy, uz = vx[vi], vy[vi], vz[vi]
        for nb in v_nbrs[vi]:
            sh = v_faces[vi] & v_faces[nb]
            if len(sh) != 2:
                continue
            it = iter(sh)
            f_a = next(it)
            f_b = next(it)
            ka, kb = f_facet[f_a], f_facet[f_b]
            if ka > kb:
                ka, kb = kb, ka
            if (ka, kb) == fpair:
                dx = vx[nb] - ux
                dy = vy[nb] - uy
                dz = vz[nb] - uz
                dl = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dl > 1e-10:
                    bnd_dirs.append((dx / dl, dy / dl, dz / dl))
        if len(bnd_dirs) != 2:
            return False
        d0, d1 = bnd_dirs[0], bnd_dirs[1]
        return -(d0[0] * d1[0] + d0[1] * d1[1] + d0[2] * d1[2]) >= cos_lim

    def _compute_edge_collapse(u: int, v: int) -> tuple[float, float, float, float] | None:
        """
        Compute `(cost, px, py, pz)` for collapsing edge `(u, v)`, or `None` if forbidden.
        """
        if locked_verts is not None and (locked_verts[u] or locked_verts[v]):
            return None
        cu = v_cls[u]
        cv = v_cls[v]
        fu = v_fset[u]
        fv = v_fset[v]

        ux, uy, uz = vx[u], vy[u], vz[u]
        vx_, vy_, vz_ = vx[v], vy[v], vz[v]
        ex = vx_ - ux
        ey = vy_ - uy
        ez = vz_ - uz
        elen = math.sqrt(ex * ex + ey * ey + ez * ez)

        qu = Q[u]
        qv = Q[v]
        a00 = qu[0] + qv[0]
        a01 = qu[1] + qv[1]
        a02 = qu[2] + qv[2]
        a03 = qu[3] + qv[3]
        a11 = qu[4] + qv[4]
        a12 = qu[5] + qv[5]
        a13 = qu[6] + qv[6]
        a22 = qu[7] + qv[7]
        a23 = qu[8] + qv[8]
        a33 = qu[9] + qv[9]

        # Case A: Both interior planar in the same facet k
        if cu == 0 and cv == 0:
            if fu != fv or len(fu) != 1:
                return None
            k = fu[0]
            if elen > max_collapse_step:
                return None
            n_k = fn_k_tup[k]
            d_k = fd_k_list[k]

            cands = [
                (0.5 * (ux + vx_), 0.5 * (uy + vy_), 0.5 * (uz + vz_)),
                (ux, uy, uz),
                (vx_, vy_, vz_),
            ]
            opt = _solve_3x3_sym(a00, a01, a02, a03, a11, a12, a13, a22, a23)
            if opt is not None:
                ox, oy, oz = opt
                if (ox - ux) ** 2 + (oy - uy) ** 2 + (oz - uz) ** 2 <= (1.5 * elen + 1e-6) ** 2:
                    cands.append(opt)

            best_c = 1e30
            bx = by = bz = 0.0
            nx, ny, nz = n_k
            for px, py, pz in cands:
                # Project strictly onto facet plane k
                r = d_k - (nx * px + ny * py + nz * pz)
                px += r * nx
                py += r * ny
                pz += r * nz
                if has_base_facet and k == 0 and z_base is not None:
                    pz = float(z_base)
                c_val = _eval_quadric(a00, a01, a02, a03, a11, a12, a13, a22, a23, a33, px, py, pz)
                if c_val < best_c:
                    best_c = c_val
                    bx, by, bz = px, py, pz

            sliver_scale = 0.45 if elen < 0.35 * med_edge_len else 1.0
            len_reg = 1e-6 * (elen / max(bbox_diag, 1e-6)) ** 2
            return (best_c + len_reg) * sliver_scale, bx, by, bz

        # Case B: One interior planar vertex collapsing onto a more constrained vertex (does not move crease/rim/twig!)
        if cu == 0 and cv > 0:
            if len(fu) != 1 or fu[0] not in fv:
                return None
            if elen > max_collapse_step:
                return None
            px, py, pz = vx_, vy_, vz_
            if has_base_facet and fu[0] == 0 and z_base is not None:
                pz = float(z_base)
            c_val = _eval_quadric(a00, a01, a02, a03, a11, a12, a13, a22, a23, a33, px, py, pz)
            len_reg = 1.5e-6 * (elen / max(bbox_diag, 1e-6)) ** 2
            return (c_val + len_reg) * 1.15, px, py, pz

        if cv == 0 and cu > 0:
            if len(fv) != 1 or fv[0] not in fu:
                return None
            if elen > max_collapse_step:
                return None
            px, py, pz = ux, uy, uz
            if has_base_facet and fv[0] == 0 and z_base is not None:
                pz = float(z_base)
            c_val = _eval_quadric(a00, a01, a02, a03, a11, a12, a13, a22, a23, a33, px, py, pz)
            len_reg = 1.5e-6 * (elen / max(bbox_diag, 1e-6)) ** 2
            return (c_val + len_reg) * 1.15, px, py, pz

        # Case C: Straight facet boundary vertex collapsing symmetrically onto corner or same-pair boundary vertex.
        # Keep placement strictly within the convex hull of (u, v) so silhouettes NEVER inflate!
        if ((cu in (1, 2)) and (cv in (1, 2, 3))) or ((cv in (1, 2)) and (cu in (1, 2, 3))):
            if elen > max_bnd_collapse_step:
                return None
            u_ok = (
                cu in (1, 2)
                and len(fu) == 2
                and set(fu).issubset(set(fv))
                and _is_boundary_vertex_straight(
                    u, (fu[0], fu[1]), cos_rim_straight if cu == 2 else cos_bnd_straight
                )
            )
            v_ok = (
                cv in (1, 2)
                and len(fv) == 2
                and set(fv).issubset(set(fu))
                and _is_boundary_vertex_straight(
                    v, (fv[0], fv[1]), cos_rim_straight if cv == 2 else cos_bnd_straight
                )
            )
            if not u_ok and not v_ok:
                return None

            is_rim = (cu == 2 and u_ok) or (cv == 2 and v_ok)
            fpair = (fu[0], fu[1]) if u_ok else (fv[0], fv[1])
            n_p0, d_p0 = fn_k_tup[fpair[0]], fd_k_list[fpair[0]]
            n_p1, d_p1 = fn_k_tup[fpair[1]], fd_k_list[fpair[1]]

            cands_c: list[tuple[float, float, float]] = []
            if u_ok and v_ok:
                cands_c.append((0.5 * (ux + vx_), 0.5 * (uy + vy_), 0.5 * (uz + vz_)))
                cands_c.append((ux, uy, uz))
                cands_c.append((vx_, vy_, vz_))
            elif u_ok:
                cands_c.append((vx_, vy_, vz_))
            else:
                cands_c.append((ux, uy, uz))

            best_c = 1e30
            bx = by = bz = 0.0
            found_c = False
            for px, py, pz in cands_c:
                # Require max_plane_dev on BOTH incident planes
                if abs(n_p0[0] * px + n_p0[1] * py + n_p0[2] * pz - d_p0) > max_plane_dev:
                    continue
                if abs(n_p1[0] * px + n_p1[1] * py + n_p1[2] * pz - d_p1) > max_plane_dev:
                    continue
                c_val = _eval_quadric(a00, a01, a02, a03, a11, a12, a13, a22, a23, a33, px, py, pz)
                if c_val < best_c:
                    best_c = c_val
                    bx, by, bz = px, py, pz
                    found_c = True
            if not found_c:
                return None

            pen = 22.0 if is_rim else 2.0
            len_reg = (2e-5 if is_rim else 2.5e-6) * (elen / max(bbox_diag, 1e-6)) ** 2
            return (best_c + len_reg) * pen, bx, by, bz

        # Case D: Moderate smooth-trunk / twig collapses (penalty 14.0, dot_old>=0.65 & q_new>=0.18 in geom_ok)
        if cu == 4 and cv == 4:
            if elen > max_twig_step:
                return None
            if fu != fv:
                return None
            cands = [
                (0.5 * (ux + vx_), 0.5 * (uy + vy_), 0.5 * (uz + vz_)),
                (ux, uy, uz),
                (vx_, vy_, vz_),
            ]
            opt = _solve_3x3_sym(a00, a01, a02, a03, a11, a12, a13, a22, a23)
            if opt is not None:
                ox, oy, oz = opt
                if (ox - ux) ** 2 + (oy - uy) ** 2 + (oz - uz) ** 2 <= (0.85 * elen + 1e-6) ** 2:
                    cands.append(opt)
            best_c = 1e30
            bx = by = bz = 0.0
            for px, py, pz in cands:
                if has_base_facet and 0 in fu and z_base is not None:
                    pz = float(z_base)
                c_val = _eval_quadric(a00, a01, a02, a03, a11, a12, a13, a22, a23, a33, px, py, pz)
                if c_val < best_c:
                    best_c = c_val
                    bx, by, bz = px, py, pz
            len_reg = 1e-5 * (elen / max(bbox_diag, 1e-6)) ** 2
            return (best_c + len_reg) * 14.0, bx, by, bz

        return None

    # Initialize priority queue with all eligible edges
    heap: list[tuple[float, int, int, int, int]] = []
    for ei in range(len(edges_init)):
        u = int(edges_init[ei, 0])
        v = int(edges_init[ei, 1])
        res = _compute_edge_collapse(u, v)
        if res is not None and res[0] <= max_qem_cost:
            heapq.heappush(heap, (res[0], u, v, 0, 0))

    alive_faces = n_f
    n_collapses = 0
    n_interior_collapses = 0
    n_boundary_collapses = 0
    n_twig_collapses = 0
    stop_reason = "heap_exhausted"

    while heap and alive_faces > int(target_faces):
        cost_h, u, v, vu, vv = heapq.heappop(heap)
        if cost_h > max_qem_cost:
            stop_reason = "error_ceiling"
            break
        if not v_alive[u] or not v_alive[v]:
            continue
        if v_ver[u] != vu or v_ver[v] != vv:
            continue
        if v not in v_nbrs[u]:
            continue

        # Exact closed 2-manifold link condition
        common = v_nbrs[u] & v_nbrs[v]
        if len(common) != 2:
            continue
        shared = v_faces[u] & v_faces[v]
        if len(shared) != 2:
            continue
        # Guard against collapsing a tetrahedron into 2 doubled opposite triangles
        tet_unsafe = False
        for w in common:
            if len(v_nbrs[w]) < 4:
                tet_unsafe = True
                break
        if tet_unsafe:
            continue

        # Re-evaluate exact collapse cost & placement under current state
        res = _compute_edge_collapse(u, v)
        if res is None or res[0] > max_qem_cost:
            continue
        cost_now, px, py, pz = res
        if cost_now > cost_h * 1.25 + 1e-12:
            heapq.heappush(heap, (cost_now, u, v, vu, vv))
            continue

        # Geometric zero-flip, triangle quality `q`, plane-fidelity & <= 88 deg fold verification
        cu_pre, cv_pre = v_cls[u], v_cls[v]
        is_twig_collapse = (cu_pre == 4 and cv_pre == 4)
        min_dot_req = 0.65 if is_twig_collapse else 0.30

        geom_ok = True
        new_n: dict[int, tuple[float, float, float]] = {}
        spoke_faces: dict[int, list[int]] = {}
        surv_info: list[tuple[int, int, int, int]] = []

        for fi in v_faces[u] | v_faces[v]:
            if fi in shared:
                continue
            a = f_v0[fi]
            b = f_v1[fi]
            c = f_v2[fi]
            ax, ay, az = vx[a], vy[a], vz[a]
            bx_, by_, bz_ = vx[b], vy[b], vz[b]
            cx, cy, cz = vx[c], vy[c], vz[c]

            ox, oy, oz, oda, q_old = _tri_quality_scalar(ax, ay, az, bx_, by_, bz_, cx, cy, cz)
            if oda <= 1e-12:
                geom_ok = False
                break

            # New triangle with u or v replaced by (px, py, pz)
            if a == u or a == v:
                nax, nay, naz = px, py, pz
                nbx, nby, nbz = bx_, by_, bz_
                ncx, ncy, ncz = cx, cy, cz
                w1, w2 = b, c
            elif b == u or b == v:
                nax, nay, naz = ax, ay, az
                nbx, nby, nbz = px, py, pz
                ncx, ncy, ncz = cx, cy, cz
                w1, w2 = a, c
            else:
                nax, nay, naz = ax, ay, az
                nbx, nby, nbz = bx_, by_, bz_
                ncx, ncy, ncz = px, py, pz
                w1, w2 = a, b

            nx_, ny_, nz_, nda, q_new = _tri_quality_scalar(nax, nay, naz, nbx, nby, nbz, ncx, ncy, ncz)
            if nda <= 1e-11:
                geom_ok = False
                break

            dot_old = (ox * nx_ + oy * ny_ + oz * nz_) / (oda * nda)
            if dot_old < min_dot_req:
                geom_ok = False
                break

            # Strict sliver guard
            if is_twig_collapse:
                if q_new < 0.18:
                    geom_ok = False
                    break
            elif q_new < 0.14 and q_new < 0.90 * q_old:
                geom_ok = False
                break

            inv_nda = 1.0 / nda
            unx = nx_ * inv_nda
            uny = ny_ * inv_nda
            unz = nz_ * inv_nda

            k_f = f_facet[fi]
            if k_f >= 0:
                knx, kny, knz = fn_k_tup[k_f]
                if (knx * unx + kny * uny + knz * unz) < 0.50:
                    geom_ok = False
                    break
                if abs(knx * px + kny * py + knz * pz - fd_k_list[k_f]) > max_plane_dev:
                    geom_ok = False
                    break

            new_n[fi] = (unx, uny, unz)
            sf1 = spoke_faces.get(w1)
            if sf1 is None:
                spoke_faces[w1] = [fi]
            else:
                sf1.append(fi)
            sf2 = spoke_faces.get(w2)
            if sf2 is None:
                spoke_faces[w2] = [fi]
            else:
                sf2.append(fi)
            surv_info.append((fi, k_f, w1, w2))

        # Check newly-adjacent spoke pairs & ring-neighbor pairs for > 88 deg same-facet fold
        if geom_ok:
            for flist in spoke_faces.values():
                if len(flist) == 2:
                    fa_s, fb_s = flist[0], flist[1]
                    ka_s = f_facet[fa_s]
                    if ka_s == f_facet[fb_s]:
                        na = new_n[fa_s]
                        nb = new_n[fb_s]
                        if (na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2]) < cos_88:
                            geom_ok = False
                            break

        if geom_ok:
            for fi, k_f, w1, w2 in surv_info:
                na = new_n[fi]
                for nb_f in v_faces[w1] & v_faces[w2]:
                    if nb_f == fi or nb_f in shared:
                        continue
                    if f_facet[nb_f] != k_f:
                        continue
                    nbn = new_n.get(nb_f)
                    if nbn is None:
                        ra, rb, rc = f_v0[nb_f], f_v1[nb_f], f_v2[nb_f]
                        re1x = vx[rb] - vx[ra]
                        re1y = vy[rb] - vy[ra]
                        re1z = vz[rb] - vz[ra]
                        re2x = vx[rc] - vx[ra]
                        re2y = vy[rc] - vy[ra]
                        re2z = vz[rc] - vz[ra]
                        rnx = re1y * re2z - re1z * re2y
                        rny = re1z * re2x - re1x * re2z
                        rnz = re1x * re2y - re1y * re2x
                        rda = math.sqrt(rnx * rnx + rny * rny + rnz * rnz)
                        if rda <= 1e-12:
                            continue
                        nbn = (rnx / rda, rny / rda, rnz / rda)
                    if (na[0] * nbn[0] + na[1] * nbn[1] + na[2] * nbn[2]) < cos_88:
                        geom_ok = False
                        break
                if not geom_ok:
                    break

        if not geom_ok:
            continue

        # Track collapse stats before mutating
        if cu_pre == 0 or cv_pre == 0:
            n_interior_collapses += 1
        elif cu_pre == 4 and cv_pre == 4:
            n_twig_collapses += 1
        else:
            n_boundary_collapses += 1

        # Commit manifold-safe collapse: merge v into u at (px, py, pz)
        vx[u] = px
        vy[u] = py
        vz[u] = pz
        qu = Q[u]
        qv = Q[v]
        for qi in range(10):
            qu[qi] += qv[qi]

        for fi in shared:
            f_alive[fi] = 0
            v_faces[u].discard(fi)
            v_faces[v].discard(fi)
            for w in common:
                v_faces[w].discard(fi)
        alive_faces -= 2

        # Rewire surviving faces of v to point to u
        for fi in v_faces[v]:
            if f_v0[fi] == v:
                f_v0[fi] = u
            elif f_v1[fi] == v:
                f_v1[fi] = u
            elif f_v2[fi] == v:
                f_v2[fi] = u
            v_faces[u].add(fi)

        # Rewire neighbor sets
        v_nbrs[u].discard(v)
        v_nbrs[v].discard(u)
        for nb in v_nbrs[v]:
            v_nbrs[nb].discard(v)
            v_nbrs[nb].add(u)
            v_nbrs[u].add(nb)

        v_alive[v] = 0
        v_faces[v].clear()
        v_nbrs[v].clear()

        v_ver[u] += 1
        _classify_vertex(u)
        for nb in v_nbrs[u]:
            _classify_vertex(nb)
        for nb in v_nbrs[u]:
            a_e, b_e = (u, nb) if u < nb else (nb, u)
            res2 = _compute_edge_collapse(a_e, b_e)
            if res2 is not None and res2[0] <= max_qem_cost:
                heapq.heappush(heap, (res2[0], a_e, b_e, v_ver[a_e], v_ver[b_e]))

        n_collapses += 1

    if alive_faces <= int(target_faces):
        stop_reason = "target_faces_reached"

    # Compact surviving vertices and faces
    alive_v_idx = [vi for vi in range(n_v) if v_alive[vi] and len(v_faces[vi]) > 0]
    v_remap = np.full(n_v, -1, dtype=np.int32)
    v_remap[alive_v_idx] = np.arange(len(alive_v_idx), dtype=np.int32)

    verts_out = np.column_stack([
        np.fromiter((vx[i] for i in alive_v_idx), dtype=np.float32, count=len(alive_v_idx)),
        np.fromiter((vy[i] for i in alive_v_idx), dtype=np.float32, count=len(alive_v_idx)),
        np.fromiter((vz[i] for i in alive_v_idx), dtype=np.float32, count=len(alive_v_idx)),
    ]).astype(np.float32)

    alive_f_idx = [fi for fi in range(n_f) if f_alive[fi]]
    faces_out = np.empty((len(alive_f_idx), 3), dtype=np.int32)
    fids_out_raw = np.empty((len(alive_f_idx),), dtype=np.int32)
    dca_n_carried = np.empty((len(alive_f_idx), 3), dtype=np.float32)
    for idx_new, fi in enumerate(alive_f_idx):
        faces_out[idx_new, 0] = v_remap[f_v0[fi]]
        faces_out[idx_new, 1] = v_remap[f_v1[fi]]
        faces_out[idx_new, 2] = v_remap[f_v2[fi]]
        fids_out_raw[idx_new] = f_facet[fi]
        dca_n_carried[idx_new] = n_dca_in[fi]

    # Verify exact watertight manifoldness before post-2E cleanup
    _, _, _, topo_pre_clean = clay._extract_edge_topology(faces_out, len(verts_out))
    if topo_pre_clean["open_edges"] != 0 or topo_pre_clean["non_manifold_edges"] != 0:
        raise RuntimeError(f"Stage 2E produced invalid topology: {topo_pre_clean}")

    # Compact surviving facet table (preserving facet 0 as base cap if present)
    is_base_out = (fids_out_raw == 0) if has_base_facet else np.zeros(len(faces_out), dtype=bool)
    fids_out, n_facets_out = _compact_facet_labels(fids_out_raw, has_base_facet, is_base_out)

    # Map compacted facet ids back to their exact fitted planes
    facet_normals_out = np.zeros((n_facets_out, 3), dtype=np.float32)
    facet_offsets_out = np.zeros((n_facets_out,), dtype=np.float32)
    if n_facets_out > 0:
        for new_k in range(n_facets_out):
            if has_base_facet and new_k == 0 and z_base is not None:
                facet_normals_out[0] = np.array([0.0, 0.0, -1.0], dtype=np.float32)
                facet_offsets_out[0] = np.float32(-float(z_base))
                continue
            f_m = np.flatnonzero(fids_out == new_k)
            old_k = int(fids_out_raw[f_m[0]])
            facet_normals_out[new_k] = fn_k_arr[old_k].astype(np.float32)
            facet_offsets_out[new_k] = np.float32(fd_k_arr[old_k])

    # Fast post-2E planar cleanup pass: rank-1 projection (0 flips + sil check) + interior planar flips
    verts_out, faces_out, post2e_stats = _post_2e_planar_cleanup(
        verts_in=verts_out,
        faces_in=faces_out,
        fids_in=fids_out,
        facet_normals_in=facet_normals_out,
        facet_offsets_in=facet_offsets_out,
        has_base_facet=has_base_facet,
        sil_views=sil_views,
        device=dev,
        flip_passes=2,
        locked_verts=locked_verts[alive_v_idx] if locked_verts is not None else None,
    )

    # Re-verify exact watertight manifoldness after post-2E cleanup
    edges_out, fa_pairs_out, _, topo_out = clay._extract_edge_topology(faces_out, len(verts_out))
    if topo_out["open_edges"] != 0 or topo_out["non_manifold_edges"] != 0:
        raise RuntimeError(f"Post-2E cleanup produced invalid topology: {topo_out}")

    fn_out, face_areas_out, face_centroids_out = _compute_face_geom_f64(verts_out, faces_out)
    q_stats_out = _compute_mesh_planar_quality_stats(verts_out, faces_out, fids_out, fa_pairs_out)

    is_planar_out = fids_out >= 0
    face_normals_f32 = clay._safe_unit_normals_np(fn_out.astype(np.float32))
    vert_normals_f32 = clay._compute_vertex_normals_np(verts_out, faces_out)

    # Clean dca_face_normals: facet plane normal for planar faces, smooth normal for twigs
    dca_face_normals_out = np.empty_like(face_normals_f32)
    if np.any(is_planar_out):
        dca_face_normals_out[is_planar_out] = facet_normals_out[fids_out[is_planar_out]]
    if np.any(~is_planar_out):
        twig_smooth = vert_normals_f32[faces_out[~is_planar_out]].mean(axis=1)
        twig_n = 0.55 * dca_n_carried[~is_planar_out] + 0.45 * twig_smooth
        dca_face_normals_out[~is_planar_out] = clay._safe_unit_normals_np(twig_n)
    dca_face_normals_out = clay._safe_unit_normals_np(dca_face_normals_out)

    # Recompute clean crease_z aligned with edges_out / fa_pairs_out
    if len(fa_pairs_out) > 0:
        fp0 = fa_pairs_out[:, 0]
        fp1 = fa_pairs_out[:, 1]
        l0 = fids_out[fp0]
        l1 = fids_out[fp1]
        same_planar = (l0 >= 0) & (l0 == l1)
        is_rim_e = has_base_facet & ((l0 == 0) ^ (l1 == 0))
        dots_dca = np.clip(np.sum(dca_face_normals_out[fp0] * dca_face_normals_out[fp1], axis=1), -1.0, 1.0)
        dots_geo = np.clip(np.sum(face_normals_f32[fp0] * face_normals_f32[fp1], axis=1), -1.0, 1.0)
        ang_dca = np.degrees(np.arccos(dots_dca))
        ang_geo = np.degrees(np.arccos(dots_geo))
        sharp = (
            is_rim_e
            | ((l0 != l1) & ((ang_dca >= 18.0) | (ang_geo >= float(crease_angle_deg))))
            | ((l0 < 0) & (l1 < 0) & (ang_geo >= 35.0))
        ) & (~same_planar)
        crease_z_out = np.where(sharp, 1.0, 0.0).astype(np.float32)
    else:
        crease_z_out = np.zeros((0,), dtype=np.float32)

    # Measure final planar RMS on simplified mesh
    if np.any(is_planar_out):
        pf = np.flatnonzero(is_planar_out)
        pn = facet_normals_out[fids_out[pf]].astype(np.float64)
        pd = facet_offsets_out[fids_out[pf]].astype(np.float64)
        res = np.sum(pn * face_centroids_out[pf], axis=1) - pd
        wp = face_areas_out[pf]
        final_rms = float(np.sqrt(np.sum(wp * res * res) / max(float(np.sum(wp)), 1e-15)))
    else:
        final_rms = 0.0

    return {
        "mesh": {
            "verts": np.ascontiguousarray(verts_out, dtype=np.float32),
            "faces": np.ascontiguousarray(faces_out, dtype=np.int32),
            "vert_normals": np.ascontiguousarray(vert_normals_f32, dtype=np.float32),
            "face_normals": np.ascontiguousarray(face_normals_f32, dtype=np.float32),
            "dca_face_normals": np.ascontiguousarray(dca_face_normals_out, dtype=np.float32),
            "crease_z": np.ascontiguousarray(crease_z_out, dtype=np.float32),
            "crease_edges": np.ascontiguousarray(edges_out, dtype=np.int32),
            "facet_ids": np.ascontiguousarray(fids_out, dtype=np.int32),
            "facet_normals": np.ascontiguousarray(facet_normals_out, dtype=np.float32),
            "facet_offsets": np.ascontiguousarray(facet_offsets_out, dtype=np.float32),
            "is_planar_face": np.ascontiguousarray(is_planar_out, dtype=bool),
            "z_base": np.float32(z_base if z_base is not None else float(verts_out[:, 2].min())),
        },
        "summary": {
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "target_faces": int(target_faces),
            "max_qem_err_ratio": round(float(max_qem_err_ratio), 6),
            "stop_reason": stop_reason,
            "verts_before": n_v,
            "verts_after": int(len(verts_out)),
            "faces_before": n_f,
            "faces_after": int(len(faces_out)),
            "face_reduction_pct": round(100.0 * (n_f - len(faces_out)) / max(n_f, 1), 2),
            "total_collapses": int(n_collapses),
            "interior_collapses": int(n_interior_collapses),
            "boundary_collapses": int(n_boundary_collapses),
            "twig_collapses": int(n_twig_collapses),
            "surviving_facets": int(n_facets_out),
            "planar_faces_after": int(np.count_nonzero(is_planar_out)),
            "twig_faces_after": int(np.count_nonzero(~is_planar_out)),
            "crease_edges_sharp": int(np.count_nonzero(crease_z_out >= 0.5)),
            "final_planar_rms": round(final_rms, 6),
            **post2e_stats,
            **q_stats_out,
            "topology": topo_out,
        },
    }


# ---------------------------------------------------------------------------
# Gate Evaluation & Full Pipeline Orchestration
# ---------------------------------------------------------------------------

def _summarize_capture_deltas(deltas: dict[str, dict[str, Any]]) -> dict[str, float]:
    ious = [float(v["silhouette_iou"]) for v in deltas.values()]
    gaps = [float(v["canopy_gap_recall"]) for v in deltas.values()]
    bnds = [float(v["boundary_mean_px"]) for v in deltas.values()]
    return {
        "min_silhouette_iou_delta": round(min(ious), 6),
        "mean_silhouette_iou_delta": round(float(np.mean(ious)), 6),
        "min_canopy_gap_recall_delta": round(min(gaps), 6),
        "mean_canopy_gap_recall_delta": round(float(np.mean(gaps)), 6),
        "max_boundary_mean_px_delta": round(max(bnds), 6),
        "mean_boundary_mean_px_delta": round(float(np.mean(bnds)), 6),
    }


def _load_mesh_dict(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def run_pipeline(
    input_mesh: Path,
    splats_npz: Path,
    baseline_mesh: Path,
    train_meta: Path,
    holdout_meta: Path,
    out_dir: Path,
    *,
    device: str = "cuda",
    outer_dca_iters: int = 12,
    n_outer_passes: int = 6,
    min_patch_area_ratio: float = 0.00025,
    vsa_iters: int = 7,
    grow_angle_deg: float = 12.0,
    merge_angle_deg: float = 13.0,
    merge_rms_ratio: float = 0.006,
    max_disp_ratio: float = 0.0065,
    target_faces: int = 28000,
    max_qem_err_ratio: float = 0.0022,
    iou_min_delta: float = -0.0010,
    gap_min_delta: float = -0.0015,
    boundary_max_delta: float = 0.10,
    skip_capture_gate: bool = False,
    preserve_train_contours: bool = False,
) -> dict[str, Any]:
    """Run full Step 2 (Stages 2A -> 2E + 3-Tier Silhouette Gate) and write outputs."""
    t_total = time.perf_counter()
    dev = clay._resolve_device(device)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[s3_v4_02] Loading input mesh: {input_mesh}", flush=True)
    verts_in, faces_in = clay._load_mesh_npz(input_mesh)
    z_base_hint = clay._load_optional_z_base_npz(input_mesh)
    splats = clay._load_splats_npz(splats_npz)

    # --- Stage 2A: Paper 3 DCA ---
    print(f"[s3_v4_02] Stage 2A: Paper 3 DCA (outer={outer_dca_iters}, passes={n_outer_passes}, dev={dev})", flush=True)
    res_2a = run_stage_2a_paper3_dca(
        verts_in=verts_in,
        faces_in=faces_in,
        splats=splats,
        z_base_hint=z_base_hint,
        device=dev,
        outer_dca_iters=outer_dca_iters,
        n_outer_passes=n_outer_passes,
    )
    print(
        f"[s3_v4_02] Stage 2A done in {res_2a['summary']['elapsed_s']:.2f}s | "
        f"smooth_drop={res_2a['summary']['quality']['smooth_noise_drop_pct']:.1f}% | "
        f"z_base={res_2a['z_base']}",
        flush=True,
    )

    # --- Stage 2B: Global Planar Facet Segmentation & Merging ---
    print(
        f"[s3_v4_02] Stage 2B: Global planar segmentation (VSA={vsa_iters}, "
        f"min_area_ratio={min_patch_area_ratio}, merge<{merge_angle_deg}deg, rms<{merge_rms_ratio})",
        flush=True,
    )
    res_2b = run_stage_2b_global_planar_segmentation(
        verts=res_2a["verts_dca"],
        faces=res_2a["faces"],
        dca_normals=res_2a["dca_face_normals"],
        fa_pairs=res_2a["fa_pairs"],
        crease_z=res_2a["crease_z"],
        z_base=res_2a["z_base"],
        grow_angle_deg=grow_angle_deg,
        min_patch_area_ratio=min_patch_area_ratio,
        vsa_iters=vsa_iters,
        merge_angle_deg=merge_angle_deg,
        merge_rms_ratio=merge_rms_ratio,
    )
    print(
        f"[s3_v4_02] Stage 2B done in {res_2b['summary']['elapsed_s']:.2f}s | "
        f"facets={res_2b['summary']['final_facets']} (merged {res_2b['summary']['global_merges']}) | "
        f"planar_area={res_2b['summary']['planar_area_pct']:.1f}%",
        flush=True,
    )

    # --- Stage 2C: Facet Boundary Seam Straightening ---
    print("[s3_v4_02] Stage 2C: Facet boundary seam straightening", flush=True)
    res_2c = run_stage_2c_seam_straightening(
        verts=res_2a["verts_dca"],
        faces=res_2a["faces"],
        dca_normals=res_2a["dca_face_normals"],
        facet_ids=res_2b["facet_ids"],
        facet_normals=res_2b["facet_normals"],
        facet_offsets=res_2b["facet_offsets"],
        has_base_facet=res_2b["has_base_facet"],
        is_base_face=res_2b["is_base_face"],
        is_twig_protected=res_2b["is_twig_protected"],
        z_base=res_2a["z_base"],
    )
    print(
        f"[s3_v4_02] Stage 2C done in {res_2c['summary']['elapsed_s']:.2f}s | "
        f"ears={res_2c['summary']['ears_relabeled']} | flips={res_2c['summary']['boundary_edges_flipped']}",
        flush=True,
    )

    # Load cameras and preload GPU 18-view silhouette masks once
    train_poses: list[dict[str, Any]] = []
    train_sil_views: list[dict[str, Any]] = []
    holdout_poses: list[dict[str, Any]] = []
    baseline_train_scores: dict[str, dict[str, Any]] | None = None
    baseline_holdout_scores: dict[str, dict[str, Any]] | None = None
    baseline_dict: dict[str, np.ndarray] | None = None

    if not skip_capture_gate:
        baseline_dict = _load_mesh_dict(baseline_mesh)
        train_poses = clay._load_camera_frames(train_meta)
        holdout_all = clay._load_camera_frames(holdout_meta)
        holdout_poses = [p for p in holdout_all if p.get("is_holdout") is True]
        if not train_poses:
            raise ValueError(f"No training camera poses found in {train_meta}")
        if not holdout_poses:
            raise ValueError(f"No holdout camera poses found in {holdout_meta}")
        train_sil_views = _preload_train_silhouette_masks_gpu(train_poses, dev)
        print(
            f"[s3_v4_02] Preloaded {len(train_sil_views)} train silhouette masks on {dev}; "
            f"capturing baseline ({len(train_poses)} train + {len(holdout_poses)} holdout views)...",
            flush=True,
        )
        baseline_train_scores, _ = clay_capture(baseline_dict, train_poses, dev, images=False, use_creases=True)
        baseline_holdout_scores, _ = clay_capture(baseline_dict, holdout_poses, dev, images=False, use_creases=True)
    elif train_meta.is_file():
        train_poses = clay._load_camera_frames(train_meta)
        if train_poses:
            train_sil_views = _preload_train_silhouette_masks_gpu(train_poses, dev)
            print(
                f"[s3_v4_02] Preloaded {len(train_sil_views)} train silhouette masks on {dev} (gate skipped)",
                flush=True,
            )

    locked_verts = None
    if preserve_train_contours and train_sil_views:
        locked_verts = _train_contour_vertices(res_2a["verts_dca"], res_2c["faces"], train_sil_views, dev)
        print(f"[s3_v4_02] Training silhouettes lock {int(locked_verts.sum()):,}/{len(locked_verts):,} vertices", flush=True)

    # 3-tier attempt profiles: primary -> moderate -> conservative
    moderate_target = max(int(target_faces), int(round(target_faces * 1.35)))
    conservative_target = max(int(target_faces), int(round(target_faces * 1.85)))
    attempt_specs = [
        {
            "label": "primary",
            "disp_strength": 1.0,
            "max_disp_ratio": float(max_disp_ratio),
            "target_faces": int(target_faces),
            "max_qem_err_ratio": float(max_qem_err_ratio),
        },
        {
            "label": "moderate",
            "disp_strength": 0.70,
            "max_disp_ratio": float(max_disp_ratio) * 0.65,
            "target_faces": int(moderate_target),
            "max_qem_err_ratio": float(max_qem_err_ratio) * 0.55,
        },
        {
            "label": "conservative",
            "disp_strength": 0.45,
            "max_disp_ratio": float(max_disp_ratio) * 0.40,
            "target_faces": int(conservative_target),
            "max_qem_err_ratio": float(max_qem_err_ratio) * 0.30,
        },
    ]

    attempts_log: list[dict[str, Any]] = []
    selected_attempt: dict[str, Any] | None = None
    selected_mesh: dict[str, np.ndarray] | None = None
    best_fallback_rank: tuple[float, float, float] | None = None

    for spec in attempt_specs:
        print(
            f"[s3_v4_02] Running Stage 2D + 2E ({spec['label']}: disp_strength={spec['disp_strength']}, "
            f"target_faces={spec['target_faces']})",
            flush=True,
        )
        res_2d = run_stage_2d_qef_vertex_placement(
            verts_in=res_2a["verts_dca"],
            faces=res_2c["faces"],
            facet_ids=res_2c["facet_ids"],
            facet_normals=res_2c["facet_normals"],
            facet_offsets=res_2c["facet_offsets"],
            has_base_facet=res_2b["has_base_facet"],
            is_base_face=res_2b["is_base_face"],
            z_base=res_2a["z_base"],
            device=dev,
            train_poses=train_sil_views,
            locked_verts=locked_verts,
            max_disp_ratio=spec["max_disp_ratio"],
            disp_strength=spec["disp_strength"],
        )
        print(
            f"[s3_v4_02] Stage 2D ({spec['label']}) done in {res_2d['summary']['elapsed_s']:.2f}s | "
            f"plane_rms_drop={res_2d['summary']['plane_rms_drop_pct']:.1f}% | "
            f"dih<5={res_2d['summary']['planar_dih_lt_5_pct']:.1f}% | "
            f"sil_clamps={res_2d['summary']['silhouette_guard_clamped_events']} | "
            f"flips={res_2d['summary']['face_flips']}",
            flush=True,
        )

        res_2e = run_stage_2e_watertight_planar_qem(
            verts_in=res_2d["verts"],
            faces_in=res_2c["faces"],
            facet_ids_in=res_2c["facet_ids"],
            facet_normals_in=res_2c["facet_normals"],
            facet_offsets_in=res_2c["facet_offsets"],
            dca_normals_in=res_2c["dca_face_normals"],
            has_base_facet=res_2b["has_base_facet"],
            z_base=res_2a["z_base"],
            train_poses=train_sil_views,
            device=dev,
            locked_verts=locked_verts,
            target_faces=spec["target_faces"],
            max_qem_err_ratio=spec["max_qem_err_ratio"],
        )
        print(
            f"[s3_v4_02] Stage 2E ({spec['label']}) done in {res_2e['summary']['elapsed_s']:.2f}s | "
            f"F: {res_2e['summary']['faces_before']} -> {res_2e['summary']['faces_after']} "
            f"({res_2e['summary']['stop_reason']}) | "
            f"bnd={res_2e['summary']['boundary_collapses']} twig={res_2e['summary']['twig_collapses']} | "
            f"q<0.1={res_2e['summary']['tri_q_lt_010_pct']:.2f}% dih>90={res_2e['summary']['dih_gt_90_pct']:.2f}% "
            f"dih<5={res_2e['summary']['planar_dih_lt_5_pct']:.1f}%",
            flush=True,
        )

        cand_mesh = res_2e["mesh"]
        entry: dict[str, Any] = {
            "label": spec["label"],
            "params": spec,
            "stage_2d": res_2d["summary"],
            "stage_2e": res_2e["summary"],
            "train_gate_passed": True,
            "strict_train_gate_passed": None,
            "train_delta_summary": None,
            "train_per_view_delta": None,
        }

        if skip_capture_gate:
            attempts_log.append(entry)
            selected_attempt = entry
            selected_mesh = cand_mesh
            break

        assert baseline_train_scores is not None
        cand_train_scores, _ = clay_capture(cand_mesh, train_poses, dev, images=False, use_creases=True)
        train_ok, train_deltas = compare_captures(
            baseline_train_scores,
            cand_train_scores,
            iou_min_delta=float(iou_min_delta),
            gap_min_delta=float(gap_min_delta),
            boundary_max_delta=float(boundary_max_delta),
        )
        strict_ok, _ = compare_captures(
            baseline_train_scores,
            cand_train_scores,
            iou_min_delta=-0.00035,
            gap_min_delta=-0.00075,
            boundary_max_delta=0.06,
        )
        delta_sum = _summarize_capture_deltas(train_deltas)
        entry.update(
            train_gate_passed=bool(train_ok),
            strict_train_gate_passed=bool(strict_ok),
            train_delta_summary=delta_sum,
            train_per_view_delta=train_deltas,
        )
        attempts_log.append(entry)
        print(
            f"[s3_v4_02] Train gate ({spec['label']}): passed={train_ok} (strict={strict_ok}) | "
            f"min_dIoU={delta_sum['min_silhouette_iou_delta']:+.5f} | "
            f"min_dGap={delta_sum['min_canopy_gap_recall_delta']:+.5f} | "
            f"max_dBnd={delta_sum['max_boundary_mean_px_delta']:+.4f}px",
            flush=True,
        )

        # Track least-degrading candidate in case all tiers fail
        rank = (
            delta_sum["min_silhouette_iou_delta"],
            delta_sum["min_canopy_gap_recall_delta"],
            -delta_sum["max_boundary_mean_px_delta"],
        )
        if train_ok:
            selected_attempt = entry
            selected_mesh = cand_mesh
            break
        if best_fallback_rank is None or rank > best_fallback_rank:
            best_fallback_rank = rank
            selected_attempt = entry
            selected_mesh = cand_mesh

    assert selected_mesh is not None and selected_attempt is not None

    # Release GPU silhouette masks before holdout capture & serialization
    train_sil_views.clear()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Record 2 holdout views on selected mesh
    holdout_report: dict[str, Any] | None = None
    if not skip_capture_gate and baseline_holdout_scores is not None:
        cand_holdout_scores, _ = clay_capture(selected_mesh, holdout_poses, dev, images=False, use_creases=True)
        holdout_ok, holdout_deltas = compare_captures(
            baseline_holdout_scores,
            cand_holdout_scores,
            iou_min_delta=float(iou_min_delta),
            gap_min_delta=float(gap_min_delta),
            boundary_max_delta=float(boundary_max_delta),
        )
        strict_holdout_ok, _ = compare_captures(
            baseline_holdout_scores,
            cand_holdout_scores,
            iou_min_delta=-0.00035,
            gap_min_delta=-0.00075,
            boundary_max_delta=0.06,
        )
        holdout_report = {
            "num_views": len(holdout_poses),
            "holdout_gate_passed": bool(holdout_ok),
            "strict_holdout_gate_passed": bool(strict_holdout_ok),
            "delta_summary": _summarize_capture_deltas(holdout_deltas),
            "baseline_scores": baseline_holdout_scores,
            "candidate_scores": cand_holdout_scores,
            "per_view_delta": holdout_deltas,
        }
        print(
            f"[s3_v4_02] Holdout ({len(holdout_poses)} views): passed={holdout_ok} (strict={strict_holdout_ok}) | "
            f"min_dIoU={holdout_report['delta_summary']['min_silhouette_iou_delta']:+.5f} | "
            f"min_dGap={holdout_report['delta_summary']['min_canopy_gap_recall_delta']:+.5f} | "
            f"max_dBnd={holdout_report['delta_summary']['max_boundary_mean_px_delta']:+.4f}px",
            flush=True,
        )

    # Save exact contract NPZ + summary JSON
    npz_path = out_dir / "v4_02_planar_mesh.npz"
    summary_path = out_dir / "v4_02_planar_summary.json"

    contract_keys = (
        "verts",
        "faces",
        "vert_normals",
        "face_normals",
        "dca_face_normals",
        "crease_z",
        "crease_edges",
        "facet_ids",
        "facet_normals",
        "facet_offsets",
        "is_planar_face",
        "z_base",
    )
    np.savez_compressed(npz_path, **{k: selected_mesh[k] for k in contract_keys})

    summary = _sanitize_json(
        {
            "stage": "Stage 3 v4 Step 2: Global Planar Facet Reconstruction + Watertight Planar-Aware QEM",
            "plane_convention": "n_k . x = d_k (signed distance = n_k . x - d_k; base cap: n=[0,0,-1], d=-z_base)",
            "device": str(dev),
            "inputs": {
                "input_mesh": str(input_mesh),
                "splats_npz": str(splats_npz),
                "baseline_mesh": str(baseline_mesh),
                "train_meta": str(train_meta),
                "holdout_meta": str(holdout_meta),
            },
            "gate_tolerances": {
                "iou_min_delta": float(iou_min_delta),
                "gap_min_delta": float(gap_min_delta),
                "boundary_max_delta": float(boundary_max_delta),
                "strict_iou_min_delta": -0.00035,
                "strict_gap_min_delta": -0.00075,
                "strict_boundary_max_delta": 0.06,
                "skip_capture_gate": bool(skip_capture_gate),
            },
            "selected_attempt": selected_attempt["label"],
            "fallback_triggered": selected_attempt["label"] != "primary",
            "train_gate_passed": bool(selected_attempt["train_gate_passed"]),
            "strict_train_gate_passed": selected_attempt["strict_train_gate_passed"],
            "stage_2a_dca": res_2a["summary"],
            "stage_2b_planar_seg": res_2b["summary"],
            "stage_2c_seam_straightening": res_2c["summary"],
            "attempts": attempts_log,
            "holdout_audit": holdout_report,
            "output_mesh_stats": {
                "verts_V": int(len(selected_mesh["verts"])),
                "faces_F": int(len(selected_mesh["faces"])),
                "edges_E": int(len(selected_mesh["crease_edges"])),
                "facets_K": int(len(selected_mesh["facet_normals"])),
                "planar_faces": int(np.count_nonzero(selected_mesh["is_planar_face"])),
                "twig_faces": int(np.count_nonzero(~selected_mesh["is_planar_face"])),
                "z_base": float(selected_mesh["z_base"]),
                "tri_q_lt_010_pct": selected_attempt["stage_2e"]["tri_q_lt_010_pct"],
                "dih_gt_90_pct": selected_attempt["stage_2e"]["dih_gt_90_pct"],
                "planar_dih_lt_5_pct": selected_attempt["stage_2e"]["planar_dih_lt_5_pct"],
                "topology": selected_attempt["stage_2e"]["topology"],
            },
            "outputs": {
                "planar_mesh_npz": str(npz_path),
                "planar_summary_json": str(summary_path),
            },
            "total_elapsed_s": round(time.perf_counter() - t_total, 3),
        }
    )
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return summary


# ---------------------------------------------------------------------------
# Synthetic End-to-End Self-Test
# ---------------------------------------------------------------------------

def _make_subdivided_box(nx: int = 8, ny: int = 8, nz: int = 8, z0: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight triangulated box [−1,1]x[−1,1]x[z0, z0+2] with outward winding."""
    verts: list[tuple[float, float, float]] = []
    v_map: dict[tuple[int, int, int], int] = {}

    def _vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        if key not in v_map:
            v_map[key] = len(verts)
            verts.append((-1.0 + 2.0 * ix / nx, -1.0 + 2.0 * iy / ny, z0 + 2.0 * iz / nz))
        return v_map[key]

    faces: list[tuple[int, int, int]] = []

    def _add_quad(a: int, b: int, c: int, d: int, flip: bool = False) -> None:
        if not flip:
            faces.append((a, b, c))
            faces.append((a, c, d))
        else:
            faces.append((a, c, b))
            faces.append((a, d, c))

    # Bottom (z=0, normal -Z) and Top (z=nz, normal +Z)
    for ix in range(nx):
        for iy in range(ny):
            _add_quad(_vid(ix, iy, 0), _vid(ix + 1, iy, 0), _vid(ix + 1, iy + 1, 0), _vid(ix, iy + 1, 0), flip=True)
            _add_quad(_vid(ix, iy, nz), _vid(ix + 1, iy, nz), _vid(ix + 1, iy + 1, nz), _vid(ix, iy + 1, nz), flip=False)
    # Front (y=0, normal -Y) and Back (y=ny, normal +Y)
    for ix in range(nx):
        for iz in range(nz):
            _add_quad(_vid(ix, 0, iz), _vid(ix + 1, 0, iz), _vid(ix + 1, 0, iz + 1), _vid(ix, 0, iz + 1), flip=False)
            _add_quad(_vid(ix, ny, iz), _vid(ix + 1, ny, iz), _vid(ix + 1, ny, iz + 1), _vid(ix, ny, iz + 1), flip=True)
    # Left (x=0, normal -X) and Right (x=nx, normal +X)
    for iy in range(ny):
        for iz in range(nz):
            _add_quad(_vid(0, iy, iz), _vid(0, iy + 1, iz), _vid(0, iy + 1, iz + 1), _vid(0, iy, iz + 1), flip=True)
            _add_quad(_vid(nx, iy, iz), _vid(nx, iy + 1, iz), _vid(nx, iy + 1, iz + 1), _vid(nx, iy, iz + 1), flip=False)

    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def _run_self_test(device: str = "cpu") -> int:
    """Verify GPU Silhouette Guard, Stages 2A-2E, quality guards, and NPZ/JSON output contract."""
    t0 = time.perf_counter()
    dev = clay._resolve_device(device)

    # 1. Unit-test GPU 18-View Silhouette Guard on a synthetic pinhole camera + binary mask
    gt_mask = np.zeros((64, 64), dtype=np.float32)
    gt_mask[16:48, 16:48] = 1.0  # eroded foreground is [17:47, 17:47]
    syn_pose = {
        "name": "syn_cam",
        "width": 64,
        "height": 64,
        "fl_x": 32.0,
        "fl_y": 32.0,
        "cx": 32.0,
        "cy": 32.0,
        "R": np.eye(3, dtype=np.float32),
        "t": np.array([0.0, 0.0, 2.0], dtype=np.float32),
        "gt_alpha": gt_mask,
    }
    sil_views = _preload_train_silhouette_masks_gpu([syn_pose], dev)
    # v0[0]: interior at (u=32, v=32) moving slightly inside fg -> should NOT be clamped
    # v0[1]: interior at (u=40, v=32) pushing outward to u=56 (background!) -> must be clamped inside u < 47
    V_syn_t = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=torch.float32, device=dev)
    dV_syn_t = torch.tensor([[0.1, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32, device=dev)
    dV_clamped_t, n_cl = _clamp_displacement_to_train_silhouettes_gpu(
        V_syn_t, dV_syn_t, sil_views, V_fg_ref_t=V_syn_t, n_steps=6
    )
    assert n_cl == 1, f"Expected exactly 1 clamped vertex, got {n_cl}"
    assert torch.allclose(dV_clamped_t[0], dV_syn_t[0], atol=1e-6), "Interior vertex should not be clamped"
    v1_end_u = 32.0 * ((V_syn_t[1, 0] + dV_clamped_t[1, 0]).item() / 2.0) + 32.0
    assert 44.0 <= v1_end_u < 47.0, f"Expected clamped vertex inside eroded mask (<47), got u={v1_end_u:.2f}"
    del sil_views, V_syn_t, dV_syn_t, dV_clamped_t

    # 2. End-to-end Stages 2A-2E on a noisy faceted box
    rng = np.random.default_rng(123)
    z_base = 0.05
    v_gt, f_gt = _make_subdivided_box(nx=8, ny=8, nz=8, z0=z_base)
    v_noisy = v_gt.copy()
    non_base = v_noisy[:, 2] > z_base + 1e-4
    v_noisy[non_base] += rng.normal(0.0, 0.008, size=(int(np.count_nonzero(non_base)), 3)).astype(np.float32)

    fc = v_gt[f_gt].mean(axis=1)
    splat_xyz = np.vstack([v_gt, fc]).astype(np.float32)
    splat_conf = np.ones((len(splat_xyz),), dtype=np.float32)

    with tempfile.TemporaryDirectory(prefix="s3_v4_02_selftest_") as tmp_s:
        tmp = Path(tmp_s)
        in_p = tmp / "v4_01_cleaned_mesh.npz"
        sp_p = tmp / "s3_01_come_splats.npz"
        out_dir = tmp / "out"
        np.savez_compressed(in_p, verts=v_noisy, faces=f_gt, z_base=np.float32(z_base))
        np.savez_compressed(sp_p, xyz=splat_xyz, conf_tilde=splat_conf)

        summary = run_pipeline(
            input_mesh=in_p,
            splats_npz=sp_p,
            baseline_mesh=in_p,
            train_meta=tmp / "unused_train.json",
            holdout_meta=tmp / "unused_holdout.json",
            out_dir=out_dir,
            device=device,
            outer_dca_iters=6,
            n_outer_passes=4,
            target_faces=180,
            skip_capture_gate=True,
        )

        s2d = summary["attempts"][0]["stage_2d"]
        s2e = summary["attempts"][0]["stage_2e"]
        assert s2d["face_flips"] == 0, f"Stage 2D produced flips: {s2d['face_flips']}"
        assert s2d["plane_rms_drop_pct"] >= 85.0, f"Stage 2D RMS drop too low: {s2d['plane_rms_drop_pct']}%"
        assert s2d["planar_dih_lt_5_pct"] >= 60.0, f"Stage 2D dih<5 too low: {s2d['planar_dih_lt_5_pct']}%"

        npz_p = Path(summary["outputs"]["planar_mesh_npz"])
        js_p = Path(summary["outputs"]["planar_summary_json"])
        assert npz_p.is_file() and js_p.is_file()
        with np.load(npz_p, allow_pickle=False) as d:
            expected = {
                "verts", "faces", "vert_normals", "face_normals", "dca_face_normals",
                "crease_z", "crease_edges", "facet_ids", "facet_normals", "facet_offsets",
                "is_planar_face", "z_base",
            }
            assert set(d.files) == expected, f"Unexpected keys: {set(d.files)}"
            verts_o = d["verts"]
            faces_o = d["faces"]
            assert len(faces_o) < len(f_gt), f"Expected decimation: {len(faces_o)} vs {len(f_gt)}"
            _, _, _, topo = clay._extract_edge_topology(faces_o, len(verts_o))
            assert topo["open_edges"] == 0 and topo["non_manifold_edges"] == 0, f"Bad topo: {topo}"
            assert np.allclose(d["facet_normals"][0], [0.0, 0.0, -1.0], atol=1e-5)
            assert abs(float(d["facet_offsets"][0]) - (-z_base)) < 1e-4
            assert d["is_planar_face"].dtype == np.bool_
            assert d["facet_ids"].dtype == np.int32
            assert np.all(np.isfinite(verts_o))
            assert np.allclose(np.linalg.norm(d["dca_face_normals"], axis=1), 1.0, atol=1e-4)

        print(
            f"[s3_v4_02 Self-Test PASS] {time.perf_counter() - t0:.2f}s | "
            f"2D rms_drop={s2d['plane_rms_drop_pct']:.1f}% dih<5={s2d['planar_dih_lt_5_pct']:.1f}% flips={s2d['face_flips']} | "
            f"2E F: {len(f_gt)} -> {len(faces_o)} q<0.1={s2e['tri_q_lt_010_pct']:.2f}% dih>90={s2e['dih_gt_90_pct']:.2f}% | "
            f"facets={summary['output_mesh_stats']['facets_K']} open={topo['open_edges']} nm={topo['non_manifold_edges']}",
            flush=True,
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 3 v4 Step 2: Global Planar Facet Reconstruction + Watertight Planar-Aware QEM."
    )
    parser.add_argument("--input-mesh", type=Path, default=SCRIPT_DIR / "v4_01_cleaned_mesh.npz")
    parser.add_argument("--splats-npz", type=Path, default=PARENT_STAGE_DIR / "s3_01_come_splats.npz")
    parser.add_argument("--baseline-mesh", type=Path, default=PARENT_STAGE_DIR / "s3_03_clay_dca_mesh.npz")
    parser.add_argument(
        "--train-meta",
        type=Path,
        default=BASE_SCENE_DIR / "refine_closeups" / "clean_colmap_scene" / "cameras_meta.json",
    )
    parser.add_argument(
        "--holdout-meta",
        type=Path,
        default=BASE_SCENE_DIR / "refine_closeups" / "closeups" / "cameras_meta.json",
    )
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--outer-dca-iters", type=int, default=12)
    parser.add_argument("--n-outer-passes", type=int, default=6)
    parser.add_argument("--min-patch-area-ratio", type=float, default=0.00025)
    parser.add_argument("--vsa-iters", type=int, default=7)
    parser.add_argument("--grow-angle-deg", type=float, default=12.0)
    parser.add_argument("--merge-angle-deg", type=float, default=13.0)
    parser.add_argument("--merge-rms-ratio", type=float, default=0.006)
    parser.add_argument("--max-disp-ratio", type=float, default=0.0065)
    parser.add_argument("--target-faces", type=int, default=28000)
    parser.add_argument("--max-qem-err-ratio", type=float, default=0.0022)
    parser.add_argument("--iou-min-delta", type=float, default=-0.0010)
    parser.add_argument("--gap-min-delta", type=float, default=-0.0015)
    parser.add_argument("--boundary-max-delta", type=float, default=0.10)
    parser.add_argument("--skip-capture-gate", action="store_true")
    parser.add_argument("--preserve-train-contours", action="store_true", help="Lock vertices near train silhouettes and canopy gaps through QEF and QEM.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return _run_self_test(device=args.device)

    summary = run_pipeline(
        input_mesh=args.input_mesh,
        splats_npz=args.splats_npz,
        baseline_mesh=args.baseline_mesh,
        train_meta=args.train_meta,
        holdout_meta=args.holdout_meta,
        out_dir=args.out_dir,
        device=args.device,
        outer_dca_iters=args.outer_dca_iters,
        n_outer_passes=args.n_outer_passes,
        min_patch_area_ratio=args.min_patch_area_ratio,
        vsa_iters=args.vsa_iters,
        grow_angle_deg=args.grow_angle_deg,
        merge_angle_deg=args.merge_angle_deg,
        merge_rms_ratio=args.merge_rms_ratio,
        max_disp_ratio=args.max_disp_ratio,
        target_faces=args.target_faces,
        max_qem_err_ratio=args.max_qem_err_ratio,
        iou_min_delta=args.iou_min_delta,
        gap_min_delta=args.gap_min_delta,
        boundary_max_delta=args.boundary_max_delta,
        skip_capture_gate=args.skip_capture_gate,
        preserve_train_contours=args.preserve_train_contours,
    )
    print(
        json.dumps(
            {
                "selected_attempt": summary["selected_attempt"],
                "train_gate_passed": summary["train_gate_passed"],
                "output_mesh_stats": summary["output_mesh_stats"],
                "outputs": summary["outputs"],
                "total_elapsed_s": summary["total_elapsed_s"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
