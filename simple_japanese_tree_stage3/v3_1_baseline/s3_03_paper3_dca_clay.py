#!/usr/bin/env python3
"""
Stage 3.2: Paper 3 Full-3D Mesh Normal-Crease DCA (Edge-Length Normalized per
Paper 3 Section 8 for Thin-Branch/Twig Protection) + Quantitative Clay Geometry
Audit (A/B/C: Old TSDF Baseline vs Raw MT vs Proposed MT+DCA).

Default Inputs (under simple_japanese_tree_stage12):
  - stage3_come_mt_dca/s3_02_mt_raw_mesh.npz
  - stage3_come_mt_dca/s3_02_tsdf_baseline_mesh.npz
  - stage3_come_mt_dca/s3_01_come_splats.npz
  - refine_closeups/clean_colmap_scene/cameras_meta.json   (12 whole + 6 train closeups)
  - refine_closeups/closeups/cameras_meta.json             (2 holdout closeups: close_03, close_07)

Outputs (in stage3_come_mt_dca/):
  - s3_03_clay_dca_mesh.npz
  - s3_03_clay_dca.glb          (Y-up, y_min=0 Clay GLB via trimesh)
  - s3_03_clay_audit.json
  - s3_03_clay_ab_poster.png    (4 rows x 4 cols: GT RGBA | Old TSDF | Raw MT | MT+DCA)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

try:
    import pyfqmr
except ImportError:  # pragma: no cover
    pyfqmr = None


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_DIR = SCRIPT_DIR.parent
DEFAULT_OUT_DIR = SCRIPT_DIR

# Z-up -> Y-up right-handed rotation (det = +1, maps +Z -> +Y, +Y -> -Z)
R_ZUP_TO_YUP = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float32,
)


# ---------------------------------------------------------------------------
# Device, IO, and Topology Helpers
# ---------------------------------------------------------------------------

def _resolve_device(device: str | torch.device) -> torch.device:
    req = torch.device(device)
    if req.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return req


def _safe_unit_normals_np(vectors: np.ndarray) -> np.ndarray:
    v = np.nan_to_num(np.asarray(vectors, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    fallback = np.zeros_like(v)
    fallback[:, 2] = 1.0
    return np.where(norms > 1e-10, v / np.maximum(norms, 1e-10), fallback).astype(np.float32)


def _compute_face_normals_np(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(faces) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    v0 = verts[faces[:, 0]]
    cr = np.cross(verts[faces[:, 1]] - v0, verts[faces[:, 2]] - v0).astype(np.float32)
    dbl_area = np.linalg.norm(cr, axis=1).astype(np.float32)
    nrm = _safe_unit_normals_np(cr)
    return nrm, dbl_area


def _compute_vertex_normals_np(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    n_v = int(len(verts))
    if n_v == 0 or len(faces) == 0:
        return np.zeros((n_v, 3), dtype=np.float32)
    v0 = verts[faces[:, 0]]
    fn_area = np.cross(verts[faces[:, 1]] - v0, verts[faces[:, 2]] - v0).astype(np.float32)
    v_nrm = np.zeros((n_v, 3), dtype=np.float32)
    np.add.at(v_nrm, faces[:, 0], fn_area)
    np.add.at(v_nrm, faces[:, 1], fn_area)
    np.add.at(v_nrm, faces[:, 2], fn_area)
    return _safe_unit_normals_np(v_nrm)


def _load_mesh_npz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Mesh NPZ not found: {path}")
    with np.load(path, allow_pickle=False) as d:
        keys = set(d.files)
        v_key = next((k for k in ("verts", "vertices", "v", "verts_after") if k in keys), None)
        f_key = next((k for k in ("faces", "tris", "f", "faces_after") if k in keys), None)
        if v_key is None or f_key is None:
            raise KeyError(f"Mesh NPZ '{path}' missing verts/faces keys (found: {sorted(keys)})")
        verts = np.ascontiguousarray(d[v_key], dtype=np.float32)
        faces = np.ascontiguousarray(d[f_key], dtype=np.int32)
    return verts, faces


def _load_optional_z_base_npz(path: Path) -> float | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as d:
        if "z_base" not in d.files:
            return None
        val = np.asarray(d["z_base"]).reshape(-1)
        if val.size == 0 or not np.isfinite(float(val[0])):
            return None
        return float(val[0])


def _load_splats_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Splats NPZ not found: {path}")
    with np.load(path, allow_pickle=False) as d:
        keys = set(d.files)
        xyz_key = next((k for k in ("xyz", "means", "positions", "points") if k in keys), None)
        if xyz_key is None:
            raise KeyError(f"Splats NPZ '{path}' missing xyz/means key (found: {sorted(keys)})")
        xyz = np.ascontiguousarray(d[xyz_key], dtype=np.float32)

        conf_key = next(
            (k for k in ("conf_tilde", "conf", "confidence", "opac", "opacity") if k in keys),
            None,
        )
        if conf_key is not None:
            conf = np.ascontiguousarray(d[conf_key], dtype=np.float32).reshape(-1)
        else:
            conf = np.ones((len(xyz),), dtype=np.float32)

        sc_key = next((k for k in ("scales", "scale") if k in keys), None)
        scales = np.ascontiguousarray(d[sc_key], dtype=np.float32) if sc_key is not None else None
    out: dict[str, np.ndarray] = {"xyz": xyz, "conf_tilde": conf}
    if scales is not None:
        out["scales"] = scales
    return out


def _sanitize_input_mesh(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Validate finite mesh geometry and remove degenerate triangles on open/non-manifold
    inputs while NEVER deleting faces from a watertight manifold mesh (0 open_edges,
    0 non_manifold_edges).
    """
    verts_f = np.ascontiguousarray(verts, dtype=np.float32)
    faces_i = np.ascontiguousarray(faces, dtype=np.int32)
    if len(verts_f) == 0 or len(faces_i) == 0:
        raise ValueError("Input mesh is empty.")
    if not np.all(np.isfinite(verts_f)):
        raise ValueError("Input mesh contains NaN/Inf vertices.")
    if np.any(faces_i < 0) or np.any(faces_i >= len(verts_f)):
        raise ValueError("Input mesh contains out-of-range face indices.")

    distinct = (
        (faces_i[:, 0] != faces_i[:, 1])
        & (faces_i[:, 1] != faces_i[:, 2])
        & (faces_i[:, 2] != faces_i[:, 0])
    )
    _, _, _, raw_topo = _extract_edge_topology(faces_i, len(verts_f))
    is_watertight_manifold = (
        raw_topo["open_edges"] == 0 and raw_topo["non_manifold_edges"] == 0
    )
    if is_watertight_manifold and np.all(distinct):
        # Preserve every face of a watertight manifold mesh so open_edges stays 0.
        used_v = np.unique(faces_i.reshape(-1))
        if len(used_v) == len(verts_f):
            return verts_f, faces_i, 0
        remap = np.full(len(verts_f), -1, dtype=np.int32)
        remap[used_v] = np.arange(len(used_v), dtype=np.int32)
        return (
            np.ascontiguousarray(verts_f[used_v], dtype=np.float32),
            np.ascontiguousarray(remap[faces_i], dtype=np.int32),
            0,
        )

    _, dbl_area = _compute_face_normals_np(verts_f, faces_i)
    valid = distinct & np.isfinite(dbl_area) & (dbl_area > 1e-11)
    dropped = int(len(faces_i) - np.count_nonzero(valid))
    if dropped == 0:
        return verts_f, faces_i, 0

    faces_clean = faces_i[valid]
    if len(faces_clean) == 0:
        raise ValueError("All triangles in input mesh are degenerate.")
    used_v = np.unique(faces_clean.reshape(-1))
    if len(used_v) == len(verts_f):
        return verts_f, np.ascontiguousarray(faces_clean, dtype=np.int32), dropped

    remap = np.full(len(verts_f), -1, dtype=np.int32)
    remap[used_v] = np.arange(len(used_v), dtype=np.int32)
    return (
        np.ascontiguousarray(verts_f[used_v], dtype=np.float32),
        np.ascontiguousarray(remap[faces_clean], dtype=np.int32),
        dropped,
    )


def _extract_edge_topology(
    faces: np.ndarray, n_verts: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """
    Extract manifold interior edges (count == 2), boundary vertex mask, and
    exact edge counts (open_edges, interior_edges, non_manifold_edges).
    """
    n_f = int(len(faces))
    if n_f == 0:
        return (
            np.zeros((0, 2), dtype=np.int32),
            np.zeros((0, 2), dtype=np.int32),
            np.zeros((n_verts,), dtype=bool),
            {"open_edges": 0, "interior_edges": 0, "non_manifold_edges": 0},
        )
    all_e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    u = np.minimum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    v = np.maximum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    keys = u * int(max(n_verts, 1)) + v
    f_idx = np.tile(np.arange(n_f, dtype=np.int32), 3)

    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    us = u[order].astype(np.int32)
    vs = v[order].astype(np.int32)
    fs = f_idx[order]

    uniq_mask = np.r_[True, ks[1:] != ks[:-1]]
    starts = np.flatnonzero(uniq_mask)
    counts = np.diff(np.r_[starts, len(ks)])

    b_mask = counts == 1
    int_mask = counts == 2
    nm_mask = counts > 2

    boundary_verts = np.zeros(n_verts, dtype=bool)
    if np.any(b_mask):
        bs = starts[b_mask]
        boundary_verts[us[bs]] = True
        boundary_verts[vs[bs]] = True

    int_starts = starts[int_mask]
    edges = np.column_stack([us[int_starts], vs[int_starts]]).astype(np.int32)
    fa_pairs = np.column_stack([fs[int_starts], fs[int_starts + 1]]).astype(np.int32)
    topo = {
        "open_edges": int(np.count_nonzero(b_mask)),
        "interior_edges": int(len(edges)),
        "non_manifold_edges": int(np.count_nonzero(nm_mask)),
    }
    return edges, fa_pairs, boundary_verts, topo


def _compute_face_components(faces: np.ndarray, n_verts: int) -> tuple[int, np.ndarray]:
    n_f = int(len(faces))
    if n_f == 0:
        return 0, np.zeros((0,), dtype=np.int32)
    all_e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    u = np.minimum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    v = np.maximum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    keys = u * int(max(n_verts, 1)) + v
    f_idx = np.tile(np.arange(n_f, dtype=np.int32), 3)
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    fs = f_idx[order]
    same = ks[:-1] == ks[1:]
    if not np.any(same):
        return n_f, np.arange(n_f, dtype=np.int32)
    fa = fs[:-1][same]
    fb = fs[1:][same]
    row = np.concatenate([fa, fb])
    col = np.concatenate([fb, fa])
    adj = csr_matrix((np.ones(len(row), dtype=np.int8), (row, col)), shape=(n_f, n_f))
    n_comp, comp_ids = connected_components(adj, directed=False)
    return int(n_comp), comp_ids.astype(np.int32)


def _load_camera_frames(meta_path: Path) -> list[dict[str, Any]]:
    """Parse cameras_meta.json into calibrated COLMAP-convention pose dicts."""
    if not meta_path.is_file():
        raise FileNotFoundError(f"Camera metadata JSON not found: {meta_path}")
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    root = meta_path.parent
    out: list[dict[str, Any]] = []
    for f in raw.get("frames", []):
        R = np.asarray(f["w2c_colmap_R"], dtype=np.float32)
        t = np.asarray(f["w2c_colmap_t"], dtype=np.float32)
        C = (-R.T @ t).astype(np.float32)
        out.append(
            {
                "name": Path(f["file_path"]).name,
                "file_path": str(f["file_path"]),
                "image_path": root / f["file_path"],
                "width": int(f["width"]),
                "height": int(f["height"]),
                "fl_x": float(f["fl_x"]),
                "fl_y": float(f["fl_y"]),
                "cx": float(f["cx"]),
                "cy": float(f["cy"]),
                "R": R,
                "t": t,
                "C": C,
                "is_holdout": f.get("is_holdout", None),
                "view_index": int(f.get("view_index", len(out))),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Part 1: Paper 3 Adaptive Confidence, Collinear Graph & Edge-Length Norm DCA
# ---------------------------------------------------------------------------

def _compute_adaptive_confidence_from_splats(
    verts: np.ndarray,
    faces: np.ndarray,
    splat_xyz: np.ndarray,
    splat_conf: np.ndarray,
    splat_scales: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """
    Compute spatially-adaptive vertex/face confidence from COMe splats using
    both `conf_tilde` and local splat density (k-NN inverse radius / density).
    """
    finite_m = np.all(np.isfinite(splat_xyz), axis=1) & np.isfinite(splat_conf)
    if splat_scales is not None and len(splat_scales) == len(splat_xyz):
        finite_m = finite_m & np.all(np.isfinite(splat_scales), axis=1)
    s_xyz = np.ascontiguousarray(splat_xyz[finite_m], dtype=np.float32)
    s_conf = np.clip(np.ascontiguousarray(splat_conf[finite_m], dtype=np.float32), 1e-4, 1e4)
    if len(s_xyz) == 0:
        raise ValueError("No finite splats found in splats_npz.")

    k_nn = min(8, len(s_xyz))
    tree = cKDTree(s_xyz)
    dists, nn_idx = tree.query(verts, k=k_nn, workers=-1)
    if k_nn == 1:
        dists = dists[:, None]
        nn_idx = nn_idx[:, None]

    # Distance-weighted local conf_tilde
    inv_d = 1.0 / np.maximum(dists.astype(np.float32), 1e-5)
    inv_d_sum = np.maximum(inv_d.sum(axis=1), 1e-6)
    c_vert = (inv_d * s_conf[nn_idx]).sum(axis=1) / inv_d_sum
    c_med = max(float(np.median(c_vert)), 1e-6)
    conf_factor = np.clip((c_vert / c_med) ** 0.65, 0.45, 2.20)

    # Local splat density proxy via mean k-NN distance (smaller dist -> higher density)
    r_dens = np.maximum(dists.mean(axis=1).astype(np.float32), 1e-6)
    r_med = max(float(np.median(r_dens)), 1e-6)
    dens_factor = np.clip((r_med / r_dens) ** 0.75, 0.45, 2.40)

    if splat_scales is not None and len(splat_scales) == len(splat_xyz):
        s_sc = np.maximum(splat_scales[finite_m].mean(axis=1), 1e-6).astype(np.float32)
        sc_vert = s_sc[nn_idx].mean(axis=1)
        sc_med = max(float(np.median(sc_vert)), 1e-6)
        sc_factor = np.clip((sc_med / np.maximum(sc_vert, 1e-6)) ** 0.35, 0.60, 1.80)
        w_vert = np.clip(conf_factor * np.sqrt(dens_factor * sc_factor), 0.35, 3.20).astype(np.float32)
    else:
        w_vert = np.clip(conf_factor * dens_factor, 0.35, 3.20).astype(np.float32)

    w_face = w_vert[faces].mean(axis=1).astype(np.float32)
    stats = {
        "splat_count_finite": int(len(s_xyz)),
        "conf_tilde_median": round(c_med, 5),
        "knn_dist_median": round(r_med, 5),
        "w_vert_min": round(float(w_vert.min()), 4),
        "w_vert_max": round(float(w_vert.max()), 4),
        "w_face_mean": round(float(w_face.mean()), 4),
    }
    return w_vert, w_face, stats


def build_collinear_edge_graph(
    verts: np.ndarray,
    fa_edges: np.ndarray,
    cos_thresh: float = 0.80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Paper 3 Sec. 4.4 collinear edge-continuation neighborhood N_col:
    Links incident edges at a shared vertex when -(d_a . d_b) >= cos_thresh.
    """
    M = int(len(fa_edges))
    if M == 0:
        return (
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, 2), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
        )

    v0 = fa_edges[:, 0]
    v1 = fa_edges[:, 1]
    vec = verts[v1] - verts[v0]
    lengths = np.maximum(np.linalg.norm(vec, axis=1), 1e-8).astype(np.float32)
    tangents = (vec / lengths[:, None]).astype(np.float32)

    inc_v = np.concatenate([v0, v1])
    inc_e = np.concatenate([np.arange(M, dtype=np.int64), np.arange(M, dtype=np.int64)])
    inc_sign = np.concatenate([np.ones(M, dtype=np.float32), -np.ones(M, dtype=np.float32)])
    inc_dir = tangents[inc_e] * inc_sign[:, None]

    order = np.argsort(inc_v, kind="mergesort")
    inc_v = inc_v[order]
    inc_e = inc_e[order]
    inc_dir = inc_dir[order]

    _, idx_start, counts = np.unique(inc_v, return_index=True, return_counts=True)
    valid_groups = np.flatnonzero(counts >= 2)

    pair_e1: list[np.ndarray] = []
    pair_e2: list[np.ndarray] = []
    pair_w: list[np.ndarray] = []

    for k in np.unique(counts[valid_groups]):
        gk = valid_groups[counts[valid_groups] == k]
        if len(gk) == 0:
            continue
        k_i = int(k)
        if k_i <= 32:
            starts = idx_start[gk]
            offsets = np.arange(k_i, dtype=np.int64)[None, :]
            grp_idx = starts[:, None] + offsets
            grp_e = inc_e[grp_idx]
            grp_d = inc_dir[grp_idx]

            iu, ju = np.triu_indices(k_i, k=1)
            dots = -np.sum(grp_d[:, iu, :] * grp_d[:, ju, :], axis=-1)
            best_col = np.argmax(dots, axis=1)
            best_align = dots[np.arange(len(gk)), best_col]
            keep = best_align >= cos_thresh
            if np.any(keep):
                sel_rows = np.flatnonzero(keep)
                sel_cols = best_col[keep]
                pair_e1.append(grp_e[sel_rows, iu[sel_cols]])
                pair_e2.append(grp_e[sel_rows, ju[sel_cols]])
                pair_w.append((best_align[keep] ** 2).astype(np.float32))
        else:
            for g in gk:
                s0 = int(idx_start[g])
                ge = inc_e[s0 : s0 + k_i]
                gd = inc_dir[s0 : s0 + k_i]
                dots_m = -(gd @ gd.T)
                np.fill_diagonal(dots_m, -2.0)
                flat_best = int(np.argmax(dots_m))
                ia, ib = divmod(flat_best, k_i)
                best_align = float(dots_m[ia, ib])
                if best_align >= cos_thresh and ia != ib:
                    pair_e1.append(np.array([ge[ia]], dtype=np.int64))
                    pair_e2.append(np.array([ge[ib]], dtype=np.int64))
                    pair_w.append(np.array([best_align * best_align], dtype=np.float32))

    if pair_e1:
        e1_arr = np.concatenate(pair_e1).astype(np.int64)
        e2_arr = np.concatenate(pair_e2).astype(np.int64)
        w_arr = np.concatenate(pair_w).astype(np.float32)
        col_pairs = np.column_stack([e1_arr, e2_arr])
    else:
        col_pairs = np.zeros((0, 2), dtype=np.int64)
        w_arr = np.zeros((0,), dtype=np.float32)

    return lengths, col_pairs, w_arr


def _compute_edge_length_normalized_weights(
    edge_len_norm: torch.Tensor,
    face_areas_norm: torch.Tensor,
    f_plus: torch.Tensor,
    f_minus: torch.Tensor,
    col_e1: torch.Tensor,
    col_e2: torch.Tensor,
    col_w: torch.Tensor,
    s_e_base: float = 0.42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """
    Paper 3 Section 8 edge-length normalization for multi-scale thin-branch/twig protection:
      - Normalizes edge smoothness weight w_e by edge length so w_e / l_e is scale-invariant
        across coarse trunk faces and fine twig faces (prevents large neighbors from
        over-smoothing thin branches).
      - Scales per-edge angular scale s_e(l_e) = s_e_base * clip(l_e^0.5, 0.62, 1.40),
        tightening angular tolerance on short high-curvature twig edges so thin branches
        preserve creases/curvature instead of flattening or pinching.
      - Scales collinear TV weights by geometric-mean edge length sqrt(l_{e1} * l_{e2}).
    """
    if edge_len_norm.numel() == 0:
        empty = torch.zeros((0,), dtype=torch.float32, device=edge_len_norm.device)
        return empty, empty, empty, {"s_e_min": s_e_base, "s_e_max": s_e_base, "w_e_mean": 0.0}

    l_clamped = edge_len_norm.clamp(min=0.15, max=4.0)
    # Edge-length normalized dual-area density: A_bar / l_e^2 is O(1) for isotropic tris;
    # multiply by l_e so w_e scales linearly with l_e just like the crease cost beta * l_e.
    mean_a = 0.5 * (face_areas_norm[f_plus] + face_areas_norm[f_minus])
    area_density = (mean_a / (l_clamped * l_clamped).clamp(min=0.05)).clamp(min=0.35, max=2.50)
    w_edge_sec8 = (l_clamped * area_density).to(torch.float32)

    # Per-edge scale s_e normalized by edge length (shorter twig edges -> smaller s_e)
    s_e_vec = (float(s_e_base) * torch.sqrt(l_clamped).clamp(min=0.62, max=1.40)).to(torch.float32)

    if col_e1.numel() > 0:
        col_len_scale = torch.sqrt(l_clamped[col_e1] * l_clamped[col_e2]).clamp(min=0.25, max=2.50)
        col_w_sec8 = (col_w * col_len_scale).to(torch.float32)
    else:
        col_w_sec8 = col_w.clone()

    stats = {
        "s_e_base": round(float(s_e_base), 4),
        "s_e_min": round(float(s_e_vec.min().item()), 4),
        "s_e_median": round(float(s_e_vec.median().item()), 4),
        "s_e_max": round(float(s_e_vec.max().item()), 4),
        "w_edge_mean": round(float(w_edge_sec8.mean().item()), 4),
    }
    return w_edge_sec8, s_e_vec, col_w_sec8, stats


@torch.no_grad()
def compute_multi_ring_guided_normals(
    face_normals: torch.Tensor,
    face_areas: torch.Tensor,
    f_plus: torch.Tensor,
    f_minus: torch.Tensor,
    n_passes: int = 2,
    sigma_cos: float = 0.13,
) -> torch.Tensor:
    """Compute multi-ring bilateral guided reference normals on GPU."""
    n_cur = face_normals.clone()
    if f_plus.numel() == 0:
        return n_cur
    inv_sig = 1.0 / max(float(sigma_cos), 1e-6)
    for _ in range(int(n_passes)):
        dot = (n_cur[f_plus] * n_cur[f_minus]).sum(dim=-1).clamp(-1.0, 1.0)
        w_ang = torch.exp(-(((1.0 - dot) * inv_sig) ** 2))
        acc = face_normals * face_areas[:, None] * 0.40
        w_p = (w_ang * face_areas[f_minus])[:, None]
        w_m = (w_ang * face_areas[f_plus])[:, None]
        acc.index_add_(0, f_plus, w_p * n_cur[f_minus])
        acc.index_add_(0, f_minus, w_m * n_cur[f_plus])
        n_cur = acc / torch.norm(acc, dim=-1, keepdim=True).clamp(min=1e-8)
    return n_cur


@torch.no_grad()
def solve_paper3_dca_normals_and_creases_gpu(
    N0_raw: torch.Tensor,
    N0_guided: torch.Tensor,
    face_areas: torch.Tensor,
    w_fid_face: torch.Tensor,
    f_plus: torch.Tensor,
    f_minus: torch.Tensor,
    edge_len: torch.Tensor,
    w_edge: torch.Tensor,
    s_e: torch.Tensor | float,
    col_e1: torch.Tensor,
    col_e2: torch.Tensor,
    col_w: torch.Tensor,
    lam: float = 4.60,
    beta: float = 3.90,
    eta: float = 0.40,
    gamma: float = 0.30,
    huber_delta: float = 0.22,
    outer_dca_iters: int = 12,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """
    Exact GPU solver for Paper 3 Full-3D Normal-Crease DCA E(N, z) = G(N, z) - H(N, z):
      G(N, z) = D_Huber(N; N0_guided, W) + lam * sum w_e (1 - z_e) ||N_f+ - N_f-||^2 / s_e^2
              + beta * sum l_e z_e + eta * sum a_{ee'} sqrt((z_e - z_{e'})^2 + eps^2)
              + gamma * sum z_e
      H(N, z) = gamma * sum z_e^2

    Supports per-edge length-normalized scale s_e (Paper 3 Sec. 8).
    Explicitly verifies float64 relative max|E - (G - H)| / max(|E|, |G|, |H|, 1) < 1e-12 and monotonic E^{k+1} <= E^k.
    """
    F_cnt = int(N0_guided.shape[0])
    M = int(f_plus.shape[0])
    tv_eps = 1e-4

    if isinstance(s_e, torch.Tensor):
        s_e_t = s_e.to(device=N0_guided.device, dtype=torch.float32).clamp(min=1e-4)
        inv_s2_32 = 1.0 / (s_e_t * s_e_t)
        inv_s2_64 = 1.0 / (s_e_t.to(torch.float64) * s_e_t.to(torch.float64))
    else:
        inv_s2_val = 1.0 / (max(float(s_e), 1e-4) ** 2)
        inv_s2_32 = torch.full((M,), inv_s2_val, dtype=torch.float32, device=N0_guided.device)
        inv_s2_64 = torch.full((M,), inv_s2_val, dtype=torch.float64, device=N0_guided.device)

    fa64 = face_areas.to(torch.float64)
    wf64 = w_fid_face.to(torch.float64)
    n0g64 = N0_guided.to(torch.float64)
    we64 = w_edge.to(torch.float64)
    el64 = edge_len.to(torch.float64)
    cw64 = col_w.to(torch.float64)

    def eval_egh_f64(N_t: torch.Tensor, z_t: torch.Tensor) -> tuple[float, float, float]:
        diff0 = N_t.to(torch.float64) - n0g64
        r = torch.norm(diff0, dim=-1)
        huber = torch.where(
            r <= huber_delta,
            0.5 * r * r,
            huber_delta * (r - 0.5 * huber_delta),
        )
        e_data = torch.sum(fa64 * wf64 * huber)

        if M > 0:
            n64 = N_t.to(torch.float64)
            dn = n64[f_plus] - n64[f_minus]
            q_e = torch.sum(dn * dn, dim=-1) * inv_s2_64
            z64 = z_t.to(torch.float64)
            e_smooth = lam * torch.sum(we64 * (1.0 - z64) * q_e)
            e_cost = beta * torch.sum(el64 * z64)
            if col_e1.numel() > 0:
                dz = z64[col_e1] - z64[col_e2]
                e_tv = eta * torch.sum(cw64 * torch.sqrt(dz * dz + tv_eps * tv_eps))
            else:
                e_tv = torch.zeros((), dtype=torch.float64, device=N_t.device)
            e_bin = gamma * torch.sum(z64 * (1.0 - z64))
            g_lin = gamma * torch.sum(z64)
            h_quad = gamma * torch.sum(z64 * z64)
        else:
            zero = torch.zeros((), dtype=torch.float64, device=N_t.device)
            e_smooth = e_cost = e_tv = e_bin = g_lin = h_quad = zero

        e_common = e_data + e_smooth + e_cost + e_tv
        E_val = float((e_common + e_bin).item())
        G_val = float((e_common + g_lin).item())
        H_val = float(h_quad.item())
        return E_val, G_val, H_val

    N = N0_raw.clone()
    N = N / torch.norm(N, dim=-1, keepdim=True).clamp(min=1e-8)
    if M > 0:
        dn0 = N0_guided[f_plus] - N0_guided[f_minus]
        q0 = (dn0 * dn0).sum(dim=-1) * inv_s2_32
        ratio0 = (lam * w_edge * q0) / (beta * edge_len).clamp(min=1e-8)
        z = torch.sigmoid(4.0 * (ratio0 - 1.0)).clamp(0.0, 1.0)
    else:
        z = torch.zeros((0,), dtype=torch.float32, device=N.device)

    E0, G0, H0 = eval_egh_f64(N, z)
    energy_history = [E0]
    g_history = [G0]
    h_history = [H0]
    max_dc_abs_err = 0.0
    max_dc_rel_err = 0.0

    def _update_dc_err(E_val: float, G_val: float, H_val: float) -> None:
        nonlocal max_dc_abs_err, max_dc_rel_err
        abs_err = abs(E_val - (G_val - H_val))
        rel_err = abs_err / max(abs(E_val), abs(G_val), abs(H_val), 1.0)
        if abs_err > max_dc_abs_err:
            max_dc_abs_err = abs_err
        if rel_err > max_dc_rel_err:
            max_dc_rel_err = rel_err

    _update_dc_err(E0, G0, H0)

    if M > 0 and col_e1.numel() > 0:
        unw_deg = torch.zeros(M, dtype=torch.float32, device=N.device)
        ones_col = torch.ones_like(col_w)
        unw_deg.index_add_(0, col_e1, ones_col)
        unw_deg.index_add_(0, col_e2, ones_col)
        norm_K = math.sqrt(2.0 * max(float(unw_deg.max().item()), 1.0))
        tau_pd = 0.45 / norm_K
        sig_pd = 0.45 / norm_K
        p_bound = eta * col_w
        mu_z = 0.02 * beta * float(edge_len.mean().item())
    else:
        tau_pd = sig_pd = mu_z = 0.0
        p_bound = torch.zeros((0,), dtype=torch.float32, device=N.device)

    for _ in range(int(outer_dca_iters)):
        N_prev = N.clone()
        z_prev = z.clone()
        E_prev = energy_history[-1]

        # --- Substep 1: Convex Normal Subproblem via GPU IRLS + Jacobi-PCG ---
        if M > 0:
            c_edge = lam * w_edge * (1.0 - z) * inv_s2_32
            edge_deg_f = torch.zeros(F_cnt, dtype=torch.float32, device=N.device)
            edge_deg_f.index_add_(0, f_plus, c_edge)
            edge_deg_f.index_add_(0, f_minus, c_edge)
        else:
            c_edge = torch.zeros((0,), dtype=torch.float32, device=N.device)
            edge_deg_f = torch.zeros(F_cnt, dtype=torch.float32, device=N.device)

        N_cand = N_prev.clone()
        for _irls in range(2):
            diff_n = N_cand - N0_guided
            r_n = torch.norm(diff_n, dim=-1).clamp(min=1e-8)
            w_huber = torch.where(r_n <= huber_delta, torch.ones_like(r_n), huber_delta / r_n)
            diag_data = (face_areas * w_fid_face * w_huber).clamp(min=1e-6)
            inv_m = 1.0 / (diag_data + 2.0 * edge_deg_f).clamp(min=1e-8)

            def mv_N(X: torch.Tensor) -> torch.Tensor:
                y = diag_data[:, None] * X
                if M > 0:
                    df_e = X[f_plus] - X[f_minus]
                    flux = (2.0 * c_edge)[:, None] * df_e
                    y.index_add_(0, f_plus, flux)
                    y.index_add_(0, f_minus, -flux)
                return y

            b_N = diag_data[:, None] * N0_guided
            r_cg = b_N - mv_N(N_cand)
            z_cg = inv_m[:, None] * r_cg
            p_cg = z_cg.clone()
            rz = float((r_cg * z_cg).sum().item())
            for _cg in range(28):
                if rz < 1e-14:
                    break
                Ap = mv_N(p_cg)
                pAp = float((p_cg * Ap).sum().item())
                if pAp <= 1e-16:
                    break
                alp = rz / pAp
                N_cand = N_cand + alp * p_cg
                r_cg = r_cg - alp * Ap
                z_cg = inv_m[:, None] * r_cg
                rz_new = float((r_cg * z_cg).sum().item())
                p_cg = z_cg + (rz_new / max(rz, 1e-20)) * p_cg
                rz = rz_new

            N_cand = N_cand / torch.norm(N_cand, dim=-1, keepdim=True).clamp(min=1e-8)

        E_n, G_n, H_n = eval_egh_f64(N_cand, z_prev)
        _update_dc_err(E_n, G_n, H_n)
        if E_n <= E_prev:
            N_mid, E_mid, G_mid, H_mid = N_cand, E_n, G_n, H_n
        else:
            N_mid, E_mid, G_mid, H_mid = N_prev, E_prev, g_history[-1], h_history[-1]
            for alpha in (0.5, 0.25, 0.1, 0.02):
                N_try = N_prev + alpha * (N_cand - N_prev)
                N_try = N_try / torch.norm(N_try, dim=-1, keepdim=True).clamp(min=1e-8)
                E_try, G_try, H_try = eval_egh_f64(N_try, z_prev)
                _update_dc_err(E_try, G_try, H_try)
                if E_try <= E_prev:
                    N_mid, E_mid, G_mid, H_mid = N_try, E_try, G_try, H_try
                    break

        # --- Substep 2: DCA Linearization of -H(z) + Chambolle-Pock TV on [0, 1]^M ---
        if M > 0:
            dn_cur = N_mid[f_plus] - N_mid[f_minus]
            q_cur = (dn_cur * dn_cur).sum(dim=-1) * inv_s2_32
            lin_coeff = beta * edge_len - lam * w_edge * q_cur + gamma * (1.0 - 2.0 * z_prev)

            if col_e1.numel() == 0 or eta <= 0.0:
                z_cand = torch.where(lin_coeff < 0.0, torch.ones_like(z), torch.zeros_like(z))
            else:
                z_pd = z_prev.clone()
                z_bar = z_prev.clone()
                p_dual = torch.zeros(col_e1.shape[0], dtype=torch.float32, device=N.device)
                for _pd in range(32):
                    p_dual = torch.clamp(
                        p_dual + sig_pd * (z_bar[col_e1] - z_bar[col_e2]),
                        -p_bound,
                        p_bound,
                    )
                    kt_p = torch.zeros(M, dtype=torch.float32, device=N.device)
                    kt_p.index_add_(0, col_e1, p_dual)
                    kt_p.index_add_(0, col_e2, -p_dual)
                    z_next = (
                        (z_pd - tau_pd * (kt_p + lin_coeff) + tau_pd * mu_z * z_prev)
                        / (1.0 + tau_pd * mu_z)
                    ).clamp(0.0, 1.0)
                    z_bar = 2.0 * z_next - z_pd
                    z_pd = z_next
                z_cand = z_pd

            E_z, G_z, H_z = eval_egh_f64(N_mid, z_cand)
            _update_dc_err(E_z, G_z, H_z)
            if E_z <= E_mid:
                N, z = N_mid, z_cand
                E_cur, G_cur, H_cur = E_z, G_z, H_z
            else:
                N = N_mid
                z, E_cur, G_cur, H_cur = z_prev, E_mid, G_mid, H_mid
                for alpha in (0.5, 0.25, 0.1, 0.02):
                    z_try = (z_prev + alpha * (z_cand - z_prev)).clamp(0.0, 1.0)
                    E_try, G_try, H_try = eval_egh_f64(N_mid, z_try)
                    _update_dc_err(E_try, G_try, H_try)
                    if E_try <= E_mid:
                        z, E_cur, G_cur, H_cur = z_try, E_try, G_try, H_try
                        break
        else:
            N = N_mid
            E_cur, G_cur, H_cur = E_mid, G_mid, H_mid

        energy_history.append(E_cur)
        g_history.append(G_cur)
        h_history.append(H_cur)

    N = N / torch.norm(N, dim=-1, keepdim=True).clamp(min=1e-8)
    monotonic_ok = all(
        energy_history[i + 1] <= energy_history[i] + 1e-9 * max(abs(energy_history[i]), 1.0)
        for i in range(len(energy_history) - 1)
    )
    if max_dc_rel_err >= 1e-12:
        raise AssertionError(
            f"Paper 3 DC identity violated: max rel |E - (G - H)| = {max_dc_rel_err:.3e} >= 1e-12 "
            f"(max abs = {max_dc_abs_err:.3e})"
        )
    if not monotonic_ok:
        raise AssertionError("Paper 3 DCA energy failed monotonic descent E^{k+1} <= E^k.")

    diag = {
        "outer_iters": len(energy_history) - 1,
        "energy_history": energy_history,
        "g_history": g_history,
        "h_history": h_history,
        "dc_identity_error": float(max_dc_rel_err),
        "max_dc_abs_err": float(max_dc_abs_err),
        "max_dc_rel_err": float(max_dc_rel_err),
        "dc_monotonic_verified": bool(monotonic_ok),
    }
    return N, z, diag


# ---------------------------------------------------------------------------
# Part 1 (Step 3): Twig-Safe Vertex Integration, Edge-Locked Taubin, QEM, Winding
# ---------------------------------------------------------------------------

def _compute_thin_curvature_fidelity_boost(
    n_verts: int,
    edges: np.ndarray,
    fa_pairs: np.ndarray,
    edge_len_np: np.ndarray,
    face_normals_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Boost vertex data fidelity on thin/high-curvature regions (twigs/small branches)
    and compute local incident edge length per vertex for safe displacement clamping.
    """
    if len(edges) == 0:
        return np.ones((n_verts,), dtype=np.float32), np.ones((n_verts,), dtype=np.float32)

    med_len = max(float(np.median(edge_len_np)), 1e-8)
    dots = np.clip(
        np.sum(face_normals_raw[fa_pairs[:, 0]] * face_normals_raw[fa_pairs[:, 1]], axis=1),
        -1.0,
        1.0,
    )
    dih_deg = np.degrees(np.arccos(dots)).astype(np.float32)

    v_ang_sum = np.zeros(n_verts, dtype=np.float32)
    v_len_sum = np.zeros(n_verts, dtype=np.float32)
    v_cnt = np.zeros(n_verts, dtype=np.float32)

    eu = edges[:, 0]
    ev = edges[:, 1]
    np.add.at(v_ang_sum, eu, dih_deg)
    np.add.at(v_ang_sum, ev, dih_deg)
    np.add.at(v_len_sum, eu, edge_len_np)
    np.add.at(v_len_sum, ev, edge_len_np)
    np.add.at(v_cnt, eu, 1.0)
    np.add.at(v_cnt, ev, 1.0)

    v_cnt_safe = np.maximum(v_cnt, 1.0)
    v_mean_ang = v_ang_sum / v_cnt_safe
    v_mean_len = np.where(v_cnt > 0.5, v_len_sum / v_cnt_safe, med_len).astype(np.float32)

    curv_term = np.clip((v_mean_ang - 16.0) / 36.0, 0.0, 1.0)
    thin_term = np.clip((med_len / np.maximum(v_mean_len, 1e-6)) - 1.0, 0.0, 1.5)
    boost = np.clip(1.0 + 1.60 * curv_term + 0.90 * thin_term, 1.0, 3.60).astype(np.float32)
    return boost, v_mean_len


@torch.no_grad()
def _compute_face_normals_and_areas_gpu(
    V: torch.Tensor, faces: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute unit face normals (safe fallback [0, 0, 1]) and triangle areas on GPU."""
    if faces.numel() == 0:
        return (
            torch.zeros((0, 3), dtype=torch.float32, device=V.device),
            torch.zeros((0,), dtype=torch.float32, device=V.device),
        )
    v0 = V[faces[:, 0]]
    cr = torch.cross(V[faces[:, 1]] - v0, V[faces[:, 2]] - v0, dim=-1)
    dbl_area = torch.norm(cr, dim=-1)
    valid = torch.isfinite(dbl_area) & (dbl_area > 1e-10)
    fallback = torch.zeros_like(cr)
    fallback[:, 2] = 1.0
    normals = torch.where(
        valid[:, None],
        cr / dbl_area.clamp(min=1e-10)[:, None],
        fallback,
    )
    return normals, 0.5 * dbl_area


@torch.no_grad()
def _compute_vertex_min_edge_len_gpu(V: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Compute per-vertex minimum incident triangle edge length on GPU."""
    n_verts = int(V.shape[0])
    if faces.numel() == 0 or n_verts == 0:
        return torch.zeros((n_verts,), dtype=torch.float32, device=V.device)
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    eu = torch.cat([i0, i1, i2], dim=0)
    ev = torch.cat([i1, i2, i0], dim=0)
    elen = torch.norm(V[eu] - V[ev], dim=-1)
    v_min = torch.full((n_verts,), float("inf"), dtype=torch.float32, device=V.device)
    v_min.scatter_reduce_(0, eu, elen, reduce="amin", include_self=True)
    v_min.scatter_reduce_(0, ev, elen, reduce="amin", include_self=True)
    return torch.where(torch.isfinite(v_min), v_min, torch.zeros_like(v_min))


@torch.no_grad()
def _eval_dihedral_metrics_gpu(
    face_normals: torch.Tensor,
    f_plus: torch.Tensor,
    f_minus: torch.Tensor,
    smooth_mask: torch.Tensor,
    sharp_mask: torch.Tensor,
) -> tuple[float, float]:
    """Evaluate (smooth_rms_deg, sharp_mean_deg) matching _compute_dca_quality_stats."""
    if f_plus.numel() == 0:
        return 0.0, 0.0
    dots = (face_normals[f_plus] * face_normals[f_minus]).sum(dim=-1).clamp(-1.0, 1.0)
    ang_deg = torch.rad2deg(torch.acos(dots))
    smooth_rms = (
        float(torch.sqrt(torch.mean(ang_deg[smooth_mask] ** 2)).item())
        if torch.any(smooth_mask)
        else 0.0
    )
    sharp_mean = (
        float(torch.mean(ang_deg[sharp_mask]).item())
        if torch.any(sharp_mask)
        else 0.0
    )
    return smooth_rms, sharp_mean


@torch.no_grad()
def _apply_foldover_safe_displacement_gpu(
    V_base: torch.Tensor,
    dV_init: torch.Tensor,
    faces: torch.Tensor,
    n_old: torch.Tensor,
    area_old: torch.Tensor,
    min_dot: float = 0.45,
    min_area_ratio: float = 0.15,
    damp_factor: float = 0.25,
    max_rounds: int = 6,
    n_ref: torch.Tensor | None = None,
    area_ref: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    Foldover-safe backtracking guard: iteratively damp vertices incident to any
    flipped/severely-rotated face (dot(n_new, n_old) < min_dot) or area-collapsed
    face (area_new < min_area_ratio * area_old) by damp_factor (up to max_rounds),
    then zero out any stubborn incident vertices so ZERO faces flip.
    """
    n_verts = int(V_base.shape[0])
    if faces.numel() == 0:
        return V_base + dV_init, dV_init, 0

    dV = torch.nan_to_num(dV_init, nan=0.0, posinf=0.0, neginf=0.0)
    check_old = area_old > 5e-12
    has_ref = n_ref is not None and area_ref is not None
    check_ref = (area_ref > 5e-12) if has_ref else None

    def _find_bad_faces(V_try: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_new, area_new = _compute_face_normals_and_areas_gpu(V_try, faces)
        dots = (n_new * n_old).sum(dim=-1)
        bad = (~torch.isfinite(dots)) | (~torch.isfinite(area_new))
        bad = bad | (check_old & ((dots < min_dot) | (area_new < min_area_ratio * area_old)))
        flipped = check_old & ((~torch.isfinite(dots)) | (dots < 0.0))
        if has_ref and n_ref is not None and area_ref is not None and check_ref is not None:
            dots_ref = (n_new * n_ref).sum(dim=-1)
            bad = bad | (
                check_ref
                & (
                    (~torch.isfinite(dots_ref))
                    | (dots_ref < min_dot)
                    | (area_new < min_area_ratio * area_ref)
                )
            )
            flipped = flipped | (check_ref & ((~torch.isfinite(dots_ref)) | (dots_ref < 0.0)))
        return bad, flipped

    for _ in range(int(max_rounds)):
        V_try = V_base + dV
        bad_f, _ = _find_bad_faces(V_try)
        if not torch.any(bad_f):
            return V_try, dV, 0
        bad_v_mask = torch.zeros(n_verts, dtype=torch.bool, device=V_base.device)
        bad_v_mask[faces[bad_f].reshape(-1)] = True
        dV = torch.where(bad_v_mask[:, None], dV * float(damp_factor), dV)

    # Zero out any remaining stubborn vertices so zero faces can flip
    for _ in range(8):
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
    n_flips = int(flipped_f.sum().item())
    if n_flips > 0:
        return V_base.clone(), torch.zeros_like(dV), 0
    return V_try, dV, 0


@torch.no_grad()
def optimize_vertices_from_dca_normals_gpu(
    V0: torch.Tensor,
    faces: torch.Tensor,
    N_star: torch.Tensor,
    face_areas: torch.Tensor,
    w_vert_data: torch.Tensor,
    v_local_edge_len: torch.Tensor,
    mu_data: float = 0.65,
    mu_data_flat: float = 0.12,
    thin_boost: torch.Tensor | None = None,
    tau_tang: float = 0.12,
    cg_iters: int = 65,
    max_edge_frac: float = 0.30,
    max_cum_edge_frac: float = 0.50,
    n_outer_passes: int = 4,
    f_plus: torch.Tensor | None = None,
    f_minus: torch.Tensor | None = None,
    z_star: torch.Tensor | None = None,
    diag_out: dict[str, Any] | None = None,
) -> torch.Tensor:
    """
    Multi-pass GPU Jacobi-PCG vertex integration pulling faces toward Paper 3 DCA
    target normals N_star:
      - Splits data fidelity between smooth interior vertices (mu_data_flat=0.12)
        and thin/high-curvature twigs (scaled up to mu_data=0.65 via thin_boost)
        so flat facets converge to N_star while thin twigs preserve silhouette IoU.
      - Uses v_local_edge_len (mean incident edge length, not sliver-freezing min)
        with per-pass cap (0.30 * v_local_edge_len) and cumulative cap from V0
        (0.50 * v_local_edge_len), guarded by foldover-safe backtracking
        (min_dot=0.40, min_area_ratio=0.12, 0 face flips).
      - Runs n_outer_passes sequential proximal passes, accepting each pass only if
        smooth dihedral roughness strictly decreases, sharp creases are preserved
        (sharp_cand >= sharp_before - 4.0), and n_flips == 0.
    """
    n_verts = int(V0.shape[0])
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    e_u = torch.cat([i0, i1, i2], dim=0)
    e_v = torch.cat([i1, i2, i0], dim=0)
    n_rep = torch.cat([N_star, N_star, N_star], dim=0)
    w_rep = torch.cat([face_areas, face_areas, face_areas], dim=0)

    v_mass = torch.zeros(n_verts, dtype=torch.float32, device=V0.device)
    v_mass.index_add_(0, e_u, w_rep / 3.0)
    med_mass = max(float(v_mass.median().item()) * 0.05, 1e-6)
    v_mass = v_mass.clamp(min=med_mass)

    boost_ref = thin_boost if thin_boost is not None else w_vert_data
    t_twig = ((boost_ref - 1.25) / 1.0).clamp(0.0, 1.0)
    mu_eff = float(mu_data_flat) + (float(mu_data) - float(mu_data_flat)) * t_twig
    d_anchor = mu_eff * v_mass * w_vert_data
    # Mild global anchor toward V0 on flat regions (0.25x) so multi-pass proximal
    # relaxation aligns facets with N_star without global drift; full V0 anchor on twigs.
    alpha_v0 = 0.25 + 0.75 * t_twig
    d_anchor_v0 = alpha_v0 * d_anchor

    diag = d_anchor[:, None].expand(n_verts, 3).clone()
    n2 = n_rep * n_rep
    diag.index_add_(0, e_u, w_rep[:, None] * (n2 + tau_tang))
    diag.index_add_(0, e_v, w_rep[:, None] * (n2 + tau_tang))
    inv_diag = 1.0 / diag.clamp(min=1e-10)

    def matvec_A(X: torch.Tensor) -> torch.Tensor:
        out = d_anchor[:, None] * X
        diff = X[e_u] - X[e_v]
        n_dot = (diff * n_rep).sum(dim=-1, keepdim=True)
        proj_norm = n_dot * n_rep
        proj_tang = diff - proj_norm
        term = w_rep[:, None] * (proj_norm + tau_tang * proj_tang)
        out.index_add_(0, e_u, term)
        out.index_add_(0, e_v, -term)
        return out

    max_d_pass = (float(max_edge_frac) * v_local_edge_len).clamp(min=0.0)[:, None]
    max_d_cum = (float(max_cum_edge_frac) * v_local_edge_len).clamp(min=0.0)[:, None]

    def _solve_pcg_step(V_cur: torch.Tensor) -> torch.Tensor:
        diff_cur = V_cur[e_u] - V_cur[e_v]
        proj_cur = (diff_cur * n_rep).sum(dim=-1, keepdim=True) * n_rep
        b = -d_anchor_v0[:, None] * (V_cur - V0)
        b.index_add_(0, e_u, -w_rep[:, None] * proj_cur)
        b.index_add_(0, e_v, w_rep[:, None] * proj_cur)

        dV_sol = torch.zeros_like(V_cur)
        r = b - matvec_A(dV_sol)
        z_pcg = inv_diag * r
        p = z_pcg.clone()
        rz_old = float((r * z_pcg).sum().item())

        for _ in range(int(cg_iters)):
            if rz_old < 1e-16:
                break
            Ap = matvec_A(p)
            pAp = float((p * Ap).sum().item())
            if pAp <= 1e-18:
                break
            alpha = rz_old / pAp
            dV_sol = dV_sol + alpha * p
            r = r - alpha * Ap
            z_pcg = inv_diag * r
            rz_new = float((r * z_pcg).sum().item())
            p = z_pcg + (rz_new / max(rz_old, 1e-20)) * p
            rz_old = rz_new

        # Per-pass displacement cap using v_local_edge_len (no sliver-freezing min clamp)
        dn = dV_sol.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        dV_sol = dV_sol * torch.minimum(torch.ones_like(dn), max_d_pass / dn)

        # Cumulative displacement cap from V0 (0.5 * v_local_edge_len)
        dv_cum = (V_cur + dV_sol) - V0
        dn_cum = dv_cum.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        dv_cum = dv_cum * torch.minimum(torch.ones_like(dn_cum), max_d_cum / dn_cum)
        return (V0 + dv_cum) - V_cur

    n_orig, area_orig = _compute_face_normals_and_areas_gpu(V0, faces)
    has_edges = (
        f_plus is not None
        and f_minus is not None
        and z_star is not None
        and f_plus.numel() > 0
    )
    n_passes = max(int(n_outer_passes), 1)

    if not has_edges:
        V_cur = V0.clone()
        n_cur, area_cur = n_orig, area_orig
        for _ in range(n_passes):
            dV = _solve_pcg_step(V_cur)
            V_safe, _, n_flips = _apply_foldover_safe_displacement_gpu(
                V_base=V_cur,
                dV_init=dV,
                faces=faces,
                n_old=n_cur,
                area_old=area_cur,
                min_dot=0.40,
                min_area_ratio=0.12,
                damp_factor=0.25,
                max_rounds=6,
                n_ref=n_orig,
                area_ref=area_orig,
            )
            if n_flips > 0:
                break
            V_cur = V_safe
            n_cur, area_cur = _compute_face_normals_and_areas_gpu(V_cur, faces)
        return V_cur

    assert f_plus is not None and f_minus is not None and z_star is not None
    smooth_m = z_star < 0.25
    sharp_m = z_star >= 0.50
    smooth_before, sharp_before = _eval_dihedral_metrics_gpu(
        n_orig, f_plus, f_minus, smooth_m, sharp_m
    )

    V_cur = V0.clone()
    n_cur, area_cur = n_orig, area_orig
    smooth_cur, sharp_cur = smooth_before, sharp_before
    smooth_pass_history: list[float] = [round(smooth_before, 3)]
    pass_step_scales: list[float] = []

    for _ in range(n_passes):
        dV = _solve_pcg_step(V_cur)

        best_V: torch.Tensor | None = None
        best_n: torch.Tensor | None = None
        best_area: torch.Tensor | None = None
        best_smooth = smooth_cur
        best_sharp = sharp_cur
        best_scale = 0.0

        for step_scale in (1.0, 0.7, 0.45, 0.25):
            V_cand, _, n_flips = _apply_foldover_safe_displacement_gpu(
                V_base=V_cur,
                dV_init=float(step_scale) * dV,
                faces=faces,
                n_old=n_cur,
                area_old=area_cur,
                min_dot=0.40,
                min_area_ratio=0.12,
                damp_factor=0.25,
                max_rounds=6,
                n_ref=n_orig,
                area_ref=area_orig,
            )
            if n_flips > 0:
                continue
            n_cand, area_cand = _compute_face_normals_and_areas_gpu(V_cand, faces)
            smooth_cand, sharp_cand = _eval_dihedral_metrics_gpu(
                n_cand, f_plus, f_minus, smooth_m, sharp_m
            )
            sharp_ok = (sharp_before <= 0.0) or (sharp_cand >= sharp_before - 4.0)
            if sharp_ok and smooth_cand < best_smooth:
                best_V = V_cand
                best_n = n_cand
                best_area = area_cand
                best_smooth = smooth_cand
                best_sharp = sharp_cand
                best_scale = float(step_scale)

        if best_V is not None and best_n is not None and best_area is not None:
            V_cur = best_V
            n_cur = best_n
            area_cur = best_area
            smooth_cur = best_smooth
            sharp_cur = best_sharp
            smooth_pass_history.append(round(smooth_cur, 3))
            pass_step_scales.append(round(best_scale, 3))
        else:
            break

    if diag_out is not None:
        diag_out["n_outer_passes"] = n_passes
        diag_out["passes_accepted"] = len(pass_step_scales)
        diag_out["chosen_step_scale"] = pass_step_scales[-1] if pass_step_scales else 0.0
        diag_out["pass_step_scales"] = pass_step_scales
        diag_out["smooth_pass_history_deg"] = smooth_pass_history
        diag_out["smooth_before_deg"] = round(smooth_before, 3)
        diag_out["smooth_after_deg"] = round(smooth_cur, 3)
        diag_out["sharp_before_deg"] = round(sharp_before, 3)
        diag_out["sharp_after_deg"] = round(sharp_cur, 3)
        diag_out["mu_data_flat"] = round(float(mu_data_flat), 4)
        diag_out["mu_data_twig"] = round(float(mu_data), 4)
        diag_out["max_edge_frac"] = round(float(max_edge_frac), 4)
        diag_out["max_cum_edge_frac"] = round(float(max_cum_edge_frac), 4)
    return V_cur


@torch.no_grad()
def apply_gentle_edge_locked_taubin_gpu(
    V_in: torch.Tensor,
    fa_edges_t: torch.Tensor,
    z_star_t: torch.Tensor,
    w_vert_data: torch.Tensor,
    v_local_edge_len: torch.Tensor,
    boundary_verts_t: torch.Tensor | None = None,
    crease_lock_thresh: float = 0.50,
    n_iters: int = 2,
    lam_tb: float = 0.22,
    mu_tb: float = -0.228,
    faces_t: torch.Tensor | None = None,
    f_plus_t: torch.Tensor | None = None,
    f_minus_t: torch.Tensor | None = None,
    V_ref_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """
    Gentle edge-locked Taubin passes strictly locking crease vertices incident to
    z_e >= 0.50, enforcing foldover-safe per-vertex damping (zero face flips), and
    verifying smooth-edge dihedral roughness strictly decreases on each pass.
    """
    n_verts = int(V_in.shape[0])
    if fa_edges_t.numel() == 0 or int(n_iters) <= 0:
        return V_in.clone(), 0.0

    eu = fa_edges_t[:, 0]
    ev = fa_edges_t[:, 1]

    v_max_z = torch.zeros(n_verts, dtype=torch.float32, device=V_in.device)
    v_max_z.scatter_reduce_(0, eu, z_star_t, reduce="amax", include_self=True)
    v_max_z.scatter_reduce_(0, ev, z_star_t, reduce="amax", include_self=True)
    is_locked_v = v_max_z >= float(crease_lock_thresh)

    w_smooth = torch.where(
        z_star_t < float(crease_lock_thresh),
        (1.0 - z_star_t) ** 2,
        torch.zeros_like(z_star_t),
    )
    deg_smooth = torch.zeros(n_verts, dtype=torch.float32, device=V_in.device)
    deg_smooth.index_add_(0, eu, w_smooth)
    deg_smooth.index_add_(0, ev, w_smooth)

    mob = torch.clamp(1.05 / torch.sqrt(w_vert_data.clamp(min=0.35)), 0.30, 0.90)[:, None]
    if boundary_verts_t is not None and torch.any(boundary_verts_t):
        mob = torch.where(boundary_verts_t[:, None], 0.10 * mob, mob)

    has_faces = faces_t is not None and faces_t.numel() > 0
    if has_faces:
        assert faces_t is not None
        v_safe_len = torch.minimum(v_local_edge_len, _compute_vertex_min_edge_len_gpu(V_in, faces_t))
    else:
        v_safe_len = v_local_edge_len
    max_disp = (0.22 * v_safe_len).clamp(min=0.0)[:, None]

    has_rough_eval = (
        has_faces
        and f_plus_t is not None
        and f_minus_t is not None
        and f_plus_t.numel() > 0
    )
    if has_faces:
        assert faces_t is not None
        V_guard_ref = V_ref_t if V_ref_t is not None else V_in
        n_in, area_in = _compute_face_normals_and_areas_gpu(V_guard_ref, faces_t)
    else:
        n_in = area_in = None
    smooth_m = z_star_t < 0.25
    sharp_m = z_star_t >= 0.50

    V = V_in.clone()
    for _ in range(int(n_iters)):
        V_prev = V.clone()
        V_prop = V_prev.clone()
        for step_gain in (lam_tb, mu_tb):
            diff = V_prop[ev] - V_prop[eu]
            lap_s = torch.zeros_like(V_prop)
            lap_s.index_add_(0, eu, w_smooth[:, None] * diff)
            lap_s.index_add_(0, ev, -w_smooth[:, None] * diff)
            lap_s = torch.where(
                deg_smooth[:, None] > 1e-8,
                lap_s / deg_smooth.clamp(min=1e-8)[:, None],
                torch.zeros_like(lap_s),
            )
            delta = step_gain * mob * lap_s
            V_prop = V_prop + torch.where(is_locked_v[:, None], torch.zeros_like(delta), delta)

        dv_cum = V_prop - V_in
        dn = dv_cum.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        V_prop = V_in + dv_cum * torch.minimum(torch.ones_like(dn), max_disp / dn)
        dV_pass = V_prop - V_prev

        if not has_faces:
            V = V_prop
            continue

        assert faces_t is not None
        n_prev, area_prev = _compute_face_normals_and_areas_gpu(V_prev, faces_t)
        if not has_rough_eval:
            V, _, _ = _apply_foldover_safe_displacement_gpu(
                V_base=V_prev,
                dV_init=dV_pass,
                faces=faces_t,
                n_old=n_prev,
                area_old=area_prev,
                min_dot=0.45,
                min_area_ratio=0.15,
                damp_factor=0.25,
                max_rounds=6,
                n_ref=n_in,
                area_ref=area_in,
            )
            continue

        assert f_plus_t is not None and f_minus_t is not None
        smooth_prev, sharp_prev = _eval_dihedral_metrics_gpu(
            n_prev, f_plus_t, f_minus_t, smooth_m, sharp_m
        )
        best_V: torch.Tensor | None = None
        best_smooth = smooth_prev
        for scale in (1.0, 0.5, 0.25):
            V_try, _, n_flips = _apply_foldover_safe_displacement_gpu(
                V_base=V_prev,
                dV_init=float(scale) * dV_pass,
                faces=faces_t,
                n_old=n_prev,
                area_old=area_prev,
                min_dot=0.45,
                min_area_ratio=0.15,
                damp_factor=0.25,
                max_rounds=6,
                n_ref=n_in,
                area_ref=area_in,
            )
            if n_flips > 0:
                continue
            n_try, _ = _compute_face_normals_and_areas_gpu(V_try, faces_t)
            smooth_try, sharp_try = _eval_dihedral_metrics_gpu(
                n_try, f_plus_t, f_minus_t, smooth_m, sharp_m
            )
            sharp_ok = (sharp_prev <= 0.0) or (sharp_try >= sharp_prev - 2.0)
            if sharp_ok and smooth_try < best_smooth:
                best_V = V_try
                best_smooth = smooth_try

        if best_V is not None:
            V = best_V
        else:
            # Skip pass if roughness worsens across all damping scales
            V = V_prev
            break

    max_disp_world = float((V - V_in).norm(dim=-1).max().item())
    return V, max_disp_world


@torch.no_grad()
def _snap_flat_trunk_base_cap_gpu(
    V_in: torch.Tensor,
    faces: torch.Tensor,
    fa_pairs_np: np.ndarray,
    z_star_t: torch.Tensor,
    z_base_hint: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """
    Snap bottom trunk base cap vertices cleanly onto horizontal plane z = z_base
    (guarded by foldover-safe check so 0 faces flip) and mark rim edges between
    bottom-cap faces and side trunk faces with crease_z = 1.0.
    """
    n_verts = int(V_in.shape[0])
    n_faces = int(faces.shape[0])
    empty_info: dict[str, Any] = {
        "base_cap_source": "none",
        "base_cap_z": None,
        "base_cap_snapped_verts": 0,
        "base_cap_max_z_err": 0.0,
        "base_cap_rim_crease_edges": 0,
    }
    if n_verts == 0 or n_faces == 0:
        return V_in, z_star_t, empty_info

    verts_np = V_in.detach().cpu().numpy().astype(np.float32)
    faces_np = faces.detach().cpu().numpy().astype(np.int32)
    z_vals = verts_np[:, 2]
    z_min = float(z_vals.min())
    z_max = float(z_vals.max())
    z_span = max(z_max - z_min, 1e-6)

    fn_np, dbl_area_np = _compute_face_normals_np(verts_np, faces_np)
    fc_z = verts_np[faces_np, 2].mean(axis=1)

    z_base: float | None = None
    source = "none"
    if z_base_hint is not None and math.isfinite(float(z_base_hint)):
        z_base = float(z_base_hint)
        source = "npz"
    else:
        cand_f = (fn_np[:, 2] < -0.55) & (fc_z <= z_min + 0.025 * z_span) & (dbl_area_np > 1e-11)
        if int(np.count_nonzero(cand_f)) >= 4:
            cand_z = fc_z[cand_f]
            if float(np.std(cand_z)) <= 0.012 * z_span:
                cand_w = dbl_area_np[cand_f]
                z_base = float(np.sum(cand_z * cand_w) / max(float(np.sum(cand_w)), 1e-12))
                source = "auto"

    if z_base is None:
        return V_in, z_star_t, empty_info

    # Identify bottom-cap vertices:
    # (A) vertices belonging exclusively to downward-facing faces (n_z < -0.50) within 0.02 * z_span of z_base
    # (B) vertices with z <= z_base + 0.008 * z_span whose incident faces average n_z < -0.40
    down_cap_f = (fn_np[:, 2] < -0.50) & (np.abs(fc_z - z_base) <= 0.02 * z_span)
    v_f_cnt = np.zeros(n_verts, dtype=np.int32)
    v_down_cnt = np.zeros(n_verts, dtype=np.int32)
    v_nz_sum = np.zeros(n_verts, dtype=np.float64)
    for k in range(3):
        vk = faces_np[:, k]
        np.add.at(v_f_cnt, vk, 1)
        np.add.at(v_down_cnt, vk, down_cap_f.astype(np.int32))
        np.add.at(v_nz_sum, vk, fn_np[:, 2].astype(np.float64))

    v_mean_nz = v_nz_sum / np.maximum(v_f_cnt, 1)
    cond_a = (v_f_cnt > 0) & (v_down_cnt == v_f_cnt)
    cond_b = (z_vals <= z_base + 0.008 * z_span) & (v_f_cnt > 0) & (v_mean_nz < -0.40)
    snap_mask = cond_a | cond_b

    if not np.any(snap_mask):
        return V_in, z_star_t, {
            "base_cap_source": source,
            "base_cap_z": round(float(z_base), 6),
            "base_cap_snapped_verts": 0,
            "base_cap_max_z_err": 0.0,
            "base_cap_rim_crease_edges": 0,
        }

    dV_snap_np = np.zeros_like(verts_np, dtype=np.float32)
    dV_snap_np[snap_mask, 2] = (z_base - verts_np[snap_mask, 2]).astype(np.float32)
    dV_snap_t = torch.from_numpy(dV_snap_np).to(V_in.device)

    n_old, area_old = _compute_face_normals_and_areas_gpu(V_in, faces)
    V_out, _, n_flips = _apply_foldover_safe_displacement_gpu(
        V_base=V_in,
        dV_init=dV_snap_t,
        faces=faces,
        n_old=n_old,
        area_old=area_old,
        min_dot=0.25,
        min_area_ratio=0.10,
        damp_factor=0.25,
        max_rounds=6,
    )
    if n_flips > 0:
        V_out = V_in

    verts_after_np = V_out.detach().cpu().numpy().astype(np.float32)
    z_err_after = np.abs(verts_after_np[snap_mask, 2] - z_base)
    max_z_err = float(z_err_after.max()) if z_err_after.size > 0 else 0.0
    snapped_verts = int(np.count_nonzero(z_err_after <= max(1e-3 * z_span, 1e-4)))

    # Mark rim edges between bottom-cap faces and side trunk faces with crease_z = 1.0
    z_star_out = z_star_t.clone()
    rim_count = 0
    if len(fa_pairs_np) > 0 and z_star_out.numel() == len(fa_pairs_np):
        fn_after, _ = _compute_face_normals_np(verts_after_np, faces_np)
        fc_z_after = verts_after_np[faces_np, 2].mean(axis=1)
        all_v_on_base = np.all(
            np.abs(verts_after_np[faces_np, 2] - z_base) <= max(1e-3 * z_span, 1e-4),
            axis=1,
        )
        is_cap_face = (
            ((fn_after[:, 2] < -0.50) & (np.abs(fc_z_after - z_base) <= 0.02 * z_span))
            | (all_v_on_base & (fn_after[:, 2] < -0.30))
        )
        is_rim_edge = is_cap_face[fa_pairs_np[:, 0]] ^ is_cap_face[fa_pairs_np[:, 1]]
        rim_count = int(np.count_nonzero(is_rim_edge))
        if rim_count > 0:
            rim_mask_t = torch.from_numpy(is_rim_edge).to(z_star_out.device)
            z_star_out = torch.where(rim_mask_t, torch.ones_like(z_star_out), z_star_out)

    info = {
        "base_cap_source": source,
        "base_cap_z": round(float(z_base), 6),
        "base_cap_snapped_verts": snapped_verts,
        "base_cap_max_z_err": round(max_z_err, 6),
        "base_cap_rim_crease_edges": rim_count,
    }
    return V_out, z_star_out, info


def _guard_nondegenerate_vertices(
    verts_before: np.ndarray,
    verts_after: np.ndarray,
    faces: np.ndarray,
    min_dbl_area: float = 1e-11,
) -> tuple[np.ndarray, int]:
    """Pull back vertices incident to any newly collapsed/NaN triangle toward verts_before."""
    v_out = verts_after.copy()
    bad_v = ~np.all(np.isfinite(v_out), axis=1)
    if np.any(bad_v):
        v_out[bad_v] = verts_before[bad_v]

    _, dbl_before = _compute_face_normals_np(verts_before, faces)
    check_f = np.isfinite(dbl_before) & (dbl_before > min_dbl_area)

    repaired = 0
    for _ in range(12):
        _, dbl_area = _compute_face_normals_np(v_out, faces)
        bad_f = (~np.isfinite(dbl_area)) | (check_f & (dbl_area <= min_dbl_area))
        if not np.any(bad_f):
            break
        if repaired == 0:
            repaired = int(np.count_nonzero(bad_f))
        bad_verts = np.unique(faces[bad_f].reshape(-1))
        v_out[bad_verts] = 0.5 * (v_out[bad_verts] + verts_before[bad_verts])

    _, dbl_final = _compute_face_normals_np(v_out, faces)
    bad_final = (~np.isfinite(dbl_final)) | (check_f & (dbl_final <= min_dbl_area))
    if not np.all(np.isfinite(v_out)) or np.any(bad_final):
        if np.any(bad_final):
            bad_verts = np.unique(faces[bad_final].reshape(-1))
            v_out[bad_verts] = verts_before[bad_verts]
        bad_v2 = ~np.all(np.isfinite(v_out), axis=1)
        if np.any(bad_v2):
            v_out[bad_v2] = verts_before[bad_v2]
    return v_out.astype(np.float32), repaired


def _optional_topology_safe_qem(
    verts: np.ndarray,
    faces: np.ndarray,
    edges: np.ndarray,
    z_edge: np.ndarray,
    max_faces: int = 180_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Only apply topology-safe pyfqmr QEM if F > max_faces (180,000); keep full detail otherwise.
    Verifies non_manifold_edges == 0 after simplification and falls back if topology degrades.
    """
    F_in = int(len(faces))
    info: dict[str, Any] = {
        "qem_applied": False,
        "qem_faces_before": F_in,
        "qem_faces_after": F_in,
        "qem_note": "skipped (F <= 180000)",
    }
    _, fa_pairs_in, _, topo_in = _extract_edge_topology(faces, len(verts))
    if F_in <= max_faces:
        return verts, faces, edges, fa_pairs_in, z_edge, {**info, "topology": topo_in}

    if pyfqmr is None:
        info["qem_note"] = "pyfqmr not installed; keeping full detail"
        return verts, faces, edges, fa_pairs_in, z_edge, {**info, "topology": topo_in}

    target_f = int(max_faces * 0.97)
    simplifier = pyfqmr.Simplify()
    simplifier.setMesh(verts.astype(np.float64), faces.astype(np.int32))
    simplifier.simplify_mesh(
        target_count=target_f,
        update_rate=5,
        aggressiveness=5.0,
        preserve_border=True,
        verbose=0,
    )
    v_qem, f_qem, _ = simplifier.getMesh()
    v_qem, f_qem, _ = _sanitize_input_mesh(v_qem.astype(np.float32), f_qem.astype(np.int32))
    e_qem, fa_qem, _, topo_qem = _extract_edge_topology(f_qem, len(v_qem))

    if topo_qem["non_manifold_edges"] > 0 or (
        topo_in["open_edges"] == 0 and topo_qem["open_edges"] > 0
    ):
        info["qem_note"] = (
            f"reverted QEM because it degraded topology "
            f"(non_manifold={topo_qem['non_manifold_edges']}, open_edges={topo_qem['open_edges']})"
        )
        return verts, faces, edges, fa_pairs_in, z_edge, {**info, "topology": topo_in}

    # Transfer crease scores z_edge to simplified interior edges via nearest edge midpoint
    if len(e_qem) > 0 and len(edges) > 0:
        mid_old = 0.5 * (verts[edges[:, 0]] + verts[edges[:, 1]])
        mid_new = 0.5 * (v_qem[e_qem[:, 0]] + v_qem[e_qem[:, 1]])
        _, nn = cKDTree(mid_old).query(mid_new, k=1, workers=-1)
        z_qem = z_edge[nn].astype(np.float32)
    else:
        z_qem = np.zeros((len(e_qem),), dtype=np.float32)

    info["qem_applied"] = True
    info["qem_faces_after"] = int(len(f_qem))
    info["qem_note"] = f"pyfqmr QEM {F_in} -> {len(f_qem)} faces (0 non-manifold)"
    info["topology"] = topo_qem
    return v_qem, f_qem, e_qem, fa_qem, z_qem, info


@torch.no_grad()
def _verify_and_orient_winding_against_cameras(
    verts: np.ndarray,
    faces: np.ndarray,
    poses: list[dict[str, Any]],
    device: torch.device,
    splat_xyz: np.ndarray | None = None,
    zbuf_res: int = 224,
) -> tuple[np.ndarray, float, int]:
    """
    Verify outward winding per connected component using exact signed volume for closed
    components and GPU self-Z-buffer visibility dot check for open components.
    """
    n_f = int(len(faces))
    n_v = int(len(verts))
    if n_f == 0:
        return faces, 0.0, 0

    n_comp, comp_ids = _compute_face_components(faces, n_v)

    all_e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    u = np.minimum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    v = np.maximum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    keys = u * int(max(n_v, 1)) + v
    f_idx = np.tile(np.arange(n_f, dtype=np.int32), 3)
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    fs = f_idx[order]
    uniq_mask = np.r_[True, ks[1:] != ks[:-1]]
    starts = np.flatnonzero(uniq_mask)
    counts = np.diff(np.r_[starts, len(ks)])
    b_faces = fs[starts[counts == 1]]
    has_boundary = np.zeros(n_comp, dtype=bool)
    if len(b_faces) > 0:
        has_boundary[comp_ids[b_faces]] = True

    v0 = verts[faces[:, 0]].astype(np.float64)
    v1 = verts[faces[:, 1]].astype(np.float64)
    v2 = verts[faces[:, 2]].astype(np.float64)
    face_vol6 = np.sum(v0 * np.cross(v1, v2), axis=1)
    comp_vol6 = np.bincount(comp_ids, weights=face_vol6, minlength=n_comp)

    fc_np = ((v0 + v1 + v2) * (1.0 / 3.0)).astype(np.float32)
    fn_np, _ = _compute_face_normals_np(verts, faces)

    m01 = 0.5 * (verts[faces[:, 0]] + verts[faces[:, 1]])
    m12 = 0.5 * (verts[faces[:, 1]] + verts[faces[:, 2]])
    m20 = 0.5 * (verts[faces[:, 2]] + verts[faces[:, 0]])
    occ_parts = [verts, fc_np, m01.astype(np.float32), m12.astype(np.float32), m20.astype(np.float32)]
    if splat_xyz is not None and len(splat_xyz) > 0:
        b_lo = verts.min(axis=0) - 0.05
        b_hi = verts.max(axis=0) + 0.05
        in_bb = np.all((splat_xyz >= b_lo[None, :]) & (splat_xyz <= b_hi[None, :]), axis=1)
        if np.any(in_bb):
            occ_parts.append(np.ascontiguousarray(splat_xyz[in_bb], dtype=np.float32))
    occ_np = np.vstack(occ_parts).astype(np.float32)

    bbox_diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    z_tol = max(0.020 * bbox_diag, 0.015)

    fc_t = torch.from_numpy(fc_np).to(device)
    fn_t = torch.from_numpy(fn_np).to(device)
    occ_t = torch.from_numpy(occ_np).to(device)

    vis_dot_sum = torch.zeros(n_f, dtype=torch.float32, device=device)
    vis_cnt = torch.zeros(n_f, dtype=torch.float32, device=device)
    any_ray_dot = torch.zeros(n_f, dtype=torch.float32, device=device)

    H = W = int(zbuf_res)
    inf_val = 1e9

    for p in poses:
        sx = float(W) / max(float(p["width"]), 1.0)
        sy = float(H) / max(float(p["height"]), 1.0)
        fx_d = float(p["fl_x"]) * sx
        fy_d = float(p["fl_y"]) * sy
        cx_d = float(p["cx"]) * sx
        cy_d = float(p["cy"]) * sy

        R_t = torch.from_numpy(p["R"]).to(device)
        t_t = torch.from_numpy(p["t"]).to(device)
        C_t = torch.from_numpy(p["C"]).to(device)

        occ_cam = occ_t @ R_t.T + t_t[None, :]
        zo = occ_cam[:, 2]
        inv_zo = 1.0 / zo.clamp(min=1e-4)
        uo = torch.floor(fx_d * (occ_cam[:, 0] * inv_zo) + cx_d).long()
        vo = torch.floor(fy_d * (occ_cam[:, 1] * inv_zo) + cy_d).long()
        ok_o = (zo > 0.10) & (uo >= 0) & (uo < W) & (vo >= 0) & (vo < H)
        if not torch.any(ok_o):
            continue

        zbuf = torch.full((H * W,), inf_val, dtype=torch.float32, device=device)
        oi = torch.nonzero(ok_o, as_tuple=False).squeeze(-1)
        flat_o = vo[oi] * W + uo[oi]
        zbuf.scatter_reduce_(0, flat_o, zo[oi], reduce="amin", include_self=True)
        z_front_2d = -F.max_pool2d(-zbuf.view(1, 1, H, W), kernel_size=5, stride=1, padding=2)[0, 0]

        p_cam = fc_t @ R_t.T + t_t[None, :]
        zv = p_cam[:, 2]
        inv_z = 1.0 / zv.clamp(min=1e-4)
        u_f = torch.floor(fx_d * (p_cam[:, 0] * inv_z) + cx_d).long()
        v_f = torch.floor(fy_d * (p_cam[:, 1] * inv_z) + cy_d).long()
        in_f = (zv > 0.10) & (u_f >= 1) & (u_f < W - 1) & (v_f >= 1) & (v_f < H - 1)
        idx = torch.nonzero(in_f, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue

        vdir = C_t[None, :] - fc_t[idx]
        vdir = vdir / vdir.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        dots = (fn_t[idx] * vdir).sum(dim=-1)
        any_ray_dot[idx] += dots

        z_ref = z_front_2d[v_f[idx], u_f[idx]]
        vis = (z_ref < inf_val * 0.5) & (zv[idx] <= z_ref + z_tol)
        if torch.any(vis):
            v_idx = idx[vis]
            vis_dot_sum[v_idx] += dots[vis]
            vis_cnt[v_idx] += 1.0

    dot_np = vis_dot_sum.cpu().numpy()
    cnt_np = vis_cnt.cpu().numpy()
    fb_np = any_ray_dot.cpu().numpy()
    del fc_t, fn_t, occ_t, vis_dot_sum, vis_cnt, any_ray_dot

    comp_vis_w = np.bincount(comp_ids, weights=cnt_np, minlength=n_comp)
    comp_dot = np.bincount(comp_ids, weights=dot_np, minlength=n_comp)
    comp_fb = np.bincount(comp_ids, weights=fb_np, minlength=n_comp)

    faces_out = faces.copy()
    flipped_comps = 0
    for cid in range(n_comp):
        if not has_boundary[cid] and abs(comp_vol6[cid]) > 1e-12:
            need_flip = comp_vol6[cid] < 0.0
        elif comp_vis_w[cid] > 0.5:
            need_flip = comp_dot[cid] < 0.0
        else:
            need_flip = comp_fb[cid] < 0.0

        if need_flip:
            m_c = comp_ids == cid
            faces_out[m_c] = faces_out[m_c][:, [0, 2, 1]]
            dot_np[m_c] *= -1.0
            fb_np[m_c] *= -1.0
            flipped_comps += 1

    total_vis = float(cnt_np.sum())
    mean_dot = (
        float(dot_np.sum() / total_vis)
        if total_vis > 0.0
        else float(fb_np.mean()) / max(len(poses), 1)
    )
    return np.ascontiguousarray(faces_out, dtype=np.int32), mean_dot, flipped_comps


def _compute_dca_quality_stats(
    verts_before: np.ndarray,
    verts_after: np.ndarray,
    faces_before: np.ndarray,
    faces_after: np.ndarray,
    fa_pairs_before: np.ndarray,
    z_star_before: np.ndarray,
    N_star: np.ndarray,
) -> dict[str, Any]:
    """Compute pre-QEM smooth roughness drop and sharp crease preservation metrics."""
    nb, _ = _compute_face_normals_np(verts_before, faces_before)
    na, _ = _compute_face_normals_np(verts_after, faces_after)

    if len(fa_pairs_before) > 0:
        fp = fa_pairs_before[:, 0]
        fm = fa_pairs_before[:, 1]
        ang_b = np.degrees(np.arccos(np.clip(np.sum(nb[fp] * nb[fm], axis=1), -1.0, 1.0)))
        ang_a = np.degrees(np.arccos(np.clip(np.sum(na[fp] * na[fm], axis=1), -1.0, 1.0)))
        ang_dca = np.degrees(np.arccos(np.clip(np.sum(N_star[fp] * N_star[fm], axis=1), -1.0, 1.0)))

        smooth_m = z_star_before < 0.25
        sharp_m = z_star_before >= 0.50

        smooth_b = float(np.sqrt(np.mean(ang_b[smooth_m] ** 2))) if np.any(smooth_m) else 0.0
        smooth_a = float(np.sqrt(np.mean(ang_a[smooth_m] ** 2))) if np.any(smooth_m) else 0.0
        smooth_dca = float(np.sqrt(np.mean(ang_dca[smooth_m] ** 2))) if np.any(smooth_m) else 0.0
        drop_pct = 100.0 * (smooth_b - smooth_a) / max(smooth_b, 1e-6)

        sharp_b = float(np.mean(ang_b[sharp_m])) if np.any(sharp_m) else 0.0
        sharp_a = float(np.mean(ang_a[sharp_m])) if np.any(sharp_m) else 0.0
        sharp_cnt = int(np.count_nonzero(sharp_m))
        smooth_cnt = int(np.count_nonzero(smooth_m))
    else:
        smooth_b = smooth_a = smooth_dca = drop_pct = 0.0
        sharp_b = sharp_a = 0.0
        sharp_cnt = smooth_cnt = 0

    disp = np.linalg.norm(verts_after - verts_before, axis=1)
    return {
        "smooth_edges_count": smooth_cnt,
        "crease_edge_count": sharp_cnt,
        "crease_edge_pct": round(100.0 * float(sharp_cnt) / float(max(len(z_star_before), 1)), 3),
        "smooth_roughness_before_deg": round(smooth_b, 3),
        "smooth_roughness_after_deg": round(smooth_a, 3),
        "smooth_roughness_dca_target_deg": round(smooth_dca, 3),
        "smooth_noise_drop_pct": round(drop_pct, 2),
        "sharp_dihedral_before_deg": round(sharp_b, 3),
        "sharp_dihedral_after_deg": round(sharp_a, 3),
        "vertex_mean_disp_world": round(float(np.mean(disp)), 6),
        "vertex_max_disp_world": round(float(np.max(disp)), 6),
        "vertex_p95_disp_world": round(float(np.percentile(disp, 95)), 6),
    }


def _build_hard_edge_split_normals(
    verts: np.ndarray,
    faces: np.ndarray,
    fa_pairs: np.ndarray,
    z_edge: np.ndarray,
    crease_thresh: float = 0.50,
) -> np.ndarray:
    """
    Compute per-face-corner unit normals (F, 3, 3) splitting smooth averaging across
    edges with z_e >= crease_thresh for crisp Clay MatCap rendering.
    """
    F_cnt = int(len(faces))
    if F_cnt == 0:
        return np.zeros((0, 3, 3), dtype=np.float32)

    v10 = verts[faces[:, 1]] - verts[faces[:, 0]]
    v20 = verts[faces[:, 2]] - verts[faces[:, 0]]
    fn_weighted = np.cross(v10, v20).astype(np.float32)
    fn_unit = _safe_unit_normals_np(fn_weighted)

    n_corners = 3 * F_cnt
    smooth_fa = fa_pairs[z_edge < crease_thresh] if len(fa_pairs) > 0 else np.zeros((0, 2), dtype=np.int32)
    if len(smooth_fa) > 0:
        f_a = smooth_fa[:, 0]
        f_b = smooth_fa[:, 1]
        fa_v = faces[f_a]
        fb_v = faces[f_b]
        c_src_list: list[np.ndarray] = []
        c_dst_list: list[np.ndarray] = []
        for ca in range(3):
            for cb in range(3):
                m = fa_v[:, ca] == fb_v[:, cb]
                if np.any(m):
                    idx = np.flatnonzero(m)
                    c_src_list.append(3 * f_a[idx] + ca)
                    c_dst_list.append(3 * f_b[idx] + cb)
        if c_src_list:
            c_src = np.concatenate(c_src_list)
            c_dst = np.concatenate(c_dst_list)
            row = np.concatenate([c_src, c_dst])
            col = np.concatenate([c_dst, c_src])
            graph = csr_matrix((np.ones(len(row), dtype=np.uint8), (row, col)), shape=(n_corners, n_corners))
            n_comp, comp_id = connected_components(graph, directed=False, return_labels=True)
        else:
            n_comp = n_corners
            comp_id = np.arange(n_corners, dtype=np.int32)
    else:
        n_comp = n_corners
        comp_id = np.arange(n_corners, dtype=np.int32)

    comp_n = np.zeros((n_comp, 3), dtype=np.float32)
    np.add.at(comp_n, comp_id, np.repeat(fn_weighted, 3, axis=0))
    comp_fb = np.zeros((n_comp, 3), dtype=np.float32)
    comp_fb[comp_id] = np.repeat(fn_unit, 3, axis=0)
    nrm = np.linalg.norm(comp_n, axis=1, keepdims=True)
    comp_n = np.where(nrm > 1e-8, comp_n / np.maximum(nrm, 1e-8), comp_fb)
    comp_n = _safe_unit_normals_np(comp_n)
    return np.ascontiguousarray(comp_n[comp_id].reshape(F_cnt, 3, 3), dtype=np.float32)


# ---------------------------------------------------------------------------
# Part 2: Exact Chunked PyTorch CUDA Triangle Rasterizer + Clay MatCap + Audit
# ---------------------------------------------------------------------------

@torch.no_grad()
def rasterize_mesh_clay_cuda(
    verts_t: torch.Tensor,
    faces_t: torch.Tensor,
    corner_normals_t: torch.Tensor,
    face_normals_t: torch.Tensor,
    pose: dict[str, Any],
    device: torch.device,
    max_samples_per_chunk: int = 2_000_000,
    flat_blend: float = 0.12,
    bg_rgb: tuple[float, float, float] = (0.09, 0.11, 0.14),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact chunked PyTorch CUDA triangle rasterizer (<2 GB VRAM):
      - Exact perspective projection using w2c_colmap_R, w2c_colmap_t, fl_x, fl_y, cx, cy
      - Exact barycentric edge-function inside test at pixel centers (x + 0.5, y + 0.5)
      - Exact float32 Z-buffer argmin via monotonic int64 bit-packed keys
      - Studio Clay MatCap shading (smooth/crease-split + subtle flat blend)
      - Exact binary silhouette mask (H, W) float32 in {0.0, 1.0}

    Returns:
      - clay_rgb_u8: (H, W, 3) uint8
      - alpha_f32:   (H, W) float32 in {0.0, 1.0}
    """
    H = int(pose["height"])
    W = int(pose["width"])
    fx = float(pose["fl_x"])
    fy = float(pose["fl_y"])
    cx = float(pose["cx"])
    cy = float(pose["cy"])

    R_t = torch.from_numpy(pose["R"]).to(device=device, dtype=torch.float32)
    t_t = torch.from_numpy(pose["t"]).to(device=device, dtype=torch.float32)

    n_pix_total = H * W
    bg_t = torch.tensor(bg_rgb, dtype=torch.float32, device=device)

    if faces_t.numel() == 0:
        empty_rgb = (bg_t.view(1, 1, 3).expand(H, W, 3).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        return empty_rgb.cpu().numpy(), np.zeros((H, W), dtype=np.float32)

    # Project vertices to COLMAP camera space (+X right, +Y down, +Z forward)
    v_cam = verts_t @ R_t.T + t_t[None, :]
    z_v = v_cam[:, 2]
    inv_z_v = 1.0 / z_v.clamp(min=1e-4)
    u_v = fx * (v_cam[:, 0] * inv_z_v) + cx
    v_v = fy * (v_cam[:, 1] * inv_z_v) + cy

    i0 = faces_t[:, 0]
    i1 = faces_t[:, 1]
    i2 = faces_t[:, 2]

    z0, z1, z2 = z_v[i0], z_v[i1], z_v[i2]
    u0, u1, u2 = u_v[i0], u_v[i1], u_v[i2]
    v0, v1, v2 = v_v[i0], v_v[i1], v_v[i2]

    min_u = torch.minimum(torch.minimum(u0, u1), u2)
    max_u = torch.maximum(torch.maximum(u0, u1), u2)
    min_v = torch.minimum(torch.minimum(v0, v1), v2)
    max_v = torch.maximum(torch.maximum(v0, v1), v2)
    min_z = torch.minimum(torch.minimum(z0, z1), z2)

    area2 = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0)
    visible = (
        (min_z > 1e-3)
        & (area2.abs() > 1e-7)
        & (max_u >= 0.0)
        & (min_u <= float(W))
        & (max_v >= 0.0)
        & (min_v <= float(H))
    )
    vis_idx = torch.nonzero(visible, as_tuple=False).squeeze(-1)
    if vis_idx.numel() == 0:
        empty_rgb = (bg_t.view(1, 1, 3).expand(H, W, 3).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        return empty_rgb.cpu().numpy(), np.zeros((H, W), dtype=np.float32)

    x0 = torch.floor(min_u[vis_idx]).long().clamp(0, W - 1)
    x1 = torch.ceil(max_u[vis_idx]).long().clamp(0, W - 1)
    y0 = torch.floor(min_v[vis_idx]).long().clamp(0, H - 1)
    y1 = torch.ceil(max_v[vis_idx]).long().clamp(0, H - 1)
    bw = (x1 - x0 + 1).clamp(min=1)
    bh = (y1 - y0 + 1).clamp(min=1)
    npix = bw * bh

    # Pre-fetch visible triangle screen attributes
    u0_v, u1_v, u2_v = u0[vis_idx], u1[vis_idx], u2[vis_idx]
    v0_v, v1_v, v2_v = v0[vis_idx], v1[vis_idx], v2[vis_idx]
    iz0_v = 1.0 / z0[vis_idx]
    iz1_v = 1.0 / z1[vis_idx]
    iz2_v = 1.0 / z2[vis_idx]
    inv_a2_v = 1.0 / area2[vis_idx]

    # Partition visible triangles into VRAM-safe chunks by cumulative bbox pixel count
    npix_cpu = npix.cpu().numpy()
    cum = np.cumsum(npix_cpu, dtype=np.int64)
    total_cand = int(cum[-1]) if len(cum) > 0 else 0

    zbuf = torch.full((n_pix_total,), float("inf"), dtype=torch.float32, device=device)
    tri_buf = torch.full((n_pix_total,), -1, dtype=torch.int32, device=device)
    b0_buf = torch.zeros((n_pix_total,), dtype=torch.float32, device=device)
    b1_buf = torch.zeros((n_pix_total,), dtype=torch.float32, device=device)

    sentinel = 1 << 62
    mask_24 = (1 << 24) - 1
    chunk_limit = int(max(min(max_samples_per_chunk, (1 << 23)), 256_000))

    start = 0
    n_vis = len(npix_cpu)
    while start < n_vis:
        base_c = int(cum[start - 1]) if start > 0 else 0
        target = base_c + chunk_limit
        end = int(np.searchsorted(cum, target, side="right"))
        if end <= start:
            end = start + 1  # single very large triangle

        c_npix = npix[start:end]
        c_total = int(c_npix.sum().item())
        if c_total <= 0:
            start = end
            continue

        # Handle single triangle > chunk_limit (rare at high res) by row-stripping
        if end == start + 1 and c_total > chunk_limit:
            ti = start
            bw_i = int(bw[ti].item())
            x0_i = int(x0[ti].item())
            y0_i = int(y0[ti].item())
            y1_i = int(y1[ti].item())
            rows_per_step = max(chunk_limit // max(bw_i, 1), 1)
            for ry0 in range(y0_i, y1_i + 1, rows_per_step):
                ry1 = min(ry0 + rows_per_step - 1, y1_i)
                ys = torch.arange(ry0, ry1 + 1, device=device, dtype=torch.long)
                xs = torch.arange(x0_i, x0_i + bw_i, device=device, dtype=torch.long)
                py_g, px_g = torch.meshgrid(ys, xs, indexing="ij")
                px = px_g.reshape(-1)
                py = py_g.reshape(-1)
                cx_p = px.float() + 0.5
                cy_p = py.float() + 0.5
                e0 = (u1_v[ti] - cx_p) * (v2_v[ti] - cy_p) - (v1_v[ti] - cy_p) * (u2_v[ti] - cx_p)
                e1 = (u2_v[ti] - cx_p) * (v0_v[ti] - cy_p) - (v2_v[ti] - cy_p) * (u0_v[ti] - cx_p)
                l0 = e0 * inv_a2_v[ti]
                l1 = e1 * inv_a2_v[ti]
                l2 = 1.0 - l0 - l1
                hit = (l0 >= -1e-5) & (l1 >= -1e-5) & (l2 >= -1e-5)
                if not torch.any(hit):
                    continue
                flat = py[hit] * W + px[hit]
                l0h, l1h, l2h = l0[hit], l1[hit], l2[hit]
                inv_zh = (l0h * iz0_v[ti] + l1h * iz1_v[ti] + l2h * iz2_v[ti]).clamp(min=1e-8)
                zh = 1.0 / inv_zh
                closer = zh < zbuf[flat]
                if torch.any(closer):
                    fl_c = flat[closer]
                    z_c = zh[closer]
                    zbuf[fl_c] = z_c
                    tri_buf[fl_c] = int(vis_idx[ti].item())
                    b0_buf[fl_c] = (l0h[closer] * iz0_v[ti]) * z_c
                    b1_buf[fl_c] = (l1h[closer] * iz1_v[ti]) * z_c
            start = end
            continue

        loc_ids = torch.arange(start, end, device=device, dtype=torch.long)
        tri_loc = torch.repeat_interleave(loc_ids, c_npix)
        c_offsets = torch.cumsum(c_npix, dim=0) - c_npix
        local_idx = torch.arange(c_total, device=device, dtype=torch.long) - torch.repeat_interleave(
            c_offsets, c_npix
        )

        bw_s = bw[tri_loc]
        py = y0[tri_loc] + torch.div(local_idx, bw_s, rounding_mode="floor")
        px = x0[tri_loc] + (local_idx % bw_s)

        cx_p = px.float() + 0.5
        cy_p = py.float() + 0.5

        u0_s, u1_s, u2_s = u0_v[tri_loc], u1_v[tri_loc], u2_v[tri_loc]
        v0_s, v1_s, v2_s = v0_v[tri_loc], v1_v[tri_loc], v2_v[tri_loc]
        ia2_s = inv_a2_v[tri_loc]

        e0 = (u1_s - cx_p) * (v2_s - cy_p) - (v1_s - cy_p) * (u2_s - cx_p)
        e1 = (u2_s - cx_p) * (v0_s - cy_p) - (v2_s - cy_p) * (u0_s - cx_p)
        l0 = e0 * ia2_s
        l1 = e1 * ia2_s
        l2 = 1.0 - l0 - l1

        hit = (l0 >= -1e-5) & (l1 >= -1e-5) & (l2 >= -1e-5)
        if torch.any(hit):
            h_idx = torch.nonzero(hit, as_tuple=False).squeeze(-1)
            tl_h = tri_loc[h_idx]
            flat_h = py[h_idx] * W + px[h_idx]
            l0_h = l0[h_idx]
            l1_h = l1[h_idx]
            l2_h = l2[h_idx]

            iz0_h = iz0_v[tl_h]
            iz1_h = iz1_v[tl_h]
            iz2_h = iz2_v[tl_h]
            z_h = 1.0 / (l0_h * iz0_h + l1_h * iz1_h + l2_h * iz2_h).clamp(min=1e-8)

            # Pre-cull against existing Z-buffer before exact scatter_reduce argmin
            closer = z_h < zbuf[flat_h]
            if torch.any(closer):
                c_idx = torch.nonzero(closer, as_tuple=False).squeeze(-1)
                n_c = int(c_idx.numel())
                flat_c = flat_h[c_idx]
                z_c = z_h[c_idx]
                tl_c = tl_h[c_idx]
                l0_c = l0_h[c_idx]
                l1_c = l1_h[c_idx]
                iz0_c = iz0_h[c_idx]
                iz1_c = iz1_h[c_idx]

                # Positive float32 bit pattern is strictly monotonic as int32 -> exact Z argmin
                z_bits = z_c.contiguous().view(torch.int32).to(torch.int64)
                keys = (z_bits << 24) | torch.arange(n_c, device=device, dtype=torch.int64)
                chunk_min = torch.full((n_pix_total,), sentinel, dtype=torch.int64, device=device)
                chunk_min.scatter_reduce_(0, flat_c, keys, reduce="amin", include_self=True)

                upd = torch.nonzero(chunk_min < sentinel, as_tuple=False).squeeze(-1)
                win = chunk_min[upd] & mask_24
                z_win = z_c[win]
                zbuf[upd] = z_win
                tri_buf[upd] = vis_idx[tl_c[win]].to(torch.int32)
                b0_buf[upd] = (l0_c[win] * iz0_c[win]) * z_win
                b1_buf[upd] = (l1_c[win] * iz1_c[win]) * z_win

        start = end

    # Shade hit pixels with Studio Clay MatCap
    rgb = bg_t.view(1, 3).expand(n_pix_total, 3).clone()
    fg_mask = tri_buf >= 0
    if torch.any(fg_mask):
        fg_pix = torch.nonzero(fg_mask, as_tuple=False).squeeze(-1)
        f_id = tri_buf[fg_pix].long()
        b0 = b0_buf[fg_pix].clamp(0.0, 1.0)
        b1 = b1_buf[fg_pix].clamp(0.0, 1.0)
        b2 = (1.0 - b0 - b1).clamp(0.0, 1.0)

        cn = corner_normals_t[f_id]  # (P, 3, 3)
        n_smooth = b0[:, None] * cn[:, 0] + b1[:, None] * cn[:, 1] + b2[:, None] * cn[:, 2]
        n_smooth = n_smooth / n_smooth.norm(dim=-1, keepdim=True).clamp(min=1e-8)

        n_flat = face_normals_t[f_id]
        if flat_blend > 0.0:
            n_world = (1.0 - flat_blend) * n_smooth + flat_blend * n_flat
            n_world = n_world / n_world.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        else:
            n_world = n_smooth

        # Camera-space normal (+X right, +Y down, +Z forward -> toward camera is -Z, screen up is -Y)
        n_cam = n_world @ R_t.T
        n_cam = n_cam / n_cam.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        n_cam = torch.where(n_cam[:, 2:3] > 0.0, -n_cam, n_cam)

        # Studio porcelain/terracotta clay lighting in COLMAP camera frame
        l_key = torch.tensor([-0.46, -0.58, -0.67], dtype=torch.float32, device=device)
        l_key = l_key / l_key.norm()
        l_fill = torch.tensor([0.66, -0.18, -0.73], dtype=torch.float32, device=device)
        l_fill = l_fill / l_fill.norm()
        view_dir = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=device)
        h_key = l_key + view_dir
        h_key = h_key / h_key.norm()

        ndotl_key = (n_cam * l_key[None, :]).sum(dim=-1).clamp(min=0.0)
        ndotl_fill = (n_cam * l_fill[None, :]).sum(dim=-1).clamp(min=0.0)
        hemi = 0.5 * (-n_cam[:, 1] + 1.0)  # screen-up is -Y
        ndoth = (n_cam * h_key[None, :]).sum(dim=-1).clamp(min=0.0)
        spec = (ndoth ** 22) * 0.16
        rim = ((1.0 - (-n_cam[:, 2]).clamp(0.0, 1.0)) ** 2.6) * 0.14

        base_clay = torch.tensor([0.84, 0.78, 0.72], dtype=torch.float32, device=device)
        warm_key = torch.tensor([1.02, 0.98, 0.93], dtype=torch.float32, device=device)
        cool_fill = torch.tensor([0.86, 0.92, 1.02], dtype=torch.float32, device=device)
        sky_amb = torch.tensor([0.24, 0.25, 0.27], dtype=torch.float32, device=device)
        gnd_amb = torch.tensor([0.12, 0.11, 0.10], dtype=torch.float32, device=device)

        amb = gnd_amb[None, :] * (1.0 - hemi[:, None]) + sky_amb[None, :] * hemi[:, None]
        diff_col = (
            amb
            + 0.76 * ndotl_key[:, None] * warm_key[None, :]
            + 0.28 * ndotl_fill[:, None] * cool_fill[None, :]
        )
        shaded = base_clay[None, :] * diff_col + spec[:, None] + rim[:, None] * cool_fill[None, :]
        # Mild sRGB-like tone lift
        shaded = shaded.clamp(0.0, 1.0)
        rgb[fg_pix] = shaded

    rgb_u8 = (rgb.view(H, W, 3).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
    alpha_f32 = fg_mask.view(H, W).to(torch.float32).cpu().numpy()
    return rgb_u8, alpha_f32


def compute_view_silhouette_metrics(pred_alpha: np.ndarray, gt_alpha: np.ndarray) -> dict[str, float]:
    """
    Compute exact silhouette metrics matching compare_refinement.py + canopy_gap_recall:
      - silhouette_iou
      - foreground_recall
      - outside_alpha_pct (using 5x5 dilated GT>=0.05 complement)
      - canopy_gap_recall (fraction of interior background holes inside GT convex hull
        that remain open in the rendered silhouette)
    """
    ref = gt_alpha >= 0.5
    pred = pred_alpha >= 0.5
    inter = int(np.count_nonzero(ref & pred))
    union = int(np.count_nonzero(ref | pred))
    ref_sum = int(np.count_nonzero(ref))

    iou = float(inter) / float(max(union, 1))
    recall = float(inter) / float(max(ref_sum, 1))

    outside = cv2.dilate((gt_alpha >= 0.05).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
    outside_alpha_pct = float(100.0 * pred_alpha[outside].sum() / max(float(gt_alpha.sum()), 1e-6))

    # Interior background holes inside GT 2D convex hull
    gt_fg_u8 = ref.astype(np.uint8)
    pts = cv2.findNonZero(gt_fg_u8)
    if pts is not None and len(pts) >= 3:
        hull = cv2.convexHull(pts)
        hull_mask = np.zeros_like(gt_fg_u8)
        cv2.fillConvexPoly(hull_mask, hull, 1)
        gt_gaps = (hull_mask > 0) & (gt_alpha < 0.05)
        if not np.any(gt_gaps):
            gt_gaps = (hull_mask > 0) & (~ref)
        n_gaps = int(np.count_nonzero(gt_gaps))
        if n_gaps > 0:
            canopy_gap_recall = float(np.count_nonzero(gt_gaps & (~pred))) / float(n_gaps)
        else:
            canopy_gap_recall = 1.0
    else:
        canopy_gap_recall = 1.0

    return {
        "silhouette_iou": round(iou, 6),
        "foreground_recall": round(recall, 6),
        "outside_alpha_pct": round(outside_alpha_pct, 6),
        "canopy_gap_recall": round(canopy_gap_recall, 6),
    }


def _evaluate_mesh_across_splits(
    name: str,
    verts: np.ndarray,
    faces: np.ndarray,
    corner_normals: np.ndarray,
    face_normals: np.ndarray,
    splits: dict[str, list[dict[str, Any]]],
    gt_cache: dict[str, tuple[np.ndarray, np.ndarray]],
    poster_keys: set[str],
    device: torch.device,
    flat_blend: float = 0.12,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Render a mesh across all 3 splits on CUDA and compute per-view and split averages."""
    verts_t = torch.from_numpy(np.ascontiguousarray(verts, dtype=np.float32)).to(device)
    faces_t = torch.from_numpy(np.ascontiguousarray(faces, dtype=np.int64)).to(device)
    cn_t = torch.from_numpy(np.ascontiguousarray(corner_normals, dtype=np.float32)).to(device)
    fn_t = torch.from_numpy(np.ascontiguousarray(face_normals, dtype=np.float32)).to(device)

    split_reports: dict[str, Any] = {}
    poster_renders: dict[str, np.ndarray] = {}

    for split_name, frames in splits.items():
        per_view: list[dict[str, Any]] = []
        for pose in frames:
            key = f"{split_name}::{pose['name']}"
            _, gt_alpha = gt_cache[key]
            clay_rgb, pred_alpha = rasterize_mesh_clay_cuda(
                verts_t=verts_t,
                faces_t=faces_t,
                corner_normals_t=cn_t,
                face_normals_t=fn_t,
                pose=pose,
                device=device,
                flat_blend=flat_blend,
            )
            m = compute_view_silhouette_metrics(pred_alpha, gt_alpha)
            per_view.append({"view": pose["name"], "width": pose["width"], "height": pose["height"], **m})
            if key in poster_keys:
                poster_renders[key] = clay_rgb

        metric_keys = ("silhouette_iou", "foreground_recall", "outside_alpha_pct", "canopy_gap_recall")
        avg = {
            k: round(float(np.mean([v[k] for v in per_view])), 6) if per_view else 0.0
            for k in metric_keys
        }
        split_reports[split_name] = {
            "num_views": len(per_view),
            **avg,
            "per_view": per_view,
        }

    del verts_t, faces_t, cn_t, fn_t
    if device.type == "cuda":
        torch.cuda.empty_cache()

    _, _, _, topo = _extract_edge_topology(faces, len(verts))
    return (
        {
            "name": name,
            "vertices_V": int(len(verts)),
            "faces_F": int(len(faces)),
            "topology": topo,
            "splits": split_reports,
        },
        poster_renders,
    )


# ---------------------------------------------------------------------------
# Part 3: GLB Export & 4x4 A/B/C Clay Comparison Poster
# ---------------------------------------------------------------------------

def _export_yup_clay_glb(
    verts_zup: np.ndarray,
    faces: np.ndarray,
    vert_normals_zup: np.ndarray,
    glb_path: Path,
) -> dict[str, Any]:
    """Export Y-up (y_min = 0) welded Clay GLB via trimesh."""
    verts_yup = (verts_zup @ R_ZUP_TO_YUP.T).astype(np.float32)
    y_shift = float(verts_yup[:, 1].min()) if len(verts_yup) > 0 else 0.0
    verts_yup[:, 1] -= y_shift
    vn_yup = _safe_unit_normals_np(vert_normals_zup @ R_ZUP_TO_YUP.T)

    material = trimesh.visual.material.PBRMaterial(
        name="StudioClay",
        baseColorFactor=[214, 200, 184, 255],
        metallicFactor=0.0,
        roughnessFactor=0.58,
    )
    visual = trimesh.visual.TextureVisuals(material=material)
    mesh = trimesh.Trimesh(
        vertices=verts_yup,
        faces=faces,
        vertex_normals=vn_yup,
        visual=visual,
        process=False,
    )
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(glb_path), file_type="glb")

    bmin = verts_yup.min(axis=0).tolist() if len(verts_yup) else [0.0, 0.0, 0.0]
    bmax = verts_yup.max(axis=0).tolist() if len(verts_yup) else [0.0, 0.0, 0.0]
    return {
        "glb_path": str(glb_path),
        "glb_bytes": int(glb_path.stat().st_size),
        "y_shift_applied": round(y_shift, 6),
        "bbox_yup_min": [round(float(x), 5) for x in bmin],
        "bbox_yup_max": [round(float(x), 5) for x in bmax],
    }


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/consolab.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _build_clay_ab_poster(
    poster_path: Path,
    row_specs: list[dict[str, Any]],
    gt_cache: dict[str, tuple[np.ndarray, np.ndarray]],
    renders_tsdf: dict[str, np.ndarray],
    renders_mt: dict[str, np.ndarray],
    renders_dca: dict[str, np.ndarray],
    audit: dict[str, Any],
) -> None:
    """
    Build 4x4 A/B/C Clay Audit Poster:
      - 4 rows: 2 whole views + 2 holdout closeups
      - 4 cols: GT RGBA | Old TSDF Clay | Raw MT Clay | Proposed MT+DCA Clay
      - Top summary banner with A/B/C metrics, Paper 3 DCA checks & gate status.
    """
    tile = 384
    gap = 10
    col_hdr_h = 30
    row_hdr_h = 26
    banner_h = 118

    n_rows = len(row_specs)
    n_cols = 4
    W_canvas = n_cols * tile + (n_cols + 1) * gap
    H_canvas = banner_h + col_hdr_h + n_rows * (tile + row_hdr_h + gap) + gap

    canvas = Image.new("RGB", (W_canvas, H_canvas), (15, 19, 26))
    draw = ImageDraw.Draw(canvas)
    font_title = _load_font(20)
    font_sub = _load_font(14)
    font_sm = _load_font(13)

    # Top metrics banner
    gate_ok = bool(audit["clay_gate_passed"])
    badge_col = (28, 168, 92) if gate_ok else (210, 62, 62)
    draw.rectangle([0, 0, W_canvas, banner_h - 4], fill=(22, 27, 38))
    draw.rectangle([W_canvas - 210, 14, W_canvas - 16, 52], fill=badge_col)
    draw.text(
        (W_canvas - 196, 23),
        "CLAY GATE: PASS" if gate_ok else "CLAY GATE: FAIL",
        fill=(255, 255, 255),
        font=font_title,
    )

    m_tsdf = audit["meshes"]["tsdf_baseline"]["splits"]
    m_raw = audit["meshes"]["mt_raw"]["splits"]
    m_dca = audit["meshes"]["mt_dca"]["splits"]
    dca_s = audit["dca_summary"]
    topo_s = audit["topology"]

    draw.text(
        (16, 12),
        "Stage 3.2 Paper 3 3D Mesh Normal-Crease DCA + Quantitative Clay Geometry Audit (A / B / C)",
        fill=(238, 243, 252),
        font=font_title,
    )
    line1 = (
        f"Whole-12 IoU: TSDF {m_tsdf['whole_12']['silhouette_iou']:.4f} | "
        f"Raw MT {m_raw['whole_12']['silhouette_iou']:.4f} | "
        f"MT+DCA {m_dca['whole_12']['silhouette_iou']:.4f}    ||    "
        f"Holdout-2 IoU/Rec: TSDF {m_tsdf['holdout_closeups_2']['silhouette_iou']:.4f}/{m_tsdf['holdout_closeups_2']['foreground_recall']:.4f} | "
        f"Raw MT {m_raw['holdout_closeups_2']['silhouette_iou']:.4f}/{m_raw['holdout_closeups_2']['foreground_recall']:.4f} | "
        f"MT+DCA {m_dca['holdout_closeups_2']['silhouette_iou']:.4f}/{m_dca['holdout_closeups_2']['foreground_recall']:.4f}"
    )
    line2 = (
        f"Canopy Gap Recall (Whole/Holdout): "
        f"TSDF {m_tsdf['whole_12']['canopy_gap_recall']:.3f}/{m_tsdf['holdout_closeups_2']['canopy_gap_recall']:.3f} | "
        f"Raw MT {m_raw['whole_12']['canopy_gap_recall']:.3f}/{m_raw['holdout_closeups_2']['canopy_gap_recall']:.3f} | "
        f"MT+DCA {m_dca['whole_12']['canopy_gap_recall']:.3f}/{m_dca['holdout_closeups_2']['canopy_gap_recall']:.3f}    ||    "
        f"Out-Alpha% (Holdout): TSDF {m_tsdf['holdout_closeups_2']['outside_alpha_pct']:.2f}% | "
        f"Raw MT {m_raw['holdout_closeups_2']['outside_alpha_pct']:.2f}% | "
        f"MT+DCA {m_dca['holdout_closeups_2']['outside_alpha_pct']:.2f}%"
    )
    line3 = (
        f"Paper 3 DCA: DC_err={dca_s['dc_identity_error']:.2e} | "
        f"Monotonic={dca_s['dc_monotonic_verified']} | "
        f"Smooth Noise Drop={dca_s['smooth_noise_drop_pct']:.1f}% | "
        f"Crease Edges={dca_s['crease_edge_pct']:.1f}% | "
        f"F={topo_s['faces_F']:,} V={topo_s['verts_V']:,} | "
        f"Open={topo_s['open_edges']} NonManifold={topo_s['non_manifold_edges']}"
    )
    draw.text((16, 44), line1, fill=(195, 214, 240), font=font_sub)
    draw.text((16, 67), line2, fill=(176, 224, 198), font=font_sub)
    draw.text((16, 90), line3, fill=(232, 212, 165), font=font_sub)

    col_titles = [
        "GT RGBA (Reference)",
        "A: Old TSDF Baseline (Clay)",
        "B: Raw MT Mesh (Clay)",
        "C: Proposed MT + Paper 3 DCA (Clay)",
    ]
    for c, title in enumerate(col_titles):
        x = gap + c * (tile + gap)
        draw.text((x + 6, banner_h + 6), title, fill=(230, 236, 245), font=font_sub)

    def _lookup_view_metric(mesh_key: str, split_name: str, view_name: str) -> dict[str, float] | None:
        for item in audit["meshes"][mesh_key]["splits"][split_name]["per_view"]:
            if item["view"] == view_name:
                return item
        return None

    y_cur = banner_h + col_hdr_h
    for spec in row_specs:
        key = spec["key"]
        split_name = spec["split"]
        view_name = spec["view"]
        row_label = spec["label"]

        gt_rgb, _ = gt_cache[key]
        tiles = [
            gt_rgb,
            renders_tsdf[key],
            renders_mt[key],
            renders_dca[key],
        ]
        m_keys = [None, "tsdf_baseline", "mt_raw", "mt_dca"]

        for c in range(n_cols):
            x = gap + c * (tile + gap)
            mk = m_keys[c]
            if mk is None:
                cap = f"{row_label} ({view_name})"
            else:
                vm = _lookup_view_metric(mk, split_name, view_name)
                if vm is not None:
                    cap = (
                        f"IoU {vm['silhouette_iou']:.3f} | Rec {vm['foreground_recall']:.3f} | "
                        f"Gap {vm['canopy_gap_recall']:.3f} | Out {vm['outside_alpha_pct']:.1f}%"
                    )
                else:
                    cap = row_label
            draw.text((x + 4, y_cur + 5), cap, fill=(210, 218, 230), font=font_sm)
            im = Image.fromarray(tiles[c]).resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(im, (x, y_cur + row_hdr_h))
        y_cur += tile + row_hdr_h + gap

    poster_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(poster_path)


# ---------------------------------------------------------------------------
# Main Pipeline Runner
# ---------------------------------------------------------------------------

def run_stage3_dca_clay_audit(
    mt_raw_npz: Path,
    tsdf_npz: Path,
    splats_npz: Path,
    train_meta_json: Path,
    holdout_meta_json: Path,
    out_dir: Path,
    device: str = "cuda",
    outer_dca_iters: int = 12,
    qem_max_faces: int = 180_000,
) -> dict[str, Any]:
    """Execute Part 1 (Paper 3 DCA), Part 2 (A/B/C Clay Audit), and Part 3 (Outputs)."""
    t_total0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = _resolve_device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # ---- Load inputs & calibrated camera splits ----
    t0 = time.perf_counter()
    verts_mt_raw, faces_mt_raw = _load_mesh_npz(mt_raw_npz)
    z_base_mt_hint = _load_optional_z_base_npz(mt_raw_npz)
    verts_mt, faces_mt, dropped_mt = _sanitize_input_mesh(verts_mt_raw, faces_mt_raw)

    verts_tsdf_raw, faces_tsdf_raw = _load_mesh_npz(tsdf_npz)
    verts_tsdf, faces_tsdf, dropped_tsdf = _sanitize_input_mesh(verts_tsdf_raw, faces_tsdf_raw)

    splats = _load_splats_npz(splats_npz)
    splat_xyz = splats["xyz"]
    splat_conf = splats["conf_tilde"]
    splat_scales = splats.get("scales", None)

    train_frames = _load_camera_frames(train_meta_json)
    holdout_all = _load_camera_frames(holdout_meta_json)

    whole_frames = [f for f in train_frames if f["is_holdout"] is None]
    train_close_frames = [f for f in train_frames if f["is_holdout"] is False]
    holdout_close_frames = [f for f in holdout_all if f["is_holdout"] is True]

    if not whole_frames:
        whole_frames = [f for f in train_frames if f["width"] <= 512]
    if not train_close_frames:
        train_close_frames = [f for f in train_frames if f not in whole_frames]
    if not holdout_close_frames:
        raise ValueError(f"No holdout views (is_holdout=true) found in {holdout_meta_json}")

    splits: dict[str, list[dict[str, Any]]] = {
        "whole_12": whole_frames,
        "train_closeups_6": train_close_frames,
        "holdout_closeups_2": holdout_close_frames,
    }
    t_load = time.perf_counter() - t0

    # ---- PART 1: Paper 3 3D Mesh Normal-Crease DCA on MT Raw Mesh ----
    t1 = time.perf_counter()
    V_cnt = int(len(verts_mt))
    F_cnt = int(len(faces_mt))
    edges, fa_pairs, boundary_verts, topo_in = _extract_edge_topology(faces_mt, V_cnt)
    M_cnt = int(len(edges))

    w_vert_splat, w_face_splat, conf_stats = _compute_adaptive_confidence_from_splats(
        verts=verts_mt,
        faces=faces_mt,
        splat_xyz=splat_xyz,
        splat_conf=splat_conf,
        splat_scales=splat_scales,
    )
    edge_len_np, col_pairs_np, col_w_np = build_collinear_edge_graph(
        verts_mt, edges, cos_thresh=0.80
    )
    fn_raw_np, _ = _compute_face_normals_np(verts_mt, faces_mt)
    thin_boost_np, v_local_len_np = _compute_thin_curvature_fidelity_boost(
        n_verts=V_cnt,
        edges=edges,
        fa_pairs=fa_pairs,
        edge_len_np=edge_len_np,
        face_normals_raw=fn_raw_np,
    )
    t_graph = time.perf_counter() - t1

    # GPU Paper 3 DCA with Section 8 edge-length normalization
    t2 = time.perf_counter()
    V0_t = torch.from_numpy(verts_mt.copy()).to(dev)
    F_t = torch.from_numpy(faces_mt.astype(np.int64)).to(dev)
    fp_t = torch.from_numpy(fa_pairs[:, 0].astype(np.int64)).to(dev) if M_cnt > 0 else torch.zeros((0,), dtype=torch.long, device=dev)
    fm_t = torch.from_numpy(fa_pairs[:, 1].astype(np.int64)).to(dev) if M_cnt > 0 else torch.zeros((0,), dtype=torch.long, device=dev)

    v10_t = V0_t[F_t[:, 1]] - V0_t[F_t[:, 0]]
    v20_t = V0_t[F_t[:, 2]] - V0_t[F_t[:, 0]]
    cross_t = torch.cross(v10_t, v20_t, dim=-1)
    dbl_area_raw_t = torch.norm(cross_t, dim=-1)
    dbl_area_t = dbl_area_raw_t.clamp(min=1e-10)
    face_areas_t = 0.5 * dbl_area_t
    fallback_n_t = torch.zeros_like(cross_t)
    fallback_n_t[:, 2] = 1.0
    N0_raw_t = torch.where(
        (dbl_area_raw_t > 1e-10)[:, None],
        cross_t / dbl_area_t[:, None],
        fallback_n_t,
    )

    mean_area = max(float(face_areas_t.mean().item()), 1e-12)
    face_areas_norm = face_areas_t / mean_area
    if M_cnt > 0:
        med_len = max(float(np.median(edge_len_np)), 1e-12)
        edge_len_norm = torch.from_numpy(
            np.ascontiguousarray(edge_len_np / med_len, dtype=np.float32)
        ).to(dev)
    else:
        med_len = 1.0
        edge_len_norm = torch.zeros((0,), dtype=torch.float32, device=dev)

    w_fid_t = torch.from_numpy(w_face_splat.copy()).to(dev)
    col_e1_t = torch.from_numpy(np.ascontiguousarray(col_pairs_np[:, 0], dtype=np.int64)).to(dev)
    col_e2_t = torch.from_numpy(np.ascontiguousarray(col_pairs_np[:, 1], dtype=np.int64)).to(dev)
    col_w_raw_t = torch.from_numpy(np.ascontiguousarray(col_w_np, dtype=np.float32)).to(dev)

    w_edge_sec8, s_e_sec8, col_w_sec8, sec8_stats = _compute_edge_length_normalized_weights(
        edge_len_norm=edge_len_norm,
        face_areas_norm=face_areas_norm,
        f_plus=fp_t,
        f_minus=fm_t,
        col_e1=col_e1_t,
        col_e2=col_e2_t,
        col_w=col_w_raw_t,
        s_e_base=0.42,
    )

    N0_guided_t = compute_multi_ring_guided_normals(
        N0_raw_t, face_areas_norm, fp_t, fm_t, n_passes=2, sigma_cos=0.13
    )

    dca_params = {
        "s_e_base": 0.42,
        "lam": 4.60,
        "beta": 3.90,
        "eta": 0.40,
        "gamma": 0.30,
        "huber_delta": 0.22,
        "outer_dca_iters": int(outer_dca_iters),
        "guided_rings": 2,
        "sigma_cos_guided": 0.13,
        "edge_length_normalized_sec8": True,
    }
    N_star_t, z_star_t, dca_diag = solve_paper3_dca_normals_and_creases_gpu(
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
        lam=dca_params["lam"],
        beta=dca_params["beta"],
        eta=dca_params["eta"],
        gamma=dca_params["gamma"],
        huber_delta=dca_params["huber_delta"],
        outer_dca_iters=dca_params["outer_dca_iters"],
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_dca = time.perf_counter() - t2

    del v10_t, v20_t, cross_t, dbl_area_raw_t, dbl_area_t, face_areas_t, fallback_n_t, N0_raw_t, N0_guided_t
    del edge_len_norm, w_edge_sec8, s_e_sec8, col_w_raw_t, col_w_sec8, w_fid_t, col_e1_t, col_e2_t

    # Multi-Pass Vertex Integration + 2 Gentle Edge-Locked Taubin Passes + Flat Base Cap Snap
    t3 = time.perf_counter()
    w_vert_pcg = (w_vert_splat * thin_boost_np).astype(np.float32)
    w_vert_t = torch.from_numpy(w_vert_pcg).to(dev)
    thin_boost_t = torch.from_numpy(thin_boost_np).to(dev)
    v_loc_len_t = torch.from_numpy(v_local_len_np).to(dev)

    vert_int_diag: dict[str, Any] = {}
    V_snapped_t = optimize_vertices_from_dca_normals_gpu(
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
        max_cum_edge_frac=0.50,
        n_outer_passes=4,
        f_plus=fp_t,
        f_minus=fm_t,
        z_star=z_star_t,
        diag_out=vert_int_diag,
    )
    edges_t = torch.from_numpy(edges.astype(np.int64)).to(dev) if M_cnt > 0 else torch.zeros((0, 2), dtype=torch.long, device=dev)
    bverts_t = torch.from_numpy(boundary_verts).to(dev)

    V_taubin_t, taubin_max_disp = apply_gentle_edge_locked_taubin_gpu(
        V_in=V_snapped_t,
        fa_edges_t=edges_t,
        z_star_t=z_star_t,
        w_vert_data=w_vert_t,
        v_local_edge_len=v_loc_len_t,
        boundary_verts_t=bverts_t,
        crease_lock_thresh=0.50,
        n_iters=2,
        lam_tb=0.22,
        mu_tb=-0.228,
        faces_t=F_t,
        f_plus_t=fp_t,
        f_minus_t=fm_t,
        V_ref_t=V0_t,
    )
    V_star_t, z_star_t, base_cap_info = _snap_flat_trunk_base_cap_gpu(
        V_in=V_taubin_t,
        faces=F_t,
        fa_pairs_np=fa_pairs,
        z_star_t=z_star_t,
        z_base_hint=z_base_mt_hint,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    verts_after_raw = V_star_t.cpu().numpy().astype(np.float32)
    z_edge_pre_qem = z_star_t.cpu().numpy().astype(np.float32)
    N_star_np = N_star_t.cpu().numpy().astype(np.float32)

    del V0_t, F_t, fp_t, fm_t, face_areas_norm, w_vert_t, thin_boost_t, v_loc_len_t, V_snapped_t, V_taubin_t, edges_t, bverts_t, V_star_t, z_star_t, N_star_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    verts_dca_pre, repaired_tris = _guard_nondegenerate_vertices(verts_mt, verts_after_raw, faces_mt)
    dca_quality = _compute_dca_quality_stats(
        verts_before=verts_mt,
        verts_after=verts_dca_pre,
        faces_before=faces_mt,
        faces_after=faces_mt,
        fa_pairs_before=fa_pairs,
        z_star_before=z_edge_pre_qem,
        N_star=N_star_np,
    )

    # Conditional topology-safe QEM only if F > 180,000
    verts_final, faces_pre_wind, edges_final, fa_pairs_final, z_final, qem_info = (
        _optional_topology_safe_qem(
            verts=verts_dca_pre,
            faces=faces_mt,
            edges=edges,
            z_edge=z_edge_pre_qem,
            max_faces=int(qem_max_faces),
        )
    )
    t_vert = time.perf_counter() - t3

    # Re-verify outward winding against calibrated training cameras
    t4 = time.perf_counter()
    faces_final, mean_vis_dot, flipped_comps = _verify_and_orient_winding_against_cameras(
        verts=verts_final,
        faces=faces_pre_wind,
        poses=train_frames,
        device=dev,
        splat_xyz=splat_xyz,
    )
    edges_final, fa_pairs_final, _, topo_final = _extract_edge_topology(faces_final, len(verts_final))
    # Align crease_z length if winding check kept topology identical (always true since only winding flips)
    if len(z_final) != len(edges_final):
        z_final = np.zeros((len(edges_final),), dtype=np.float32)

    face_normals_final, _ = _compute_face_normals_np(verts_final, faces_final)
    vert_normals_final = _compute_vertex_normals_np(verts_final, faces_final)

    # Align Paper 3 DCA-solved piecewise-flat face normals N_star with final faces
    if qem_info.get("qem_applied", False) and len(faces_pre_wind) > 0 and len(faces_mt) > 0:
        fc_old = verts_dca_pre[faces_mt].mean(axis=1).astype(np.float32)
        fc_new = verts_final[faces_pre_wind].mean(axis=1).astype(np.float32)
        _, nn_f = cKDTree(fc_old).query(fc_new, k=1, workers=-1)
        dca_face_normals_final = _safe_unit_normals_np(N_star_np[nn_f])
    elif len(faces_final) == len(N_star_np):
        dca_face_normals_final = _safe_unit_normals_np(N_star_np)
    else:
        dca_face_normals_final = face_normals_final.copy()

    if len(faces_final) == len(faces_pre_wind) and len(faces_final) > 0:
        flipped_face_mask = (faces_final[:, 1] == faces_pre_wind[:, 2]) & (
            faces_final[:, 2] == faces_pre_wind[:, 1]
        )
        if np.any(flipped_face_mask):
            dca_face_normals_final[flipped_face_mask] *= -1.0

    if base_cap_info.get("base_cap_z") is not None and len(faces_final) > 0:
        z_base_val = float(base_cap_info["base_cap_z"])
        fc_z_final = verts_final[faces_final, 2].mean(axis=1)
        all_v_on_base = np.all(np.abs(verts_final[faces_final, 2] - z_base_val) <= 1e-3, axis=1)
        is_base_cap_face = all_v_on_base | (
            (fc_z_final <= z_base_val + 1e-3) & (face_normals_final[:, 2] < -0.5)
        )
        if np.any(is_base_cap_face):
            dca_face_normals_final[is_base_cap_face] = np.array([0.0, 0.0, -1.0], dtype=np.float32)

    dca_face_normals_final = np.ascontiguousarray(
        _safe_unit_normals_np(dca_face_normals_final), dtype=np.float32
    )
    t_wind = time.perf_counter() - t4

    # ---- PART 2: Quantitative Clay Audit (A: TSDF vs B: Raw MT vs C: MT+DCA) ----
    t5 = time.perf_counter()

    # Load GT RGBA images once into cache
    gt_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split_name, frames in splits.items():
        for pose in frames:
            key = f"{split_name}::{pose['name']}"
            im = Image.open(pose["image_path"]).convert("RGBA")
            if im.size != (pose["width"], pose["height"]):
                im = im.resize((pose["width"], pose["height"]), Image.Resampling.LANCZOS)
            bg = Image.new("RGBA", im.size, (23, 28, 36, 255))
            bg.alpha_composite(im)
            gt_rgb = np.asarray(bg.convert("RGB"), dtype=np.uint8)
            gt_alpha = np.asarray(im.getchannel("A"), dtype=np.float32) / 255.0
            gt_cache[key] = (gt_rgb, gt_alpha)

    # Select 4 poster rows: 2 whole views (idx 0 & 6, matching compare_refinement.py) + 2 holdout closeups
    whole_idx_a = 0
    whole_idx_b = min(6, len(whole_frames) - 1) if len(whole_frames) > 1 else 0
    row_specs: list[dict[str, Any]] = [
        {
            "key": f"whole_12::{whole_frames[whole_idx_a]['name']}",
            "split": "whole_12",
            "view": whole_frames[whole_idx_a]["name"],
            "label": "Whole View 1",
        },
    ]
    if len(whole_frames) > 1:
        row_specs.append(
            {
                "key": f"whole_12::{whole_frames[whole_idx_b]['name']}",
                "split": "whole_12",
                "view": whole_frames[whole_idx_b]["name"],
                "label": "Whole View 2",
            }
        )
    for hi, hf in enumerate(holdout_close_frames[:2]):
        row_specs.append(
            {
                "key": f"holdout_closeups_2::{hf['name']}",
                "split": "holdout_closeups_2",
                "view": hf["name"],
                "label": f"Holdout Closeup {hi + 1}",
            }
        )
    poster_keys = {r["key"] for r in row_specs}

    # Prepare normals for each mesh (A: TSDF smooth, B: Raw MT smooth, C: MT+DCA crease-split)
    fn_tsdf, _ = _compute_face_normals_np(verts_tsdf, faces_tsdf)
    vn_tsdf = _compute_vertex_normals_np(verts_tsdf, faces_tsdf)
    cn_tsdf = vn_tsdf[faces_tsdf]

    fn_mt_raw, _ = _compute_face_normals_np(verts_mt, faces_mt)
    vn_mt_raw = _compute_vertex_normals_np(verts_mt, faces_mt)
    cn_mt_raw = vn_mt_raw[faces_mt]

    cn_dca = _build_hard_edge_split_normals(
        verts=verts_final,
        faces=faces_final,
        fa_pairs=fa_pairs_final,
        z_edge=z_final,
        crease_thresh=0.50,
    )

    rep_tsdf, renders_tsdf = _evaluate_mesh_across_splits(
        name="tsdf_baseline",
        verts=verts_tsdf,
        faces=faces_tsdf,
        corner_normals=cn_tsdf,
        face_normals=fn_tsdf,
        splits=splits,
        gt_cache=gt_cache,
        poster_keys=poster_keys,
        device=dev,
        flat_blend=0.14,
    )
    rep_mt, renders_mt = _evaluate_mesh_across_splits(
        name="mt_raw",
        verts=verts_mt,
        faces=faces_mt,
        corner_normals=cn_mt_raw,
        face_normals=fn_mt_raw,
        splits=splits,
        gt_cache=gt_cache,
        poster_keys=poster_keys,
        device=dev,
        flat_blend=0.14,
    )
    rep_dca, renders_dca = _evaluate_mesh_across_splits(
        name="mt_dca",
        verts=verts_final,
        faces=faces_final,
        corner_normals=cn_dca,
        face_normals=face_normals_final,
        splits=splits,
        gt_cache=gt_cache,
        poster_keys=poster_keys,
        device=dev,
        flat_blend=0.06,
    )
    t_audit = time.perf_counter() - t5

    # Gate evaluation
    whole_iou = float(rep_dca["splits"]["whole_12"]["silhouette_iou"])
    holdout_iou = float(rep_dca["splits"]["holdout_closeups_2"]["silhouette_iou"])
    holdout_recall = float(rep_dca["splits"]["holdout_closeups_2"]["foreground_recall"])
    dc_monotonic_verified = bool(dca_diag["dc_monotonic_verified"])
    non_manifold_edges = int(topo_final["non_manifold_edges"])

    clay_gate_passed = bool(
        whole_iou >= 0.90
        and holdout_iou >= 0.88
        and holdout_recall >= 0.88
        and dc_monotonic_verified
        and non_manifold_edges == 0
    )

    # ---- PART 3: Save NPZ, Y-up GLB, JSON Audit & 4x4 Poster ----
    t6 = time.perf_counter()
    npz_out = out_dir / "s3_03_clay_dca_mesh.npz"
    glb_out = out_dir / "s3_03_clay_dca.glb"
    audit_out = out_dir / "s3_03_clay_audit.json"
    poster_out = out_dir / "s3_03_clay_ab_poster.png"

    np.savez_compressed(
        npz_out,
        verts=verts_final.astype(np.float32),
        faces=faces_final.astype(np.int32),
        vert_normals=vert_normals_final.astype(np.float32),
        face_normals=face_normals_final.astype(np.float32),
        dca_face_normals=dca_face_normals_final.astype(np.float32),
        crease_z=z_final.astype(np.float32),
        crease_edges=edges_final.astype(np.int32),
    )

    glb_info = _export_yup_clay_glb(
        verts_zup=verts_final,
        faces=faces_final,
        vert_normals_zup=vert_normals_final,
        glb_path=glb_out,
    )

    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 2)
        if dev.type == "cuda"
        else 0.0
    )

    def _split_deltas(a: dict[str, Any], b: dict[str, Any]) -> dict[str, dict[str, float]]:
        out_d: dict[str, dict[str, float]] = {}
        for sk in ("whole_12", "train_closeups_6", "holdout_closeups_2"):
            out_d[sk] = {
                mk: round(float(a["splits"][sk][mk] - b["splits"][sk][mk]), 6)
                for mk in ("silhouette_iou", "foreground_recall", "outside_alpha_pct", "canopy_gap_recall")
            }
        return out_d

    t_save_pre_poster = time.perf_counter() - t6
    total_s = time.perf_counter() - t_total0

    audit: dict[str, Any] = {
        "stage": "Stage 3.2 Paper 3 3D Mesh Normal-Crease DCA + Quantitative Clay Audit",
        "device": str(dev),
        "clay_gate_passed": clay_gate_passed,
        "gate_checks": {
            "whole_iou": whole_iou,
            "whole_iou_target": 0.90,
            "holdout_iou": holdout_iou,
            "holdout_iou_target": 0.88,
            "holdout_recall": holdout_recall,
            "holdout_recall_target": 0.88,
            "dc_monotonic_verified": dc_monotonic_verified,
            "non_manifold_edges": non_manifold_edges,
        },
        "inputs": {
            "mt_raw_npz": str(mt_raw_npz),
            "tsdf_npz": str(tsdf_npz),
            "splats_npz": str(splats_npz),
            "train_meta": str(train_meta_json),
            "holdout_meta": str(holdout_meta_json),
            "dropped_degenerate_mt": dropped_mt,
            "dropped_degenerate_tsdf": dropped_tsdf,
        },
        "topology": {
            "verts_V": int(len(verts_final)),
            "faces_F": int(len(faces_final)),
            "interior_edges_E": int(len(edges_final)),
            "open_edges": int(topo_final["open_edges"]),
            "non_manifold_edges": int(topo_final["non_manifold_edges"]),
            "input_mt_topology": topo_in,
        },
        "dca_summary": {
            "params": dca_params,
            "section8_edge_norm": sec8_stats,
            "edge_length_median_world": round(float(med_len), 6),
            "collinear_pairs": int(len(col_pairs_np)),
            "confidence_stats": conf_stats,
            "dc_identity_error": dca_diag["dc_identity_error"],
            "max_dc_abs_err": dca_diag["max_dc_abs_err"],
            "max_dc_rel_err": dca_diag["max_dc_rel_err"],
            "dc_monotonic_verified": dca_diag["dc_monotonic_verified"],
            "outer_iters": dca_diag["outer_iters"],
            "energy_history": [round(float(x), 6) for x in dca_diag["energy_history"]],
            "repaired_near_degenerate_tris": repaired_tris,
            "vertex_integration_guard": vert_int_diag,
            "taubin_passes": 2,
            "taubin_crease_lock_thresh": 0.50,
            "taubin_max_disp_world": round(float(taubin_max_disp), 6),
            "base_cap_snapped_verts": int(base_cap_info["base_cap_snapped_verts"]),
            "base_cap_z": base_cap_info["base_cap_z"],
            "base_cap_max_z_err": float(base_cap_info["base_cap_max_z_err"]),
            "base_cap_rim_crease_edges": int(base_cap_info["base_cap_rim_crease_edges"]),
            "base_cap_source": str(base_cap_info["base_cap_source"]),
            "winding_flipped_components": int(flipped_comps),
            "winding_mean_visible_dot": round(float(mean_vis_dot), 4),
            "qem": {k: v for k, v in qem_info.items() if k != "topology"},
            **dca_quality,
        },
        "meshes": {
            "tsdf_baseline": rep_tsdf,
            "mt_raw": rep_mt,
            "mt_dca": rep_dca,
        },
        "deltas": {
            "mt_dca_vs_tsdf": _split_deltas(rep_dca, rep_tsdf),
            "mt_dca_vs_mt_raw": _split_deltas(rep_dca, rep_mt),
        },
        "glb_export": glb_info,
        "peak_vram_mb": peak_vram_mb,
        "timings": {
            "load_s": round(t_load, 3),
            "graph_and_conf_s": round(t_graph, 3),
            "dca_solver_s": round(t_dca, 3),
            "vertex_taubin_qem_s": round(t_vert, 3),
            "winding_s": round(t_wind, 3),
            "clay_audit_s": round(t_audit, 3),
            "save_npz_glb_s": round(t_save_pre_poster, 3),
            "total_s": round(total_s, 3),
        },
        "outputs": {
            "clay_dca_mesh_npz": str(npz_out),
            "clay_dca_glb": str(glb_out),
            "clay_audit_json": str(audit_out),
            "clay_ab_poster_png": str(poster_out),
        },
    }

    _build_clay_ab_poster(
        poster_path=poster_out,
        row_specs=row_specs,
        gt_cache=gt_cache,
        renders_tsdf=renders_tsdf,
        renders_mt=renders_mt,
        renders_dca=renders_dca,
        audit=audit,
    )
    audit_out.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return audit


# ---------------------------------------------------------------------------
# Synthetic End-to-End Self-Test
# ---------------------------------------------------------------------------

def _make_uv_sphere(center: np.ndarray, radius: float, n_lat: int = 12, n_lon: int = 20) -> tuple[np.ndarray, np.ndarray]:
    verts = [[0.0, 0.0, radius]]
    for i in range(1, n_lat):
        phi = math.pi * float(i) / float(n_lat)
        z = radius * math.cos(phi)
        r = radius * math.sin(phi)
        for j in range(n_lon):
            th = 2.0 * math.pi * float(j) / float(n_lon)
            verts.append([r * math.cos(th), r * math.sin(th), z])
    verts.append([0.0, 0.0, -radius])
    v_arr = np.array(verts, dtype=np.float32) + center[None, :]
    bot = len(v_arr) - 1
    tris: list[list[int]] = []
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        tris.append([0, 1 + j, 1 + jn])
    for i in range(1, n_lat - 1):
        r0 = 1 + (i - 1) * n_lon
        r1 = 1 + i * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            tris.append([r0 + j, r1 + j, r1 + jn])
            tris.append([r0 + j, r1 + jn, r0 + jn])
    last_r = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        tris.append([last_r + j, bot, last_r + jn])
    return v_arr, np.array(tris, dtype=np.int32)


def _run_self_test(device: str = "cuda") -> int:
    """Run synthetic self-test verifying Paper 3 DCA, rasterizer, metrics, GLB, and poster."""
    t0 = time.perf_counter()
    dev = _resolve_device(device)
    rng = np.random.default_rng(42)

    # Synthetic multi-part tree-like shape: trunk + two foliage lobes with canopy gap between them
    v1, f1 = _make_uv_sphere(np.array([-0.55, 0.0, 1.35], dtype=np.float32), 0.45, 14, 24)
    v2, f2 = _make_uv_sphere(np.array([0.55, 0.0, 1.45], dtype=np.float32), 0.42, 14, 24)
    v3, f3 = _make_uv_sphere(np.array([0.0, 0.0, 0.45], dtype=np.float32), 0.28, 12, 20)
    verts_gt = np.vstack([v1, v2, v3]).astype(np.float32)
    faces_gt = np.vstack([f1, f2 + len(v1), f3 + len(v1) + len(v2)]).astype(np.int32)

    verts_mt = verts_gt + rng.normal(0.0, 0.008, size=verts_gt.shape).astype(np.float32)
    verts_tsdf = verts_gt * 1.07 + rng.normal(0.0, 0.012, size=verts_gt.shape).astype(np.float32)

    # Synthetic splats
    fc = verts_gt[faces_gt].mean(axis=1)
    splat_xyz = np.vstack([verts_gt, fc]).astype(np.float32)
    splat_conf = rng.uniform(0.4, 1.0, size=(len(splat_xyz),)).astype(np.float32)

    def _look_at_colmap(eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fwd = target - eye
        fwd = fwd / np.linalg.norm(fwd)
        up_w = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right = np.cross(fwd, up_w)
        right = right / np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd], axis=0).astype(np.float32)
        t = (-R @ eye).astype(np.float32)
        return R, t

    with tempfile.TemporaryDirectory(prefix="s3_03_selftest_") as tmp_s:
        tmp = Path(tmp_s)
        train_dir = tmp / "train"
        hold_dir = tmp / "hold"
        out_dir = tmp / "out"
        (train_dir / "images").mkdir(parents=True)
        (hold_dir / "images").mkdir(parents=True)

        gt_vt = torch.from_numpy(verts_gt).to(dev)
        gt_ft = torch.from_numpy(faces_gt.astype(np.int64)).to(dev)
        gt_fn, _ = _compute_face_normals_np(verts_gt, faces_gt)
        gt_vn = _compute_vertex_normals_np(verts_gt, faces_gt)
        gt_cnt = torch.from_numpy(gt_vn[faces_gt]).to(dev)
        gt_fnt = torch.from_numpy(gt_fn).to(dev)

        target = np.array([0.0, 0.0, 1.05], dtype=np.float32)
        train_frames = []
        for idx, az in enumerate(np.linspace(0, 315, 4)):
            rad = math.radians(float(az))
            eye = np.array([3.6 * math.sin(rad), -3.6 * math.cos(rad), 1.2], dtype=np.float32)
            R, t = _look_at_colmap(eye, target)
            pose = {
                "file_path": f"images/view_{idx:03d}.png",
                "view_index": idx,
                "width": 256,
                "height": 256,
                "fl_x": 310.0,
                "fl_y": 310.0,
                "cx": 128.0,
                "cy": 128.0,
                "w2c_colmap_R": R.tolist(),
                "w2c_colmap_t": t.tolist(),
            }
            rgb, alpha = rasterize_mesh_clay_cuda(
                gt_vt, gt_ft, gt_cnt, gt_fnt,
                {"width": 256, "height": 256, "fl_x": 310.0, "fl_y": 310.0, "cx": 128.0, "cy": 128.0, "R": R, "t": t},
                dev,
            )
            rgba = np.dstack([rgb, (alpha * 255.0).astype(np.uint8)])
            Image.fromarray(rgba, mode="RGBA").save(train_dir / pose["file_path"])
            train_frames.append(pose)

        for cidx, az in enumerate((25.0, 205.0)):
            rad = math.radians(az)
            eye = np.array([2.5 * math.sin(rad), -2.5 * math.cos(rad), 1.35], dtype=np.float32)
            R, t = _look_at_colmap(eye, target)
            pose = {
                "file_path": f"images/close_{cidx:02d}.png",
                "view_index": cidx,
                "is_holdout": False,
                "width": 256,
                "height": 256,
                "fl_x": 420.0,
                "fl_y": 420.0,
                "cx": 128.0,
                "cy": 128.0,
                "w2c_colmap_R": R.tolist(),
                "w2c_colmap_t": t.tolist(),
            }
            rgb, alpha = rasterize_mesh_clay_cuda(
                gt_vt, gt_ft, gt_cnt, gt_fnt,
                {"width": 256, "height": 256, "fl_x": 420.0, "fl_y": 420.0, "cx": 128.0, "cy": 128.0, "R": R, "t": t},
                dev,
            )
            rgba = np.dstack([rgb, (alpha * 255.0).astype(np.uint8)])
            Image.fromarray(rgba, mode="RGBA").save(train_dir / pose["file_path"])
            train_frames.append(pose)

        hold_frames = []
        for hidx, az in enumerate((15.0, 195.0)):
            rad = math.radians(az)
            eye = np.array([2.4 * math.sin(rad), -2.4 * math.cos(rad), 1.35], dtype=np.float32)
            R, t = _look_at_colmap(eye, target)
            pose = {
                "file_path": f"images/close_h{hidx}.png",
                "view_index": hidx,
                "is_holdout": True,
                "width": 256,
                "height": 256,
                "fl_x": 420.0,
                "fl_y": 420.0,
                "cx": 128.0,
                "cy": 128.0,
                "w2c_colmap_R": R.tolist(),
                "w2c_colmap_t": t.tolist(),
            }
            rgb, alpha = rasterize_mesh_clay_cuda(
                gt_vt, gt_ft, gt_cnt, gt_fnt,
                {"width": 256, "height": 256, "fl_x": 420.0, "fl_y": 420.0, "cx": 128.0, "cy": 128.0, "R": R, "t": t},
                dev,
            )
            rgba = np.dstack([rgb, (alpha * 255.0).astype(np.uint8)])
            Image.fromarray(rgba, mode="RGBA").save(hold_dir / pose["file_path"])
            hold_frames.append(pose)

        del gt_vt, gt_ft, gt_cnt, gt_fnt
        (train_dir / "cameras_meta.json").write_text(json.dumps({"frames": train_frames}), encoding="utf-8")
        (hold_dir / "cameras_meta.json").write_text(json.dumps({"frames": hold_frames}), encoding="utf-8")

        mt_p = tmp / "s3_02_mt_raw_mesh.npz"
        tsdf_p = tmp / "s3_02_tsdf_baseline_mesh.npz"
        sp_p = tmp / "s3_01_come_splats.npz"
        np.savez_compressed(mt_p, verts=verts_mt, faces=faces_gt)
        np.savez_compressed(tsdf_p, verts=verts_tsdf, faces=faces_gt)
        np.savez_compressed(sp_p, xyz=splat_xyz, conf_tilde=splat_conf)

        audit = run_stage3_dca_clay_audit(
            mt_raw_npz=mt_p,
            tsdf_npz=tsdf_p,
            splats_npz=sp_p,
            train_meta_json=train_dir / "cameras_meta.json",
            holdout_meta_json=hold_dir / "cameras_meta.json",
            out_dir=out_dir,
            device=device,
            outer_dca_iters=10,
        )

        # Verify all required outputs and invariants
        npz_path = Path(audit["outputs"]["clay_dca_mesh_npz"])
        glb_path = Path(audit["outputs"]["clay_dca_glb"])
        json_path = Path(audit["outputs"]["clay_audit_json"])
        poster_path = Path(audit["outputs"]["clay_ab_poster_png"])
        for p in (npz_path, glb_path, json_path, poster_path):
            assert p.is_file() and p.stat().st_size > 0, f"Missing or empty output: {p}"

        with np.load(npz_path, allow_pickle=False) as out_npz:
            for k in ("verts", "faces", "vert_normals", "face_normals", "dca_face_normals", "crease_z", "crease_edges"):
                assert k in out_npz, f"Missing NPZ key: {k}"
            assert out_npz["verts"].dtype == np.float32
            assert out_npz["faces"].dtype == np.int32
            assert out_npz["vert_normals"].dtype == np.float32
            assert out_npz["face_normals"].dtype == np.float32
            assert out_npz["dca_face_normals"].dtype == np.float32
            assert out_npz["dca_face_normals"].shape == (len(out_npz["faces"]), 3)
            assert np.all(np.isfinite(out_npz["dca_face_normals"]))
            dca_norms = np.linalg.norm(out_npz["dca_face_normals"], axis=1)
            assert np.allclose(dca_norms, 1.0, atol=1e-4)
            assert out_npz["crease_z"].dtype == np.float32
            assert out_npz["crease_edges"].dtype == np.int32

        assert audit["dca_summary"]["dc_identity_error"] < 1e-12
        assert audit["dca_summary"]["dc_monotonic_verified"] is True
        assert audit["topology"]["open_edges"] == 0
        assert audit["topology"]["non_manifold_edges"] == 0
        assert audit["clay_gate_passed"] is True, f"Expected synthetic gate pass, got {audit['gate_checks']}"
        assert abs(audit["glb_export"]["bbox_yup_min"][1]) < 1e-4, "GLB y_min != 0"
        assert audit["peak_vram_mb"] < 2048.0, f"VRAM exceeded 2 GB: {audit['peak_vram_mb']}"

        print(
            f"[Stage 3.2 Self-Test PASS] {time.perf_counter() - t0:.2f}s | "
            f"VRAM={audit['peak_vram_mb']:.1f}MB | DC_err={audit['dca_summary']['dc_identity_error']:.2e} | "
            f"smooth_drop={audit['dca_summary']['smooth_noise_drop_pct']:.1f}% | "
            f"whole_iou={audit['gate_checks']['whole_iou']:.4f} | "
            f"holdout_iou={audit['gate_checks']['holdout_iou']:.4f} | "
            f"gap_rec={audit['meshes']['mt_dca']['splits']['whole_12']['canopy_gap_recall']:.4f}",
            flush=True,
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 3.2 Paper 3 3D Mesh Normal-Crease DCA + Quantitative Clay Audit (A/B/C)."
    )
    parser.add_argument(
        "--mt-raw-npz",
        type=Path,
        default=DEFAULT_OUT_DIR / "s3_02_mt_raw_mesh.npz",
        help="Input raw Marching Tetrahedra mesh NPZ",
    )
    parser.add_argument(
        "--tsdf-npz",
        type=Path,
        default=DEFAULT_OUT_DIR / "s3_02_tsdf_baseline_mesh.npz",
        help="Input old TSDF baseline mesh NPZ",
    )
    parser.add_argument(
        "--splats-npz",
        type=Path,
        default=DEFAULT_OUT_DIR / "s3_01_come_splats.npz",
        help="Input COMe splats NPZ with conf_tilde",
    )
    parser.add_argument(
        "--train-meta",
        type=Path,
        default=DEFAULT_BASE_DIR / "refine_closeups" / "clean_colmap_scene" / "cameras_meta.json",
        help="Training cameras_meta.json (12 whole + 6 train closeups)",
    )
    parser.add_argument(
        "--holdout-meta",
        type=Path,
        default=DEFAULT_BASE_DIR / "refine_closeups" / "closeups" / "cameras_meta.json",
        help="Closeups cameras_meta.json containing holdout views close_03, close_07",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for s3_03_* artifacts",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Torch device (cuda or cpu)")
    parser.add_argument("--outer-iters", type=int, default=12, help="Outer DCA iterations (10-12)")
    parser.add_argument("--qem-max-faces", type=int, default=180_000, help="Apply QEM only if F > threshold")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic end-to-end verification")
    args = parser.parse_args()

    if args.self_test:
        return _run_self_test(device=args.device)

    audit = run_stage3_dca_clay_audit(
        mt_raw_npz=args.mt_raw_npz,
        tsdf_npz=args.tsdf_npz,
        splats_npz=args.splats_npz,
        train_meta_json=args.train_meta,
        holdout_meta_json=args.holdout_meta,
        out_dir=args.out_dir,
        device=args.device,
        outer_dca_iters=args.outer_iters,
        qem_max_faces=args.qem_max_faces,
    )
    summary = {
        "clay_gate_passed": audit["clay_gate_passed"],
        "gate_checks": audit["gate_checks"],
        "topology": audit["topology"],
        "dca_summary": {
            "dc_identity_error": audit["dca_summary"]["dc_identity_error"],
            "dc_monotonic_verified": audit["dca_summary"]["dc_monotonic_verified"],
            "crease_edge_pct": audit["dca_summary"]["crease_edge_pct"],
            "smooth_noise_drop_pct": audit["dca_summary"]["smooth_noise_drop_pct"],
            "qem": audit["dca_summary"]["qem"],
        },
        "peak_vram_mb": audit["peak_vram_mb"],
        "timings": audit["timings"],
        "outputs": audit["outputs"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
