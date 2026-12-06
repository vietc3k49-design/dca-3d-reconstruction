#!/usr/bin/env python3
"""Stage 3 v4 (Step 0): Standalone Mesh Benchmark, UV Audit, Handle Inspector & GT Evaluator.

Computes exact geometry, topology, dihedral/planar fragmentation, UV island,
topological handle (tree-cotree + Erickson-Whittlesey shortest non-trivial loop),
multi-view silhouette/boundary, and Sim(3) GT Chamfer/F-score/normal metrics.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra, minimum_spanning_tree
from scipy.spatial import cKDTree

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_STAGE3_DIR = SCRIPT_DIR.parent
DEFAULT_SCENE_DIR = DEFAULT_STAGE3_DIR.parent / "refine_closeups"


# ---------------------------------------------------------------------------
# JSON sanitization
# ---------------------------------------------------------------------------
def sanitize_json(obj: Any) -> Any:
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
        return [sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    return obj


# ---------------------------------------------------------------------------
# Mesh loading & welding
# ---------------------------------------------------------------------------
def load_trimesh_mesh(glb_path: Path):
    import trimesh

    loaded = trimesh.load(str(glb_path), force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError(f"No triangle meshes found in {glb_path}")
        loaded = trimesh.util.concatenate(meshes)
    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError(f"Unsupported trimesh object from {glb_path}: {type(loaded)}")
    return loaded


def weld_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    tol: float = 1e-7,
    crease_edges: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray, int]:
    """Weld duplicate vertices within `tol`. Preserves original indexing if already welded."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.shape[0] == 0 or f.shape[0] == 0:
        return v, f, crease_edges, np.arange(v.shape[0], dtype=np.int64), 0

    quant = np.round(v / tol).astype(np.int64)
    _, unique_idx, inv = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    n_merged = int(v.shape[0] - unique_idx.shape[0])
    if n_merged == 0:
        return v, f, crease_edges, np.arange(v.shape[0], dtype=np.int64), 0

    # Keep deterministic original order of first occurrence
    order = np.argsort(unique_idx)
    remap_order = np.empty_like(order)
    remap_order[order] = np.arange(order.shape[0], dtype=np.int64)
    new_idx = remap_order[inv]
    new_verts = v[unique_idx[order]]
    new_faces = new_idx[f]
    # Remove faces collapsed to repeated vertices after welding
    valid_f = (
        (new_faces[:, 0] != new_faces[:, 1])
        & (new_faces[:, 1] != new_faces[:, 2])
        & (new_faces[:, 2] != new_faces[:, 0])
    )
    new_faces = new_faces[valid_f]
    new_ce = None
    if crease_edges is not None:
        ce = np.asarray(crease_edges, dtype=np.int64)
        new_ce = new_idx[ce]
    return new_verts, new_faces, new_ce, new_idx, n_merged


# ---------------------------------------------------------------------------
# Topology & geometry helpers
# ---------------------------------------------------------------------------
def extract_edge_topology(faces: np.ndarray, n_verts: int) -> Dict[str, np.ndarray]:
    """Build exact undirected edge table from (F, 3) faces."""
    n_faces = int(faces.shape[0])
    if n_faces == 0:
        empty = np.zeros((0,), dtype=np.int64)
        return {
            "edges": np.zeros((0, 2), dtype=np.int64),
            "keys": empty,
            "f0": empty,
            "f1": empty,
            "counts": empty,
        }

    all_edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    u = np.minimum(all_edges[:, 0], all_edges[:, 1]).astype(np.int64)
    v = np.maximum(all_edges[:, 0], all_edges[:, 1]).astype(np.int64)
    stride = np.int64(max(n_verts, 1))
    keys = u * stride + v
    face_ids = np.tile(np.arange(n_faces, dtype=np.int64), 3)

    order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    sorted_fids = face_ids[order]

    unique_keys, first_idx, counts = np.unique(
        sorted_keys, return_index=True, return_counts=True
    )
    f0 = sorted_fids[first_idx]
    f1 = np.full(unique_keys.shape[0], -1, dtype=np.int64)
    has_second = counts >= 2
    f1[has_second] = sorted_fids[first_idx[has_second] + 1]

    edges = np.stack((unique_keys // stride, unique_keys % stride), axis=1).astype(np.int64)
    return {
        "edges": edges,
        "keys": unique_keys,
        "f0": f0,
        "f1": f1,
        "counts": counts.astype(np.int64),
    }


def compute_face_geometry(
    verts: np.ndarray, faces: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unit face normals (F, 3), face areas (F,), and mean-ratio quality q (F,)."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    e0 = v1 - v0
    e1 = v2 - v1
    e2 = v0 - v2
    cross = np.cross(e0, v2 - v0)
    cross_norm = np.linalg.norm(cross, axis=1)
    areas = 0.5 * cross_norm
    safe_n = np.where(cross_norm > 1e-15, cross_norm, 1.0)
    normals = np.where(cross_norm[:, None] > 1e-15, cross / safe_n[:, None], 0.0)

    denom = (
        np.einsum("ij,ij->i", e0, e0)
        + np.einsum("ij,ij->i", e1, e1)
        + np.einsum("ij,ij->i", e2, e2)
    )
    q = (4.0 * math.sqrt(3.0) * areas) / np.maximum(denom, 1e-30)
    q = np.clip(q, 0.0, 1.0)
    return normals, areas, q


def dihedral_angles_deg(normals: np.ndarray, f0: np.ndarray, f1: np.ndarray) -> np.ndarray:
    if f0.size == 0:
        return np.zeros((0,), dtype=np.float64)
    n0 = normals[f0]
    n1 = normals[f1]
    dots = np.einsum("ij,ij->i", n0, n1)
    cross_norm = np.linalg.norm(np.cross(n0, n1), axis=1)
    return np.degrees(np.arctan2(cross_norm, dots))


def summarize_dihedrals(angles_deg: np.ndarray) -> Dict[str, Any]:
    n = int(angles_deg.size)
    if n == 0:
        return {
            "n_edges": 0,
            "mean_deg": 0.0,
            "median_deg": 0.0,
            "p95_deg": 0.0,
            "rms_deg": 0.0,
            "bins_pct": {"lt_5": 0.0, "5_30": 0.0, "30_90": 0.0, "gt_90": 0.0},
            "bins_count": {"lt_5": 0, "5_30": 0, "30_90": 0, "gt_90": 0},
        }
    c_lt5 = int(np.count_nonzero(angles_deg < 5.0))
    c_5_30 = int(np.count_nonzero((angles_deg >= 5.0) & (angles_deg < 30.0)))
    c_30_90 = int(np.count_nonzero((angles_deg >= 30.0) & (angles_deg <= 90.0)))
    c_gt90 = int(np.count_nonzero(angles_deg > 90.0))
    inv_n = 100.0 / float(n)
    return {
        "n_edges": n,
        "mean_deg": round(float(np.mean(angles_deg)), 4),
        "median_deg": round(float(np.median(angles_deg)), 4),
        "p95_deg": round(float(np.percentile(angles_deg, 95.0)), 4),
        "rms_deg": round(float(np.sqrt(np.mean(angles_deg ** 2))), 4),
        "bins_pct": {
            "lt_5": round(c_lt5 * inv_n, 3),
            "5_30": round(c_5_30 * inv_n, 3),
            "30_90": round(c_30_90 * inv_n, 3),
            "gt_90": round(c_gt90 * inv_n, 3),
        },
        "bins_count": {
            "lt_5": c_lt5,
            "5_30": c_5_30,
            "30_90": c_30_90,
            "gt_90": c_gt90,
        },
    }


def compute_planar_fragmentation(
    n_faces: int,
    face_areas: np.ndarray,
    f0_int: np.ndarray,
    f1_int: np.ndarray,
    angles_deg: np.ndarray,
    threshold_deg: float,
) -> Dict[str, Any]:
    """Connected face components joined across interior edges with dihedral < threshold_deg."""
    if n_faces == 0:
        return {
            "threshold_deg": threshold_deg,
            "total_patches": 0,
            "n_patches_for_90pct_area": 0,
            "patches_ge_0_3pct_area": 0,
            "largest_patch_area_pct": 0.0,
        }
    keep = angles_deg < threshold_deg
    a = f0_int[keep]
    b = f1_int[keep]
    if a.size > 0:
        rows = np.concatenate((a, b))
        cols = np.concatenate((b, a))
        adj = coo_matrix(
            (np.ones(rows.size, dtype=np.int8), (rows, cols)),
            shape=(n_faces, n_faces),
        ).tocsr()
        n_patches, labels = connected_components(adj, directed=False)
    else:
        n_patches = n_faces
        labels = np.arange(n_faces, dtype=np.int64)

    patch_areas = np.bincount(labels, weights=face_areas, minlength=n_patches)
    total_area = float(patch_areas.sum())
    if total_area <= 1e-20:
        return {
            "threshold_deg": threshold_deg,
            "total_patches": int(n_patches),
            "n_patches_for_90pct_area": 0,
            "patches_ge_0_3pct_area": 0,
            "largest_patch_area_pct": 0.0,
        }
    order = np.argsort(patch_areas)[::-1]
    sorted_areas = patch_areas[order]
    cum_frac = np.cumsum(sorted_areas) / total_area
    n_90 = int(np.searchsorted(cum_frac, 0.90, side="left")) + 1
    n_90 = min(n_90, int(n_patches))
    ge_03 = int(np.count_nonzero(sorted_areas >= 0.003 * total_area))
    return {
        "threshold_deg": threshold_deg,
        "total_patches": int(n_patches),
        "n_patches_for_90pct_area": n_90,
        "patches_ge_0_3pct_area": ge_03,
        "largest_patch_area_pct": round(100.0 * float(sorted_areas[0]) / total_area, 3),
    }


def map_crease_z(
    unique_keys: np.ndarray,
    n_verts: int,
    crease_edges: Optional[np.ndarray],
    crease_z: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    if crease_z is None or unique_keys.size == 0:
        return None
    cz = np.asarray(crease_z, dtype=np.float64).reshape(-1)
    if crease_edges is None:
        if cz.shape[0] == unique_keys.shape[0]:
            return cz
        return None
    ce = np.asarray(crease_edges, dtype=np.int64)
    if ce.ndim != 2 or ce.shape[1] != 2 or ce.shape[0] != cz.shape[0]:
        return None
    stride = np.int64(max(n_verts, 1))
    cu = np.minimum(ce[:, 0], ce[:, 1])
    cv = np.maximum(ce[:, 0], ce[:, 1])
    ckeys = cu * stride + cv
    pos = np.searchsorted(unique_keys, ckeys)
    valid = (pos < unique_keys.shape[0]) & (
        unique_keys[np.minimum(pos, unique_keys.shape[0] - 1)] == ckeys
    )
    out = np.zeros(unique_keys.shape[0], dtype=np.float64)
    if np.any(valid):
        np.maximum.at(out, pos[valid], cz[valid])
    return out


def compute_geometry_metrics(
    verts: np.ndarray,
    faces: np.ndarray,
    dca_face_normals: Optional[np.ndarray] = None,
    crease_edges: Optional[np.ndarray] = None,
    crease_z: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Compute all required welded-mesh geometry, dihedral, and planar fragmentation metrics."""
    n_v = int(verts.shape[0])
    n_f = int(faces.shape[0])
    topo = extract_edge_topology(faces, n_v)
    edges = topo["edges"]
    counts = topo["counts"]
    f0 = topo["f0"]
    f1 = topo["f1"]
    n_e = int(edges.shape[0])

    open_edges = int(np.count_nonzero(counts == 1))
    non_manifold_edges = int(np.count_nonzero(counts > 2))

    # Connected components on vertex graph (only counting referenced vertices)
    if n_e > 0:
        rows = np.concatenate((edges[:, 0], edges[:, 1]))
        cols = np.concatenate((edges[:, 1], edges[:, 0]))
        v_adj = coo_matrix(
            (np.ones(rows.size, dtype=np.int8), (rows, cols)),
            shape=(n_v, n_v),
        ).tocsr()
        n_comp_all, v_comp_labels = connected_components(v_adj, directed=False)
        # Count components that actually contain faces
        face_comp = np.unique(v_comp_labels[faces[:, 0]]) if n_f > 0 else np.array([], dtype=np.int64)
        n_components = int(face_comp.size)
        unreferenced_verts = int(n_v - np.unique(faces).size)
    else:
        n_components = 0
        v_comp_labels = np.zeros((n_v,), dtype=np.int64)
        unreferenced_verts = n_v

    v_used = n_v - unreferenced_verts
    euler = int(v_used - n_e + n_f)
    is_closed_manifold = (open_edges == 0) and (non_manifold_edges == 0) and (n_f > 0)
    genus_float = float(n_components) - 0.5 * float(euler)
    genus: Any = int(round(genus_float)) if is_closed_manifold else round(genus_float, 4)

    face_normals, face_areas, q = compute_face_geometry(verts, faces)
    deg_1e12 = int(np.count_nonzero(face_areas < 1e-12))
    near_deg_1e10 = int(np.count_nonzero(face_areas < 1e-10))
    edge_lengths = np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1) if n_e > 0 else np.zeros((0,))

    bbox_min = verts.min(axis=0) if n_v > 0 else np.zeros(3)
    bbox_max = verts.max(axis=0) if n_v > 0 else np.zeros(3)
    bbox_diag = float(np.linalg.norm(bbox_max - bbox_min))

    # Interior manifold edges
    int_mask = counts == 2
    f0_int = f0[int_mask]
    f1_int = f1[int_mask]
    real_dihedrals = dihedral_angles_deg(face_normals, f0_int, f1_int)

    dca_dihedral_summary = None
    dca_dihedrals = None
    if dca_face_normals is not None:
        dn = np.asarray(dca_face_normals, dtype=np.float64)
        if dn.shape == (n_f, 3):
            dn_norm = np.linalg.norm(dn, axis=1, keepdims=True)
            dn_unit = np.where(dn_norm > 1e-15, dn / np.maximum(dn_norm, 1e-15), 0.0)
            dca_dihedrals = dihedral_angles_deg(dn_unit, f0_int, f1_int)
            dca_dihedral_summary = summarize_dihedrals(dca_dihedrals)

    # Rough planar fragmentation
    frag_15 = compute_planar_fragmentation(n_f, face_areas, f0_int, f1_int, real_dihedrals, 15.0)
    frag_10 = compute_planar_fragmentation(n_f, face_areas, f0_int, f1_int, real_dihedrals, 10.0)

    # Crease-split dihedral RMS
    crease_metrics = None
    mapped_cz = map_crease_z(topo["keys"], n_v, crease_edges, crease_z)
    if mapped_cz is not None:
        cz_int = mapped_cz[int_mask]
        smooth_m = cz_int < 0.5
        sharp_m = cz_int >= 0.5
        smooth_ang = real_dihedrals[smooth_m]
        sharp_ang = real_dihedrals[sharp_m]
        crease_metrics = {
            "n_smooth_edges": int(np.count_nonzero(smooth_m)),
            "n_sharp_edges": int(np.count_nonzero(sharp_m)),
            "smooth_dihedral_rms_deg": round(float(np.sqrt(np.mean(smooth_ang ** 2))), 4) if smooth_ang.size else 0.0,
            "smooth_dihedral_mean_deg": round(float(np.mean(smooth_ang)), 4) if smooth_ang.size else 0.0,
            "sharp_dihedral_rms_deg": round(float(np.sqrt(np.mean(sharp_ang ** 2))), 4) if sharp_ang.size else 0.0,
            "sharp_dihedral_mean_deg": round(float(np.mean(sharp_ang)), 4) if sharp_ang.size else 0.0,
        }
        if dca_dihedrals is not None:
            dca_sm = dca_dihedrals[smooth_m]
            dca_sh = dca_dihedrals[sharp_m]
            crease_metrics["dca_smooth_dihedral_rms_deg"] = (
                round(float(np.sqrt(np.mean(dca_sm ** 2))), 4) if dca_sm.size else 0.0
            )
            crease_metrics["dca_sharp_dihedral_rms_deg"] = (
                round(float(np.sqrt(np.mean(dca_sh ** 2))), 4) if dca_sh.size else 0.0
            )

    geom = {
        "V": v_used,
        "F": n_f,
        "E": n_e,
        "unreferenced_verts": unreferenced_verts,
        "open_edges": open_edges,
        "non_manifold_edges": non_manifold_edges,
        "n_components": n_components,
        "euler": euler,
        "genus": genus,
        "is_closed_manifold": is_closed_manifold,
        "bbox_diag": round(bbox_diag, 6),
        "total_area": round(float(face_areas.sum()), 6),
        "median_edge_len": round(float(np.median(edge_lengths)), 6) if edge_lengths.size else 0.0,
        "mean_edge_len": round(float(np.mean(edge_lengths)), 6) if edge_lengths.size else 0.0,
        "degenerate_faces_1e12": deg_1e12,
        "near_degenerate_1e10": near_deg_1e10,
        "tri_quality": {
            "mean": round(float(np.mean(q)), 5) if q.size else 0.0,
            "median": round(float(np.median(q)), 5) if q.size else 0.0,
            "frac_lt_0_3": round(float(np.mean(q < 0.3)), 5) if q.size else 0.0,
            "frac_lt_0_1": round(float(np.mean(q < 0.1)), 5) if q.size else 0.0,
            "pct_lt_0_3": round(100.0 * float(np.mean(q < 0.3)), 3) if q.size else 0.0,
            "pct_lt_0_1": round(100.0 * float(np.mean(q < 0.1)), 3) if q.size else 0.0,
        },
        "dihedral_real": summarize_dihedrals(real_dihedrals),
        "dihedral_dca": dca_dihedral_summary,
        "planar_fragmentation_15deg": frag_15,
        "planar_fragmentation_10deg": frag_10,
        "crease_dihedral": crease_metrics,
    }
    topo["edge_lengths"] = edge_lengths
    topo["v_comp_labels"] = v_comp_labels
    topo["face_normals"] = face_normals
    return geom, topo


# ---------------------------------------------------------------------------
# Topological handle inspector (Tree-Cotree + Erickson-Whittlesey shortest loop)
# ---------------------------------------------------------------------------
def _shortest_nontrivial_loop_at_source(
    source_v: int,
    n_v_sub: int,
    n_f_sub: int,
    primal_csr: csr_matrix,
    edges_sub: np.ndarray,
    edge_lens_sub: np.ndarray,
    f0_sub: np.ndarray,
    f1_sub: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """Find the exact shortest topologically non-trivial cycle passing through `source_v`.

    Uses Erickson & Whittlesey (2005):
    1. Shortest-path tree T_s from source_v via Dijkstra.
    2. Weight every non-tree edge e=(u,v) by L(e) = d[u] + d[v] + w(e).
    3. Dual MAXIMUM spanning tree T_s* on E \\ T_s.
    4. Leftover edges L_s = E \\ (T_s U T_s*) form the optimal homology basis based at s;
       the minimum-L(e) edge in L_s gives the exact shortest non-trivial loop through s.
    """
    dist, pred = dijkstra(
        primal_csr, directed=False, indices=source_v, return_predecessors=True
    )
    u = edges_sub[:, 0]
    v = edges_sub[:, 1]
    in_primal_tree = (pred[u] == v) | (pred[v] == u)
    non_tree_idx = np.flatnonzero(~in_primal_tree)
    if non_tree_idx.size == 0:
        return None

    # Compute loop lengths for all non-tree edges
    loop_lens = dist[u[non_tree_idx]] + dist[v[non_tree_idx]] + edge_lens_sub[non_tree_idx]
    finite_mask = np.isfinite(loop_lens)
    if not np.any(finite_mask):
        return None
    non_tree_idx = non_tree_idx[finite_mask]
    loop_lens = loop_lens[finite_mask]

    # Build dual graph on non-tree edges with negative weights so MST = Max Spanning Tree
    # Smaller (-loop_lens) corresponds to larger loop_lens, so MST picks largest loops first.
    df0 = f0_sub[non_tree_idx]
    df1 = f1_sub[non_tree_idx]
    # Pack dual edges; map each dual edge back to its primal edge index
    # Avoid duplicate dual edges (none on simple manifold mesh)
    dual_mat = coo_matrix(
        (-loop_lens, (df0, df1)), shape=(n_f_sub, n_f_sub)
    ).tocsr()
    cotree = minimum_spanning_tree(dual_mat).tocoo()
    # Mark edges in cotree by unordered face-pair key
    f_stride = np.int64(max(n_f_sub, 1))
    ct_a = np.minimum(cotree.row, cotree.col).astype(np.int64)
    ct_b = np.maximum(cotree.row, cotree.col).astype(np.int64)
    ct_keys = np.sort(ct_a * f_stride + ct_b)

    nt_a = np.minimum(df0, df1).astype(np.int64)
    nt_b = np.maximum(df0, df1).astype(np.int64)
    nt_keys = nt_a * f_stride + nt_b

    pos = np.searchsorted(ct_keys, nt_keys)
    in_cotree = (pos < ct_keys.size) & (ct_keys[np.minimum(pos, max(ct_keys.size - 1, 0))] == nt_keys)
    gen_local = np.flatnonzero(~in_cotree)
    if gen_local.size == 0:
        return None

    best_local = gen_local[int(np.argmin(loop_lens[gen_local]))]
    best_edge_idx = int(non_tree_idx[best_local])
    best_len = float(loop_lens[best_local])

    # Reconstruct vertex path along the shortest non-trivial loop
    def trace_to_root(node: int) -> List[int]:
        path = [int(node)]
        cur = int(node)
        steps = 0
        while cur != source_v and cur >= 0 and steps < n_v_sub:
            cur = int(pred[cur])
            if cur < 0:
                break
            path.append(cur)
            steps += 1
        return path

    p_u = trace_to_root(int(u[best_edge_idx]))
    p_v = trace_to_root(int(v[best_edge_idx]))
    # Trim common suffix after LCA (if any) to get the true simple cycle!
    while len(p_u) > 1 and len(p_v) > 1 and p_u[-2] == p_v[-2]:
        p_u.pop()
        p_v.pop()
    cycle_verts = p_u + p_v[-2::-1]
    n_cycle_edges = len(cycle_verts)
    return {
        "loop_len": best_len,
        "cycle_verts": cycle_verts,
        "n_edges": n_cycle_edges,
    }


def inspect_topological_handles(
    verts: np.ndarray,
    faces: np.ndarray,
    topo: Dict[str, np.ndarray],
    geom: Dict[str, Any],
    max_sites: int = 32,
) -> Dict[str, Any]:
    """Inspect topological handles (genus > 0) via tree-cotree + shortest non-trivial cycles."""
    genus = geom["genus"]
    median_edge = float(geom["median_edge_len"])
    micro_thresh = 2.5 * median_edge
    if not geom["is_closed_manifold"] or not isinstance(genus, int) or genus <= 0:
        return {
            "applicable": False,
            "reason": "genus <= 0" if geom["is_closed_manifold"] else "mesh is not a closed manifold",
            "genus": genus,
            "median_edge_len": round(median_edge, 6),
            "microscopic_threshold": round(micro_thresh, 6),
            "n_handles_inspected": 0,
            "n_microscopic": 0,
            "n_small_local": 0,
            "n_macroscopic": 0,
            "assessment": "no_handles" if (isinstance(genus, int) and genus == 0) else "open_or_non_manifold",
            "handles": [],
        }

    edges = topo["edges"]
    edge_lens = topo["edge_lengths"]
    f0 = topo["f0"]
    f1 = topo["f1"]
    v_comp_labels = topo["v_comp_labels"]

    # Process each connected component that has genus > 0
    face_comp_ids = v_comp_labels[faces[:, 0]]
    unique_comps = np.unique(face_comp_ids)

    inspected_loops: List[Dict[str, Any]] = []
    seen_cycle_sigs: set = set()

    for cid in unique_comps:
        c_faces_idx = np.flatnonzero(face_comp_ids == cid)
        c_faces_glob = faces[c_faces_idx]
        c_verts_glob = np.unique(c_faces_glob)
        n_vc = int(c_verts_glob.size)
        n_fc = int(c_faces_idx.size)
        # Subset edges belonging to this component
        e_mask = v_comp_labels[edges[:, 0]] == cid
        c_edges_glob = edges[e_mask]
        n_ec = int(c_edges_glob.shape[0])
        euler_c = n_vc - n_ec + n_fc
        g_c = int(round(1.0 - 0.5 * euler_c))
        if g_c <= 0:
            continue

        # Remap vertex & face indices locally
        v_map = np.full(verts.shape[0], -1, dtype=np.int64)
        v_map[c_verts_glob] = np.arange(n_vc, dtype=np.int64)
        f_map = np.full(faces.shape[0], -1, dtype=np.int64)
        f_map[c_faces_idx] = np.arange(n_fc, dtype=np.int64)

        edges_sub = v_map[c_edges_glob]
        lens_sub = edge_lens[e_mask]
        f0_sub = f_map[f0[e_mask]]
        f1_sub = f_map[f1[e_mask]]

        # Build primal CSR weighted by Euclidean edge length
        rows = np.concatenate((edges_sub[:, 0], edges_sub[:, 1]))
        cols = np.concatenate((edges_sub[:, 1], edges_sub[:, 0]))
        w = np.concatenate((lens_sub, lens_sub))
        primal_csr = coo_matrix((w, (rows, cols)), shape=(n_vc, n_vc)).tocsr()

        # Step 1: Initial tree-cotree from vertex 0 to locate all 2*g_c homology generator edges
        dist0, pred0 = dijkstra(primal_csr, directed=False, indices=0, return_predecessors=True)
        u0 = edges_sub[:, 0]
        v0 = edges_sub[:, 1]
        in_t0 = (pred0[u0] == v0) | (pred0[v0] == u0)
        nt0 = np.flatnonzero(~in_t0)
        l0 = dist0[u0[nt0]] + dist0[v0[nt0]] + lens_sub[nt0]
        dual0 = coo_matrix((-l0, (f0_sub[nt0], f1_sub[nt0])), shape=(n_fc, n_fc)).tocsr()
        ct0 = minimum_spanning_tree(dual0).tocoo()
        f_stride = np.int64(max(n_fc, 1))
        ct0_keys = np.sort(
            np.minimum(ct0.row, ct0.col).astype(np.int64) * f_stride
            + np.maximum(ct0.row, ct0.col).astype(np.int64)
        )
        nt0_keys = (
            np.minimum(f0_sub[nt0], f1_sub[nt0]).astype(np.int64) * f_stride
            + np.maximum(f0_sub[nt0], f1_sub[nt0]).astype(np.int64)
        )
        pos0 = np.searchsorted(ct0_keys, nt0_keys)
        in_ct0 = (pos0 < ct0_keys.size) & (
            ct0_keys[np.minimum(pos0, max(ct0_keys.size - 1, 0))] == nt0_keys
        )
        gen0_edges = nt0[np.flatnonzero(~in_ct0)]

        # Collect candidate generator vertices (deduplicated, sorted by initial loop length)
        gen0_order = np.argsort(l0[np.flatnonzero(~in_ct0)])
        gen0_edges = gen0_edges[gen0_order]

        candidate_verts: List[int] = []
        seen_v: set = set()
        for e_idx in gen0_edges:
            for endpoint in (int(edges_sub[e_idx, 0]), int(edges_sub[e_idx, 1])):
                if endpoint not in seen_v:
                    seen_v.add(endpoint)
                    candidate_verts.append(endpoint)
            if len(candidate_verts) >= max_sites:
                break

        # Step 2: Refine exact shortest non-trivial loop at each candidate handle site
        for sv in candidate_verts:
            res = _shortest_nontrivial_loop_at_source(
                sv, n_vc, n_fc, primal_csr, edges_sub, lens_sub, f0_sub, f1_sub
            )
            if res is None:
                continue
            cyc_glob = c_verts_glob[np.asarray(res["cycle_verts"], dtype=np.int64)]
            # Recompute true Euclidean cycle perimeter from actual simple cycle
            pts = verts[cyc_glob]
            true_len = float(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).sum())
            # Deduplicate identical cycles by frozenset of vertices (rounded centroid + length)
            centroid = pts.mean(axis=0)
            sig = (int(cyc_glob.min()), int(cyc_glob.size), round(true_len, 5))
            if sig in seen_cycle_sigs:
                continue
            seen_cycle_sigs.add(sig)

            ratio = true_len / max(median_edge, 1e-12)
            if true_len < micro_thresh:
                category = "microscopic"
            elif ratio < 10.0 or len(cyc_glob) <= 8:
                category = "small_local"
            else:
                category = "macroscopic"

            inspected_loops.append(
                {
                    "loop_len": round(true_len, 6),
                    "loop_over_median_edge": round(ratio, 3),
                    "n_edges": int(cyc_glob.size),
                    "category": category,
                    "centroid": [round(float(x), 5) for x in centroid],
                }
            )

    inspected_loops.sort(key=lambda d: d["loop_len"])
    n_micro = sum(1 for h in inspected_loops if h["category"] == "microscopic")
    n_small = sum(1 for h in inspected_loops if h["category"] == "small_local")
    n_macro = sum(1 for h in inspected_loops if h["category"] == "macroscopic")

    if not inspected_loops:
        assessment = "unresolved"
    elif n_micro > 0 and n_macro == 0:
        assessment = "all_microscopic_pinches"
    elif n_micro == 0 and n_small == 0:
        assessment = "macroscopic_canopy_or_branch_loops"
    elif n_macro > 0 and (n_micro > 0 or n_small > 0):
        assessment = "mixed_micro_and_macro_loops"
    else:
        assessment = "mostly_small_local_tunnels"

    lens_arr = np.array([h["loop_len"] for h in inspected_loops], dtype=np.float64)
    return {
        "applicable": True,
        "genus": genus,
        "median_edge_len": round(median_edge, 6),
        "microscopic_threshold": round(micro_thresh, 6),
        "n_handles_inspected": len(inspected_loops),
        "n_microscopic": n_micro,
        "n_small_local": n_small,
        "n_macroscopic": n_macro,
        "min_loop_len": round(float(lens_arr.min()), 6) if lens_arr.size else 0.0,
        "median_loop_len": round(float(np.median(lens_arr)), 6) if lens_arr.size else 0.0,
        "max_loop_len": round(float(lens_arr.max()), 6) if lens_arr.size else 0.0,
        "min_loop_over_median_edge": round(float(lens_arr.min() / max(median_edge, 1e-12)), 3) if lens_arr.size else 0.0,
        "median_loop_over_median_edge": round(float(np.median(lens_arr) / max(median_edge, 1e-12)), 3) if lens_arr.size else 0.0,
        "assessment": assessment,
        "handles": inspected_loops[:25],
    }


# ---------------------------------------------------------------------------
# UV metrics on GLB
# ---------------------------------------------------------------------------
def compute_uv_metrics(glb_path: Path, tex_size: int = 2048) -> Dict[str, Any]:
    mesh = load_trimesh_mesh(glb_path)
    glb_mb = float(os.path.getsize(glb_path)) / (1024.0 * 1024.0)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    n_faces = int(faces.shape[0])
    n_verts = int(mesh.vertices.shape[0])

    uv = None
    if mesh.visual is not None and hasattr(mesh.visual, "uv") and mesh.visual.uv is not None:
        uv = np.asarray(mesh.visual.uv, dtype=np.float64)

    # Connected components of GLB faces sharing a GLB edge (UV seams split vertices in GLB)
    topo = extract_edge_topology(faces, n_verts)
    int_m = topo["counts"] >= 2
    a = topo["f0"][int_m]
    b = topo["f1"][int_m]
    if a.size > 0:
        rows = np.concatenate((a, b))
        cols = np.concatenate((b, a))
        adj = coo_matrix(
            (np.ones(rows.size, dtype=np.int8), (rows, cols)),
            shape=(n_faces, n_faces),
        ).tocsr()
        n_islands, labels = connected_components(adj, directed=False)
    else:
        n_islands = n_faces
        labels = np.arange(n_faces, dtype=np.int64)

    tris_per_island = np.bincount(labels, minlength=n_islands)
    median_tris = float(np.median(tris_per_island)) if n_islands > 0 else 0.0

    pct_lt_100_texels = None
    total_uv_area_pct = None
    if uv is not None and uv.shape[0] == n_verts and uv.shape[1] >= 2 and n_faces > 0:
        uv0 = uv[faces[:, 0], :2]
        uv1 = uv[faces[:, 1], :2]
        uv2 = uv[faces[:, 2], :2]
        d1 = uv1 - uv0
        d2 = uv2 - uv0
        tri_uv_area = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        island_uv_area = np.bincount(labels, weights=tri_uv_area, minlength=n_islands)
        island_texels = island_uv_area * float(tex_size * tex_size)
        pct_lt_100_texels = round(100.0 * float(np.mean(island_texels < 100.0)), 3) if n_islands > 0 else 0.0
        total_uv_area_pct = round(100.0 * float(tri_uv_area.sum()), 3)

    return {
        "glb_path": str(glb_path),
        "glb_file_mb": round(glb_mb, 3),
        "glb_verts": n_verts,
        "glb_faces": n_faces,
        "has_uv": uv is not None,
        "uv_islands": int(n_islands),
        "median_tris_per_island": round(median_tris, 2),
        "pct_islands_lt_100_texels": pct_lt_100_texels,
        "total_uv_area_pct": total_uv_area_pct,
        "tex_resolution": tex_size,
    }


# ---------------------------------------------------------------------------
# Multi-view evaluation (18 train + 2 holdout)
# ---------------------------------------------------------------------------
def evaluate_views(
    verts: np.ndarray,
    faces: np.ndarray,
    crease_z: Optional[np.ndarray],
    device_str: str,
    stage3_dir: Path = DEFAULT_STAGE3_DIR,
    scene_dir: Path = DEFAULT_SCENE_DIR,
) -> Dict[str, Any]:
    import torch

    if str(stage3_dir) not in sys.path:
        sys.path.insert(0, str(stage3_dir))
    import s3_03_paper3_dca_clay as clay
    import s3_03_planar_upgrade as planar_upgrade

    if device_str == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device(device_str)

    train_meta = scene_dir / "clean_colmap_scene" / "cameras_meta.json"
    closeup_meta = scene_dir / "closeups" / "cameras_meta.json"
    train_poses = clay._load_camera_frames(train_meta)
    holdout_poses = [
        p for p in clay._load_camera_frames(closeup_meta) if p.get("is_holdout")
    ]

    mesh_dict: Dict[str, Any] = {
        "verts": np.ascontiguousarray(verts, dtype=np.float32),
        "faces": np.ascontiguousarray(faces, dtype=np.int32),
    }
    use_creases = False
    if crease_z is not None:
        _, pairs, _, _ = clay._extract_edge_topology(mesh_dict["faces"], len(mesh_dict["verts"]))
        if len(crease_z) == len(pairs):
            mesh_dict["crease_z"] = np.ascontiguousarray(crease_z, dtype=np.float32)
            use_creases = True

    train_scores, _ = planar_upgrade.clay_capture(
        mesh_dict, train_poses, device, images=False, use_creases=use_creases
    )
    holdout_scores, _ = planar_upgrade.clay_capture(
        mesh_dict, holdout_poses, device, images=False, use_creases=use_creases
    )

    def agg(scores: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
        if not scores:
            return {"n_views": 0}
        vals = list(scores.values())
        iou = [float(v["silhouette_iou"]) for v in vals]
        gap = [float(v["canopy_gap_recall"]) for v in vals]
        bnd = [float(v["boundary_mean_px"]) for v in vals]
        out = [float(v["outside_alpha_pct"]) for v in vals]
        return {
            "n_views": len(vals),
            "silhouette_iou_mean": round(float(np.mean(iou)), 6),
            "silhouette_iou_worst": round(float(np.min(iou)), 6),
            "canopy_gap_recall_mean": round(float(np.mean(gap)), 6),
            "canopy_gap_recall_worst": round(float(np.min(gap)), 6),
            "boundary_mean_px_mean": round(float(np.mean(bnd)), 5),
            "boundary_mean_px_worst": round(float(np.max(bnd)), 5),
            "outside_alpha_pct_mean": round(float(np.mean(out)), 5),
            "outside_alpha_pct_worst": round(float(np.max(out)), 5),
        }

    return {
        "device": str(device),
        "use_creases": use_creases,
        "train": agg(train_scores),
        "holdout": agg(holdout_scores),
        "per_view_train": {k: {mk: round(float(mv), 6) for mk, mv in v.items()} for k, v in train_scores.items()},
        "per_view_holdout": {k: {mk: round(float(mv), 6) for mk, mv in v.items()} for k, v in holdout_scores.items()},
    }


# ---------------------------------------------------------------------------
# Sim(3) Alignment & GT Mesh Evaluation
# ---------------------------------------------------------------------------
def _umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Closed-form Umeyama Sim(3): dst ~= s * (src @ R.T) + t."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xc = src - mu_s
    yc = dst - mu_d
    var_s = float(np.mean(np.sum(xc * xc, axis=1)))
    if var_s < 1e-18:
        return 1.0, np.eye(3, dtype=np.float64), mu_d - mu_s
    cov = (yc.T @ xc) / float(src.shape[0])
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[2] = -1.0
    R = U @ np.diag(d) @ Vt
    s = float(np.sum(S * d) / var_s)
    s = max(s, 1e-9)
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def _octahedral_rotations() -> List[np.ndarray]:
    """All 24 proper 90-degree axis permutation rotations in SO(3)."""
    rots: List[np.ndarray] = []
    for perm in itertools.permutations((0, 1, 2)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            M = np.zeros((3, 3), dtype=np.float64)
            for row, (col, sgn) in enumerate(zip(perm, signs)):
                M[row, col] = sgn
            if np.linalg.det(M) > 0.5:
                rots.append(M)
    return rots


def _pca_basis(pts: np.ndarray) -> np.ndarray:
    c = pts - pts.mean(axis=0)
    cov = (c.T @ c) / max(len(pts), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Sort descending
    order = np.argsort(eigvals)[::-1]
    B = eigvecs[:, order]
    if np.linalg.det(B) < 0:
        B[:, 2] *= -1.0
    return B


def _sample_surface_with_normals(
    verts: np.ndarray, faces: np.ndarray, n_samples: int, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic area-weighted surface sampling returning (points, unit_face_normals)."""
    rng = np.random.default_rng(seed)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norms
    total = float(areas.sum())
    if total <= 1e-20:
        raise ValueError("Cannot sample surface of zero-area mesh")
    probs = areas / total
    f_idx = rng.choice(faces.shape[0], size=n_samples, replace=True, p=probs)
    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2
    pts = w0[:, None] * v0[f_idx] + w1[:, None] * v1[f_idx] + w2[:, None] * v2[f_idx]
    fn = cross[f_idx] / np.maximum(norms[f_idx, None], 1e-15)
    return pts, fn


def evaluate_against_gt(
    pred_verts: np.ndarray,
    pred_faces: np.ndarray,
    gt_glb_path: Path,
    n_samples: int = 50000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Automatic Sim(3) alignment (PCA + 48 rotations + multi-start ICP) and GT metrics."""
    gt_mesh = load_trimesh_mesh(gt_glb_path)
    gt_verts = np.asarray(gt_mesh.vertices, dtype=np.float64)
    gt_faces = np.asarray(gt_mesh.faces, dtype=np.int64)
    gt_verts, gt_faces, _, _, _ = weld_mesh(gt_verts, gt_faces, tol=1e-7)

    gt_diag = float(np.linalg.norm(gt_verts.max(axis=0) - gt_verts.min(axis=0)))
    pred_pts, pred_nrm = _sample_surface_with_normals(pred_verts, pred_faces, n_samples, seed=seed)
    gt_pts, gt_nrm = _sample_surface_with_normals(gt_verts, gt_faces, n_samples, seed=seed + 1)

    # Coarse subset for fast global rotation search
    n_coarse = min(2500, n_samples)
    p_c = pred_pts[:n_coarse]
    g_c = gt_pts[:n_coarse]
    mu_p = p_c.mean(axis=0)
    mu_g = g_c.mean(axis=0)
    p_cen = p_c - mu_p
    g_cen = g_c - mu_g
    rms_p = float(np.sqrt(np.mean(np.sum(p_cen ** 2, axis=1))))
    rms_g = float(np.sqrt(np.mean(np.sum(g_cen ** 2, axis=1))))
    s0 = rms_g / max(rms_p, 1e-12)

    tree_g_coarse = cKDTree(g_c)
    B_p = _pca_basis(p_c)
    B_g = _pca_basis(g_c)

    # Candidate rotations: 24 PCA-aligned octahedral + 24 world-aligned octahedral
    oct_rots = _octahedral_rotations()
    candidates: List[np.ndarray] = [B_g @ O @ B_p.T for O in oct_rots] + oct_rots

    scored: List[Tuple[float, np.ndarray]] = []
    for R in candidates:
        p_tr = s0 * (p_cen @ R.T) + mu_g
        d_p2g, _ = tree_g_coarse.query(p_tr, workers=-1)
        tree_p_tr = cKDTree(p_tr)
        d_g2p, _ = tree_p_tr.query(g_c, workers=-1)
        chamfer_c = 0.5 * (float(d_p2g.mean()) + float(d_g2p.mean()))
        scored.append((chamfer_c, R))

    scored.sort(key=lambda x: x[0])

    # Refine top-3 unique rotations with trimmed Sim(3) ICP
    n_icp = min(8000, n_samples)
    p_icp = pred_pts[:n_icp]
    g_icp = gt_pts[:n_icp]
    tree_g_icp = cKDTree(g_icp)

    best_score = float("inf")
    best_sim3 = (s0, scored[0][1], mu_g - s0 * (scored[0][1] @ mu_p))

    for _, R_init in scored[:3]:
        s = s0
        R = R_init.copy()
        t = mu_g - s * (R @ mu_p)
        prev_err = float("inf")
        for _ in range(30):
            p_cur = s * (p_icp @ R.T) + t
            dists, idx = tree_g_icp.query(p_cur, workers=-1)
            # Trim top 5% outliers for robustness
            cut = float(np.percentile(dists, 95.0))
            inliers = dists <= cut
            if np.count_nonzero(inliers) < 10:
                break
            s_new, R_new, t_new = _umeyama_sim3(p_icp[inliers], g_icp[idx[inliers]])
            s, R, t = s_new, R_new, t_new
            err = float(dists[inliers].mean())
            if abs(prev_err - err) < 1e-6 * gt_diag:
                break
            prev_err = err

        p_final = s * (p_icp @ R.T) + t
        d1, _ = tree_g_icp.query(p_final, workers=-1)
        d2, _ = cKDTree(p_final).query(g_icp, workers=-1)
        bi = 0.5 * (float(d1.mean()) + float(d2.mean()))
        if bi < best_score:
            best_score = bi
            best_sim3 = (s, R, t)

    s_opt, R_opt, t_opt = best_sim3
    pred_aligned = s_opt * (pred_pts @ R_opt.T) + t_opt
    pred_nrm_aligned = pred_nrm @ R_opt.T

    # Full-resolution bidirectional Chamfer, F-score, and normal angular error
    tree_gt = cKDTree(gt_pts)
    tree_pr = cKDTree(pred_aligned)
    d_p2g, idx_p2g = tree_gt.query(pred_aligned, workers=-1)
    d_g2p, idx_g2p = tree_pr.query(gt_pts, workers=-1)

    chamfer_l1_norm = 0.5 * (float(d_p2g.mean()) + float(d_g2p.mean())) / max(gt_diag, 1e-12)
    chamfer_l2_rmse_norm = (
        0.5 * (float(np.sqrt(np.mean(d_p2g ** 2))) + float(np.sqrt(np.mean(d_g2p ** 2))))
        / max(gt_diag, 1e-12)
    )
    chamfer_l2_sq_norm = (
        0.5 * (float(np.mean(d_p2g ** 2)) + float(np.mean(d_g2p ** 2)))
        / max(gt_diag ** 2, 1e-24)
    )

    def fscore_at(frac: float) -> Dict[str, float]:
        thr = frac * gt_diag
        prec = float(np.mean(d_p2g <= thr))
        rec = float(np.mean(d_g2p <= thr))
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "fscore": round(f1, 6),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
        }

    # Nearest-face real-normal angular error (bidirectional)
    dots_p2g = np.einsum("ij,ij->i", pred_nrm_aligned, gt_nrm[idx_p2g])
    dots_g2p = np.einsum("ij,ij->i", gt_nrm, pred_nrm_aligned[idx_g2p])
    all_dots = np.concatenate((dots_p2g, dots_g2p))
    ang_signed = np.degrees(np.arccos(np.clip(all_dots, -1.0, 1.0)))
    ang_unsigned = np.degrees(np.arccos(np.clip(np.abs(all_dots), 0.0, 1.0)))

    return {
        "gt_glb_path": str(gt_glb_path),
        "gt_bbox_diag": round(gt_diag, 6),
        "n_samples": n_samples,
        "sim3": {
            "scale": round(float(s_opt), 6),
            "rotation": [[round(float(x), 6) for x in row] for row in R_opt],
            "translation": [round(float(x), 6) for x in t_opt],
        },
        "chamfer_l1_norm": round(chamfer_l1_norm, 6),
        "chamfer_l2_rmse_norm": round(chamfer_l2_rmse_norm, 6),
        "chamfer_l2_sq_norm": round(chamfer_l2_sq_norm, 8),
        "fscore_0_5pct": fscore_at(0.005),
        "fscore_1_0pct": fscore_at(0.010),
        "normal_angle_mean_deg": round(float(np.mean(ang_signed)), 4),
        "normal_angle_median_deg": round(float(np.median(ang_signed)), 4),
        "normal_angle_unsigned_mean_deg": round(float(np.mean(ang_unsigned)), 4),
        "normal_angle_unsigned_median_deg": round(float(np.median(ang_unsigned)), 4),
    }


# ---------------------------------------------------------------------------
# Markdown comparison table (--compare-json)
# ---------------------------------------------------------------------------
def _get_nested(d: Dict[str, Any], path: Sequence[str], default: Any = None) -> Any:
    cur: Any = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def format_comparison_markdown(json_paths: Sequence[Path]) -> str:
    records = []
    for p in json_paths:
        with open(p, "r", encoding="utf-8") as fh:
            records.append((p.stem, json.load(fh)))

    labels = [r.get("label") or stem for stem, r in records]
    rows_spec: List[Tuple[str, Sequence[str], str]] = [
        ("V", ("geometry", "V"), "{:,}"),
        ("F", ("geometry", "F"), "{:,}"),
        ("E", ("geometry", "E"), "{:,}"),
        ("Open / Non-Manifold", ("_open_nm",), "{}"),
        ("Components / Genus", ("_comp_genus",), "{}"),
        ("Degenerate (<1e-12 / <1e-10)", ("_deg",), "{}"),
        ("Tri q<0.3 / q<0.1 (%)", ("_tri_q",), "{}"),
        ("Real Dihedral <5 / 5-30 / 30-90 / >90%", ("_dih_real",), "{}"),
        ("DCA Dihedral <5 / 5-30 / 30-90 / >90%", ("_dih_dca",), "{}"),
        ("Planar <15° (patches / 90% / >=0.3%)", ("_frag15",), "{}"),
        ("Planar <10° (patches / 90% / >=0.3%)", ("_frag10",), "{}"),
        ("Crease RMS smooth / sharp (°)", ("_crease_rms",), "{}"),
        ("Handles (micro / small / macro)", ("_handles",), "{}"),
        ("UV islands / med tris / <100tx%", ("_uv",), "{}"),
        ("UV area% / GLB MB", ("_uv_mb",), "{}"),
        ("Train IoU mean / worst", ("_train_iou",), "{}"),
        ("Train GapRec mean / worst", ("_train_gap",), "{}"),
        ("Train Bnd px mean / worst", ("_train_bnd",), "{}"),
        ("Holdout IoU mean / worst", ("_ho_iou",), "{}"),
        ("Holdout GapRec mean / worst", ("_ho_gap",), "{}"),
        ("Holdout Bnd px mean / worst", ("_ho_bnd",), "{}"),
        ("GT Chamfer L1 / L2-RMSE (norm)", ("_gt_ch",), "{}"),
        ("GT F-score @0.5% / @1.0%", ("_gt_fs",), "{}"),
        ("GT Normal err mean / med (°)", ("_gt_nrm",), "{}"),
    ]

    def fmt_cell(rec: Dict[str, Any], key_path: Sequence[str], fmt: str) -> str:
        k0 = key_path[0]
        if k0 == "_open_nm":
            o = _get_nested(rec, ("geometry", "open_edges"))
            nm = _get_nested(rec, ("geometry", "non_manifold_edges"))
            return f"{o} / {nm}" if o is not None else "—"
        if k0 == "_comp_genus":
            c = _get_nested(rec, ("geometry", "n_components"))
            g = _get_nested(rec, ("geometry", "genus"))
            return f"{c} / {g}" if c is not None else "—"
        if k0 == "_deg":
            a = _get_nested(rec, ("geometry", "degenerate_faces_1e12"))
            b = _get_nested(rec, ("geometry", "near_degenerate_1e10"))
            return f"{a} / {b}" if a is not None else "—"
        if k0 == "_tri_q":
            a = _get_nested(rec, ("geometry", "tri_quality", "pct_lt_0_3"))
            b = _get_nested(rec, ("geometry", "tri_quality", "pct_lt_0_1"))
            return f"{a:.2f}% / {b:.2f}%" if a is not None else "—"
        if k0 == "_dih_real":
            b = _get_nested(rec, ("geometry", "dihedral_real", "bins_pct"))
            return f"{b['lt_5']:.1f} / {b['5_30']:.1f} / {b['30_90']:.1f} / {b['gt_90']:.1f}" if b else "—"
        if k0 == "_dih_dca":
            b = _get_nested(rec, ("geometry", "dihedral_dca", "bins_pct"))
            return f"{b['lt_5']:.1f} / {b['5_30']:.1f} / {b['30_90']:.1f} / {b['gt_90']:.1f}" if b else "—"
        if k0 == "_frag15":
            f = _get_nested(rec, ("geometry", "planar_fragmentation_15deg"))
            return f"{f['total_patches']:,} / {f['n_patches_for_90pct_area']:,} / {f['patches_ge_0_3pct_area']}" if f else "—"
        if k0 == "_frag10":
            f = _get_nested(rec, ("geometry", "planar_fragmentation_10deg"))
            return f"{f['total_patches']:,} / {f['n_patches_for_90pct_area']:,} / {f['patches_ge_0_3pct_area']}" if f else "—"
        if k0 == "_crease_rms":
            c = _get_nested(rec, ("geometry", "crease_dihedral"))
            return f"{c['smooth_dihedral_rms_deg']:.2f} / {c['sharp_dihedral_rms_deg']:.2f}" if c else "—"
        if k0 == "_handles":
            h = rec.get("handles")
            if not h or not h.get("applicable"):
                return f"g={_get_nested(rec, ('geometry', 'genus'))}"
            return f"{h['n_microscopic']} / {h['n_small_local']} / {h['n_macroscopic']} ({h['assessment']})"
        if k0 == "_uv":
            u = rec.get("uv")
            if not u:
                return "—"
            lt = f"{u['pct_islands_lt_100_texels']:.1f}%" if u.get("pct_islands_lt_100_texels") is not None else "—"
            return f"{u['uv_islands']:,} / {u['median_tris_per_island']:.1f} / {lt}"
        if k0 == "_uv_mb":
            u = rec.get("uv")
            if not u:
                return "—"
            ap = f"{u['total_uv_area_pct']:.1f}%" if u.get("total_uv_area_pct") is not None else "—"
            return f"{ap} / {u['glb_file_mb']:.2f}"
        if k0 == "_train_iou":
            t = _get_nested(rec, ("views", "train"))
            return f"{t['silhouette_iou_mean']:.4f} / {t['silhouette_iou_worst']:.4f}" if t else "—"
        if k0 == "_train_gap":
            t = _get_nested(rec, ("views", "train"))
            return f"{t['canopy_gap_recall_mean']:.4f} / {t['canopy_gap_recall_worst']:.4f}" if t else "—"
        if k0 == "_train_bnd":
            t = _get_nested(rec, ("views", "train"))
            return f"{t['boundary_mean_px_mean']:.3f} / {t['boundary_mean_px_worst']:.3f}" if t else "—"
        if k0 == "_ho_iou":
            t = _get_nested(rec, ("views", "holdout"))
            return f"{t['silhouette_iou_mean']:.4f} / {t['silhouette_iou_worst']:.4f}" if t else "—"
        if k0 == "_ho_gap":
            t = _get_nested(rec, ("views", "holdout"))
            return f"{t['canopy_gap_recall_mean']:.4f} / {t['canopy_gap_recall_worst']:.4f}" if t else "—"
        if k0 == "_ho_bnd":
            t = _get_nested(rec, ("views", "holdout"))
            return f"{t['boundary_mean_px_mean']:.3f} / {t['boundary_mean_px_worst']:.3f}" if t else "—"
        if k0 == "_gt_ch":
            g = rec.get("gt")
            return f"{g['chamfer_l1_norm']:.5f} / {g['chamfer_l2_rmse_norm']:.5f}" if g else "—"
        if k0 == "_gt_fs":
            g = rec.get("gt")
            return f"{g['fscore_0_5pct']['fscore']:.4f} / {g['fscore_1_0pct']['fscore']:.4f}" if g else "—"
        if k0 == "_gt_nrm":
            g = rec.get("gt")
            return f"{g['normal_angle_mean_deg']:.2f} / {g['normal_angle_median_deg']:.2f}" if g else "—"

        val = _get_nested(rec, key_path)
        return fmt.format(val) if val is not None else "—"

    header = "| Metric | " + " | ".join(labels) + " |"
    sep = "|---|" + "|".join(["---:" for _ in labels]) + "|"
    lines = [header, sep]
    for title, kp, fmt in rows_spec:
        cells = [fmt_cell(rec, kp, fmt) for _, rec in records]
        if all(c == "—" for c in cells):
            continue
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 3 v4 Step 0: Mesh Geometry, UV, Handle Inspector, View & GT Benchmark"
    )
    p.add_argument("--mesh-npz", type=Path, default=None, help="Path to mesh .npz file")
    p.add_argument("--glb", type=Path, default=None, help="Path to textured/clay .glb file")
    p.add_argument("--label", type=str, default=None, help="Human-readable label for this run")
    p.add_argument("--out-json", type=Path, default=None, help="Output JSON report path")
    p.add_argument("--gt-glb", type=Path, default=None, help="Optional GT .glb for Sim(3) alignment & Chamfer/F-score")
    p.add_argument("--eval-views", action="store_true", help="Evaluate 18 train + 2 holdout views via CUDA rasterizer")
    p.add_argument("--device", type=str, default="cuda", help="Device for view rasterization (cuda or cpu)")
    p.add_argument("--compare-json", type=Path, nargs="+", default=None, help="Print markdown comparison table for JSON files")
    p.add_argument("--stage3-dir", type=Path, default=DEFAULT_STAGE3_DIR, help="Parent stage3_come_mt_dca directory")
    p.add_argument("--scene-dir", type=Path, default=DEFAULT_SCENE_DIR, help="Scene refine_closeups directory")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.compare_json and args.mesh_npz is None and args.glb is None:
        print(format_comparison_markdown(args.compare_json))
        return 0

    if args.mesh_npz is None and args.glb is None:
        raise SystemExit("Provide --mesh-npz and/or --glb (or --compare-json).")

    t0 = perf_counter()
    dca_face_normals = None
    crease_edges = None
    crease_z = None

    if args.mesh_npz is not None:
        with np.load(args.mesh_npz) as arc:
            verts_raw = np.asarray(arc["verts"], dtype=np.float64)
            faces_raw = np.asarray(arc["faces"], dtype=np.int64)
            if "dca_face_normals" in arc.files:
                dca_face_normals = np.asarray(arc["dca_face_normals"], dtype=np.float64)
            if "crease_edges" in arc.files:
                crease_edges = np.asarray(arc["crease_edges"], dtype=np.int64)
            if "crease_z" in arc.files:
                crease_z = np.asarray(arc["crease_z"], dtype=np.float64)
        source_label = args.mesh_npz.stem
    else:
        tm = load_trimesh_mesh(args.glb)
        verts_raw = np.asarray(tm.vertices, dtype=np.float64)
        faces_raw = np.asarray(tm.faces, dtype=np.int64)
        source_label = args.glb.stem

    label = args.label or source_label
    verts, faces, crease_edges, _, n_welded = weld_mesh(
        verts_raw, faces_raw, tol=1e-7, crease_edges=crease_edges
    )

    geom, topo = compute_geometry_metrics(
        verts,
        faces,
        dca_face_normals=dca_face_normals,
        crease_edges=crease_edges,
        crease_z=crease_z,
    )
    geom["welded_duplicate_verts"] = n_welded

    handles = inspect_topological_handles(verts, faces, topo, geom)

    uv_metrics = compute_uv_metrics(args.glb) if args.glb is not None else None

    view_metrics = None
    if args.eval_views:
        view_metrics = evaluate_views(
            verts,
            faces,
            crease_z,
            device_str=args.device,
            stage3_dir=args.stage3_dir,
            scene_dir=args.scene_dir,
        )

    gt_metrics = None
    if args.gt_glb is not None:
        gt_metrics = evaluate_against_gt(verts, faces, args.gt_glb)

    elapsed = perf_counter() - t0
    report: Dict[str, Any] = sanitize_json(
        {
            "label": label,
            "mesh_npz": str(args.mesh_npz) if args.mesh_npz else None,
            "glb": str(args.glb) if args.glb else None,
            "elapsed_sec": round(elapsed, 3),
            "geometry": geom,
            "handles": handles,
            "uv": uv_metrics,
            "views": view_metrics,
            "gt": gt_metrics,
        }
    )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )

    # Concise console summary
    print(f"[Benchmark] {label} ({elapsed:.2f}s)")
    print(
        f"  Topo: V={geom['V']:,} F={geom['F']:,} E={geom['E']:,} "
        f"open={geom['open_edges']} nm={geom['non_manifold_edges']} "
        f"comp={geom['n_components']} euler={geom['euler']} genus={geom['genus']}"
    )
    tq = geom["tri_quality"]
    print(
        f"  Quality: deg<1e-12={geom['degenerate_faces_1e12']} <1e-10={geom['near_degenerate_1e10']} "
        f"q_mean={tq['mean']:.4f} q<0.3={tq['pct_lt_0_3']:.2f}% q<0.1={tq['pct_lt_0_1']:.2f}%"
    )
    dr = geom["dihedral_real"]["bins_pct"]
    print(
        f"  Dihedral (real): <5={dr['lt_5']:.1f}% 5-30={dr['5_30']:.1f}% "
        f"30-90={dr['30_90']:.1f}% >90={dr['gt_90']:.1f}% (rms={geom['dihedral_real']['rms_deg']:.2f}°)"
    )
    if geom["dihedral_dca"]:
        dd = geom["dihedral_dca"]["bins_pct"]
        print(
            f"  Dihedral (DCA):  <5={dd['lt_5']:.1f}% 5-30={dd['5_30']:.1f}% "
            f"30-90={dd['30_90']:.1f}% >90={dd['gt_90']:.1f}% (rms={geom['dihedral_dca']['rms_deg']:.2f}°)"
        )
    f15 = geom["planar_fragmentation_15deg"]
    f10 = geom["planar_fragmentation_10deg"]
    print(
        f"  Planar <15°: patches={f15['total_patches']:,} n90%={f15['n_patches_for_90pct_area']:,} "
        f">=0.3%={f15['patches_ge_0_3pct_area']} | <10°: patches={f10['total_patches']:,} "
        f"n90%={f10['n_patches_for_90pct_area']:,} >=0.3%={f10['patches_ge_0_3pct_area']}"
    )
    if geom["crease_dihedral"]:
        cd = geom["crease_dihedral"]
        print(
            f"  Crease RMS: smooth={cd['smooth_dihedral_rms_deg']:.2f}° ({cd['n_smooth_edges']:,}) "
            f"sharp={cd['sharp_dihedral_rms_deg']:.2f}° ({cd['n_sharp_edges']:,})"
        )
    if handles["applicable"]:
        print(
            f"  Handles (g={handles['genus']}): inspected={handles['n_handles_inspected']} "
            f"micro(<2.5*med)={handles['n_microscopic']} small={handles['n_small_local']} "
            f"macro={handles['n_macroscopic']} min_ratio={handles['min_loop_over_median_edge']}x "
            f"med_ratio={handles['median_loop_over_median_edge']}x -> {handles['assessment']}"
        )
    if uv_metrics:
        print(
            f"  UV/GLB: {uv_metrics['glb_file_mb']:.2f} MB | islands={uv_metrics['uv_islands']:,} "
            f"med_tris={uv_metrics['median_tris_per_island']:.1f} "
            f"<100tx={uv_metrics['pct_islands_lt_100_texels']}% "
            f"uv_area={uv_metrics['total_uv_area_pct']}%"
        )
    if view_metrics:
        tr = view_metrics["train"]
        ho = view_metrics["holdout"]
        print(
            f"  Views Train({tr['n_views']}): IoU={tr['silhouette_iou_mean']:.4f} (min {tr['silhouette_iou_worst']:.4f}) "
            f"Gap={tr['canopy_gap_recall_mean']:.4f} (min {tr['canopy_gap_recall_worst']:.4f}) "
            f"Bnd={tr['boundary_mean_px_mean']:.3f}px (max {tr['boundary_mean_px_worst']:.3f}) "
            f"Out={tr['outside_alpha_pct_mean']:.3f}%"
        )
        print(
            f"  Views Holdout({ho['n_views']}): IoU={ho['silhouette_iou_mean']:.4f} (min {ho['silhouette_iou_worst']:.4f}) "
            f"Gap={ho['canopy_gap_recall_mean']:.4f} (min {ho['canopy_gap_recall_worst']:.4f}) "
            f"Bnd={ho['boundary_mean_px_mean']:.3f}px (max {ho['boundary_mean_px_worst']:.3f}) "
            f"Out={ho['outside_alpha_pct_mean']:.3f}%"
        )
    if gt_metrics:
        print(
            f"  GT Sim(3): scale={gt_metrics['sim3']['scale']:.4f} "
            f"CD_L1={gt_metrics['chamfer_l1_norm']:.5f} CD_L2={gt_metrics['chamfer_l2_rmse_norm']:.5f} "
            f"F@0.5%={gt_metrics['fscore_0_5pct']['fscore']:.4f} F@1.0%={gt_metrics['fscore_1_0pct']['fscore']:.4f} "
            f"NrmErr={gt_metrics['normal_angle_mean_deg']:.2f}° (med {gt_metrics['normal_angle_median_deg']:.2f}°)"
        )

    if args.compare_json:
        print()
        print(format_comparison_markdown(args.compare_json))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
