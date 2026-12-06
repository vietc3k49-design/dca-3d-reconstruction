#!/usr/bin/env python3
"""
Stage 3 v4 - Step 1: Strict Watertight Closed 2-Manifold Mesh Cleaner.

Performs fast, topology-preserving local mesh cleanup on raw Marching Tetrahedra
meshes using compact per-vertex adjacency structures and lazy dirty queues:
  1. Degenerate & sliver shortest-edge collapse with exact closed 2-manifold
     link condition, base-cap boundary preservation, and normal/displacement/area
     guards.
  2. Folded (>fold_deg) dihedral edge flip preserving outward orientation,
     manifoldness, and base-cap vertices without introducing new >90 deg folds.
  3. Conservative, non-destructive inspection of microscopic pinhole handles
     (< 2 * median_edge_len) for reporting in the summary JSON only.
  4. Strict post-condition verification (0 open edges, 0 non-manifold edges,
     0 inconsistently oriented edges, 1 connected component, all finite,
     outward orientation preserved) prior to writing outputs.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


SCRIPT_DIR = Path(__file__).resolve().parent
SQRT3 = math.sqrt(3.0)
FOUR_SQRT3 = 4.0 * SQRT3
RAD2DEG = 180.0 / math.pi


def _ek(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)


def _tri_geom_scalar(
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    x2: float,
    y2: float,
    z2: float,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Return (nx, ny, nz, area, q, l01_sq, l12_sq, l20_sq) for a triangle."""
    e01x = x1 - x0
    e01y = y1 - y0
    e01z = z1 - z0
    e02x = x2 - x0
    e02y = y2 - y0
    e02z = z2 - z0
    e12x = x2 - x1
    e12y = y2 - y1
    e12z = z2 - z1

    cx = e01y * e02z - e01z * e02y
    cy = e01z * e02x - e01x * e02z
    cz = e01x * e02y - e01y * e02x
    da = math.sqrt(cx * cx + cy * cy + cz * cz)
    area = 0.5 * da

    l01_sq = e01x * e01x + e01y * e01y + e01z * e01z
    l12_sq = e12x * e12x + e12y * e12y + e12z * e12z
    l20_sq = e02x * e02x + e02y * e02y + e02z * e02z
    denom = l01_sq + l12_sq + l20_sq
    q = (FOUR_SQRT3 * area / denom) if denom > 1e-30 else 0.0
    if q > 1.0:
        q = 1.0

    if da > 1e-30:
        inv_da = 1.0 / da
        return cx * inv_da, cy * inv_da, cz * inv_da, area, q, l01_sq, l12_sq, l20_sq
    return 0.0, 0.0, 0.0, area, q, l01_sq, l12_sq, l20_sq


def _dihedral_deg(
    n0x: float,
    n0y: float,
    n0z: float,
    n1x: float,
    n1y: float,
    n1z: float,
) -> float:
    dot = n0x * n1x + n0y * n1y + n0z * n1z
    if dot > 1.0:
        dot = 1.0
    elif dot < -1.0:
        dot = -1.0
    return math.acos(dot) * RAD2DEG


def _load_input_npz(path: Path) -> tuple[np.ndarray, np.ndarray, float | None]:
    if not path.is_file():
        raise FileNotFoundError(f"Input mesh NPZ not found: {path}")
    with np.load(path, allow_pickle=False) as d:
        keys = set(d.files)
        v_key = next((k for k in ("verts", "vertices", "v") if k in keys), None)
        f_key = next((k for k in ("faces", "tris", "f") if k in keys), None)
        if v_key is None or f_key is None:
            raise KeyError(f"Input NPZ '{path}' missing verts/faces keys (found: {sorted(keys)})")
        verts = np.ascontiguousarray(d[v_key], dtype=np.float32)
        faces = np.ascontiguousarray(d[f_key], dtype=np.int32)
        z_base: float | None = None
        if "z_base" in keys:
            arr = np.asarray(d["z_base"]).reshape(-1)
            if arr.size > 0 and math.isfinite(float(arr[0])):
                z_base = float(arr[0])
    return verts, faces, z_base


def audit_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    sliver_q_thresh: float = 0.12,
    fold_deg: float = 90.0,
) -> dict[str, Any]:
    """Compute independent vectorized topology, orientation, and quality metrics."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    n_v = int(len(v))
    n_f = int(len(f))
    if n_v == 0 or n_f == 0:
        raise ValueError("Mesh is empty.")

    all_finite = bool(np.all(np.isfinite(v)))
    valid_idx = bool(np.all((f >= 0) & (f < n_v)))
    distinct_verts = bool(
        np.all((f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0]))
    )

    p0 = v[f[:, 0]]
    p1 = v[f[:, 1]]
    p2 = v[f[:, 2]]
    e01 = p1 - p0
    e12 = p2 - p1
    e20 = p0 - p2
    cr = np.cross(e01, p2 - p0)
    da = np.linalg.norm(cr, axis=1)
    areas = 0.5 * da
    l_sq = (e01 * e01).sum(axis=1) + (e12 * e12).sum(axis=1) + (e20 * e20).sum(axis=1)
    q = np.clip((FOUR_SQRT3 * areas) / np.maximum(l_sq, 1e-30), 0.0, 1.0)
    normals = cr / np.maximum(da[:, None], 1e-30)
    signed_volume = float(np.einsum("ij,ij->i", p0, cr).sum() / 6.0)

    # Undirected and directed edge topology
    he_u = np.concatenate([f[:, 0], f[:, 1], f[:, 2]]).astype(np.int64)
    he_v = np.concatenate([f[:, 1], f[:, 2], f[:, 0]]).astype(np.int64)
    he_f = np.tile(np.arange(n_f, dtype=np.int32), 3)
    u = np.minimum(he_u, he_v)
    w = np.maximum(he_u, he_v)
    he_dir = (he_u < he_v).astype(np.int8)
    keys = u * np.int64(max(n_v, 1)) + w

    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    us = u[order]
    ws = w[order]
    fs = he_f[order]
    ds = he_dir[order]

    uniq_mask = np.r_[True, ks[1:] != ks[:-1]]
    starts = np.flatnonzero(uniq_mask)
    counts = np.diff(np.r_[starts, len(ks)])
    n_e = int(len(starts))

    open_edges = int(np.count_nonzero(counts == 1))
    interior_mask = counts == 2
    interior_edges = int(np.count_nonzero(interior_mask))
    non_manifold_edges = int(np.count_nonzero(counts > 2))

    # Edge lengths (unique undirected edges)
    eu = us[starts].astype(np.int32)
    ew = ws[starts].astype(np.int32)
    edge_lens = np.linalg.norm(v[ew] - v[eu], axis=1)
    median_edge_len = float(np.median(edge_lens)) if len(edge_lens) > 0 else 0.0

    # Orientation consistency & dihedral angles on interior manifold edges
    int_starts = starts[interior_mask]
    f0 = fs[int_starts]
    f1 = fs[int_starts + 1]
    inconsistent_edges = int(np.count_nonzero(ds[int_starts] == ds[int_starts + 1]))

    dots = np.clip(np.einsum("ij,ij->i", normals[f0], normals[f1]), -1.0, 1.0)
    dih_deg = np.degrees(np.arccos(dots))

    dih_gt_90 = int(np.count_nonzero(dih_deg > 90.0))
    dih_gt_fold = int(np.count_nonzero(dih_deg > fold_deg))
    dih_5_30 = int(np.count_nonzero((dih_deg >= 5.0) & (dih_deg <= 30.0)))
    n_int = max(interior_edges, 1)

    # Duplicate face check (sorted vertex triple)
    f_sorted = np.sort(f, axis=1).astype(np.int64)
    if n_v <= 2_000_000:
        f_keys = (f_sorted[:, 0] * n_v + f_sorted[:, 1]) * n_v + f_sorted[:, 2]
        duplicate_faces = int(n_f - len(np.unique(f_keys)))
    else:
        duplicate_faces = int(n_f - len(np.unique(f_sorted, axis=0)))

    # Connected components on vertex-edge graph
    rows = np.concatenate([eu, ew])
    cols = np.concatenate([ew, eu])
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_v, n_v))
    n_components, _ = connected_components(adj, directed=False)
    n_components = int(n_components)

    # Unreferenced vertices check
    used_verts = int(len(np.unique(f.reshape(-1))))
    unreferenced_verts = n_v - used_verts

    euler = int(n_v - n_e + n_f)
    genus = int((2 - euler) // 2) if (open_edges == 0 and non_manifold_edges == 0 and n_components == 1) else None

    q_lt_0_3 = int(np.count_nonzero(q < 0.3))
    q_lt_0_1 = int(np.count_nonzero(q < 0.1))
    q_lt_sliver = int(np.count_nonzero(q < sliver_q_thresh))
    area_lt_1e9 = int(np.count_nonzero(areas < 1e-9))

    return {
        "V": n_v,
        "F": n_f,
        "E": n_e,
        "open_edges": open_edges,
        "interior_edges": interior_edges,
        "non_manifold_edges": non_manifold_edges,
        "inconsistent_edges": inconsistent_edges,
        "duplicate_faces": duplicate_faces,
        "unreferenced_verts": unreferenced_verts,
        "n_components": n_components,
        "all_finite": all_finite,
        "valid_indices": valid_idx,
        "distinct_face_verts": distinct_verts,
        "euler": euler,
        "genus": genus,
        "signed_volume": round(signed_volume, 8),
        "median_edge_len": round(median_edge_len, 8),
        "min_area": float(areas.min()),
        "area_lt_1e9_count": area_lt_1e9,
        "min_q": round(float(q.min()), 6),
        "median_q": round(float(np.median(q)), 6),
        "q_lt_0_3_count": q_lt_0_3,
        "q_lt_0_3_pct": round(100.0 * q_lt_0_3 / n_f, 4),
        "q_lt_0_1_count": q_lt_0_1,
        "q_lt_0_1_pct": round(100.0 * q_lt_0_1 / n_f, 4),
        "q_lt_sliver_thresh_count": q_lt_sliver,
        "q_lt_sliver_thresh_pct": round(100.0 * q_lt_sliver / n_f, 4),
        "dih_gt_90_count": dih_gt_90,
        "dih_gt_90_pct": round(100.0 * dih_gt_90 / n_int, 4),
        "dih_gt_fold_count": dih_gt_fold,
        "dih_gt_fold_pct": round(100.0 * dih_gt_fold / n_int, 4),
        "dih_5_30_count": dih_5_30,
        "dih_5_30_pct": round(100.0 * dih_5_30 / n_int, 4),
    }


def _identify_base_cap_masks(
    verts: np.ndarray,
    faces: np.ndarray,
    z_base: float | None,
) -> tuple[list[bool], list[bool], list[bool]]:
    """
    Identify base-cap vertices, base-rim vertices, and exact-z_base vertices.

    - is_base[v]: vertex belongs to the flat bottom base cap (exact z==z_base or
      incident to downward-facing base-cap triangles near z_base).
    - is_base_rim[v]: base vertex also incident to at least one non-base face.
    - is_exact_zbase[v]: vertex already lies strictly on z == z_base (within 1e-5).
    """
    n_v = len(verts)
    is_base = [False] * n_v
    is_base_rim = [False] * n_v
    is_exact_zbase = [False] * n_v
    if z_base is None:
        return is_base, is_base_rim, is_exact_zbase

    v64 = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    z = v64[:, 2]
    z_span = max(float(z.max() - z.min()), 1e-6)

    p0 = v64[f[:, 0]]
    cr = np.cross(v64[f[:, 1]] - p0, v64[f[:, 2]] - p0)
    da = np.linalg.norm(cr, axis=1)
    nz = cr[:, 2] / np.maximum(da, 1e-30)
    fc_z = (z[f[:, 0]] + z[f[:, 1]] + z[f[:, 2]]) / 3.0

    cap_z_band = max(2e-3, 0.01 * z_span)
    down_cap_f = (nz < -0.50) & (np.abs(fc_z - z_base) <= cap_z_band)

    v_tot = np.zeros(n_v, dtype=np.int32)
    v_down = np.zeros(n_v, dtype=np.int32)
    np.add.at(v_tot, f[:, 0], 1)
    np.add.at(v_tot, f[:, 1], 1)
    np.add.at(v_tot, f[:, 2], 1)
    if np.any(down_cap_f):
        df = f[down_cap_f]
        np.add.at(v_down, df[:, 0], 1)
        np.add.at(v_down, df[:, 1], 1)
        np.add.at(v_down, df[:, 2], 1)

    exact_mask = np.abs(z - z_base) <= 1e-5
    base_mask = exact_mask | ((v_down > 0) & (z <= z_base + cap_z_band))
    rim_mask = base_mask & (v_tot > v_down)

    return base_mask.tolist(), rim_mask.tolist(), exact_mask.tolist()


class WatertightManifoldMesh:
    """Compact adjacency representation for strict closed 2-manifold editing."""

    def __init__(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        z_base: float | None,
        median_edge_len: float,
    ) -> None:
        v64 = np.asarray(verts, dtype=np.float64)
        f32 = np.asarray(faces, dtype=np.int32)
        n_v = int(len(v64))
        n_f = int(len(f32))

        self.n_v_orig = n_v
        self.n_f_orig = n_f
        self.z_base = z_base
        self.median_edge_len = float(median_edge_len)

        self.vx: list[float] = v64[:, 0].tolist()
        self.vy: list[float] = v64[:, 1].tolist()
        self.vz: list[float] = v64[:, 2].tolist()
        self.v_alive = bytearray([1]) * n_v

        self.f_tri: list[tuple[int, int, int]] = [
            (int(a), int(b), int(c)) for a, b, c in f32.tolist()
        ]
        self.f_alive = bytearray([1]) * n_f

        self.v_faces: list[set[int]] = [set() for _ in range(n_v)]
        self.v_nbrs: list[set[int]] = [set() for _ in range(n_v)]
        self.edge_faces: dict[tuple[int, int], list[int]] = {}

        v_faces = self.v_faces
        v_nbrs = self.v_nbrs
        edge_faces = self.edge_faces

        for fid, (i, j, k) in enumerate(self.f_tri):
            v_faces[i].add(fid)
            v_faces[j].add(fid)
            v_faces[k].add(fid)

            v_nbrs[i].add(j)
            v_nbrs[i].add(k)
            v_nbrs[j].add(i)
            v_nbrs[j].add(k)
            v_nbrs[k].add(i)
            v_nbrs[k].add(j)

            for a, b in ((i, j), (j, k), (k, i)):
                key = (a, b) if a < b else (b, a)
                efs = edge_faces.get(key)
                if efs is None:
                    edge_faces[key] = [fid]
                else:
                    efs.append(fid)

        # Verify strict closed 2-manifold invariant at construction
        for key, efs in edge_faces.items():
            if len(efs) != 2:
                raise ValueError(
                    f"Input mesh is not a closed 2-manifold: edge {key} has {len(efs)} incident faces."
                )

        self.is_base, self.is_base_rim, self.is_exact_zbase = _identify_base_cap_masks(
            v64, f32, z_base
        )

    def _face_geom(self, fid: int) -> tuple[float, float, float, float, float, float, float, float]:
        i, j, k = self.f_tri[fid]
        return _tri_geom_scalar(
            self.vx[i],
            self.vy[i],
            self.vz[i],
            self.vx[j],
            self.vy[j],
            self.vz[j],
            self.vx[k],
            self.vy[k],
            self.vz[k],
        )

    def _oriented_quad(self, u: int, v: int, f0: int, f1: int) -> tuple[int, int, int, int, int, int] | None:
        """
        Return (u_dir, v_dir, a, b, f_left, f_right) such that:
          f_left  has cyclic orientation (u_dir, v_dir, a)
          f_right has cyclic orientation (v_dir, u_dir, b)
        Returns None if winding is inconsistent or degenerate.
        """
        t0 = self.f_tri[f0]
        t1 = self.f_tri[f1]

        # Find opposite vertex and direction of (u, v) in f0
        if (t0[0] == u and t0[1] == v) or (t0[1] == u and t0[2] == v) or (t0[2] == u and t0[0] == v):
            dir0 = 1
            a = t0[2] if (t0[0] == u and t0[1] == v) else (t0[0] if (t0[1] == u and t0[2] == v) else t0[1])
        elif (t0[0] == v and t0[1] == u) or (t0[1] == v and t0[2] == u) or (t0[2] == v and t0[0] == u):
            dir0 = -1
            a = t0[2] if (t0[0] == v and t0[1] == u) else (t0[0] if (t0[1] == v and t0[2] == u) else t0[1])
        else:
            return None

        if (t1[0] == v and t1[1] == u) or (t1[1] == v and t1[2] == u) or (t1[2] == v and t1[0] == u):
            dir1 = -1
            b = t1[2] if (t1[0] == v and t1[1] == u) else (t1[0] if (t1[1] == v and t1[2] == u) else t1[1])
        elif (t1[0] == u and t1[1] == v) or (t1[1] == u and t1[2] == v) or (t1[2] == u and t1[0] == v):
            dir1 = 1
            b = t1[2] if (t1[0] == u and t1[1] == v) else (t1[0] if (t1[1] == u and t1[2] == v) else t1[1])
        else:
            return None

        if dir0 == dir1 or a == b:
            return None
        if dir0 == 1:
            return u, v, a, b, f0, f1
        return v, u, a, b, f0, f1

    def try_collapse_edge(self, u: int, v: int, max_disp: float) -> tuple[bool, int]:
        """
        Attempt to collapse edge (u, v) into vertex u while preserving strict
        closed 2-manifold topology, base-cap boundaries, and geometric guards.
        Returns (accepted, surviving_vertex_id).
        """
        if u == v or not self.v_alive[u] or not self.v_alive[v]:
            return False, -1

        # Forbid collapsing across the base-cap boundary
        u_base = self.is_base[u]
        v_base = self.is_base[v]
        if u_base != v_base:
            return False, -1

        # Quick edge-length bound: midpoint moves by 0.5 * L
        ux, uy, uz = self.vx[u], self.vy[u], self.vz[u]
        vx_, vy_, vz_ = self.vx[v], self.vy[v], self.vz[v]
        dx = vx_ - ux
        dy = vy_ - uy
        dz = vz_ - uz
        edge_len = math.sqrt(dx * dx + dy * dy + dz * dz)
        if edge_len > 2.0 * max_disp:
            return False, -1

        key = (u, v) if u < v else (v, u)
        efs = self.edge_faces.get(key)
        if efs is None or len(efs) != 2:
            return False, -1
        f0, f1 = efs[0], efs[1]
        if not self.f_alive[f0] or not self.f_alive[f1] or f0 == f1:
            return False, -1

        quad = self._oriented_quad(u, v, f0, f1)
        if quad is None:
            return False, -1
        # Keep u, remove v; retrieve exact opposite vertices a (on f0) and b (on f1)
        _, _, a, b, _, _ = quad

        nbr_u = self.v_nbrs[u]
        nbr_v = self.v_nbrs[v]

        # Exact closed 2-manifold link condition + no degree-2 vertex creation
        common = nbr_u & nbr_v
        if len(common) != 2 or a not in common or b not in common:
            return False, -1
        if len(self.v_nbrs[a]) < 4 or len(self.v_nbrs[b]) < 4:
            return False, -1
        if len(nbr_u) + len(nbr_v) < 7:
            return False, -1

        vf_u = self.v_faces[u]
        vf_v = self.v_faces[v]
        if len(vf_u & vf_v) != 2:
            return False, -1

        # Build candidate positions in {u, v, midpoint}, respecting base-cap constraints
        mx = 0.5 * (ux + vx_)
        my = 0.5 * (uy + vy_)
        mz = 0.5 * (uz + vz_)

        candidates: list[tuple[float, float, float]] = []
        u_rim = self.is_base_rim[u]
        v_rim = self.is_base_rim[v]
        if u_base and v_base:
            u_ez = self.is_exact_zbase[u]
            v_ez = self.is_exact_zbase[v]
            z_snap = self.z_base if (self.z_base is not None and (u_ez or v_ez)) else None
            if u_rim and not v_rim:
                raw_cands = [(ux, uy, uz)]
            elif v_rim and not u_rim:
                raw_cands = [(vx_, vy_, vz_)]
            else:
                raw_cands = [(ux, uy, uz), (vx_, vy_, vz_), (mx, my, mz)]
            for cx, cy, cz in raw_cands:
                if z_snap is not None:
                    cz = z_snap
                candidates.append((cx, cy, cz))
        else:
            candidates = [(ux, uy, uz), (vx_, vy_, vz_), (mx, my, mz)]

        # Precompute original normals & areas for all adjacent surviving faces
        adj_data: list[tuple[int, int, int, float, float, float, float]] = []
        for fid in vf_u:
            if fid == f0 or fid == f1:
                continue
            i, j, k = self.f_tri[fid]
            nx, ny, nz, area, _, _, _, _ = _tri_geom_scalar(
                self.vx[i], self.vy[i], self.vz[i],
                self.vx[j], self.vy[j], self.vz[j],
                self.vx[k], self.vy[k], self.vz[k],
            )
            # Store the 2 vertices other than u in cyclic order (p1, p2) after u
            if i == u:
                adj_data.append((fid, j, k, nx, ny, nz, area))
            elif j == u:
                adj_data.append((fid, k, i, nx, ny, nz, area))
            else:
                adj_data.append((fid, i, j, nx, ny, nz, area))

        for fid in vf_v:
            if fid == f0 or fid == f1:
                continue
            i, j, k = self.f_tri[fid]
            nx, ny, nz, area, _, _, _, _ = _tri_geom_scalar(
                self.vx[i], self.vy[i], self.vz[i],
                self.vx[j], self.vy[j], self.vz[j],
                self.vx[k], self.vy[k], self.vz[k],
            )
            if i == v:
                adj_data.append((fid, j, k, nx, ny, nz, area))
            elif j == v:
                adj_data.append((fid, k, i, nx, ny, nz, area))
            else:
                adj_data.append((fid, i, j, nx, ny, nz, area))

        if not adj_data:
            return False, -1

        # Evaluate candidate positions against displacement, area, normal-flip, and quality
        best_pos: tuple[float, float, float] | None = None
        best_score = -1e30
        max_disp_sq = max_disp * max_disp
        vx_arr = self.vx
        vy_arr = self.vy
        vz_arr = self.vz

        for px, py, pz in candidates:
            du_sq = (px - ux) ** 2 + (py - uy) ** 2 + (pz - uz) ** 2
            dv_sq = (px - vx_) ** 2 + (py - vy_) ** 2 + (pz - vz_) ** 2
            if du_sq > max_disp_sq or dv_sq > max_disp_sq:
                continue

            valid = True
            min_q = 1.0
            distort_sum = 0.0
            distort_w = 0.0
            max_distort = 0.0

            for _, v1, v2, onx, ony, onz, oarea in adj_data:
                nnx, nny, nnz, narea, nq, _, _, _ = _tri_geom_scalar(
                    px, py, pz,
                    vx_arr[v1], vy_arr[v1], vz_arr[v1],
                    vx_arr[v2], vy_arr[v2], vz_arr[v2],
                )
                if narea < 1e-11:
                    valid = False
                    break
                if oarea >= 1e-11:
                    dot = nnx * onx + nny * ony + nnz * onz
                    if dot < 0.25:
                        valid = False
                        break
                    dist = 1.0 - dot
                    if dist > max_distort:
                        max_distort = dist
                    distort_sum += dist * oarea
                    distort_w += oarea
                if nq < min_q:
                    min_q = nq

            if not valid:
                continue

            mean_distort = (distort_sum / distort_w) if distort_w > 1e-20 else 0.0
            score = min_q - 1.5 * mean_distort - 0.5 * max_distort
            if score > best_score:
                best_score = score
                best_pos = (px, py, pz)

        if best_pos is None:
            return False, -1

        # Commit atomic closed 2-manifold edge collapse: keep u, remove v
        self.vx[u], self.vy[u], self.vz[u] = best_pos
        self.f_alive[f0] = 0
        self.f_alive[f1] = 0
        self.v_alive[v] = 0

        vf_u.discard(f0)
        vf_u.discard(f1)
        vf_v.discard(f0)
        vf_v.discard(f1)
        self.v_faces[a].discard(f0)
        self.v_faces[b].discard(f1)

        del self.edge_faces[key]
        nbr_u.discard(v)
        nbr_v.discard(u)

        # Merge edges (u, a) & (v, a) -> (u, a), and (u, b) & (v, b) -> (u, b)
        ek_ua = _ek(u, a)
        ek_va = _ek(v, a)
        efs_ua = self.edge_faces[ek_ua]
        efs_va = self.edge_faces.pop(ek_va)
        f_ua = efs_ua[0] if efs_ua[1] == f0 else efs_ua[1]
        f_va = efs_va[0] if efs_va[1] == f0 else efs_va[1]
        self.edge_faces[ek_ua] = [f_ua, f_va]

        ek_ub = _ek(u, b)
        ek_vb = _ek(v, b)
        efs_ub = self.edge_faces[ek_ub]
        efs_vb = self.edge_faces.pop(ek_vb)
        f_ub = efs_ub[0] if efs_ub[1] == f1 else efs_ub[1]
        f_vb = efs_vb[0] if efs_vb[1] == f1 else efs_vb[1]
        self.edge_faces[ek_ub] = [f_ub, f_vb]

        self.v_nbrs[a].discard(v)
        self.v_nbrs[b].discard(v)

        # Re-link all other edges incident to v onto u
        for w in nbr_v:
            if w == a or w == b:
                continue
            efs_vw = self.edge_faces.pop(_ek(v, w))
            self.edge_faces[_ek(u, w)] = efs_vw
            self.v_nbrs[w].discard(v)
            self.v_nbrs[w].add(u)
            nbr_u.add(w)

        # Replace vertex v -> u in all surviving faces of v
        for fid in vf_v:
            i, j, k = self.f_tri[fid]
            if i == v:
                self.f_tri[fid] = (u, j, k)
            elif j == v:
                self.f_tri[fid] = (i, u, k)
            else:
                self.f_tri[fid] = (i, j, u)
            vf_u.add(fid)

        vf_v.clear()
        nbr_v.clear()
        self.is_base[u] = u_base or v_base
        self.is_base_rim[u] = u_rim or v_rim
        self.is_exact_zbase[u] = self.is_exact_zbase[u] or self.is_exact_zbase[v]

        return True, u

    def try_flip_edge(
        self,
        ek: tuple[int, int],
        fold_deg: float,
    ) -> tuple[bool, list[tuple[int, int]]]:
        """
        Attempt to flip a folded (>fold_deg) interior edge (u, v) -> (a, b)
        preserving closed 2-manifoldness, outward orientation, and base-cap
        vertices without introducing any new >90 deg folds.
        Returns (accepted, list_of_5_quad_edges_to_recheck).
        """
        efs = self.edge_faces.get(ek)
        if efs is None or len(efs) != 2:
            return False, []
        f0, f1 = efs[0], efs[1]
        if not self.f_alive[f0] or not self.f_alive[f1] or f0 == f1:
            return False, []

        quad = self._oriented_quad(ek[0], ek[1], f0, f1)
        if quad is None:
            return False, []
        u, v, a, b, f0, f1 = quad

        # Preserve base cap vertices and rim completely
        if self.is_base[u] or self.is_base[v] or self.is_base[a] or self.is_base[b]:
            return False, []

        # Topological manifold guards: diagonal (a, b) must not exist, deg(u), deg(v) >= 4
        if b in self.v_nbrs[a]:
            return False, []
        if len(self.v_nbrs[u]) < 4 or len(self.v_nbrs[v]) < 4:
            return False, []

        # Original geometry of f0=(u, v, a) and f1=(v, u, b)
        ux, uy, uz = self.vx[u], self.vy[u], self.vz[u]
        vx_, vy_, vz_ = self.vx[v], self.vy[v], self.vz[v]
        ax, ay, az = self.vx[a], self.vy[a], self.vz[a]
        bx, by, bz = self.vx[b], self.vy[b], self.vz[b]

        n0x, n0y, n0z, area0_old, q0_old, _, _, _ = _tri_geom_scalar(
            ux, uy, uz, vx_, vy_, vz_, ax, ay, az
        )
        n1x, n1y, n1z, area1_old, q1_old, _, _, _ = _tri_geom_scalar(
            vx_, vy_, vz_, ux, uy, uz, bx, by, bz
        )
        if area0_old < 1e-14 or area1_old < 1e-14:
            return False, []

        dih_center_old = _dihedral_deg(n0x, n0y, n0z, n1x, n1y, n1z)
        if dih_center_old <= fold_deg:
            return False, []

        # Candidate flipped triangles preserving CCW outer boundary u->b->v->a->u:
        # f0_new = (a, u, b), f1_new = (b, v, a)
        nn0x, nn0y, nn0z, area0_new, q0_new, _, _, _ = _tri_geom_scalar(
            ax, ay, az, ux, uy, uz, bx, by, bz
        )
        nn1x, nn1y, nn1z, area1_new, q1_new, _, _, _ = _tri_geom_scalar(
            bx, by, bz, vx_, vy_, vz_, ax, ay, az
        )
        if area0_new < 1e-11 or area1_new < 1e-11:
            return False, []

        dih_center_new = _dihedral_deg(nn0x, nn0y, nn0z, nn1x, nn1y, nn1z)
        if dih_center_new >= 75.0:
            return False, []

        # Fetch the 4 outer quad edges and their external neighbor face normals
        ek_au = _ek(a, u)
        ek_va = _ek(v, a)
        ek_ub = _ek(u, b)
        ek_bv = _ek(b, v)

        efs_au = self.edge_faces.get(ek_au)
        efs_va = self.edge_faces.get(ek_va)
        efs_ub = self.edge_faces.get(ek_ub)
        efs_bv = self.edge_faces.get(ek_bv)
        if (
            efs_au is None or len(efs_au) != 2
            or efs_va is None or len(efs_va) != 2
            or efs_ub is None or len(efs_ub) != 2
            or efs_bv is None or len(efs_bv) != 2
        ):
            return False, []

        ext_au = efs_au[0] if efs_au[1] == f0 else efs_au[1]
        ext_va = efs_va[0] if efs_va[1] == f0 else efs_va[1]
        ext_ub = efs_ub[0] if efs_ub[1] == f1 else efs_ub[1]
        ext_bv = efs_bv[0] if efs_bv[1] == f1 else efs_bv[1]

        nau_x, nau_y, nau_z, a_au, _, _, _, _ = self._face_geom(ext_au)
        nva_x, nva_y, nva_z, a_va, _, _, _, _ = self._face_geom(ext_va)
        nub_x, nub_y, nub_z, a_ub, _, _, _, _ = self._face_geom(ext_ub)
        nbv_x, nbv_y, nbv_z, a_bv, _, _, _, _ = self._face_geom(ext_bv)

        dih_au_old = _dihedral_deg(n0x, n0y, n0z, nau_x, nau_y, nau_z) if a_au >= 1e-14 else 0.0
        dih_va_old = _dihedral_deg(n0x, n0y, n0z, nva_x, nva_y, nva_z) if a_va >= 1e-14 else 0.0
        dih_ub_old = _dihedral_deg(n1x, n1y, n1z, nub_x, nub_y, nub_z) if a_ub >= 1e-14 else 0.0
        dih_bv_old = _dihedral_deg(n1x, n1y, n1z, nbv_x, nbv_y, nbv_z) if a_bv >= 1e-14 else 0.0

        dih_au_new = _dihedral_deg(nn0x, nn0y, nn0z, nau_x, nau_y, nau_z) if a_au >= 1e-14 else 0.0
        dih_ub_new = _dihedral_deg(nn0x, nn0y, nn0z, nub_x, nub_y, nub_z) if a_ub >= 1e-14 else 0.0
        dih_bv_new = _dihedral_deg(nn1x, nn1y, nn1z, nbv_x, nbv_y, nbv_z) if a_bv >= 1e-14 else 0.0
        dih_va_new = _dihedral_deg(nn1x, nn1y, nn1z, nva_x, nva_y, nva_z) if a_va >= 1e-14 else 0.0

        # Never introduce a new >90 deg fold on any outer quad edge (nor worsen an existing >90 edge)
        for d_old, d_new in (
            (dih_au_old, dih_au_new),
            (dih_va_old, dih_va_new),
            (dih_ub_old, dih_ub_new),
            (dih_bv_old, dih_bv_new),
        ):
            if d_old <= 90.0 and d_new > 90.0:
                return False, []
            if d_old > 90.0 and d_new > d_old + 1e-3:
                return False, []

        max_dih_old = max(dih_center_old, dih_au_old, dih_va_old, dih_ub_old, dih_bv_old)
        max_dih_new = max(dih_center_new, dih_au_new, dih_va_new, dih_ub_new, dih_bv_new)

        has_low_q = (q0_old < 0.35) or (q1_old < 0.35)
        reduces_max_dih = max_dih_new < max_dih_old - 1e-3
        if not (has_low_q or reduces_max_dih):
            return False, []

        # Outward orientation preservation against local external neighborhood
        ex_x = nau_x * a_au + nva_x * a_va + nub_x * a_ub + nbv_x * a_bv
        ex_y = nau_y * a_au + nva_y * a_va + nub_y * a_ub + nbv_y * a_bv
        ex_z = nau_z * a_au + nva_z * a_va + nub_z * a_ub + nbv_z * a_bv
        ex_norm = math.sqrt(ex_x * ex_x + ex_y * ex_y + ex_z * ex_z)
        ex_area_sum = a_au + a_va + a_ub + a_bv
        if ex_area_sum > 1e-14 and ex_norm > 0.25 * ex_area_sum:
            inv_ex = 1.0 / ex_norm
            ux_e, uy_e, uz_e = ex_x * inv_ex, ex_y * inv_ex, ex_z * inv_ex
            if (nn0x * ux_e + nn0y * uy_e + nn0z * uz_e) <= 0.1:
                return False, []
            if (nn1x * ux_e + nn1y * uy_e + nn1z * uz_e) <= 0.1:
                return False, []

        # Commit atomic closed 2-manifold edge flip: (u, v) -> (a, b)
        self.f_tri[f0] = (a, u, b)
        self.f_tri[f1] = (b, v, a)

        del self.edge_faces[ek]
        ek_ab = _ek(a, b)
        self.edge_faces[ek_ab] = [f0, f1]

        # Update moved edges: (u, b) moves f1->f0, (v, a) moves f0->f1
        self.edge_faces[ek_ub] = [f0, ext_ub]
        self.edge_faces[ek_va] = [f1, ext_va]

        self.v_nbrs[u].discard(v)
        self.v_nbrs[v].discard(u)
        self.v_nbrs[a].add(b)
        self.v_nbrs[b].add(a)

        self.v_faces[u].discard(f1)
        self.v_faces[v].discard(f0)
        self.v_faces[a].add(f1)
        self.v_faces[b].add(f0)

        return True, [ek_ab, ek_au, ek_ub, ek_bv, ek_va]

    def run_collapse_pass(self, sliver_q_thresh: float, max_disp: float) -> int:
        """Run one lazy dirty-queue pass of degenerate & sliver edge collapses."""
        seed: list[tuple[int, float, int]] = []
        f_alive = self.f_alive
        for fid in range(self.n_f_orig):
            if not f_alive[fid]:
                continue
            _, _, _, area, q, _, _, _ = self._face_geom(fid)
            if area < 1e-9 or q < sliver_q_thresh:
                seed.append((0 if area < 1e-9 else 1, q, fid))

        seed.sort()
        queue: deque[int] = deque()
        in_queue = bytearray(self.n_f_orig)
        for _, _, fid in seed:
            queue.append(fid)
            in_queue[fid] = 1

        collapses = 0
        while queue:
            fid = queue.popleft()
            in_queue[fid] = 0
            if not f_alive[fid]:
                continue

            i, j, k = self.f_tri[fid]
            _, _, _, area, q, l01_sq, l12_sq, l20_sq = _tri_geom_scalar(
                self.vx[i], self.vy[i], self.vz[i],
                self.vx[j], self.vy[j], self.vz[j],
                self.vx[k], self.vy[k], self.vz[k],
            )
            if area >= 1e-9 and q >= sliver_q_thresh:
                continue

            # Pick shortest edge of the triangle
            if l01_sq <= l12_sq and l01_sq <= l20_sq:
                u, v = i, j
            elif l12_sq <= l20_sq:
                u, v = j, k
            else:
                u, v = k, i

            ok, kept = self.try_collapse_edge(u, v, max_disp)
            if ok:
                collapses += 1
                for nfid in self.v_faces[kept]:
                    if f_alive[nfid] and not in_queue[nfid]:
                        in_queue[nfid] = 1
                        queue.append(nfid)

        return collapses

    def run_flip_pass(self, fold_deg: float) -> int:
        """Run one lazy dirty-queue pass of folded (>fold_deg) dihedral edge flips."""
        seed: list[tuple[float, tuple[int, int]]] = []
        for ek, efs in self.edge_faces.items():
            if len(efs) != 2:
                continue
            f0, f1 = efs[0], efs[1]
            if not self.f_alive[f0] or not self.f_alive[f1]:
                continue
            n0x, n0y, n0z, a0, _, _, _, _ = self._face_geom(f0)
            n1x, n1y, n1z, a1, _, _, _, _ = self._face_geom(f1)
            if a0 < 1e-14 or a1 < 1e-14:
                continue
            deg = _dihedral_deg(n0x, n0y, n0z, n1x, n1y, n1z)
            if deg > fold_deg:
                seed.append((-deg, ek))

        seed.sort()
        queue: deque[tuple[int, int]] = deque()
        in_queue: set[tuple[int, int]] = set()
        for _, ek in seed:
            queue.append(ek)
            in_queue.add(ek)

        flips = 0
        max_ops = max(len(self.edge_faces), 100_000)
        while queue and flips < max_ops:
            ek = queue.popleft()
            in_queue.discard(ek)
            if ek not in self.edge_faces:
                continue
            ok, dirty_edges = self.try_flip_edge(ek, fold_deg)
            if ok:
                flips += 1
                for dek in dirty_edges:
                    if dek in self.edge_faces and dek not in in_queue:
                        in_queue.add(dek)
                        queue.append(dek)

        return flips

    def inspect_micro_pinhole_handles(self) -> dict[str, Any]:
        """
        Conservative, read-only inspection of microscopic pinhole handles
        (loop diameter < 2 * median_edge_len). Does NOT modify mesh topology.
        """
        thresh = 2.0 * self.median_edge_len
        thresh_sq = thresh * thresh
        short_edge_sq = (self.median_edge_len) ** 2

        vx_arr = self.vx
        vy_arr = self.vy
        vz_arr = self.vz
        v_nbrs = self.v_nbrs

        # 1. Exact non-face 3-cycles (pinched waists / 3-edge handles)
        seen_3cycles: set[tuple[int, int, int]] = set()
        micro_3cycles: list[tuple[int, int, int, float, float]] = []

        for (u, v), efs in self.edge_faces.items():
            if len(efs) != 2:
                continue
            f0, f1 = efs[0], efs[1]
            t0 = self.f_tri[f0]
            t1 = self.f_tri[f1]
            a = t0[0] + t0[1] + t0[2] - u - v
            b = t1[0] + t1[1] + t1[2] - u - v

            common = v_nbrs[u] & v_nbrs[v]
            if len(common) <= 2:
                continue
            for w in common:
                if w == a or w == b:
                    continue
                tri = tuple(sorted((u, v, w)))
                if tri in seen_3cycles:
                    continue
                seen_3cycles.add(tri)
                p0, p1, p2 = tri
                d01_sq = (vx_arr[p1] - vx_arr[p0]) ** 2 + (vy_arr[p1] - vy_arr[p0]) ** 2 + (vz_arr[p1] - vz_arr[p0]) ** 2
                d12_sq = (vx_arr[p2] - vx_arr[p1]) ** 2 + (vy_arr[p2] - vy_arr[p1]) ** 2 + (vz_arr[p2] - vz_arr[p1]) ** 2
                d20_sq = (vx_arr[p0] - vx_arr[p2]) ** 2 + (vy_arr[p0] - vy_arr[p2]) ** 2 + (vz_arr[p0] - vz_arr[p2]) ** 2
                diam_sq = max(d01_sq, d12_sq, d20_sq)
                if diam_sq < thresh_sq:
                    perim = math.sqrt(d01_sq) + math.sqrt(d12_sq) + math.sqrt(d20_sq)
                    micro_3cycles.append((p0, p1, p2, math.sqrt(diam_sq), perim))

        # 2. Non-chordal, non-hub 4-cycles on short edges (< 2 * median_edge_len)
        seen_4cycles: set[tuple[int, int, int, int]] = set()
        micro_4cycles: list[tuple[int, int, int, int, float]] = []
        short_nbrs: dict[int, list[int]] = {}
        for (u, v) in self.edge_faces:
            d_sq = (vx_arr[v] - vx_arr[u]) ** 2 + (vy_arr[v] - vy_arr[u]) ** 2 + (vz_arr[v] - vz_arr[u]) ** 2
            if d_sq < short_edge_sq:
                short_nbrs.setdefault(u, []).append(v)
                short_nbrs.setdefault(v, []).append(u)

        for u, unbrs in short_nbrs.items():
            if len(unbrs) < 2:
                continue
            unbrs_set = v_nbrs[u]
            n_u = len(unbrs)
            for idx_i in range(n_u):
                a = unbrs[idx_i]
                if a < u:
                    continue
                na = short_nbrs.get(a)
                if not na:
                    continue
                for idx_j in range(idx_i + 1, n_u):
                    b = unbrs[idx_j]
                    if b < u or b in v_nbrs[a]:
                        continue
                    nb_set = v_nbrs[b]
                    for w in na:
                        if w <= u or w == a or w == b or w in unbrs_set or w not in nb_set:
                            continue
                        # Reject contractible 4-fan around a single hub vertex
                        if v_nbrs[u] & v_nbrs[a] & v_nbrs[w] & v_nbrs[b]:
                            continue
                        quad_key = tuple(sorted((u, a, w, b)))
                        if quad_key in seen_4cycles:
                            continue
                        seen_4cycles.add(quad_key)
                        pts = (u, a, w, b)
                        max_d_sq = 0.0
                        for p_i in range(4):
                            vi = pts[p_i]
                            for p_j in range(p_i + 1, 4):
                                vj = pts[p_j]
                                d_sq = (
                                    (vx_arr[vj] - vx_arr[vi]) ** 2
                                    + (vy_arr[vj] - vy_arr[vi]) ** 2
                                    + (vz_arr[vj] - vz_arr[vi]) ** 2
                                )
                                if d_sq > max_d_sq:
                                    max_d_sq = d_sq
                        if max_d_sq < thresh_sq:
                            micro_4cycles.append((u, a, w, b, math.sqrt(max_d_sq)))

        # Group overlapping candidate microscopic loops into spatial clusters
        loop_verts: list[set[int]] = []
        loop_diams: list[float] = []
        for p0, p1, p2, diam, _ in micro_3cycles:
            loop_verts.append({p0, p1, p2})
            loop_diams.append(diam)
        for p0, p1, p2, p3, diam in micro_4cycles:
            loop_verts.append({p0, p1, p2, p3})
            loop_diams.append(diam)

        n_loops = len(loop_verts)
        visited = [False] * n_loops
        v_to_loops: dict[int, list[int]] = {}
        for lid, vs in enumerate(loop_verts):
            for vid in vs:
                v_to_loops.setdefault(vid, []).append(lid)

        n_clusters = 0
        for lid in range(n_loops):
            if visited[lid]:
                continue
            n_clusters += 1
            stack = [lid]
            visited[lid] = True
            while stack:
                cur = stack.pop()
                for vid in loop_verts[cur]:
                    for nlid in v_to_loops[vid]:
                        if not visited[nlid]:
                            visited[nlid] = True
                            stack.append(nlid)

        alive_v = sum(self.v_alive)
        alive_f = sum(self.f_alive)
        alive_e = len(self.edge_faces)
        euler = alive_v - alive_e + alive_f
        genus = (2 - euler) // 2

        return {
            "mode": "inspect_only_no_deletion",
            "deleted_handles": 0,
            "euler": int(euler),
            "genus": int(genus),
            "median_edge_len": round(self.median_edge_len, 8),
            "micro_threshold_len": round(thresh, 8),
            "non_face_3cycles_total": len(seen_3cycles),
            "non_face_3cycles_micro": len(micro_3cycles),
            "non_hub_4cycles_micro": len(micro_4cycles),
            "micro_pinhole_candidate_clusters": int(n_clusters),
            "min_micro_loop_diameter": round(min(loop_diams), 8) if loop_diams else None,
            "max_micro_loop_diameter": round(max(loop_diams), 8) if loop_diams else None,
        }

    def export_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Compact alive vertices & faces into contiguous float32/int32 arrays."""
        remap = [-1] * self.n_v_orig
        out_verts: list[tuple[float, float, float]] = []
        for vid in range(self.n_v_orig):
            if self.v_alive[vid] and self.v_faces[vid]:
                remap[vid] = len(out_verts)
                out_verts.append((self.vx[vid], self.vy[vid], self.vz[vid]))

        out_faces: list[tuple[int, int, int]] = []
        for fid in range(self.n_f_orig):
            if self.f_alive[fid]:
                i, j, k = self.f_tri[fid]
                ri, rj, rk = remap[i], remap[j], remap[k]
                if ri < 0 or rj < 0 or rk < 0:
                    raise RuntimeError(f"Alive face {fid} references dead vertex ({i}, {j}, {k}).")
                out_faces.append((ri, rj, rk))

        verts_np = np.ascontiguousarray(out_verts, dtype=np.float32)
        faces_np = np.ascontiguousarray(out_faces, dtype=np.int32)
        return verts_np, faces_np


def _assert_post_conditions(
    before: dict[str, Any],
    after: dict[str, Any],
    verts_out: np.ndarray,
    faces_out: np.ndarray,
) -> None:
    """Enforce strict watertight closed 2-manifold post-conditions before saving."""
    if verts_out.ndim != 2 or verts_out.shape[1] != 3 or len(verts_out) == 0:
        raise AssertionError(f"Invalid output verts shape: {verts_out.shape}")
    if faces_out.ndim != 2 or faces_out.shape[1] != 3 or len(faces_out) == 0:
        raise AssertionError(f"Invalid output faces shape: {faces_out.shape}")
    if not after["all_finite"]:
        raise AssertionError("Output mesh contains non-finite vertex coordinates.")
    if not after["valid_indices"] or not after["distinct_face_verts"]:
        raise AssertionError("Output mesh contains invalid or degenerate face indices.")
    if after["duplicate_faces"] != 0:
        raise AssertionError(f"Output mesh has {after['duplicate_faces']} duplicate faces.")
    if after["unreferenced_verts"] != 0:
        raise AssertionError(f"Output mesh has {after['unreferenced_verts']} unreferenced vertices.")
    if after["open_edges"] != 0:
        raise AssertionError(f"Post-condition failed: open_edges={after['open_edges']} != 0")
    if after["non_manifold_edges"] != 0:
        raise AssertionError(
            f"Post-condition failed: non_manifold_edges={after['non_manifold_edges']} != 0"
        )
    if after["inconsistent_edges"] != 0:
        raise AssertionError(
            f"Post-condition failed: inconsistent_edges={after['inconsistent_edges']} != 0"
        )
    if after["n_components"] != 1:
        raise AssertionError(f"Post-condition failed: n_components={after['n_components']} != 1")

    vol_before = float(before["signed_volume"])
    vol_after = float(after["signed_volume"])
    if vol_before > 0.0 and vol_after <= 0.0:
        raise AssertionError(
            f"Post-condition failed: outward orientation flipped (vol {vol_before} -> {vol_after})"
        )
    if vol_before < 0.0 and vol_after >= 0.0:
        raise AssertionError(
            f"Post-condition failed: outward orientation flipped (vol {vol_before} -> {vol_after})"
        )
    if abs(vol_before) > 1e-9 and abs(vol_after) < 0.5 * abs(vol_before):
        raise AssertionError(
            f"Post-condition failed: excessive volume collapse ({vol_before} -> {vol_after})"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 3 v4 Step 1: Strict watertight closed 2-manifold mesh cleaner."
    )
    p.add_argument(
        "--in-npz",
        type=str,
        default=str(SCRIPT_DIR.parent / "s3_02_mt_raw_mesh.npz"),
        help="Input raw mesh NPZ (default: ../s3_02_mt_raw_mesh.npz).",
    )
    p.add_argument(
        "--out-npz",
        type=str,
        default=str(SCRIPT_DIR / "v4_01_cleaned_mesh.npz"),
        help="Output cleaned mesh NPZ (default: v4_01_cleaned_mesh.npz).",
    )
    p.add_argument(
        "--out-json",
        type=str,
        default=str(SCRIPT_DIR / "v4_01_clean_summary.json"),
        help="Output JSON audit summary (default: v4_01_clean_summary.json).",
    )
    p.add_argument(
        "--sliver-q-thresh",
        type=float,
        default=0.12,
        help="Mean-ratio triangle quality threshold for sliver collapse (default: 0.12).",
    )
    p.add_argument(
        "--fold-deg",
        type=float,
        default=90.0,
        help="Dihedral angle threshold in degrees for folded edge flips (default: 90.0).",
    )
    p.add_argument(
        "--max-passes",
        type=int,
        default=4,
        help="Maximum alternating collapse+flip passes (default: 4).",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Requested compute device label (default: cuda; topology editing runs on CPU).",
    )
    return p


def main() -> None:
    t0 = time.perf_counter()
    args = build_arg_parser().parse_args()

    in_path = Path(args.in_npz).resolve()
    out_npz_path = Path(args.out_npz).resolve()
    out_json_path = Path(args.out_json).resolve()

    verts_in, faces_in, z_base_in = _load_input_npz(in_path)
    z_base_source = "input_npz" if z_base_in is not None else "min_z_fallback"
    z_base_val = z_base_in if z_base_in is not None else float(verts_in[:, 2].min())

    before = audit_mesh(
        verts_in,
        faces_in,
        sliver_q_thresh=args.sliver_q_thresh,
        fold_deg=args.fold_deg,
    )
    if (
        before["open_edges"] != 0
        or before["non_manifold_edges"] != 0
        or before["n_components"] != 1
        or not before["all_finite"]
    ):
        raise ValueError(
            "Input mesh must be a finite, single-component, watertight closed 2-manifold "
            f"(got open={before['open_edges']}, nm={before['non_manifold_edges']}, "
            f"comp={before['n_components']}, finite={before['all_finite']})."
        )

    median_edge_len = float(before["median_edge_len"])
    max_collapse_disp = 0.65 * median_edge_len

    mesh = WatertightManifoldMesh(
        verts=verts_in,
        faces=faces_in,
        z_base=z_base_in,
        median_edge_len=median_edge_len,
    )
    pinhole_before = mesh.inspect_micro_pinhole_handles()

    total_collapses = 0
    total_flips = 0
    pass_logs: list[dict[str, Any]] = []

    for pass_idx in range(1, max(int(args.max_passes), 0) + 1):
        tp0 = time.perf_counter()
        n_col = mesh.run_collapse_pass(
            sliver_q_thresh=float(args.sliver_q_thresh),
            max_disp=max_collapse_disp,
        )
        n_flip = mesh.run_flip_pass(fold_deg=float(args.fold_deg))
        tp1 = time.perf_counter()

        total_collapses += n_col
        total_flips += n_flip
        pass_logs.append(
            {
                "pass": pass_idx,
                "collapses": int(n_col),
                "flips": int(n_flip),
                "runtime_s": round(tp1 - tp0, 3),
            }
        )
        print(
            f"[pass {pass_idx}/{args.max_passes}] collapses={n_col} flips={n_flip} "
            f"({tp1 - tp0:.2f}s)",
            flush=True,
        )
        if n_col == 0 and n_flip == 0:
            break

    pinhole_after = mesh.inspect_micro_pinhole_handles()
    verts_out, faces_out = mesh.export_arrays()

    after = audit_mesh(
        verts_out,
        faces_out,
        sliver_q_thresh=args.sliver_q_thresh,
        fold_deg=args.fold_deg,
    )
    _assert_post_conditions(before, after, verts_out, faces_out)

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz_path,
        verts=np.ascontiguousarray(verts_out, dtype=np.float32),
        faces=np.ascontiguousarray(faces_out, dtype=np.int32),
        z_base=np.float32(z_base_val),
    )

    runtime_s = round(time.perf_counter() - t0, 3)
    summary: dict[str, Any] = {
        "in_npz": str(in_path),
        "out_npz": str(out_npz_path),
        "out_json": str(out_json_path),
        "params": {
            "sliver_q_thresh": float(args.sliver_q_thresh),
            "fold_deg": float(args.fold_deg),
            "max_passes": int(args.max_passes),
            "device_requested": str(args.device),
            "execution_backend": "cpu_compact_adjacency",
            "z_base": round(float(z_base_val), 6),
            "z_base_source": z_base_source,
            "median_edge_len": round(median_edge_len, 8),
            "max_collapse_disp": round(max_collapse_disp, 8),
        },
        "before": before,
        "after": after,
        "collapses": int(total_collapses),
        "flips": int(total_flips),
        "passes": pass_logs,
        "pinhole_handle_report": {
            "before": pinhole_before,
            "after": pinhole_after,
        },
        "post_conditions_passed": True,
        "runtime_s": runtime_s,
    }
    out_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"[v4_01_mesh_clean] DONE in {runtime_s:.2f}s | "
        f"V: {before['V']}->{after['V']}, F: {before['F']}->{after['F']} | "
        f"q<0.3: {before['q_lt_0_3_pct']:.2f}%->{after['q_lt_0_3_pct']:.2f}%, "
        f"q<0.1: {before['q_lt_0_1_pct']:.2f}%->{after['q_lt_0_1_pct']:.2f}%, "
        f">90deg: {before['dih_gt_90_pct']:.2f}%->{after['dih_gt_90_pct']:.2f}%, "
        f"5-30deg: {before['dih_5_30_pct']:.2f}%->{after['dih_5_30_pct']:.2f}% | "
        f"collapses={total_collapses}, flips={total_flips}",
        flush=True,
    )


if __name__ == "__main__":
    main()
