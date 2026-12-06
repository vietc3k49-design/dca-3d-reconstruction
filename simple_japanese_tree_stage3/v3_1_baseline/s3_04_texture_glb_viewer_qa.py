#!/usr/bin/env python3
"""
Stage 3.3 Standalone Pipeline (v3):
  1. Clay Audit Gate Check (`s3_03_clay_audit.json`, supports `--force-bake`)
  2. Watertight-Guaranteed QEM Ladder (`pyfqmr` 0/0 ladder + tiny hole seal + watertight fallback)
     + `xatlas` 2048x2048 UV Unwrap + Hard-Edge Crease Normal Splitting (`neg_dot == 0`)
  3. Anti-Bleed GPU Multi-View Texture Bake from 18 Train RGBA Views (12 whole 512px + 6 closeup 768px)
     - GPU Z-buffer + 3x3 depth-discontinuity edge mask per view -> UV G-buffer (`g_pos, g_nrm, g_fid, g_bary`)
     - Occlusion & depth-edge checked projection (Top-5 views + color-median outlier rejection L1 <= 0.14)
     - Zero-garbage 2-stage Mesh-Surface Harmonic Diffusion crevice fill (strictly from `seen_mask`, no splat colors)
     - 60-step PyTorch CUDA Differentiable Texture Refinement against un-dilated RGB (`L1 + edge-preserving TV`)
  4. Photometric Audit on 12 whole + 6 train closeups + 2 holdout closeups (PSNR, SSIM, Silhouette IoU)
  5. Sloyd-Valid glTF 2.0 `.GLB` Export (`Y-up`, `y_min=0`, outward winding, embedded 2048x2048 PNG,
     `metallic=0.0`, `roughness=0.85`, NO `COLOR_0`) + Structural & Watertight Validation
  6. Self-Contained Offline WebGL 2.0 Interactive Viewer (`simple_japanese_tree_stage3_viewer.html`)
     - `#version 300 es`, BOTH `precision highp float;` AND `precision highp int;` in VS & FS
     - NO `bitfieldExtract`, compact HUD (`width <= 300px`, `flex-wrap: nowrap`)
     - Modes: Textured | Clay MT+DCA | Crease z_e | Old TSDF Clay + Wireframe toggle
     - Presets: Full Front, Full Top, Closeup Left, Closeup Right
     - QA hooks: `window.__viewerReady`, `__setViewMode`, `__setCamera`, `__getStats`
  7. Playwright Headless Edge QA + Multi-Panel Final Poster (`s3_04_final_poster.png`)
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
import xatlas


DEFAULT_STAGE3_DIR = Path(__file__).resolve().parent
DEFAULT_SCENE_ROOT = DEFAULT_STAGE3_DIR.parent

R_ZUP_TO_YUP = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
    dtype=np.float32,
)

GLB_MAGIC = 0x46546C67
GLB_VERSION = 2
CHUNK_TYPE_JSON = 0x4E4F534A
CHUNK_TYPE_BIN = 0x004E4942
SH_C0 = 0.28209479177387814

DARK_BG = "#0b0f17"
PANEL_BG = "#111827"


# ---------------------------------------------------------------------------
# General Utilities
# ---------------------------------------------------------------------------

def _resolve_device(device: str | torch.device) -> torch.device:
    req = torch.device(device) if isinstance(device, str) else device
    if req.type == "cuda" and torch.cuda.is_available():
        return req
    return torch.device("cpu")


def _cleanup_cuda(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return round(v, 6) if math.isfinite(v) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_sanitize_json(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _safe_unit_normals_np(
    normals: np.ndarray,
    fallback: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    n = np.nan_to_num(np.asarray(normals, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lengths = np.linalg.norm(n, axis=1, keepdims=True)
    fb = np.empty_like(n)
    fb[:, 0], fb[:, 1], fb[:, 2] = fallback
    return np.where(lengths > 1e-8, n / np.maximum(lengths, 1e-8), fb).astype(np.float32)


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit vertex normals."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    vn = np.zeros_like(v, dtype=np.float64)
    if len(f) > 0:
        tri = v[f]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        np.add.at(vn, f[:, 0], fn)
        np.add.at(vn, f[:, 1], fn)
        np.add.at(vn, f[:, 2], fn)
    return _safe_unit_normals_np(vn.astype(np.float32))


def _compute_topology_stats(verts: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    """Compute open edges, non-manifold edges, Euler characteristic, connected components, and watertightness."""
    f = np.asarray(faces, dtype=np.int32)
    n_f = int(len(f))
    if n_f == 0:
        return {
            "open_edges": 0,
            "non_manifold_edges": 0,
            "euler_characteristic": 0,
            "n_components": 0,
            "is_watertight": False,
        }
    uniq_v, inv = np.unique(f, return_inverse=True)
    n_v = int(len(uniq_v))
    fc = inv.reshape(-1, 3)

    e0 = np.sort(fc[:, [0, 1]], axis=1)
    e1 = np.sort(fc[:, [1, 2]], axis=1)
    e2 = np.sort(fc[:, [2, 0]], axis=1)
    edges = np.vstack([e0, e1, e2])
    stride = np.int64(n_v + 1)
    keys = edges[:, 0].astype(np.int64) * stride + edges[:, 1].astype(np.int64)
    uniq_keys, counts = np.unique(keys, return_counts=True)

    open_edges = int(np.count_nonzero(counts == 1))
    non_manifold_edges = int(np.count_nonzero(counts > 2))
    n_e = int(len(uniq_keys))
    euler_characteristic = int(n_v - n_e + n_f)

    u0 = (uniq_keys // stride).astype(np.int32)
    u1 = (uniq_keys % stride).astype(np.int32)
    row = np.concatenate([u0, u1])
    col = np.concatenate([u1, u0])
    adj = csr_matrix((np.ones(len(row), dtype=np.int8), (row, col)), shape=(n_v, n_v))
    n_components, _ = connected_components(adj, directed=False)

    return {
        "open_edges": open_edges,
        "non_manifold_edges": non_manifold_edges,
        "euler_characteristic": euler_characteristic,
        "n_components": int(n_components),
        "is_watertight": bool(open_edges == 0 and non_manifold_edges == 0),
    }


def _check_face_normal_dots(
    verts: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
) -> tuple[float, int, float]:
    """Read-only check of `(v1 - v0) x (v2 - v0) . avg_vertex_normal` -> `(min_dot, n_negative, mean_dot)`."""
    if len(faces) == 0:
        return 1.0, 0, 1.0
    tri = verts[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    cross_nrm = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)
    avg_n = normals[faces].sum(axis=1)
    avg_n = avg_n / np.maximum(np.linalg.norm(avg_n, axis=1, keepdims=True), 1e-12)
    dots = np.sum(cross_nrm * avg_n, axis=1)
    return float(np.min(dots)), int(np.count_nonzero(dots < 0.0)), float(np.mean(dots))


def _orient_mesh_consistently_and_outward(
    verts: np.ndarray,
    faces: np.ndarray,
    orig_verts: np.ndarray | None = None,
    orig_faces: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Propagate consistent half-edge winding across every connected component via BFS
    over manifold edges (edges shared by exactly 2 faces must be traversed in opposite
    directions), then orient each entire component outward via signed volume (for closed
    watertight components) or area-weighted majority dot product against nearest original
    face normals (for open components). Never flips isolated individual faces against
    their manifold neighbors. Recomputes crisp area-weighted vertex normals.
    """
    v = np.asarray(verts, dtype=np.float32)
    f_out = np.asarray(faces, dtype=np.int32).copy()
    n_v = int(len(v))
    n_f = int(len(f_out))
    if n_f == 0:
        return f_out, np.zeros_like(v, dtype=np.float32), {
            "bfs_flipped_faces": 0,
            "components_flipped_outward": 0,
            "faces_flipped_outward": 0,
            "n_manifold_components": 0,
            "closed_components": 0,
            "open_components": 0,
            "min_face_normal_dot": 1.0,
            "neg_face_normal_dot_count": 0,
        }

    stride = np.int64(n_v + 1)
    a = np.concatenate([f_out[:, 0], f_out[:, 1], f_out[:, 2]]).astype(np.int64)
    b = np.concatenate([f_out[:, 1], f_out[:, 2], f_out[:, 0]]).astype(np.int64)
    fids = np.tile(np.arange(n_f, dtype=np.int32), 3)
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    keys = lo * stride + hi
    dirs = np.where(a < b, 1, -1).astype(np.int8)

    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    fs = fids[order]
    ds = dirs[order]

    change = np.empty(len(ks) + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    change[1:-1] = ks[1:] != ks[:-1]
    boundaries = np.flatnonzero(change)
    starts = boundaries[:-1]
    lengths = np.diff(boundaries)

    m_starts = starts[lengths == 2]
    fa = fs[m_starts]
    fb = fs[m_starts + 1]
    rel = (ds[m_starts] == ds[m_starts + 1]).astype(np.int8)
    valid_m = fa != fb
    fa, fb, rel = fa[valid_m], fb[valid_m], rel[valid_m]

    u = np.concatenate([fa, fb])
    w = np.concatenate([fb, fa])
    r = np.concatenate([rel, rel])
    adj_order = np.argsort(u, kind="mergesort")
    u_s = u[adj_order]
    w_s = w[adj_order]
    r_s = r[adj_order]
    deg = np.bincount(u_s, minlength=n_f)
    indptr = np.empty(n_f + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(deg, out=indptr[1:])

    comp_id = np.full(n_f, -1, dtype=np.int32)
    flip_bfs = np.zeros(n_f, dtype=np.int8)
    n_comp = 0
    q: deque[int] = deque()
    w_list = w_s.tolist()
    r_list = r_s.tolist()
    indptr_list = indptr.tolist()

    for seed in range(n_f):
        if comp_id[seed] != -1:
            continue
        comp_id[seed] = n_comp
        flip_bfs[seed] = 0
        q.append(seed)
        while q:
            cur = q.popleft()
            cur_flip = int(flip_bfs[cur])
            p0 = indptr_list[cur]
            p1 = indptr_list[cur + 1]
            for p in range(p0, p1):
                nb = w_list[p]
                if comp_id[nb] == -1:
                    comp_id[nb] = n_comp
                    flip_bfs[nb] = cur_flip ^ r_list[p]
                    q.append(nb)
        n_comp += 1

    bfs_flip_mask = flip_bfs == 1
    n_bfs_flipped = int(np.count_nonzero(bfs_flip_mask))
    if n_bfs_flipped > 0:
        f_out[bfs_flip_mask, 1], f_out[bfs_flip_mask, 2] = (
            f_out[bfs_flip_mask, 2],
            f_out[bfs_flip_mask, 1],
        )

    c_order = np.argsort(comp_id, kind="mergesort")
    c_counts = np.bincount(comp_id, minlength=n_comp)
    c_starts = np.empty(n_comp + 1, dtype=np.int32)
    c_starts[0] = 0
    np.cumsum(c_counts, out=c_starts[1:])

    orig_tree: cKDTree | None = None
    orig_fn: np.ndarray | None = None
    has_orig = (
        orig_verts is not None
        and orig_faces is not None
        and len(orig_faces) > 0
        and len(orig_verts) > 0
    )

    closed_components = 0
    open_components = 0
    components_flipped = 0
    faces_flipped_outward = 0

    for cid in range(n_comp):
        c_fids = c_order[c_starts[cid] : c_starts[cid + 1]]
        f_sub = f_out[c_fids]

        se0 = np.sort(f_sub[:, [0, 1]], axis=1)
        se1 = np.sort(f_sub[:, [1, 2]], axis=1)
        se2 = np.sort(f_sub[:, [2, 0]], axis=1)
        s_edges = np.vstack([se0, se1, se2])
        s_keys = s_edges[:, 0].astype(np.int64) * stride + s_edges[:, 1].astype(np.int64)
        _, s_cnt = np.unique(s_keys, return_counts=True)
        is_closed_comp = bool(len(s_cnt) > 0 and np.all(s_cnt == 2))

        should_flip = False
        used_vol = False
        if is_closed_comp:
            tri_sub = v[f_sub].astype(np.float64)
            center = tri_sub.mean(axis=(0, 1), keepdims=True)
            tri_rel = tri_sub - center
            vol6 = float(
                np.sum(np.einsum("ij,ij->i", tri_rel[:, 0], np.cross(tri_rel[:, 1], tri_rel[:, 2])))
            )
            if abs(vol6) > 1e-12:
                should_flip = vol6 < 0.0
                used_vol = True
                closed_components += 1

        if not used_vol:
            open_components += 1
            if has_orig:
                if orig_tree is None:
                    ov = np.asarray(orig_verts, dtype=np.float32)
                    of = np.asarray(orig_faces, dtype=np.int32)
                    otri = ov[of]
                    ocentroids = otri.mean(axis=1)
                    orig_fn = _safe_unit_normals_np(
                        np.cross(otri[:, 1] - otri[:, 0], otri[:, 2] - otri[:, 0])
                    )
                    orig_tree = cKDTree(ocentroids)
                sub_tri = v[f_sub]
                sub_centroids = sub_tri.mean(axis=1)
                sub_cross = np.cross(sub_tri[:, 1] - sub_tri[:, 0], sub_tri[:, 2] - sub_tri[:, 0])
                sub_areas = np.linalg.norm(sub_cross, axis=1)
                sub_fn = sub_cross / np.maximum(sub_areas[:, None], 1e-12)
                _, nn = orig_tree.query(sub_centroids, k=1, workers=-1)
                weighted_dot = float(np.sum(sub_areas * np.sum(sub_fn * orig_fn[nn], axis=1)))
                should_flip = weighted_dot < 0.0

        if should_flip:
            f_out[c_fids, 1], f_out[c_fids, 2] = f_out[c_fids, 2], f_out[c_fids, 1]
            components_flipped += 1
            faces_flipped_outward += int(len(c_fids))

    n_out = _compute_vertex_normals(v, f_out)
    min_dot, n_neg_dot, _ = _check_face_normal_dots(v, n_out, f_out)
    orient_stats = {
        "bfs_flipped_faces": n_bfs_flipped,
        "components_flipped_outward": components_flipped,
        "faces_flipped_outward": faces_flipped_outward,
        "n_manifold_components": n_comp,
        "closed_components": closed_components,
        "open_components": open_components,
        "min_face_normal_dot": round(float(min_dot), 6),
        "neg_face_normal_dot_count": int(n_neg_dot),
    }
    return f_out, n_out, orient_stats


def _drop_non_manifold_pinch_fins(
    verts: np.ndarray,
    faces: np.ndarray,
    max_iters: int = 3,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Iteratively drop hanging non-manifold fin faces touching both a >2-face edge and a 1-face boundary edge."""
    v_cur = verts
    f_cur = faces
    total_removed = 0
    for _ in range(max_iters):
        if len(f_cur) == 0:
            break
        n_v = int(len(v_cur))
        stride = np.int64(n_v + 1)
        e0 = np.sort(f_cur[:, [0, 1]], axis=1)
        e1 = np.sort(f_cur[:, [1, 2]], axis=1)
        e2 = np.sort(f_cur[:, [2, 0]], axis=1)
        k0 = e0[:, 0].astype(np.int64) * stride + e0[:, 1].astype(np.int64)
        k1 = e1[:, 0].astype(np.int64) * stride + e1[:, 1].astype(np.int64)
        k2 = e2[:, 0].astype(np.int64) * stride + e2[:, 1].astype(np.int64)
        all_k = np.concatenate([k0, k1, k2])
        _, inv, counts = np.unique(all_k, return_inverse=True, return_counts=True)
        if not np.any(counts > 2):
            break
        nf = len(f_cur)
        c0 = counts[inv[:nf]]
        c1 = counts[inv[nf : 2 * nf]]
        c2 = counts[inv[2 * nf :]]
        is_fin = ((c0 > 2) | (c1 > 2) | (c2 > 2)) & ((c0 == 1) | (c1 == 1) | (c2 == 1))
        n_rem = int(np.count_nonzero(is_fin))
        if n_rem == 0 or n_rem >= nf:
            break
        f_cur = f_cur[~is_fin]
        uniq_v, v_inv = np.unique(f_cur, return_inverse=True)
        v_cur = np.ascontiguousarray(v_cur[uniq_v], dtype=np.float32)
        f_cur = np.ascontiguousarray(v_inv.reshape(-1, 3), dtype=np.int32)
        total_removed += n_rem
    return v_cur, f_cur, total_removed


def _compute_face_crease_from_dihedral(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Fallback crease intensity in [0, 1] per face derived from max adjacent dihedral angle."""
    n_f = len(faces)
    if n_f == 0:
        return np.zeros((0,), dtype=np.float32)
    tri = verts[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn = _safe_unit_normals_np(fn)

    e0 = np.sort(faces[:, [0, 1]], axis=1)
    e1 = np.sort(faces[:, [1, 2]], axis=1)
    e2 = np.sort(faces[:, [2, 0]], axis=1)
    edges = np.vstack([e0, e1, e2])
    fids = np.tile(np.arange(n_f, dtype=np.int32), 3)

    keys = edges[:, 0].astype(np.int64) * (int(len(verts)) + 1) + edges[:, 1].astype(np.int64)
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    fs = fids[order]

    same = ks[:-1] == ks[1:]
    idx = np.flatnonzero(same)
    face_crease = np.zeros((n_f,), dtype=np.float32)
    if len(idx) > 0:
        fa = fs[idx]
        fb = fs[idx + 1]
        dots = np.clip(np.sum(fn[fa] * fn[fb], axis=1), -1.0, 1.0)
        angles_deg = np.degrees(np.arccos(dots))
        val = np.clip((angles_deg - 15.0) / 55.0, 0.0, 1.0).astype(np.float32)
        np.maximum.at(face_crease, fa, val)
        np.maximum.at(face_crease, fb, val)
    return face_crease


def _enforce_face_winding(
    verts: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, int, float]:
    """Ensure every triangle has `(v1 - v0) x (v2 - v0) . avg_vertex_normal > 0`."""
    if len(faces) == 0:
        return faces.copy(), 0, 1.0
    f_out = faces.astype(np.int32, copy=True)
    tri = verts[f_out]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    cross_nrm = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)
    avg_n = normals[f_out].sum(axis=1)
    avg_n = avg_n / np.maximum(np.linalg.norm(avg_n, axis=1, keepdims=True), 1e-12)
    dots = np.sum(cross_nrm * avg_n, axis=1)
    bad = dots < 0.0
    n_flipped = int(np.count_nonzero(bad))
    if n_flipped > 0:
        f_out[bad, 1], f_out[bad, 2] = f_out[bad, 2], f_out[bad, 1]
        tri2 = verts[f_out[bad]]
        cross2 = np.cross(tri2[:, 1] - tri2[:, 0], tri2[:, 2] - tri2[:, 0])
        cross2 /= np.maximum(np.linalg.norm(cross2, axis=1, keepdims=True), 1e-12)
        dots[bad] = np.sum(cross2 * avg_n[bad], axis=1)
    return f_out, n_flipped, float(np.min(dots))


def _clean_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray | None = None,
    face_crease: np.ndarray | None = None,
    dca_face_normals: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Remove strictly zero/NaN degenerate triangles and NaN vertices, enforce finite unit normals & outward winding."""
    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"Expected verts shape (V, 3), got {v.shape}")
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError(f"Expected faces shape (F, 3), got {f.shape}")

    n_v = len(v)
    in_bounds = (f[:, 0] >= 0) & (f[:, 0] < n_v) & (f[:, 1] >= 0) & (f[:, 1] < n_v) & (f[:, 2] >= 0) & (f[:, 2] < n_v)
    distinct = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    finite_v = np.all(np.isfinite(v), axis=1)
    keep_f = in_bounds & distinct
    if np.any(keep_f):
        valid_f = f[keep_f]
        fin_tri = finite_v[valid_f[:, 0]] & finite_v[valid_f[:, 1]] & finite_v[valid_f[:, 2]]
        tri0 = v[valid_f[:, 0]].astype(np.float64)
        cross_norm = np.linalg.norm(
            np.cross(
                v[valid_f[:, 1]].astype(np.float64) - tri0,
                v[valid_f[:, 2]].astype(np.float64) - tri0,
            ),
            axis=1,
        )
        sub_keep = fin_tri & (cross_norm >= 1e-15)
        idx_keep = np.flatnonzero(keep_f)[sub_keep]
    else:
        idx_keep = np.zeros((0,), dtype=np.int64)

    f_clean = f[idx_keep]
    fc_clean = (
        np.asarray(face_crease, dtype=np.float32)[idx_keep]
        if face_crease is not None and len(face_crease) == len(f)
        else None
    )
    dca_fn_arr = np.asarray(dca_face_normals, dtype=np.float32) if dca_face_normals is not None else None
    dca_fn_clean = (
        _safe_unit_normals_np(dca_fn_arr[idx_keep])
        if dca_fn_arr is not None and dca_fn_arr.ndim == 2 and dca_fn_arr.shape == (len(f), 3)
        else None
    )

    if len(f_clean) == 0:
        raise ValueError("Mesh has 0 valid non-degenerate triangles after cleaning")

    uniq_v, inv = np.unique(f_clean, return_inverse=True)
    v_clean = np.ascontiguousarray(v[uniq_v], dtype=np.float32)
    f_clean = np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int32)

    if normals is not None and len(normals) == len(v):
        n_clean = _safe_unit_normals_np(normals[uniq_v])
    else:
        n_clean = _compute_vertex_normals(v_clean, f_clean)

    topo_clean = _compute_topology_stats(v_clean, f_clean)
    if not topo_clean["is_watertight"]:
        f_clean, _, _ = _enforce_face_winding(v_clean, n_clean, f_clean)
    else:
        _, _, mean_dot_clean = _check_face_normal_dots(v_clean, n_clean, f_clean)
        if mean_dot_clean < 0.0:
            f_clean, n_clean, _ = _orient_mesh_consistently_and_outward(v_clean, f_clean)
    if fc_clean is None:
        fc_clean = _compute_face_crease_from_dihedral(v_clean, f_clean)
    else:
        fc_clean = np.clip(np.nan_to_num(fc_clean, nan=0.0), 0.0, 1.0).astype(np.float32)

    return v_clean, n_clean, f_clean, fc_clean, dca_fn_clean


def _pick_npz_key(npz: Any, candidates: tuple[str, ...]) -> np.ndarray | None:
    for k in candidates:
        if k in npz.files:
            return np.asarray(npz[k])
    return None


def load_mesh_npz(npz_path: Path, need_crease: bool = True) -> dict[str, Any]:
    """Load mesh NPZ flexibly supporting standard Stage 3 key names."""
    if not npz_path.is_file():
        raise FileNotFoundError(f"Mesh NPZ not found: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as z:
        verts = _pick_npz_key(z, ("verts", "vertices", "v_split", "verts_after", "V", "pos"))
        faces = _pick_npz_key(z, ("faces", "f_split", "faces_after", "F", "tris", "triangles"))
        normals = _pick_npz_key(z, ("vert_normals", "normals", "vertex_normals", "n_split", "normals_after", "N"))
        if verts is None or faces is None:
            raise KeyError(f"Could not find verts/faces keys in {npz_path.name}; available: {z.files}")

        raw_dca_fn = _pick_npz_key(z, ("dca_face_normals", "face_normals", "fn_dca", "normals_face"))
        dca_face_normals = (
            _safe_unit_normals_np(np.asarray(raw_dca_fn, dtype=np.float32))
            if raw_dca_fn is not None
            and np.asarray(raw_dca_fn).ndim == 2
            and np.asarray(raw_dca_fn).shape == (len(faces), 3)
            else None
        )

        face_crease = None
        if need_crease:
            raw_fc = _pick_npz_key(
                z,
                ("face_crease", "crease_face", "z_face", "z_f", "crease_per_face", "crease"),
            )
            if raw_fc is not None and len(raw_fc) == len(faces):
                face_crease = raw_fc.astype(np.float32).reshape(-1)
            else:
                raw_vc = _pick_npz_key(z, ("vertex_crease", "crease_vertex", "z_v", "z_vert"))
                if raw_vc is not None and len(raw_vc) == len(verts):
                    vc = raw_vc.astype(np.float32).reshape(-1)
                    face_crease = vc[faces].mean(axis=1)
                else:
                    # Check edge-based crease arrays if present (e.g. edge_faces + z_e, or crease_edges + crease_z)
                    raw_ze = _pick_npz_key(z, ("crease_z", "z_e", "edge_crease", "crease_e"))
                    raw_ef = _pick_npz_key(z, ("edge_faces", "adj_faces", "edge_adj_faces"))
                    if raw_ze is not None and raw_ef is not None and len(raw_ze) == len(raw_ef):
                        fc = np.zeros((len(faces),), dtype=np.float32)
                        ze = np.clip(raw_ze.astype(np.float32).reshape(-1), 0.0, 1.0)
                        ef = raw_ef.astype(np.int32)
                        valid_a = (ef[:, 0] >= 0) & (ef[:, 0] < len(faces))
                        valid_b = (ef[:, 1] >= 0) & (ef[:, 1] < len(faces))
                        np.maximum.at(fc, ef[valid_a, 0], ze[valid_a])
                        np.maximum.at(fc, ef[valid_b, 1], ze[valid_b])
                        face_crease = fc
                    else:
                        raw_ce = _pick_npz_key(z, ("crease_edges", "edges", "edge_verts", "edge_pairs"))
                        if raw_ze is not None and raw_ce is not None and len(raw_ze) == len(raw_ce) and len(raw_ze) > 0:
                            fc = np.zeros((len(faces),), dtype=np.float32)
                            ze = np.clip(raw_ze.astype(np.float32).reshape(-1), 0.0, 1.0)
                            ce = np.asarray(raw_ce, dtype=np.int64).reshape(-1, 2)
                            ekeys = (np.minimum(ce[:, 0], ce[:, 1]) << 32) | np.maximum(ce[:, 0], ce[:, 1])
                            order = np.argsort(ekeys)
                            sorted_keys = ekeys[order]
                            sorted_ze = ze[order]
                            faces_i64 = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
                            for a_idx, b_idx in ((0, 1), (1, 2), (2, 0)):
                                fa = faces_i64[:, a_idx]
                                fb = faces_i64[:, b_idx]
                                fkeys = (np.minimum(fa, fb) << 32) | np.maximum(fa, fb)
                                pos = np.searchsorted(sorted_keys, fkeys)
                                in_bounds = pos < len(sorted_keys)
                                matched = np.zeros((len(faces_i64),), dtype=bool)
                                matched[in_bounds] = sorted_keys[pos[in_bounds]] == fkeys[in_bounds]
                                if np.any(matched):
                                    fc[matched] = np.maximum(fc[matched], sorted_ze[pos[matched]])
                            face_crease = fc

    v_c, n_c, f_c, fc_c, dca_fn_c = _clean_mesh(
        verts,
        faces,
        normals=normals,
        face_crease=face_crease,
        dca_face_normals=dca_face_normals,
    )
    return {
        "verts": v_c,
        "normals": n_c,
        "faces": f_c,
        "face_crease": fc_c,
        "dca_face_normals": dca_fn_c,
        "source_path": str(npz_path),
    }


def load_splats_npz(splats_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load splat positions and SH0 RGB colors in [0, 1] from `s3_01_come_splats.npz`."""
    if not splats_path.is_file():
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    with np.load(splats_path, allow_pickle=False) as z:
        xyz = _pick_npz_key(z, ("means", "xyz", "positions", "pos", "centers", "points", "verts"))
        rgb = _pick_npz_key(z, ("rgb_sh0", "rgb", "colors", "color", "sh0_rgb"))
        if rgb is None:
            f_dc = _pick_npz_key(z, ("f_dc", "sh0", "features_dc"))
            if f_dc is not None:
                f_dc_f = f_dc.astype(np.float32).reshape(-1, 3)
                rgb = np.clip(0.5 + SH_C0 * f_dc_f, 0.0, 1.0)
        if xyz is None or rgb is None:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

        xyz_f = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
        rgb_f = np.asarray(rgb, dtype=np.float32).reshape(-1, 3)
        if rgb_f.size > 0 and float(np.nanmax(rgb_f)) > 1.5:
            rgb_f = rgb_f * (1.0 / 255.0)
        rgb_f = np.clip(np.nan_to_num(rgb_f, nan=0.5), 0.0, 1.0)

        finite = np.all(np.isfinite(xyz_f), axis=1)
        opac = _pick_npz_key(z, ("opac", "opacities", "opacity", "alpha", "alphas"))
        is_logit = False
        if opac is None:
            opac = _pick_npz_key(z, ("opacity_logit", "opac_logit", "opacities_logit"))
            is_logit = opac is not None
        if opac is not None and len(opac) == len(xyz_f):
            op = opac.astype(np.float32).reshape(-1)
            # Detect logit vs probability
            if is_logit or float(np.nanmin(op)) < -0.05 or float(np.nanmax(op)) > 1.05:
                op = 1.0 / (1.0 + np.exp(-np.clip(op, -20.0, 20.0)))
            keep = finite & (op >= 0.05)
            if int(keep.sum()) >= 64:
                finite = keep

        return np.ascontiguousarray(xyz_f[finite], dtype=np.float32), np.ascontiguousarray(
            rgb_f[finite], dtype=np.float32
        )


def check_clay_gate(clay_audit_json: Path) -> tuple[bool, dict[str, Any]]:
    """Read `s3_03_clay_audit.json` and extract `clay_gate_passed`."""
    data = _read_json(clay_audit_json)
    if not data:
        return False, {}
    if "clay_gate_passed" in data:
        return bool(data["clay_gate_passed"]), data
    for sub_key in ("gate", "audit", "summary"):
        sub = data.get(sub_key)
        if isinstance(sub, dict):
            if "clay_gate_passed" in sub:
                return bool(sub["clay_gate_passed"]), data
            if "passed" in sub:
                return bool(sub["passed"]), data
    if "passed" in data:
        return bool(data["passed"]), data
    return False, data


# ---------------------------------------------------------------------------
# Camera Metadata & RGBA Loading
# ---------------------------------------------------------------------------

def load_cameras_meta(
    meta_path: Path,
    *,
    only_holdout: bool = False,
) -> list[dict[str, Any]]:
    """Load calibrated COLMAP-convention poses from `cameras_meta.json`."""
    if not meta_path.is_file():
        raise FileNotFoundError(f"cameras_meta.json not found: {meta_path}")
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    frames = data.get("frames", [])
    if only_holdout:
        ho = [f for f in frames if bool(f.get("is_holdout", False))]
        frames = ho if ho else frames

    base_dir = meta_path.parent
    poses: list[dict[str, Any]] = []
    for idx, fr in enumerate(frames):
        rel_fp = str(fr["file_path"])
        img_path = (base_dir / rel_fp).resolve()
        w = int(round(float(fr["width"])))
        h = int(round(float(fr["height"])))
        fx = float(fr["fl_x"])
        fy = float(fr["fl_y"])
        cx = float(fr.get("cx", 0.5 * w))
        cy = float(fr.get("cy", 0.5 * h))

        if "w2c_colmap_R" in fr and "w2c_colmap_t" in fr:
            R = np.asarray(fr["w2c_colmap_R"], dtype=np.float32).reshape(3, 3)
            t = np.asarray(fr["w2c_colmap_t"], dtype=np.float32).reshape(3)
            C = (-R.T @ t).astype(np.float32)
        elif "c2w_colmap" in fr:
            c2w = np.asarray(fr["c2w_colmap"], dtype=np.float32).reshape(4, 4)
            R = c2w[:3, :3].T.copy()
            C = c2w[:3, 3].copy()
            t = (-R @ C).astype(np.float32)
        else:
            c2w_gl = np.asarray(fr["transform_matrix"], dtype=np.float32).reshape(4, 4)
            # OpenGL c2w -> COLMAP c2w flips Y and Z columns
            c2w = c2w_gl.copy()
            c2w[:3, 1:3] *= -1.0
            R = c2w[:3, :3].T.copy()
            C = c2w[:3, 3].copy()
            t = (-R @ C).astype(np.float32)

        roi = fr.get("roi")
        is_holdout = bool(fr.get("is_holdout", False))
        is_closeup = bool(roi is not None or w >= 700 or "close_" in rel_fp.lower())
        group = "holdout_closeup" if is_holdout else ("train_closeup" if is_closeup else "whole")

        eye = np.asarray(fr.get("eye", C.tolist()), dtype=np.float32).reshape(3)
        target = np.asarray(fr.get("target", [0.0, 0.0, 0.0]), dtype=np.float32).reshape(3)

        poses.append(
            {
                "name": Path(rel_fp).name,
                "file_path": rel_fp,
                "img_path": img_path,
                "view_index": int(fr.get("view_index", idx)),
                "w": float(w),
                "h": float(h),
                "W": w,
                "H": h,
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
                "R": R,
                "t": t,
                "C": C,
                "eye": eye,
                "target": target,
                "roi": roi,
                "is_closeup": is_closeup,
                "is_holdout": is_holdout,
                "group": group,
            }
        )
    return poses


def _read_rgba_u8(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(f"Missing RGBA view image: {path}")
    if im.ndim == 2:
        rgb = np.repeat(im[:, :, None], 3, axis=2)
        a = np.full(im.shape[:2], 255, dtype=np.uint8)
        return np.dstack([rgb, a])
    if im.shape[2] == 3:
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        a = np.full(im.shape[:2], 255, dtype=np.uint8)
        return np.dstack([rgb, a])
    return cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA)


@torch.no_grad()
def load_and_dilate_views_gpu(
    poses: list[dict[str, Any]],
    device: torch.device,
    alpha_thresh: float = 0.65,
    dilate_iters: int = 1,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """
    Load variable-resolution RGBA views to GPU, preserve raw un-dilated interior RGB
    (`alpha >= 0.90`), and dilate foreground RGB outward by `dilate_iters` px ONLY on
    silhouette fringes (`alpha < 0.92`) so interior twigs never bleed into blossoms.
    Returns per-view lists of:
      - `rgb_dil_list`: `(1, 3, H, W)` fringe-safe RGB (raw where `alpha >= 0.92`, 1-px dilated where `alpha < 0.92`)
      - `rgb_raw_list`: `(1, 3, H, W)` raw un-dilated RGB (premultiplied-safe interior where `alpha >= 0.90`)
      - `alpha_raw_list`: `(1, 1, H, W)` raw alpha
      - `alpha_ero_list`: `(1, 1, H, W)` 1-px eroded alpha (kernel 3x3)
    """
    paths = [p["img_path"] for p in poses]
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(paths)))) as ex:
        rgba_list = list(ex.map(_read_rgba_u8, paths))

    k3_rgb = torch.ones((3, 1, 3, 3), dtype=torch.float32, device=device)
    k3_1 = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=device)

    rgb_dil_list: list[torch.Tensor] = []
    rgb_raw_list: list[torch.Tensor] = []
    alpha_raw_list: list[torch.Tensor] = []
    alpha_ero_list: list[torch.Tensor] = []

    for rgba_u8 in rgba_list:
        t = (
            torch.from_numpy(rgba_u8)
            .to(device=device, dtype=torch.float32)
            .permute(2, 0, 1)
            .unsqueeze(0)
            * (1.0 / 255.0)
        )
        rgb = t[:, :3].clamp(0.0, 1.0)
        alp = t[:, 3:4].clamp(0.0, 1.0)

        # Premultiplied-safe interior seed (alpha >= 0.90); fall back to alpha_thresh only if empty
        valid_seed = alp >= 0.90
        if not torch.any(valid_seed):
            valid_seed = alp >= alpha_thresh
        dil_rgb = torch.where(valid_seed, rgb, torch.zeros_like(rgb))
        valid_cur = valid_seed.clone()
        for _ in range(max(0, int(dilate_iters))):
            s_rgb = F.conv2d(dil_rgb, k3_rgb, padding=1, groups=3)
            cnt = F.conv2d(valid_cur.float(), k3_1, padding=1)
            fill = (~valid_cur) & (cnt > 0.5)
            dil_rgb = torch.where(fill, s_rgb / cnt.clamp(min=1.0), dil_rgb)
            valid_cur = valid_cur | fill

        # Raw RGB everywhere interior (alpha >= 0.92); dilated color ONLY on silhouette fringes (alpha < 0.92)
        rgb_fringe = torch.where(alp >= 0.92, rgb, torch.where(valid_cur, dil_rgb, rgb))
        rgb_raw = torch.where(alp >= 0.90, rgb, rgb_fringe)

        alp_ero = -F.max_pool2d(-alp, kernel_size=3, stride=1, padding=1)
        rgb_dil_list.append(rgb_fringe.clamp(0.0, 1.0))
        rgb_raw_list.append(rgb_raw.clamp(0.0, 1.0))
        alpha_raw_list.append(alp)
        alpha_ero_list.append(alp_ero.clamp(0.0, 1.0))

    return rgb_dil_list, rgb_raw_list, alpha_raw_list, alpha_ero_list


# ---------------------------------------------------------------------------
# Feature (2): xatlas 2048x2048 UV Unwrap
# ---------------------------------------------------------------------------

def _partition_face_indices_spatial(
    verts: np.ndarray,
    faces: np.ndarray,
    face_ids: np.ndarray,
    max_chunk_faces: int = 50000,
) -> list[np.ndarray]:
    if len(face_ids) <= max_chunk_faces:
        return [face_ids]
    fc = verts[faces[face_ids]].mean(axis=1)
    chunks: list[np.ndarray] = []

    def _rec(local_idx: np.ndarray) -> None:
        if len(local_idx) <= max_chunk_faces:
            chunks.append(face_ids[local_idx])
            return
        sub_c = fc[local_idx]
        spans = sub_c.max(axis=0) - sub_c.min(axis=0)
        ax = int(np.argmax(spans))
        med = float(np.median(sub_c[:, ax]))
        left = local_idx[sub_c[:, ax] <= med]
        right = local_idx[sub_c[:, ax] > med]
        if len(left) == 0 or len(right) == 0:
            mid = len(local_idx) // 2
            _rec(local_idx[:mid])
            _rec(local_idx[mid:])
        else:
            _rec(left)
            _rec(right)

    _rec(np.arange(len(face_ids), dtype=np.int32))
    return chunks


def decimate_mesh_for_bake(
    verts: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    face_crease: np.ndarray,
    *,
    dca_face_normals: np.ndarray | None = None,
    target_faces: int = 45000,
    aggressiveness: float = 3.0,
    preserve_border: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any]]:
    """
    Watertight-guaranteed pre-UV mesh decimation ladder via `pyfqmr.Simplify`:
      - Strict 0/0 candidate schedule:
        `[(target_faces, 3.0), (target_faces, 2.0), (max(target_faces, 65000), 2.5), (max(target_faces, 90000), 2.0)]`
      - Removes degenerate/duplicate faces and hanging non-manifold pinch fins.
      - If `0 < open_edges <= 12` and `non_manifold_edges == 0`, attempts `trimesh.repair.fill_holes`
        to seal tiny holes and re-verifies topology.
      - Stops on the FIRST candidate achieving exact `open_edges == 0 and non_manifold_edges == 0`.
      - If all decimated candidates fail 0/0 watertightness AND the input mesh is already 0/0 watertight,
        falls back to the watertight input mesh so we never emit a non-watertight GLB from a watertight input.
    """
    t0 = time.perf_counter()
    orig_verts = np.asarray(verts, dtype=np.float32)
    orig_normals = _safe_unit_normals_np(normals)
    orig_faces = np.asarray(faces, dtype=np.int32)
    orig_fc = np.asarray(face_crease, dtype=np.float32).reshape(-1)
    n_orig_v = int(len(orig_verts))
    n_orig_f = int(len(orig_faces))
    dca_fn_arr = np.asarray(dca_face_normals, dtype=np.float32) if dca_face_normals is not None else None
    orig_dca_fn = (
        _safe_unit_normals_np(dca_fn_arr)
        if dca_fn_arr is not None and dca_fn_arr.ndim == 2 and dca_fn_arr.shape == (n_orig_f, 3)
        else None
    )
    topo_orig = _compute_topology_stats(orig_verts, orig_faces)

    if target_faces <= 0 or n_orig_f <= int(target_faces):
        min_dot0, n_neg0, _ = _check_face_normal_dots(orig_verts, orig_normals, orig_faces)
        stats = {
            "applied": False,
            "fallback_to_watertight_input": False,
            "target_faces": int(target_faces),
            "chosen_aggressiveness": float(aggressiveness),
            "orig_vertices": n_orig_v,
            "orig_triangles": n_orig_f,
            "bake_vertices": n_orig_v,
            "bake_triangles": n_orig_f,
            "open_edges": topo_orig["open_edges"],
            "non_manifold_edges": topo_orig["non_manifold_edges"],
            "euler_characteristic": topo_orig["euler_characteristic"],
            "n_components": topo_orig["n_components"],
            "is_watertight": topo_orig["is_watertight"],
            "min_face_normal_dot": round(float(min_dot0), 6),
            "neg_face_normal_dot_count": int(n_neg0),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        return orig_verts, orig_normals, orig_faces, orig_fc, orig_dca_fn, stats

    import pyfqmr

    v_f64 = np.ascontiguousarray(orig_verts, dtype=np.float64)
    f_i32 = np.ascontiguousarray(orig_faces, dtype=np.int32)

    def _clean_tri_soup(v_raw: np.ndarray, f_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        n_vr = len(v_raw)
        if len(f_raw) == 0 or n_vr == 0:
            return v_raw, np.zeros((0, 3), dtype=np.int32), 0
        in_bounds = (
            (f_raw[:, 0] >= 0) & (f_raw[:, 0] < n_vr)
            & (f_raw[:, 1] >= 0) & (f_raw[:, 1] < n_vr)
            & (f_raw[:, 2] >= 0) & (f_raw[:, 2] < n_vr)
        )
        distinct = (
            (f_raw[:, 0] != f_raw[:, 1])
            & (f_raw[:, 1] != f_raw[:, 2])
            & (f_raw[:, 2] != f_raw[:, 0])
        )
        finite_v = np.all(np.isfinite(v_raw), axis=1)
        keep = in_bounds & distinct
        if np.any(keep):
            vf = f_raw[keep]
            fin_tri = finite_v[vf[:, 0]] & finite_v[vf[:, 1]] & finite_v[vf[:, 2]]
            tri0 = v_raw[vf[:, 0]].astype(np.float64)
            cross_norm = np.linalg.norm(
                np.cross(
                    v_raw[vf[:, 1]].astype(np.float64) - tri0,
                    v_raw[vf[:, 2]].astype(np.float64) - tri0,
                ),
                axis=1,
            )
            idx_keep = np.flatnonzero(keep)[fin_tri & (cross_norm >= 1e-15)]
        else:
            idx_keep = np.zeros((0,), dtype=np.int64)

        f_clean = f_raw[idx_keep]
        if len(f_clean) == 0:
            return v_raw, f_clean, 0

        # Remove duplicate faces (order-independent vertex triplet)
        f_sorted = np.sort(f_clean, axis=1)
        _, uniq_f_idx = np.unique(f_sorted, axis=0, return_index=True)
        uniq_f_idx.sort()
        n_dup_removed = int(len(f_clean) - len(uniq_f_idx))
        f_clean = f_clean[uniq_f_idx]

        # Compact unused vertices
        uniq_v, inv = np.unique(f_clean, return_inverse=True)
        v_c = np.ascontiguousarray(v_raw[uniq_v], dtype=np.float32)
        f_c = np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int32)
        return v_c, f_c, n_dup_removed

    def _run_candidate(cand_target: int, cand_aggr: float) -> dict[str, Any]:
        simplifier = pyfqmr.Simplify()
        simplifier.setMesh(v_f64, f_i32)
        simplifier.simplify_mesh(
            target_count=int(cand_target),
            aggressiveness=float(cand_aggr),
            preserve_border=bool(preserve_border),
            verbose=False,
        )
        v_raw, f_raw, _ = simplifier.getMesh()
        v_raw = np.asarray(v_raw, dtype=np.float32)
        f_raw = np.asarray(f_raw, dtype=np.int32)

        v_c, f_c, n_dup_removed = _clean_tri_soup(v_raw, f_raw)
        if len(f_c) == 0:
            raise RuntimeError("pyfqmr decimation produced 0 valid triangles")

        # Drop tiny hanging non-manifold pinch fins if any
        v_c, f_c, n_fins_removed = _drop_non_manifold_pinch_fins(v_c, f_c, max_iters=3)
        topo = _compute_topology_stats(v_c, f_c)

        # Seal tiny 1..12 open-edge holes via trimesh.repair.fill_holes when manifold
        holes_repaired = False
        n_hole_faces_added = 0
        if 0 < topo["open_edges"] <= 12 and topo["non_manifold_edges"] == 0:
            try:
                import trimesh

                tm = trimesh.Trimesh(vertices=v_c, faces=f_c, process=False)
                trimesh.repair.fill_holes(tm)
                v_rep_raw = np.ascontiguousarray(tm.vertices, dtype=np.float32)
                f_rep_raw = np.ascontiguousarray(tm.faces, dtype=np.int32)
                v_rep, f_rep, _ = _clean_tri_soup(v_rep_raw, f_rep_raw)
                if len(f_rep) > 0:
                    topo_rep = _compute_topology_stats(v_rep, f_rep)
                    if (
                        topo_rep["non_manifold_edges"] == 0
                        and topo_rep["open_edges"] < topo["open_edges"]
                    ):
                        n_hole_faces_added = int(len(f_rep) - len(f_c))
                        v_c, f_c, topo = v_rep, f_rep, topo_rep
                        holes_repaired = True
            except Exception:
                pass

        return {
            "verts": v_c,
            "faces": f_c,
            "target_faces": int(cand_target),
            "aggressiveness": float(cand_aggr),
            "n_dup_removed": n_dup_removed,
            "n_fins_removed": n_fins_removed,
            "holes_repaired": holes_repaired,
            "n_hole_faces_added": n_hole_faces_added,
            "topo": topo,
        }

    # Strict 0/0 watertight candidate ladder
    raw_schedule = [
        (int(target_faces), 3.0),
        (int(target_faces), 2.0),
        (max(int(target_faces), 65000), 2.5),
        (max(int(target_faces), 90000), 2.0),
    ]
    schedule: list[tuple[int, float]] = []
    for ct, ca in raw_schedule:
        if ct >= n_orig_f and len(schedule) > 0:
            continue
        pair = (ct, ca)
        if pair not in schedule:
            schedule.append(pair)

    chosen: dict[str, Any] | None = None
    best_cand: dict[str, Any] | None = None
    candidates_tried: list[dict[str, Any]] = []

    for cand_target, cand_aggr in schedule:
        cand = _run_candidate(cand_target, cand_aggr)
        ctopo = cand["topo"]
        candidates_tried.append(
            {
                "target_faces": int(cand_target),
                "aggressiveness": float(cand_aggr),
                "triangles": int(len(cand["faces"])),
                "open_edges": int(ctopo["open_edges"]),
                "non_manifold_edges": int(ctopo["non_manifold_edges"]),
                "holes_repaired": bool(cand["holes_repaired"]),
                "is_watertight": bool(ctopo["is_watertight"]),
            }
        )
        if best_cand is None:
            best_cand = cand
        else:
            s_cur = ctopo["open_edges"] + ctopo["non_manifold_edges"]
            s_best = best_cand["topo"]["open_edges"] + best_cand["topo"]["non_manifold_edges"]
            if (s_cur < s_best) or (
                s_cur == s_best and ctopo["non_manifold_edges"] < best_cand["topo"]["non_manifold_edges"]
            ):
                best_cand = cand

        # STOP immediately on the first exact 0/0 watertight candidate
        if ctopo["open_edges"] == 0 and ctopo["non_manifold_edges"] == 0:
            chosen = cand
            break

    # If ALL decimated candidates failed 0/0 watertightness AND input is 0/0 watertight, fall back to input!
    if chosen is None and topo_orig["open_edges"] == 0 and topo_orig["non_manifold_edges"] == 0:
        f_fb, n_fb, orient_fb = _orient_mesh_consistently_and_outward(
            orig_verts, orig_faces, orig_verts, orig_faces
        )
        stats = {
            "applied": False,
            "method": "pyfqmr_ladder_fallback_input",
            "fallback_to_watertight_input": True,
            "fallback_reason": "all_qem_candidates_non_watertight_preserving_0_0_input",
            "target_faces": int(target_faces),
            "aggressiveness": float(aggressiveness),
            "chosen_aggressiveness": None,
            "chosen_target_faces": int(n_orig_f),
            "retry_triggered": len(candidates_tried) > 1,
            "candidates_tried": candidates_tried,
            "preserve_border": bool(preserve_border),
            "orig_vertices": n_orig_v,
            "orig_triangles": n_orig_f,
            "bake_vertices": n_orig_v,
            "bake_triangles": n_orig_f,
            "reduction_ratio": 1.0,
            "duplicate_faces_removed": 0,
            "pinch_fins_removed": 0,
            "holes_repaired": False,
            "n_hole_faces_added": 0,
            "open_edges": 0,
            "non_manifold_edges": 0,
            "euler_characteristic": int(topo_orig["euler_characteristic"]),
            "n_components": int(topo_orig["n_components"]),
            "is_watertight": True,
            "bfs_flipped_faces": int(orient_fb["bfs_flipped_faces"]),
            "components_flipped_outward": int(orient_fb["components_flipped_outward"]),
            "n_manifold_components": int(orient_fb["n_manifold_components"]),
            "min_face_normal_dot": float(orient_fb["min_face_normal_dot"]),
            "neg_face_normal_dot_count": int(orient_fb["neg_face_normal_dot_count"]),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        return orig_verts, n_fb, f_fb, orig_fc, orig_dca_fn, stats

    assert best_cand is not None
    if chosen is None:
        chosen = best_cand

    v_dec = chosen["verts"]
    f_dec = chosen["faces"]
    topo_dec = chosen["topo"]

    # Consistently orient every connected component via manifold BFS + outward check
    f_dec, n_dec, orient_stats = _orient_mesh_consistently_and_outward(
        v_dec, f_dec, orig_verts, orig_faces
    )

    # Transfer Paper 3 DCA face_crease and dca_face_normals via cKDTree on face centroids
    nn_face: np.ndarray | None = None
    if len(orig_fc) == n_orig_f or orig_dca_fn is not None:
        orig_centroids = orig_verts[orig_faces].mean(axis=1)
        dec_centroids = v_dec[f_dec].mean(axis=1)
        tree_fc = cKDTree(orig_centroids)
        _, nn_face = tree_fc.query(dec_centroids, k=1, workers=-1)

    if len(orig_fc) == n_orig_f and nn_face is not None:
        fc_dec = np.clip(np.nan_to_num(orig_fc[nn_face], nan=0.0), 0.0, 1.0).astype(np.float32)
    else:
        fc_dec = _compute_face_crease_from_dihedral(v_dec, f_dec)

    if orig_dca_fn is not None and nn_face is not None:
        dca_fn_dec: np.ndarray | None = _safe_unit_normals_np(orig_dca_fn[nn_face])
    else:
        dca_fn_dec = None

    stats = {
        "applied": True,
        "method": "pyfqmr_watertight_ladder",
        "fallback_to_watertight_input": False,
        "target_faces": int(target_faces),
        "aggressiveness": float(aggressiveness),
        "chosen_aggressiveness": float(chosen["aggressiveness"]),
        "chosen_target_faces": int(chosen["target_faces"]),
        "retry_triggered": len(candidates_tried) > 1,
        "candidates_tried": candidates_tried,
        "preserve_border": bool(preserve_border),
        "orig_vertices": n_orig_v,
        "orig_triangles": n_orig_f,
        "bake_vertices": int(len(v_dec)),
        "bake_triangles": int(len(f_dec)),
        "reduction_ratio": round(float(len(f_dec)) / max(float(n_orig_f), 1.0), 4),
        "duplicate_faces_removed": int(chosen["n_dup_removed"]),
        "pinch_fins_removed": int(chosen["n_fins_removed"]),
        "holes_repaired": bool(chosen["holes_repaired"]),
        "n_hole_faces_added": int(chosen["n_hole_faces_added"]),
        "open_edges": int(topo_dec["open_edges"]),
        "non_manifold_edges": int(topo_dec["non_manifold_edges"]),
        "euler_characteristic": int(topo_dec["euler_characteristic"]),
        "n_components": int(topo_dec["n_components"]),
        "is_watertight": bool(topo_dec["is_watertight"]),
        "bfs_flipped_faces": int(orient_stats["bfs_flipped_faces"]),
        "components_flipped_outward": int(orient_stats["components_flipped_outward"]),
        "n_manifold_components": int(orient_stats["n_manifold_components"]),
        "min_face_normal_dot": float(orient_stats["min_face_normal_dot"]),
        "neg_face_normal_dot_count": int(orient_stats["neg_face_normal_dot_count"]),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return v_dec, n_dec, f_dec, fc_dec, dca_fn_dec, stats


def unwrap_xatlas_uv(
    verts: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    tex_size: int = 2048,
    min_pad_px: int = 4,
    max_chunk_faces: int = 50000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Unwrap mesh with `xatlas` into a single `tex_size x tex_size` atlas with
    effective padding >= `min_pad_px` and UVs strictly clamped to `[0.0005, 0.9995]`.
    Face ordering is strictly preserved so `face_crease` maps 1:1 to `uv_faces`.
    """
    t0 = time.perf_counter()
    all_fids = np.arange(len(faces), dtype=np.int32)
    chunks = _partition_face_indices_spatial(verts, faces, all_fids, max_chunk_faces=max_chunk_faces)

    atlas = xatlas.Atlas()
    chunk_records: list[dict[str, Any]] = []
    for c_fids in chunks:
        sub_f = faces[c_fids]
        uv_idx, inv = np.unique(sub_f, return_inverse=True)
        pos_c = np.ascontiguousarray(verts[uv_idx], dtype=np.float32)
        nrm_c = np.ascontiguousarray(normals[uv_idx], dtype=np.float32)
        idx_c = np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.uint32)
        atlas.add_mesh(pos_c, idx_c, nrm_c)
        chunk_records.append({"orig_fids": c_fids, "uv_idx": uv_idx, "sub_f": sub_f})

    co = xatlas.ChartOptions()
    co.fix_winding = False
    co.max_iterations = 2
    co.normal_deviation_weight = 2.0
    co.roundness_weight = 0.05

    po = xatlas.PackOptions()
    po.resolution = int(tex_size)
    po.padding = int(min_pad_px)
    po.bilinear = True
    po.rotate_charts = True
    po.rotate_charts_to_axis = True
    po.blockAlign = False
    po.bruteForce = False
    po.create_image = False

    atlas.generate(co, po)
    max_wh = max(int(atlas.width), int(atlas.height), 1)
    eff_pad_px = float(po.padding) * (float(tex_size) / float(max_wh))
    if max_wh > 3072 and eff_pad_px < 2.5:
        po.padding = max(
            po.padding + 1,
            min(po.padding + 4, int(math.ceil(2.8 * float(max_wh) / float(tex_size)))),
        )
        atlas.generate(co, po)
        max_wh = max(int(atlas.width), int(atlas.height), 1)
        eff_pad_px = float(po.padding) * (float(tex_size) / float(max_wh))

    margin = max(0.0006, min(0.02, float(min_pad_px) / float(tex_size)))
    uv_scale = 1.0 - 2.0 * margin

    all_verts: list[np.ndarray] = []
    all_norms: list[np.ndarray] = []
    all_uvs: list[np.ndarray] = []
    uv_faces_out = np.empty_like(faces, dtype=np.int32)
    v_offset = 0

    for mesh_i, rec in enumerate(chunk_records):
        vmapping, indices, uvs = atlas.get_mesh(mesh_i)
        c_fids = rec["orig_fids"]
        uv_idx = rec["uv_idx"]
        if len(indices) != len(c_fids):
            raise RuntimeError(
                f"xatlas face count mismatch on chunk {mesh_i}: {len(indices)} vs {len(c_fids)}"
            )
        orig_vids = uv_idx[vmapping]
        v_chunk = verts[orig_vids].astype(np.float32)
        n_chunk = normals[orig_vids].astype(np.float32)
        uv_norm = margin + uv_scale * np.clip(uvs.astype(np.float32), 0.0, 1.0)
        uv_norm = np.clip(uv_norm, 0.0005, 0.9995).astype(np.float32)

        all_verts.append(v_chunk)
        all_norms.append(n_chunk)
        all_uvs.append(uv_norm)
        uv_faces_out[c_fids] = indices.astype(np.int32) + v_offset
        v_offset += len(v_chunk)

    uv_verts = np.ascontiguousarray(np.vstack(all_verts), dtype=np.float32)
    uv_normals = _safe_unit_normals_np(np.vstack(all_norms))
    uv_coords = np.ascontiguousarray(np.vstack(all_uvs), dtype=np.float32)
    # Preserve consistent manifold winding from xatlas (co.fix_winding=False); do not flip isolated faces
    min_dot, n_neg_dot, _ = _check_face_normal_dots(uv_verts, uv_normals, uv_faces_out)
    n_flipped = 0

    stats = {
        "xatlas_width": int(atlas.width),
        "xatlas_height": int(atlas.height),
        "target_tex_size": int(tex_size),
        "xatlas_charts": int(atlas.chart_count),
        "xatlas_utilization": round(float(atlas.utilization), 4),
        "pack_padding_raw_px": int(po.padding),
        "effective_padding_px": round(float(eff_pad_px * uv_scale), 2),
        "uv_min": round(float(uv_coords.min()), 6),
        "uv_max": round(float(uv_coords.max()), 6),
        "uv_vertices": int(len(uv_verts)),
        "triangles": int(len(uv_faces_out)),
        "winding_flipped_after_uv": int(n_flipped),
        "min_face_normal_dot": round(float(min_dot), 6),
        "neg_face_normal_dot_count": int(n_neg_dot),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return uv_verts, uv_normals, uv_coords, uv_faces_out, stats


def compute_crease_split_normals(
    verts: np.ndarray,
    faces: np.ndarray,
    face_crease: np.ndarray,
    crease_angle_deg: float | None = None,
    crease_z_thresh: float = 0.50,
    *,
    uv_coords: np.ndarray | None = None,
    dca_face_normals: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any]]:
    """
    Hard-edge normal splitting along true creases using Paper 3 DCA face normals when available.
    Intended to run AFTER `unwrap_xatlas_uv` so UV charts stay intact and welded 3D
    positions remain identical (preserving `is_watertight: true` under 3D position welding).

    - When `dca_face_normals` is provided: two edge-adjacent faces share a smoothing group iff
      `dot(dca_n_a, dca_n_b) >= cos(35 deg)` (or `crease_angle_deg` if explicitly given),
      eliminating shattered-glass splits on noisy micro-triangles inside flat planar patches.
      Each smoothing group's normal is the area-weighted average of `dca_face_normals`, blended
      gently toward the geometric face normal ONLY if `dot(group_n, geometric_fn) < 0.25`,
      mathematically guaranteeing `neg_face_normal_dot_after == 0` and `min_face_normal_dot_after > 0.2`.
    - When `dca_face_normals` is None: falls back to conservative `crease_angle_deg = 48.0`
      on geometric face normals + `face_crease >= crease_z_thresh`.
    """
    t0 = time.perf_counter()
    v = np.asarray(verts, dtype=np.float32)
    f_in = np.asarray(faces, dtype=np.int32)
    n_v = int(len(v))
    n_f = int(len(f_in))
    uv_in = np.asarray(uv_coords, dtype=np.float32) if uv_coords is not None else None

    dca_arr = np.asarray(dca_face_normals, dtype=np.float32) if dca_face_normals is not None else None
    use_dca = bool(dca_arr is not None and dca_arr.ndim == 2 and dca_arr.shape == (n_f, 3))
    eff_crease_angle_deg = (
        float(crease_angle_deg)
        if crease_angle_deg is not None
        else (35.0 if use_dca else 48.0)
    )

    if n_f == 0:
        empty_n = np.zeros_like(v, dtype=np.float32)
        return v.copy(), empty_n, f_in.copy(), (uv_in.copy() if uv_in is not None else None), {
            "crease_angle_deg": eff_crease_angle_deg,
            "crease_z_thresh": float(crease_z_thresh),
            "used_dca_face_normals": use_dca,
            "verts_before": n_v,
            "verts_after": n_v,
            "split_vertices_added": 0,
            "neg_face_normal_dot_before": 0,
            "neg_face_normal_dot_after": 0,
            "min_face_normal_dot_before": 1.0,
            "min_face_normal_dot_after": 1.0,
            "elapsed_s": 0.0,
        }

    fc = np.asarray(face_crease, dtype=np.float32).reshape(-1)
    if len(fc) != n_f:
        fc = _compute_face_crease_from_dihedral(v, f_in)

    vn_before = _compute_vertex_normals(v, f_in)
    min_dot_before, neg_before, _ = _check_face_normal_dots(v, vn_before, f_in)

    # Geometric face normals (area-weighted raw + unit)
    tri = v[f_in].astype(np.float64)
    fn_raw = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn_len = np.linalg.norm(fn_raw, axis=1, keepdims=True)
    fb_u = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
    fn_unit = np.where(fn_len > 1e-15, fn_raw / np.maximum(fn_len, 1e-15), fb_u)

    if use_dca:
        assert dca_arr is not None
        guide_unit = _safe_unit_normals_np(dca_arr).astype(np.float64)
        guide_weighted = guide_unit * np.maximum(fn_len, 1e-15)
    else:
        guide_unit = fn_unit
        guide_weighted = fn_raw

    # Group nearby positions to smooth shading across UV seams.
    v_q = np.round(v.astype(np.float64) * 1e5).astype(np.int64)
    _, inv_geo = np.unique(v_q, axis=0, return_inverse=True)
    inv_geo = inv_geo.astype(np.int32)
    n_w = int(inv_geo.max()) + 1
    wf = inv_geo[f_in]  # (F, 3)

    # Baseline smooth normals per welded 3D vertex for fast-path filtering
    wn_smooth = np.zeros((n_w, 3), dtype=np.float64)
    np.add.at(wn_smooth, wf[:, 0], guide_weighted)
    np.add.at(wn_smooth, wf[:, 1], guide_weighted)
    np.add.at(wn_smooth, wf[:, 2], guide_weighted)
    wn_len = np.linalg.norm(wn_smooth, axis=1, keepdims=True)
    wn_unit = np.where(wn_len > 1e-15, wn_smooth / np.maximum(wn_len, 1e-15), fb_u)

    flat_w = wf.reshape(-1)
    flat_f = np.repeat(np.arange(n_f, dtype=np.int32), 3)
    corner_guide_dots = np.sum(guide_unit[flat_f] * wn_unit[flat_w], axis=1)
    corner_geom_dots = np.sum(fn_unit[flat_f] * wn_unit[flat_w], axis=1)

    min_guide_dot_w = np.full(n_w, 2.0, dtype=np.float64)
    np.minimum.at(min_guide_dot_w, flat_w, corner_guide_dots)
    min_geom_dot_w = np.full(n_w, 2.0, dtype=np.float64)
    np.minimum.at(min_geom_dot_w, flat_w, corner_geom_dots)

    cos_thresh = math.cos(math.radians(eff_crease_angle_deg))
    cos_half = math.cos(math.radians(0.5 * eff_crease_angle_deg))
    cos_crease_flat = math.cos(math.radians(min(12.0, 0.5 * eff_crease_angle_deg)))
    z_thresh = float(crease_z_thresh)
    min_safe_dot = 0.25
    safe_target_dot = 0.26
    safe_target_sin = math.sqrt(1.0 - safe_target_dot * safe_target_dot)

    def _safe_singleton_normal(fi_idx: int) -> np.ndarray:
        n_geo = fn_unit[fi_idx]
        if not use_dca:
            return n_geo
        n_dca = guide_unit[fi_idx]
        d = float(n_dca[0] * n_geo[0] + n_dca[1] * n_geo[1] + n_dca[2] * n_geo[2])
        if d >= min_safe_dot:
            return n_dca
        t_vec = n_dca - d * n_geo
        t_ln = float(np.linalg.norm(t_vec))
        if t_ln <= 1e-9:
            return n_geo
        return safe_target_dot * n_geo + safe_target_sin * (t_vec / t_ln)

    # Welded vertices with all incident guide normals within half-angle AND geometric dot >= 0.25
    # take the single-group silky-smooth fast path.
    if use_dca:
        need_split_w = (min_guide_dot_w <= cos_half) | (min_geom_dot_w < min_safe_dot)
    else:
        max_fc_w = np.zeros(n_w, dtype=np.float32)
        np.maximum.at(max_fc_w, flat_w, fc[flat_f])
        need_split_w = (min_guide_dot_w <= cos_half) | (min_geom_dot_w < min_safe_dot) | (max_fc_w >= z_thresh)

    corner_gid = flat_w.copy()
    group_normals = wn_unit.copy()
    extra_group_normals: list[np.ndarray] = []

    cand_corners = np.flatnonzero(need_split_w[flat_w])
    if len(cand_corners) > 0:
        cand_w = flat_w[cand_corners]
        order = np.argsort(cand_w, kind="mergesort")
        c_sorted = cand_corners[order]
        w_sorted = cand_w[order]

        change = np.empty(len(w_sorted) + 1, dtype=bool)
        change[0] = True
        change[-1] = True
        change[1:-1] = w_sorted[1:] != w_sorted[:-1]
        bounds = np.flatnonzero(change)

        for bi in range(len(bounds) - 1):
            p0 = int(bounds[bi])
            p1 = int(bounds[bi + 1])
            w_id = int(w_sorted[p0])
            c_arr = c_sorted[p0:p1]
            f_arr = c_arr // 3
            k = int(len(f_arr))

            if k == 1:
                group_normals[w_id] = _safe_singleton_normal(int(f_arr[0]))
                continue

            # Extract the other two welded vertices of each incident triangle besides w_id
            other0 = [0] * k
            other1 = [0] * k
            for ii in range(k):
                fi = int(f_arr[ii])
                a0, a1, a2 = int(wf[fi, 0]), int(wf[fi, 1]), int(wf[fi, 2])
                if a0 == w_id:
                    other0[ii], other1[ii] = a1, a2
                elif a1 == w_id:
                    other0[ii], other1[ii] = a0, a2
                else:
                    other0[ii], other1[ii] = a0, a1

            adj: list[list[int]] = [[] for _ in range(k)]
            for ii in range(k):
                fi = int(f_arr[ii])
                o0i, o1i = other0[ii], other1[ii]
                gni = guide_unit[fi]
                fci = float(fc[fi])
                for jj in range(ii + 1, k):
                    o0j, o1j = other0[jj], other1[jj]
                    # Must share a 3D edge incident to w_id
                    if not (o0i == o0j or o0i == o1j or o1i == o0j or o1i == o1j):
                        continue
                    fj = int(f_arr[jj])
                    gnj = guide_unit[fj]
                    dot_ij = float(gni[0] * gnj[0] + gni[1] * gnj[1] + gni[2] * gnj[2])
                    if (not use_dca) and fci >= z_thresh and float(fc[fj]) >= z_thresh and dot_ij < cos_crease_flat:
                        continue
                    if dot_ij >= cos_thresh:
                        adj[ii].append(jj)
                        adj[jj].append(ii)

            # BFS smoothing groups
            vis_local = [False] * k
            init_groups: list[list[int]] = []
            for seed in range(k):
                if vis_local[seed]:
                    continue
                grp: list[int] = [seed]
                vis_local[seed] = True
                q_loc = deque([seed])
                while q_loc:
                    cur = q_loc.popleft()
                    for nb in adj[cur]:
                        if not vis_local[nb]:
                            vis_local[nb] = True
                            grp.append(nb)
                            q_loc.append(nb)
                init_groups.append(grp)

            # Area-weighted DCA group normal + gentle geometric blend ONLY if dot(group_n, geom_fn) < 0.25
            final_groups: list[tuple[list[int], np.ndarray]] = []
            work_q: deque[list[int]] = deque(init_groups)
            while work_q:
                g = work_q.popleft()
                if len(g) == 1:
                    final_groups.append((g, _safe_singleton_normal(int(f_arr[g[0]]))))
                    continue
                gf = f_arr[g]
                n_sum = guide_weighted[gf].sum(axis=0)
                n_ln = float(np.linalg.norm(n_sum))
                if n_ln <= 1e-12:
                    n_sum = fn_raw[gf].sum(axis=0)
                    n_ln = float(np.linalg.norm(n_sum))
                if n_ln <= 1e-12:
                    for idx_loc in g:
                        final_groups.append(([idx_loc], _safe_singleton_normal(int(f_arr[idx_loc]))))
                    continue
                n_g = n_sum / n_ln
                dots_g = fn_unit[gf] @ n_g
                if float(dots_g.min()) >= min_safe_dot:
                    final_groups.append((g, n_g))
                    continue

                # Gentle blend with geometric group normal if DCA normal dips below 0.25
                blended_ok = False
                dots_check = dots_g
                if use_dca:
                    g_sum = fn_raw[gf].sum(axis=0)
                    g_ln = float(np.linalg.norm(g_sum))
                    if g_ln > 1e-12:
                        n_geom = g_sum / g_ln
                        for w_geo in (0.15, 0.30, 0.50, 0.75, 1.0):
                            cand = (1.0 - w_geo) * n_g + w_geo * n_geom
                            c_ln = float(np.linalg.norm(cand))
                            if c_ln <= 1e-12:
                                continue
                            cand /= c_ln
                            c_dots = fn_unit[gf] @ cand
                            if float(c_dots.min()) >= min_safe_dot:
                                final_groups.append((g, cand))
                                blended_ok = True
                                break
                        if not blended_ok:
                            dots_check = fn_unit[gf] @ n_geom
                if blended_ok:
                    continue

                bad_mask = dots_check < min_safe_dot
                if bool(np.all(bad_mask)):
                    worst = int(np.argmin(dots_check))
                    final_groups.append(([g[worst]], _safe_singleton_normal(int(f_arr[g[worst]]))))
                    rest = [g[ii] for ii in range(len(g)) if ii != worst]
                    if rest:
                        work_q.append(rest)
                else:
                    good_sub = [g[ii] for ii in range(len(g)) if not bad_mask[ii]]
                    bad_sub = [g[ii] for ii in range(len(g)) if bad_mask[ii]]
                    if good_sub:
                        work_q.append(good_sub)
                    if bad_sub:
                        work_q.append(bad_sub)

            # Assign group 0 to existing w_id and groups 1..m-1 to new group IDs
            group_normals[w_id] = final_groups[0][1]
            for gi in range(1, len(final_groups)):
                grp_idx, grp_nrm = final_groups[gi]
                new_gid = n_w + len(extra_group_normals)
                extra_group_normals.append(grp_nrm)
                for idx_loc in grp_idx:
                    corner_gid[int(c_arr[idx_loc])] = new_gid

    if extra_group_normals:
        all_group_normals = np.vstack([group_normals, np.asarray(extra_group_normals, dtype=np.float64)])
    else:
        all_group_normals = group_normals

    # Duplicate only UV vertices that span >= 2 distinct smoothing groups (preserving UV & 3D pos)
    flat_uv_v = f_in.reshape(-1).astype(np.int64)
    n_groups = int(len(all_group_normals))
    pair_keys = flat_uv_v * np.int64(n_groups) + corner_gid.astype(np.int64)
    uniq_pairs, new_flat_faces = np.unique(pair_keys, return_inverse=True)
    orig_uv_for_new = (uniq_pairs // np.int64(n_groups)).astype(np.int32)
    gid_for_new = (uniq_pairs % np.int64(n_groups)).astype(np.int32)

    new_verts = np.ascontiguousarray(v[orig_uv_for_new], dtype=np.float32)
    new_normals = _safe_unit_normals_np(all_group_normals[gid_for_new].astype(np.float32))
    new_faces = np.ascontiguousarray(new_flat_faces.reshape(-1, 3), dtype=np.int32)
    new_uvs = (
        np.ascontiguousarray(uv_in[orig_uv_for_new], dtype=np.float32)
        if uv_in is not None
        else None
    )

    min_dot_after, neg_after, _ = _check_face_normal_dots(new_verts, new_normals, new_faces)
    stats = {
        "crease_angle_deg": eff_crease_angle_deg,
        "crease_z_thresh": float(crease_z_thresh),
        "used_dca_face_normals": use_dca,
        "verts_before": n_v,
        "verts_after": int(len(new_verts)),
        "split_vertices_added": int(len(new_verts) - n_v),
        "extra_smoothing_groups": int(len(extra_group_normals)),
        "neg_face_normal_dot_before": int(neg_before),
        "neg_face_normal_dot_after": int(neg_after),
        "min_face_normal_dot_before": round(float(min_dot_before), 6),
        "min_face_normal_dot_after": round(float(min_dot_after), 6),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return new_verts, new_normals, new_faces, new_uvs, stats


# ---------------------------------------------------------------------------
# Feature (3): GPU Z-Buffer, UV G-Buffer, Multi-View Bake, Crevice Fill, Diff Refine
# ---------------------------------------------------------------------------

def _iter_pixel_box_batches(
    box_cnt: torch.Tensor,
    valid_fids: torch.Tensor,
    max_expanded: int = 2_000_000,
    small_thresh: int = 16384,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    cnt_k = box_cnt[valid_fids]
    is_mega = cnt_k > small_thresh
    small_fids = valid_fids[~is_mega]
    mega_fids = valid_fids[is_mega]

    batches: list[torch.Tensor] = []
    if len(small_fids) > 0:
        c_small = box_cnt[small_fids]
        csum = torch.cumsum(c_small, dim=0)
        b0 = 0
        while b0 < len(small_fids):
            base = 0 if b0 == 0 else int(csum[b0 - 1].item())
            b1 = int(torch.searchsorted(csum, base + max_expanded, right=True).item())
            b1 = max(b0 + 1, min(b1, len(small_fids)))
            batches.append(small_fids[b0:b1])
            b0 = b1
    return batches, mega_fids


@torch.no_grad()
def rasterize_view_zbuf_and_uv_gpu(
    verts_t: torch.Tensor,
    uvs_t: torch.Tensor,
    faces_t: torch.Tensor,
    pose: dict[str, Any],
    device: torch.device,
    cos_valid_min: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU triangle Z-buffer rasterizer for one view at its native `(H, W)` resolution.
    Returns:
      - `depth_hw`: `(H, W)` float32 Z depth (0 where background)
      - `uv_grid_hw2`: `(H, W, 2)` float32 in `[-1, 1]` for `F.grid_sample(..., align_corners=False)`
      - `valid_fg_hw`: `(H, W)` bool mask where front-facing with `cos >= cos_valid_min`
    """
    H, W = int(pose["H"]), int(pose["W"])
    depth_out = torch.zeros((H, W), dtype=torch.float32, device=device)
    uv_out = torch.full((H, W, 2), -2.0, dtype=torch.float32, device=device)
    valid_fg = torch.zeros((H, W), dtype=torch.bool, device=device)

    tri_v = verts_t[faces_t]
    tri_fn = torch.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0], dim=-1)
    tri_fn = tri_fn / tri_fn.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    tri_fc = tri_v.mean(dim=1)

    R_t = torch.from_numpy(pose["R"]).to(device)
    t_t = torch.from_numpy(pose["t"]).to(device)
    C_t = torch.from_numpy(pose["C"]).to(device)

    sx, sy = float(W) / pose["w"], float(H) / pose["h"]
    fx, fy = pose["fx"] * sx, pose["fy"] * sy
    cx, cy = pose["cx"] * sx, pose["cy"] * sy

    vdir = C_t[None, :] - tri_fc
    vdir = vdir / vdir.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    cos_f = (tri_fn * vdir).sum(dim=-1)

    p_cam = verts_t @ R_t.T + t_t[None, :]
    zv = p_cam[:, 2]
    px_v = fx * (p_cam[:, 0] / zv.clamp(min=1e-4)) + cx
    py_v = fy * (p_cam[:, 1] / zv.clamp(min=1e-4)) + cy

    f_zv = zv[faces_t]
    f_px = px_v[faces_t]
    f_py = py_v[faces_t]

    x0 = torch.floor(f_px.min(dim=1).values).long().clamp(0, W - 1)
    x1 = torch.ceil(f_px.max(dim=1).values).long().clamp(0, W - 1)
    y0 = torch.floor(f_py.min(dim=1).values).long().clamp(0, H - 1)
    y1 = torch.ceil(f_py.max(dim=1).values).long().clamp(0, H - 1)
    bw = (x1 - x0 + 1).clamp(min=0)
    bh = (y1 - y0 + 1).clamp(min=0)
    box_cnt = bw * bh

    keep = (
        (f_zv.min(dim=1).values > 0.05)
        & (cos_f > 0.01)
        & (f_px.max(dim=1).values >= 0.0)
        & (f_px.min(dim=1).values < float(W))
        & (f_py.max(dim=1).values >= 0.0)
        & (f_py.min(dim=1).values < float(H))
        & (box_cnt > 0)
    )
    valid_fids = torch.nonzero(keep, as_tuple=False).squeeze(-1)
    BIG_KEY = 1 << 60
    key_buf = torch.full((H * W,), BIG_KEY, dtype=torch.int64, device=device)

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
            flat_idx = py[ii] * W + px[ii]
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

        py_h = (hit_pix // W).float() + 0.5
        px_h = (hit_pix % W).float() + 0.5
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

        f_vidx = faces_t[tri_hit]
        uv_interp = (
            b0[:, None] * uvs_t[f_vidx[:, 0]]
            + b1[:, None] * uvs_t[f_vidx[:, 1]]
            + b2[:, None] * uvs_t[f_vidx[:, 2]]
        )
        uv_out.view(-1, 2)[hit_pix] = uv_interp * 2.0 - 1.0
        valid_fg.view(-1)[hit_pix] = cos_f[tri_hit] >= cos_valid_min

    return depth_out, uv_out, valid_fg


@torch.no_grad()
def rasterize_uv_gbuffer_gpu(
    verts_t: torch.Tensor,
    nrms_t: torch.Tensor,
    uvs_t: torch.Tensor,
    faces_t: torch.Tensor,
    tex_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rasterize `(tex_size, tex_size)` UV G-buffer (`g_pos`, `g_nrm`, `g_cov`, `g_fid`, `g_bary`)."""
    H = W = int(tex_size)
    g_pos = torch.zeros((H * W, 3), dtype=torch.float32, device=device)
    g_nrm = torch.zeros((H * W, 3), dtype=torch.float32, device=device)
    g_cov = torch.zeros(H * W, dtype=torch.bool, device=device)
    g_fid = torch.full((H * W,), -1, dtype=torch.int32, device=device)
    g_bary = torch.zeros((H * W, 3), dtype=torch.float32, device=device)

    tri_uv = uvs_t[faces_t] * torch.tensor([float(W), float(H)], device=device)
    u0 = (torch.floor(tri_uv[:, :, 0].min(dim=1).values).long() - 1).clamp(0, W - 1)
    u1 = (torch.ceil(tri_uv[:, :, 0].max(dim=1).values).long() + 1).clamp(0, W - 1)
    v0 = (torch.floor(tri_uv[:, :, 1].min(dim=1).values).long() - 1).clamp(0, H - 1)
    v1 = (torch.ceil(tri_uv[:, :, 1].max(dim=1).values).long() + 1).clamp(0, H - 1)
    bw = (u1 - u0 + 1).clamp(min=1)
    bh = (v1 - v0 + 1).clamp(min=1)
    cnts = bw * bh

    all_fids = torch.arange(len(faces_t), dtype=torch.long, device=device)
    small_batches, mega_fids = _iter_pixel_box_batches(
        cnts, all_fids, max_expanded=2_200_000, small_thresh=16384
    )

    def _rasterize_subset(
        f_ids: torch.Tensor, px: torch.Tensor, py: torch.Tensor, rep: torch.Tensor
    ) -> None:
        cx = px.float() + 0.5
        cy = py.float() + 0.5
        uv_c = tri_uv[f_ids]
        ax, ay = uv_c[rep, 0, 0], uv_c[rep, 0, 1]
        bx, by = uv_c[rep, 1, 0], uv_c[rep, 1, 1]
        cx_v, cy_v = uv_c[rep, 2, 0], uv_c[rep, 2, 1]

        v0x, v0y = bx - ax, by - ay
        v1x, v1y = cx_v - ax, cy_v - ay
        v2x, v2y = cx - ax, cy - ay
        den = v0x * v1y - v1x * v0y
        inv_d = 1.0 / torch.where(den.abs() > 1e-10, den, torch.ones_like(den))
        w1 = (v2x * v1y - v1x * v2y) * inv_d
        w2 = (v0x * v2y - v2x * v0y) * inv_d
        w0 = 1.0 - w1 - w2

        inside = (den.abs() > 1e-10) & (w0 >= -0.03) & (w1 >= -0.03) & (w2 >= -0.03)
        if not torch.any(inside):
            return

        ii = torch.nonzero(inside, as_tuple=False).squeeze(-1)
        rf = f_ids[rep[ii]]
        w0_i = w0[ii].clamp(0.0, 1.0)
        w1_i = w1[ii].clamp(0.0, 1.0)
        w2_i = w2[ii].clamp(0.0, 1.0)
        ws = (w0_i + w1_i + w2_i).clamp(min=1e-8)
        w0_i, w1_i, w2_i = w0_i / ws, w1_i / ws, w2_i / ws

        fv = faces_t[rf]
        pos_i = (
            w0_i[:, None] * verts_t[fv[:, 0]]
            + w1_i[:, None] * verts_t[fv[:, 1]]
            + w2_i[:, None] * verts_t[fv[:, 2]]
        )
        nrm_i = (
            w0_i[:, None] * nrms_t[fv[:, 0]]
            + w1_i[:, None] * nrms_t[fv[:, 1]]
            + w2_i[:, None] * nrms_t[fv[:, 2]]
        )
        nrm_i = nrm_i / nrm_i.norm(dim=-1, keepdim=True).clamp(min=1e-8)

        flat_pix = py[ii] * W + px[ii]
        g_pos[flat_pix] = pos_i
        g_nrm[flat_pix] = nrm_i
        g_cov[flat_pix] = True
        g_fid[flat_pix] = rf.to(torch.int32)
        g_bary[flat_pix, 0] = w0_i
        g_bary[flat_pix, 1] = w1_i
        g_bary[flat_pix, 2] = w2_i

    for f_ids in small_batches:
        cnt_c = cnts[f_ids]
        tot_c = int(cnt_c.sum().item())
        rep = torch.repeat_interleave(torch.arange(len(f_ids), device=device), cnt_c)
        offs = torch.cumsum(cnt_c, dim=0) - cnt_c
        loc = torch.arange(tot_c, device=device) - offs[rep]
        bw_r = bw[f_ids][rep]
        px = u0[f_ids][rep] + (loc % bw_r)
        py = v0[f_ids][rep] + (loc // bw_r)
        _rasterize_subset(f_ids, px, py, rep)

    for fid in mega_fids:
        f_sub = fid.unsqueeze(0)
        xs = torch.arange(int(u0[fid].item()), int(u1[fid].item()) + 1, device=device)
        ys = torch.arange(int(v0[fid].item()), int(v1[fid].item()) + 1, device=device)
        row_step = max(1, 1_500_000 // max(len(xs), 1))
        for y_s in range(0, len(ys), row_step):
            yy = ys[y_s : y_s + row_step]
            gy, gx = torch.meshgrid(yy, xs, indexing="ij")
            px = gx.reshape(-1)
            py = gy.reshape(-1)
            rep = torch.zeros(len(px), dtype=torch.long, device=device)
            _rasterize_subset(f_sub, px, py, rep)

    return g_pos, g_nrm, g_cov, g_fid, g_bary


def _dilate_gutter_gpu(
    img_4d: torch.Tensor,
    valid_4d: torch.Tensor,
    iters: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dilate valid chart texels outward by `iters` pixels to eliminate mipmap seam bleed."""
    dev = img_4d.device
    k3_rgb = torch.ones((3, 1, 3, 3), dtype=torch.float32, device=dev)
    k3_1 = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=dev)
    out = img_4d * valid_4d.float()
    val = valid_4d.clone()
    for _ in range(iters):
        s_rgb = F.conv2d(out, k3_rgb, padding=1, groups=3)
        cnt = F.conv2d(val.float(), k3_1, padding=1)
        fill = (~val) & (cnt > 0.5)
        if not torch.any(fill):
            break
        out = torch.where(fill, s_rgb / cnt.clamp(min=1.0), out)
        val = val | fill
    return out, val


def _sobel_grad(img_bchw: torch.Tensor) -> torch.Tensor:
    gx = img_bchw[:, :, :, 2:] - img_bchw[:, :, :, :-2]
    gy = img_bchw[:, :, 2:, :] - img_bchw[:, :, :-2, :]
    return torch.cat([gx[:, :, 1:-1, :], gy[:, :, :, 1:-1]], dim=1)


def bake_and_refine_texture_gpu(
    uv_verts: np.ndarray,
    uv_normals: np.ndarray,
    uv_coords: np.ndarray,
    uv_faces: np.ndarray,
    train_poses: list[dict[str, Any]],
    device: torch.device,
    *,
    tex_size: int = 2048,
    diff_steps: int = 60,
    tv_weight: float = 0.025,
    cos_min: float = 0.15,
    alpha_min: float = 0.65,
    gutter_px: int = 8,
    median_l1_thresh: float = 0.14,
    diffusion_iters: int = 160,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Anti-bleed GPU multi-view texture bake + 2-stage Mesh-Surface Harmonic Diffusion
    crevice fill (strictly from `seen_mask` texels along connected welded 3D edges,
    NEVER reading splat RGB) + 8-px gutter dilation + 60-step PyTorch CUDA differentiable
    refinement against un-dilated `rgb_raw_list` masked by `(~is_depth_edge) & (alpha_ero >= 0.80)`.
    Returns `(tex_u8_rgb, stats_dict)`.
    """
    t_total0 = time.perf_counter()
    H = W = int(tex_size)

    # 1. Load 18 train RGBA views (raw un-dilated RGB + 1-px silhouette-fringe-only dilation)
    t0 = time.perf_counter()
    rgb_dil_list, rgb_raw_list, alpha_raw_list, alpha_ero_list = load_and_dilate_views_gpu(
        train_poses, device, alpha_thresh=alpha_min, dilate_iters=1
    )

    verts_t = torch.from_numpy(uv_verts).to(device)
    nrms_t = torch.from_numpy(uv_normals).to(device)
    uvs_t = torch.from_numpy(uv_coords).to(device)
    faces_t = torch.from_numpy(uv_faces).to(device=device, dtype=torch.long)

    # 2. GPU Z-buffer per view + 3x3 depth-discontinuity edge mask (excluding background zeros)
    scene_diag = float(np.linalg.norm(uv_verts.max(axis=0) - uv_verts.min(axis=0)))
    depth_tol = max(0.008, 0.0025 * scene_diag)

    view_depths: list[torch.Tensor] = []
    view_depth_edges: list[torch.Tensor] = []
    view_hard_depth_jumps: list[torch.Tensor] = []
    view_uv_grids: list[torch.Tensor] = []
    view_valid_fg: list[torch.Tensor] = []
    for pose in train_poses:
        d_hw, uv_hw2, fg_hw = rasterize_view_zbuf_and_uv_gpu(
            verts_t, uvs_t, faces_t, pose, device, cos_valid_min=cos_min
        )
        d4 = d_hw.unsqueeze(0).unsqueeze(0)
        fg_d = d4 > 0.05
        d_for_max = torch.where(fg_d, d4, torch.zeros_like(d4))
        d_for_min = torch.where(fg_d, d4, torch.full_like(d4, 1e6))
        d_max3 = F.max_pool2d(d_for_max, kernel_size=3, stride=1, padding=1)
        d_min3 = -F.max_pool2d(-d_for_min, kernel_size=3, stride=1, padding=1)
        d_span3 = d_max3 - d_min3
        is_depth_edge = (fg_d & (d_span3 > (2.0 * depth_tol)))[0, 0]
        is_hard_jump = (fg_d & (d_span3 > (5.0 * depth_tol)))[0, 0]

        view_depths.append(d_hw)
        view_depth_edges.append(is_depth_edge)
        view_hard_depth_jumps.append(is_hard_jump)
        view_uv_grids.append(uv_hw2)
        view_valid_fg.append(fg_hw)

    # 3. GPU UV G-buffer (2048x2048): world pos, normal, coverage, face ID & barycentrics
    g_pos, g_nrm, g_cov, g_fid, g_bary = rasterize_uv_gbuffer_gpu(
        verts_t, nrms_t, uvs_t, faces_t, tex_size, device
    )
    del verts_t, nrms_t, uvs_t, faces_t
    _cleanup_cuda(device)
    t_zbuf = time.perf_counter() - t0

    # 4. Anti-bleed multi-view projection bake (Top-5 views + depth-edge rejection + color-median rejection)
    t_bk0 = time.perf_counter()
    cov_idx = torch.nonzero(g_cov, as_tuple=False).squeeze(-1)
    n_cov = int(cov_idx.numel())
    tex_init = torch.zeros((H * W, 3), dtype=torch.float32, device=device)
    seen_mask = torch.zeros(H * W, dtype=torch.bool, device=device)

    R_all = [torch.from_numpy(p["R"]).to(device) for p in train_poses]
    t_all = [torch.from_numpy(p["t"]).to(device) for p in train_poses]
    C_all = [torch.from_numpy(p["C"]).to(device) for p in train_poses]

    chunk_sz = 260_000
    TOP_K = 5
    outliers_rejected_total = 0
    with torch.no_grad():
        for c0 in range(0, n_cov, chunk_sz):
            c1 = min(c0 + chunk_sz, n_cov)
            idx_c = cov_idx[c0:c1]
            K = len(idx_c)
            P = g_pos[idx_c]
            N = g_nrm[idx_c]

            top_w = torch.zeros((K, TOP_K), dtype=torch.float32, device=device)
            top_rgb = torch.zeros((K, TOP_K, 3), dtype=torch.float32, device=device)

            for vi, p in enumerate(train_poses):
                Hi, Wi = int(p["H"]), int(p["W"])
                fx, fy, cx, cy = p["fx"], p["fy"], p["cx"], p["cy"]

                pc = P @ R_all[vi].T + t_all[vi][None, :]
                zv = pc[:, 2]
                u = fx * (pc[:, 0] / zv.clamp(min=1e-4)) + cx
                v = fy * (pc[:, 1] / zv.clamp(min=1e-4)) + cy

                in_v = (zv > 0.05) & (u >= 1.5) & (u < Wi - 2.5) & (v >= 1.5) & (v < Hi - 2.5)
                if not torch.any(in_v):
                    continue
                ii = torch.nonzero(in_v, as_tuple=False).squeeze(-1)
                zv_i = zv[ii]

                ud = u[ii].round().long().clamp(0, Wi - 1)
                vd = v[ii].round().long().clamp(0, Hi - 1)
                d_m = view_depths[vi][vd, ud]
                is_edge_i = view_depth_edges[vi][vd, ud]
                is_jump_i = view_hard_depth_jumps[vi][vd, ud]

                vdir = C_all[vi][None, :] - P[ii]
                vdir = vdir / vdir.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                cos_th = (N[ii] * vdir).sum(dim=-1).clamp(min=0.0)

                # Hard-reject true occlusion jumps & two-sided depth mismatch; strongly penalize mild depth edges
                vis = (
                    (d_m > 0.05)
                    & ((zv_i - d_m).abs() <= depth_tol)
                    & (~is_jump_i)
                    & (cos_th >= cos_min)
                )
                if not torch.any(vis):
                    continue
                ii = ii[vis]
                zv_i = zv_i[vis]
                cos_th = cos_th[vis]
                is_edge_i = is_edge_i[vis]

                gx = (u[ii] / float(Wi - 1)) * 2.0 - 1.0
                gy = (v[ii] / float(Hi - 1)) * 2.0 - 1.0
                grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)

                col_s = F.grid_sample(
                    rgb_dil_list[vi], grid, mode="bilinear", align_corners=True
                )[0, :, :, 0].T
                alp_e = F.grid_sample(
                    alpha_ero_list[vi], grid, mode="bilinear", align_corners=True
                )[0, 0, :, 0]

                good = alp_e >= alpha_min
                if not torch.any(good):
                    continue
                ii = ii[good]
                col_s = col_s[good]
                alp_e = alp_e[good]
                cos_th = cos_th[good]
                zv_i = zv_i[good]
                is_edge_i = is_edge_i[good]

                # Weight closeup 768px views higher via pixel density * cos^2; penalize mild depth edges 20:1
                px_density = (fx / zv_i.clamp(min=0.25)) * (fy / zv_i.clamp(min=0.25)) * 1e-6
                closeup_boost = 1.5 if p["is_closeup"] else 1.0
                edge_pen = torch.where(is_edge_i, 0.05, 1.0)
                w_tot = px_density * closeup_boost * (cos_th ** 2) * alp_e * edge_pen

                min_vals, min_slot = top_w[ii].min(dim=1)
                better = w_tot > min_vals
                if torch.any(better):
                    upd_rows = ii[better]
                    slots = min_slot[better]
                    top_w[upd_rows, slots] = w_tot[better]
                    top_rgb[upd_rows, slots] = col_s[better]

            # Color-median outlier rejection across Top-K candidate views (zero views with mean L1 > 0.14)
            sort_w, sort_idx = torch.sort(top_w, dim=1, descending=True)
            sort_rgb = torch.gather(
                top_rgb, 1, sort_idx.unsqueeze(-1).expand(-1, -1, 3)
            )
            n_valid = (sort_w > 1e-8).sum(dim=1)

            # Exactly 2 valid views: if they differ > median_l1_thresh, prefer higher-weight view (slot 0)
            m2 = n_valid == 2
            if torch.any(m2):
                l1_01 = (sort_rgb[m2, 0] - sort_rgb[m2, 1]).abs().mean(dim=-1)
                rej2 = l1_01 > median_l1_thresh
                if torch.any(rej2):
                    outliers_rejected_total += int(rej2.sum().item())
                    w2 = sort_w[m2]
                    w2[rej2, 1] = 0.0
                    sort_w[m2] = w2

            # >= 3 valid views: exact per-channel median across ONLY valid views
            for m_val in (3, 4, 5):
                sel_m = n_valid == m_val
                if not torch.any(sel_m):
                    continue
                sub_rgb = sort_rgb[sel_m, :m_val, :]  # (M, m_val, 3)
                sorted_c = torch.sort(sub_rgb, dim=1).values
                if m_val == 3:
                    med = sorted_c[:, 1, :]
                elif m_val == 4:
                    med = 0.5 * (sorted_c[:, 1, :] + sorted_c[:, 2, :])
                else:
                    med = sorted_c[:, 2, :]
                l1_err = (sub_rgb - med[:, None, :]).abs().mean(dim=-1)  # (M, m_val)
                keep_m = l1_err <= median_l1_thresh
                # If bimodal split leaves no view within threshold, keep highest-weight slot 0
                none_kept = ~keep_m.any(dim=1)
                if torch.any(none_kept):
                    keep_m[none_kept, 0] = True
                outliers_rejected_total += int((~keep_m).sum().item())
                sub_w = sort_w[sel_m, :m_val]
                sort_w[sel_m, :m_val] = torch.where(keep_m, sub_w, torch.zeros_like(sub_w))

            w_sum = sort_w.sum(dim=1)
            has_v = w_sum > 1e-8
            if torch.any(has_v):
                blended = (sort_w[has_v, :, None] * sort_rgb[has_v]).sum(dim=1) / w_sum[has_v, None]
                tex_init[idx_c[has_v]] = blended.clamp(0.0, 1.0)
                seen_mask[idx_c[has_v]] = True

    t_bake = time.perf_counter() - t_bk0
    del g_nrm, view_depths, view_hard_depth_jumps, R_all, t_all, C_all

    # 5. Zero-Garbage 2-Stage Mesh-Surface Harmonic Diffusion Crevice Fill (strictly from seen_mask texels)
    t_fill0 = time.perf_counter()
    unseen_mask = g_cov & (~seen_mask)
    n_unseen = int(unseen_mask.sum().item())
    crevice_source = "mesh_surface_seen_diffusion"
    vert_seen_pct = 100.0

    if n_unseen > 0:
        seen_idx = torch.nonzero(seen_mask, as_tuple=False).squeeze(-1)
        if seen_idx.numel() > 0:
            # Stage 5a: Welded 3D vertex graph (1e-5 quantization so UV seams & hard-edge splits stay connected)
            v_q = np.round(uv_verts.astype(np.float64) * 1e5).astype(np.int64)
            _, first_idx, welded_v_idx = np.unique(
                v_q, axis=0, return_index=True, return_inverse=True
            )
            welded_v_idx = welded_v_idx.astype(np.int32)
            n_vw = int(len(first_idx))
            welded_pos = np.ascontiguousarray(uv_verts[first_idx], dtype=np.float32)
            welded_faces = welded_v_idx[uv_faces].astype(np.int32)
            wf_t = torch.from_numpy(welded_faces).to(device=device, dtype=torch.long)

            # Barycentric accumulation of seen_mask texels onto welded 3D vertices
            seen_fid = g_fid[seen_idx].long()
            valid_sf = seen_fid >= 0
            seen_idx_v = seen_idx[valid_sf]
            seen_fid = seen_fid[valid_sf]
            seen_bary = g_bary[seen_idx_v]  # (S, 3)
            seen_col = tex_init[seen_idx_v]  # (S, 3)
            seen_wv = wf_t[seen_fid]  # (S, 3)

            vert_rgb_acc = torch.zeros((n_vw, 3), dtype=torch.float32, device=device)
            vert_w_acc = torch.zeros((n_vw,), dtype=torch.float32, device=device)
            for c_i in range(3):
                w_c = seen_bary[:, c_i]
                v_c = seen_wv[:, c_i]
                vert_w_acc.scatter_add_(0, v_c, w_c)
                vert_rgb_acc.scatter_add_(0, v_c[:, None].expand(-1, 3), seen_col * w_c[:, None])

            vert_seen_mask_np = (vert_w_acc > 1e-6).detach().cpu().numpy()
            vert_seen_pct = round(100.0 * float(np.count_nonzero(vert_seen_mask_np)) / max(n_vw, 1), 2)
            vert_rgb_seen = (
                (vert_rgb_acc / vert_w_acc.clamp(min=1e-6)[:, None])
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            del vert_rgb_acc, vert_w_acc

            # Build deduplicated undirected 3D mesh edge graph on welded vertices
            e0 = welded_faces[:, [0, 1]]
            e1 = welded_faces[:, [1, 2]]
            e2 = welded_faces[:, [2, 0]]
            all_e = np.vstack([e0, e1, e2])
            all_e = all_e[all_e[:, 0] != all_e[:, 1]]
            u_e = np.concatenate([all_e[:, 0], all_e[:, 1]])
            v_e = np.concatenate([all_e[:, 1], all_e[:, 0]])
            ek = u_e.astype(np.int64) * np.int64(n_vw) + v_e.astype(np.int64)
            _, uniq_ei = np.unique(ek, return_index=True)
            u_e = u_e[uniq_ei]
            v_e = v_e[uniq_ei]

            A_bin = csr_matrix(
                (np.ones(len(u_e), dtype=np.float32), (u_e, v_e)),
                shape=(n_vw, n_vw),
                dtype=np.float32,
            )
            deg = np.bincount(u_e, minlength=n_vw).astype(np.float32)
            inv_deg = np.where(deg > 0.0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)
            A_norm = csr_matrix(
                (inv_deg[u_e], (u_e, v_e)),
                shape=(n_vw, n_vw),
                dtype=np.float32,
            )

            # Wavefront BFS seed along connected mesh edges (prevents dark zero-init bias deep in caps)
            known = vert_seen_mask_np.copy()
            x_cur = np.where(known[:, None], vert_rgb_seen, 0.0).astype(np.float32)
            for _ in range(256):
                unknown = ~known
                if not np.any(unknown):
                    break
                nbr_cnt = A_bin @ known.astype(np.float32)
                front = unknown & (nbr_cnt > 0.5)
                if not np.any(front):
                    break
                nbr_sum = A_bin @ (x_cur * known[:, None].astype(np.float32))
                x_cur[front] = nbr_sum[front] / nbr_cnt[front, None]
                known[front] = True

            # Handle any completely disconnected micro-component with 0 seen vertices using strictly known vertices
            still_unk = ~known
            if np.any(still_unk) and np.any(known):
                tree_k = cKDTree(welded_pos[known])
                _, nn_k = tree_k.query(welded_pos[still_unk], k=1, workers=-1)
                x_cur[still_unk] = x_cur[known][nn_k]

            # Vectorized Jacobi harmonic diffusion (160 iters) holding vert_seen_mask fixed as Dirichlet BCs
            dirichlet = vert_seen_mask_np
            x_fixed = vert_rgb_seen[dirichlet].copy()
            has_deg = (deg > 0.0)[:, None]
            for _ in range(int(diffusion_iters)):
                x_next = A_norm @ x_cur
                x_cur = np.where(has_deg, x_next, x_cur)
                x_cur[dirichlet] = x_fixed

            # Stage 5b: Exact O(1) per-texel triangle barycentric lookup from G-buffer g_fid + g_bary
            vert_rgb_t = torch.from_numpy(np.clip(x_cur, 0.0, 1.0).astype(np.float32)).to(device)
            un_idx = torch.nonzero(unseen_mask, as_tuple=False).squeeze(-1)
            un_fid = g_fid[un_idx].long()
            valid_uf = un_fid >= 0
            if torch.any(valid_uf):
                u_i = un_idx[valid_uf]
                u_f = un_fid[valid_uf]
                u_b = g_bary[u_i]
                u_wv = wf_t[u_f]
                fill_col = (
                    u_b[:, 0:1] * vert_rgb_t[u_wv[:, 0]]
                    + u_b[:, 1:2] * vert_rgb_t[u_wv[:, 1]]
                    + u_b[:, 2:3] * vert_rgb_t[u_wv[:, 2]]
                )
                tex_init[u_i] = fill_col.clamp(0.0, 1.0)
            del wf_t, vert_rgb_t
        else:
            tex_init[unseen_mask] = 0.5
            crevice_source = "neutral_gray_fallback"

    del g_pos, g_fid, g_bary
    cov_4d = g_cov.view(1, 1, H, W)
    img_init_4d = tex_init.view(H, W, 3).permute(2, 0, 1).unsqueeze(0).contiguous()
    del tex_init
    img_init_4d, _ = _dilate_gutter_gpu(img_init_4d, cov_4d, iters=gutter_px)
    t_fill = time.perf_counter() - t_fill0

    # 6. 60-step PyTorch CUDA Differentiable Texture Refinement against un-dilated rgb_raw_list
    #    masked strictly by (~is_depth_edge) & (alpha_ero >= 0.80)
    t_opt0 = time.perf_counter()
    n_views = len(train_poses)
    opt_masks: list[torch.Tensor] = []
    for vi in range(n_views):
        m_v = (
            view_valid_fg[vi]
            & (~view_depth_edges[vi])
            & (alpha_ero_list[vi][0, 0] >= 0.80)
        ).unsqueeze(0).unsqueeze(0).float()
        opt_masks.append(m_v)
    del view_valid_fg, view_depth_edges, alpha_raw_list, alpha_ero_list, rgb_dil_list

    loss_first = 0.0
    loss_last = 0.0
    if diff_steps > 0 and n_views > 0:
        tex_param = img_init_4d.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([tex_param], lr=0.014)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(diff_steps)), eta_min=0.003)

        # Precompute edge-preserving TV weights from initial baked atlas
        with torch.no_grad():
            cov_f = cov_4d.float()
            cov_x = cov_f[:, :, :, 1:] * cov_f[:, :, :, :-1]
            cov_y = cov_f[:, :, 1:, :] * cov_f[:, :, :-1, :]
            gx_init = (img_init_4d[:, :, :, 1:] - img_init_4d[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
            gy_init = (img_init_4d[:, :, 1:, :] - img_init_4d[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
            tv_wx = torch.exp(-12.0 * gx_init) * cov_x
            tv_wy = torch.exp(-12.0 * gy_init) * cov_y
            tv_wx_den = cov_x.sum().clamp(min=1.0)
            tv_wy_den = cov_y.sum().clamp(min=1.0)
            unseen_f = unseen_mask.view(1, 1, H, W).float()
            unseen_den = unseen_f.sum().clamp(min=1.0)

        closeup_ids = [i for i, p in enumerate(train_poses) if p["is_closeup"]]
        whole_ids = [i for i, p in enumerate(train_poses) if not p["is_closeup"]]
        rng = np.random.default_rng(42)

        for step in range(int(diff_steps)):
            sel: list[int] = []
            if closeup_ids:
                k_c = min(2, len(closeup_ids))
                sel.extend(rng.choice(closeup_ids, size=k_c, replace=False).tolist())
            if whole_ids:
                k_w = min(2, len(whole_ids))
                sel.extend(rng.choice(whole_ids, size=k_w, replace=False).tolist())
            if not sel:
                sel = rng.choice(n_views, size=min(4, n_views), replace=False).tolist()

            l1_acc = torch.zeros((), dtype=torch.float32, device=device)
            edge_acc = torch.zeros((), dtype=torch.float32, device=device)
            w_sum_step = 0.0

            for vi in sel:
                grid_v = view_uv_grids[vi].unsqueeze(0)
                mask_v = opt_masks[vi]
                tgt_v = rgb_raw_list[vi]
                pred_v = F.grid_sample(
                    tex_param,
                    grid_v,
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=False,
                )
                v_wt = 1.5 if train_poses[vi]["is_closeup"] else 1.0
                m_den = mask_v.sum().clamp(min=1.0)
                l1_v = ((pred_v - tgt_v).abs() * mask_v).sum() / (m_den * 3.0)

                m_in = (-F.max_pool2d(-mask_v, kernel_size=3, stride=1, padding=1) > 0.99)[:, :, 1:-1, 1:-1]
                g_p = _sobel_grad(pred_v)
                g_t = _sobel_grad(tgt_v)
                edge_v = ((g_p - g_t).abs() * m_in.float()).sum() / (m_in.float().sum().clamp(min=1.0) * 6.0)

                l1_acc = l1_acc + v_wt * l1_v
                edge_acc = edge_acc + v_wt * edge_v
                w_sum_step += v_wt

            l1_loss = l1_acc / max(w_sum_step, 1e-6)
            edge_loss = edge_acc / max(w_sum_step, 1e-6)

            # Mild edge-preserving Total Variation on texture atlas
            dx = tex_param[:, :, :, 1:] - tex_param[:, :, :, :-1]
            dy = tex_param[:, :, 1:, :] - tex_param[:, :, :-1, :]
            tv_x = (tv_wx * torch.sqrt(dx * dx + 1e-6)).sum() / (tv_wx_den * 3.0)
            tv_y = (tv_wy * torch.sqrt(dy * dy + 1e-6)).sum() / (tv_wy_den * 3.0)
            tv_loss = 0.5 * (tv_x + tv_y)

            anchor_unseen = (((tex_param - img_init_4d) ** 2) * unseen_f).sum() / (unseen_den * 3.0)
            loss = l1_loss + 0.12 * edge_loss + float(tv_weight) * tv_loss + 0.02 * anchor_unseen

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                tex_param.clamp_(0.0, 1.0)

            lv = float(loss.item())
            if step == 0:
                loss_first = lv
            loss_last = lv

        with torch.no_grad():
            img_final_4d, _ = _dilate_gutter_gpu(tex_param.detach(), cov_4d, iters=gutter_px)
        del tex_param, opt, sched, tv_wx, tv_wy, unseen_f
    else:
        img_final_4d = img_init_4d.clone()

    tex_u8 = (
        torch.round(img_final_4d[0].permute(1, 2, 0).clamp(0.0, 1.0) * 255.0)
        .to(torch.uint8)
        .cpu()
        .numpy()
    )

    del img_init_4d, img_final_4d, cov_4d, g_cov, seen_mask, unseen_mask
    del rgb_raw_list, view_uv_grids, opt_masks
    _cleanup_cuda(device)

    t_opt = time.perf_counter() - t_opt0
    stats = {
        "tex_size": int(tex_size),
        "n_train_views": int(n_views),
        "n_whole_views": int(sum(1 for p in train_poses if not p["is_closeup"])),
        "n_closeup_views": int(sum(1 for p in train_poses if p["is_closeup"])),
        "covered_texels": n_cov,
        "coverage_pct": round(100.0 * n_cov / float(H * W), 2),
        "unseen_crevice_texels": n_unseen,
        "unseen_crevice_pct": round(100.0 * n_unseen / max(n_cov, 1), 2),
        "welded_vert_seen_pct": vert_seen_pct,
        "crevice_fill_source": crevice_source,
        "diffusion_iters": int(diffusion_iters),
        "top_k_views": int(TOP_K),
        "median_l1_thresh": float(median_l1_thresh),
        "median_outliers_rejected": int(outliers_rejected_total),
        "gutter_dilation_px": int(gutter_px),
        "depth_tol": round(float(depth_tol), 5),
        "cos_min": float(cos_min),
        "alpha_min": float(alpha_min),
        "diff_steps": int(diff_steps),
        "tv_weight": float(tv_weight),
        "diff_loss_init": round(loss_first, 5),
        "diff_loss_final": round(loss_last, 5),
        "timings_s": {
            "zbuf_and_gbuf_s": round(t_zbuf, 3),
            "multiview_bake_s": round(t_bake, 3),
            "crevice_and_dilation_s": round(t_fill, 3),
            "diff_refine_s": round(t_opt, 3),
            "total_bake_refine_s": round(time.perf_counter() - t_total0, 3),
        },
    }
    return tex_u8, stats


# ---------------------------------------------------------------------------
# Feature (4): Photometric Audit (12 whole + 6 train closeups + 2 holdout closeups)
# ---------------------------------------------------------------------------

def _compute_ssim_torch(pred_bchw: torch.Tensor, gt_bchw: torch.Tensor) -> float:
    c1 = 0.01 * 0.01
    c2 = 0.03 * 0.03
    coords = torch.arange(11, dtype=torch.float32, device=pred_bchw.device) - 5.0
    g1d = torch.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
    g1d = g1d / g1d.sum()
    win = (g1d[:, None] * g1d[None, :]).view(1, 1, 11, 11).repeat(3, 1, 1, 1)
    mu1 = F.conv2d(pred_bchw, win, padding=5, groups=3)
    mu2 = F.conv2d(gt_bchw, win, padding=5, groups=3)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sig1 = F.conv2d(pred_bchw * pred_bchw, win, padding=5, groups=3) - mu1_sq
    sig2 = F.conv2d(gt_bchw * gt_bchw, win, padding=5, groups=3) - mu2_sq
    sig12 = F.conv2d(pred_bchw * gt_bchw, win, padding=5, groups=3) - mu1_mu2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sig12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sig1 + sig2 + c2)
    return float((num / den.clamp(min=1e-12)).mean().item())


def _bbox_from_alpha(alpha: np.ndarray) -> tuple[int, int, int, int]:
    h, w = alpha.shape
    ys, xs = np.where(alpha > 0.05)
    if len(xs) == 0:
        return 0, h, 0, w
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def _aggregate_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n_views": 0}
    return {
        "n_views": len(rows),
        "mean_psnr_db": round(float(np.mean([r["psnr_db"] for r in rows])), 3),
        "mean_bbox_psnr_db": round(float(np.mean([r["bbox_psnr_db"] for r in rows])), 3),
        "mean_ssim": round(float(np.mean([r["ssim"] for r in rows])), 5),
        "mean_silhouette_iou": round(float(np.mean([r["silhouette_iou"] for r in rows])), 5),
    }


@torch.no_grad()
def run_photometric_audit(
    uv_verts_zup: np.ndarray,
    uv_coords: np.ndarray,
    uv_faces: np.ndarray,
    tex_u8_rgb: np.ndarray,
    train_poses: list[dict[str, Any]],
    holdout_poses: list[dict[str, Any]],
    device: torch.device,
    bg_val: float = 0.0,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """
    Evaluate textured mesh against GT across 12 whole + 6 train closeups + 2 holdout closeups.
    Returns `(audit_summary_dict, poster_sample_renders)`.
    """
    t0 = time.perf_counter()
    all_poses = list(train_poses) + list(holdout_poses)

    tex_4d = (
        torch.from_numpy(tex_u8_rgb.astype(np.float32) * (1.0 / 255.0))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .contiguous()
        .to(device)
    )
    verts_t = torch.from_numpy(uv_verts_zup).to(device)
    uvs_t = torch.from_numpy(uv_coords).to(device)
    faces_t = torch.from_numpy(uv_faces).to(device=device, dtype=torch.long)

    rows: list[dict[str, Any]] = []
    poster_samples: dict[str, dict[str, Any]] = {}

    for p in all_poses:
        d_hw, uv_hw2, _ = rasterize_view_zbuf_and_uv_gpu(
            verts_t, uvs_t, faces_t, p, device, cos_valid_min=0.01
        )
        sampled = F.grid_sample(
            tex_4d,
            uv_hw2.unsqueeze(0),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )[0]  # (3, H, W)
        pred_fg_t = d_hw > 0.05
        bg_t = torch.full_like(sampled, float(bg_val))
        pred_chw = torch.where(pred_fg_t.unsqueeze(0), sampled, bg_t).clamp(0.0, 1.0)

        rgba_u8 = _read_rgba_u8(p["img_path"])
        rgba_f = rgba_u8.astype(np.float32) * (1.0 / 255.0)
        gt_alpha = np.clip(rgba_f[:, :, 3], 0.0, 1.0)
        gt_comp = np.clip(
            rgba_f[:, :, :3] * gt_alpha[:, :, None] + (1.0 - gt_alpha[:, :, None]) * float(bg_val),
            0.0,
            1.0,
        ).astype(np.float32)

        gt_chw = torch.from_numpy(gt_comp).permute(2, 0, 1).to(device)
        ssim_v = _compute_ssim_torch(pred_chw.unsqueeze(0), gt_chw.unsqueeze(0))

        pred_f32 = pred_chw.permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
        pred_fg = pred_fg_t.detach().cpu().numpy()

        err = np.mean((pred_f32 - gt_comp) ** 2, axis=-1)
        mse_full = float(err.mean())
        psnr_db = -10.0 * math.log10(max(mse_full, 1e-10))

        y0, y1, x0, x1 = _bbox_from_alpha(gt_alpha)
        mse_bb = float(np.mean((pred_f32[y0:y1, x0:x1] - gt_comp[y0:y1, x0:x1]) ** 2))
        bb_psnr_db = -10.0 * math.log10(max(mse_bb, 1e-10))

        gt_fg = gt_alpha >= 0.5
        inter = float(np.logical_and(gt_fg, pred_fg).sum())
        union = float(np.logical_or(gt_fg, pred_fg).sum())
        sil_iou = inter / max(union, 1.0)

        rec = {
            "view_name": p["name"],
            "group": p["group"],
            "roi": p["roi"],
            "resolution": [int(p["W"]), int(p["H"])],
            "psnr_db": round(psnr_db, 4),
            "bbox_psnr_db": round(bb_psnr_db, 4),
            "ssim": round(ssim_v, 5),
            "silhouette_iou": round(sil_iou, 5),
        }
        rows.append(rec)

        if p["group"] == "holdout_closeup" or (
            p["group"] == "whole" and "whole_sample" not in poster_samples
        ):
            key = p["name"] if p["group"] == "holdout_closeup" else "whole_sample"
            poster_samples[key] = {
                "meta": rec,
                "gt_u8": np.clip(np.rint(gt_comp * 255.0), 0, 255).astype(np.uint8),
                "pred_u8": np.clip(np.rint(pred_f32 * 255.0), 0, 255).astype(np.uint8),
            }

    del tex_4d, verts_t, uvs_t, faces_t
    _cleanup_cuda(device)

    whole_rows = [r for r in rows if r["group"] == "whole"]
    train_close_rows = [r for r in rows if r["group"] == "train_closeup"]
    holdout_rows = [r for r in rows if r["group"] == "holdout_closeup"]

    audit = {
        "bg_val": float(bg_val),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "whole_12": _aggregate_audit(whole_rows),
        "train_closeups_6": _aggregate_audit(train_close_rows),
        "holdout_closeups_2": _aggregate_audit(holdout_rows),
        "all_views": _aggregate_audit(rows),
        "per_view": rows,
    }
    return audit, poster_samples


# ---------------------------------------------------------------------------
# Feature (5): Sloyd-Valid glTF 2.0 `.GLB` Export + Structural Validator
# ---------------------------------------------------------------------------

def _mesh_topology_audit(verts: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    """Compute boundary edges, non-manifold edges, watertightness, and Euler characteristic."""
    n_f = int(len(faces))
    if n_f == 0:
        return {
            "is_watertight": False,
            "boundary_edges": 0,
            "non_manifold_edges": 0,
            "collapsed_edges": 0,
            "unique_edges": 0,
            "euler_characteristic": 0,
        }
    e0 = np.sort(faces[:, [0, 1]], axis=1)
    e1 = np.sort(faces[:, [1, 2]], axis=1)
    e2 = np.sort(faces[:, [2, 0]], axis=1)
    edges = np.vstack([e0, e1, e2])
    # UV and normal splits copy the same position; merge only those coincident positions.
    used_vertices, edge_indices = np.unique(edges, return_inverse=True)
    _, inv_geo = np.unique(verts[used_vertices], axis=0, return_inverse=True)
    e_geo = np.sort(inv_geo[edge_indices].reshape(edges.shape), axis=1)
    n_vg = int(inv_geo.max()) + 1
    keys = e_geo[:, 0].astype(np.int64) * (n_vg + 1) + e_geo[:, 1].astype(np.int64)
    unique_keys, counts = np.unique(keys, return_counts=True)
    boundary = int(np.count_nonzero(counts == 1))
    non_manifold = int(np.count_nonzero(counts > 2))
    collapsed = int(np.count_nonzero(unique_keys // (n_vg + 1) == unique_keys % (n_vg + 1)))
    n_e = int(len(counts))
    return {
        "is_watertight": bool(boundary == 0 and non_manifold == 0 and collapsed == 0),
        "boundary_edges": boundary,
        "non_manifold_edges": non_manifold,
        "collapsed_edges": collapsed,
        "unique_edges": n_e,
        "welded_vertices": n_vg,
        "euler_characteristic": int(n_vg - n_e + n_f),
    }


def export_sloyd_glb(
    out_glb: Path,
    verts_yup: np.ndarray,
    normals_yup: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    png_bytes: bytes,
    *,
    node_name: str = "SimpleJapaneseTree_Stage3_Textured",
    metallic: float = 0.0,
    roughness: float = 0.85,
) -> dict[str, Any]:
    """Write self-contained binary glTF 2.0 `.glb` (embedded PNG, NO `COLOR_0`)."""
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    bin_parts: list[bytes] = []
    cur = 0

    def _append_bv(raw_bytes: bytes, target: int | None) -> int:
        nonlocal cur
        pad = (4 - (cur % 4)) % 4
        if pad:
            bin_parts.append(b"\x00" * pad)
            cur += pad
        bv_idx = len(buffer_views)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": cur, "byteLength": len(raw_bytes)}
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)
        bin_parts.append(raw_bytes)
        cur += len(raw_bytes)
        return bv_idx

    pos = np.ascontiguousarray(verts_yup, dtype="<f4")
    nrm = np.ascontiguousarray(normals_yup, dtype="<f4")
    uv = np.ascontiguousarray(uvs, dtype="<f4")
    idx = np.ascontiguousarray(faces.reshape(-1), dtype="<u4")

    bv_pos = _append_bv(pos.tobytes(), target=34962)
    bv_nrm = _append_bv(nrm.tobytes(), target=34962)
    bv_uv = _append_bv(uv.tobytes(), target=34962)
    bv_idx = _append_bv(idx.tobytes(), target=34963)
    bv_png = _append_bv(png_bytes, target=None)

    tail = (4 - (cur % 4)) % 4
    if tail:
        bin_parts.append(b"\x00" * tail)
    bin_blob = b"".join(bin_parts)

    accessors.extend(
        [
            {
                "bufferView": bv_pos,
                "componentType": 5126,
                "count": int(len(pos)),
                "type": "VEC3",
                "min": pos.min(axis=0).astype(float).tolist(),
                "max": pos.max(axis=0).astype(float).tolist(),
            },
            {
                "bufferView": bv_nrm,
                "componentType": 5126,
                "count": int(len(nrm)),
                "type": "VEC3",
            },
            {
                "bufferView": bv_uv,
                "componentType": 5126,
                "count": int(len(uv)),
                "type": "VEC2",
            },
            {
                "bufferView": bv_idx,
                "componentType": 5125,
                "count": int(idx.size),
                "type": "SCALAR",
                "min": [int(idx.min())],
                "max": [int(idx.max())],
            },
        ]
    )

    gltf = {
        "asset": {"version": "2.0", "generator": "Stage3.3 SimpleJapaneseTree MT+DCA xatlas DiffTex2K"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": node_name}],
        "materials": [
            {
                "name": "SimpleJapaneseTree_PBR_2K",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 0, "texCoord": 0},
                    "metallicFactor": float(metallic),
                    "roughnessFactor": float(roughness),
                },
                "doubleSided": False,
            }
        ],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": bv_png, "mimeType": "image/png", "name": "atlas_2k_srgb"}],
        "textures": [{"sampler": 0, "source": 0}],
        "meshes": [
            {
                "name": node_name,
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    jb = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    jp = (4 - (len(jb) % 4)) % 4
    if jp:
        jb += b" " * jp

    total_len = 12 + 8 + len(jb) + 8 + len(bin_blob)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    out_glb.write_bytes(
        struct.pack("<III", GLB_MAGIC, GLB_VERSION, total_len)
        + struct.pack("<II", len(jb), CHUNK_TYPE_JSON)
        + jb
        + struct.pack("<II", len(bin_blob), CHUNK_TYPE_BIN)
        + bin_blob
    )
    return {
        "glb_path": str(out_glb),
        "file_bytes": int(out_glb.stat().st_size),
        "file_mb": round(out_glb.stat().st_size / 1e6, 3),
        "node_name": node_name,
    }


def validate_glb_structural_and_sloyd(
    glb_path: Path,
    *,
    expected_tex_size: int = 2048,
    strict: bool = True,
) -> dict[str, Any]:
    """
    Standalone glTF 2.0 + Sloyd structural validator:
      - GLB header, chunk alignment, JSON/BIN padding
      - Valid buffers, bufferViews, accessors, materials, textures, images
      - Required attributes POSITION, NORMAL, TEXCOORD_0 and strict absence of COLOR_0
      - Finite values, unit normals, UV bounds [0, 1], y_min ~= 0, outward winding
      - Embedded PNG decodes cleanly with expected dimensions
      - Topology & watertightness audit
    """
    errors: list[str] = []
    warnings: list[str] = []
    if not glb_path.is_file():
        msg = f"GLB not found: {glb_path}"
        if strict:
            raise FileNotFoundError(msg)
        return {"valid": False, "errors": [msg], "warnings": []}

    raw = glb_path.read_bytes()
    file_bytes = len(raw)
    if file_bytes < 28:
        errors.append(f"GLB too small: {file_bytes} bytes")
        if strict:
            raise ValueError("; ".join(errors))
        return {"valid": False, "errors": errors, "warnings": warnings}

    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    if magic != GLB_MAGIC:
        errors.append(f"Invalid GLB magic 0x{magic:08X}")
    if version != GLB_VERSION:
        errors.append(f"Unsupported GLB version {version}")
    if total_len != file_bytes:
        errors.append(f"GLB length mismatch: header={total_len}, file={file_bytes}")

    offset = 12
    json_chunk: bytes | None = None
    bin_chunk: bytes | None = None
    chunk_i = 0
    while offset + 8 <= file_bytes:
        clen, ctype = struct.unpack_from("<II", raw, offset)
        cstart = offset + 8
        cend = cstart + clen
        if clen % 4 != 0:
            errors.append(f"Chunk {chunk_i} length {clen} not 4-byte aligned")
        if cend > file_bytes:
            errors.append(f"Chunk {chunk_i} overruns EOF")
            break
        data = raw[cstart:cend]
        if chunk_i == 0 and ctype != CHUNK_TYPE_JSON:
            errors.append("First GLB chunk must be JSON")
        if ctype == CHUNK_TYPE_JSON:
            if json_chunk is not None:
                errors.append("Duplicate JSON chunk")
            else:
                json_chunk = data
        elif ctype == CHUNK_TYPE_BIN:
            if bin_chunk is not None:
                errors.append("Duplicate BIN chunk")
            else:
                bin_chunk = data
        else:
            errors.append(f"Unexpected chunk type 0x{ctype:08X}")
        offset = cend
        chunk_i += 1

    if offset != file_bytes:
        errors.append(f"Trailing bytes after chunks: offset={offset}, file={file_bytes}")

    gltf: dict[str, Any] = {}
    if json_chunk is None:
        errors.append("Missing JSON chunk")
    else:
        lb = json_chunk.rfind(b"}")
        if lb == -1:
            errors.append("Malformed JSON chunk (missing '}')")
        else:
            pad_b = json_chunk[lb + 1 :]
            if not all(b == 0x20 for b in pad_b):
                errors.append("JSON chunk padding contains non-0x20 bytes")
        try:
            gltf = json.loads(json_chunk.decode("utf-8"))
        except Exception as exc:
            errors.append(f"JSON decode failed: {exc}")

    if bin_chunk is None:
        errors.append("Missing BIN chunk")

    if str(gltf.get("asset", {}).get("version", "")) != "2.0":
        errors.append(f"asset.version must be '2.0', got {gltf.get('asset', {}).get('version')!r}")

    buffers = gltf.get("buffers", [])
    bvs = gltf.get("bufferViews", [])
    accs = gltf.get("accessors", [])
    meshes = gltf.get("meshes", [])
    mats = gltf.get("materials", [])
    imgs = gltf.get("images", [])
    texs = gltf.get("textures", [])

    if bin_chunk is not None and buffers:
        if int(buffers[0].get("byteLength", -1)) > len(bin_chunk):
            errors.append("buffers[0].byteLength exceeds BIN chunk size")

    for bi, bv in enumerate(bvs):
        bo = int(bv.get("byteOffset", 0))
        bl = int(bv.get("byteLength", 0))
        if bo < 0 or bl <= 0 or (bin_chunk is not None and bo + bl > len(bin_chunk)):
            errors.append(f"bufferView[{bi}] out of BIN bounds ({bo}+{bl})")
        if bo % 4 != 0:
            errors.append(f"bufferView[{bi}] byteOffset {bo} not 4-byte aligned")

    type_comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    comp_dtypes = {5126: np.dtype("<f4"), 5125: np.dtype("<u4"), 5123: np.dtype("<u2")}

    def _read_acc(acc_idx: int) -> np.ndarray | None:
        if acc_idx < 0 or acc_idx >= len(accs) or bin_chunk is None:
            errors.append(f"Accessor index {acc_idx} out of range")
            return None
        acc = accs[acc_idx]
        bv_i = int(acc.get("bufferView", -1))
        if bv_i < 0 or bv_i >= len(bvs):
            errors.append(f"Accessor {acc_idx} invalid bufferView {bv_i}")
            return None
        bv = bvs[bv_i]
        dt = comp_dtypes.get(int(acc.get("componentType", -1)))
        nc = type_comps.get(str(acc.get("type", "")))
        cnt = int(acc.get("count", 0))
        if dt is None or nc is None or cnt <= 0:
            errors.append(f"Accessor {acc_idx} invalid componentType/type/count")
            return None
        bo = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        nbytes = cnt * nc * dt.itemsize
        if bo + nbytes > int(bv.get("byteOffset", 0)) + int(bv.get("byteLength", 0)):
            errors.append(f"Accessor {acc_idx} overruns bufferView {bv_i}")
            return None
        arr = np.frombuffer(bin_chunk[bo : bo + nbytes], dtype=dt)
        return arr.reshape(cnt, nc) if nc > 1 else arr

    no_color_0 = True
    finite_ok = True
    y_min_val = None
    min_winding_dot = None
    topo_info: dict[str, Any] = {}
    total_verts = 0
    total_tris = 0

    if not meshes:
        errors.append("No meshes in GLB")
    for mi, mesh in enumerate(meshes):
        for pi, prim in enumerate(mesh.get("primitives", [])):
            attrs = prim.get("attributes", {})
            if "COLOR_0" in attrs:
                no_color_0 = False
                errors.append(f"mesh[{mi}].prim[{pi}] contains forbidden COLOR_0 attribute")
            for req in ("POSITION", "NORMAL", "TEXCOORD_0"):
                if req not in attrs:
                    errors.append(f"mesh[{mi}].prim[{pi}] missing required attribute {req}")

            pos = _read_acc(attrs["POSITION"]) if "POSITION" in attrs else None
            nrm = _read_acc(attrs["NORMAL"]) if "NORMAL" in attrs else None
            uv = _read_acc(attrs["TEXCOORD_0"]) if "TEXCOORD_0" in attrs else None
            idx = _read_acc(prim["indices"]) if "indices" in prim else None

            if pos is not None:
                total_verts += len(pos)
                if not np.all(np.isfinite(pos)):
                    finite_ok = False
                    errors.append("Non-finite values in POSITION")
                else:
                    y_min_val = float(pos[:, 1].min())
                    if abs(y_min_val) > 1e-4:
                        errors.append(f"Expected y_min == 0.0, got {y_min_val:.6f}")
                    acc_p = accs[attrs["POSITION"]]
                    if "min" not in acc_p or "max" not in acc_p:
                        errors.append("POSITION accessor missing min/max bounds")
                    else:
                        if np.max(np.abs(np.asarray(acc_p["min"]) - pos.min(axis=0))) > 1e-4:
                            errors.append("POSITION accessor min mismatch")
                        if np.max(np.abs(np.asarray(acc_p["max"]) - pos.max(axis=0))) > 1e-4:
                            errors.append("POSITION accessor max mismatch")

            if nrm is not None:
                if not np.all(np.isfinite(nrm)):
                    finite_ok = False
                    errors.append("Non-finite values in NORMAL")
                else:
                    nl = np.linalg.norm(nrm, axis=1)
                    if float(nl.min()) < 0.95 or float(nl.max()) > 1.05:
                        errors.append(f"NORMAL lengths out of unit range [{nl.min():.4f}, {nl.max():.4f}]")

            if uv is not None:
                if not np.all(np.isfinite(uv)):
                    finite_ok = False
                    errors.append("Non-finite values in TEXCOORD_0")
                elif float(uv.min()) < 0.0 or float(uv.max()) > 1.0:
                    errors.append(f"TEXCOORD_0 out of [0, 1]: [{uv.min():.6f}, {uv.max():.6f}]")

            if idx is not None and pos is not None:
                if idx.size % 3 != 0:
                    errors.append("Indices count not divisible by 3")
                else:
                    tris = idx.reshape(-1, 3)
                    total_tris += len(tris)
                    if int(tris.max()) >= len(pos):
                        errors.append("Triangle index out of vertex bounds")
                    if nrm is not None:
                        tri_v = pos[tris]
                        cr = np.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0])
                        cr /= np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-12)
                        an = nrm[tris].sum(axis=1)
                        an /= np.maximum(np.linalg.norm(an, axis=1, keepdims=True), 1e-12)
                        dots_val = np.sum(cr * an, axis=1)
                        min_winding_dot = float(np.min(dots_val))
                        mean_winding_dot = float(np.mean(dots_val))
                        neg_frac = float(np.count_nonzero(dots_val < 0.0)) / max(float(len(dots_val)), 1.0)
                        if mean_winding_dot <= 0.0 or neg_frac > 0.02:
                            errors.append(
                                f"Inward triangle winding detected: min_dot={min_winding_dot:.5f}, "
                                f"mean_dot={mean_winding_dot:.5f}, neg_frac={neg_frac:.4f}"
                            )
                        elif min_winding_dot <= 0.0:
                            warnings.append(
                                f"Sharp-crease negative face/vertex normal dot on {neg_frac * 100.0:.2f}% "
                                f"of faces (min_dot={min_winding_dot:.5f})"
                            )
                    topo_info = _mesh_topology_audit(pos, tris)

    # Material & texture checks
    tex_dims = None
    tex_std = None
    if not mats:
        errors.append("No materials defined")
    else:
        pbr = mats[0].get("pbrMetallicRoughness", {})
        if "baseColorTexture" not in pbr:
            errors.append("Material missing baseColorTexture")
        if abs(float(pbr.get("metallicFactor", -1.0)) - 0.0) > 1e-4:
            warnings.append(f"metallicFactor={pbr.get('metallicFactor')} != 0.0")
        if abs(float(pbr.get("roughnessFactor", -1.0)) - 0.85) > 1e-2:
            warnings.append(f"roughnessFactor={pbr.get('roughnessFactor')} != 0.85")

    if not imgs or not texs or bin_chunk is None:
        errors.append("Missing embedded texture/image")
    else:
        im0 = imgs[0]
        if im0.get("mimeType") != "image/png":
            errors.append(f"Expected image/png, got {im0.get('mimeType')!r}")
        bv_im = bvs[int(im0["bufferView"])]
        bo = int(bv_im.get("byteOffset", 0))
        bl = int(bv_im.get("byteLength", 0))
        png_data = bin_chunk[bo : bo + bl]
        dec = cv2.imdecode(np.frombuffer(png_data, np.uint8), cv2.IMREAD_UNCHANGED)
        if dec is None:
            errors.append("Embedded PNG failed to decode")
        else:
            th, tw = int(dec.shape[0]), int(dec.shape[1])
            tex_dims = [tw, th]
            tex_std = round(float(dec.std()), 3)
            if tw != expected_tex_size or th != expected_tex_size:
                errors.append(f"Texture dims {tw}x{th} != expected {expected_tex_size}x{expected_tex_size}")

    if topo_info and not topo_info.get("is_watertight", False):
        warnings.append(
            f"Non-watertight organic surface: boundary_edges={topo_info.get('boundary_edges')}, "
            f"non_manifold_edges={topo_info.get('non_manifold_edges')}"
        )

    valid = len(errors) == 0
    result = {
        "valid": valid,
        "glb_path": str(glb_path),
        "file_bytes": file_bytes,
        "file_mb": round(file_bytes / 1e6, 3),
        "vertices": total_verts,
        "triangles": total_tris,
        "no_color_0": no_color_0,
        "finite_ok": finite_ok,
        "y_min": round(y_min_val, 6) if y_min_val is not None else None,
        "min_winding_dot": round(min_winding_dot, 6) if min_winding_dot is not None else None,
        "texture_dims": tex_dims,
        "texture_std": tex_std,
        "topology": topo_info,
        "errors": errors,
        "warnings": warnings,
    }
    if strict and not valid:
        raise ValueError(f"Sloyd/glTF validation failed for {glb_path.name}: {errors}")
    return result


# ---------------------------------------------------------------------------
# Feature (6): Self-Contained Offline WebGL 2.0 Interactive Viewer
# ---------------------------------------------------------------------------

def _quantize_pos_i16(pts: np.ndarray, bmin: np.ndarray, scale: np.ndarray) -> np.ndarray:
    norm = (pts.astype(np.float64) - bmin[None, :]) / np.maximum(scale[None, :], 1e-12)
    return np.clip(np.round(norm) - 32768.0, -32768.0, 32767.0).astype("<i2")


def _quantize_nrm_i8(nrms: np.ndarray) -> np.ndarray:
    ln = np.linalg.norm(nrms, axis=1, keepdims=True)
    u = nrms / np.maximum(ln, 1e-10)
    return np.clip(np.round(u.astype(np.float32) * 127.0), -127, 127).astype("<i1")


def _quantize_uv_u16(uvs: np.ndarray) -> np.ndarray:
    return np.clip(np.round(uvs.astype(np.float64) * 65535.0), 0.0, 65535.0).astype("<u2")


def _b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def _compute_camera_presets_yup(
    verts_yup: np.ndarray,
    y_shift: float,
    train_poses: list[dict[str, Any]],
    holdout_poses: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build Full Front, Full Top, Closeup Left, Closeup Right presets in Y-up coordinates."""
    p2 = np.percentile(verts_yup, 2.0, axis=0)
    p98 = np.percentile(verts_yup, 98.0, axis=0)
    center = (0.5 * (p2 + p98)).astype(np.float64)
    extent = np.maximum(p98 - p2, 1e-3).astype(np.float64)
    diag = float(np.linalg.norm(extent))
    height = float(max(verts_yup[:, 1].max() - verts_yup[:, 1].min(), extent[1], 1e-3))

    def _to_yup(pt_zup: np.ndarray) -> np.ndarray:
        p = (pt_zup.astype(np.float64) @ R_ZUP_TO_YUP.astype(np.float64).T).copy()
        p[1] += float(y_shift)
        return p

    def _pose_from_roi(roi_name: str, fb_target: list[float], fb_az: float, fb_el: float) -> dict[str, Any]:
        cands = [p for p in holdout_poses if p.get("roi") == roi_name]
        if not cands:
            cands = [p for p in train_poses if p.get("roi") == roi_name]
        if cands:
            fr = cands[0]
            eye_y = _to_yup(fr["eye"])
            tgt_y = _to_yup(fr["target"])
            off = eye_y - tgt_y
            dist = float(max(np.linalg.norm(off), 0.35 * diag))
            az = float(math.atan2(off[0], off[2]))
            el = float(math.asin(max(-0.98, min(0.98, off[1] / dist))))
            return {
                "target": [round(float(v), 4) for v in tgt_y],
                "az": round(az, 5),
                "el": round(el, 5),
                "dist": round(dist * 0.72, 4),
            }
        return {
            "target": [round(float(v), 4) for v in fb_target],
            "az": round(fb_az, 5),
            "el": round(fb_el, 5),
            "dist": round(0.75 * diag, 4),
        }

    return {
        "full_front": {
            "target": [round(float(v), 4) for v in center],
            "az": 0.0,
            "el": 0.16,
            "dist": round(1.52 * diag, 4),
        },
        "full_top": {
            "target": [round(float(v), 4) for v in center],
            "az": 0.25,
            "el": 1.18,
            "dist": round(1.55 * diag, 4),
        },
        "closeup_left": _pose_from_roi(
            "roi_left",
            [center[0] - 0.22 * extent[0], center[1] + 0.14 * height, center[2]],
            -0.55,
            0.22,
        ),
        "closeup_right": _pose_from_roi(
            "roi_right",
            [center[0] + 0.22 * extent[0], center[1] + 0.14 * height, center[2]],
            0.55,
            0.22,
        ),
        "radius": round(0.5 * diag, 4),
    }


HTML_VIEWER_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<meta name="color-scheme" content="dark" />
<title>Simple Japanese Tree — Stage 3 MT+DCA Textured &amp; Clay Viewer</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #0b0e14;
    --panel: rgba(15, 21, 32, 0.90);
    --border: rgba(148, 163, 184, 0.22);
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --good: #34d399;
    --warn: #f59e0b;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: radial-gradient(circle at 50% 42%, #1b2434 0%, #0b0e14 82%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    font-size: 12px;
    user-select: none;
  }
  #glCanvas {
    position: fixed; inset: 0; width: 100%; height: 100%; display: block;
    cursor: grab; touch-action: none;
  }
  #glCanvas:active { cursor: grabbing; }
  .top-bar {
    position: fixed; top: 10px; left: 50%; transform: translateX(-50%);
    z-index: 30;
    display: flex; align-items: center; gap: 5px;
    flex-wrap: nowrap; white-space: nowrap;
    max-width: calc(100vw - 20px); overflow-x: auto; scrollbar-width: none;
    background: var(--panel); backdrop-filter: blur(12px);
    border: 1px solid var(--border); border-radius: 999px;
    padding: 5px 9px; box-shadow: 0 10px 28px rgba(0, 0, 0, 0.5);
  }
  .tbtn {
    border: 1px solid rgba(148, 163, 184, 0.20);
    background: rgba(255, 255, 255, 0.04);
    color: var(--muted); padding: 5px 10px; border-radius: 999px;
    font-size: 11px; font-weight: 650; cursor: pointer;
    white-space: nowrap; flex-shrink: 0; transition: all 0.14s ease;
  }
  .tbtn:hover { color: #fff; background: rgba(255, 255, 255, 0.10); }
  .tbtn.active {
    background: rgba(56, 189, 248, 0.24);
    border-color: var(--accent); color: #e0f2fe;
  }
  .fps-pill {
    margin-left: 4px; padding: 4px 9px; border-radius: 999px; flex-shrink: 0;
    background: rgba(15, 23, 42, 0.92); border: 1px solid rgba(148, 163, 184, 0.24);
    font-family: ui-monospace, Menlo, monospace; font-size: 11px; font-weight: 700;
    color: var(--good); white-space: nowrap;
  }
  .left-hud {
    position: fixed; top: 56px; left: 12px;
    width: 276px; max-width: 300px; max-height: calc(100vh - 70px);
    z-index: 25;
    display: flex; flex-direction: column; gap: 8px; overflow-y: auto;
  }
  .left-hud::-webkit-scrollbar { width: 4px; }
  .left-hud::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.28); border-radius: 4px; }
  .card {
    background: var(--panel); backdrop-filter: blur(12px);
    border: 1px solid var(--border); border-radius: 12px;
    padding: 9px 11px; box-shadow: 0 8px 22px rgba(0, 0, 0, 0.42);
  }
  .card-title {
    font-size: 10px; font-weight: 750; letter-spacing: 0.06em;
    text-transform: uppercase; color: var(--muted); margin-bottom: 6px;
    display: flex; justify-content: space-between; align-items: center;
    flex-wrap: nowrap; white-space: nowrap;
  }
  .mini-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; }
  .mini-box {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 7px; padding: 5px 7px;
  }
  .mini-box .mk { font-size: 9px; color: var(--muted); text-transform: uppercase; white-space: nowrap; }
  .mini-box .mv { font-size: 11px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .cam-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; }
  .cbtn {
    border: 1px solid rgba(148, 163, 184, 0.20);
    background: rgba(255, 255, 255, 0.05); color: var(--text);
    border-radius: 7px; padding: 5px 6px; font-size: 10.5px; font-weight: 600;
    cursor: pointer; text-align: center; white-space: nowrap;
  }
  .cbtn:hover { background: rgba(56, 189, 248, 0.18); border-color: var(--accent); }
  .hint { font-size: 10px; color: var(--muted); line-height: 1.4; }
</style>
</head>
<body>
<canvas id="glCanvas"></canvas>

<div class="top-bar" id="topBar">
  <button class="tbtn active" id="modeTextured" data-mode="0">Textured</button>
  <button class="tbtn" id="modeClay" data-mode="1">Clay MT+DCA</button>
  <button class="tbtn" id="modeCrease" data-mode="2">Crease z_e</button>
  <button class="tbtn" id="modeTsdf" data-mode="3">Old TSDF Clay</button>
  <button class="tbtn" id="btnWire">Wireframe</button>
  <span class="fps-pill" id="fpsPill">-- FPS</span>
</div>

<div class="left-hud" id="leftHud">
  <div class="card">
    <div class="card-title"><span>Stage 3 Mesh Audit</span><span id="badgeStatus" style="color:var(--good)">WebGL2</span></div>
    <div class="mini-grid" id="statsGrid"></div>
  </div>
  <div class="card">
    <div class="card-title"><span>Camera Presets</span><span style="font-size:9px">Drag / Wheel</span></div>
    <div class="cam-grid">
      <button class="cbtn" id="btnFullFront">Full Front</button>
      <button class="cbtn" id="btnFullTop">Full Top</button>
      <button class="cbtn" id="btnCloseLeft">Closeup Left</button>
      <button class="cbtn" id="btnCloseRight">Closeup Right</button>
    </div>
  </div>
  <div class="card">
    <div class="card-title"><span>Controls</span><span id="modeBadge" style="color:var(--accent)">Textured</span></div>
    <div class="hint">Left-drag: Orbit &bull; Right/Shift-drag: Pan &bull; Wheel: Zoom &bull; Keys 1-4: Mode &bull; W: Wireframe</div>
  </div>
</div>

<script id="meshDataJson" type="application/json">__VIEWER_PAYLOAD_JSON__</script>
<script>
"use strict";
(() => {
  const PAYLOAD = JSON.parse(document.getElementById("meshDataJson").textContent);
  const canvas = document.getElementById("glCanvas");
  const gl = canvas.getContext("webgl2", { antialias: true, alpha: false, preserveDrawingBuffer: true });
  if (!gl) {
    document.body.innerHTML = "<h2 style='padding:24px;color:#f87171'>WebGL 2.0 is not supported.</h2>";
    return;
  }

  function b64ToBytes(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  const badgeEl = document.getElementById("badgeStatus");
  if (PAYLOAD.meta.sloydValid) {
    badgeEl.textContent = "Sloyd OK";
    badgeEl.style.color = "var(--good)";
  } else {
    badgeEl.textContent = PAYLOAD.meta.baked ? "Check GLB" : "Clay Only";
    badgeEl.style.color = "var(--warn)";
  }

  const statsGrid = document.getElementById("statsGrid");
  const statPairs = [
    ["MT+DCA Tris", PAYLOAD.meta.mainTris.toLocaleString()],
    ["TSDF Tris", PAYLOAD.meta.tsdfTris.toLocaleString()],
    ["Whole PSNR", PAYLOAD.meta.wholePsnr > 0 ? PAYLOAD.meta.wholePsnr.toFixed(2) + " dB" : "N/A"],
    ["Holdout PSNR", PAYLOAD.meta.holdoutPsnr > 0 ? PAYLOAD.meta.holdoutPsnr.toFixed(2) + " dB" : "N/A"],
    ["Holdout IoU", PAYLOAD.meta.holdoutIou > 0 ? PAYLOAD.meta.holdoutIou.toFixed(4) : "N/A"],
    ["GLB Size", PAYLOAD.meta.glbMb > 0 ? PAYLOAD.meta.glbMb.toFixed(2) + " MB" : "Skipped"]
  ];
  statsGrid.innerHTML = statPairs.map(([k, v]) =>
    `<div class="mini-box"><div class="mk">${k}</div><div class="mv">${v}</div></div>`
  ).join("");

  const VS = `#version 300 es
  precision highp float;
  precision highp int;

  layout(location = 0) in vec3 aPos;
  layout(location = 1) in vec3 aNrm;
  layout(location = 2) in vec2 aUv;
  layout(location = 3) in float aCrease;

  uniform mat4 uViewProj;
  uniform vec3 uBoxMin;
  uniform vec3 uBoxScale;

  out vec3 vWorldPos;
  out vec3 vNormal;
  out vec2 vUv;
  out float vCrease;
  out vec3 vBary;

  void main() {
    vec3 worldPos = uBoxMin + (aPos + 32768.0) * uBoxScale;
    vWorldPos = worldPos;
    vNormal = normalize(aNrm);
    vUv = aUv * (1.0 / 65535.0);
    vCrease = aCrease;

    int corner = gl_VertexID - 3 * (gl_VertexID / 3);
    vBary = (corner == 0) ? vec3(1.0, 0.0, 0.0) : ((corner == 1) ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0));
    gl_Position = uViewProj * vec4(worldPos, 1.0);
  }`;

  const FS = `#version 300 es
  precision highp float;
  precision highp int;

  in vec3 vWorldPos;
  in vec3 vNormal;
  in vec2 vUv;
  in float vCrease;
  in vec3 vBary;

  uniform sampler2D uTex;
  uniform int uHasTex;
  uniform int uShadeMode;
  uniform int uShowWire;
  uniform vec3 uCamPos;
  uniform mat4 uViewMat;

  out vec4 outColor;

  vec3 srgbToLinear(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
  }
  vec3 linearToSrgb(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(1.0 / 2.2));
  }

  void main() {
    vec3 n = normalize(vNormal);
    if (!gl_FrontFacing) n = -n;
    vec3 V = normalize(uCamPos - vWorldPos);
    vec3 col;

    if (uShadeMode == 0 && uHasTex == 1) {
      vec3 texLin = srgbToLinear(texture(uTex, vUv).rgb);
      vec3 L1 = normalize(vec3(0.55, 0.78, 0.62));
      vec3 L2 = normalize(vec3(-0.72, 0.35, -0.58));
      vec3 L3 = normalize(vec3(0.08, 0.92, -0.35));
      float d1 = max(dot(n, L1), 0.0);
      float d2 = max(dot(n, L2), 0.0);
      float d3 = max(dot(n, L3), 0.0);
      vec3 H1 = normalize(L1 + V);
      float spec = pow(max(dot(n, H1), 0.0), 22.0) * 0.04;
      float hemi = 0.5 + 0.5 * n.y;
      vec3 amb = mix(vec3(0.18, 0.19, 0.21), vec3(0.38, 0.40, 0.43), hemi);
      vec3 lit = texLin * (amb * 0.90 + vec3(1.04, 1.00, 0.95) * d1 * 0.70 + vec3(0.48, 0.56, 0.70) * d2 * 0.32 + vec3(0.82, 0.84, 0.90) * d3 * 0.20) + vec3(spec);
      col = linearToSrgb(lit / (lit + vec3(0.42)) * 1.32);
    } else if (uShadeMode == 2) {
      float cr = smoothstep(0.10, 0.75, vCrease);
      float key = 0.32 + 0.68 * max(dot(n, normalize(vec3(0.45, 0.78, 0.55))), 0.0);
      vec3 smoothBase = vec3(0.17, 0.25, 0.41) * key;
      vec3 creaseHi = vec3(1.00, 0.42, 0.08);
      col = mix(smoothBase, creaseHi, cr);
    } else {
      vec3 nv = normalize((uViewMat * vec4(n, 0.0)).xyz);
      float fres = pow(1.0 - max(dot(n, V), 0.0), 2.5);
      float key = max(dot(nv, normalize(vec3(0.42, 0.68, 0.72))), 0.0);
      float fill = max(dot(nv, normalize(vec3(-0.65, -0.25, 0.55))), 0.0);
      float rim = max(dot(nv, normalize(vec3(0.0, 0.85, -0.45))), 0.0);
      vec3 baseTone = (uShadeMode == 3) ? vec3(0.56, 0.59, 0.63) : vec3(0.63, 0.60, 0.55);
      vec3 clay = vec3(0.22, 0.24, 0.27) + baseTone * key + vec3(0.16, 0.20, 0.26) * fill + vec3(0.26) * fres + vec3(0.14) * pow(key, 18.0);
      col = clamp(clay + vec3(0.12) * rim, 0.0, 1.0);
    }

    if (uShowWire == 1) {
      vec3 d = fwidth(vBary);
      vec3 a3 = smoothstep(vec3(0.0), d * 1.35, vBary);
      float edge = 1.0 - min(min(a3.x, a3.y), a3.z);
      col = mix(col, vec3(0.22, 0.85, 0.98), edge * 0.48);
    }
    outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
  }`;

  function compileShader(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(s) || "Shader compile error");
    }
    return s;
  }

  const prog = gl.createProgram();
  gl.attachShader(prog, compileShader(gl.VERTEX_SHADER, VS));
  gl.attachShader(prog, compileShader(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(prog) || "Program link error");
  }
  gl.useProgram(prog);

  function bindBuf(loc, data, size, type, normalized) {
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, size, type, normalized, 0, 0);
  }

  function buildMeshVao(meshObj) {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const posI16 = new Int16Array(b64ToBytes(meshObj.posI16B64).buffer);
    const nrmI8 = new Int8Array(b64ToBytes(meshObj.nrmI8B64).buffer);
    bindBuf(0, posI16, 3, gl.SHORT, false);
    bindBuf(1, nrmI8, 3, gl.BYTE, true);
    if (meshObj.uvU16B64) {
      const uvU16 = new Uint16Array(b64ToBytes(meshObj.uvU16B64).buffer);
      bindBuf(2, uvU16, 2, gl.UNSIGNED_SHORT, false);
    } else {
      gl.disableVertexAttribArray(2);
      gl.vertexAttrib2f(2, 0.0, 0.0);
    }
    if (meshObj.creaseU8B64) {
      const crU8 = new Uint8Array(b64ToBytes(meshObj.creaseU8B64).buffer);
      bindBuf(3, crU8, 1, gl.UNSIGNED_BYTE, true);
    } else {
      gl.disableVertexAttribArray(3);
      gl.vertexAttrib1f(3, 0.0);
    }
    gl.bindVertexArray(null);
    return { vao, nVerts: meshObj.nVerts };
  }

  const mainMesh = buildMeshVao(PAYLOAD.mainMesh);
  const tsdfMesh = PAYLOAD.tsdfMesh ? buildMeshVao(PAYLOAD.tsdfMesh) : mainMesh;

  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([180, 180, 180, 255]));
  let hasTex = 0;
  let texLoaded = false;
  if (PAYLOAD.atlasDataUri) {
    const img = new Image();
    img.onload = () => {
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, img);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.generateMipmap(gl.TEXTURE_2D);
      hasTex = 1;
      texLoaded = true;
    };
    img.onerror = () => {
      hasTex = 0;
      texLoaded = true;
    };
    img.src = PAYLOAD.atlasDataUri;
  } else {
    texLoaded = true;
  }

  const U = {
    viewProj: gl.getUniformLocation(prog, "uViewProj"),
    viewMat: gl.getUniformLocation(prog, "uViewMat"),
    boxMin: gl.getUniformLocation(prog, "uBoxMin"),
    boxScale: gl.getUniformLocation(prog, "uBoxScale"),
    tex: gl.getUniformLocation(prog, "uTex"),
    hasTex: gl.getUniformLocation(prog, "uHasTex"),
    shadeMode: gl.getUniformLocation(prog, "uShadeMode"),
    showWire: gl.getUniformLocation(prog, "uShowWire"),
    camPos: gl.getUniformLocation(prog, "uCamPos"),
  };

  const MODE_NAMES = ["textured", "clay_mt_dca", "crease", "old_tsdf"];
  const MODE_LABELS = ["Textured", "Clay MT+DCA", "Crease z_e", "Old TSDF Clay"];
  let shadeMode = PAYLOAD.atlasDataUri ? 0 : 1;
  let showWire = 0;

  const cams = PAYLOAD.cameras;
  const camState = {
    target: cams.full_front.target.slice(),
    az: cams.full_front.az,
    el: cams.full_front.el,
    dist: cams.full_front.dist,
  };

  function syncModeUi() {
    document.querySelectorAll(".tbtn[data-mode]").forEach((b) => {
      b.classList.toggle("active", parseInt(b.getAttribute("data-mode"), 10) === shadeMode);
    });
    document.getElementById("btnWire").classList.toggle("active", showWire === 1);
    document.getElementById("modeBadge").textContent = MODE_LABELS[shadeMode] || "Textured";
  }
  syncModeUi();

  function setViewMode(mode, wireOpt) {
    if (typeof mode === "number") {
      shadeMode = Math.max(0, Math.min(3, Math.floor(mode)));
    } else if (typeof mode === "string") {
      const m = mode.toLowerCase().trim();
      if (m === "0" || m === "textured" || m === "pbr") shadeMode = 0;
      else if (m === "1" || m === "clay_mt_dca" || m === "clay" || m === "mt_dca") shadeMode = 1;
      else if (m === "2" || m === "crease" || m === "crease_ze" || m === "z_e") shadeMode = 2;
      else if (m === "3" || m === "old_tsdf" || m === "tsdf" || m === "tsdf_clay") shadeMode = 3;
      else if (m === "wireframe_on") showWire = 1;
      else if (m === "wireframe_off") showWire = 0;
    }
    if (typeof wireOpt === "boolean") showWire = wireOpt ? 1 : 0;
    syncModeUi();
    drawOneFrame();
    return MODE_NAMES[shadeMode];
  }

  function setCamera(az, el, dist, targetOpt) {
    if (typeof az === "number" && Number.isFinite(az)) {
      camState.az = (Math.abs(az) > 6.3) ? (az * Math.PI / 180.0) : az;
    }
    if (typeof el === "number" && Number.isFinite(el)) {
      const elRad = (Math.abs(el) > 1.6) ? (el * Math.PI / 180.0) : el;
      camState.el = Math.max(-1.48, Math.min(1.48, elRad));
    }
    if (typeof dist === "number" && Number.isFinite(dist)) {
      camState.dist = Math.max(0.15, Math.min(40.0, dist));
    }
    if (Array.isArray(targetOpt) && targetOpt.length === 3) {
      camState.target = [Number(targetOpt[0]), Number(targetOpt[1]), Number(targetOpt[2])];
    }
    drawOneFrame();
  }

  function setCamPreset(key) {
    const p = cams[key] || cams.full_front;
    camState.target = p.target.slice();
    camState.az = p.az;
    camState.el = p.el;
    camState.dist = p.dist;
    drawOneFrame();
  }

  function mat4Mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
      }
    }
    return o;
  }
  function makePerspective(fovRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovRad * 0.5);
    const nf = 1.0 / (near - far);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
  }
  function makeLookAt(eye, ctr) {
    let fx = ctr[0] - eye[0], fy = ctr[1] - eye[1], fz = ctr[2] - eye[2];
    const fl = Math.hypot(fx, fy, fz) || 1.0; fx /= fl; fy /= fl; fz /= fl;
    let sx = -fz, sy = 0.0, sz = fx;
    const sl = Math.hypot(sx, sy, sz) || 1.0; sx /= sl; sy /= sl; sz /= sl;
    const ux = sy * fz - sz * fy, uy = sz * fx - sx * fz, uz = sx * fy - sy * fx;
    return new Float32Array([
      sx, ux, -fx, 0,
      sy, uy, -fy, 0,
      sz, uz, -fz, 0,
      -(sx * eye[0] + sy * eye[1] + sz * eye[2]),
      -(ux * eye[0] + uy * eye[1] + uz * eye[2]),
      fx * eye[0] + fy * eye[1] + fz * eye[2],
      1,
    ]);
  }

  document.querySelectorAll(".tbtn[data-mode]").forEach((btn) => {
    btn.onclick = () => setViewMode(parseInt(btn.getAttribute("data-mode"), 10));
  });
  document.getElementById("btnWire").onclick = () => {
    showWire = showWire ? 0 : 1;
    syncModeUi();
    drawOneFrame();
  };
  document.getElementById("btnFullFront").onclick = () => setCamPreset("full_front");
  document.getElementById("btnFullTop").onclick = () => setCamPreset("full_top");
  document.getElementById("btnCloseLeft").onclick = () => setCamPreset("closeup_left");
  document.getElementById("btnCloseRight").onclick = () => setCamPreset("closeup_right");

  window.addEventListener("keydown", (e) => {
    if (e.key === "1") setViewMode(0);
    else if (e.key === "2") setViewMode(1);
    else if (e.key === "3") setViewMode(2);
    else if (e.key === "4") setViewMode(3);
    else if (e.key === "w" || e.key === "W") { showWire = showWire ? 0 : 1; syncModeUi(); drawOneFrame(); }
  });

  let dragging = false, panMode = false, lx = 0, ly = 0;
  canvas.addEventListener("pointerdown", (e) => {
    dragging = true; panMode = (e.button === 2 || e.shiftKey); lx = e.clientX; ly = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - lx, dy = e.clientY - ly; lx = e.clientX; ly = e.clientY;
    if (panMode) {
      const s = camState.dist * 0.0014;
      camState.target[0] -= (Math.cos(camState.az) * dx) * s;
      camState.target[1] += dy * s;
      camState.target[2] += (Math.sin(camState.az) * dx) * s;
    } else {
      camState.az -= dx * 0.0065;
      camState.el = Math.max(-1.48, Math.min(1.48, camState.el + dy * 0.0065));
    }
  });
  canvas.addEventListener("pointerup", () => { dragging = false; });
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    camState.dist = Math.max(0.15, Math.min(40.0, camState.dist * (e.deltaY > 0 ? 1.1 : 0.91)));
  }, { passive: false });

  let frames = 0;
  let totalFrames = 0;
  let lastFpsT = performance.now();
  let liveFps = 0.0;
  let lastGlError = 0;
  const webglErrors = [];

  window.__viewerReady = false;
  window.__setViewMode = setViewMode;
  window.__setCamera = setCamera;
  window.__setCameraPreset = setCamPreset;
  window.__setHudVisible = (vis) => {
    const disp = vis ? "" : "none";
    document.getElementById("topBar").style.display = disp;
    document.getElementById("leftHud").style.display = disp;
    drawOneFrame();
  };
  window.__getStats = () => ({
    ready: window.__viewerReady,
    texLoaded: texLoaded,
    hasTexture: hasTex === 1,
    mode: shadeMode,
    modeName: MODE_NAMES[shadeMode],
    wireframe: showWire === 1,
    fps: Number(liveFps.toFixed(2)),
    framesRendered: totalFrames,
    glError: lastGlError,
    webglErrors: webglErrors.slice(),
    mainTris: PAYLOAD.meta.mainTris,
    tsdfTris: PAYLOAD.meta.tsdfTris,
    camera: {
      az: Number(camState.az.toFixed(5)),
      el: Number(camState.el.toFixed(5)),
      dist: Number(camState.dist.toFixed(4)),
      target: camState.target.slice(),
    },
    canvasSize: [canvas.width, canvas.height],
  });

  function drawOneFrame() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(window.innerWidth * dpr));
    const h = Math.max(1, Math.floor(window.innerHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w; canvas.height = h;
    }
    gl.viewport(0, 0, w, h);
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(0.055, 0.075, 0.11, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const cp = Math.cos(camState.el), sp = Math.sin(camState.el);
    const ca = Math.cos(camState.az), sa = Math.sin(camState.az);
    const eye = [
      camState.target[0] + camState.dist * cp * sa,
      camState.target[1] + camState.dist * sp,
      camState.target[2] + camState.dist * cp * ca,
    ];
    const V = makeLookAt(eye, camState.target);
    const P = makePerspective(42.0 * Math.PI / 180.0, w / h, 0.02, 80.0);
    const VP = mat4Mul(P, V);

    gl.useProgram(prog);
    const activeMesh = (shadeMode === 3) ? tsdfMesh : mainMesh;
    gl.bindVertexArray(activeMesh.vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.uniform1i(U.tex, 0);
    gl.uniform1i(U.hasTex, hasTex);
    gl.uniformMatrix4fv(U.viewProj, false, VP);
    gl.uniformMatrix4fv(U.viewMat, false, V);
    gl.uniform3fv(U.boxMin, PAYLOAD.boxMin);
    gl.uniform3fv(U.boxScale, PAYLOAD.boxScale);
    gl.uniform3fv(U.camPos, eye);
    gl.uniform1i(U.shadeMode, shadeMode);
    gl.uniform1i(U.showWire, showWire);

    gl.drawArrays(gl.TRIANGLES, 0, activeMesh.nVerts);
    gl.bindVertexArray(null);

    const err = gl.getError();
    lastGlError = err;
    if (err !== gl.NO_ERROR && webglErrors.length < 16) {
      webglErrors.push(err);
    }
    totalFrames++;
    if (texLoaded && totalFrames >= 1) {
      window.__viewerReady = true;
    }
  }

  function loop() {
    drawOneFrame();
    frames++;
    const now = performance.now();
    if (now - lastFpsT >= 400) {
      liveFps = (frames * 1000.0) / (now - lastFpsT);
      document.getElementById("fpsPill").textContent = liveFps.toFixed(1) + " FPS";
      frames = 0;
      lastFpsT = now;
    }
    requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);
})();
</script>
</body>
</html>
"""


def build_offline_viewer_html(
    out_html: Path,
    main_verts_yup: np.ndarray,
    main_normals_yup: np.ndarray,
    main_faces: np.ndarray,
    main_face_crease: np.ndarray,
    main_uvs: np.ndarray | None,
    tsdf_verts_yup: np.ndarray | None,
    tsdf_normals_yup: np.ndarray | None,
    tsdf_faces: np.ndarray | None,
    png_bytes: bytes | None,
    y_shift: float,
    train_poses: list[dict[str, Any]],
    holdout_poses: list[dict[str, Any]],
    meta_stats: dict[str, Any],
) -> dict[str, Any]:
    """Build self-contained offline WebGL 2.0 HTML viewer and check JS syntax via `node --check`."""
    t0 = time.perf_counter()

    # Unroll main mesh to 3*F non-indexed vertices for exact barycentric wireframe & crease
    mf_flat = main_faces.reshape(-1)
    pos_main_u = main_verts_yup[mf_flat]
    nrm_main_u = main_normals_yup[mf_flat]
    crease_u8 = np.clip(np.round(np.repeat(main_face_crease, 3) * 255.0), 0, 255).astype(np.uint8)
    uv_main_u = main_uvs[mf_flat] if main_uvs is not None else None

    all_pts = [pos_main_u]
    pos_tsdf_u = None
    nrm_tsdf_u = None
    if tsdf_verts_yup is not None and tsdf_faces is not None and len(tsdf_faces) > 0:
        tf_flat = tsdf_faces.reshape(-1)
        pos_tsdf_u = tsdf_verts_yup[tf_flat]
        if tsdf_normals_yup is not None and len(tsdf_normals_yup) == len(tsdf_verts_yup):
            nrm_tsdf_u = tsdf_normals_yup[tf_flat]
        else:
            tn = _compute_vertex_normals(tsdf_verts_yup, tsdf_faces)
            nrm_tsdf_u = tn[tf_flat]
        all_pts.append(pos_tsdf_u)

    stacked = np.vstack(all_pts)
    bmin = stacked.min(axis=0).astype(np.float64)
    bmax = stacked.max(axis=0).astype(np.float64)
    scale = np.maximum((bmax - bmin) / 65535.0, 1e-8)

    main_obj: dict[str, Any] = {
        "nVerts": int(len(pos_main_u)),
        "posI16B64": _b64(_quantize_pos_i16(pos_main_u, bmin, scale)),
        "nrmI8B64": _b64(_quantize_nrm_i8(nrm_main_u)),
        "creaseU8B64": _b64(crease_u8),
    }
    if uv_main_u is not None:
        main_obj["uvU16B64"] = _b64(_quantize_uv_u16(uv_main_u))

    tsdf_obj = None
    if pos_tsdf_u is not None and nrm_tsdf_u is not None:
        tsdf_obj = {
            "nVerts": int(len(pos_tsdf_u)),
            "posI16B64": _b64(_quantize_pos_i16(pos_tsdf_u, bmin, scale)),
            "nrmI8B64": _b64(_quantize_nrm_i8(nrm_tsdf_u)),
        }

    atlas_uri = (
        f"data:image/png;base64,{base64.b64encode(png_bytes).decode('ascii')}"
        if png_bytes
        else ""
    )

    payload = {
        "boxMin": [round(float(v), 7) for v in bmin],
        "boxScale": [round(float(v), 10) for v in scale],
        "mainMesh": main_obj,
        "tsdfMesh": tsdf_obj,
        "atlasDataUri": atlas_uri,
        "cameras": _compute_camera_presets_yup(main_verts_yup, y_shift, train_poses, holdout_poses),
        "meta": meta_stats,
    }

    html_txt = HTML_VIEWER_TEMPLATE.replace(
        "__VIEWER_PAYLOAD_JSON__",
        json.dumps(payload, separators=(",", ":")),
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html_txt, encoding="utf-8")

    # Verify JS syntax if Node.js is available
    node_check = None
    js_matches = re.findall(r"<script(?:\s[^>]*)?>([\s\S]*?)</script>", html_txt)
    js_body = js_matches[-1] if js_matches else ""
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(js_body)
        tmp_js = Path(tf.name)
    try:
        proc = subprocess.run(["node", "--check", str(tmp_js)], capture_output=True, text=True, check=False)
        node_check = proc.returncode == 0
        if not node_check:
            raise RuntimeError(f"node --check failed on viewer JS:\n{proc.stderr}")
    except FileNotFoundError:
        node_check = None
    finally:
        tmp_js.unlink(missing_ok=True)

    return {
        "viewer_html": str(out_html),
        "viewer_mb": round(out_html.stat().st_size / 1e6, 3),
        "node_check_passed": node_check,
        "build_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Feature (7): Playwright Headless Edge QA + Final Poster
# ---------------------------------------------------------------------------

def run_playwright_edge_qa(
    html_path: Path,
    *,
    strict_assert: bool = True,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """
    Launch headless Edge WebGL 2.0, assert 0 console/page errors & glError == 0,
    verify compact HUD (`<= 300px`, `flex-wrap: nowrap`), measure FPS, and capture
    screenshots of all 4 modes + closeups.
    """
    from playwright.sync_api import sync_playwright

    t0 = time.perf_counter()
    console_errors: list[str] = []
    page_errors: list[str] = []
    shots: dict[str, np.ndarray] = {}

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="msedge",
            headless=True,
            args=[
                "--enable-webgl",
                "--ignore-gpu-blocklist",
                "--allow-file-access-from-files",
            ],
        )
        try:
            ctx = browser.new_context(viewport={"width": 1280, "height": 800}, device_scale_factor=1)
            page = ctx.new_page()
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)

            page.goto(html_path.resolve().as_uri(), wait_until="load", timeout=60000)
            page.wait_for_function("() => window.__viewerReady === true", timeout=30000)
            time.sleep(1.0)

            hud_metrics = page.evaluate(
                """() => {
                    const hud = document.getElementById('leftHud');
                    const bar = document.getElementById('topBar');
                    const barCs = getComputedStyle(bar);
                    return {
                        hudWidthPx: hud ? Math.round(hud.getBoundingClientRect().width) : 0,
                        topBarFlexWrap: barCs.flexWrap,
                        topBarHeightPx: bar ? Math.round(bar.getBoundingClientRect().height) : 0,
                    };
                }"""
            )
            stats_initial = page.evaluate("() => window.__getStats()")

            # Capture one shot with HUD visible for UI verification
            png_hud = page.screenshot(type="png")
            shots["hud_textured"] = cv2.cvtColor(
                cv2.imdecode(np.frombuffer(png_hud, np.uint8), cv2.IMREAD_COLOR),
                cv2.COLOR_BGR2RGB,
            )

            # Exercise __setCamera(az, el, dist) API
            page.evaluate("() => window.__setCamera(0.35, 0.22, window.__getStats().camera.dist)")
            time.sleep(0.15)
            stats_cam = page.evaluate("() => window.__getStats()")

            # Hide HUD for unobstructed 4-mode & closeup captures
            page.evaluate("() => window.__setHudVisible(false)")
            time.sleep(0.15)

            capture_plan = [
                ("mode_textured", "textured", "full_front", False),
                ("mode_clay_mt_dca", "clay_mt_dca", "full_front", False),
                ("mode_crease", "crease", "full_front", False),
                ("mode_old_tsdf", "old_tsdf", "full_front", False),
                ("close_textured_left", "textured", "closeup_left", False),
                ("close_clay_left", "clay_mt_dca", "closeup_left", False),
                ("close_tsdf_left", "old_tsdf", "closeup_left", False),
                ("mode_clay_wire", "clay_mt_dca", "full_front", True),
            ]
            for key, mode_name, preset_name, wire in capture_plan:
                page.evaluate(
                    "([m, p, w]) => { window.__setCameraPreset(p); window.__setViewMode(m, w); }",
                    [mode_name, preset_name, wire],
                )
                time.sleep(0.22)
                png_b = page.screenshot(type="png")
                shots[key] = cv2.cvtColor(
                    cv2.imdecode(np.frombuffer(png_b, np.uint8), cv2.IMREAD_COLOR),
                    cv2.COLOR_BGR2RGB,
                )

            stats_final = page.evaluate("() => window.__getStats()")
        finally:
            browser.close()

    gl_err = int(stats_final.get("glError", 0))
    gl_errs = list(stats_final.get("webglErrors", []))
    fps = float(max(stats_initial.get("fps", 0.0), stats_final.get("fps", 0.0)))
    hud_ok = (hud_metrics["hudWidthPx"] <= 300) and (hud_metrics["topBarFlexWrap"] == "nowrap")
    qa_passed = (
        len(console_errors) == 0
        and len(page_errors) == 0
        and gl_err == 0
        and len(gl_errs) == 0
        and bool(stats_final.get("ready", False))
        and hud_ok
    )

    qa_report = {
        "qa_passed": qa_passed,
        "viewer_ready": bool(stats_final.get("ready", False)),
        "fps_measured": round(fps, 2),
        "gl_error": gl_err,
        "webgl_errors": gl_errs,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "hud_check": {**hud_metrics, "hud_constraints_passed": hud_ok},
        "camera_api_verified": abs(float(stats_cam["camera"]["az"]) - 0.35) < 1e-3,
        "modes_captured": ["textured", "clay_mt_dca", "crease", "old_tsdf"],
        "stats_final": stats_final,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }

    if strict_assert and not qa_passed:
        raise RuntimeError(
            f"Playwright Edge WebGL QA failed: console={console_errors}, "
            f"page={page_errors}, glError={gl_err}, glErrs={gl_errs}, hud={hud_metrics}"
        )
    return qa_report, shots


def build_final_poster(
    out_png: Path,
    qa_shots: dict[str, np.ndarray],
    audit_samples: dict[str, dict[str, Any]],
    bake_summary: dict[str, Any],
    qa_report: dict[str, Any],
) -> Path:
    """Assemble 2x4 publication-grade poster showing all 4 WebGL modes, closeups & metrics."""
    fig = Figure(figsize=(20.0, 10.6), dpi=160, facecolor=DARK_BG)
    canvas = FigureCanvasAgg(fig)
    gs = fig.add_gridspec(
        2, 4, wspace=0.14, hspace=0.26, left=0.025, right=0.975, top=0.89, bottom=0.04
    )

    row1 = [
        ("mode_textured", "1. Textured GLB (2K Atlas)"),
        ("mode_clay_mt_dca", "2. Clay MT+DCA Mesh"),
        ("mode_crease", "3. Crease Map z_e"),
        ("mode_old_tsdf", "4. Old TSDF Baseline Clay"),
    ]
    for ci, (k, title) in enumerate(row1):
        ax = fig.add_subplot(gs[0, ci], facecolor=PANEL_BG)
        img = qa_shots.get(k)
        if img is not None:
            ax.imshow(img)
        ax.set_title(title, color="#e2e8f0", fontsize=11, fontweight="bold", pad=6)
        ax.axis("off")

    # Row 2: Holdout GT vs Textured Render (if baked), Closeup Clay vs TSDF, and Metrics Card
    holdout_keys = [k for k in audit_samples.keys() if k != "whole_sample"]
    if holdout_keys:
        ho = audit_samples[holdout_keys[0]]
        hm = ho["meta"]
        ax0 = fig.add_subplot(gs[1, 0], facecolor=PANEL_BG)
        ax0.imshow(ho["gt_u8"])
        ax0.set_title(f"Holdout GT: {hm['view_name']}", color="#cbd5e1", fontsize=10, fontweight="bold", pad=6)
        ax0.axis("off")

        ax1 = fig.add_subplot(gs[1, 1], facecolor=PANEL_BG)
        ax1.imshow(ho["pred_u8"])
        ax1.set_title(
            f"Textured Render | PSNR {hm['psnr_db']:.2f} dB | IoU {hm['silhouette_iou']:.3f}",
            color="#34d399",
            fontsize=10,
            fontweight="bold",
            pad=6,
        )
        ax1.axis("off")
    else:
        for ci, (k, title) in enumerate(
            [
                ("close_clay_left", "Closeup Left: Clay MT+DCA"),
                ("close_tsdf_left", "Closeup Left: Old TSDF Clay"),
            ]
        ):
            ax = fig.add_subplot(gs[1, ci], facecolor=PANEL_BG)
            img = qa_shots.get(k)
            if img is not None:
                ax.imshow(img)
            ax.set_title(title, color="#e2e8f0", fontsize=10.5, fontweight="bold", pad=6)
            ax.axis("off")

    ax2 = fig.add_subplot(gs[1, 2], facecolor=PANEL_BG)
    img_c = qa_shots.get("close_textured_left") if bake_summary.get("baked") else qa_shots.get("mode_clay_wire")
    if img_c is not None:
        ax2.imshow(img_c)
    ax2.set_title(
        "Closeup Left: Textured WebGL2" if bake_summary.get("baked") else "Clay MT+DCA + Wireframe",
        color="#38bdf8",
        fontsize=10.5,
        fontweight="bold",
        pad=6,
    )
    ax2.axis("off")

    # Metrics summary panel
    ax3 = fig.add_subplot(gs[1, 3], facecolor=PANEL_BG)
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.axis("off")

    ph = bake_summary.get("photometric_audit") or {}
    w12 = ph.get("whole_12") or {}
    tc6 = ph.get("train_closeups_6") or {}
    ho2 = ph.get("holdout_closeups_2") or {}
    glb_v = bake_summary.get("glb_validation") or {}
    atlas_s = bake_summary.get("atlas_stats") or {}

    lines = [
        ("Stage 3.3 Summary", "#38bdf8", 11.5, True),
        (f"Clay Gate Passed: {bake_summary.get('clay_gate_passed')} (force={bake_summary.get('force_bake')})", "#e2e8f0", 9.2, False),
        (f"Baked & GLB: {bake_summary.get('baked')} | Sloyd Valid: {glb_v.get('valid', 'N/A')}", "#34d399" if glb_v.get("valid") else "#f59e0b", 9.2, True),
        (f"MT+DCA Tris: {bake_summary.get('main_triangles', 0):,} | TSDF Tris: {bake_summary.get('tsdf_triangles', 0):,}", "#cbd5e1", 9.0, False),
        (f"Atlas: {atlas_s.get('target_tex_size', '-')}px | Pad: {atlas_s.get('effective_padding_px', '-')}px", "#cbd5e1", 9.0, False),
        (f"Whole (12): PSNR {w12.get('mean_psnr_db', '-')} dB | SSIM {w12.get('mean_ssim', '-')}", "#e2e8f0", 9.0, False),
        (f"  Silhouette IoU: {w12.get('mean_silhouette_iou', '-')}", "#94a3b8", 8.8, False),
        (f"Train Close (6): PSNR {tc6.get('mean_psnr_db', '-')} dB | IoU {tc6.get('mean_silhouette_iou', '-')}", "#e2e8f0", 9.0, False),
        (f"Holdout Close (2): PSNR {ho2.get('mean_psnr_db', '-')} dB | IoU {ho2.get('mean_silhouette_iou', '-')}", "#34d399", 9.2, True),
        (f"GLB Size: {glb_v.get('file_mb', '-')} MB | NO COLOR_0: {glb_v.get('no_color_0', '-')}", "#cbd5e1", 9.0, False),
        (f"Edge WebGL2 QA: {'PASS' if qa_report.get('qa_passed') else 'FAIL'} | {qa_report.get('fps_measured', 0):.1f} FPS", "#34d399" if qa_report.get("qa_passed") else "#f87171", 9.4, True),
        (f"Console/Page/GL Errs: {len(qa_report.get('console_errors', []))}/{len(qa_report.get('page_errors', []))}/{qa_report.get('gl_error', 0)}", "#cbd5e1", 8.8, False),
    ]
    y_cur = 0.93
    for txt, col, sz, bold in lines:
        ax3.text(
            0.04,
            y_cur,
            txt,
            color=col,
            fontsize=sz,
            fontweight="bold" if bold else "normal",
            va="top",
            family="monospace",
        )
        y_cur -= 0.078

    fig.suptitle(
        f"Simple Japanese Tree — Stage 3.3 MT+DCA Textured GLB, Clay Comparison & WebGL 2.0 QA",
        color="#f8fafc",
        fontsize=14,
        fontweight="bold",
        y=0.955,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.print_png(str(out_png))
    return out_png


# ---------------------------------------------------------------------------
# Main Pipeline Orchestrator
# ---------------------------------------------------------------------------

def run_pipeline(
    *,
    clay_npz: Path,
    tsdf_npz: Path,
    splats_npz: Path,
    clay_audit_json: Path,
    train_meta: Path,
    holdout_meta: Path,
    out_dir: Path,
    tex_size: int = 2048,
    diff_steps: int = 60,
    bake_target_faces: int = 45000,
    device: str = "cuda",
    force_bake: bool = False,
    skip_qa: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # 1. Check clay_audit.json clay_gate_passed
    clay_gate_passed, clay_audit_data = check_clay_gate(clay_audit_json)
    should_bake = bool(clay_gate_passed or force_bake)
    print(
        f"[S3.4] clay_gate_passed={clay_gate_passed} | force_bake={force_bake} | should_bake={should_bake}",
        flush=True,
    )

    # Load clay MT+DCA mesh, optional TSDF baseline mesh, and cameras
    clay_mesh = load_mesh_npz(clay_npz, need_crease=True)
    orig_triangles = int(len(clay_mesh["faces"]))
    tsdf_mesh = load_mesh_npz(tsdf_npz, need_crease=False) if tsdf_npz.is_file() else None
    train_poses = load_cameras_meta(train_meta, only_holdout=False)
    holdout_poses = load_cameras_meta(holdout_meta, only_holdout=True)

    decimation_stats: dict[str, Any] | None = None
    atlas_stats: dict[str, Any] | None = None
    crease_split_stats: dict[str, Any] | None = None
    bake_stats: dict[str, Any] | None = None
    photometric_audit: dict[str, Any] | None = None
    audit_samples: dict[str, dict[str, Any]] = {}
    glb_export_info: dict[str, Any] | None = None
    glb_val: dict[str, Any] | None = None
    png_bytes: bytes | None = None

    glb_path = out_dir / "simple_japanese_tree_stage3_textured.glb"
    viewer_html_path = out_dir / "simple_japanese_tree_stage3_viewer.html"
    bake_summary_path = out_dir / "s3_04_texture_bake_summary.json"
    qa_report_path = out_dir / "s3_04_qa_report.json"
    final_poster_path = out_dir / "s3_04_final_poster.png"

    if should_bake:
        # 2a. Watertight-guaranteed pre-UV decimation ladder (pyfqmr 0/0 ladder + fallback)
        bake_verts = clay_mesh["verts"]
        bake_normals = clay_mesh["normals"]
        bake_faces = clay_mesh["faces"]
        face_crease = clay_mesh["face_crease"]
        dca_face_normals = clay_mesh["dca_face_normals"]
        if bake_target_faces > 0 and len(bake_faces) > int(bake_target_faces):
            print(
                f"[S3.4] Decimating pre-UV mesh {len(bake_faces):,} -> ~{int(bake_target_faces):,} faces (0/0 watertight ladder)...",
                flush=True,
            )
            bake_verts, bake_normals, bake_faces, face_crease, dca_face_normals, decimation_stats = (
                decimate_mesh_for_bake(
                    verts=bake_verts,
                    normals=bake_normals,
                    faces=bake_faces,
                    face_crease=face_crease,
                    dca_face_normals=dca_face_normals,
                    target_faces=int(bake_target_faces),
                    aggressiveness=3.0,
                    preserve_border=True,
                )
            )
            print(
                f"[S3.4] Decimated: {decimation_stats['orig_triangles']:,} -> "
                f"{decimation_stats['bake_triangles']:,} tris "
                f"(aggr={decimation_stats['chosen_aggressiveness']}, "
                f"open={decimation_stats['open_edges']}, nm={decimation_stats['non_manifold_edges']}, "
                f"watertight={decimation_stats['is_watertight']}, "
                f"fallback={decimation_stats.get('fallback_to_watertight_input', False)}, "
                f"{decimation_stats['elapsed_s']}s)",
                flush=True,
            )
        else:
            topo_no_dec = _compute_topology_stats(bake_verts, bake_faces)
            decimation_stats = {
                "applied": False,
                "fallback_to_watertight_input": False,
                "target_faces": int(bake_target_faces),
                "chosen_aggressiveness": 3.0,
                "orig_vertices": int(len(bake_verts)),
                "orig_triangles": int(len(bake_faces)),
                "bake_vertices": int(len(bake_verts)),
                "bake_triangles": int(len(bake_faces)),
                "open_edges": topo_no_dec["open_edges"],
                "non_manifold_edges": topo_no_dec["non_manifold_edges"],
                "euler_characteristic": topo_no_dec["euler_characteristic"],
                "n_components": topo_no_dec["n_components"],
                "is_watertight": topo_no_dec["is_watertight"],
            }

        # 2b. xatlas 2048x2048 UV unwrap
        print(f"[S3.4] Running xatlas {tex_size}x{tex_size} UV unwrap...", flush=True)
        uv_verts, uv_normals, uv_coords, uv_faces, atlas_stats = unwrap_xatlas_uv(
            verts=bake_verts,
            normals=bake_normals,
            faces=bake_faces,
            tex_size=tex_size,
            min_pad_px=4,
        )

        # 2c. Hard-edge normal splitting along true creases (uses Paper 3 DCA face normals when present)
        uv_verts, uv_normals, uv_faces, uv_coords_split, crease_split_stats = compute_crease_split_normals(
            verts=uv_verts,
            faces=uv_faces,
            face_crease=face_crease,
            crease_angle_deg=None,
            crease_z_thresh=0.50,
            uv_coords=uv_coords,
            dca_face_normals=dca_face_normals,
        )
        assert uv_coords_split is not None
        uv_coords = uv_coords_split
        print(
            f"[S3.4] Crease-split normals (dca={crease_split_stats['used_dca_face_normals']}, "
            f"angle={crease_split_stats['crease_angle_deg']}deg): verts {crease_split_stats['verts_before']:,} -> "
            f"{crease_split_stats['verts_after']:,} (+{crease_split_stats['split_vertices_added']:,}), "
            f"neg_dot {crease_split_stats['neg_face_normal_dot_before']} -> "
            f"{crease_split_stats['neg_face_normal_dot_after']} "
            f"(min_dot={crease_split_stats['min_face_normal_dot_after']})",
            flush=True,
        )

        # 3. Anti-bleed GPU Multi-View Texture Bake + Mesh-Surface Harmonic Diffusion + 60-step CUDA refine
        _ = splats_npz  # Intentionally unused: crevice fill uses strictly mesh-surface seen diffusion
        print(
            f"[S3.4] Baking {len(train_poses)} train views + mesh-surface harmonic diffusion crevice fill + "
            f"{diff_steps}-step diff refine on {dev}...",
            flush=True,
        )
        tex_u8_rgb, bake_stats = bake_and_refine_texture_gpu(
            uv_verts=uv_verts,
            uv_normals=uv_normals,
            uv_coords=uv_coords,
            uv_faces=uv_faces,
            train_poses=train_poses,
            device=dev,
            tex_size=tex_size,
            diff_steps=diff_steps,
            cos_min=0.15,
            alpha_min=0.65,
            gutter_px=8,
        )

        # 4. Photometric Audit (12 whole + 6 train closeups + 2 holdout closeups)
        print(
            f"[S3.4] Running Photometric Audit ({len(train_poses)} train + {len(holdout_poses)} holdout)...",
            flush=True,
        )
        photometric_audit, audit_samples = run_photometric_audit(
            uv_verts_zup=uv_verts,
            uv_coords=uv_coords,
            uv_faces=uv_faces,
            tex_u8_rgb=tex_u8_rgb,
            train_poses=train_poses,
            holdout_poses=holdout_poses,
            device=dev,
            bg_val=0.0,
        )

        # Encode embedded 2048x2048 PNG
        bgr = cv2.cvtColor(tex_u8_rgb, cv2.COLOR_RGB2BGR)
        ok, png_buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise RuntimeError("Failed to encode 2048x2048 texture PNG")
        png_bytes = png_buf.tobytes()

        # 5. Z-up -> Y-up (y_min = 0) + preserve outward winding (det(R_ZUP_TO_YUP) = +1) + Sloyd-valid GLB
        main_verts_yup = (uv_verts @ R_ZUP_TO_YUP.T).astype(np.float32)
        main_normals_yup = _safe_unit_normals_np(uv_normals @ R_ZUP_TO_YUP.T, fallback=(0.0, 1.0, 0.0))
        y_shift = -float(main_verts_yup[:, 1].min())
        main_verts_yup[:, 1] = (main_verts_yup[:, 1].astype(np.float64) + y_shift).astype(np.float32)
        main_faces = uv_faces.astype(np.int32, copy=True)
        n_flip_yup = 0
        min_dot_yup, n_neg_yup, mean_dot_yup = _check_face_normal_dots(
            main_verts_yup, main_normals_yup, main_faces
        )
        if mean_dot_yup <= 0.0 or n_neg_yup > max(1, len(main_faces) // 2):
            raise RuntimeError(
                f"Outward winding failed after Z->Y conversion: min_dot={min_dot_yup}, "
                f"mean_dot={mean_dot_yup}, neg_faces={n_neg_yup}/{len(main_faces)}"
            )
        main_uvs = uv_coords

        print(f"[S3.4] Exporting Sloyd-valid GLB -> {glb_path.name}...", flush=True)
        glb_export_info = export_sloyd_glb(
            out_glb=glb_path,
            verts_yup=main_verts_yup,
            normals_yup=main_normals_yup,
            uvs=main_uvs,
            faces=main_faces,
            png_bytes=png_bytes,
            metallic=0.0,
            roughness=0.85,
        )
        glb_val = validate_glb_structural_and_sloyd(
            glb_path,
            expected_tex_size=tex_size,
            strict=True,
        )
        print(
            f"[S3.4] GLB validated: valid={glb_val['valid']}, {glb_val['file_mb']} MB, "
            f"no_color_0={glb_val['no_color_0']}, watertight={glb_val['topology'].get('is_watertight')}",
            flush=True,
        )
    else:
        # Clay-only viewer path when gate failed and --force-bake is not set
        v_z = clay_mesh["verts"]
        n_z = clay_mesh["normals"]
        main_verts_yup = (v_z @ R_ZUP_TO_YUP.T).astype(np.float32)
        main_normals_yup = _safe_unit_normals_np(n_z @ R_ZUP_TO_YUP.T, fallback=(0.0, 1.0, 0.0))
        y_shift = -float(main_verts_yup[:, 1].min())
        main_verts_yup[:, 1] = (main_verts_yup[:, 1].astype(np.float64) + y_shift).astype(np.float32)
        main_faces = clay_mesh["faces"].astype(np.int32, copy=True)
        n_flip_yup = 0
        min_dot_yup, _, _ = _check_face_normal_dots(main_verts_yup, main_normals_yup, main_faces)
        face_crease = clay_mesh["face_crease"]
        main_uvs = None

    # Transform Old TSDF baseline mesh using identical R_ZUP_TO_YUP and y_shift
    tsdf_verts_yup = None
    tsdf_normals_yup = None
    tsdf_faces = None
    if tsdf_mesh is not None:
        tsdf_verts_yup = (tsdf_mesh["verts"] @ R_ZUP_TO_YUP.T).astype(np.float32)
        tsdf_verts_yup[:, 1] = (tsdf_verts_yup[:, 1].astype(np.float64) + y_shift).astype(np.float32)
        tsdf_normals_yup = _safe_unit_normals_np(
            tsdf_mesh["normals"] @ R_ZUP_TO_YUP.T, fallback=(0.0, 1.0, 0.0)
        )
        tsdf_faces, _, _ = _enforce_face_winding(tsdf_verts_yup, tsdf_normals_yup, tsdf_mesh["faces"])

    # 6. Always build offline WebGL 2.0 interactive HTML viewer
    meta_stats = {
        "baked": should_bake,
        "sloydValid": bool(glb_val["valid"]) if glb_val else False,
        "mainTris": int(len(main_faces)),
        "tsdfTris": int(len(tsdf_faces)) if tsdf_faces is not None else 0,
        "wholePsnr": float((photometric_audit or {}).get("whole_12", {}).get("mean_psnr_db", 0.0)),
        "holdoutPsnr": float((photometric_audit or {}).get("holdout_closeups_2", {}).get("mean_psnr_db", 0.0)),
        "holdoutIou": float((photometric_audit or {}).get("holdout_closeups_2", {}).get("mean_silhouette_iou", 0.0)),
        "glbMb": float(glb_export_info["file_mb"]) if glb_export_info else 0.0,
    }
    print(f"[S3.4] Building offline WebGL 2.0 viewer -> {viewer_html_path.name}...", flush=True)
    viewer_info = build_offline_viewer_html(
        out_html=viewer_html_path,
        main_verts_yup=main_verts_yup,
        main_normals_yup=main_normals_yup,
        main_faces=main_faces,
        main_face_crease=face_crease,
        main_uvs=main_uvs,
        tsdf_verts_yup=tsdf_verts_yup,
        tsdf_normals_yup=tsdf_normals_yup,
        tsdf_faces=tsdf_faces,
        png_bytes=png_bytes,
        y_shift=y_shift,
        train_poses=train_poses,
        holdout_poses=holdout_poses,
        meta_stats=meta_stats,
    )

    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 2)
        if dev.type == "cuda"
        else 0.0
    )

    bake_summary = {
        "stage": "Stage 3.3 Multi-View Texture Bake + Sloyd GLB + WebGL2 Viewer",
        "device": str(dev),
        "peak_vram_mb": peak_vram_mb,
        "clay_gate_passed": clay_gate_passed,
        "force_bake": force_bake,
        "baked": should_bake,
        "skipped_reason": None if should_bake else "clay_gate_passed is False and --force-bake not set",
        "clay_audit_present": bool(clay_audit_data),
        "orig_triangles": orig_triangles,
        "bake_triangles": int(len(main_faces)),
        "main_triangles": int(len(main_faces)),
        "tsdf_triangles": int(len(tsdf_faces)) if tsdf_faces is not None else 0,
        "decimation_stats": decimation_stats,
        "transform": {
            "R_zup_to_yup": R_ZUP_TO_YUP.tolist(),
            "y_shift": round(float(y_shift), 6),
            "y_min_after": round(float(main_verts_yup[:, 1].min()), 6),
            "flipped_faces_yup": int(n_flip_yup),
            "min_face_normal_dot": round(float(min_dot_yup), 6),
        },
        "atlas_stats": atlas_stats,
        "crease_split_stats": crease_split_stats,
        "bake_stats": bake_stats,
        "photometric_audit": photometric_audit,
        "glb_export": glb_export_info,
        "glb_validation": glb_val,
        "viewer": viewer_info,
        "outputs": {
            "glb": str(glb_path) if should_bake else None,
            "viewer_html": str(viewer_html_path),
            "bake_summary_json": str(bake_summary_path),
            "qa_report_json": str(qa_report_path),
            "final_poster_png": str(final_poster_path),
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    _write_json(bake_summary_path, bake_summary)

    # 7. Playwright Headless Edge QA + Final Poster
    qa_shots: dict[str, np.ndarray] = {}
    if not skip_qa:
        print("[S3.4] Running Playwright Headless Edge WebGL 2.0 QA...", flush=True)
        qa_report, qa_shots = run_playwright_edge_qa(viewer_html_path, strict_assert=True)
        print(
            f"[S3.4] Edge QA PASS={qa_report['qa_passed']} | FPS={qa_report['fps_measured']} | "
            f"glError={qa_report['gl_error']} | HUD={qa_report['hud_check']}",
            flush=True,
        )
    else:
        qa_report = {
            "qa_passed": None,
            "skipped": True,
            "console_errors": [],
            "page_errors": [],
            "gl_error": 0,
            "fps_measured": 0.0,
        }
    _write_json(qa_report_path, qa_report)

    print(f"[S3.4] Assembling final poster -> {final_poster_path.name}...", flush=True)
    build_final_poster(
        out_png=final_poster_path,
        qa_shots=qa_shots,
        audit_samples=audit_samples,
        bake_summary=bake_summary,
        qa_report=qa_report,
    )

    bake_summary["total_elapsed_s"] = round(time.perf_counter() - t0, 3)
    bake_summary["qa_passed"] = qa_report.get("qa_passed")
    _write_json(bake_summary_path, bake_summary)
    return {"bake_summary": bake_summary, "qa_report": qa_report}


# ---------------------------------------------------------------------------
# Synthetic Self-Test (Isolated Temporary Directory, Zero Workspace Artifacts)
# ---------------------------------------------------------------------------

def _make_uv_sphere(radius: float = 0.8, lat: int = 16, lon: int = 24) -> tuple[np.ndarray, np.ndarray]:
    verts = [[0.0, 0.0, radius]]
    for i in range(1, lat):
        phi = math.pi * i / lat
        for j in range(lon):
            th = 2.0 * math.pi * j / lon
            verts.append([radius * math.sin(phi) * math.cos(th), radius * math.sin(phi) * math.sin(th), radius * math.cos(phi)])
    verts.append([0.0, 0.0, -radius])
    v = np.asarray(verts, dtype=np.float32)
    faces = []
    for j in range(lon):
        jn = (j + 1) % lon
        faces.append([0, 1 + j, 1 + jn])
    for i in range(lat - 2):
        r0 = 1 + i * lon
        r1 = 1 + (i + 1) * lon
        for j in range(lon):
            jn = (j + 1) % lon
            faces.append([r0 + j, r1 + j, r1 + jn])
            faces.append([r0 + j, r1 + jn, r0 + jn])
    bot = len(v) - 1
    rl = 1 + (lat - 2) * lon
    for j in range(lon):
        jn = (j + 1) % lon
        faces.append([bot, rl + jn, rl + j])
    return v, np.asarray(faces, dtype=np.int32)


def _run_self_test(device: str = "cuda", run_edge_qa: bool = True) -> dict[str, Any]:
    """Synthetic end-to-end verification in a temporary directory."""
    t0 = time.perf_counter()
    v, f = _make_uv_sphere(radius=0.8, lat=14, lon=20)
    v[:, 2] += 1.0
    n = _compute_vertex_normals(v, f)
    fc = np.linspace(0.0, 1.0, len(f), dtype=np.float32)

    # Unit-check topology stats, consistent BFS outward orientation, and topology-safe decimation
    v_hi, f_hi = _make_uv_sphere(radius=0.8, lat=32, lon=40)
    v_hi[:, 2] += 1.0
    f_scrambled = f_hi.copy()
    f_scrambled[::2, 1], f_scrambled[::2, 2] = f_scrambled[::2, 2].copy(), f_scrambled[::2, 1].copy()
    f_fixed, n_fixed, orient_st = _orient_mesh_consistently_and_outward(v_hi, f_scrambled, v_hi, f_hi)
    topo_fixed = _compute_topology_stats(v_hi, f_fixed)
    assert topo_fixed["is_watertight"] is True and topo_fixed["n_components"] == 1
    assert orient_st["min_face_normal_dot"] > 0.0
    _, _, f_dec_st, _, _, dec_st = decimate_mesh_for_bake(
        v_hi, n_fixed, f_fixed, np.zeros(len(f_fixed), dtype=np.float32),
        target_faces=800, aggressiveness=4.0,
    )
    assert dec_st["applied"] is True and dec_st["is_watertight"] is True
    assert dec_st["open_edges"] == 0 and dec_st["non_manifold_edges"] == 0 and len(f_dec_st) > 0

    # Unit-check hard-edge crease normal splitting on a sharp 90-deg cube (0 negative-dot + watertight)
    cube_v = np.array(
        [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        ],
        dtype=np.float32,
    )
    cube_f = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    cube_v_sp, cube_n_sp, cube_f_sp, _, cube_cs = compute_crease_split_normals(
        cube_v, cube_f, np.zeros(len(cube_f), dtype=np.float32), crease_angle_deg=30.0
    )
    assert cube_cs["neg_face_normal_dot_after"] == 0 and cube_cs["min_face_normal_dot_after"] > 0.99
    assert cube_cs["verts_after"] == 24
    cube_topo = _mesh_topology_audit(cube_v_sp, cube_f_sp)
    assert cube_topo["is_watertight"] is True and cube_topo["boundary_edges"] == 0 and cube_topo["non_manifold_edges"] == 0

    # Unit-check DCA face normals prevent crinkle splits on slightly perturbed flat quads while keeping 90-deg creases sharp
    cube_dca_fn = np.array(
        [
            [0, 0, -1], [0, 0, -1], [0, 0, 1], [0, 0, 1],
            [0, -1, 0], [0, -1, 0], [0, 1, 0], [0, 1, 0],
            [1, 0, 0], [1, 0, 0], [-1, 0, 0], [-1, 0, 0],
        ],
        dtype=np.float32,
    )
    _, _, _, _, cube_dca_cs = compute_crease_split_normals(
        cube_v, cube_f, np.zeros(len(cube_f), dtype=np.float32), dca_face_normals=cube_dca_fn
    )
    assert cube_dca_cs["used_dca_face_normals"] is True
    assert cube_dca_cs["crease_angle_deg"] == 35.0
    assert cube_dca_cs["neg_face_normal_dot_after"] == 0 and cube_dca_cs["min_face_normal_dot_after"] > 0.99
    assert cube_dca_cs["verts_after"] == 24

    v_tsdf, f_tsdf = _make_uv_sphere(radius=0.82, lat=10, lon=14)
    v_tsdf[:, 2] += 1.0
    n_tsdf = _compute_vertex_normals(v_tsdf, f_tsdf)
    f_tsdf, _, _ = _enforce_face_winding(v_tsdf, n_tsdf, f_tsdf)

    with tempfile.TemporaryDirectory(prefix="s3_04_selftest_") as td:
        tmp = Path(td)
        clay_npz = tmp / "s3_03_clay_dca_mesh.npz"
        tsdf_npz = tmp / "s3_02_tsdf_baseline_mesh.npz"
        splats_npz = tmp / "s3_01_come_splats.npz"
        audit_json = tmp / "s3_03_clay_audit.json"

        np.savez_compressed(clay_npz, verts=v, normals=n, faces=f, face_crease=fc)
        np.savez_compressed(tsdf_npz, verts=v_tsdf, normals=n_tsdf, faces=f_tsdf)
        splat_rgb = np.clip(0.5 + 0.4 * n, 0.0, 1.0).astype(np.float32)
        np.savez_compressed(splats_npz, means=v, rgb_sh0=splat_rgb)
        _write_json(audit_json, {"clay_gate_passed": True})

        # Create 6 synthetic train views + 2 holdout views
        img_dir = tmp / "images"
        img_dir.mkdir(parents=True)
        target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        def _make_frame(vi: int, az_deg: float, el_deg: float, res: int, is_ho: bool, roi: str | None) -> dict[str, Any]:
            az, el = math.radians(az_deg), math.radians(el_deg)
            dist = 3.0 if roi is None else 2.2
            eye = target + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            fwd = (target - eye); fwd /= np.linalg.norm(fwd)
            right = np.cross(fwd, up); right /= np.linalg.norm(right)
            down = np.cross(fwd, right)
            R = np.stack([right, down, fwd], axis=0)
            tvec = -R @ eye
            fx = fy = float(res) * (1.2 if roi is None else 1.75)
            cx = cy = 0.5 * float(res)

            # Simple ray-sphere analytic RGBA GT for crisp synthetic test
            ys, xs = np.mgrid[0:res, 0:res]
            dx = (xs + 0.5 - cx) / fx
            dy = (ys + 0.5 - cy) / fy
            d_cam = np.stack([dx, dy, np.ones_like(dx)], axis=-1)
            d_cam /= np.linalg.norm(d_cam, axis=-1, keepdims=True)
            d_w = d_cam @ R  # R^T @ d_cam
            oc = eye - target
            b = np.sum(d_w * oc[None, None, :], axis=-1)
            c = float(np.dot(oc, oc) - 0.8 * 0.8)
            disc = b * b - c
            hit = disc > 0.0
            rgba = np.zeros((res, res, 4), dtype=np.uint8)
            if np.any(hit):
                t_hit = -b[hit] - np.sqrt(disc[hit])
                pts = eye[None, :] + t_hit[:, None] * d_w[hit]
                nrm_s = (pts - target[None, :]) / 0.8
                col = np.clip(0.5 + 0.4 * nrm_s, 0.0, 1.0)
                rgba[hit, :3] = np.clip(np.rint(col * 255.0), 0, 255).astype(np.uint8)
                rgba[hit, 3] = 255
            fname = f"images/syn_{vi:02d}.png"
            cv2.imwrite(str(tmp / fname), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
            return {
                "file_path": fname,
                "view_index": vi,
                "width": res,
                "height": res,
                "fl_x": fx,
                "fl_y": fy,
                "cx": cx,
                "cy": cy,
                "eye": eye.tolist(),
                "target": target.tolist(),
                "w2c_colmap_R": R.tolist(),
                "w2c_colmap_t": tvec.tolist(),
                "is_holdout": is_ho,
                "roi": roi,
            }

        train_frames = [
            _make_frame(0, 0, 15, 256, False, None),
            _make_frame(1, 90, 15, 256, False, None),
            _make_frame(2, 180, 15, 256, False, None),
            _make_frame(3, 270, 15, 256, False, None),
            _make_frame(4, 45, 25, 384, False, "roi_left"),
            _make_frame(5, 225, 25, 384, False, "roi_right"),
        ]
        ho_frames = [
            _make_frame(6, 135, 20, 384, True, "roi_left"),
            _make_frame(7, 315, 20, 384, True, "roi_right"),
        ]
        train_meta = tmp / "train_cameras_meta.json"
        holdout_meta = tmp / "holdout_cameras_meta.json"
        _write_json(train_meta, {"frames": train_frames})
        _write_json(holdout_meta, {"frames": ho_frames})

        out_dir = tmp / "out"
        res = run_pipeline(
            clay_npz=clay_npz,
            tsdf_npz=tsdf_npz,
            splats_npz=splats_npz,
            clay_audit_json=audit_json,
            train_meta=train_meta,
            holdout_meta=holdout_meta,
            out_dir=out_dir,
            tex_size=512,
            diff_steps=10,
            device=device,
            force_bake=False,
            skip_qa=not run_edge_qa,
        )
        assert res["bake_summary"]["glb_validation"]["valid"] is True
        assert res["bake_summary"]["glb_validation"]["no_color_0"] is True
        assert res["bake_summary"]["glb_validation"]["topology"]["is_watertight"] is True
        assert res["bake_summary"]["glb_validation"]["min_winding_dot"] > 0.0
        assert res["bake_summary"]["crease_split_stats"]["neg_face_normal_dot_after"] == 0
        assert res["bake_summary"]["bake_stats"]["crevice_fill_source"] == "mesh_surface_seen_diffusion"
        if run_edge_qa:
            assert res["qa_report"]["qa_passed"] is True
        for req_out in (
            "simple_japanese_tree_stage3_textured.glb",
            "simple_japanese_tree_stage3_viewer.html",
            "s3_04_texture_bake_summary.json",
            "s3_04_qa_report.json",
            "s3_04_final_poster.png",
        ):
            assert (out_dir / req_out).is_file(), f"Missing output: {req_out}"

        return {
            "status": "PASS",
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "peak_vram_mb": res["bake_summary"]["peak_vram_mb"],
            "glb_valid": res["bake_summary"]["glb_validation"]["valid"],
            "watertight": res["bake_summary"]["glb_validation"]["topology"]["is_watertight"],
            "min_winding_dot": res["bake_summary"]["glb_validation"]["min_winding_dot"],
            "neg_face_normal_dot_after": res["bake_summary"]["crease_split_stats"]["neg_face_normal_dot_after"],
            "crevice_fill_source": res["bake_summary"]["bake_stats"]["crevice_fill_source"],
            "unseen_crevice_pct": res["bake_summary"]["bake_stats"]["unseen_crevice_pct"],
            "holdout_psnr_db": res["bake_summary"]["photometric_audit"]["holdout_closeups_2"]["mean_psnr_db"],
            "qa_passed": res["qa_report"]["qa_passed"],
            "fps": res["qa_report"]["fps_measured"],
        }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 3.3 Multi-View Texture Bake + Sloyd GLB + WebGL 2.0 Viewer + Edge QA"
    )
    parser.add_argument("--stage3-dir", type=Path, default=DEFAULT_STAGE3_DIR)
    parser.add_argument("--clay-npz", type=Path, default=None)
    parser.add_argument("--tsdf-npz", type=Path, default=None)
    parser.add_argument("--splats-npz", type=Path, default=None)
    parser.add_argument("--clay-audit-json", type=Path, default=None)
    parser.add_argument(
        "--train-meta",
        type=Path,
        default=DEFAULT_SCENE_ROOT / "refine_closeups" / "clean_colmap_scene" / "cameras_meta.json",
    )
    parser.add_argument(
        "--holdout-meta",
        type=Path,
        default=DEFAULT_SCENE_ROOT / "refine_closeups" / "closeups" / "cameras_meta.json",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--tex-size", type=int, default=2048)
    parser.add_argument("--diff-steps", type=int, default=60)
    parser.add_argument(
        "--bake-target-faces",
        type=int,
        default=45000,
        help="Pre-UV pyfqmr decimation target triangles (0 to disable)",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--force-bake", action="store_true", help="Run bake + GLB even if clay_gate_passed is False")
    parser.add_argument("--skip-qa", action="store_true", help="Skip Playwright Edge QA (debug only)")
    parser.add_argument("--self-test", action="store_true", help="Run isolated synthetic end-to-end self-test")
    args = parser.parse_args()

    if args.self_test:
        res = _run_self_test(device=args.device, run_edge_qa=not args.skip_qa)
        print(json.dumps(res, indent=2))
        return 0

    s3_dir = args.stage3_dir.resolve()
    res = run_pipeline(
        clay_npz=args.clay_npz or (s3_dir / "s3_03_clay_dca_mesh.npz"),
        tsdf_npz=args.tsdf_npz or (s3_dir / "s3_02_tsdf_baseline_mesh.npz"),
        splats_npz=args.splats_npz or (s3_dir / "s3_01_come_splats.npz"),
        clay_audit_json=args.clay_audit_json or (s3_dir / "s3_03_clay_audit.json"),
        train_meta=args.train_meta,
        holdout_meta=args.holdout_meta,
        out_dir=args.out_dir or s3_dir,
        tex_size=args.tex_size,
        diff_steps=args.diff_steps,
        bake_target_faces=args.bake_target_faces,
        device=args.device,
        force_bake=args.force_bake,
        skip_qa=args.skip_qa,
    )
    print(
        json.dumps(
            {
                "baked": res["bake_summary"]["baked"],
                "peak_vram_mb": res["bake_summary"]["peak_vram_mb"],
                "glb_valid": (res["bake_summary"].get("glb_validation") or {}).get("valid"),
                "qa_passed": res["qa_report"].get("qa_passed"),
                "fps": res["qa_report"].get("fps_measured"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
