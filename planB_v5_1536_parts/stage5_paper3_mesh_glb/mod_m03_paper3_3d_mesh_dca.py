#!/usr/bin/env python3
"""
Module M3: Exact Paper 3 Full-3D Normal-Crease DCA on Mesh + GPU PCG Normal-Snap
Vertex Integration + Edge-Locked Taubin + Hard-Edge Normal Split + 3D-First Part Transfer.

Frozen Inputs (under `out_dir`):
  - `<m2_dir>/m2_raw_mesh.npz`: `verts (V,3) f32`, `faces (F,3) i32` (Z-up)
  - `<m1_dir>/m1_dca_surfels.npz`: `xyz (N,3) f32`, `normals (N,3) f32`, `opac (N,) f32`,
    `scales (N,3) f32`, `rgb_sh0 (N,3) f32`, `z_splat (N,) f32`, `yolo_id (N,) i32`,
    `fastsam_id (N,) i32`
  - `PLANB_PARTS_NPZ` (`part_meta_yolo11n_json`, `part_meta_fastsam_json`, `palette_rgb`)
  - `SPARSE_TXT_DIR` (COLMAP `cameras.txt`, `images.txt` in Z-up world coordinates)

Outputs (inside `m3_dir = out_dir / "m3_paper3_dca_mesh"`):
  - `m3_mesh_before_after.npz`
  - `m3_report.json`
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

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


PLANB_PARTS_NPZ = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_planB_v5_1536_parts\stage3_parts\planB_v5_1536_parts.npz"
)
SPARSE_TXT_DIR = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\sparse_txt\0"
)

DEFAULT_OUT_DIR = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_planB_v5_1536_parts\stage5_paper3_mesh_glb"
)

__all__ = [
    "PLANB_PARTS_NPZ",
    "SPARSE_TXT_DIR",
    "build_collinear_edge_graph",
    "compute_multi_ring_guided_normals",
    "solve_paper3_dca_normals_and_creases_gpu",
    "optimize_vertices_from_dca_normals_gpu",
    "apply_paper3_edge_gated_taubin_and_crease_straightening_gpu",
    "build_hard_edge_split_mesh",
    "run_stage_m3",
]


# ---------------------------------------------------------------------------
# Path, Pose, and Topology Helpers
# ---------------------------------------------------------------------------

def _resolve_device(device: str | torch.device) -> torch.device:
    req = torch.device(device)
    if req.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return req


def _resolve_input_npz(out_dir: Path, filename: str, candidates: tuple[str, ...]) -> Path:
    for sub in candidates:
        p = (out_dir / sub / filename) if sub else (out_dir / filename)
        if p.is_file():
            return p
    found = sorted(out_dir.rglob(filename))
    if found:
        return found[0]
    raise FileNotFoundError(f"Could not find required input '{filename}' under '{out_dir}'.")


def _safe_unit_normals_np(vectors: np.ndarray) -> np.ndarray:
    v = np.nan_to_num(np.asarray(vectors, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    fallback = np.zeros_like(v)
    fallback[:, 2] = 1.0
    return np.where(norms > 1e-10, v / np.maximum(norms, 1e-10), fallback).astype(np.float32)


def _compute_face_normals_np(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v0 = verts[faces[:, 0]]
    cr = np.cross(verts[faces[:, 1]] - v0, verts[faces[:, 2]] - v0).astype(np.float32)
    dbl_area = np.linalg.norm(cr, axis=1).astype(np.float32)
    nrm = _safe_unit_normals_np(cr)
    return nrm, dbl_area


def _sanitize_input_mesh(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Ensure finite vertices and non-degenerate triangles before entering Stage M3."""
    verts_f = np.ascontiguousarray(verts, dtype=np.float32)
    faces_i = np.ascontiguousarray(faces, dtype=np.int32)
    if len(verts_f) == 0 or len(faces_i) == 0:
        raise ValueError("Input mesh in m2_raw_mesh.npz is empty.")
    if not np.all(np.isfinite(verts_f)):
        raise ValueError("Input m2_raw_mesh.npz contains NaN or Inf vertex coordinates.")
    if np.any(faces_i < 0) or np.any(faces_i >= len(verts_f)):
        raise ValueError("Input m2_raw_mesh.npz contains out-of-range face vertex indices.")

    distinct = (
        (faces_i[:, 0] != faces_i[:, 1])
        & (faces_i[:, 1] != faces_i[:, 2])
        & (faces_i[:, 2] != faces_i[:, 0])
    )
    _, dbl_area = _compute_face_normals_np(verts_f, faces_i)
    valid = distinct & np.isfinite(dbl_area) & (dbl_area > 1e-11)
    dropped = int(len(faces_i) - np.count_nonzero(valid))
    if dropped == 0:
        return verts_f, faces_i, 0

    faces_clean = faces_i[valid]
    if len(faces_clean) == 0:
        raise ValueError("All triangles in m2_raw_mesh.npz are degenerate (zero-area).")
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


def _extract_interior_edge_graph(
    faces: np.ndarray, n_verts: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract manifold interior edges (count == 2) preserving exact vertex & face indices.

    Returns:
      - edges: (M, 2) int32 undirected vertex pairs (u < v)
      - fa_pairs: (M, 2) int32 adjacent face pairs (f_pos, f_neg)
      - boundary_verts_mask: (V,) bool True if incident to any boundary (count == 1) edge
    """
    n_f = int(len(faces))
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    all_e = np.vstack([e01, e12, e20])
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
    boundary_verts = np.zeros(n_verts, dtype=bool)
    if np.any(b_mask):
        bs = starts[b_mask]
        boundary_verts[us[bs]] = True
        boundary_verts[vs[bs]] = True

    int_mask = counts == 2
    int_starts = starts[int_mask]
    edges = np.column_stack([us[int_starts], vs[int_starts]]).astype(np.int32)
    fa_pairs = np.column_stack([fs[int_starts], fs[int_starts + 1]]).astype(np.int32)
    return edges, fa_pairs, boundary_verts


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


def _load_colmap_poses(sparse_txt_dir: Path) -> list[dict[str, Any]]:
    """Parse COLMAP cameras.txt and images.txt into pose dicts with R, t, C, w, h, fx, fy, cx, cy."""
    cam_path = sparse_txt_dir / "cameras.txt"
    img_path = sparse_txt_dir / "images.txt"
    if not cam_path.is_file() or not img_path.is_file():
        raise FileNotFoundError(f"Missing COLMAP sparse txt files under {sparse_txt_dir}")

    cams: dict[int, dict[str, float]] = {}
    for raw in cam_path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        toks = s.split()
        cam_id = int(toks[0])
        model = toks[1]
        w, h = float(toks[2]), float(toks[3])
        p = [float(x) for x in toks[4:]]
        if model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"):
            fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        elif model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            fx = fy = p[0]
            cx, cy = p[1], p[2]
        else:
            fx = p[0]
            fy = p[1] if len(p) > 1 else p[0]
            cx = p[2] if len(p) > 2 else 0.5 * w
            cy = p[3] if len(p) > 3 else 0.5 * h
        cams[cam_id] = {"w": w, "h": h, "fx": fx, "fy": fy, "cx": cx, "cy": cy}

    lines = [
        ln.strip()
        for ln in img_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    poses: list[dict[str, Any]] = []
    for i in range(0, len(lines), 2):
        toks = lines[i].split()
        if len(toks) < 10:
            continue
        qw, qx, qy, qz = (float(x) for x in toks[1:5])
        tx, ty, tz = (float(x) for x in toks[5:8])
        cam_id = int(toks[8])
        name = " ".join(toks[9:])
        nrm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if nrm <= 1e-12:
            continue
        qw, qx, qy, qz = qw / nrm, qx / nrm, qy / nrm, qz / nrm
        R = np.array(
            [
                [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)],
                [2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)],
                [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)],
            ],
            dtype=np.float32,
        )
        tvec = np.array([tx, ty, tz], dtype=np.float32)
        C = (-R.T @ tvec).astype(np.float32)
        cam = cams[cam_id]
        poses.append({"name": name, "R": R, "t": tvec, "C": C, **cam})
    poses.sort(key=lambda d: d["name"])
    if not poses:
        raise RuntimeError(f"No camera poses parsed from {img_path}")
    return poses


# ---------------------------------------------------------------------------
# Step 1 & 2: 3DGS Confidence Matrix & Collinear Edge-Continuation Graph
# ---------------------------------------------------------------------------

def _compute_adaptive_confidence(
    verts: np.ndarray,
    faces: np.ndarray,
    splat_xyz: np.ndarray,
    splat_scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Paper 3 Sec. 4.1 spatially-adaptive confidence W_v = clip((r_med / r_v)^1.15, 0.32, 3.20)."""
    finite_m = np.all(np.isfinite(splat_xyz), axis=1) & np.all(np.isfinite(splat_scales), axis=1)
    s_xyz = np.ascontiguousarray(splat_xyz[finite_m], dtype=np.float32)
    s_sc = np.ascontiguousarray(splat_scales[finite_m], dtype=np.float32)
    if len(s_xyz) == 0:
        raise ValueError("No finite surfels found in m1_dca_surfels.npz.")

    r_splat = np.maximum(s_sc.mean(axis=1), 1e-6).astype(np.float32)
    k_nn = min(4, len(s_xyz))
    tree = cKDTree(s_xyz)
    _, nn_idx = tree.query(verts, k=k_nn, workers=-1)
    if k_nn == 1:
        nn_idx = nn_idx[:, None]

    r_vert = r_splat[nn_idx].mean(axis=1).astype(np.float32)
    r_med = float(np.median(r_vert))
    w_vert = np.clip((max(r_med, 1e-6) / np.maximum(r_vert, 1e-6)) ** 1.15, 0.32, 3.20).astype(np.float32)
    w_face = w_vert[faces].mean(axis=1).astype(np.float32)
    stats = {
        "r_med_mm": round(r_med * 1000.0, 4),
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


# ---------------------------------------------------------------------------
# Step 3 & 4: Multi-Ring Guided Normals & Exact Paper 3 DCA Solver (E = G - H)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_multi_ring_guided_normals(
    face_normals: torch.Tensor,
    face_areas: torch.Tensor,
    f_plus: torch.Tensor,
    f_minus: torch.Tensor,
    n_passes: int = 3,
    sigma_cos: float = 0.12,
) -> torch.Tensor:
    """Compute multi-ring bilateral guided reference normals on GPU."""
    n_cur = face_normals.clone()
    if f_plus.numel() == 0:
        return n_cur
    inv_sig = 1.0 / max(float(sigma_cos), 1e-6)
    for _ in range(int(n_passes)):
        dot = (n_cur[f_plus] * n_cur[f_minus]).sum(dim=-1).clamp(-1.0, 1.0)
        w_ang = torch.exp(-(((1.0 - dot) * inv_sig) ** 2))
        acc = face_normals * face_areas[:, None] * 0.35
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
    s_e: float,
    col_e1: torch.Tensor,
    col_e2: torch.Tensor,
    col_w: torch.Tensor,
    lam: float = 4.80,
    beta: float = 3.85,
    eta: float = 0.42,
    gamma: float = 0.30,
    huber_delta: float = 0.22,
    outer_dca_iters: int = 12,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """
    Exact GPU solver for Paper 3 Full-3D Normal-Crease DCA E(N, z) = G(N, z) - H(N, z):
      G(N, z) = D_Huber(N; N0_guided, W) + lam * sum w_e (1 - z_e) q_e(N)
              + beta * sum l_e z_e + eta * sum a_{ee'} sqrt((z_e - z_{e'})^2 + eps^2)
              + gamma * sum z_e
      H(N, z) = gamma * sum z_e^2
    Explicitly checks max |E - (G - H)| < 1e-10 and enforces E^{k+1} <= E^k at every outer step.
    """
    F_cnt = int(N0_guided.shape[0])
    M = int(f_plus.shape[0])
    inv_s2 = 1.0 / (float(s_e) * float(s_e))
    tv_eps = 1e-4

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
            q_e = torch.sum(dn * dn, dim=-1) * inv_s2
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
        q0 = (dn0 * dn0).sum(dim=-1) * inv_s2
        ratio0 = (lam * w_edge * q0) / (beta * edge_len).clamp(min=1e-8)
        z = torch.sigmoid(4.0 * (ratio0 - 1.0)).clamp(0.0, 1.0)
    else:
        z = torch.zeros((0,), dtype=torch.float32, device=N.device)

    E0, G0, H0 = eval_egh_f64(N, z)
    energy_history = [E0]
    g_history = [G0]
    h_history = [H0]
    max_dc_err = abs(E0 - (G0 - H0))

    # Precompute unweighted incidence degree of K for exact Chambolle-Pock step bound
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
            c_edge = lam * w_edge * (1.0 - z) * inv_s2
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
        max_dc_err = max(max_dc_err, abs(E_n - (G_n - H_n)))
        if E_n <= E_prev:
            N_mid, E_mid, G_mid, H_mid = N_cand, E_n, G_n, H_n
        else:
            N_mid, E_mid, G_mid, H_mid = N_prev, E_prev, g_history[-1], h_history[-1]
            for alpha in (0.5, 0.25, 0.1, 0.02):
                N_try = N_prev + alpha * (N_cand - N_prev)
                N_try = N_try / torch.norm(N_try, dim=-1, keepdim=True).clamp(min=1e-8)
                E_try, G_try, H_try = eval_egh_f64(N_try, z_prev)
                max_dc_err = max(max_dc_err, abs(E_try - (G_try - H_try)))
                if E_try <= E_prev:
                    N_mid, E_mid, G_mid, H_mid = N_try, E_try, G_try, H_try
                    break

        # --- Substep 2: DCA Linearization of -H(z) = -gamma sum z_e^2 + Chambolle-Pock TV on [0, 1]^M ---
        if M > 0:
            dn_cur = N_mid[f_plus] - N_mid[f_minus]
            q_cur = (dn_cur * dn_cur).sum(dim=-1) * inv_s2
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
            max_dc_err = max(max_dc_err, abs(E_z - (G_z - H_z)))
            if E_z <= E_mid:
                N, z = N_mid, z_cand
                E_cur, G_cur, H_cur = E_z, G_z, H_z
            else:
                N = N_mid
                z, E_cur, G_cur, H_cur = z_prev, E_mid, G_mid, H_mid
                for alpha in (0.5, 0.25, 0.1, 0.02):
                    z_try = (z_prev + alpha * (z_cand - z_prev)).clamp(0.0, 1.0)
                    E_try, G_try, H_try = eval_egh_f64(N_mid, z_try)
                    max_dc_err = max(max_dc_err, abs(E_try - (G_try - H_try)))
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
        energy_history[i + 1] <= energy_history[i] for i in range(len(energy_history) - 1)
    )
    if max_dc_err >= 1e-10:
        raise AssertionError(
            f"Paper 3 DC identity violated: max |E - (G - H)| = {max_dc_err:.3e} >= 1e-10"
        )
    if not monotonic_ok:
        raise AssertionError("Paper 3 DCA energy failed monotonic descent E^{k+1} <= E^k.")

    diag_info = {
        "outer_iters": len(energy_history) - 1,
        "energy_history": energy_history,
        "g_history": g_history,
        "h_history": h_history,
        "dc_identity_error": float(max_dc_err),
        "monotonic_descent_verified": monotonic_ok,
    }
    return N, z, diag_info


# ---------------------------------------------------------------------------
# Step 5: Vertex Integration, Taubin Fairing, Winding Check & Hard-Edge Split
# ---------------------------------------------------------------------------

@torch.no_grad()
def optimize_vertices_from_dca_normals_gpu(
    V0: torch.Tensor,
    faces: torch.Tensor,
    N_star: torch.Tensor,
    face_areas: torch.Tensor,
    w_vert_data: torch.Tensor,
    mu_data: float = 0.22,
    tau_tang: float = 0.06,
    cg_iters: int = 75,
) -> torch.Tensor:
    """
    GPU Preconditioned Conjugate Gradient (PCG) vertex integration pulling faces toward N_star.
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
    d_anchor = mu_data * v_mass * w_vert_data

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

    diff0 = V0[e_u] - V0[e_v]
    proj0 = (diff0 * n_rep).sum(dim=-1, keepdim=True) * n_rep
    b = torch.zeros_like(V0)
    b.index_add_(0, e_u, -w_rep[:, None] * proj0)
    b.index_add_(0, e_v, w_rep[:, None] * proj0)

    dV = torch.zeros_like(V0)
    r = b - matvec_A(dV)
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
        dV = dV + alpha * p
        r = r - alpha * Ap
        z_pcg = inv_diag * r
        rz_new = float((r * z_pcg).sum().item())
        p = z_pcg + (rz_new / max(rz_old, 1e-20)) * p
        rz_old = rz_new

    return V0 + dV


@torch.no_grad()
def apply_paper3_edge_gated_taubin_and_crease_straightening_gpu(
    V_in: torch.Tensor,
    fa_edges_t: torch.Tensor,
    z_star_t: torch.Tensor,
    w_vert_data: torch.Tensor,
    boundary_verts_t: torch.Tensor | None = None,
    n_iters: int = 4,
    lam_tb: float = 0.34,
    mu_tb: float = -0.353,
    max_disp_m: float = 0.0025,
) -> tuple[torch.Tensor, float]:
    """
    Edge-locked (1 - z_e*)^2 Taubin fairing (4 passes, displacement clamped <= 2.5 mm)
    + 1D crease-chain tangential straightening along z_e* >= 0.45 (at degree-2 chain nodes).
    """
    n_verts = int(V_in.shape[0])
    if fa_edges_t.numel() == 0 or int(n_iters) <= 0:
        return V_in.clone(), 0.0

    eu = fa_edges_t[:, 0]
    ev = fa_edges_t[:, 1]

    v_max_z = torch.zeros(n_verts, dtype=torch.float32, device=V_in.device)
    v_max_z.scatter_reduce_(0, eu, z_star_t, reduce="amax", include_self=True)
    v_max_z.scatter_reduce_(0, ev, z_star_t, reduce="amax", include_self=True)
    is_crease_v = v_max_z >= 0.45

    w_smooth = torch.where(z_star_t < 0.45, (1.0 - z_star_t) ** 2, torch.zeros_like(z_star_t))
    deg_smooth = torch.zeros(n_verts, dtype=torch.float32, device=V_in.device)
    deg_smooth.index_add_(0, eu, w_smooth)
    deg_smooth.index_add_(0, ev, w_smooth)

    is_sharp_e = z_star_t >= 0.45
    sharp_cnt = torch.zeros(n_verts, dtype=torch.int32, device=V_in.device)
    ones_sharp = is_sharp_e.to(torch.int32)
    sharp_cnt.index_add_(0, eu, ones_sharp)
    sharp_cnt.index_add_(0, ev, ones_sharp)
    is_chain_v = sharp_cnt == 2

    w_crease_1d = torch.where(is_sharp_e, z_star_t, torch.zeros_like(z_star_t))
    deg_crease = torch.zeros(n_verts, dtype=torch.float32, device=V_in.device)
    deg_crease.index_add_(0, eu, w_crease_1d)
    deg_crease.index_add_(0, ev, w_crease_1d)

    mob = torch.clamp(1.15 / torch.sqrt(w_vert_data.clamp(min=0.3)), 0.42, 1.0)[:, None]
    if boundary_verts_t is not None and torch.any(boundary_verts_t):
        mob = torch.where(boundary_verts_t[:, None], 0.15 * mob, mob)

    V = V_in.clone()
    for _ in range(int(n_iters)):
        for step_gain in (lam_tb, mu_tb):
            diff = V[ev] - V[eu]

            lap_s = torch.zeros_like(V)
            lap_s.index_add_(0, eu, w_smooth[:, None] * diff)
            lap_s.index_add_(0, ev, -w_smooth[:, None] * diff)
            lap_s = torch.where(
                deg_smooth[:, None] > 1e-8,
                lap_s / deg_smooth.clamp(min=1e-8)[:, None],
                torch.zeros_like(lap_s),
            )

            lap_c = torch.zeros_like(V)
            lap_c.index_add_(0, eu, w_crease_1d[:, None] * diff)
            lap_c.index_add_(0, ev, -w_crease_1d[:, None] * diff)
            lap_c = torch.where(
                deg_crease[:, None] > 1e-8,
                lap_c / deg_crease.clamp(min=1e-8)[:, None],
                torch.zeros_like(lap_c),
            )

            delta_smooth = step_gain * mob * lap_s
            delta_crease = (0.38 * step_gain) * torch.where(
                (is_chain_v & (deg_crease > 1e-5))[:, None], lap_c, torch.zeros_like(lap_c)
            )
            V = V + torch.where(is_crease_v[:, None], delta_crease, delta_smooth)

        dv = V - V_in
        dn = dv.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        V = V_in + dv * torch.minimum(torch.ones_like(dn), max_disp_m / dn)

    taubin_max_disp_mm = float((V - V_in).norm(dim=-1).max().item() * 1000.0)
    return V, taubin_max_disp_mm


def _guard_nondegenerate_vertices(
    verts_before: np.ndarray,
    verts_after: np.ndarray,
    faces: np.ndarray,
    min_dbl_area: float = 1e-11,
) -> tuple[np.ndarray, int]:
    """Pull back vertices incident to any collapsed/NaN triangle toward verts_before."""
    v_out = verts_after.copy()
    bad_v = ~np.all(np.isfinite(v_out), axis=1)
    if np.any(bad_v):
        v_out[bad_v] = verts_before[bad_v]

    repaired_tris = 0
    for _ in range(10):
        _, dbl_area = _compute_face_normals_np(v_out, faces)
        bad_f = (~np.isfinite(dbl_area)) | (dbl_area <= min_dbl_area)
        if not np.any(bad_f):
            break
        if repaired_tris == 0:
            repaired_tris = int(np.count_nonzero(bad_f))
        bad_verts = np.unique(faces[bad_f].reshape(-1))
        v_out[bad_verts] = 0.5 * (v_out[bad_verts] + verts_before[bad_verts])

    _, dbl_area_final = _compute_face_normals_np(v_out, faces)
    if not np.all(np.isfinite(v_out)) or np.any(~np.isfinite(dbl_area_final)) or np.any(dbl_area_final <= min_dbl_area):
        raise RuntimeError("Zero-area or NaN triangles detected after vertex integration.")
    return v_out.astype(np.float32), repaired_tris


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
    Verify outward normal orientation per connected component against COLMAP camera poses.
    Uses closed signed-volume exact check for watertight components and 7-sample-per-face
    GPU self-Z-buffer visibility check (`C_v - fc`) for open/general components.
    """
    n_f = int(len(faces))
    n_v = int(len(verts))
    if n_f == 0:
        return faces, 0.0, 0

    n_comp, comp_ids = _compute_face_components(faces, n_v)

    # Identify which components are watertight closed (0 boundary edges)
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

    # Closed-component signed volume
    v0 = verts[faces[:, 0]].astype(np.float64)
    v1 = verts[faces[:, 1]].astype(np.float64)
    v2 = verts[faces[:, 2]].astype(np.float64)
    face_vol6 = np.sum(v0 * np.cross(v1, v2), axis=1)
    comp_vol6 = np.bincount(comp_ids, weights=face_vol6, minlength=n_comp)

    fc_np = ((v0 + v1 + v2) * (1.0 / 3.0)).astype(np.float32)
    fn_np, _ = _compute_face_normals_np(verts, faces)

    # Build dense Z-occluder sample cloud: vertices + centroids + 3 edge midpoints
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
        sx = float(W) / max(float(p["w"]), 1.0)
        sy = float(H) / max(float(p["h"]), 1.0)
        fx_d = float(p["fx"]) * sx
        fy_d = float(p["fy"]) * sy
        cx_d = float(p["cx"]) * sx
        cy_d = float(p["cy"]) * sy

        R_t = torch.from_numpy(p["R"]).to(device)
        t_t = torch.from_numpy(p["t"]).to(device)
        C_t = torch.from_numpy(p["C"]).to(device)

        # Project occluders into Z-buffer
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

        # Project face centroids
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
    if total_vis > 0.0:
        mean_dot = float(dot_np.sum() / total_vis)
    else:
        mean_dot = float(fb_np.mean()) / max(len(poses), 1)
    return np.ascontiguousarray(faces_out, dtype=np.int32), mean_dot, flipped_comps


def build_hard_edge_split_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    fa_pairs: np.ndarray,
    z_edge: np.ndarray,
    crease_thresh: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Auto-Crease Shading Normal Split along {e : z_e* >= crease_thresh}.
    Returns (v_split (Vs,3) f32, n_split (Vs,3) f32 strictly unit, f_split (F,3) i32).
    """
    F_cnt = int(len(faces))
    v10 = verts[faces[:, 1]] - verts[faces[:, 0]]
    v20 = verts[faces[:, 2]] - verts[faces[:, 0]]
    fn_weighted = np.cross(v10, v20).astype(np.float32)
    fn_unit = _safe_unit_normals_np(fn_weighted)

    smooth_mask = z_edge < crease_thresh
    smooth_fa = fa_pairs[smooth_mask]

    n_corners = 3 * F_cnt
    if len(smooth_fa) > 0:
        f_a = smooth_fa[:, 0]
        f_b = smooth_fa[:, 1]
        fa_verts = faces[f_a]
        fb_verts = faces[f_b]

        c_src_list: list[np.ndarray] = []
        c_dst_list: list[np.ndarray] = []
        for ca in range(3):
            for cb in range(3):
                m = fa_verts[:, ca] == fb_verts[:, cb]
                if np.any(m):
                    idx = np.flatnonzero(m)
                    c_src_list.append(3 * f_a[idx] + ca)
                    c_dst_list.append(3 * f_b[idx] + cb)

        if c_src_list:
            c_src = np.concatenate(c_src_list)
            c_dst = np.concatenate(c_dst_list)
            row = np.concatenate([c_src, c_dst])
            col = np.concatenate([c_dst, c_src])
            dat = np.ones(len(row), dtype=np.uint8)
            graph = csr_matrix((dat, (row, col)), shape=(n_corners, n_corners))
            n_comp, comp_id = connected_components(graph, directed=False, return_labels=True)
        else:
            n_comp = n_corners
            comp_id = np.arange(n_corners, dtype=np.int32)
    else:
        n_comp = n_corners
        comp_id = np.arange(n_corners, dtype=np.int32)

    corner_verts = faces.reshape(-1)
    comp_vert_idx = np.empty(n_comp, dtype=np.int32)
    comp_vert_idx[comp_id] = corner_verts

    comp_normals = np.zeros((n_comp, 3), dtype=np.float32)
    corner_fn = np.repeat(fn_weighted, 3, axis=0)
    np.add.at(comp_normals, comp_id, corner_fn)

    comp_fb = np.zeros((n_comp, 3), dtype=np.float32)
    comp_fb[comp_id] = np.repeat(fn_unit, 3, axis=0)

    nrm = np.linalg.norm(comp_normals, axis=1, keepdims=True)
    comp_normals = np.where(
        nrm > 1e-8,
        comp_normals / np.maximum(nrm, 1e-8),
        comp_fb,
    )
    comp_normals = _safe_unit_normals_np(comp_normals)

    v_split = np.ascontiguousarray(verts[comp_vert_idx], dtype=np.float32)
    n_split = np.ascontiguousarray(comp_normals, dtype=np.float32)
    f_split = np.ascontiguousarray(comp_id.reshape(F_cnt, 3), dtype=np.int32)
    return v_split, n_split, f_split


# ---------------------------------------------------------------------------
# Step 6: Per-Triangle Part Label Transfer (YOLO-4 & FastSAM-7)
# ---------------------------------------------------------------------------

def _transfer_parts_to_triangles(
    centroids: np.ndarray,
    splat_xyz: np.ndarray,
    surfel_labels: np.ndarray,
    fa_pairs: np.ndarray,
    z_edge: np.ndarray,
    k_nn: int = 8,
    n_smooth_passes: int = 2,
    crease_thresh: float = 0.50,
    tree: cKDTree | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Transfer surfel part IDs to triangle centroids via k=8 distance-weighted cKDTree voting,
    then run 2 passes of crease-blocked face-adjacency majority smoothing (z_e* < 0.50).
    """
    F_cnt = int(len(centroids))
    labels_s = np.asarray(surfel_labels, dtype=np.int32)
    if tree is None:
        tree = cKDTree(splat_xyz)

    k_use = min(int(k_nn), len(splat_xyz))
    dists, nn_idx = tree.query(centroids, k=k_use, workers=-1)
    if k_use == 1:
        dists = dists[:, None]
        nn_idx = nn_idx[:, None]

    w = (1.0 / np.maximum(dists + 1e-4, 1e-5)).astype(np.float32)
    uniq_ids, inv_ids = np.unique(labels_s, return_inverse=True)
    K_cls = int(len(uniq_ids))
    nn_cls = inv_ids[nn_idx]

    votes = np.zeros((F_cnt, K_cls), dtype=np.float32)
    row_arange = np.arange(F_cnt, dtype=np.int64)
    for j in range(k_use):
        np.add.at(votes, (row_arange, nn_cls[:, j]), w[:, j])

    cur_cls = np.argmax(votes, axis=1).astype(np.int32)
    init_cls = cur_cls.copy()

    smooth_fa = fa_pairs[z_edge < crease_thresh] if len(fa_pairs) > 0 else np.zeros((0, 2), dtype=np.int32)
    total_reassigned = 0
    if len(smooth_fa) > 0 and K_cls > 1:
        fp = smooth_fa[:, 0]
        fm = smooth_fa[:, 1]
        for _ in range(int(n_smooth_passes)):
            scores = np.zeros((F_cnt, K_cls), dtype=np.float32)
            # Closed neighborhood majority vote with slight tie-break toward current face label
            scores[row_arange, cur_cls] += 1.01
            np.add.at(scores, (fp, cur_cls[fm]), 1.0)
            np.add.at(scores, (fm, cur_cls[fp]), 1.0)
            next_cls = np.argmax(scores, axis=1).astype(np.int32)
            total_reassigned += int(np.count_nonzero(next_cls != cur_cls))
            cur_cls = next_cls

    face_labels = uniq_ids[cur_cls].astype(np.int32)

    # Measure boundary alignment with creases: fraction of label-transition edges that sit on creases
    if len(fa_pairs) > 0:
        label_cut = face_labels[fa_pairs[:, 0]] != face_labels[fa_pairs[:, 1]]
        n_cut_edges = int(np.count_nonzero(label_cut))
        n_cut_on_crease = int(np.count_nonzero(label_cut & (z_edge >= crease_thresh)))
        init_cut = init_cls[fa_pairs[:, 0]] != init_cls[fa_pairs[:, 1]]
        n_init_cut = int(np.count_nonzero(init_cut))
    else:
        n_cut_edges = n_cut_on_crease = n_init_cut = 0

    info = {
        "k_nn": k_use,
        "smooth_passes": int(n_smooth_passes),
        "faces_smoothed_reassigned": total_reassigned,
        "label_cut_edges_before_smooth": n_init_cut,
        "label_cut_edges_after_smooth": n_cut_edges,
        "label_cut_on_crease_edges": n_cut_on_crease,
    }
    return face_labels, info


def _load_planb_part_templates() -> tuple[list[dict[str, Any]], list[dict[str, Any]], np.ndarray]:
    if PLANB_PARTS_NPZ.is_file():
        with np.load(PLANB_PARTS_NPZ, allow_pickle=False) as d:
            meta_y = json.loads(str(d["part_meta_yolo11n_json"]))
            meta_f = json.loads(str(d["part_meta_fastsam_json"]))
            pal = np.asarray(d["palette_rgb"], dtype=np.uint8)
        return meta_y, meta_f, pal

    default_pal = np.array(
        [
            [56, 182, 255],
            [255, 179, 0],
            [52, 211, 153],
            [255, 59, 48],
            [168, 85, 247],
            [244, 114, 182],
            [45, 212, 191],
        ],
        dtype=np.uint8,
    )
    return [], [], default_pal


def _build_part_metadata_json(
    face_labels: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    centroids: np.ndarray,
    base_meta: list[dict[str, Any]],
    palette_rgb: np.ndarray,
    default_tag: str,
) -> tuple[str, list[dict[str, Any]]]:
    F_cnt = int(len(face_labels))
    out_list: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    def _update_entry(entry: dict[str, Any], oid: int) -> dict[str, Any]:
        e = dict(entry)
        mask = face_labels == oid
        fc = int(np.count_nonzero(mask))
        pct = round(100.0 * float(fc) / float(max(F_cnt, 1)), 2)
        e["object_id"] = int(oid)
        e["face_count"] = fc
        e["pct"] = pct
        if fc > 0:
            c_part = centroids[mask].mean(axis=0)
            v_ids = np.unique(faces[mask].reshape(-1))
            v_part = verts[v_ids]
            e["centroid"] = [round(float(x), 4) for x in c_part]
            e["bbox_min"] = [round(float(x), 4) for x in v_part.min(axis=0)]
            e["bbox_max"] = [round(float(x), 4) for x in v_part.max(axis=0)]
        return e

    for item in base_meta:
        oid = int(item["object_id"])
        seen_ids.add(oid)
        out_list.append(_update_entry(item, oid))

    for oid_np in np.unique(face_labels):
        oid = int(oid_np)
        if oid in seen_ids:
            continue
        col = palette_rgb[(max(oid - 1, 0)) % len(palette_rgb)].tolist()
        stub = {
            "object_id": oid,
            "display_name": f"Obj_{oid} ({default_tag})",
            "auto_tag": default_tag,
            "color_rgb": [int(c) for c in col],
        }
        out_list.append(_update_entry(stub, oid))

    out_list.sort(key=lambda d: int(d["object_id"]))
    return json.dumps(out_list, ensure_ascii=False), out_list


# ---------------------------------------------------------------------------
# Quality Audit
# ---------------------------------------------------------------------------

def _compute_quality_audit(
    verts_before: np.ndarray,
    verts_after: np.ndarray,
    faces_before: np.ndarray,
    faces_after: np.ndarray,
    fa_pairs: np.ndarray,
    z_star: np.ndarray,
    N_star: np.ndarray,
) -> dict[str, Any]:
    nb, _ = _compute_face_normals_np(verts_before, faces_before)
    na, _ = _compute_face_normals_np(verts_after, faces_after)

    if len(fa_pairs) > 0:
        fp = fa_pairs[:, 0]
        fm = fa_pairs[:, 1]
        ang_b = np.degrees(np.arccos(np.clip(np.sum(nb[fp] * nb[fm], axis=1), -1.0, 1.0)))
        ang_a = np.degrees(np.arccos(np.clip(np.sum(na[fp] * na[fm], axis=1), -1.0, 1.0)))
        ang_dca = np.degrees(np.arccos(np.clip(np.sum(N_star[fp] * N_star[fm], axis=1), -1.0, 1.0)))

        smooth_m = z_star < 0.25
        sharp_m = z_star >= 0.50

        smooth_b = float(np.sqrt(np.mean(ang_b[smooth_m] ** 2))) if np.any(smooth_m) else 0.0
        smooth_a = float(np.sqrt(np.mean(ang_a[smooth_m] ** 2))) if np.any(smooth_m) else 0.0
        smooth_dca = float(np.sqrt(np.mean(ang_dca[smooth_m] ** 2))) if np.any(smooth_m) else 0.0
        red_pct = 100.0 * (smooth_b - smooth_a) / max(smooth_b, 1e-6)

        sharp_b = float(np.mean(ang_b[sharp_m])) if np.any(sharp_m) else 0.0
        sharp_a = float(np.mean(ang_a[sharp_m])) if np.any(sharp_m) else 0.0
        sharp_dca = float(np.mean(ang_dca[sharp_m])) if np.any(sharp_m) else 0.0
        sharp_cnt = int(np.count_nonzero(sharp_m))
        smooth_cnt = int(np.count_nonzero(smooth_m))
    else:
        smooth_b = smooth_a = smooth_dca = red_pct = 0.0
        sharp_b = sharp_a = sharp_dca = 0.0
        sharp_cnt = smooth_cnt = 0

    disp_mm = np.linalg.norm(verts_after - verts_before, axis=1) * 1000.0
    return {
        "num_interior_edges": int(len(z_star)),
        "smooth_edges_z_lt_025": smooth_cnt,
        "smooth_roughness_before_deg": round(smooth_b, 3),
        "smooth_roughness_after_deg": round(smooth_a, 3),
        "smooth_roughness_dca_target_deg": round(smooth_dca, 3),
        "smooth_roughness_reduction_pct": round(red_pct, 2),
        "sharp_edge_count": sharp_cnt,
        "sharp_edge_pct": round(100.0 * float(sharp_cnt) / float(max(len(z_star), 1)), 2),
        "sharp_dihedral_before_deg": round(sharp_b, 3),
        "sharp_dihedral_after_deg": round(sharp_a, 3),
        "sharp_dihedral_dca_target_deg": round(sharp_dca, 3),
        "vertex_mean_displacement_mm": round(float(np.mean(disp_mm)), 4),
        "vertex_max_displacement_mm": round(float(np.max(disp_mm)), 4),
        "vertex_p95_displacement_mm": round(float(np.percentile(disp_mm, 95)), 4),
    }


# ---------------------------------------------------------------------------
# Public Entrypoint: run_stage_m3
# ---------------------------------------------------------------------------

def run_stage_m3(out_dir: Path, device: str = "cuda") -> dict[str, Any]:
    """
    Execute Stage M3: Paper 3 Full-3D Normal-Crease DCA + GPU PCG Normal-Snap +
    Edge-Locked Taubin + COLMAP Winding Check + Hard-Edge Normal Split + Part Transfer.
    """
    t_total0 = time.perf_counter()
    out_p = Path(out_dir)
    m3_dir = out_p / "m3_paper3_dca_mesh"
    m3_dir.mkdir(parents=True, exist_ok=True)

    dev = _resolve_device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # 1. Load Frozen Inputs from Stage M1 & M2
    t0 = time.perf_counter()
    m2_path = _resolve_input_npz(
        out_p,
        "m2_raw_mesh.npz",
        ("m2_raw_mesh", "m2_mesh", "m2_poisson_mesh", ""),
    )
    m1_path = _resolve_input_npz(
        out_p,
        "m1_dca_surfels.npz",
        ("m1_dca_surfels", "m1_surfels", ""),
    )

    with np.load(m2_path, allow_pickle=False) as m2:
        verts_raw = np.asarray(m2["verts"], dtype=np.float32)
        faces_raw = np.asarray(m2["faces"], dtype=np.int32)

    verts_before, faces_before, dropped_init = _sanitize_input_mesh(verts_raw, faces_raw)
    V_cnt = int(len(verts_before))
    F_cnt = int(len(faces_before))

    with np.load(m1_path, allow_pickle=False) as m1:
        splat_xyz = np.asarray(m1["xyz"], dtype=np.float32)
        splat_scales = np.asarray(m1["scales"], dtype=np.float32)
        splat_yolo_id = np.asarray(m1["yolo_id"], dtype=np.int32)
        splat_fastsam_id = np.asarray(m1["fastsam_id"], dtype=np.int32)

    edges, fa_pairs, boundary_verts = _extract_interior_edge_graph(faces_before, V_cnt)
    M_cnt = int(len(edges))
    t_load = time.perf_counter() - t0

    # 2. Spatially-Adaptive Confidence W_f^{3DGS} & Collinear Edge-Continuation Graph N_col
    t1 = time.perf_counter()
    w_vert_np, w_face_np, conf_stats = _compute_adaptive_confidence(
        verts_before, faces_before, splat_xyz, splat_scales
    )
    edge_len_np, col_pairs_np, col_w_np = build_collinear_edge_graph(
        verts_before, edges, cos_thresh=0.80
    )
    t_graph = time.perf_counter() - t1

    # 3 & 4. Multi-Ring Bilateral Guided Normals & Exact Paper 3 DCA (12 outer iters)
    t2 = time.perf_counter()
    V0_t = torch.from_numpy(verts_before.copy()).to(dev)
    F_t = torch.from_numpy(faces_before.astype(np.int64)).to(dev)
    fp_t = torch.from_numpy(fa_pairs[:, 0].astype(np.int64)).to(dev)
    fm_t = torch.from_numpy(fa_pairs[:, 1].astype(np.int64)).to(dev)

    v10_t = V0_t[F_t[:, 1]] - V0_t[F_t[:, 0]]
    v20_t = V0_t[F_t[:, 2]] - V0_t[F_t[:, 0]]
    cross_t = torch.cross(v10_t, v20_t, dim=-1)
    dbl_area_t = torch.norm(cross_t, dim=-1).clamp(min=1e-10)
    face_areas_t = 0.5 * dbl_area_t
    N0_raw_t = cross_t / dbl_area_t[:, None]

    mean_area = max(float(face_areas_t.mean().item()), 1e-12)
    face_areas_norm = face_areas_t / mean_area
    if M_cnt > 0:
        mean_len = max(float(np.mean(edge_len_np)), 1e-12)
        edge_len_norm = torch.from_numpy(
            np.ascontiguousarray(edge_len_np / mean_len, dtype=np.float32)
        ).to(dev)
        w_edge_norm = 0.5 * (face_areas_norm[fp_t] + face_areas_norm[fm_t])
    else:
        edge_len_norm = torch.zeros((0,), dtype=torch.float32, device=dev)
        w_edge_norm = torch.zeros((0,), dtype=torch.float32, device=dev)

    w_fid_t = torch.from_numpy(w_face_np.copy()).to(dev)
    col_e1_t = torch.from_numpy(np.ascontiguousarray(col_pairs_np[:, 0], dtype=np.int64)).to(dev)
    col_e2_t = torch.from_numpy(np.ascontiguousarray(col_pairs_np[:, 1], dtype=np.int64)).to(dev)
    col_w_t = torch.from_numpy(np.ascontiguousarray(col_w_np, dtype=np.float32)).to(dev)

    N0_guided_t = compute_multi_ring_guided_normals(
        N0_raw_t, face_areas_norm, fp_t, fm_t, n_passes=3, sigma_cos=0.12
    )

    dca_params = {
        "s_e": 0.41,
        "lam": 4.80,
        "beta": 3.85,
        "eta": 0.42,
        "gamma": 0.30,
        "huber_delta": 0.22,
        "outer_dca_iters": 12,
        "sigma_cos_guided": 0.12,
        "guided_rings": 3,
    }
    N_star_t, z_star_t, dca_diag = solve_paper3_dca_normals_and_creases_gpu(
        N0_raw=N0_raw_t,
        N0_guided=N0_guided_t,
        face_areas=face_areas_norm,
        w_fid_face=w_fid_t,
        f_plus=fp_t,
        f_minus=fm_t,
        edge_len=edge_len_norm,
        w_edge=w_edge_norm,
        s_e=dca_params["s_e"],
        col_e1=col_e1_t,
        col_e2=col_e2_t,
        col_w=col_w_t,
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

    # Free DCA-only graph tensors before vertex optimization
    del v10_t, v20_t, cross_t, dbl_area_t, face_areas_t, N0_raw_t, N0_guided_t
    del edge_len_norm, w_edge_norm, w_fid_t, col_e1_t, col_e2_t, col_w_t, fp_t, fm_t

    # 5. Vertex Integration V* + Edge-Locked Taubin + Winding Check + Hard-Edge Split
    t3 = time.perf_counter()
    w_vert_t = torch.from_numpy(w_vert_np.copy()).to(dev)
    V_snapped_t = optimize_vertices_from_dca_normals_gpu(
        V0=V0_t,
        faces=F_t,
        N_star=N_star_t,
        face_areas=face_areas_norm,
        w_vert_data=w_vert_t,
        mu_data=0.22,
        tau_tang=0.06,
        cg_iters=75,
    )
    edges_t = torch.from_numpy(edges.astype(np.int64)).to(dev)
    bverts_t = torch.from_numpy(boundary_verts).to(dev)
    V_star_t, taubin_max_disp_mm = apply_paper3_edge_gated_taubin_and_crease_straightening_gpu(
        V_in=V_snapped_t,
        fa_edges_t=edges_t,
        z_star_t=z_star_t,
        w_vert_data=w_vert_t,
        boundary_verts_t=bverts_t,
        n_iters=4,
        lam_tb=0.34,
        mu_tb=-0.353,
        max_disp_m=0.0025,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    verts_after_raw = V_star_t.cpu().numpy().astype(np.float32)
    z_edge_np = z_star_t.cpu().numpy().astype(np.float32)
    N_star_np = N_star_t.cpu().numpy().astype(np.float32)

    del V0_t, F_t, face_areas_norm, w_vert_t, V_snapped_t, edges_t, bverts_t, V_star_t, z_star_t, N_star_t

    verts_after, repaired_tris = _guard_nondegenerate_vertices(verts_before, verts_after_raw, faces_before)
    t_vert = time.perf_counter() - t3

    t4 = time.perf_counter()
    poses = _load_colmap_poses(SPARSE_TXT_DIR)
    faces_after, mean_vis_dot, flipped_comps = _verify_and_orient_winding_against_cameras(
        verts=verts_after,
        faces=faces_before,
        poses=poses,
        device=dev,
        splat_xyz=splat_xyz,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_wind = time.perf_counter() - t4

    t5 = time.perf_counter()
    v_split, n_split, f_split = build_hard_edge_split_mesh(
        verts=verts_after,
        faces=faces_after,
        fa_pairs=fa_pairs,
        z_edge=z_edge_np,
        crease_thresh=0.50,
    )
    split_norms = np.linalg.norm(n_split, axis=1)
    if not np.all(np.isfinite(n_split)) or float(np.max(np.abs(split_norms - 1.0))) > 1e-4:
        raise AssertionError("Hard-edge split produced non-unit or non-finite normals.")

    face_crease = np.zeros(F_cnt, dtype=np.float32)
    if M_cnt > 0:
        np.maximum.at(face_crease, fa_pairs[:, 0], z_edge_np)
        np.maximum.at(face_crease, fa_pairs[:, 1], z_edge_np)

    face_normals_before, _ = _compute_face_normals_np(verts_before, faces_before)
    face_normals_after, _ = _compute_face_normals_np(verts_after, faces_after)
    t_split = time.perf_counter() - t5

    # 6. Per-Triangle Part Label Transfer (YOLO-4 & FastSAM-7)
    t6 = time.perf_counter()
    centroids = verts_after[faces_after].mean(axis=1).astype(np.float32)
    valid_s = np.all(np.isfinite(splat_xyz), axis=1)
    s_xyz_valid = np.ascontiguousarray(splat_xyz[valid_s], dtype=np.float32)
    part_tree = cKDTree(s_xyz_valid)

    face_part_yolo4, yolo_tx_info = _transfer_parts_to_triangles(
        centroids=centroids,
        splat_xyz=s_xyz_valid,
        surfel_labels=splat_yolo_id[valid_s],
        fa_pairs=fa_pairs,
        z_edge=z_edge_np,
        k_nn=8,
        n_smooth_passes=2,
        crease_thresh=0.50,
        tree=part_tree,
    )
    face_part_fastsam7, fs_tx_info = _transfer_parts_to_triangles(
        centroids=centroids,
        splat_xyz=s_xyz_valid,
        surfel_labels=splat_fastsam_id[valid_s],
        fa_pairs=fa_pairs,
        z_edge=z_edge_np,
        k_nn=8,
        n_smooth_passes=2,
        crease_thresh=0.50,
        tree=part_tree,
    )

    base_yolo_meta, base_fs_meta, palette_rgb = _load_planb_part_templates()
    part_meta_yolo4_json, yolo4_list = _build_part_metadata_json(
        face_part_yolo4, verts_after, faces_after, centroids, base_yolo_meta, palette_rgb, "part"
    )
    part_meta_fastsam7_json, fs7_list = _build_part_metadata_json(
        face_part_fastsam7, verts_after, faces_after, centroids, base_fs_meta, palette_rgb, "auto_3d"
    )
    t_parts = time.perf_counter() - t6

    # 7. Save Outputs & Audit
    t7 = time.perf_counter()
    npz_out = m3_dir / "m3_mesh_before_after.npz"
    np.savez_compressed(
        npz_out,
        verts_before=verts_before.astype(np.float32),
        faces_before=faces_before.astype(np.int32),
        verts_after=verts_after.astype(np.float32),
        faces_after=faces_after.astype(np.int32),
        v_split=v_split.astype(np.float32),
        n_split=n_split.astype(np.float32),
        f_split=f_split.astype(np.int32),
        face_normals_before=face_normals_before.astype(np.float32),
        face_normals_after=face_normals_after.astype(np.float32),
        edges=edges.astype(np.int32),
        z_edge=z_edge_np.astype(np.float32),
        face_crease=face_crease.astype(np.float32),
        face_part_yolo4=face_part_yolo4.astype(np.int32),
        face_part_fastsam7=face_part_fastsam7.astype(np.int32),
        part_meta_yolo4_json=np.array(part_meta_yolo4_json),
        part_meta_fastsam7_json=np.array(part_meta_fastsam7_json),
    )
    t_save = time.perf_counter() - t7

    audit = _compute_quality_audit(
        verts_before=verts_before,
        verts_after=verts_after,
        faces_before=faces_before,
        faces_after=faces_after,
        fa_pairs=fa_pairs,
        z_star=z_edge_np,
        N_star=N_star_np,
    )

    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 2)
        if dev.type == "cuda"
        else 0.0
    )

    # 8. Free GPU memory before returning
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    total_s = time.perf_counter() - t_total0
    report: dict[str, Any] = {
        "stage": "M3 Paper 3 Full-3D Normal-Crease DCA Mesh Refiner",
        "device": str(dev),
        "inputs": {
            "m2_raw_mesh_npz": str(m2_path),
            "m1_dca_surfels_npz": str(m1_path),
            "sparse_txt_dir": str(SPARSE_TXT_DIR),
            "planb_parts_npz": str(PLANB_PARTS_NPZ),
        },
        "mesh_counts": {
            "vertices_V": V_cnt,
            "faces_F": F_cnt,
            "interior_edges_M": M_cnt,
            "collinear_pairs": int(len(col_pairs_np)),
            "split_vertices_Vs": int(len(v_split)),
            "dropped_degenerate_input_faces": dropped_init,
            "repaired_near_degenerate_tris": repaired_tris,
        },
        "confidence_3dgs": conf_stats,
        "dca_params": dca_params,
        "dc_identity_error": dca_diag["dc_identity_error"],
        "monotonic_descent_verified": dca_diag["monotonic_descent_verified"],
        "energy_history": [round(x, 6) for x in dca_diag["energy_history"]],
        "smooth_roughness_before_deg": audit["smooth_roughness_before_deg"],
        "smooth_roughness_after_deg": audit["smooth_roughness_after_deg"],
        "smooth_roughness_reduction_pct": audit["smooth_roughness_reduction_pct"],
        "sharp_edge_count": audit["sharp_edge_count"],
        "sharp_edge_pct": audit["sharp_edge_pct"],
        "sharp_dihedral_before_deg": audit["sharp_dihedral_before_deg"],
        "sharp_dihedral_after_deg": audit["sharp_dihedral_after_deg"],
        "vertex_mean_displacement_mm": audit["vertex_mean_displacement_mm"],
        "vertex_max_displacement_mm": audit["vertex_max_displacement_mm"],
        "taubin_max_displacement_mm": round(taubin_max_disp_mm, 4),
        "winding_check": {
            "num_cameras": len(poses),
            "flipped_components": flipped_comps,
            "mean_visible_dot": round(mean_vis_dot, 4),
        },
        "part_stats": {
            "yolo4": {"transfer": yolo_tx_info, "parts": yolo4_list},
            "fastsam7": {"transfer": fs_tx_info, "parts": fs7_list},
        },
        "peak_vram_mb": peak_vram_mb,
        "timings": {
            "load_and_topology_s": round(t_load, 3),
            "confidence_and_collinear_s": round(t_graph, 3),
            "dca_solver_s": round(t_dca, 3),
            "vertex_integration_and_taubin_s": round(t_vert, 3),
            "winding_check_s": round(t_wind, 3),
            "hard_edge_split_s": round(t_split, 3),
            "part_transfer_s": round(t_parts, 3),
            "save_npz_s": round(t_save, 3),
            "total_s": round(total_s, 3),
        },
        "outputs": {
            "m3_mesh_before_after_npz": str(npz_out),
            "m3_report_json": str(m3_dir / "m3_report.json"),
        },
    }
    (m3_dir / "m3_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


# ---------------------------------------------------------------------------
# Synthetic Self-Test: Noisy Chamfered-Cube + Curved-Dome
# ---------------------------------------------------------------------------

def _build_synthetic_chamfered_cube_and_dome() -> dict[str, Any]:
    """
    Create a synthetic Z-up scene inside the COLMAP camera frustum:
      - Component 0: Noisy chamfered cube (90-deg side/bottom edges + 45-deg top chamfer rim, bumpy panels)
      - Component 1: Noisy open curved dome (smooth curvature, initially inverted winding!)
      - Synthetic surfels matching m1_dca_surfels.npz schema with YOLO-4 & FastSAM-7 IDs.
    """
    rng = np.random.default_rng(2026)

    # --- Component 0: Subdivided Cube with 90-deg edges and 45-deg top chamfer ---
    # Parameterize a closed box [-L, L]^2 x [-L, +L] with grid n=14, chamfering top rim ring
    L = 0.22
    n = 14
    cube_center = np.array([-0.14, 0.16, 0.55], dtype=np.float32)

    # Build 6 face grids and weld duplicate boundary positions cleanly
    lin = np.linspace(-L, L, n + 1, dtype=np.float32)
    uu, vv = np.meshgrid(lin, lin, indexing="ij")
    ones = np.full_like(uu, L)

    # Each face oriented outward when right-hand rule (i,j)->(i+1,j)->(i+1,j+1)
    face_specs = [
        np.stack([ones, uu, vv], axis=-1),       # +X (normal +X)
        np.stack([-ones, -uu, vv], axis=-1),     # -X (normal -X)
        np.stack([-uu, ones, vv], axis=-1),      # +Y (normal +Y)
        np.stack([uu, -ones, vv], axis=-1),      # -Y (normal -Y)
        np.stack([uu, vv, ones], axis=-1),       # +Z (normal +Z)
        np.stack([uu, -vv, -ones], axis=-1),     # -Z (normal -Z)
    ]

    raw_pts: list[np.ndarray] = []
    raw_tris: list[list[int]] = []
    v_offset = 0
    for f_grid in face_specs:
        pts = f_grid.reshape(-1, 3)
        raw_pts.append(pts)
        for i in range(n):
            for j in range(n):
                a = v_offset + i * (n + 1) + j
                b = a + (n + 1)
                c = b + 1
                d = a + 1
                raw_tris.append([a, b, c])
                raw_tris.append([a, c, d])
        v_offset += (n + 1) * (n + 1)

    cube_pts_all = np.vstack(raw_pts)
    quant = np.round(cube_pts_all / 1e-5).astype(np.int64)
    _, first_idx, inv_weld = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    cube_verts = cube_pts_all[first_idx].copy()
    cube_faces = inv_weld[np.array(raw_tris, dtype=np.int32)].astype(np.int32)

    # Chamfer the 4 top edges (where z == +L and |x|==L or |y|==L) by 1 grid step (L/n)
    step = (2.0 * L) / n
    top_rim = (cube_verts[:, 2] > L - 1e-4) & (
        (np.abs(cube_verts[:, 0]) > L - 1e-4) | (np.abs(cube_verts[:, 1]) > L - 1e-4)
    )
    cube_verts[top_rim, 2] -= 0.55 * step
    cube_verts[top_rim & (np.abs(cube_verts[:, 0]) > L - 1e-4), 0] *= (L - 0.55 * step) / L
    cube_verts[top_rim & (np.abs(cube_verts[:, 1]) > L - 1e-4), 1] *= (L - 0.55 * step) / L

    # Identify true 90-deg cube edges (bottom + vertical edges before noise)
    cube_edges_raw, _, _ = _extract_interior_edge_graph(cube_faces, len(cube_verts))
    fn_clean, _ = _compute_face_normals_np(cube_verts, cube_faces)
    # Build face adjacency on clean cube to locate ground-truth 90-deg edges
    all_ce = np.vstack([cube_faces[:, [0, 1]], cube_faces[:, [1, 2]], cube_faces[:, [2, 0]]])
    cu = np.minimum(all_ce[:, 0], all_ce[:, 1]).astype(np.int64)
    cv = np.maximum(all_ce[:, 0], all_ce[:, 1]).astype(np.int64)
    ck = cu * len(cube_verts) + cv
    cfi = np.tile(np.arange(len(cube_faces), dtype=np.int32), 3)
    cord = np.argsort(ck, kind="mergesort")
    cks, cfs = ck[cord], cfi[cord]
    cuniq = np.r_[True, cks[1:] != cks[:-1]]
    cstarts = np.flatnonzero(cuniq)
    cube_fa = np.column_stack([cfs[cstarts], cfs[cstarts + 1]])
    clean_dih_deg = np.degrees(
        np.arccos(np.clip(np.sum(fn_clean[cube_fa[:, 0]] * fn_clean[cube_fa[:, 1]], axis=1), -1.0, 1.0))
    )
    gt_90_mask_cube = clean_dih_deg >= 75.0
    gt_flat_mask_cube = clean_dih_deg <= 5.0

    # Inject interior bumpy noise on smooth cube panels while keeping edge vertices subtly perturbed
    is_cube_crease_v = np.zeros(len(cube_verts), dtype=bool)
    crease_e = cube_edges_raw[clean_dih_deg >= 25.0]
    is_cube_crease_v[crease_e[:, 0]] = True
    is_cube_crease_v[crease_e[:, 1]] = True

    cube_noise = rng.normal(0.0, 0.0014, size=cube_verts.shape).astype(np.float32)
    cube_noise[is_cube_crease_v] *= 0.25
    cube_verts_noisy = cube_verts + cube_noise + cube_center[None, :]

    # --- Component 1: Noisy Open Curved Dome (initially INVERTED winding!) ---
    dome_center = np.array([-0.14, 0.16, 0.98], dtype=np.float32)
    R_dome = 0.20
    n_lat, n_lon = 10, 28
    dome_verts_list = [[0.0, 0.0, R_dome]]  # pole at idx 0
    for ilat in range(1, n_lat + 1):
        phi = (0.5 * math.pi) * (float(ilat) / float(n_lat)) * 0.92
        z_d = R_dome * math.cos(phi)
        r_d = R_dome * math.sin(phi)
        for ilon in range(n_lon):
            th = (2.0 * math.pi) * float(ilon) / float(n_lon)
            dome_verts_list.append([r_d * math.cos(th), r_d * math.sin(th), z_d])
    dome_verts = np.array(dome_verts_list, dtype=np.float32)

    dome_tris: list[list[int]] = []
    # Pole cap fan
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        dome_tris.append([0, 1 + j, 1 + jn])
    for ilat in range(1, n_lat):
        r0 = 1 + (ilat - 1) * n_lon
        r1 = 1 + ilat * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a, b = r0 + j, r0 + jn
            c, d = r1 + j, r1 + jn
            dome_tris.append([a, c, d])
            dome_tris.append([a, d, b])

    dome_faces_outward = np.array(dome_tris, dtype=np.int32)
    # Deliberately invert dome winding to test camera-verified outward orientation fix!
    dome_faces_inverted = dome_faces_outward[:, [0, 2, 1]].copy()

    dome_noise = rng.normal(0.0, 0.0009, size=dome_verts.shape).astype(np.float32)
    dome_verts_noisy = dome_verts + dome_noise + dome_center[None, :]

    # Combine Cube + Inverted Dome
    n_cv = len(cube_verts_noisy)
    verts_all = np.vstack([cube_verts_noisy, dome_verts_noisy]).astype(np.float32)
    faces_all = np.vstack([cube_faces, dome_faces_inverted + n_cv]).astype(np.int32)

    # Ground truth parts (YOLO-4: 1=dome, 2=+Z/top, 3=+X/+Y, 4=-X/-Y/-Z; FastSAM-7: 1=dome, 2..7=6 cube dirs)
    cube_fc_clean = cube_verts[cube_faces].mean(axis=1)
    abs_fc = np.abs(cube_fc_clean)
    dom_axis = np.argmax(abs_fc, axis=1)
    dom_sign = np.where(cube_fc_clean[np.arange(len(cube_faces)), dom_axis] >= 0.0, 1, -1)

    cube_fs = np.zeros(len(cube_faces), dtype=np.int32)
    for fi in range(len(cube_faces)):
        ax, sg = int(dom_axis[fi]), int(dom_sign[fi])
        if ax == 2 and sg > 0:
            cube_fs[fi] = 2
        elif ax == 0 and sg > 0:
            cube_fs[fi] = 3
        elif ax == 1 and sg > 0:
            cube_fs[fi] = 4
        elif ax == 0 and sg < 0:
            cube_fs[fi] = 5
        elif ax == 1 and sg < 0:
            cube_fs[fi] = 6
        else:
            cube_fs[fi] = 7

    cube_yolo = np.where(cube_fs == 2, 2, np.where(np.isin(cube_fs, [3, 4]), 3, 4)).astype(np.int32)
    gt_yolo4 = np.concatenate([cube_yolo, np.full(len(dome_faces_inverted), 1, dtype=np.int32)])
    gt_fastsam7 = np.concatenate([cube_fs, np.full(len(dome_faces_inverted), 1, dtype=np.int32)])

    # Sample synthetic surfels densely on each triangle
    fc_world = verts_all[faces_all].mean(axis=1).astype(np.float32)
    fn_world, _ = _compute_face_normals_np(verts_all, faces_all)
    n_rep = 3
    bary = rng.dirichlet([2.0, 2.0, 2.0], size=(len(faces_all) * n_rep,)).astype(np.float32)
    f_rep = np.repeat(np.arange(len(faces_all)), n_rep)
    s_xyz = (
        bary[:, 0:1] * verts_all[faces_all[f_rep, 0]]
        + bary[:, 1:2] * verts_all[faces_all[f_rep, 1]]
        + bary[:, 2:3] * verts_all[faces_all[f_rep, 2]]
    ).astype(np.float32)
    s_nrm = fn_world[f_rep].astype(np.float32)
    s_opac = np.full(len(s_xyz), 0.92, dtype=np.float32)
    # Give dome finer micro-splat scales (1.5 mm) and cube broader scales (5.5 mm)
    is_dome_s = f_rep >= len(cube_faces)
    s_scales = np.where(is_dome_s[:, None], 0.0015, 0.0055).repeat(3, axis=1).astype(np.float32)
    s_rgb = np.full((len(s_xyz), 3), 0.75, dtype=np.float32)
    s_z = np.zeros(len(s_xyz), dtype=np.float32)
    s_yolo = gt_yolo4[f_rep].astype(np.int32)
    s_fs = gt_fastsam7[f_rep].astype(np.int32)

    return {
        "verts": verts_all,
        "faces": faces_all,
        "n_cube_faces": len(cube_faces),
        "n_cube_edges": len(cube_edges_raw),
        "gt_90_mask_cube": gt_90_mask_cube,
        "gt_flat_mask_cube": gt_flat_mask_cube,
        "gt_yolo4": gt_yolo4,
        "gt_fastsam7": gt_fastsam7,
        "splat_xyz": s_xyz,
        "splat_normals": s_nrm,
        "splat_opac": s_opac,
        "splat_scales": s_scales,
        "splat_rgb": s_rgb,
        "splat_z": s_z,
        "splat_yolo": s_yolo,
        "splat_fastsam": s_fs,
        "fc_world": fc_world,
    }


def _run_self_test(device: str = "cuda") -> int:
    t0 = time.perf_counter()
    print("[M3 Self-Test] Building synthetic noisy chamfered-cube + inverted curved-dome...", flush=True)
    syn = _build_synthetic_chamfered_cube_and_dome()

    with tempfile.TemporaryDirectory(prefix="m3_selftest_") as tmp_str:
        tmp_dir = Path(tmp_str)
        m1_dir = tmp_dir / "m1_dca_surfels"
        m2_dir = tmp_dir / "m2_raw_mesh"
        m1_dir.mkdir(parents=True, exist_ok=True)
        m2_dir.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            m2_dir / "m2_raw_mesh.npz",
            verts=syn["verts"],
            faces=syn["faces"],
        )
        np.savez_compressed(
            m1_dir / "m1_dca_surfels.npz",
            xyz=syn["splat_xyz"],
            normals=syn["splat_normals"],
            opac=syn["splat_opac"],
            scales=syn["splat_scales"],
            rgb_sh0=syn["splat_rgb"],
            z_splat=syn["splat_z"],
            yolo_id=syn["splat_yolo"],
            fastsam_id=syn["splat_fastsam"],
        )

        report = run_stage_m3(tmp_dir, device=device)

        npz_path = Path(report["outputs"]["m3_mesh_before_after_npz"])
        assert npz_path.is_file(), "Missing m3_mesh_before_after.npz"
        assert Path(report["outputs"]["m3_report_json"]).is_file(), "Missing m3_report.json"

        with np.load(npz_path, allow_pickle=False) as out:
            req_keys = (
                "verts_before",
                "faces_before",
                "verts_after",
                "faces_after",
                "v_split",
                "n_split",
                "f_split",
                "face_normals_before",
                "face_normals_after",
                "edges",
                "z_edge",
                "face_crease",
                "face_part_yolo4",
                "face_part_fastsam7",
                "part_meta_yolo4_json",
                "part_meta_fastsam7_json",
            )
            for k in req_keys:
                assert k in out, f"Missing key in m3_mesh_before_after.npz: {k}"

            V = len(syn["verts"])
            F = len(syn["faces"])
            assert out["verts_before"].shape == (V, 3) and out["verts_before"].dtype == np.float32
            assert out["faces_before"].shape == (F, 3) and out["faces_before"].dtype == np.int32
            assert out["verts_after"].shape == (V, 3) and out["verts_after"].dtype == np.float32
            assert out["faces_after"].shape == (F, 3) and out["faces_after"].dtype == np.int32
            assert out["f_split"].shape == (F, 3) and out["f_split"].dtype == np.int32
            assert out["v_split"].shape[0] == out["n_split"].shape[0]
            assert out["v_split"].shape[0] > V, "Expected hard-edge split to duplicate crease corner vertices"
            assert out["face_normals_before"].shape == (F, 3)
            assert out["face_normals_after"].shape == (F, 3)
            assert out["face_crease"].shape == (F,) and out["face_crease"].dtype == np.float32
            assert out["face_part_yolo4"].shape == (F,) and out["face_part_yolo4"].dtype == np.int32
            assert out["face_part_fastsam7"].shape == (F,) and out["face_part_fastsam7"].dtype == np.int32

            n_sp = out["n_split"]
            n_sp_norms = np.linalg.norm(n_sp, axis=1)
            assert np.all(np.isfinite(n_sp)) and np.max(np.abs(n_sp_norms - 1.0)) < 1e-5

            z_edge = out["z_edge"]
            edges = out["edges"]
            # Edges belonging entirely to the cube component are the first n_cube_edges?
            # Verify directly via face_part / vertex range (< n_cube_verts)
            n_cube_f = syn["n_cube_faces"]
            faces_a = out["faces_after"]
            # Check 90-deg edge crease detection on cube
            # Map cube interior edges by vertex index < n_cube_verts
            v_after = out["verts_after"]
            _, fa_all, _ = _extract_interior_edge_graph(faces_a, len(v_after))
            assert len(edges) == len(fa_all)
            is_cube_e = (fa_all[:, 0] < n_cube_f) & (fa_all[:, 1] < n_cube_f)
            is_dome_e = (fa_all[:, 0] >= n_cube_f) & (fa_all[:, 1] >= n_cube_f)
            z_cube = z_edge[is_cube_e]
            z_dome = z_edge[is_dome_e]
            assert len(z_cube) == syn["n_cube_edges"]
            recall_90 = float(np.mean(z_cube[syn["gt_90_mask_cube"]] >= 0.50))
            false_pos_flat = float(np.mean(z_cube[syn["gt_flat_mask_cube"]] >= 0.50))
            false_pos_dome = float(np.mean(z_dome >= 0.50))

            acc_yolo4 = float(np.mean(out["face_part_yolo4"] == syn["gt_yolo4"]))
            acc_fs7 = float(np.mean(out["face_part_fastsam7"] == syn["gt_fastsam7"]))

            meta_y = json.loads(str(out["part_meta_yolo4_json"]))
            meta_f = json.loads(str(out["part_meta_fastsam7_json"]))
            assert sum(int(m["face_count"]) for m in meta_y) == F
            assert sum(int(m["face_count"]) for m in meta_f) == F

        assert report["dc_identity_error"] < 1e-10, f"DC error too high: {report['dc_identity_error']}"
        assert report["monotonic_descent_verified"], "Energy descent was not monotonic"
        assert len(report["energy_history"]) == 13, "Expected 12 outer iters + init energy"
        assert report["smooth_roughness_reduction_pct"] > 30.0, (
            f"Expected >30% roughness reduction, got {report['smooth_roughness_reduction_pct']}"
        )
        assert report["sharp_dihedral_after_deg"] >= 40.0, (
            f"Creases rounded excessively: {report['sharp_dihedral_after_deg']} deg"
        )
        assert report["winding_check"]["flipped_components"] >= 1, (
            "Expected inverted curved-dome component to be detected and flipped"
        )
        assert report["winding_check"]["mean_visible_dot"] > 0.50, (
            f"Unexpected winding mean dot: {report['winding_check']['mean_visible_dot']}"
        )
        assert report["taubin_max_displacement_mm"] <= 2.501, (
            f"Taubin clamp exceeded 2.5 mm: {report['taubin_max_displacement_mm']}"
        )
        assert report["peak_vram_mb"] < 2500.0, f"Peak VRAM exceeded 2.5 GB: {report['peak_vram_mb']}"
        assert recall_90 >= 0.90, f"90-deg edge crease recall too low: {recall_90:.3f}"
        assert false_pos_flat <= 0.05, f"False creases on flat panels too high: {false_pos_flat:.3f}"
        assert false_pos_dome <= 0.05, f"False creases on curved dome too high: {false_pos_dome:.3f}"
        assert acc_yolo4 >= 0.97, f"YOLO-4 transfer accuracy too low: {acc_yolo4:.3f}"
        assert acc_fs7 >= 0.97, f"FastSAM-7 transfer accuracy too low: {acc_fs7:.3f}"

        elapsed = time.perf_counter() - t0
        print(
            "[M3 Self-Test PASS] "
            f"total={elapsed:.2f}s | VRAM={report['peak_vram_mb']:.1f} MB | "
            f"DC_err={report['dc_identity_error']:.2e} | "
            f"E: {report['energy_history'][0]:.1f}->{report['energy_history'][-1]:.1f} | "
            f"smooth_red={report['smooth_roughness_reduction_pct']:.1f}% | "
            f"90deg_recall={recall_90*100:.1f}% | fp_dome={false_pos_dome*100:.1f}% | "
            f"flipped={report['winding_check']['flipped_components']} "
            f"(dot={report['winding_check']['mean_visible_dot']:.3f}) | "
            f"Vs={len(n_sp)}/{V} | acc_y4={acc_yolo4*100:.1f}% acc_fs7={acc_fs7*100:.1f}%",
            flush=True,
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage M3: Paper 3 Full-3D Normal-Crease DCA + Vertex Integration + Part Transfer."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Stage 5 pipeline output root")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device (cuda or cpu)")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic chamfered-cube + dome verification")
    args = parser.parse_args()

    if args.self_test:
        return _run_self_test(device=args.device)

    report = run_stage_m3(out_dir=args.out_dir, device=args.device)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
