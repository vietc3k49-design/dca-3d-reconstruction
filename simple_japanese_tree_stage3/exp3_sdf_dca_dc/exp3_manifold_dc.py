"""GPU-accelerated Manifold Dual Contouring with exact 2D saddle disambiguation
and batched GPU 3x3 SVD/eigh QEF solver.

100% pure mathematical geometry (PyTorch CUDA tensors + NumPy/SciPy). Zero ML.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import torch


# ---------------------------------------------------------------------------
# Cube topology tables (bit-indexed corners: c = dx | (dy << 1) | (dz << 2))
# ---------------------------------------------------------------------------
# 8 local corners (dx, dy, dz)
_CORNER_OFFSETS = np.array(
    [
        [0, 0, 0],  # 0
        [1, 0, 0],  # 1
        [0, 1, 0],  # 2
        [1, 1, 0],  # 3
        [0, 0, 1],  # 4
        [1, 0, 1],  # 5
        [0, 1, 1],  # 6
        [1, 1, 1],  # 7
    ],
    dtype=np.int32,
)

# 12 local edges (c0, c1):
#   X-edges: 0..3, Y-edges: 4..7, Z-edges: 8..11
_EDGE_CORNERS = np.array(
    [
        [0, 1],  # 0: X (dy=0, dz=0)
        [2, 3],  # 1: X (dy=1, dz=0)
        [4, 5],  # 2: X (dy=0, dz=1)
        [6, 7],  # 3: X (dy=1, dz=1)
        [0, 2],  # 4: Y (dx=0, dz=0)
        [1, 3],  # 5: Y (dx=1, dz=0)
        [4, 6],  # 6: Y (dx=0, dz=1)
        [5, 7],  # 7: Y (dx=1, dz=1)
        [0, 4],  # 8: Z (dx=0, dy=0)
        [1, 5],  # 9: Z (dx=1, dy=0)
        [2, 6],  # 10: Z (dx=0, dy=1)
        [3, 7],  # 11: Z (dx=1, dy=1)
    ],
    dtype=np.int32,
)

# 6 local faces in cyclic corner order (c00, c10, c11, c01).
# Adjacent faces (f=1 of cell C and f=0 of cell C+ex, etc.) have the EXACT SAME
# 4 global corners in the EXACT SAME cyclic order, guaranteeing bitwise-identical
# 2D saddle disambiguation across every shared cube face.
_FACE_CORNERS = np.array(
    [
        [0, 2, 6, 4],  # 0: X=0
        [1, 3, 7, 5],  # 1: X=1
        [0, 1, 5, 4],  # 2: Y=0
        [2, 3, 7, 6],  # 3: Y=1
        [0, 1, 3, 2],  # 4: Z=0
        [4, 5, 7, 6],  # 5: Z=1
    ],
    dtype=np.int32,
)

# 4 local edges around each face: e0=(c00,c10), e1=(c10,c11), e2=(c11,c01), e3=(c01,c00)
_FACE_EDGES = np.array(
    [
        [4, 10, 6, 8],   # 0: X=0
        [5, 11, 7, 9],   # 1: X=1
        [0, 9, 2, 8],    # 2: Y=0
        [1, 11, 3, 10],  # 3: Y=1
        [0, 5, 1, 4],    # 4: Z=0
        [2, 7, 3, 6],    # 5: Z=1
    ],
    dtype=np.int32,
)

# For each of the 12 local edges, the two local faces that contain it (slot 0, slot 1).
# Verified: every local edge 0..11 appears in exactly 2 faces of _FACE_EDGES.
_EDGE_TO_FACE_SLOT = np.array(
    [
        [2, 4],  # e0
        [3, 4],  # e1
        [2, 5],  # e2
        [3, 5],  # e3
        [0, 4],  # e4
        [1, 4],  # e5
        [0, 5],  # e6
        [1, 5],  # e7
        [0, 2],  # e8
        [1, 2],  # e9
        [0, 3],  # e10
        [1, 3],  # e11
    ],
    dtype=np.int32,
)

# 2D face edge-pairing lookup table for 4-bit corner inside pattern
# pat = b00 | (b10 << 1) | (b11 << 2) | (b01 << 3), where edges are:
#   0: (c00,c10), 1: (c10,c11), 2: (c11,c01), 3: (c01,c00).
# For non-saddle patterns with 2 active edges, stores (ea, eb) in 0..3; else (-1, -1).
_FACE_PAT_SINGLE_PAIR = np.array(
    [
        [-1, -1],  # 0:  0000 (0 edges)
        [0, 3],    # 1:  1000 (c00 in)
        [0, 1],    # 2:  0100 (c10 in)
        [1, 3],    # 3:  1100 (c00,c10 in)
        [1, 2],    # 4:  0010 (c11 in)
        [-1, -1],  # 5:  1010 (saddle: c00,c11 in)
        [0, 2],    # 6:  0110 (c10,c11 in)
        [2, 3],    # 7:  1110 (c01 out)
        [2, 3],    # 8:  0001 (c01 in)
        [0, 2],    # 9:  1001 (c00,c01 in)
        [-1, -1],  # 10: 0101 (saddle: c10,c01 in)
        [1, 2],    # 11: 1101 (c11 out)
        [1, 3],    # 12: 0011 (c11,c01 in)
        [0, 1],    # 13: 1011 (c10 out)
        [0, 3],    # 14: 0111 (c00 out)
        [-1, -1],  # 15: 1111 (0 edges)
    ],
    dtype=np.int8,
)


def _finite_diff_normals_at(
    phi: np.ndarray,
    idx_i: np.ndarray,
    idx_j: np.ndarray,
    idx_k: np.ndarray,
) -> np.ndarray:
    """Central finite-difference gradient of scalar grid phi at integer indices."""
    nx, ny, nz = phi.shape
    im = np.maximum(idx_i - 1, 0)
    ip = np.minimum(idx_i + 1, nx - 1)
    jm = np.maximum(idx_j - 1, 0)
    jp = np.minimum(idx_j + 1, ny - 1)
    km = np.maximum(idx_k - 1, 0)
    kp = np.minimum(idx_k + 1, nz - 1)

    gx = (phi[ip, idx_j, idx_k] - phi[im, idx_j, idx_k]) / np.maximum(ip - im, 1)
    gy = (phi[idx_i, jp, idx_k] - phi[idx_i, jm, idx_k]) / np.maximum(jp - jm, 1)
    gz = (phi[idx_i, idx_j, kp] - phi[idx_i, idx_j, km]) / np.maximum(kp - km, 1)
    return np.stack([gx, gy, gz], axis=-1).astype(np.float32, copy=False)


def _extract_axis_edges(
    axis: int,
    phi: np.ndarray,
    inside: np.ndarray,
    normals_grid: np.ndarray,
    origin: np.ndarray,
    voxel_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract all sign-changing edges along one grid axis (0=X, 1=Y, 2=Z).

    Returns:
      ijk: (E_a, 3) int32 lower-corner index of each edge
      pos: (E_a, 3) float32 world intersection point
      nrm: (E_a, 3) float32 unit outward Hermite normal
      p0_in: (E_a,) bool whether lower corner p0 is inside (phi < 0)
    """
    if axis == 0:
        sign_change = inside[:-1, :, :] != inside[1:, :, :]
        ei, ej, ek = np.nonzero(sign_change)
        i1, j1, k1 = ei + 1, ej, ek
    elif axis == 1:
        sign_change = inside[:, :-1, :] != inside[:, 1:, :]
        ei, ej, ek = np.nonzero(sign_change)
        i1, j1, k1 = ei, ej + 1, ek
    else:
        sign_change = inside[:, :, :-1] != inside[:, :, 1:]
        ei, ej, ek = np.nonzero(sign_change)
        i1, j1, k1 = ei, ej, ek + 1

    n_e = int(ei.shape[0])
    if n_e == 0:
        return (
            np.empty((0, 3), dtype=np.int32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0,), dtype=bool),
        )

    ei = ei.astype(np.int32, copy=False)
    ej = ej.astype(np.int32, copy=False)
    ek = ek.astype(np.int32, copy=False)
    i1 = i1.astype(np.int32, copy=False)
    j1 = j1.astype(np.int32, copy=False)
    k1 = k1.astype(np.int32, copy=False)

    phi0 = phi[ei, ej, ek].astype(np.float64)
    phi1 = phi[i1, j1, k1].astype(np.float64)
    # Guaranteed phi0 and phi1 have opposite signs relative to 0 (< 0 vs >= 0) -> denom != 0
    t = np.clip(-phi0 / (phi1 - phi0), 1e-4, 1.0 - 1e-4).astype(np.float32)

    ijk = np.stack([ei, ej, ek], axis=-1)
    pos = origin[None, :] + ijk.astype(np.float32) * float(voxel_size)
    pos[:, axis] += t * float(voxel_size)

    n0 = normals_grid[ei, ej, ek]
    n1 = normals_grid[i1, j1, k1]
    n_raw = (1.0 - t)[:, None] * n0 + t[:, None] * n1
    # Guard against NaN/Inf in input normals_grid
    bad_nf = ~np.all(np.isfinite(n_raw), axis=1)
    if np.any(bad_nf):
        n_raw[bad_nf] = 0.0

    norm = np.linalg.norm(n_raw, axis=1)
    need_fd = norm < 1e-5
    if np.any(need_fd):
        fd0 = _finite_diff_normals_at(phi, ei[need_fd], ej[need_fd], ek[need_fd])
        fd1 = _finite_diff_normals_at(phi, i1[need_fd], j1[need_fd], k1[need_fd])
        t_sub = t[need_fd][:, None]
        n_fd = (1.0 - t_sub) * fd0 + t_sub * fd1
        n_raw[need_fd] = n_fd
        norm = np.linalg.norm(n_raw, axis=1)

    p0_in = inside[ei, ej, ek]
    still_bad = norm < 1e-6
    if np.any(still_bad):
        fallback = np.zeros((int(still_bad.sum()), 3), dtype=np.float32)
        fallback[:, axis] = np.where(p0_in[still_bad], 1.0, -1.0)
        n_raw[still_bad] = fallback
        norm = np.linalg.norm(n_raw, axis=1)

    nrm = (n_raw / np.maximum(norm[:, None], 1e-12)).astype(np.float32, copy=False)
    return ijk, pos.astype(np.float32, copy=False), nrm, p0_in


def _face_saddle_pairs(
    v00: np.ndarray,
    v10: np.ndarray,
    v11: np.ndarray,
    v01: np.ndarray,
    b00: np.ndarray,
    b10: np.ndarray,
    b11: np.ndarray,
    b01: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact asymptotic decider on a batch of cube faces.

    Given corner scalar values (v00, v10, v11, v01) and inside masks (< 0) in cyclic
    order around a face with edges e0=(c00,c10), e1=(c10,c11), e2=(c11,c01), e3=(c01,c00):

    Returns:
      pat: (N,) uint8 4-bit pattern
      pair_a: (N, 2) int8 first contour edge pair (in 0..3) or (-1, -1)
      pair_b: (N, 2) int8 second contour edge pair (in 0..3, only for saddles) or (-1, -1)

    Asymptotic decider proof:
      Bilinear saddle value is f_saddle = (v00*v11 - v10*v01) / ((v00 + v11) - (v10 + v01)).
      - Pattern 5 (c00, c11 inside; c10, c01 outside): denom < 0 always.
        f_saddle < 0 (inside corners connected -> separate outside c10, c01 -> pairs (0,1),(2,3))
        iff (v00*v11 - v10*v01) > 0.
        f_saddle >= 0 (inside corners separated -> pairs (0,3),(1,2)) iff asym <= 0.
      - Pattern 10 (c10, c01 inside; c00, c11 outside): denom > 0 always.
        f_saddle < 0 (inside corners connected -> separate outside c00, c11 -> pairs (0,3),(1,2))
        iff (v00*v11 - v10*v01) < 0.
        f_saddle >= 0 (inside corners separated -> pairs (0,1),(2,3)) iff asym >= 0.
      This treats f_saddle == 0 as outside (>= 0), matching inside = (phi < 0.0), and is
      100% symmetric under cyclic rotation, face reversal, and sign-consistent across cells.
    """
    pat = (
        b00.astype(np.uint8)
        | (b10.astype(np.uint8) << 1)
        | (b11.astype(np.uint8) << 2)
        | (b01.astype(np.uint8) << 3)
    )
    n = pat.shape[0]
    pair_a = _FACE_PAT_SINGLE_PAIR[pat].copy()
    pair_b = np.full((n, 2), -1, dtype=np.int8)

    s5 = pat == 5
    if np.any(s5):
        asym = v00[s5].astype(np.float64) * v11[s5] - v10[s5].astype(np.float64) * v01[s5]
        # asym > 0 => f_saddle < 0 => (0,1) & (2,3); else (0,3) & (1,2)
        conn_in = asym > 0.0
        pa = np.where(conn_in[:, None], np.array([[0, 1]], dtype=np.int8), np.array([[0, 3]], dtype=np.int8))
        pb = np.where(conn_in[:, None], np.array([[2, 3]], dtype=np.int8), np.array([[1, 2]], dtype=np.int8))
        pair_a[s5] = pa
        pair_b[s5] = pb

    s10 = pat == 10
    if np.any(s10):
        asym = v00[s10].astype(np.float64) * v11[s10] - v10[s10].astype(np.float64) * v01[s10]
        # asym < 0 => f_saddle < 0 => (0,3) & (1,2); else (0,1) & (2,3)
        conn_in = asym < 0.0
        pa = np.where(conn_in[:, None], np.array([[0, 3]], dtype=np.int8), np.array([[0, 1]], dtype=np.int8))
        pb = np.where(conn_in[:, None], np.array([[1, 2]], dtype=np.int8), np.array([[2, 3]], dtype=np.int8))
        pair_a[s10] = pa
        pair_b[s10] = pb

    return pat, pair_a, pair_b


def _decompose_cell_cycles(
    cell_vals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Decompose every active cell's sign-changing edges into disjoint simple cycles.

    Args:
      cell_vals: (N_active, 8) float32 SDF values at the 8 corners of each active cell.

    Returns:
      edge_vid: (N_active, 12) int32 global vertex ID per active local edge (-1 if inactive)
      vert_cell_idx: (V_cell,) int32 active-cell index owning each vertex
      n_cycles_per_cell: (N_active,) int8 number of cycles (emitted vertices) in each cell
      v_cell: int total number of cell-cycle vertices emitted
    """
    n_active = cell_vals.shape[0]
    b = cell_vals < 0.0

    # Active local edges per cell: (N_active, 12)
    edge_active = b[:, _EDGE_CORNERS[:, 0]] != b[:, _EDGE_CORNERS[:, 1]]

    # Each local edge belongs to exactly 2 faces; store its 2 cycle neighbors (nbr0, nbr1)
    nbr0 = np.full((n_active, 12), -1, dtype=np.int8)
    nbr1 = np.full((n_active, 12), -1, dtype=np.int8)

    # Precompute which slot (0 or 1) each face f occupies for each of its 4 edges
    for f in range(6):
        fc = _FACE_CORNERS[f]
        fe = _FACE_EDGES[f]
        _, pair_a, pair_b = _face_saddle_pairs(
            cell_vals[:, fc[0]],
            cell_vals[:, fc[1]],
            cell_vals[:, fc[2]],
            cell_vals[:, fc[3]],
            b[:, fc[0]],
            b[:, fc[1]],
            b[:, fc[2]],
            b[:, fc[3]],
        )

        # Write both pairs into the edge's face slot (slot 0 if _EDGE_TO_FACE_SLOT[le, 0] == f else 1)
        for pair in (pair_a, pair_b):
            valid = pair[:, 0] >= 0
            if not np.any(valid):
                continue
            rows = np.nonzero(valid)[0]
            ea_local = fe[pair[rows, 0]]
            eb_local = fe[pair[rows, 1]]

            slot_a = (_EDGE_TO_FACE_SLOT[ea_local, 1] == f)
            slot_b = (_EDGE_TO_FACE_SLOT[eb_local, 1] == f)

            m_a0 = ~slot_a
            if np.any(m_a0):
                nbr0[rows[m_a0], ea_local[m_a0]] = eb_local[m_a0].astype(np.int8)
            if np.any(slot_a):
                nbr1[rows[slot_a], ea_local[slot_a]] = eb_local[slot_a].astype(np.int8)

            m_b0 = ~slot_b
            if np.any(m_b0):
                nbr0[rows[m_b0], eb_local[m_b0]] = ea_local[m_b0].astype(np.int8)
            if np.any(slot_b):
                nbr1[rows[slot_b], eb_local[slot_b]] = ea_local[slot_b].astype(np.int8)

    # Vectorized connected components on the 12-node degree-2 cycle graph.
    # Max cycle length <= 12 -> graph diameter <= 6 -> 6 rounds guaranteed exact.
    comp = np.where(edge_active, np.arange(12, dtype=np.int8)[None, :], np.int8(12))
    n0_safe = np.maximum(nbr0, 0)
    n1_safe = np.maximum(nbr1, 0)
    for _ in range(6):
        c0 = np.where(edge_active, np.take_along_axis(comp, n0_safe, axis=1), np.int8(12))
        c1 = np.where(edge_active, np.take_along_axis(comp, n1_safe, axis=1), np.int8(12))
        comp = np.minimum(comp, np.minimum(c0, c1))

    is_root = edge_active & (comp == np.arange(12, dtype=np.int8)[None, :])
    n_cycles_per_cell = is_root.sum(axis=1, dtype=np.int8)

    root_cell_idx, root_local_edge = np.nonzero(is_root)
    v_cell = int(root_cell_idx.shape[0])

    root_to_vid = np.full((n_active, 12), -1, dtype=np.int32)
    root_to_vid[root_cell_idx, root_local_edge] = np.arange(v_cell, dtype=np.int32)
    edge_vid = np.where(
        edge_active,
        np.take_along_axis(root_to_vid, np.minimum(comp, 11), axis=1),
        np.int32(-1),
    )

    return edge_vid, root_cell_idx.astype(np.int32, copy=False), n_cycles_per_cell, v_cell


def _solve_batched_qef_gpu(
    v_cell: int,
    inc_vid: np.ndarray,
    inc_eid: np.ndarray,
    edge_pos: np.ndarray,
    edge_nrm: np.ndarray,
    vert_cell_ijk: np.ndarray,
    origin: np.ndarray,
    voxel_size: float,
    device: torch.device,
    qef_lambda_mass: float,
    svd_rel_tol: float,
    cell_clamp_pad: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Batched GPU 3x3 SVD/eigh QEF solver with rank truncation and cell clamping.

    Returns:
      verts: (v_cell, 3) float32 world vertex positions
      vert_nrm: (v_cell, 3) float32 unit average Hermite normal per vertex
      cell_ranks: (v_cell,) int8 SVD rank (1=plane, 2=crease, 3=corner)
      qef_s: float wall time in seconds
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    if v_cell == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0,), dtype=np.int8),
            0.0,
        )

    # Transfer compact incidence and edge tables to device
    vid_t = torch.from_numpy(inc_vid).to(device=device, dtype=torch.long)
    eid_t = torch.from_numpy(inc_eid).to(device=device, dtype=torch.long)
    pos_t = torch.from_numpy(edge_pos).to(device=device, dtype=torch.float64)
    nrm_t = torch.from_numpy(edge_nrm).to(device=device, dtype=torch.float64)

    # 1) Accumulate edge count, centroid p_mean, and average normal n_mean per vertex
    counts = torch.zeros(v_cell, device=device, dtype=torch.float64)
    counts.index_add_(0, vid_t, torch.ones(vid_t.shape[0], device=device, dtype=torch.float64))
    counts_safe = counts.clamp_min(1.0)

    p_sum = torch.zeros((v_cell, 3), device=device, dtype=torch.float64)
    p_sum.index_add_(0, vid_t, pos_t[eid_t])
    p_mean = p_sum / counts_safe[:, None]

    n_sum = torch.zeros((v_cell, 3), device=device, dtype=torch.float64)
    n_sum.index_add_(0, vid_t, nrm_t[eid_t])
    n_sum_norm = torch.linalg.norm(n_sum, dim=1, keepdim=True)
    vert_nrm_t = torch.where(
        n_sum_norm > 1e-8,
        n_sum / n_sum_norm.clamp_min(1e-12),
        torch.tensor([0.0, 0.0, 1.0], device=device, dtype=torch.float64),
    )

    # 2) Build centered 3x3 normal equations:
    #      ATA = sum_m n_m n_m^T   (symmetric PSD, eigenvalues = sigma_i^2)
    #      ATb = sum_m n_m (n_m . (p_m - p_mean))
    #    Chunk incidence accumulation so VRAM stays low even for large meshes.
    ata = torch.zeros((v_cell, 9), device=device, dtype=torch.float64)
    atb = torch.zeros((v_cell, 3), device=device, dtype=torch.float64)

    inc_n = int(vid_t.shape[0])
    inc_chunk = 524288
    for s in range(0, inc_n, inc_chunk):
        e = min(s + inc_chunk, inc_n)
        v_c = vid_t[s:e]
        e_c = eid_t[s:e]
        nm = nrm_t[e_c]                            # (B, 3)
        dp = pos_t[e_c] - p_mean[v_c]              # (B, 3)
        ndp = (nm * dp).sum(dim=1, keepdim=True)   # (B, 1)
        atb.index_add_(0, v_c, nm * ndp)
        ata.index_add_(0, v_c, (nm[:, :, None] * nm[:, None, :]).reshape(-1, 9))

    ata_mat = ata.reshape(v_cell, 3, 3)
    # Symmetrize explicitly
    ata_mat = 0.5 * (ata_mat + ata_mat.transpose(1, 2))

    # 3) Batched 3x3 symmetric eigendecomposition (exact SVD of A since ATA = V Sigma^2 V^T)
    dx = torch.zeros((v_cell, 3), device=device, dtype=torch.float64)
    ranks = torch.ones(v_cell, device=device, dtype=torch.int8)

    solve_chunk = 262144
    lam = float(max(qef_lambda_mass, 0.0))
    rel_tol = float(max(svd_rel_tol, 0.0))

    for s in range(0, v_cell, solve_chunk):
        e = min(s + solve_chunk, v_cell)
        evals, evecs = torch.linalg.eigh(ata_mat[s:e])  # ascending: (B, 3), (B, 3, 3)
        evals = evals.clamp_min(0.0)
        sigmas = torch.sqrt(evals)
        sigma_max = sigmas[:, 2:3]  # largest singular value

        # Truncate singular values below svd_rel_tol * sigma_max or 1e-4
        keep = (sigmas >= (rel_tol * sigma_max)) & (sigmas > 1e-4)
        # Active subspace Tikhonov-damped pseudoinverse:
        #   dx = sum_{i in keep} (v_i^T (A^T b)) / (sigma_i^2 + lambda_mass) * v_i
        inv_eig = torch.where(keep, 1.0 / (evals + lam).clamp_min(1e-12), torch.zeros_like(evals))

        # Project ATb into eigenbasis, scale by inv_eig, project back
        rhs_proj = torch.bmm(evecs.transpose(1, 2), atb[s:e, :, None]).squeeze(-1)  # (B, 3)
        dx[s:e] = torch.bmm(evecs, (rhs_proj * inv_eig)[:, :, None]).squeeze(-1)
        ranks[s:e] = keep.sum(dim=1).clamp(1, 3).to(torch.int8)

    # 4) Clamp vertex positions to [cell_min - pad*h, cell_max + pad*h]
    origin_t = torch.from_numpy(origin.astype(np.float64)).to(device=device)
    ijk_t = torch.from_numpy(vert_cell_ijk).to(device=device, dtype=torch.float64)
    h = float(voxel_size)
    pad = float(cell_clamp_pad)
    cell_min = origin_t[None, :] + (ijk_t - pad) * h
    cell_max = origin_t[None, :] + (ijk_t + 1.0 + pad) * h

    verts_t = torch.clamp(p_mean + dx, min=cell_min, max=cell_max)

    verts_np = verts_t.to(dtype=torch.float32).cpu().numpy()
    vert_nrm_np = vert_nrm_t.to(dtype=torch.float32).cpu().numpy()
    ranks_np = ranks.cpu().numpy()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    qef_s = time.perf_counter() - t0
    return verts_np, vert_nrm_np, ranks_np, qef_s


def _tri_quality(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute cross product vector and scale-invariant mean-ratio triangle quality in [0, 1]."""
    e01 = p1 - p0
    e12 = p2 - p1
    e20 = p0 - p2
    cross = np.cross(e01, p2 - p0)
    cross_norm = np.linalg.norm(cross, axis=1)
    denom = (e01 * e01).sum(axis=1) + (e12 * e12).sum(axis=1) + (e20 * e20).sum(axis=1) + 1e-18
    # 2*sqrt(3) * ||cross|| / sum(edge_len^2) == 1.0 for equilateral triangle
    quality = (3.4641016151377544 * cross_norm) / denom
    return cross, quality


def _resolve_double_visited_faces(
    quad_vids: np.ndarray,
    q_active: np.ndarray,
    q_local_edge: np.ndarray,
    active_ijk: np.ndarray,
    cell_vals: np.ndarray,
    vert_cell_idx: np.ndarray,
    edge_pos: np.ndarray,
    edge_nrm: np.ndarray,
    verts: np.ndarray,
    vert_nrm: np.ndarray,
    cell_ranks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Detect and resolve any double-visited saddle face (4-incident dual edge).

    When a single cell cycle visits an alternating saddle face twice AND the
    neighboring cell's cycle also visits both segments on that same face, the
    two distinct contour segments S_a, S_b would share the same vertex pair
    {v0, v1}, creating a 4-incident non-manifold edge.

    We detect all such colliding boundary pairs (multiplicity > 2), split each
    segment S_a, S_b with a distinct face midpoint vertex v_Fa, v_Fb on the
    exact contour, and return a (E_total, 4) subdivision map `subdiv_mid`
    (-1 where no split needed, or >= v_cell for the inserted face vertex).
    """
    e_total = quad_vids.shape[0]
    v_cell = verts.shape[0]
    subdiv_mid = np.full((e_total, 4), -1, dtype=np.int32)
    if e_total == 0:
        return subdiv_mid, verts, vert_nrm, cell_ranks, np.zeros(0, dtype=bool)

    v_next = np.roll(quad_vids, -1, axis=1)
    u = np.minimum(quad_vids, v_next)
    w = np.maximum(quad_vids, v_next)
    keys = u.astype(np.int64) * np.int64(v_cell) + w.astype(np.int64)
    flat_keys = keys.ravel()

    order = np.argsort(flat_keys, kind="mergesort")
    sorted_keys = flat_keys[order]
    # Find run boundaries
    diff = np.empty(sorted_keys.shape[0] + 1, dtype=bool)
    diff[0] = True
    diff[-1] = True
    diff[1:-1] = sorted_keys[1:] != sorted_keys[:-1]
    run_starts = np.nonzero(diff)[0]
    run_lengths = run_starts[1:] - run_starts[:-1]

    multi_runs = np.nonzero(run_lengths > 2)[0]
    if multi_runs.shape[0] == 0:
        return subdiv_mid, verts, vert_nrm, cell_ranks, np.zeros(e_total, dtype=bool)

    extra_verts: list[np.ndarray] = []
    extra_nrms: list[np.ndarray] = []
    extra_ranks: list[int] = []
    next_vid = v_cell

    for r_idx in multi_runs:
        s0 = int(run_starts[r_idx])
        s1 = int(run_starts[r_idx + 1])
        slots = order[s0:s1]
        slot_e = slots // 4
        slot_r = slots % 4

        # Endpoints of this colliding dual edge
        e0_sample = int(slot_e[0])
        r0_sample = int(slot_r[0])
        v_a = int(quad_vids[e0_sample, r0_sample])
        v_b = int(quad_vids[e0_sample, (r0_sample + 1) % 4])
        v_lo, v_hi = (v_a, v_b) if v_a < v_b else (v_b, v_a)

        ca = int(vert_cell_idx[v_lo])
        cb = int(vert_cell_idx[v_hi])
        delta = active_ijk[cb] - active_ijk[ca]
        # Identify which local face f in 0..5 of cell ca faces cell cb
        if delta[0] == -1:
            f = 0
        elif delta[0] == 1:
            f = 1
        elif delta[1] == -1:
            f = 2
        elif delta[1] == 1:
            f = 3
        elif delta[2] == -1:
            f = 4
        else:
            f = 5

        fc = _FACE_CORNERS[f]
        fe = _FACE_EDGES[f]
        cv = cell_vals[ca : ca + 1, fc]
        cb_mask = cv < 0.0
        _, pa, pb = _face_saddle_pairs(
            cv[:, 0], cv[:, 1], cv[:, 2], cv[:, 3],
            cb_mask[:, 0], cb_mask[:, 1], cb_mask[:, 2], cb_mask[:, 3],
        )
        seg0_edges = {int(fe[pa[0, 0]]), int(fe[pa[0, 1]])}
        seg1_edges = {int(fe[pb[0, 0]]), int(fe[pb[0, 1]])}

        seg_slots: list[list[tuple[int, int]]] = [[], []]
        for se, sr in zip(slot_e, slot_r):
            se_i = int(se)
            sr_i = int(sr)
            # Local edge in cell ca
            if int(quad_vids[se_i, sr_i]) == v_lo:
                le_in_ca = int(q_local_edge[se_i, sr_i])
            else:
                le_in_ca = int(q_local_edge[se_i, (sr_i + 1) % 4])
            if le_in_ca in seg0_edges:
                seg_slots[0].append((se_i, sr_i))
            elif le_in_ca in seg1_edges:
                seg_slots[1].append((se_i, sr_i))
            else:
                raise RuntimeError("Internal topology invariant failed during saddle face split.")

        for grp in seg_slots:
            if not grp:
                continue
            grp_eids = [g[0] for g in grp]
            pos_mid = edge_pos[grp_eids].mean(axis=0).astype(np.float32)
            nrm_mid = edge_nrm[grp_eids].sum(axis=0).astype(np.float32)
            nrm_len = float(np.linalg.norm(nrm_mid))
            if nrm_len > 1e-6:
                nrm_mid /= nrm_len
            else:
                nrm_mid = edge_nrm[grp_eids[0]]

            fid = next_vid
            next_vid += 1
            extra_verts.append(pos_mid)
            extra_nrms.append(nrm_mid)
            extra_ranks.append(1)
            for se_i, sr_i in grp:
                subdiv_mid[se_i, sr_i] = fid

    verts_out = np.concatenate([verts, np.stack(extra_verts, axis=0)], axis=0)
    vert_nrm_out = np.concatenate([vert_nrm, np.stack(extra_nrms, axis=0)], axis=0)
    ranks_out = np.concatenate([cell_ranks, np.array(extra_ranks, dtype=np.int8)], axis=0)
    is_poly = np.any(subdiv_mid >= 0, axis=1)
    return subdiv_mid, verts_out, vert_nrm_out, ranks_out, is_poly


def _compute_mesh_topology_stats(
    n_verts: int,
    faces: np.ndarray,
) -> tuple[int, int, int, bool, float]:
    """Compute exact open_edges, non_manifold_edges, n_components, watertight, genus_est."""
    n_faces = int(faces.shape[0])
    if n_faces == 0 or n_verts == 0:
        return 0, 0, 0, False, 0.0

    e0 = faces[:, [0, 1]]
    e1 = faces[:, [1, 2]]
    e2 = faces[:, [2, 0]]
    all_e = np.concatenate([e0, e1, e2], axis=0)
    u = np.minimum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    v = np.maximum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    edge_keys = u * np.int64(n_verts) + v

    uniq_keys, counts = np.unique(edge_keys, return_counts=True)
    n_unique_edges = int(uniq_keys.shape[0])
    open_edges = int(np.count_nonzero(counts == 1))
    non_manifold_edges = int(np.count_nonzero(counts > 2))

    # Connected components via vertex adjacency on unique undirected edges
    eu = (uniq_keys // np.int64(n_verts)).astype(np.int32)
    ev = (uniq_keys % np.int64(n_verts)).astype(np.int32)
    rows = np.concatenate([eu, ev])
    cols = np.concatenate([ev, eu])
    data = np.ones(rows.shape[0], dtype=np.int8)
    adj = csr_matrix((data, (rows, cols)), shape=(n_verts, n_verts))
    n_components, _ = connected_components(adj, directed=False, return_labels=True)
    n_components = int(n_components)

    watertight = bool(n_faces > 0 and open_edges == 0 and non_manifold_edges == 0)
    # Euler characteristic: chi = V - E + F = 2*C - 2*g  =>  g = C - (V - E + F) / 2
    chi = n_verts - n_unique_edges + n_faces
    genus_est = float(n_components - 0.5 * chi)
    return open_edges, non_manifold_edges, n_components, watertight, genus_est


def extract_manifold_dual_contouring(
    phi: np.ndarray,
    normals_grid: np.ndarray,
    origin: np.ndarray,
    voxel_size: float,
    device: torch.device | str = "cuda",
    qef_lambda_mass: float = 0.025,
    svd_rel_tol: float = 0.10,
    cell_clamp_pad: float = 0.0,
    crease_angle_deg: float = 30.0,
) -> dict[str, Any]:
    """Extract a guaranteed 0/0 watertight 2-manifold triangle mesh via GPU Manifold DC.

    Args:
      phi: (nx, ny, nz) float32 scalar SDF (< 0 inside, >= 0 outside).
      normals_grid: (nx, ny, nz, 3) float32 unit outward normals (from DCA).
      origin: (3,) float32 world coordinate of grid index (0, 0, 0).
      voxel_size: grid spacing h > 0.
      device: torch device or string ("cuda" or "cpu").
      qef_lambda_mass: Tikhonov mass-point regularization weight on active SVD subspace.
      svd_rel_tol: relative singular-value truncation threshold for QEF rank estimation.
      cell_clamp_pad: extra cell bounding-box clamping padding in voxel units (0.0 = strict cell).
      crease_angle_deg: angle threshold (degrees) for crease-preserving DCA face normals.

    Returns:
      dict with keys: verts, faces, dca_face_normals, cell_ranks, stats.
    """
    t_start = time.perf_counter()

    phi_in = np.asarray(phi, dtype=np.float32)
    if phi_in.ndim != 3:
        raise ValueError(f"phi must be 3D (nx, ny, nz), got shape {phi_in.shape}")
    nx, ny, nz = phi_in.shape
    if nx < 3 or ny < 3 or nz < 3:
        raise ValueError(f"phi grid must be at least 3x3x3, got {phi_in.shape}")

    normals_in = np.asarray(normals_grid, dtype=np.float32)
    if normals_in.shape != (nx, ny, nz, 3):
        raise ValueError(f"normals_grid must have shape {(nx, ny, nz, 3)}, got {normals_in.shape}")

    origin_arr = np.asarray(origin, dtype=np.float32).reshape(3)
    h = float(voxel_size)
    if h <= 0.0:
        raise ValueError(f"voxel_size must be positive, got {voxel_size}")

    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        torch_device = torch.device("cpu")

    # 1) Sign grid with guaranteed outside (+eps) outer 1-voxel boundary on a safe copy
    phi_work = np.array(phi_in, dtype=np.float32, copy=True)
    # Replace NaNs with positive outside value
    if not np.all(np.isfinite(phi_work)):
        phi_work = np.where(np.isfinite(phi_work), phi_work, 1.0).astype(np.float32, copy=False)

    border_eps = np.float32(1e-5)
    phi_work[0, :, :] = np.where(phi_work[0, :, :] <= 0.0, border_eps, phi_work[0, :, :])
    phi_work[-1, :, :] = np.where(phi_work[-1, :, :] <= 0.0, border_eps, phi_work[-1, :, :])
    phi_work[:, 0, :] = np.where(phi_work[:, 0, :] <= 0.0, border_eps, phi_work[:, 0, :])
    phi_work[:, -1, :] = np.where(phi_work[:, -1, :] <= 0.0, border_eps, phi_work[:, -1, :])
    phi_work[:, :, 0] = np.where(phi_work[:, :, 0] <= 0.0, border_eps, phi_work[:, :, 0])
    phi_work[:, :, -1] = np.where(phi_work[:, :, -1] <= 0.0, border_eps, phi_work[:, :, -1])

    inside = phi_work < 0.0
    cx, cy, cz = nx - 1, ny - 1, nz - 1

    # 2) Find active cells (0 < mask < 255)
    cell_mask = (
        inside[:-1, :-1, :-1].astype(np.uint8)
        | (inside[1:, :-1, :-1].astype(np.uint8) << 1)
        | (inside[:-1, 1:, :-1].astype(np.uint8) << 2)
        | (inside[1:, 1:, :-1].astype(np.uint8) << 3)
        | (inside[:-1, :-1, 1:].astype(np.uint8) << 4)
        | (inside[1:, :-1, 1:].astype(np.uint8) << 5)
        | (inside[:-1, 1:, 1:].astype(np.uint8) << 6)
        | (inside[1:, 1:, 1:].astype(np.uint8) << 7)
    )
    active_ijk = np.argwhere((cell_mask != 0) & (cell_mask != 255)).astype(np.int32, copy=False)
    n_active = int(active_ijk.shape[0])

    if n_active == 0:
        dc_total_s = time.perf_counter() - t_start
        return {
            "verts": np.empty((0, 3), dtype=np.float32),
            "faces": np.empty((0, 3), dtype=np.int32),
            "dca_face_normals": np.empty((0, 3), dtype=np.float32),
            "cell_ranks": np.empty((0,), dtype=np.int8),
            "stats": {
                "V": 0,
                "F": 0,
                "active_cells": 0,
                "emitted_verts": 0,
                "split_cells": 0,
                "sign_edges": 0,
                "qef_s": 0.0,
                "dc_total_s": float(dc_total_s),
                "open_edges": 0,
                "non_manifold_edges": 0,
                "n_components": 0,
                "watertight": False,
                "genus_est": 0.0,
                "rank1_verts": 0,
                "rank2_verts": 0,
                "rank3_verts": 0,
            },
        }

    # 3) Extract all sign-changing edges along X, Y, Z with exact Hermite (p, n)
    ex_ijk, ex_pos, ex_nrm, ex_in0 = _extract_axis_edges(0, phi_work, inside, normals_in, origin_arr, h)
    ey_ijk, ey_pos, ey_nrm, ey_in0 = _extract_axis_edges(1, phi_work, inside, normals_in, origin_arr, h)
    ez_ijk, ez_pos, ez_nrm, ez_in0 = _extract_axis_edges(2, phi_work, inside, normals_in, origin_arr, h)

    n_ex = int(ex_ijk.shape[0])
    n_ey = int(ey_ijk.shape[0])
    n_ez = int(ez_ijk.shape[0])
    e_total = n_ex + n_ey + n_ez

    edge_pos = np.concatenate([ex_pos, ey_pos, ez_pos], axis=0)
    edge_nrm = np.concatenate([ex_nrm, ey_nrm, ez_nrm], axis=0)

    # 4) Gather 8 corner values of every active cell & decompose into manifold edge cycles
    ai, aj, ak = active_ijk[:, 0], active_ijk[:, 1], active_ijk[:, 2]
    cell_vals = np.stack(
        [
            phi_work[ai, aj, ak],
            phi_work[ai + 1, aj, ak],
            phi_work[ai, aj + 1, ak],
            phi_work[ai + 1, aj + 1, ak],
            phi_work[ai, aj, ak + 1],
            phi_work[ai + 1, aj, ak + 1],
            phi_work[ai, aj + 1, ak + 1],
            phi_work[ai + 1, aj + 1, ak + 1],
        ],
        axis=1,
    )
    edge_vid, vert_cell_idx, n_cycles_per_cell, v_cell = _decompose_cell_cycles(cell_vals)
    split_cells = int(np.count_nonzero(n_cycles_per_cell > 1))

    # 5) Map each sign-changing grid edge to its 4 incident (active_cell, local_edge) in CCW outward order
    active_flat = (
        active_ijk[:, 0].astype(np.int64) * np.int64(cy) + active_ijk[:, 1].astype(np.int64)
    ) * np.int64(cz) + active_ijk[:, 2].astype(np.int64)

    q_active = np.empty((e_total, 4), dtype=np.int32)
    q_local_edge = np.empty((e_total, 4), dtype=np.int8)

    def _fill_axis_quads(
        offset: int,
        e_ijk: np.ndarray,
        p0_in: np.ndarray,
        cell_deltas: np.ndarray,
        local_edges_ccw: np.ndarray,
    ) -> None:
        m = int(e_ijk.shape[0])
        if m == 0:
            return
        # (m, 4, 3) incident cell coords in +axis CCW order (for p0 inside, p1 outside)
        c_ijk = e_ijk[:, None, :] + cell_deltas[None, :, :]
        c_flat = (
            c_ijk[:, :, 0].astype(np.int64) * np.int64(cy) + c_ijk[:, :, 1].astype(np.int64)
        ) * np.int64(cz) + c_ijk[:, :, 2].astype(np.int64)
        a_idx = np.searchsorted(active_flat, c_flat).astype(np.int32)
        le_idx = np.broadcast_to(local_edges_ccw[None, :], (m, 4)).copy()

        # If p0 is outside and p1 is inside (outward = -axis), reverse winding (0, 3, 2, 1)
        rev = ~p0_in
        if np.any(rev):
            a_idx[rev] = a_idx[rev][:, [0, 3, 2, 1]]
            le_idx[rev] = le_idx[rev][:, [0, 3, 2, 1]]

        q_active[offset : offset + m] = a_idx
        q_local_edge[offset : offset + m] = le_idx

    # Verified right-hand rule around +axis (p0 inside -> p1 outside):
    # X-edge (+X): (y-,z-)[e3] -> (y+,z-)[e2] -> (y+,z+)[e0] -> (y-,z+)[e1]
    _fill_axis_quads(
        0,
        ex_ijk,
        ex_in0,
        np.array([[0, -1, -1], [0, 0, -1], [0, 0, 0], [0, -1, 0]], dtype=np.int32),
        np.array([3, 2, 0, 1], dtype=np.int8),
    )
    # Y-edge (+Y): (x-,z-)[e7] -> (x-,z+)[e5] -> (x+,z+)[e4] -> (x+,z-)[e6]
    _fill_axis_quads(
        n_ex,
        ey_ijk,
        ey_in0,
        np.array([[-1, 0, -1], [-1, 0, 0], [0, 0, 0], [0, 0, -1]], dtype=np.int32),
        np.array([7, 5, 4, 6], dtype=np.int8),
    )
    # Z-edge (+Z): (x-,y-)[e11] -> (x+,y-)[e10] -> (x+,y+)[e8] -> (x-,y+)[e9]
    _fill_axis_quads(
        n_ex + n_ey,
        ez_ijk,
        ez_in0,
        np.array([[-1, -1, 0], [0, -1, 0], [0, 0, 0], [-1, 0, 0]], dtype=np.int32),
        np.array([11, 10, 8, 9], dtype=np.int8),
    )

    quad_vids = edge_vid[q_active, q_local_edge]  # (E_total, 4) int32

    # 6) Solve batched GPU 3x3 SVD/eigh QEF for all cell-cycle vertices
    inc_vid = quad_vids.ravel()
    inc_eid = np.repeat(np.arange(e_total, dtype=np.int32), 4)
    vert_cell_ijk = active_ijk[vert_cell_idx]

    verts, vert_nrm, cell_ranks, qef_s = _solve_batched_qef_gpu(
        v_cell=v_cell,
        inc_vid=inc_vid,
        inc_eid=inc_eid,
        edge_pos=edge_pos,
        edge_nrm=edge_nrm,
        vert_cell_ijk=vert_cell_ijk,
        origin=origin_arr,
        voxel_size=h,
        device=torch_device,
        qef_lambda_mass=qef_lambda_mass,
        svd_rel_tol=svd_rel_tol,
        cell_clamp_pad=cell_clamp_pad,
    )

    # 7) Resolve any double-visited saddle face (guarantees 0 non-manifold edges on ALL 3D fields)
    subdiv_mid, verts, vert_nrm, cell_ranks, is_poly = _resolve_double_visited_faces(
        quad_vids=quad_vids,
        q_active=q_active,
        q_local_edge=q_local_edge,
        active_ijk=active_ijk,
        cell_vals=cell_vals,
        vert_cell_idx=vert_cell_idx,
        edge_pos=edge_pos,
        edge_nrm=edge_nrm,
        verts=verts,
        vert_nrm=vert_nrm,
        cell_ranks=cell_ranks,
    )

    # 8) Triangulate regular quads (quality-optimal + crease-aligned diagonal split)
    #    and any subdivided saddle polygons (exact edge-crossing fan)
    reg_idx = np.nonzero(~is_poly)[0]
    poly_idx = np.nonzero(is_poly)[0]

    faces_parts: list[np.ndarray] = []
    face_eid_parts: list[np.ndarray] = []

    if reg_idx.shape[0] > 0:
        qv = quad_vids[reg_idx]  # (M, 4)
        p0 = verts[qv[:, 0]]
        p1 = verts[qv[:, 1]]
        p2 = verts[qv[:, 2]]
        p3 = verts[qv[:, 3]]

        cA1, qA1 = _tri_quality(p0, p1, p2)
        cA2, qA2 = _tri_quality(p0, p2, p3)
        cB1, qB1 = _tri_quality(p1, p2, p3)
        cB2, qB2 = _tri_quality(p1, p3, p0)

        # Exact quad vector area (identical for both splits)
        n_quad = cA1 + cA2
        okA = ((cA1 * n_quad).sum(axis=1) >= 0.0) & ((cA2 * n_quad).sum(axis=1) >= 0.0)
        okB = ((cB1 * n_quad).sum(axis=1) >= 0.0) & ((cB2 * n_quad).sum(axis=1) >= 0.0)

        min_qA = np.minimum(qA1, qA2)
        min_qB = np.minimum(qB1, qB2)

        # Default: pick split maximizing min(tri_quality_1, tri_quality_2) while preserving outward normal
        use_A = np.where(okA & (~okB), True, np.where(okB & (~okA), False, min_qA >= min_qB))

        # Feature-crease diagonal alignment: when opposite corners are sharp crease/corner
        # vertices (rank >= 2) while the other diagonal is smooth (rank == 1), split along
        # the crease diagonal if it stays outward and non-sliver.
        r0 = cell_ranks[qv[:, 0]] >= 2
        r1 = cell_ranks[qv[:, 1]] >= 2
        r2 = cell_ranks[qv[:, 2]] >= 2
        r3 = cell_ranks[qv[:, 3]] >= 2
        diag02_crease = (r0 & r2) & (~(r1 & r3))
        diag13_crease = (r1 & r3) & (~(r0 & r2))
        use_A = np.where(diag02_crease & okA & (min_qA > 0.05), True, use_A)
        use_A = np.where(diag13_crease & okB & (min_qB > 0.05), False, use_A)

        t1 = np.where(use_A[:, None], qv[:, [0, 1, 2]], qv[:, [1, 2, 3]])
        t2 = np.where(use_A[:, None], qv[:, [0, 2, 3]], qv[:, [1, 3, 0]])
        reg_faces = np.empty((reg_idx.shape[0] * 2, 3), dtype=np.int32)
        reg_faces[0::2] = t1
        reg_faces[1::2] = t2
        faces_parts.append(reg_faces)
        face_eid_parts.append(np.repeat(reg_idx.astype(np.int32), 2))

    if poly_idx.shape[0] > 0:
        center_verts = edge_pos[poly_idx].astype(np.float32, copy=False)
        center_nrms = edge_nrm[poly_idx].astype(np.float32, copy=False)
        center_ranks = np.ones(poly_idx.shape[0], dtype=np.int8)
        base_cid = int(verts.shape[0])

        verts = np.concatenate([verts, center_verts], axis=0)
        vert_nrm = np.concatenate([vert_nrm, center_nrms], axis=0)
        cell_ranks = np.concatenate([cell_ranks, center_ranks], axis=0)

        p_tris: list[tuple[int, int, int]] = []
        p_eids: list[int] = []
        for idx_local, eid_val in enumerate(poly_idx):
            eid_i = int(eid_val)
            cid = base_cid + idx_local
            qv_row = quad_vids[eid_i]
            sm_row = subdiv_mid[eid_i]
            ring: list[int] = []
            for side in range(4):
                ring.append(int(qv_row[side]))
                mid_v = int(sm_row[side])
                if mid_v >= 0:
                    ring.append(mid_v)
            m_ring = len(ring)
            for k in range(m_ring):
                p_tris.append((cid, ring[k], ring[(k + 1) % m_ring]))
                p_eids.append(eid_i)

        faces_parts.append(np.array(p_tris, dtype=np.int32))
        face_eid_parts.append(np.array(p_eids, dtype=np.int32))

    faces = np.concatenate(faces_parts, axis=0) if faces_parts else np.empty((0, 3), dtype=np.int32)
    face_eids = (
        np.concatenate(face_eid_parts, axis=0) if face_eid_parts else np.empty((0,), dtype=np.int32)
    )
    emitted_verts = int(verts.shape[0])

    # 9) Compact unused vertices (if any)
    if faces.shape[0] > 0:
        used_mask = np.zeros(emitted_verts, dtype=bool)
        used_mask[faces.ravel()] = True
        if not np.all(used_mask):
            remap = np.full(emitted_verts, -1, dtype=np.int32)
            remap[used_mask] = np.arange(int(used_mask.sum()), dtype=np.int32)
            verts = verts[used_mask]
            vert_nrm = vert_nrm[used_mask]
            cell_ranks = cell_ranks[used_mask]
            faces = remap[faces]

    # 10) Compute crease-respecting DCA face normals from originating Hermite edge normal
    #     and consistent QEF cell vertex normals (within crease_angle_deg)
    if faces.shape[0] > 0:
        cos_crease = float(np.cos(np.deg2rad(crease_angle_deg)))
        n_edge_f = edge_nrm[face_eids].astype(np.float32, copy=False)  # (F, 3)
        acc = n_edge_f.copy()
        for corner_k in range(3):
            vk = faces[:, corner_k]
            vn = vert_nrm[vk]
            dot_k = (vn * n_edge_f).sum(axis=1)
            # Only blend smooth/consistent vertex normals (never blur across sharp creases)
            w_k = np.where((dot_k >= cos_crease) & (cell_ranks[vk] == 1), 0.5, 0.0).astype(np.float32)
            acc += w_k[:, None] * vn

        acc_norm = np.linalg.norm(acc, axis=1)
        f_cross = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
        f_cross_norm = np.linalg.norm(f_cross, axis=1)
        n_geom = np.where(
            f_cross_norm[:, None] > 1e-12,
            f_cross / np.maximum(f_cross_norm[:, None], 1e-12),
            n_edge_f,
        )
        dca_face_normals = np.where(
            acc_norm[:, None] > 1e-6,
            acc / np.maximum(acc_norm[:, None], 1e-12),
            n_geom,
        ).astype(np.float32, copy=False)
    else:
        dca_face_normals = np.empty((0, 3), dtype=np.float32)

    # 11) Exact topology audit
    v_final = int(verts.shape[0])
    f_final = int(faces.shape[0])
    open_edges, non_manifold_edges, n_components, watertight, genus_est = _compute_mesh_topology_stats(
        v_final, faces
    )

    dc_total_s = time.perf_counter() - t_start
    stats = {
        "V": v_final,
        "F": f_final,
        "active_cells": n_active,
        "emitted_verts": emitted_verts,
        "split_cells": split_cells,
        "sign_edges": e_total,
        "qef_s": float(qef_s),
        "dc_total_s": float(dc_total_s),
        "open_edges": open_edges,
        "non_manifold_edges": non_manifold_edges,
        "n_components": n_components,
        "watertight": watertight,
        "genus_est": genus_est,
        "rank1_verts": int(np.count_nonzero(cell_ranks == 1)),
        "rank2_verts": int(np.count_nonzero(cell_ranks == 2)),
        "rank3_verts": int(np.count_nonzero(cell_ranks == 3)),
    }

    return {
        "verts": verts.astype(np.float32, copy=False),
        "faces": faces.astype(np.int32, copy=False),
        "dca_face_normals": dca_face_normals.astype(np.float32, copy=False),
        "cell_ranks": cell_ranks.astype(np.int8, copy=False),
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# Self-Test Suite (--self-test)
# ---------------------------------------------------------------------------
def _rotation_matrix_axis_angle(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    th = np.deg2rad(angle_deg)
    c, s = np.cos(th), np.sin(th)
    ux, uy, uz = a
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return (c * np.eye(3) + s * K + (1.0 - c) * np.outer(a, a)).astype(np.float64)


def _box_sdf_and_sharp_normals(
    pts: np.ndarray,
    center: np.ndarray,
    half_extents: np.ndarray,
    rot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact oriented box SDF and piecewise-constant sharp outward face normals."""
    q = (pts.astype(np.float64) - center[None, :]) @ rot  # world -> local (rot columns = local axes)
    abs_q = np.abs(q)
    d = abs_q - half_extents[None, :]
    outside_dist = np.linalg.norm(np.maximum(d, 0.0), axis=1)
    inside_dist = np.minimum(np.max(d, axis=1), 0.0)
    phi = (outside_dist + inside_dist).astype(np.float32)

    # Sharp piecewise-constant face normal: dominant face axis argmax(|q| - half)
    dom = np.argmax(d, axis=1)
    n_local = np.zeros_like(q)
    idx = np.arange(q.shape[0])
    sgn = np.where(q[idx, dom] >= 0.0, 1.0, -1.0)
    n_local[idx, dom] = sgn
    n_world = (n_local @ rot.T).astype(np.float32)
    return phi, n_world


def _mesh_signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    v0 = verts[faces[:, 0]].astype(np.float64)
    v1 = verts[faces[:, 1]].astype(np.float64)
    v2 = verts[faces[:, 2]].astype(np.float64)
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _max_dihedral_deg(verts: np.ndarray, faces: np.ndarray) -> float:
    n_v = int(verts.shape[0])
    f_cross = np.cross(
        verts[faces[:, 1]].astype(np.float64) - verts[faces[:, 0]].astype(np.float64),
        verts[faces[:, 2]].astype(np.float64) - verts[faces[:, 0]].astype(np.float64),
    )
    fn_norm = np.linalg.norm(f_cross, axis=1)
    valid_f = fn_norm > 1e-12
    fn = np.zeros_like(f_cross)
    fn[valid_f] = f_cross[valid_f] / fn_norm[valid_f, None]

    e0 = faces[:, [0, 1]]
    e1 = faces[:, [1, 2]]
    e2 = faces[:, [2, 0]]
    all_e = np.concatenate([e0, e1, e2], axis=0)
    f_ids = np.tile(np.arange(faces.shape[0], dtype=np.int32), 3)
    u = np.minimum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    v = np.maximum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    keys = u * np.int64(n_v) + v

    order = np.argsort(keys, kind="mergesort")
    sk = keys[order]
    sf = f_ids[order]
    # Pairs of adjacent triangles sharing each undirected edge
    pair_mask = sk[:-1] == sk[1:]
    f_a = sf[:-1][pair_mask]
    f_b = sf[1:][pair_mask]
    ok = valid_f[f_a] & valid_f[f_b]
    if not np.any(ok):
        return 0.0
    dots = np.clip((fn[f_a[ok]] * fn[f_b[ok]]).sum(axis=1), -1.0, 1.0)
    angles = np.rad2deg(np.arccos(dots))
    return float(np.max(angles))


def _check_oriented_edge_cancellation(n_verts: int, faces: np.ndarray) -> int:
    """Return number of undirected edges that do NOT have exactly 1 forward + 1 backward half-edge."""
    e0 = faces[:, [0, 1]]
    e1 = faces[:, [1, 2]]
    e2 = faces[:, [2, 0]]
    all_e = np.concatenate([e0, e1, e2], axis=0)
    a = all_e[:, 0].astype(np.int64)
    b = all_e[:, 1].astype(np.int64)
    u = np.minimum(a, b)
    v = np.maximum(a, b)
    sgn = np.where(a < b, 1, -1).astype(np.int32)
    keys = u * np.int64(n_verts) + v
    order = np.argsort(keys, kind="mergesort")
    sk = keys[order]
    ss = sgn[order]
    diff = np.empty(sk.shape[0] + 1, dtype=bool)
    diff[0] = True
    diff[-1] = True
    diff[1:-1] = sk[1:] != sk[:-1]
    starts = np.nonzero(diff)[0]
    lens = starts[1:] - starts[:-1]
    bad = int(np.count_nonzero(lens != 2))
    if bad > 0:
        return bad
    pair_sum = ss[starts[:-1]] + ss[starts[:-1] + 1]
    return int(np.count_nonzero(pair_sum != 0))


def _make_grid(n: int, lo: float = -1.0, hi: float = 1.0) -> tuple[np.ndarray, np.ndarray, float]:
    h = (hi - lo) / float(n - 1)
    origin = np.array([lo, lo, lo], dtype=np.float32)
    coords = lo + h * np.arange(n, dtype=np.float32)
    xx, yy, zz = np.meshgrid(coords, coords, coords, indexing="ij")
    pts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    return pts, origin, float(h)


def _run_self_test(device: str = "cuda") -> None:
    from scipy.ndimage import gaussian_filter

    print(f"=== exp3_manifold_dc.py --self-test (device={device}, cuda_avail={torch.cuda.is_available()}) ===")

    # ------------------------------------------------------------------
    # Test 1a: Axis-aligned cube (exact sharp normals)
    # ------------------------------------------------------------------
    n1 = 48
    pts, origin, h = _make_grid(n1, -1.0, 1.0)
    center = np.array([0.02, -0.015, 0.01], dtype=np.float64)
    half = np.array([0.51, 0.47, 0.53], dtype=np.float64)
    rot_id = np.eye(3, dtype=np.float64)
    phi_aa, nrm_aa = _box_sdf_and_sharp_normals(pts, center, half, rot_id)
    res_aa = extract_manifold_dual_contouring(
        phi_aa.reshape(n1, n1, n1),
        nrm_aa.reshape(n1, n1, n1, 3),
        origin,
        h,
        device=device,
    )
    st = res_aa["stats"]
    vol_aa = _mesh_signed_volume(res_aa["verts"], res_aa["faces"])
    max_dih_aa = _max_dihedral_deg(res_aa["verts"], res_aa["faces"])
    dist_aa, _ = _box_sdf_and_sharp_normals(res_aa["verts"], center, half, rot_id)
    p95_aa = float(np.percentile(np.abs(dist_aa), 95))
    bad_orient_aa = _check_oriented_edge_cancellation(st["V"], res_aa["faces"])
    print(
        f"[1a Axis-Aligned Cube] V={st['V']} F={st['F']} open={st['open_edges']} nm={st['non_manifold_edges']} "
        f"wt={st['watertight']} genus={st['genus_est']:.1f} comp={st['n_components']} "
        f"vol={vol_aa:.4f} max_dih={max_dih_aa:.2f}deg p95_err={p95_aa / h:.4f}*h "
        f"ranks=({st['rank1_verts']},{st['rank2_verts']},{st['rank3_verts']}) "
        f"qef={st['qef_s']*1e3:.1f}ms total={st['dc_total_s']*1e3:.1f}ms"
    )
    assert st["open_edges"] == 0 and st["non_manifold_edges"] == 0 and st["watertight"] is True
    assert bad_orient_aa == 0
    assert st["genus_est"] == 0.0 and st["n_components"] == 1
    assert vol_aa > 0.0
    assert max_dih_aa >= 85.0
    assert p95_aa < 0.12 * h

    # ------------------------------------------------------------------
    # Test 1b: 23-deg rotated cube (exact sharp normals)
    # ------------------------------------------------------------------
    rot_23 = _rotation_matrix_axis_angle(np.array([0.35, 0.72, 0.60]), 23.0)
    phi_rot, nrm_rot = _box_sdf_and_sharp_normals(pts, center, half, rot_23)
    res_rot = extract_manifold_dual_contouring(
        phi_rot.reshape(n1, n1, n1),
        nrm_rot.reshape(n1, n1, n1, 3),
        origin,
        h,
        device=device,
    )
    st = res_rot["stats"]
    vol_rot = _mesh_signed_volume(res_rot["verts"], res_rot["faces"])
    max_dih_rot = _max_dihedral_deg(res_rot["verts"], res_rot["faces"])
    dist_rot, _ = _box_sdf_and_sharp_normals(res_rot["verts"], center, half, rot_23)
    p95_rot = float(np.percentile(np.abs(dist_rot), 95))
    bad_orient_rot = _check_oriented_edge_cancellation(st["V"], res_rot["faces"])
    print(
        f"[1b 23-deg Rotated Cube] V={st['V']} F={st['F']} open={st['open_edges']} nm={st['non_manifold_edges']} "
        f"wt={st['watertight']} genus={st['genus_est']:.1f} comp={st['n_components']} "
        f"vol={vol_rot:.4f} max_dih={max_dih_rot:.2f}deg p95_err={p95_rot / h:.4f}*h "
        f"ranks=({st['rank1_verts']},{st['rank2_verts']},{st['rank3_verts']}) "
        f"qef={st['qef_s']*1e3:.1f}ms total={st['dc_total_s']*1e3:.1f}ms"
    )
    assert st["open_edges"] == 0 and st["non_manifold_edges"] == 0 and st["watertight"] is True
    assert bad_orient_rot == 0
    assert st["genus_est"] == 0.0 and st["n_components"] == 1
    assert vol_rot > 0.0
    assert max_dih_rot >= 85.0
    assert p95_rot < 0.12 * h

    # ------------------------------------------------------------------
    # Test 2a: Diagonally touching cubes (edge-touching + corner-touching saddles)
    # ------------------------------------------------------------------
    n2 = 24
    phi_diag = np.ones((n2, n2, n2), dtype=np.float32)
    # Two edge-touching cubes (exact tie asym==0 along shared edge)
    phi_diag[4:10, 4:10, 6:12] = -1.0
    phi_diag[10:16, 10:16, 6:12] = -1.0
    # Corner-touching cube + opposite-sign saddle pair (asym != 0)
    phi_diag[16:20, 16:20, 12:16] = -1.0
    phi_diag[10:14, 4:8, 12:16] = -1.3
    phi_diag[14:18, 8:12, 12:16] = -1.3
    gx, gy, gz = np.gradient(phi_diag)
    nrm_diag = np.stack([gx, gy, gz], axis=-1).astype(np.float32)
    nrm_diag /= np.maximum(np.linalg.norm(nrm_diag, axis=-1, keepdims=True), 1e-6)
    res_diag = extract_manifold_dual_contouring(
        phi_diag, nrm_diag, np.zeros(3, dtype=np.float32), 1.0 / n2, device=device
    )
    st = res_diag["stats"]
    bad_orient_diag = _check_oriented_edge_cancellation(st["V"], res_diag["faces"])
    vol_diag = _mesh_signed_volume(res_diag["verts"], res_diag["faces"])
    print(
        f"[2a Diagonally Touching Cubes] V={st['V']} F={st['F']} split_cells={st['split_cells']} "
        f"open={st['open_edges']} nm={st['non_manifold_edges']} wt={st['watertight']} "
        f"comp={st['n_components']} vol={vol_diag:.5f} "
        f"qef={st['qef_s']*1e3:.1f}ms total={st['dc_total_s']*1e3:.1f}ms"
    )
    assert st["open_edges"] == 0 and st["non_manifold_edges"] == 0 and st["watertight"] is True
    assert bad_orient_diag == 0
    assert st["split_cells"] > 0 and vol_diag > 0.0

    # ------------------------------------------------------------------
    # Test 2b: 64^3 random noisy SDF (hundreds of saddle ambiguities + double-visited faces)
    # ------------------------------------------------------------------
    n_noise = 64
    rng = np.random.default_rng(0)
    raw_noise = rng.standard_normal((n_noise, n_noise, n_noise)).astype(np.float32)
    smooth_noise = gaussian_filter(raw_noise, sigma=1.1).astype(np.float32)
    phi_noise = 0.65 * smooth_noise + 0.35 * raw_noise
    # Keep outer 2 voxels strictly positive
    phi_noise[:2, :, :] = 1.0
    phi_noise[-2:, :, :] = 1.0
    phi_noise[:, :2, :] = 1.0
    phi_noise[:, -2:, :] = 1.0
    phi_noise[:, :, :2] = 1.0
    phi_noise[:, :, -2:] = 1.0
    gx, gy, gz = np.gradient(phi_noise)
    nrm_noise = np.stack([gx, gy, gz], axis=-1).astype(np.float32)
    nrm_noise /= np.maximum(np.linalg.norm(nrm_noise, axis=-1, keepdims=True), 1e-6)
    res_noise = extract_manifold_dual_contouring(
        phi_noise, nrm_noise, np.array([-1.0, -1.0, -1.0], dtype=np.float32), 2.0 / (n_noise - 1), device=device
    )
    st = res_noise["stats"]
    bad_orient_noise = _check_oriented_edge_cancellation(st["V"], res_noise["faces"])
    print(
        f"[2b 64^3 Random Noisy SDF] V={st['V']} F={st['F']} active={st['active_cells']} "
        f"split_cells={st['split_cells']} open={st['open_edges']} nm={st['non_manifold_edges']} "
        f"wt={st['watertight']} comp={st['n_components']} genus={st['genus_est']:.1f} "
        f"qef={st['qef_s']*1e3:.1f}ms total={st['dc_total_s']*1e3:.1f}ms"
    )
    assert st["open_edges"] == 0 and st["non_manifold_edges"] == 0 and st["watertight"] is True
    assert bad_orient_noise == 0
    assert st["split_cells"] > 500

    # ------------------------------------------------------------------
    # Test 3: 3D Torus SDF (genus == 1.0)
    # ------------------------------------------------------------------
    n3 = 64
    pts3, origin3, h3 = _make_grid(n3, -1.0, 1.0)
    R_maj, r_min = 0.55, 0.22
    x3, y3, z3 = pts3[:, 0].astype(np.float64), pts3[:, 1].astype(np.float64), pts3[:, 2].astype(np.float64)
    rho = np.sqrt(x3 * x3 + y3 * y3)
    rho_safe = np.maximum(rho, 1e-12)
    q_tor = rho - R_maj
    d_tor = np.sqrt(q_tor * q_tor + z3 * z3)
    d_safe = np.maximum(d_tor, 1e-12)
    phi_tor = (d_tor - r_min).astype(np.float32).reshape(n3, n3, n3)
    nx_t = (q_tor / d_safe) * (x3 / rho_safe)
    ny_t = (q_tor / d_safe) * (y3 / rho_safe)
    nz_t = z3 / d_safe
    nrm_tor = np.stack([nx_t, ny_t, nz_t], axis=-1).astype(np.float32).reshape(n3, n3, n3, 3)

    res_tor = extract_manifold_dual_contouring(phi_tor, nrm_tor, origin3, h3, device=device)
    st = res_tor["stats"]
    vol_tor = _mesh_signed_volume(res_tor["verts"], res_tor["faces"])
    bad_orient_tor = _check_oriented_edge_cancellation(st["V"], res_tor["faces"])
    vx, vy, vz = res_tor["verts"][:, 0], res_tor["verts"][:, 1], res_tor["verts"][:, 2]
    tor_err = np.abs(np.sqrt((np.sqrt(vx * vx + vy * vy) - R_maj) ** 2 + vz * vz) - r_min)
    p95_tor = float(np.percentile(tor_err, 95))
    print(
        f"[3 Torus SDF 64^3] V={st['V']} F={st['F']} open={st['open_edges']} nm={st['non_manifold_edges']} "
        f"wt={st['watertight']} genus={st['genus_est']:.1f} comp={st['n_components']} "
        f"vol={vol_tor:.4f} (true={2 * np.pi**2 * R_maj * r_min**2:.4f}) p95_err={p95_tor / h3:.4f}*h "
        f"qef={st['qef_s']*1e3:.1f}ms total={st['dc_total_s']*1e3:.1f}ms"
    )
    assert st["open_edges"] == 0 and st["non_manifold_edges"] == 0 and st["watertight"] is True
    assert bad_orient_tor == 0
    assert st["genus_est"] == 1.0 and st["n_components"] == 1
    assert vol_tor > 0.0
    assert p95_tor < 0.05 * h3

    print("SELF_TEST_PASS True")


def main() -> int:
    parser = argparse.ArgumentParser(description="GPU Manifold Dual Contouring")
    parser.add_argument("--self-test", action="store_true", help="Run mandatory geometric & topology self-tests")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device (cuda or cpu)")
    args = parser.parse_args()
    if args.self_test:
        _run_self_test(device=args.device)
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
