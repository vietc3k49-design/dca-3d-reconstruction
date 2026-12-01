#!/usr/bin/env python3
"""
mod_s4_02_3d_first_segmentation.py

Stage 4 (Module 2): 100% General-Purpose `3D-First` Support Surface,
Connected Components, and Multi-View Co-Mask Affinity Object Segmentation.

Pipeline:
  1. Camera `+Y`-Up Alignment from Stage 2 COLMAP poses (`up_world -> +Y`)
     and scene scale normalization (`D_xz`, `norm_scale`).
  2. Dominant Support Surface Detection (`obj_id = 0`) via 2D Horizontal
     Grid-Footprint-Weighted RANSAC (`128x128` XZ grid, 300 deterministic
     trials, SVD refinement) and auto-derived `h_cut` from flat-splat height
     histogram.
  3. 3D Connected Components above support (`h > h_cut`) with adaptive radius
     `r_conn = clip(2.4 * d_nn6_med, 0.0040 * D_xz, 0.0095 * D_xz)`.
  4. Multi-View Co-Mask Affinity Splitting of touching clusters (`|C| >= 350`,
     XZ span `>= 0.06 * D_xz`) via 3D-contiguous supervoxels, Bayesian-smoothed
     co-mask affinity, geometric/DC-color continuity, and large-cluster
     modularity fallback (`greedy_modularity_communities` for `> 12,000` splats).
  5. Foot-Snap, Micro-Fragment Absorption (`< 60` splats), deterministic ID &
     `elevation_tier` tagging, and 100%-conservation export to `.npz`,
     `objects_manifest.json`, and 32-byte raw-world `.splat` binaries.

Strictly isolated to `stage4_object_sep/` (read-only access to Stage 2 & Stage 3).
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import json
import math
import struct
import tempfile
import time
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans, MiniBatchKMeans


STAGE4_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = STAGE4_DIR.parent
DEFAULT_REFINED_NPZ = PIPELINE_DIR / "stage3_v5_dca_a1" / "city_v5_dca_a1_refined.npz"
DEFAULT_STAGE2_DIR = PIPELINE_DIR / "stage2_sfm"
DEFAULT_DEPTH_SUMMARY_NPZ = STAGE4_DIR / "depth_zbuf" / "depth_summary.npz"

C0 = 0.28209479177387814

_COLMAP_MODELS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


# ---------------------------------------------------------------------------
# COLMAP Camera Pose Parsing & +Y-Up Alignment
# ---------------------------------------------------------------------------
def _qvec_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """Convert unit quaternion `(qw, qx, qy, qz)` to 3x3 world-to-camera matrix `R`."""
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    nrm = float(np.linalg.norm(q))
    if nrm <= 1e-12:
        raise ValueError(f"Near-zero quaternion: {(qw, qx, qy, qz)}")
    w, x, y, z = q / nrm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _read_c_string(buf: bytes, offset: int) -> tuple[str, int]:
    """Read a null-terminated UTF-8 string from a COLMAP binary buffer."""
    end = buf.find(b"\x00", offset)
    if end < 0:
        raise ValueError("Unterminated string in COLMAP binary file")
    return buf[offset:end].decode("utf-8", errors="replace"), end + 1


def resolve_colmap_sparse_dir(sparse_override: Path | str | None = None) -> Path:
    """Resolve COLMAP sparse directory (`clean_colmap_scene/sparse/0` or `sparse_txt/0`)."""
    candidates: list[Path] = []
    if sparse_override is not None:
        p = Path(sparse_override)
        candidates.extend(
            [
                p,
                p / "clean_colmap_scene" / "sparse" / "0",
                p / "sparse" / "0",
                p / "sparse_txt" / "0",
            ]
        )
    candidates.extend(
        [
            DEFAULT_STAGE2_DIR / "clean_colmap_scene" / "sparse" / "0",
            DEFAULT_STAGE2_DIR / "sparse_txt" / "0",
            DEFAULT_STAGE2_DIR / "sparse" / "0",
        ]
    )
    for cand in candidates:
        if cand.exists() and (
            (cand / "images.bin").exists() or (cand / "images.txt").exists()
        ):
            return cand
    raise FileNotFoundError(
        f"Could not find COLMAP images.bin or images.txt in {candidates[0]}"
    )


def load_colmap_camera_rotations(sparse_dir: Path | str) -> tuple[np.ndarray, list[str]]:
    """
    Load world-to-camera rotation matrices `R (V, 3, 3)` and sorted image names
    from COLMAP `images.bin` or `images.txt`.
    """
    resolved = resolve_colmap_sparse_dir(sparse_dir)
    records: list[tuple[str, int, np.ndarray]] = []

    if (resolved / "images.bin").exists():
        data = (resolved / "images.bin").read_bytes()
        off = 0
        (num_images,) = struct.unpack_from("<Q", data, off)
        off += 8
        for _ in range(num_images):
            image_id = struct.unpack_from("<I", data, off)[0]
            off += 4
            qw, qx, qy, qz, _tx, _ty, _tz = struct.unpack_from("<7d", data, off)
            off += 56
            off += 4  # cam_id
            name, off = _read_c_string(data, off)
            (num_pts2d,) = struct.unpack_from("<Q", data, off)
            off += 8 + num_pts2d * 24
            records.append((name, int(image_id), _qvec_to_rotmat(qw, qx, qy, qz)))
    elif (resolved / "images.txt").exists():
        lines = [
            ln.strip()
            for ln in (resolved / "images.txt").read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        for idx in range(0, len(lines), 2):
            parts = lines[idx].split()
            if len(parts) < 10:
                continue
            image_id = int(parts[0])
            qw, qx, qy, qz = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            name = " ".join(parts[9:])
            records.append((name, image_id, _qvec_to_rotmat(qw, qx, qy, qz)))
    else:
        raise FileNotFoundError(f"Neither images.bin nor images.txt found in {resolved}")

    if not records:
        raise RuntimeError(f"No camera poses found in {resolved}")

    records.sort(key=lambda item: (item[0], item[1]))
    R_cams = np.stack([r[2] for r in records], axis=0).astype(np.float64)
    names = [r[0] for r in records]
    return R_cams, names


def compute_up_world_from_rotations(R_cams: np.ndarray) -> np.ndarray:
    """Compute unit scene up-vector `up_world = normalize(mean(-R_cam[1, :]))`."""
    R_arr = np.asarray(R_cams, dtype=np.float64)
    if R_arr.ndim != 3 or R_arr.shape[1:] != (3, 3) or len(R_arr) == 0:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    ups = -R_arr[:, 1, :]
    mean_up = np.mean(ups, axis=0)
    nrm = float(np.linalg.norm(mean_up))
    if nrm <= 1e-8:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return mean_up / nrm


def build_yup_alignment_matrix(up_world: np.ndarray) -> np.ndarray:
    """
    Build right-handed orthonormal `R_align (3, 3)` mapping `up_world -> [0, 1, 0]`.

    Uses Gram-Schmidt orthogonalization anchored near `+X` so that `up_world = [0, 0, 1]`
    yields `[[1, 0, 0], [0, 0, 1], [0, -1, 0]]`.
    """
    y_row = np.asarray(up_world, dtype=np.float64)
    nrm = float(np.linalg.norm(y_row))
    if nrm <= 1e-8:
        return np.eye(3, dtype=np.float64)
    y_row = y_row / nrm

    x_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(x_ref, y_row))) > 0.9:
        x_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    x_row = x_ref - float(np.dot(x_ref, y_row)) * y_row
    x_row /= max(float(np.linalg.norm(x_row)), 1e-12)

    z_row = np.cross(x_row, y_row)
    z_row /= max(float(np.linalg.norm(z_row)), 1e-12)

    R_align = np.vstack([x_row, y_row, z_row])
    if float(np.linalg.det(R_align)) < 0.0:
        R_align[2, :] *= -1.0
    return R_align


def quat_wxyz_to_rotmat(quats_wxyz: np.ndarray) -> np.ndarray:
    """Vectorized conversion of `(N, 4)` `wxyz` quaternions to `(N, 3, 3)` rotation matrices."""
    n = len(quats_wxyz)
    if n == 0:
        return np.zeros((0, 3, 3), dtype=np.float64)
    q64 = np.asarray(quats_wxyz, dtype=np.float64)
    norms = np.maximum(np.linalg.norm(q64, axis=1, keepdims=True), 1e-12)
    q64 = q64 / norms
    w, x, y, z = q64[:, 0], q64[:, 1], q64[:, 2], q64[:, 3]
    R = np.empty((n, 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - w * z)
    R[:, 0, 2] = 2.0 * (x * z + w * y)
    R[:, 1, 0] = 2.0 * (x * y + w * z)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - w * x)
    R[:, 2, 0] = 2.0 * (x * z - w * y)
    R[:, 2, 1] = 2.0 * (y * z + w * x)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


# ---------------------------------------------------------------------------
# Step 2: Dominant Support Surface Detection (obj_id = 0)
# ---------------------------------------------------------------------------
def _fit_plane_svd(pts: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit least-squares plane `n · x + d = 0` with `n · +Y > 0`."""
    centroid = np.mean(pts, axis=0)
    centered = pts - centroid[None, :]
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    n = vt[-1].astype(np.float64)
    if n[1] < 0.0:
        n = -n
    n /= max(float(np.linalg.norm(n)), 1e-12)
    d = -float(np.dot(n, centroid))
    return n, d


def detect_support_surface(
    xyz_yup: np.ndarray,
    abs_ny: np.ndarray,
    opacity: np.ndarray,
    D_xz: float,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Detect dominant horizontal support surface via 128x128 grid-footprint-weighted
    RANSAC (`300` trials, `<= 12 deg` from `+Y`, slab `0.006 * D_xz`), SVD refinement,
    and histogram-derived `h_cut`.
    """
    n_pts = len(xyz_yup)
    flat_hi = (abs_ny >= 0.72) & (opacity >= 0.12)
    if int(np.sum(flat_hi)) < 12:
        flat_hi = (abs_ny >= 0.50) & (opacity >= 0.05)
    if int(np.sum(flat_hi)) < 3:
        flat_hi = np.ones(n_pts, dtype=bool)

    pts_flat = xyz_yup[flat_hi].astype(np.float64)
    n_flat = len(pts_flat)

    # 128x128 XZ footprint grid on flat candidates
    grid_res = 128
    x_min, x_max = float(np.min(pts_flat[:, 0])), float(np.max(pts_flat[:, 0]))
    z_min, z_max = float(np.min(pts_flat[:, 2])), float(np.max(pts_flat[:, 2]))
    x_span = max(x_max - x_min, 1e-8)
    z_span = max(z_max - z_min, 1e-8)
    gx = np.clip(((pts_flat[:, 0] - x_min) / x_span * (grid_res - 1)).astype(np.int32), 0, grid_res - 1)
    gz = np.clip(((pts_flat[:, 2] - z_min) / z_span * (grid_res - 1)).astype(np.int32), 0, grid_res - 1)
    cell_ids = gx * grid_res + gz
    num_cells = grid_res * grid_res

    tol_fit = 0.006 * D_xz
    cos_max_tilt = math.cos(math.radians(12.0))
    rng = np.random.default_rng(seed)

    best_score = -1.0
    best_inliers: np.ndarray | None = None
    n_trials = 300

    for _ in range(n_trials):
        idx3 = rng.choice(n_flat, size=3, replace=False)
        p0, p1, p2 = pts_flat[idx3[0]], pts_flat[idx3[1]], pts_flat[idx3[2]]
        n = np.cross(p1 - p0, p2 - p0)
        nrm = float(np.linalg.norm(n))
        if nrm <= 1e-10:
            continue
        n /= nrm
        if n[1] < 0.0:
            n = -n
        if float(n[1]) < cos_max_tilt:
            continue

        d = -float(np.dot(n, p0))
        dists = np.abs(pts_flat @ n + d)
        inlier_mask = dists <= tol_fit
        inlier_count = int(np.sum(inlier_mask))
        if inlier_count < 3:
            continue

        unique_cells = int(np.count_nonzero(np.bincount(cell_ids[inlier_mask], minlength=num_cells)))
        score = float(unique_cells) + 0.0001 * float(inlier_count)
        if score > best_score:
            best_score = score
            best_inliers = inlier_mask

    if best_inliers is None or int(np.sum(best_inliers)) < 3:
        # Horizontal fallback near lower dense flat percentile
        y_ref = float(np.percentile(pts_flat[:, 1], 15.0))
        n_base = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        d_base = -y_ref
        ransac_inliers_count = 0
    else:
        n_base, d_base = _fit_plane_svd(pts_flat[best_inliers])
        ransac_inliers_count = int(np.sum(best_inliers))

    tilt_deg = float(math.degrees(math.acos(np.clip(float(n_base[1]), -1.0, 1.0))))
    h_all = (xyz_yup.astype(np.float64) @ n_base + d_base).astype(np.float64)

    # Auto-determine h_cut from 1D histogram of flat candidates around h = 0
    h_min = -0.015 * D_xz
    h_max = 0.025 * D_xz
    bin_w = max(0.0012 * D_xz, 1e-6)
    n_bins = max(8, int(round((h_max - h_min) / bin_w)))
    counts, edges = np.histogram(h_all[flat_hi], bins=n_bins, range=(h_min, h_max))
    centers = 0.5 * (edges[:-1] + edges[1:])

    near_zero = np.abs(centers) <= 0.006 * D_xz
    if np.any(near_zero) and int(np.max(counts[near_zero])) > 0:
        cand_idxs = np.flatnonzero(near_zero)
        # Highest count near 0; tie-break closest to 0
        peak_idx = int(
            max(
                cand_idxs,
                key=lambda idx: (int(counts[idx]), -abs(float(centers[idx]))),
            )
        )
    else:
        peak_idx = int(np.argmax(counts))

    peak_count = int(counts[peak_idx])
    if peak_count > 0:
        walk_idx = peak_idx
        thresh = 0.35 * float(peak_count)
        while walk_idx + 1 < len(counts) and float(counts[walk_idx + 1]) >= thresh:
            walk_idx += 1
        h_cut_raw = float(edges[walk_idx + 1])
    else:
        h_cut_raw = 0.006 * D_xz

    h_cut_min = 0.0045 * D_xz
    h_cut_max = 0.015 * D_xz
    h_cut = float(np.clip(h_cut_raw, h_cut_min, h_cut_max))

    return {
        "n_base": n_base,
        "d_base": d_base,
        "h": h_all,
        "h_cut": h_cut,
        "h_cut_raw": h_cut_raw,
        "tol_fit": tol_fit,
        "tilt_deg": tilt_deg,
        "n_flat_candidates": n_flat,
        "ransac_inliers": ransac_inliers_count,
        "ransac_score": best_score,
    }


# ---------------------------------------------------------------------------
# Step 3 & 4: 3D Connected Components & Multi-View Co-Mask Affinity Splitting
# ---------------------------------------------------------------------------
def _build_radius_graph_csr(
    pts: np.ndarray,
    radius: float,
) -> tuple[csr_matrix, np.ndarray]:
    """Build symmetric undirected radius graph `(csr_matrix, pairs [E, 2])`."""
    n = len(pts)
    if n == 0:
        return csr_matrix((0, 0), dtype=np.int8), np.empty((0, 2), dtype=np.int32)
    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=float(radius), output_type="ndarray")
    if len(pairs) == 0:
        return csr_matrix((n, n), dtype=np.int8), np.empty((0, 2), dtype=np.int32)
    pairs = pairs.astype(np.int32, copy=False)
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.ones(len(rows), dtype=np.int8)
    graph = csr_matrix((data, (rows, cols)), shape=(n, n))
    return graph, pairs


def _compute_supervoxel_dominant_normals(
    n_yup: np.ndarray,
    sv_labels: np.ndarray,
    n_sv: int,
) -> np.ndarray:
    """Compute sign-invariant principal normal direction per supervoxel via 3x3 scatter."""
    dom = np.zeros((n_sv, 3), dtype=np.float64)
    for s in range(n_sv):
        vecs = n_yup[sv_labels == s]
        if len(vecs) == 0:
            dom[s] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            continue
        scatter = vecs.T @ vecs
        eigvals, eigvecs = np.linalg.eigh(scatter)
        v = eigvecs[:, int(np.argmax(eigvals))]
        v /= max(float(np.linalg.norm(v)), 1e-12)
        dom[s] = v
    return dom


def _split_cluster_by_comask_affinity(
    comp_global_idx: np.ndarray,
    xyz_yup: np.ndarray,
    n_yup: np.ndarray,
    rgb_dc: np.ndarray,
    splat_mask_ids: np.ndarray,
    r_conn: float,
    D_xz: float,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Split an eligible above-support cluster (`|C| >= 350`, `xz_span >= 0.06 * D_xz`)
    via 3D-contiguous supervoxels, multi-view co-mask affinity, and large-cluster
    modularity fallback.

    Returns `(sub_labels [|C|], stats_dict)`.
    """
    n_c = len(comp_global_idx)
    stats = {
        "evaluated_edges": 0,
        "cut_edges": 0,
        "did_comask_split": 0,
        "modularity_splits": 0,
    }

    pts_c = xyz_yup[comp_global_idx].astype(np.float64)
    ptp_x = float(np.ptp(pts_c[:, 0]))
    ptp_z = float(np.ptp(pts_c[:, 2]))
    xz_span = math.hypot(ptp_x, ptp_z)
    if n_c < 350 or xz_span < 0.06 * D_xz:
        return np.zeros(n_c, dtype=np.int32), stats

    # 1. Deterministic spatial over-segmentation into K_sv cells
    k_sv = int(np.clip(n_c // 120, 4, 80))
    if n_c <= 20_000:
        km = KMeans(n_clusters=k_sv, random_state=42, n_init=3)
    else:
        km = MiniBatchKMeans(n_clusters=k_sv, random_state=42, n_init=3, batch_size=2048)
    raw_sv = km.fit_predict(pts_c).astype(np.int32)

    # 1b. Refine any spatial supervoxel that straddles a consistent multi-view bimodal mask seam
    n_views_total = int(splat_mask_ids.shape[1]) if splat_mask_ids.ndim == 2 else 0
    if n_views_total > 0:
        masks_c_pre = splat_mask_ids[comp_global_idx]
        next_raw_id = int(np.max(raw_sv)) + 1
        for k_id in range(k_sv):
            idx_k = np.flatnonzero(raw_sv == k_id)
            if len(idx_k) < 20:
                continue
            m_k = masks_c_pre[idx_k]
            bimodal_cols: list[tuple[int, int, int]] = []
            for v_idx in range(n_views_total):
                col = m_k[:, v_idx]
                vis = col[col >= 0]
                if len(vis) < 6:
                    continue
                pos = vis[vis > 0]
                if len(pos) == 0 or (float(len(pos)) / float(len(vis))) < 0.30:
                    continue
                vals, cnts = np.unique(pos, return_counts=True)
                if len(vals) < 2:
                    continue
                top2 = np.argsort(-cnts)[:2]
                m1, c1 = int(vals[top2[0]]), int(cnts[top2[0]])
                m2, c2 = int(vals[top2[1]]), int(cnts[top2[1]])
                if c2 >= 0.20 * len(pos) and (c1 + c2) >= 0.65 * len(pos):
                    bimodal_cols.append((v_idx, m1, m2))

            if len(bimodal_cols) >= 3:
                votes = np.zeros(len(idx_k), dtype=np.float64)
                v0, m1_0, m2_0 = bimodal_cols[0]
                col0 = m_k[:, v0]
                votes[col0 == m1_0] -= 1.0
                votes[col0 == m2_0] += 1.0
                for v_idx, m1_v, m2_v in bimodal_cols[1:]:
                    colv = m_k[:, v_idx]
                    # Align m1_v/m2_v polarity with accumulated votes
                    score_align = float(np.sum(votes[colv == m2_v]) - np.sum(votes[colv == m1_v]))
                    if score_align >= 0.0:
                        votes[colv == m1_v] -= 1.0
                        votes[colv == m2_v] += 1.0
                    else:
                        votes[colv == m1_v] += 1.0
                        votes[colv == m2_v] -= 1.0

                side_b = votes > 0.0
                n_a = int(np.sum(~side_b))
                n_b = int(np.sum(side_b))
                if n_a >= 5 and n_b >= 5:
                    raw_sv[idx_k[side_b]] = next_raw_id
                    next_raw_id += 1

    # 2. Enforce 100% 3D contiguity within each supervoxel at 1.25 * r_conn
    r_sv = 1.25 * float(r_conn)
    _, pairs_c = _build_radius_graph_csr(pts_c, r_sv)
    if len(pairs_c) == 0:
        return np.zeros(n_c, dtype=np.int32), stats

    same_raw = raw_sv[pairs_c[:, 0]] == raw_sv[pairs_c[:, 1]]
    intra_pairs = pairs_c[same_raw]
    if len(intra_pairs) > 0:
        r_in = np.concatenate([intra_pairs[:, 0], intra_pairs[:, 1]])
        c_in = np.concatenate([intra_pairs[:, 1], intra_pairs[:, 0]])
        g_intra = csr_matrix((np.ones(len(r_in), dtype=np.int8), (r_in, c_in)), shape=(n_c, n_c))
        n_sv, sv_labels = connected_components(g_intra, directed=False, return_labels=True)
        sv_labels = sv_labels.astype(np.int32)
    else:
        sv_labels = np.arange(n_c, dtype=np.int32)
        n_sv = n_c

    if n_sv <= 1:
        return np.zeros(n_c, dtype=np.int32), stats

    # 3. Build supervoxel adjacency edges from cross-supervoxel point pairs
    cross_pairs = pairs_c[~same_raw]
    if len(cross_pairs) == 0:
        return sv_labels, stats

    u_raw = sv_labels[cross_pairs[:, 0]]
    v_raw = sv_labels[cross_pairs[:, 1]]
    u_min = np.minimum(u_raw, v_raw)
    v_max = np.maximum(u_raw, v_raw)
    pair_dists = np.linalg.norm(pts_c[cross_pairs[:, 0]] - pts_c[cross_pairs[:, 1]], axis=1)

    # Aggregate min cross-distance and cross-pair count per canonical edge (u, v)
    edge_keys = u_min.astype(np.int64) * int(n_sv) + v_max.astype(np.int64)
    sort_order = np.argsort(edge_keys)
    sorted_keys = edge_keys[sort_order]
    sorted_dists = pair_dists[sort_order]

    uniq_keys, split_starts, cross_counts = np.unique(
        sorted_keys, return_index=True, return_counts=True
    )
    min_cross_dists = np.minimum.reduceat(sorted_dists, split_starts)
    edge_u = (uniq_keys // int(n_sv)).astype(np.int32)
    edge_v = (uniq_keys % int(n_sv)).astype(np.int32)

    # 4. Supervoxel properties: sizes, mean RGB, dominant normals, valid view-masks
    sv_sizes = np.bincount(sv_labels, minlength=n_sv)
    sv_rgb = np.zeros((n_sv, 3), dtype=np.float64)
    rgb_c = rgb_dc[comp_global_idx].astype(np.float64)
    for ch in range(3):
        sv_rgb[:, ch] = np.bincount(sv_labels, weights=rgb_c[:, ch], minlength=n_sv) / np.maximum(sv_sizes, 1)
    sv_dom_normals = _compute_supervoxel_dominant_normals(n_yup[comp_global_idx], sv_labels, n_sv)

    n_views = int(splat_mask_ids.shape[1]) if splat_mask_ids.ndim == 2 else 0
    sv_mask_id = np.full((n_sv, n_views), -1, dtype=np.int32)
    if n_views > 0:
        masks_c = splat_mask_ids[comp_global_idx]  # (n_c, V)
        sv_members = [np.flatnonzero(sv_labels == s) for s in range(n_sv)]
        for s, members in enumerate(sv_members):
            if len(members) < 3:
                continue
            m_sub = masks_c[members]  # (|s|, V)
            for v_idx in range(n_views):
                col = m_sub[:, v_idx]
                vis = col[col >= 0]
                n_vis = len(vis)
                if n_vis < 3:
                    continue
                pos = vis[vis > 0]
                n_pos = len(pos)
                if n_pos == 0 or (float(n_pos) / float(n_vis)) < 0.15:
                    continue
                vals, cnts = np.unique(pos, return_counts=True)
                best_i = int(np.argmax(cnts))
                modal_cnt = int(cnts[best_i])
                purity = float(modal_cnt) / float(n_pos)
                if purity >= 0.40:
                    sv_mask_id[s, v_idx] = int(vals[best_i])

    # 5. Evaluate Co-Mask Affinity + Geometric/DC-Color Affinity per edge
    n_edges = len(edge_u)
    stats["evaluated_edges"] = n_edges
    co_mask_aff_arr = np.empty(n_edges, dtype=np.float64)
    geom_aff_arr = np.empty(n_edges, dtype=np.float64)
    keep_edge = np.ones(n_edges, dtype=bool)

    r_conn_safe = max(float(r_conn), 1e-8)
    for e_idx in range(n_edges):
        u = int(edge_u[e_idx])
        v = int(edge_v[e_idx])

        if n_views > 0:
            mu = sv_mask_id[u]
            mv = sv_mask_id[v]
            covis = (mu > 0) & (mv > 0)
            n_covis = int(np.sum(covis))
            n_same = int(np.sum(mu[covis] == mv[covis])) if n_covis > 0 else 0
        else:
            n_covis = 0
            n_same = 0

        co_mask_aff = (float(n_same) + 1.0) / (float(n_covis) + 2.0)

        # Boundary proximity + contact density + normal consistency + DC RGB closeness
        d_norm = float(min_cross_dists[e_idx]) / r_conn_safe
        min_sz = max(min(int(sv_sizes[u]), int(sv_sizes[v])), 1)
        contact_density = min(1.0, float(cross_counts[e_idx]) / max(3.0, 0.05 * float(min_sz)))
        prox_aff = math.exp(-(d_norm * d_norm) / 0.6) * (0.5 + 0.5 * contact_density)

        norm_cos = abs(float(np.dot(sv_dom_normals[u], sv_dom_normals[v])))
        rgb_diff_sq = float(np.sum((sv_rgb[u] - sv_rgb[v]) ** 2))
        color_aff = math.exp(-rgb_diff_sq / (2.0 * (0.18 ** 2)))

        geom_aff = float(np.clip(0.45 * prox_aff + 0.15 * norm_cos + 0.40 * color_aff, 0.0, 1.0))

        co_mask_aff_arr[e_idx] = co_mask_aff
        geom_aff_arr[e_idx] = geom_aff

        if n_covis >= 3 and co_mask_aff < 0.32 and geom_aff < 0.65:
            keep_edge[e_idx] = False
            stats["cut_edges"] += 1

    # 6. Extract supervoxel components after Co-Mask edge cutting
    kept_u = edge_u[keep_edge]
    kept_v = edge_v[keep_edge]
    if len(kept_u) > 0:
        r_sv_g = np.concatenate([kept_u, kept_v])
        c_sv_g = np.concatenate([kept_v, kept_u])
        g_sv = csr_matrix((np.ones(len(r_sv_g), dtype=np.int8), (r_sv_g, c_sv_g)), shape=(n_sv, n_sv))
        n_comp_sv, sv_comp_id = connected_components(g_sv, directed=False, return_labels=True)
        sv_comp_id = sv_comp_id.astype(np.int32)
    else:
        sv_comp_id = np.arange(n_sv, dtype=np.int32)
        n_comp_sv = n_sv

    if n_comp_sv > 1:
        stats["did_comask_split"] = 1

    # 7. Large-cluster (> 12,000 splats) modularity fallback
    final_sv_label = sv_comp_id.copy()
    next_label = int(n_comp_sv)

    for cid in range(n_comp_sv):
        sv_nodes = np.flatnonzero(sv_comp_id == cid)
        splat_total = int(np.sum(sv_sizes[sv_nodes]))
        if splat_total <= 12_000 or len(sv_nodes) < 2:
            continue

        node_set = set(int(x) for x in sv_nodes)
        G_sub = nx.Graph()
        for s in sv_nodes:
            G_sub.add_node(int(s))
        for e_idx in np.flatnonzero(keep_edge):
            eu, ev = int(edge_u[e_idx]), int(edge_v[e_idx])
            if eu in node_set and ev in node_set:
                w = float(0.7 * co_mask_aff_arr[e_idx] + 0.3 * geom_aff_arr[e_idx])
                G_sub.add_edge(eu, ev, weight=max(w, 1e-6))

        if G_sub.number_of_edges() == 0:
            continue

        comms = list(nx.algorithms.community.greedy_modularity_communities(G_sub, weight="weight"))
        if len(comms) <= 1:
            continue

        q_val = float(nx.algorithms.community.modularity(G_sub, comms, weight="weight"))
        child_sizes = [sum(int(sv_sizes[s]) for s in comm) for comm in comms]
        if q_val >= 0.35 and min(child_sizes) >= 180:
            stats["modularity_splits"] += 1
            for c_idx, comm in enumerate(comms):
                assign_id = cid if c_idx == 0 else next_label
                if c_idx > 0:
                    next_label += 1
                for s in comm:
                    final_sv_label[int(s)] = assign_id

    return final_sv_label[sv_labels].astype(np.int32), stats


# ---------------------------------------------------------------------------
# Step 5: 32-Byte .splat Writer & Core Segmentation Pipeline
# ---------------------------------------------------------------------------
def export_splat_32b(
    out_path: Path | str,
    xyz: np.ndarray,
    scale: np.ndarray,
    rgba_u8: np.ndarray,
    quat_wxyz: np.ndarray,
    opacity_f32: np.ndarray,
) -> int:
    """Write standard 32-byte/splat `.splat` binary sorted descending by `opacity * prod(scale)`."""
    rec_dtype = np.dtype(
        [
            ("pos", "<f4", (3,)),
            ("scale", "<f4", (3,)),
            ("rgba", "u1", (4,)),
            ("rot", "u1", (4,)),
        ]
    )
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    n = int(len(xyz))
    if n == 0:
        np.empty((0,), dtype=rec_dtype).tofile(str(out_p))
        return 0

    importance = opacity_f32 * np.prod(scale, axis=1)
    order = np.argsort(-importance)

    buf = np.empty(n, dtype=rec_dtype)
    buf["pos"] = xyz[order].astype(np.float32)
    buf["scale"] = scale[order].astype(np.float32)
    buf["rgba"] = rgba_u8[order]
    buf["rot"] = np.clip(np.round(quat_wxyz[order] * 128.0 + 128.0), 0, 255).astype(np.uint8)
    buf.tofile(str(out_p))
    return n


def segment_scene(
    xyz: np.ndarray,
    scales: np.ndarray,
    quats_wxyz: np.ndarray,
    opacity_logit: np.ndarray,
    f_dc: np.ndarray,
    f_rest: np.ndarray,
    splat_mask_ids: np.ndarray,
    R_cams: np.ndarray,
    out_dir: Path | str,
    view_names: list[str] | None = None,
) -> dict[str, Any]:
    """
    Execute the complete Stage 4 3D-First Object Separation pipeline and write:
      - `city_segmented_splats.npz`
      - `objects_manifest.json`
      - `objects/splats/obj_000_base_support.splat` & `obj_001.splat ...`
    """
    t0 = time.perf_counter()
    out_root = Path(out_dir)
    splats_dir = out_root / "objects" / "splats"
    out_root.mkdir(parents=True, exist_ok=True)
    splats_dir.mkdir(parents=True, exist_ok=True)

    xyz_f32 = np.asarray(xyz, dtype=np.float32)
    scales_f32 = np.asarray(scales, dtype=np.float32)
    quats_f32 = np.asarray(quats_wxyz, dtype=np.float32)
    op_logit_f32 = np.asarray(opacity_logit, dtype=np.float32)
    f_dc_f32 = np.asarray(f_dc, dtype=np.float32)
    f_rest_f32 = np.asarray(f_rest, dtype=np.float32)
    masks_arr = np.asarray(splat_mask_ids, dtype=np.int16)

    n_splats = int(len(xyz_f32))
    if n_splats == 0:
        raise ValueError("Cannot segment empty splat array (N = 0).")
    if masks_arr.shape[0] != n_splats:
        raise ValueError(
            f"splat_mask_ids first dim ({masks_arr.shape[0]}) != N ({n_splats})"
        )

    # ------------------------------------------------------------------
    # 1. Camera +Y-Up Alignment & Scene Scale
    # ------------------------------------------------------------------
    up_world = compute_up_world_from_rotations(R_cams)
    R_align = build_yup_alignment_matrix(up_world)

    xyz_yup = (xyz_f32.astype(np.float64) @ R_align.T).astype(np.float64)
    R_g = quat_wxyz_to_rotmat(quats_f32)
    R_g_yup = np.einsum("ij,njk->nik", R_align, R_g)
    min_axis_idx = np.argmin(scales_f32, axis=1)
    n_yup = R_g_yup[np.arange(n_splats), :, min_axis_idx]
    n_yup /= np.maximum(np.linalg.norm(n_yup, axis=1, keepdims=True), 1e-12)
    abs_ny = np.abs(n_yup[:, 1])

    opacity = (1.0 / (1.0 + np.exp(-np.clip(op_logit_f32.astype(np.float64), -60.0, 60.0)))).astype(np.float64)
    rgb_dc = np.clip(0.5 + C0 * f_dc_f32.astype(np.float64), 0.0, 1.0)

    if n_splats >= 100:
        p01_w = np.percentile(xyz_f32.astype(np.float64), 1.0, axis=0)
        p99_w = np.percentile(xyz_f32.astype(np.float64), 99.0, axis=0)
        p01_y = np.percentile(xyz_yup, 1.0, axis=0)
        p99_y = np.percentile(xyz_yup, 99.0, axis=0)
    else:
        p01_w = np.min(xyz_f32.astype(np.float64), axis=0)
        p99_w = np.max(xyz_f32.astype(np.float64), axis=0)
        p01_y = np.min(xyz_yup, axis=0)
        p99_y = np.max(xyz_yup, axis=0)

    center_world = 0.5 * (p01_w + p99_w)
    spans_yup = np.maximum(p99_y - p01_y, 1e-6)
    max_span_yup = float(np.max(spans_yup))
    norm_scale = 2.0 / max_span_yup
    D_xz = math.hypot(float(spans_yup[0]), float(spans_yup[2]))

    # ------------------------------------------------------------------
    # 2. Dominant Support Surface Detection (obj_id = 0)
    # ------------------------------------------------------------------
    support_info = detect_support_surface(xyz_yup, abs_ny, opacity, D_xz, seed=42)
    n_base = support_info["n_base"]
    d_base = float(support_info["d_base"])
    h_all = support_info["h"]
    h_cut = float(support_info["h_cut"])

    raw_labels = np.zeros(n_splats, dtype=np.int32)  # 0 = base_support
    above_idx = np.flatnonzero(h_all > h_cut)

    # ------------------------------------------------------------------
    # 3. 3D Connected Components Above Support
    # ------------------------------------------------------------------
    telemetry = {
        "n_clusters_split_by_comask": 0,
        "n_comask_edges_evaluated": 0,
        "n_comask_edges_cut": 0,
        "n_modularity_splits": 0,
        "clusters_before_split": 0,
        "clusters_after_split": 0,
        "n_foot_snapped": 0,
        "n_micro_fragments_absorbed": 0,
        "n_micro_splats_absorbed": 0,
    }

    if len(above_idx) > 0:
        pts_above = xyz_yup[above_idx]
        n_above = len(pts_above)
        tree_above = cKDTree(pts_above)
        if n_above >= 7:
            if n_above > 80_000:
                rng_nn = np.random.default_rng(42)
                sample_idx = rng_nn.choice(n_above, size=80_000, replace=False)
                dists_nn, _ = tree_above.query(pts_above[sample_idx], k=7)
            else:
                dists_nn, _ = tree_above.query(pts_above, k=7)
            d_nn6_med = float(np.median(dists_nn[:, 6]))
        elif n_above >= 2:
            dists_nn, _ = tree_above.query(pts_above, k=n_above)
            d_nn6_med = float(np.median(dists_nn[:, -1]))
        else:
            d_nn6_med = 0.0025 * D_xz

        r_conn = float(np.clip(2.4 * d_nn6_med, 0.0040 * D_xz, 0.0095 * D_xz))

        g_above, _ = _build_radius_graph_csr(pts_above, r_conn)
        n_comp_raw, comp_labels = connected_components(g_above, directed=False, return_labels=True)
        comp_labels = comp_labels.astype(np.int32)
        telemetry["clusters_before_split"] = int(n_comp_raw)

        # ------------------------------------------------------------------
        # 4. Multi-View Co-Mask Affinity Splitting of Touching Clusters
        # ------------------------------------------------------------------
        next_obj_id = 1
        comp_sizes = np.bincount(comp_labels, minlength=n_comp_raw)
        comp_order = np.argsort(-comp_sizes, kind="mergesort")

        for comp_id in comp_order:
            local_members = np.flatnonzero(comp_labels == int(comp_id))
            if len(local_members) == 0:
                continue
            comp_global = above_idx[local_members]
            sub_labels, c_stats = _split_cluster_by_comask_affinity(
                comp_global_idx=comp_global,
                xyz_yup=xyz_yup,
                n_yup=n_yup,
                rgb_dc=rgb_dc,
                splat_mask_ids=masks_arr,
                r_conn=r_conn,
                D_xz=D_xz,
            )
            telemetry["n_comask_edges_evaluated"] += c_stats["evaluated_edges"]
            telemetry["n_comask_edges_cut"] += c_stats["cut_edges"]
            telemetry["n_clusters_split_by_comask"] += c_stats["did_comask_split"]
            telemetry["n_modularity_splits"] += c_stats["modularity_splits"]

            uniq_sub = np.unique(sub_labels)
            for sub_id in uniq_sub:
                raw_labels[comp_global[sub_labels == sub_id]] = next_obj_id
                next_obj_id += 1

        telemetry["clusters_after_split"] = int(next_obj_id - 1)
    else:
        d_nn6_med = 0.0
        r_conn = 0.006 * D_xz

    # ------------------------------------------------------------------
    # 5a. Foot-Snap: steep splats in [0.35*h_cut, h_cut] near above-support
    # ------------------------------------------------------------------
    if len(above_idx) > 0:
        foot_cand_mask = (h_all >= 0.35 * h_cut) & (h_all <= h_cut) & (abs_ny < 0.60)
        foot_idx = np.flatnonzero(foot_cand_mask)
        if len(foot_idx) > 0:
            above_tree = cKDTree(xyz_yup[above_idx])
            snap_radius = 1.5 * r_conn
            f_dists, f_nn = above_tree.query(
                xyz_yup[foot_idx], k=1, distance_upper_bound=snap_radius
            )
            valid_snap = np.isfinite(f_dists) & (f_dists <= snap_radius) & (f_nn < len(above_idx))
            if np.any(valid_snap):
                snap_targets = raw_labels[above_idx[f_nn[valid_snap]]]
                raw_labels[foot_idx[valid_snap]] = snap_targets
                telemetry["n_foot_snapped"] = int(np.sum(valid_snap))

    # ------------------------------------------------------------------
    # 5b. Micro-Fragment Absorption (< 60 splats)
    # ------------------------------------------------------------------
    max_raw_id = int(np.max(raw_labels))
    if max_raw_id > 0:
        raw_counts = np.bincount(raw_labels, minlength=max_raw_id + 1)
        valid_ids = [cid for cid in range(1, max_raw_id + 1) if raw_counts[cid] >= 60]
        tiny_ids = [cid for cid in range(1, max_raw_id + 1) if 0 < raw_counts[cid] < 60]

        if tiny_ids:
            telemetry["n_micro_fragments_absorbed"] = len(tiny_ids)
            telemetry["n_micro_splats_absorbed"] = int(sum(int(raw_counts[cid]) for cid in tiny_ids))
            if valid_ids:
                is_valid_tbl = np.zeros(max_raw_id + 1, dtype=bool)
                is_valid_tbl[valid_ids] = True
                valid_mask = is_valid_tbl[raw_labels]
                valid_global_idx = np.flatnonzero(valid_mask)
                valid_tree = cKDTree(xyz_yup[valid_global_idx])
                absorb_radius = 3.5 * r_conn

                for cid in tiny_ids:
                    tiny_members = np.flatnonzero(raw_labels == cid)
                    t_dists, t_nn = valid_tree.query(
                        xyz_yup[tiny_members], k=1, distance_upper_bound=absorb_radius
                    )
                    best_pos = int(np.argmin(t_dists))
                    best_d = float(t_dists[best_pos])
                    if math.isfinite(best_d) and best_d <= absorb_radius and t_nn[best_pos] < len(valid_global_idx):
                        target_id = int(raw_labels[valid_global_idx[int(t_nn[best_pos])]])
                        raw_labels[tiny_members] = target_id
                    else:
                        raw_labels[tiny_members] = 0
            else:
                for cid in tiny_ids:
                    raw_labels[raw_labels == cid] = 0

    # ------------------------------------------------------------------
    # 5c. Deterministic Re-Indexing (0 = base_support, 1..K descending count)
    # ------------------------------------------------------------------
    uniq_ids = [int(x) for x in np.unique(raw_labels) if int(x) > 0]
    nonbase_stats: list[tuple[int, int, float, float, float]] = []
    for cid in uniq_ids:
        m = raw_labels == cid
        cnt = int(np.sum(m))
        c_yup = np.mean(xyz_yup[m], axis=0)
        nonbase_stats.append((cid, cnt, float(c_yup[0]), float(c_yup[2]), float(c_yup[1])))

    nonbase_stats.sort(key=lambda item: (-item[1], item[2], item[3], item[4], item[0]))

    remap = np.zeros(int(np.max(raw_labels)) + 1, dtype=np.int32)
    for new_id, (old_id, _, _, _, _) in enumerate(nonbase_stats, start=1):
        remap[old_id] = new_id
    object_ids = remap[raw_labels].astype(np.int32)

    n_objects_nonbase = len(nonbase_stats)
    total_accounted = int(np.sum(object_ids >= 0))
    assert total_accounted == n_splats, "Splat conservation invariant violated!"

    # ------------------------------------------------------------------
    # 5d. Export NPZ, .splat binaries, and objects_manifest.json
    # ------------------------------------------------------------------
    npz_path = out_root / "city_segmented_splats.npz"
    np.savez(
        str(npz_path),
        xyz=xyz_f32,
        scales=scales_f32,
        quats_wxyz=quats_f32,
        opacity_logit=op_logit_f32,
        f_dc=f_dc_f32,
        f_rest=f_rest_f32,
        object_ids=object_ids,
        support_plane_normal_yup=n_base.astype(np.float32),
        support_plane_d_yup=np.float32(d_base),
        h_cut=np.float32(h_cut),
        r_conn=np.float32(r_conn),
        R_align=R_align.astype(np.float32),
        scene_center_world=center_world.astype(np.float32),
        norm_scale=np.float32(norm_scale),
        D_xz=np.float32(D_xz),
    )

    rgba_all_u8 = np.empty((n_splats, 4), dtype=np.uint8)
    rgba_all_u8[:, :3] = np.clip(np.rint(rgb_dc * 255.0), 0.0, 255.0).astype(np.uint8)
    rgba_all_u8[:, 3] = np.clip(np.rint(opacity * 255.0), 0.0, 255.0).astype(np.uint8)

    quats_norm = quats_f32.astype(np.float64)
    quats_norm /= np.maximum(np.linalg.norm(quats_norm, axis=1, keepdims=True), 1e-12)
    quats_canon = (quats_norm * np.where(quats_norm[:, 0:1] < 0.0, -1.0, 1.0)).astype(np.float32)

    objects_manifest_list: list[dict[str, Any]] = []
    for oid in range(0, n_objects_nonbase + 1):
        mask_o = object_ids == oid
        cnt_o = int(np.sum(mask_o))
        if oid == 0:
            label = "obj_000_base_support"
            tier = "support"
            splat_rel = "objects/splats/obj_000_base_support.splat"
        else:
            label = f"obj_{oid:03d}"
            tier = "grounded" if (cnt_o > 0 and float(np.min(h_all[mask_o])) <= 3.0 * h_cut) else "elevated"
            splat_rel = f"objects/splats/obj_{oid:03d}.splat"

        splat_out = out_root / splat_rel
        n_written = export_splat_32b(
            out_path=splat_out,
            xyz=xyz_f32[mask_o],
            scale=scales_f32[mask_o],
            rgba_u8=rgba_all_u8[mask_o],
            quat_wxyz=quats_canon[mask_o],
            opacity_f32=opacity[mask_o].astype(np.float32),
        )
        assert n_written == cnt_o, f"Export count mismatch for {label}: {n_written} != {cnt_o}"
        assert splat_out.stat().st_size == 32 * cnt_o, f"Byte size mismatch for {label}"

        if cnt_o > 0:
            w_pts = xyz_f32[mask_o].astype(np.float64)
            y_pts = xyz_yup[mask_o]
            min_h = float(np.min(h_all[mask_o]))
            bbox_w_min = [float(v) for v in np.min(w_pts, axis=0)]
            bbox_w_max = [float(v) for v in np.max(w_pts, axis=0)]
            bbox_y_min = [float(v) for v in np.min(y_pts, axis=0)]
            bbox_y_max = [float(v) for v in np.max(y_pts, axis=0)]
            cent_w = [float(v) for v in np.mean(w_pts, axis=0)]
            cent_y = [float(v) for v in np.mean(y_pts, axis=0)]
            med_rgb = [float(v) for v in np.median(rgb_dc[mask_o], axis=0)]
        else:
            min_h = 0.0
            bbox_w_min = [0.0, 0.0, 0.0]
            bbox_w_max = [0.0, 0.0, 0.0]
            bbox_y_min = [0.0, 0.0, 0.0]
            bbox_y_max = [0.0, 0.0, 0.0]
            cent_w = [0.0, 0.0, 0.0]
            cent_y = [0.0, 0.0, 0.0]
            med_rgb = [0.0, 0.0, 0.0]

        objects_manifest_list.append(
            {
                "object_id": oid,
                "label": label,
                "elevation_tier": tier,
                "splat_count": cnt_o,
                "splat_frac": float(cnt_o) / float(n_splats),
                "min_h": min_h,
                "bbox_world_min": bbox_w_min,
                "bbox_world_max": bbox_w_max,
                "bbox_yup_min": bbox_y_min,
                "bbox_yup_max": bbox_y_max,
                "centroid_world": cent_w,
                "centroid_yup": cent_y,
                "median_color_rgb": med_rgb,
                "splat_file": splat_rel,
            }
        )

    elapsed_s = time.perf_counter() - t0
    sum_counts = sum(obj["splat_count"] for obj in objects_manifest_list)
    conservation_pct = 100.0 * float(sum_counts) / float(n_splats)

    manifest = {
        "schema": "stage4_3d_first_object_manifest_v1",
        "elapsed_sec": round(elapsed_s, 4),
        "summary": {
            "total_splats": n_splats,
            "total_objects_including_support": len(objects_manifest_list),
            "non_base_objects": n_objects_nonbase,
            "base_support_splats": objects_manifest_list[0]["splat_count"],
            "conservation_pct": conservation_pct,
            "n_views": int(masks_arr.shape[1]) if masks_arr.ndim == 2 else 0,
            "view_names_count": len(view_names) if view_names is not None else 0,
        },
        "alignment": {
            "up_world": [float(v) for v in up_world],
            "R_align": [[float(x) for x in row] for row in R_align],
            "scene_center_world": [float(v) for v in center_world],
            "norm_scale": float(norm_scale),
            "D_xz": float(D_xz),
            "spans_yup": [float(v) for v in spans_yup],
        },
        "auto_thresholds": {
            "support_plane_normal_yup": [float(v) for v in n_base],
            "support_plane_d_yup": float(d_base),
            "support_plane_tilt_deg": float(support_info["tilt_deg"]),
            "tol_fit": float(support_info["tol_fit"]),
            "h_cut": float(h_cut),
            "h_cut_raw": float(support_info["h_cut_raw"]),
            "d_nn6_med": float(d_nn6_med),
            "r_conn": float(r_conn),
            "n_flat_candidates": int(support_info["n_flat_candidates"]),
            "ransac_inliers": int(support_info["ransac_inliers"]),
            "ransac_score": float(support_info["ransac_score"]),
        },
        "comask_telemetry": telemetry,
        "objects": objects_manifest_list,
    }

    manifest_path = out_root / "objects_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_from_paths(
    refined_npz: Path | str,
    sparse_dir: Path | str,
    depth_summary_npz: Path | str,
    out_dir: Path | str,
) -> dict[str, Any]:
    """Load Stage 3 `.npz`, COLMAP sparse poses, and Stage 4 depth summary; run segmentation."""
    R_cams, _cam_names = load_colmap_camera_rotations(sparse_dir)
    with np.load(str(refined_npz)) as ref, np.load(str(depth_summary_npz), allow_pickle=False) as depth:
        view_names: list[str] | None = None
        if "view_names" in depth.files:
            view_names = [str(x) for x in depth["view_names"].tolist()]
        return segment_scene(
            xyz=ref["xyz"],
            scales=ref["scales"],
            quats_wxyz=ref["quats_wxyz"],
            opacity_logit=ref["opacity_logit"],
            f_dc=ref["f_dc"],
            f_rest=ref["f_rest"],
            splat_mask_ids=depth["splat_mask_ids"],
            R_cams=R_cams,
            out_dir=out_dir,
            view_names=view_names,
        )


# ---------------------------------------------------------------------------
# Lightweight CPU Self-Test (~2,500 synthetic splats)
# ---------------------------------------------------------------------------
def _make_surface_box_pts(
    rng: np.random.Generator,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    n_pts: int,
) -> np.ndarray:
    """Build a contiguous jittered surface-grid point cloud on the 6 faces of a box."""
    x0, x1 = x_range
    y0, y1 = y_range
    z0, z1 = z_range
    dx, dy, dz = max(x1 - x0, 1e-5), max(y1 - y0, 1e-5), max(z1 - z0, 1e-5)
    area = 2.0 * (dx * dy + dy * dz + dx * dz)
    step = math.sqrt(area / max(float(n_pts), 12.0))

    def _face_grid(a0: float, a1: float, b0: float, b1: float) -> tuple[np.ndarray, np.ndarray]:
        na = max(3, int(round((a1 - a0) / step)) + 1)
        nb = max(3, int(round((b1 - b0) / step)) + 1)
        ga, gb = np.meshgrid(np.linspace(a0, a1, na), np.linspace(b0, b1, nb), indexing="ij")
        return ga.ravel(), gb.ravel()

    faces: list[np.ndarray] = []
    # X faces
    yy, zz = _face_grid(y0, y1, z0, z1)
    faces.append(np.column_stack([np.full_like(yy, x0), yy, zz]))
    faces.append(np.column_stack([np.full_like(yy, x1), yy, zz]))
    # Y faces
    xx, zz = _face_grid(x0, x1, z0, z1)
    faces.append(np.column_stack([xx, np.full_like(xx, y0), zz]))
    faces.append(np.column_stack([xx, np.full_like(xx, y1), zz]))
    # Z faces
    xx, yy = _face_grid(x0, x1, y0, y1)
    faces.append(np.column_stack([xx, yy, np.full_like(xx, z0)]))
    faces.append(np.column_stack([xx, yy, np.full_like(xx, z1)]))

    pts = np.vstack(faces).astype(np.float32)
    pts += rng.normal(0.0, 0.08 * step, size=pts.shape).astype(np.float32)
    return pts


def _build_synthetic_orbit_rotations(n_views: int = 12) -> np.ndarray:
    """Build `n_views` Z-up world-to-camera rotation matrices orbiting the origin."""
    R_list: list[np.ndarray] = []
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    for k in range(n_views):
        az = 2.0 * math.pi * float(k) / float(n_views)
        el = math.radians(28.0 + 10.0 * ((k % 3) - 1))
        cam_pos = np.array(
            [
                2.5 * math.cos(el) * math.cos(az),
                2.5 * math.cos(el) * math.sin(az),
                2.5 * math.sin(el),
            ],
            dtype=np.float64,
        )
        forward = -cam_pos / np.linalg.norm(cam_pos)  # camera +Z
        right = np.cross(forward, world_up)
        right /= np.linalg.norm(right)
        cam_down = np.cross(forward, right)  # camera +Y (down in image)
        cam_down /= np.linalg.norm(cam_down)
        R = np.vstack([right, cam_down, forward])
        R_list.append(R)
    return np.stack(R_list, axis=0)


def _run_self_test() -> dict[str, Any]:
    """Run deterministic synthetic CPU self-test verifying all segmentation invariants."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(12345)

    # 1. Ground support plane in Z-up (950 splats on [-1.0, 1.0]^2, z ~ 0 +/- 0.002)
    n_ground = 950
    gx = rng.uniform(-1.0, 1.0, size=n_ground)
    gy = rng.uniform(-1.0, 1.0, size=n_ground)
    gz = rng.normal(0.0, 0.002, size=n_ground)
    pts_ground = np.column_stack([gx, gy, gz]).astype(np.float32)
    scales_ground = np.column_stack(
        [
            rng.uniform(0.030, 0.050, size=n_ground),
            rng.uniform(0.030, 0.050, size=n_ground),
            rng.uniform(0.002, 0.004, size=n_ground),
        ]
    ).astype(np.float32)
    quats_ground = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_ground, 1))
    rgb_ground = np.tile(np.array([0.45, 0.48, 0.50], dtype=np.float32), (n_ground, 1))

    # 2. Two spatially separated blocks above ground
    pts_b1 = _make_surface_box_pts(rng, (-0.70, -0.58), (-0.70, -0.58), (0.025, 0.105), 280)
    rgb_b1 = np.tile(np.array([0.85, 0.25, 0.20], dtype=np.float32), (len(pts_b1), 1))

    pts_b2 = _make_surface_box_pts(rng, (0.58, 0.70), (-0.70, -0.58), (0.025, 0.105), 240)
    rgb_b2 = np.tile(np.array([0.20, 0.55, 0.85], dtype=np.float32), (len(pts_b2), 1))

    # 3. Two touching blocks above ground (barely touching at edge along x = 0.0)
    pts_t1 = _make_surface_box_pts(rng, (-0.14, -0.004), (0.20, 0.34), (0.025, 0.115), 380)
    rgb_t1 = np.tile(np.array([0.85, 0.72, 0.22], dtype=np.float32), (len(pts_t1), 1))

    pts_t2 = _make_surface_box_pts(rng, (0.004, 0.14), (0.28, 0.42), (0.025, 0.115), 360)
    rgb_t2 = np.tile(np.array([0.22, 0.78, 0.38], dtype=np.float32), (len(pts_t2), 1))

    # 4. One elevated floating object (z in [0.20, 0.28], well above 3 * h_cut)
    pts_elev = _make_surface_box_pts(rng, (-0.06, 0.06), (-0.08, 0.03), (0.20, 0.28), 240)
    rgb_elev = np.tile(np.array([0.72, 0.32, 0.82], dtype=np.float32), (len(pts_elev), 1))

    # 5. One tiny 10-splat noise speck near Block 1 (between r_conn and 3.5 * r_conn so absorbed)
    pts_speck = rng.uniform([-0.535, -0.66, 0.04], [-0.520, -0.64, 0.06], size=(10, 3)).astype(np.float32)
    rgb_speck = np.tile(np.array([0.80, 0.25, 0.25], dtype=np.float32), (10, 1))

    all_pts = np.vstack([pts_ground, pts_b1, pts_b2, pts_t1, pts_t2, pts_elev, pts_speck]).astype(np.float32)
    all_rgb = np.vstack([rgb_ground, rgb_b1, rgb_b2, rgb_t1, rgb_t2, rgb_elev, rgb_speck]).astype(np.float32)
    n_total = len(all_pts)

    n_obj_pts = n_total - n_ground
    scales_obj = rng.uniform(0.008, 0.014, size=(n_obj_pts, 3)).astype(np.float32)
    quats_obj = rng.normal(0.0, 1.0, size=(n_obj_pts, 4)).astype(np.float32)
    quats_obj /= np.maximum(np.linalg.norm(quats_obj, axis=1, keepdims=True), 1e-8)

    scales = np.vstack([scales_ground, scales_obj]).astype(np.float32)
    quats = np.vstack([quats_ground, quats_obj]).astype(np.float32)
    opacity_logit = np.full(n_total, 2.2, dtype=np.float32)  # sigmoid(2.2) ~ 0.90
    f_dc = ((all_rgb - 0.5) / C0).astype(np.float32)
    f_rest = np.zeros((n_total, 24), dtype=np.float32)

    # Synthetic 12 views & splat_mask_ids distinguishing all non-base objects (including T1 vs T2)
    n_views = 12
    true_group = np.concatenate(
        [
            np.full(n_ground, 0, dtype=np.int16),
            np.full(len(pts_b1), 1, dtype=np.int16),
            np.full(len(pts_b2), 2, dtype=np.int16),
            np.full(len(pts_t1), 3, dtype=np.int16),
            np.full(len(pts_t2), 4, dtype=np.int16),
            np.full(len(pts_elev), 5, dtype=np.int16),
            np.full(len(pts_speck), 6, dtype=np.int16),
        ]
    )
    splat_mask_ids = np.repeat(true_group[:, None], n_views, axis=1).astype(np.int16)
    # Simulate per-view mask ID permutations + ~10% occlusion (-1)
    for v_idx in range(n_views):
        occ = rng.random(n_total) < 0.10
        for gid in range(1, 7):
            sel = (true_group == gid) & (~occ)
            splat_mask_ids[sel, v_idx] = np.int16(gid + 10 * (v_idx + 1))
        splat_mask_ids[occ, v_idx] = -1

    R_cams = _build_synthetic_orbit_rotations(n_views)
    view_names = [f"syn_view_{v:02d}.png" for v in range(n_views)]

    with tempfile.TemporaryDirectory(prefix="stage4_seg_selftest_") as tmp_dir:
        out_dir = Path(tmp_dir)
        manifest = segment_scene(
            xyz=all_pts,
            scales=scales,
            quats_wxyz=quats,
            opacity_logit=opacity_logit,
            f_dc=f_dc,
            f_rest=f_rest,
            splat_mask_ids=splat_mask_ids,
            R_cams=R_cams,
            out_dir=out_dir,
            view_names=view_names,
        )

        # Assertions
        tilt = float(manifest["auto_thresholds"]["support_plane_tilt_deg"])
        assert tilt < 2.0, f"Support plane tilt too large: {tilt:.3f} deg"

        cons_pct = float(manifest["summary"]["conservation_pct"])
        assert abs(cons_pct - 100.0) < 1e-6, f"Conservation != 100%: {cons_pct}"

        comask = manifest["comask_telemetry"]
        assert comask["n_clusters_split_by_comask"] >= 1, "Expected touching blocks to split via Co-Mask Affinity"
        assert comask["n_comask_edges_cut"] >= 1, "Expected >= 1 co-mask edge cut"
        assert comask["n_micro_fragments_absorbed"] >= 1, "Expected tiny 10-splat noise speck to be absorbed"
        assert comask["n_micro_splats_absorbed"] >= 10, "Expected >= 10 micro splats absorbed"

        non_base = [o for o in manifest["objects"] if o["object_id"] > 0]
        assert len(non_base) == 5, (
            f"Expected 5 non-base objects (B1, B2, T1, T2, Elevated), got {len(non_base)}: "
            f"{[(o['label'], o['splat_count'], o['elevation_tier']) for o in non_base]}"
        )

        elev_objs = [o for o in non_base if o["elevation_tier"] == "elevated"]
        assert len(elev_objs) == 1, f"Expected exactly 1 elevated object, got {elev_objs}"
        assert elev_objs[0]["splat_count"] == len(pts_elev), (
            f"Expected elevated object to have {len(pts_elev)} splats, got {elev_objs[0]['splat_count']}"
        )

        # Verify .npz and 32-byte .splat files
        with np.load(str(out_dir / "city_segmented_splats.npz")) as seg_npz:
            for req_key in (
                "xyz",
                "scales",
                "quats_wxyz",
                "opacity_logit",
                "f_dc",
                "f_rest",
                "object_ids",
                "support_plane_normal_yup",
                "support_plane_d_yup",
                "h_cut",
                "r_conn",
                "R_align",
                "scene_center_world",
                "norm_scale",
                "D_xz",
            ):
                assert req_key in seg_npz.files, f"Missing NPZ array: {req_key}"

        for obj in manifest["objects"]:
            sp_path = out_dir / obj["splat_file"]
            assert sp_path.exists(), f"Missing .splat file: {sp_path}"
            expected_bytes = 32 * int(obj["splat_count"])
            actual_bytes = int(sp_path.stat().st_size)
            assert actual_bytes == expected_bytes, (
                f"Size mismatch for {obj['label']}: {actual_bytes} != {expected_bytes}"
            )

    elapsed = time.perf_counter() - t0
    return {
        "status": "PASS",
        "elapsed_sec": round(elapsed, 4),
        "total_splats": n_total,
        "support_plane_tilt_deg": round(tilt, 4),
        "non_base_objects": len(non_base),
        "elevated_objects": len(elev_objs),
        "comask_telemetry": comask,
        "conservation_pct": cons_pct,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 4 (Module 2): 3D-First Support, Connected Components & Co-Mask Affinity Segmentation."
    )
    parser.add_argument("--refined-npz", type=Path, default=DEFAULT_REFINED_NPZ)
    parser.add_argument("--sparse-dir", type=Path, default=DEFAULT_STAGE2_DIR)
    parser.add_argument("--depth-summary", type=Path, default=DEFAULT_DEPTH_SUMMARY_NPZ)
    parser.add_argument("--out-dir", type=Path, default=STAGE4_DIR)
    parser.add_argument("--self-test", action="store_true", help="Run synthetic CPU self-test (~2,600 splats).")
    args = parser.parse_args()

    if args.self_test:
        res = _run_self_test()
        print(json.dumps(res, indent=2))
        return

    manifest = run_from_paths(
        refined_npz=args.refined_npz,
        sparse_dir=args.sparse_dir,
        depth_summary_npz=args.depth_summary,
        out_dir=args.out_dir,
    )
    print(json.dumps({"summary": manifest["summary"], "comask_telemetry": manifest["comask_telemetry"]}, indent=2))


if __name__ == "__main__":
    main()
