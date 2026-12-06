#!/usr/bin/env python3
"""
Stage 3.1 Surface Extraction:
  - Method A (Proposed): Adaptive 3D Opacity-Field Marching Tetrahedra (CoMe/GOF/SOF style)
    + Empty-Space Steiner Scaffold + Strengthened 18-View Alpha-Hull Carving
    + Watertight Bridging-Tet Steiner Refinement + 6-Step Binary Search + Watertight Edge Dedup
    + Outward Winding + Dust Component Filtering.
  - Method B (Old-Pipeline A/B Baseline): 18-View Median/Z-Buffer Depth Rendering
    (via DepthZBufEngine) + Chunked GPU 256^3 Uniform-Voxel TSDF Fusion + Marching Cubes
    + Outward Winding.

Outputs (in --out-dir, default stage3_come_mt_dca/):
  - s3_02_mt_raw_mesh.npz          (verts[V,3] float32, faces[F,3] int32)
  - s3_02_tsdf_baseline_mesh.npz   (verts[V,3] float32, faces[F,3] int32)
  - s3_02_extract_summary.json     (runtime, topology, watertightness, tau, carve stats)
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import importlib.util
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, cKDTree
from skimage.measure import marching_cubes
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Default paths
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
TREE_STAGE12_DIR = SCRIPT_DIR.parent
STAGE1_ROOT = TREE_STAGE12_DIR.parent

DEFAULT_SPLATS_NPZ = SCRIPT_DIR / "s3_01_come_splats.npz"
DEFAULT_RAW_PLY = TREE_STAGE12_DIR / "refine_closeups" / "polished_denoised.ply"
DEFAULT_TRAIN_META = (
    TREE_STAGE12_DIR / "refine_closeups" / "clean_colmap_scene" / "cameras_meta.json"
)
DEFAULT_OUT_DIR = SCRIPT_DIR
DEFAULT_STAGE4_MOD = (
    STAGE1_ROOT
    / "lowpoly_city_modular_pipeline"
    / "stage4_object_sep"
    / "mod_s4_01_depth_and_voting.py"
)

SOLID_DEPTH_CONSENSUS_NAME = "median_huber_inband_consensus"
SOLID_DEPTH_CONSENSUS_MIN_VIEWS = 3
SOLID_DEPTH_CONSENSUS_HUBER_DELTA = 0.35
SOLID_DEPTH_CONSENSUS_EPS = 1e-6


# ---------------------------------------------------------------------------
# Marching Tetrahedra lookup tables (for positively oriented tetrahedra)
# Local vertex order (0, 1, 2, 3) with det(v1-v0, v2-v0, v3-v0) > 0.
# Local edge IDs:
#   e0=(0,1), e1=(0,2), e2=(0,3), e3=(1,2), e4=(1,3), e5=(2,3)
# Bit k of mask is 1 iff vertex k is INSIDE (O(v_k) >= tau).
# Triangle winding gives outward normal pointing from IN (O>=tau) to OUT (O<tau).
# ---------------------------------------------------------------------------

TET_LOCAL_EDGES = np.array(
    [
        [0, 1],  # e0
        [0, 2],  # e1
        [0, 3],  # e2
        [1, 2],  # e3
        [1, 3],  # e4
        [2, 3],  # e5
    ],
    dtype=np.int32,
)

MT_TRI_COUNT = np.array(
    [0, 1, 1, 2, 1, 2, 2, 1, 1, 2, 2, 1, 2, 1, 1, 0],
    dtype=np.int32,
)

MT_TRI_TABLE = np.array(
    [
        [[-1, -1, -1], [-1, -1, -1]],  # 0:  {}
        [[0, 1, 2], [-1, -1, -1]],     # 1:  {0}
        [[0, 4, 3], [-1, -1, -1]],     # 2:  {1}
        [[1, 2, 4], [1, 4, 3]],        # 3:  {0,1}
        [[1, 3, 5], [-1, -1, -1]],     # 4:  {2}
        [[0, 3, 5], [0, 5, 2]],        # 5:  {0,2}
        [[0, 4, 5], [0, 5, 1]],        # 6:  {1,2}
        [[2, 4, 5], [-1, -1, -1]],     # 7:  {0,1,2}
        [[2, 5, 4], [-1, -1, -1]],     # 8:  {3}
        [[0, 5, 4], [0, 1, 5]],        # 9:  {0,3}
        [[0, 5, 3], [0, 2, 5]],        # 10: {1,3}
        [[1, 5, 3], [-1, -1, -1]],     # 11: {0,1,3}
        [[1, 4, 2], [1, 3, 4]],        # 12: {2,3}
        [[0, 3, 4], [-1, -1, -1]],     # 13: {0,2,3}
        [[0, 2, 1], [-1, -1, -1]],     # 14: {1,2,3}
        [[-1, -1, -1], [-1, -1, -1]],  # 15: {0,1,2,3}
    ],
    dtype=np.int32,
)


# ---------------------------------------------------------------------------
# Quaternion & Splat I/O helpers
# ---------------------------------------------------------------------------


def quat_wxyz_to_rotmat_np(quats_wxyz: np.ndarray) -> np.ndarray:
    """Convert (N, 4) wxyz quaternions to (N, 3, 3) orthonormal float32 rotation matrices."""
    q = np.asarray(quats_wxyz, dtype=np.float32)
    if len(q) == 0:
        return np.empty((0, 3, 3), dtype=np.float32)
    nrm = np.linalg.norm(q, axis=1, keepdims=True)
    bad = nrm[:, 0] < 1e-12
    safe = np.where(bad[:, None], 1.0, nrm)
    qn = q / safe
    if np.any(bad):
        qn[bad] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    w, x, y, z = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
    R = np.empty((len(q), 3, 3), dtype=np.float32)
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


def load_come_splats(npz_path: Path) -> dict[str, Any]:
    """Load CoMe Stage 3.0 splats NPZ (`s3_01_come_splats.npz`)."""
    p = Path(npz_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing CoMe splats NPZ: {p}")
    with np.load(str(p), allow_pickle=False) as d:
        xyz = np.asarray(d["xyz"], dtype=np.float32)
        scales = np.maximum(np.asarray(d["scales"], dtype=np.float32), 1e-6)
        quats = np.asarray(d["quats_wxyz"], dtype=np.float32)
        q_nrm = np.linalg.norm(quats, axis=1, keepdims=True)
        bad_q = q_nrm[:, 0] < 1e-12
        quats = quats / np.where(bad_q[:, None], 1.0, q_nrm)
        if np.any(bad_q):
            quats[bad_q] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        if "opacity_logit" in d.files:
            op_logit = np.asarray(d["opacity_logit"], dtype=np.float32)
        else:
            op_raw = np.clip(np.asarray(d["opac"], dtype=np.float32), 1e-6, 1.0 - 1e-6)
            op_logit = np.log(op_raw / (1.0 - op_raw)).astype(np.float32)
        if "opac" in d.files:
            opac = np.clip(np.asarray(d["opac"], dtype=np.float32), 0.0, 1.0)
        else:
            opac = (1.0 / (1.0 + np.exp(-np.clip(op_logit, -40.0, 40.0)))).astype(np.float32)

        out: dict[str, Any] = {
            "xyz": xyz,
            "scales": scales,
            "quats_wxyz": quats,
            "opacity_logit": op_logit,
            "opac": opac,
        }
        for opt_k in ("normals", "rgb_sh0", "gamma", "conf_tilde"):
            if opt_k in d.files:
                out[opt_k] = np.asarray(d[opt_k], dtype=np.float32)
        return out


_PLY_TYPE_MAP: dict[str, str] = {
    "char": "<i1",
    "int8": "<i1",
    "uchar": "<u1",
    "uint8": "<u1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}


def load_brush_ply(ply_path: Path) -> dict[str, Any]:
    """Load binary little-endian Brush 3DGS PLY into linear-scale splat dictionary."""
    p = Path(ply_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing Brush PLY: {p}")
    n_verts = 0
    props: list[tuple[str, str]] = []
    in_vertex = False
    is_binary_le = False
    with p.open("rb") as f:
        while True:
            raw_line = f.readline()
            if not raw_line:
                raise ValueError(f"Malformed PLY header (no end_header): {p}")
            line = raw_line.decode("ascii", errors="replace").strip()
            if line == "end_header":
                break
            if line.startswith("format "):
                is_binary_le = "binary_little_endian" in line
            elif line.startswith("element "):
                toks = line.split()
                in_vertex = len(toks) >= 3 and toks[1] == "vertex"
                if in_vertex:
                    n_verts = int(toks[2])
            elif in_vertex and line.startswith("property "):
                toks = line.split()
                if len(toks) == 3 and toks[1] in _PLY_TYPE_MAP:
                    props.append((toks[2], _PLY_TYPE_MAP[toks[1]]))
                else:
                    raise ValueError(f"Unsupported PLY property line: {line}")
        if not is_binary_le:
            raise ValueError(f"Expected binary_little_endian PLY: {p}")
        dtype = np.dtype(props)
        arr = np.fromfile(f, dtype=dtype, count=n_verts)

    if len(arr) != n_verts:
        raise RuntimeError(f"Truncated PLY {p}: read {len(arr)} / {n_verts} vertices")

    xyz = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32)
    log_scales = np.column_stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]]).astype(np.float32)
    scales = np.exp(np.clip(log_scales, -15.0, 5.0)).astype(np.float32)
    quats = np.column_stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]]).astype(np.float32)
    q_nrm = np.linalg.norm(quats, axis=1, keepdims=True)
    bad_q = q_nrm[:, 0] < 1e-12
    quats = quats / np.where(bad_q[:, None], 1.0, q_nrm)
    if np.any(bad_q):
        quats[bad_q] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    op_logit = np.asarray(arr["opacity"], dtype=np.float32)
    opac = (1.0 / (1.0 + np.exp(-np.clip(op_logit, -40.0, 40.0)))).astype(np.float32)
    return {
        "xyz": xyz,
        "scales": np.maximum(scales, 1e-6),
        "quats_wxyz": quats,
        "opacity_logit": op_logit,
        "opac": opac,
    }


def load_train_views(
    train_meta_path: Path, device: torch.device
) -> dict[str, Any]:
    """
    Load 18 training views from `cameras_meta.json`, exact COLMAP poses (`w2c_colmap_R`,
    `w2c_colmap_t`), intrinsics (`fl_x, fl_y, cx, cy`), native RGBA GT alphas, and
    1-px dilated GT alphas (3x3 max filter) on `device`.
    """
    meta_p = Path(train_meta_path)
    if not meta_p.is_file():
        raise FileNotFoundError(f"Missing cameras_meta.json: {meta_p}")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    frames_raw = meta.get("frames", [])
    if not frames_raw:
        raise RuntimeError(f"No frames found in {meta_p}")

    base_dir = meta_p.parent
    R_list: list[np.ndarray] = []
    t_list: list[np.ndarray] = []
    C_list: list[np.ndarray] = []
    K_list: list[list[float]] = []
    WH_list: list[tuple[int, int]] = []
    is_closeup_list: list[bool] = []
    names: list[str] = []
    alphas_raw_gpu: list[torch.Tensor] = []
    alphas_dil_gpu: list[torch.Tensor] = []

    for fr in frames_raw:
        if bool(fr.get("is_holdout", False)):
            continue
        rel_path = str(fr["file_path"])
        img_path = base_dir / rel_path
        im = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise FileNotFoundError(f"Missing view image: {img_path}")

        W = int(fr["width"])
        H = int(fr["height"])
        if im.ndim == 3 and im.shape[2] == 4:
            alpha_np = im[:, :, 3].astype(np.float32) * (1.0 / 255.0)
        else:
            alpha_np = np.ones(im.shape[:2], dtype=np.float32)
        if alpha_np.shape != (H, W):
            alpha_np = cv2.resize(alpha_np, (W, H), interpolation=cv2.INTER_AREA)
        alpha_np = np.clip(alpha_np, 0.0, 1.0)

        a_t = torch.from_numpy(np.ascontiguousarray(alpha_np)).to(device=device, dtype=torch.float32)
        a_dil = F.max_pool2d(a_t[None, None, :, :], kernel_size=3, stride=1, padding=1)[0, 0]

        R = np.asarray(fr["w2c_colmap_R"], dtype=np.float64)
        t = np.asarray(fr["w2c_colmap_t"], dtype=np.float64).reshape(3)
        C = -(R.T @ t)
        res = float(np.max(np.abs(R @ C + t)))
        if res > 1e-5:
            raise AssertionError(f"Camera extrinsics mismatch for {rel_path}: max|R@C+t|={res:.3e}")

        fname = Path(rel_path).name
        zoom = fr.get("zoom_scale")
        is_close = (
            bool(fr.get("roi"))
            or ("close" in fname.lower())
            or (zoom is not None and float(zoom) > 1.05)
        )

        R_list.append(R.astype(np.float32))
        t_list.append(t.astype(np.float32))
        C_list.append(C.astype(np.float32))
        K_list.append([float(fr["fl_x"]), float(fr["fl_y"]), float(fr["cx"]), float(fr["cy"])])
        WH_list.append((W, H))
        is_closeup_list.append(bool(is_close))
        names.append(fname)
        alphas_raw_gpu.append(a_t)
        alphas_dil_gpu.append(a_dil)

    n_views = len(names)
    if n_views == 0:
        raise RuntimeError(f"Zero non-holdout training views loaded from {meta_p}")

    return {
        "n_views": n_views,
        "n_closeups": int(sum(is_closeup_list)),
        "n_whole": int(n_views - sum(is_closeup_list)),
        "names": names,
        "R": np.stack(R_list, axis=0),             # [V, 3, 3] f32
        "R_flat": np.stack([r.reshape(9) for r in R_list], axis=0),  # [V, 9] f32
        "t": np.stack(t_list, axis=0),             # [V, 3] f32
        "C": np.stack(C_list, axis=0),             # [V, 3] f32
        "K": np.asarray(K_list, dtype=np.float32), # [V, 4] f32
        "WH": WH_list,                             # list[(W, H)]
        "is_closeup": np.asarray(is_closeup_list, dtype=bool),
        "alphas_raw": alphas_raw_gpu,              # list[[H_v, W_v] GPU f32]
        "alphas_dil": alphas_dil_gpu,              # list[[H_v, W_v] GPU f32]
    }


# ---------------------------------------------------------------------------
# Topology, Dust Filtering & Outward Orientation Utilities
# ---------------------------------------------------------------------------


def extract_interior_edges(faces: np.ndarray, n_verts: int) -> tuple[np.ndarray, np.ndarray]:
    """Return manifold interior edges `(ev[E,2], ef[E,2])` shared by exactly 2 faces."""
    if len(faces) == 0:
        return np.empty((0, 2), dtype=np.int32), np.empty((0, 2), dtype=np.int32)
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    e = np.vstack(
        [
            np.sort(np.column_stack([f0, f1]), axis=1),
            np.sort(np.column_stack([f1, f2]), axis=1),
            np.sort(np.column_stack([f2, f0]), axis=1),
        ]
    ).astype(np.int64)
    fi = np.tile(np.arange(len(faces), dtype=np.int64), 3)
    stride = max(int(n_verts), 1)
    keys = e[:, 0] * stride + e[:, 1]
    order = np.argsort(keys, kind="mergesort")
    ks, es, fs = keys[order], e[order], fi[order]
    sn = np.zeros(len(ks), dtype=bool)
    sp = np.zeros(len(ks), dtype=bool)
    sn2 = np.zeros(len(ks), dtype=bool)
    if len(ks) >= 2:
        sn[:-1] = ks[:-1] == ks[1:]
        sp[1:] = sn[:-1]
    if len(ks) >= 3:
        sn2[:-2] = ks[:-2] == ks[2:]
    idx = np.flatnonzero(sn & (~sp) & (~sn2))
    return es[idx].astype(np.int32), np.column_stack([fs[idx], fs[idx + 1]]).astype(np.int32)


def compute_face_components(faces: np.ndarray, n_verts: int) -> tuple[int, np.ndarray]:
    """Compute connected components of faces over all shared undirected edges."""
    nf = len(faces)
    if nf == 0:
        return 0, np.empty((0,), dtype=np.int32)
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    e = np.vstack(
        [
            np.sort(np.column_stack([f0, f1]), axis=1),
            np.sort(np.column_stack([f1, f2]), axis=1),
            np.sort(np.column_stack([f2, f0]), axis=1),
        ]
    ).astype(np.int64)
    fi = np.tile(np.arange(nf, dtype=np.int32), 3)
    stride = max(int(n_verts), 1)
    keys = e[:, 0] * stride + e[:, 1]
    order = np.argsort(keys, kind="mergesort")
    ks, fs = keys[order], fi[order]
    same = ks[:-1] == ks[1:]
    if not np.any(same):
        return nf, np.arange(nf, dtype=np.int32)
    u = fs[:-1][same]
    v = fs[1:][same]
    adj = csr_matrix(
        (np.ones(2 * len(u), dtype=np.int8), (np.concatenate([u, v]), np.concatenate([v, u]))),
        shape=(nf, nf),
    )
    n_comp, cid = connected_components(adj, directed=False)
    return int(n_comp), cid.astype(np.int32)


def compute_mesh_topology_metrics(verts: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    """Compute V, F, open_edges, non_manifold_edges, n_components, lcc_face_ratio, watertight, euler_characteristic, genus_est."""
    nv = int(len(verts))
    nf = int(len(faces))
    if nf == 0 or nv == 0:
        return {
            "V": nv,
            "F": nf,
            "open_edges": 0,
            "non_manifold_edges": 0,
            "n_components": 0,
            "lcc_face_ratio": 0.0,
            "watertight": False,
            "euler_characteristic": 0,
            "genus_est": 0.0,
        }
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    e = np.vstack(
        [
            np.sort(np.column_stack([f0, f1]), axis=1),
            np.sort(np.column_stack([f1, f2]), axis=1),
            np.sort(np.column_stack([f2, f0]), axis=1),
        ]
    ).astype(np.int64)
    stride = max(nv, 1)
    keys = e[:, 0] * stride + e[:, 1]
    _, counts = np.unique(keys, return_counts=True)
    n_edges = int(len(counts))
    open_edges = int(np.sum(counts == 1))
    non_manifold_edges = int(np.sum(counts > 2))

    n_comp, cid = compute_face_components(faces, nv)
    comp_counts = np.bincount(cid, minlength=max(n_comp, 1))
    lcc_ratio = float(comp_counts.max() / max(nf, 1)) if len(comp_counts) > 0 else 0.0
    watertight = bool(nf > 0 and open_edges == 0 and non_manifold_edges == 0)
    euler_characteristic = int(nv - n_edges + nf)
    genus_est = round(float(2 * int(n_comp) - euler_characteristic) / 2.0, 2)

    return {
        "V": nv,
        "F": nf,
        "open_edges": open_edges,
        "non_manifold_edges": non_manifold_edges,
        "n_components": int(n_comp),
        "lcc_face_ratio": round(lcc_ratio, 6),
        "watertight": watertight,
        "euler_characteristic": euler_characteristic,
        "genus_est": genus_est,
    }


def compact_mesh(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop unreferenced vertices and return contiguous (V,3) f32, (F,3) i32."""
    if len(faces) == 0 or len(verts) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    uv, inv = np.unique(faces, return_inverse=True)
    return (
        np.ascontiguousarray(verts[uv], dtype=np.float32),
        np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int32),
    )


def filter_dust_components(
    verts: np.ndarray,
    faces: np.ndarray,
    min_face_ratio: float = 0.0005,
    major_diag_ratio: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """
    Drop tiny dust components (< 0.05% of faces and not a major spatial structure).
    Always retains the largest connected component and any component whose bounding-box
    diagonal is >= `major_diag_ratio` of total mesh diagonal.
    """
    nf = len(faces)
    if nf == 0 or len(verts) == 0:
        return verts, faces, {"components_before": 0, "components_dropped": 0, "faces_dropped": 0}

    n_comp, cid = compute_face_components(faces, len(verts))
    if n_comp <= 1:
        return verts, faces, {"components_before": n_comp, "components_dropped": 0, "faces_dropped": 0}

    comp_counts = np.bincount(cid, minlength=n_comp)
    lcc_id = int(np.argmax(comp_counts))
    min_faces = float(min_face_ratio) * float(nf)
    mesh_diag = max(float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))), 1e-8)

    keep_comp = np.ones(n_comp, dtype=bool)
    for c in range(n_comp):
        if c == lcc_id:
            continue
        if comp_counts[c] < min_faces:
            cf = faces[cid == c]
            cv = verts[np.unique(cf)]
            c_diag = float(np.linalg.norm(cv.max(axis=0) - cv.min(axis=0)))
            if c_diag < major_diag_ratio * mesh_diag:
                keep_comp[c] = False

    keep_face = keep_comp[cid]
    dropped_comps = int(np.sum(~keep_comp))
    dropped_faces = int(np.sum(~keep_face))
    if dropped_faces == 0:
        return verts, faces, {
            "components_before": n_comp,
            "components_dropped": 0,
            "faces_dropped": 0,
        }
    v_new, f_new = compact_mesh(verts, faces[keep_face])
    return v_new, f_new, {
        "components_before": n_comp,
        "components_dropped": dropped_comps,
        "faces_dropped": dropped_faces,
    }


@torch.no_grad()
def orient_faces_outward(
    verts: np.ndarray,
    faces: np.ndarray,
    views: dict[str, Any],
    device: torch.device,
    depths_list: list[torch.Tensor] | None = None,
    vis_tol: float | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Enforce outward face winding per connected component:
      1) Closed 2-manifold components: enforce strictly positive signed volume.
      2) Open components: 18-view ray visibility voting (against splat depth maps if
         provided, otherwise against per-view mesh centroid Z-buffer).
    """
    nf = len(faces)
    nv = len(verts)
    if nf == 0 or nv == 0:
        return faces, {"closed_checked": 0, "closed_flipped": 0, "open_checked": 0, "open_flipped": 0}

    n_comp, cid = compute_face_components(faces, nv)
    mesh_diag = max(float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))), 1e-6)
    z_near = max(1e-3, 0.005 * mesh_diag)
    tol = float(vis_tol) if vis_tol is not None else max(0.01 * mesh_diag, 1e-3)

    # Identify closed components first; only compute ray votes if any open component exists
    is_closed = np.zeros(n_comp, dtype=bool)
    out = faces.copy()
    closed_checked = 0
    closed_flipped = 0

    for c in range(n_comp):
        mc = cid == c
        cf = out[mc]
        if len(cf) >= 4:
            ec = np.sort(np.vstack([cf[:, [0, 1]], cf[:, [1, 2]], cf[:, [2, 0]]]), axis=1).astype(np.int64)
            keys = ec[:, 0] * max(nv, 1) + ec[:, 1]
            _, cnts = np.unique(keys, return_counts=True)
            if bool(np.all(cnts == 2)):
                is_closed[c] = True
                closed_checked += 1
                uv = np.unique(cf)
                center = verts[uv].astype(np.float64).mean(axis=0)
                tv = verts[cf].astype(np.float64) - center[None, None, :]
                vol6 = float(np.sum(np.sum(tv[:, 0] * np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]), axis=1)))
                if vol6 < 0.0:
                    out[mc] = cf[:, [0, 2, 1]]
                    closed_flipped += 1

    open_checked = int(np.sum(~is_closed))
    open_flipped = 0
    if open_checked > 0:
        vt = torch.from_numpy(verts).to(device=device, dtype=torch.float32)
        ft = torch.from_numpy(out).to(device=device, dtype=torch.long)
        fc = (vt[ft[:, 0]] + vt[ft[:, 1]] + vt[ft[:, 2]]) / 3.0
        cr = torch.cross(vt[ft[:, 1]] - vt[ft[:, 0]], vt[ft[:, 2]] - vt[ft[:, 0]], dim=-1)
        fn = cr / cr.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        score = torch.zeros(nf, dtype=torch.float32, device=device)

        R_t = torch.from_numpy(views["R"]).to(device=device, dtype=torch.float32)
        t_t = torch.from_numpy(views["t"]).to(device=device, dtype=torch.float32)
        C_t = torch.from_numpy(views["C"]).to(device=device, dtype=torch.float32)

        for vi in range(int(views["n_views"])):
            W_v, H_v = views["WH"][vi]
            fx, fy, cx, cy = [float(x) for x in views["K"][vi]]
            pc = fc @ R_t[vi].T + t_t[vi][None, :]
            zv = pc[:, 2]
            iz = 1.0 / zv.clamp(min=1e-4)
            u = fx * (pc[:, 0] * iz) + cx
            v = fy * (pc[:, 1] * iz) + cy
            idx = torch.nonzero(
                (zv > z_near) & (u >= 0.0) & (u < float(W_v)) & (v >= 0.0) & (v < float(H_v)),
                as_tuple=False,
            ).squeeze(-1)
            if idx.numel() == 0:
                continue
            un = u[idx].floor().long().clamp(0, W_v - 1)
            vn = v[idx].floor().long().clamp(0, H_v - 1)
            z_sub = zv[idx]

            if depths_list is not None:
                dr = depths_list[vi][vn, un]
                vis = (dr > z_near) & ((z_sub - dr).abs() <= tol)
            else:
                # Self-occlusion Z-buffer on projected face centroids
                zbuf = torch.full((H_v * W_v,), float("inf"), dtype=torch.float32, device=device)
                pix = vn * W_v + un
                zbuf.scatter_reduce_(0, pix, z_sub, reduce="amin", include_self=True)
                dr = zbuf[pix]
                vis = (z_sub - dr) <= tol
                del zbuf

            if torch.any(vis):
                vi_i = idx[vis]
                vd = C_t[vi][None, :] - fc[vi_i]
                vd = vd / vd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                score[vi_i] += (fn[vi_i] * vd).sum(dim=-1)

        c_scores = np.bincount(cid, weights=score.cpu().numpy(), minlength=n_comp)
        del vt, ft, fc, cr, fn, score, R_t, t_t, C_t

        for c in range(n_comp):
            if is_closed[c]:
                continue
            if float(c_scores[c]) < -1e-6:
                mc = cid == c
                out[mc] = out[mc][:, [0, 2, 1]]
                open_flipped += 1

    return out, {
        "closed_checked": closed_checked,
        "closed_flipped": closed_flipped,
        "open_checked": open_checked,
        "open_flipped": open_flipped,
    }


# ---------------------------------------------------------------------------
# Method A: Adaptive 3D Opacity-Field Marching Tetrahedra + 18-View Alpha Hull
# ---------------------------------------------------------------------------


def _spatial_hash_unique_indices(pts: np.ndarray, lo: np.ndarray, cell: float) -> np.ndarray:
    """Return first-occurrence indices after quantizing `pts` to a 3D grid of step `cell`."""
    q = np.floor((pts - lo[None, :]) / max(float(cell), 1e-9)).astype(np.int64)
    q = np.maximum(q, 0)
    mx = int(q[:, 0].max()) + 2
    my = int(q[:, 1].max()) + 2
    mz = int(q[:, 2].max()) + 2
    if mx * my * mz < (1 << 61):
        keys = q[:, 0] + mx * (q[:, 1] + my * q[:, 2])
        _, idx = np.unique(keys, return_index=True)
    else:
        _, idx = np.unique(q, axis=0, return_index=True)
    return np.sort(idx)


def build_adaptive_delaunay_vertices(
    xyz: np.ndarray,
    scales: np.ndarray,
    quats_wxyz: np.ndarray,
    target_min: int = 65_000,
    target_max: int = 110_000,
    tangent_mult: float = 1.4,
    normal_mult: float = 1.8,
    bbox_pad_frac: float = 0.14,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Build adaptive 3D Delaunay vertices from active Gaussians:
      - Gaussian centers
      - Local ellipsoid support samples along principal axes (tangent +-1.4*s, normal +-1.8*s)
      - Spatial-hash deduplicated into [target_min, target_max]
      - Plus 8 padded bounding-box corners (guarantees closed convex hull exterior)
    """
    n_act = int(len(xyz))
    if n_act < 4:
        raise RuntimeError(f"Too few active splats ({n_act}) for 3D Delaunay triangulation")

    Rg = quat_wxyz_to_rotmat_np(quats_wxyz)  # (N, 3, 3), columns are principal axes
    order = np.argsort(scales, axis=1)       # ascending: 0=normal (min scale), 1,2=tangents
    row = np.arange(n_act)

    s_n = scales[row, order[:, 0]]
    s_t1 = scales[row, order[:, 1]]
    s_t2 = scales[row, order[:, 2]]

    ax_n = Rg[row, :, order[:, 0]]
    ax_t1 = Rg[row, :, order[:, 1]]
    ax_t2 = Rg[row, :, order[:, 2]]

    lo_s = xyz.min(axis=0).astype(np.float64)
    hi_s = xyz.max(axis=0).astype(np.float64)
    span_s = np.maximum(hi_s - lo_s, 1e-4)
    diag = float(np.linalg.norm(span_s))

    # Clamp extreme outlier scales so support samples stay local to the object
    max_step = 0.08 * diag
    step_n = np.clip(float(normal_mult) * s_n, 1e-5 * diag, max_step)[:, None]
    step_t1 = np.clip(float(tangent_mult) * s_t1, 1e-5 * diag, max_step)[:, None]
    step_t2 = np.clip(float(tangent_mult) * s_t2, 1e-5 * diag, max_step)[:, None]

    # Priority order: centers first, then normal offsets (bracketing thin surfaces), then tangents
    raw_pts = np.concatenate(
        [
            xyz,
            xyz + step_n * ax_n,
            xyz - step_n * ax_n,
            xyz + step_t1 * ax_t1,
            xyz - step_t1 * ax_t1,
            xyz + step_t2 * ax_t2,
            xyz - step_t2 * ax_t2,
        ],
        axis=0,
    ).astype(np.float32)

    lo_raw = raw_pts.min(axis=0).astype(np.float64)
    hi_raw = raw_pts.max(axis=0).astype(np.float64)
    span_raw = np.maximum(hi_raw - lo_raw, 1e-4)

    # Adaptive spatial hash cell search so deduplicated points land in [target_min, target_max]
    target_mid = 0.5 * float(target_min + target_max)
    c_lo = 1e-4 * diag
    c_hi = 0.05 * diag

    idx_lo = _spatial_hash_unique_indices(raw_pts, lo_raw, c_lo)
    if len(idx_lo) <= target_max:
        chosen_idx = idx_lo
        chosen_cell = c_lo
    else:
        # Ensure c_hi produces <= target_min points
        while len(_spatial_hash_unique_indices(raw_pts, lo_raw, c_hi)) > target_min and c_hi < diag:
            c_hi *= 2.0
        best_idx = idx_lo
        best_cell = c_lo
        best_err = abs(len(idx_lo) - target_mid)
        lo_b, hi_b = c_lo, c_hi
        for _ in range(12):
            mid = math.sqrt(lo_b * hi_b)
            idx_m = _spatial_hash_unique_indices(raw_pts, lo_raw, mid)
            cnt = len(idx_m)
            err = abs(cnt - target_mid)
            if err < best_err:
                best_err = err
                best_idx = idx_m
                best_cell = mid
            if target_min <= cnt <= target_max:
                best_idx = idx_m
                best_cell = mid
                break
            if cnt > target_max:
                lo_b = mid
            else:
                hi_b = mid
        chosen_idx = best_idx
        chosen_cell = best_cell

    dedup_pts = raw_pts[chosen_idx]

    # Append 8 padded bounding box corners so the Delaunay hull strictly encloses the scene
    pad = float(bbox_pad_frac) * span_raw
    b0 = (lo_raw - pad).astype(np.float32)
    b1 = (hi_raw + pad).astype(np.float32)
    corners = np.array(
        [
            [b0[0], b0[1], b0[2]],
            [b1[0], b0[1], b0[2]],
            [b0[0], b1[1], b0[2]],
            [b1[0], b1[1], b0[2]],
            [b0[0], b0[1], b1[2]],
            [b1[0], b0[1], b1[2]],
            [b0[0], b1[1], b1[2]],
            [b1[0], b1[1], b1[2]],
        ],
        dtype=np.float32,
    )
    all_verts = np.concatenate([dedup_pts, corners], axis=0).astype(np.float32)
    return all_verts, {
        "n_active_splats": n_act,
        "raw_candidates": int(len(raw_pts)),
        "dedup_vertices": int(len(dedup_pts)),
        "total_delaunay_vertices": int(len(all_verts)),
        "spatial_hash_cell": round(float(chosen_cell), 6),
        "bbox_lo": [round(float(x), 6) for x in b0],
        "bbox_hi": [round(float(x), 6) for x in b1],
    }


def build_empty_space_steiner_scaffold(
    b0: np.ndarray,
    b1: np.ndarray,
    evaluator: OpacityHullFieldEvaluator,
    grid_res: int = 64,
    min_dist_cells: float = 0.8,
    max_dist_cells: float = 6.0,
    max_near_pts: int = 45_000,
    outer_shell_pts: int = 2_000,
    max_interior_pts: int = 8_000,
    face_grid_n: int = 11,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Build empty-space + solid-interior Steiner scaffold covering `[b0, b1]`:
      1) Isotropic ~`grid_res`^3 3D grid evaluated against 18-view Alpha-Hull V_hull(x) on GPU.
      2) Keep empty-space points (V_hull == 0) within `[min_dist_cells*cell, max_dist_cells*cell]`
         of active splats (via cKDTree), capped to `max_near_pts` (preserving closest gap points).
      3) Keep a coarse subset (up to `max_interior_pts`, ~4k-10k pts) of uncarved grid points
         that are SOLID interior (`O_solid >= 0.75`) so solid interior tetrahedra are well-conditioned.
      4) Coarse outer shell (~`outer_shell_pts`): uniform 6-face bbox boundary shell (including
         all 8 corners, guaranteed exterior O=0) + subsampled far-field carved points.
    Returns `(near_empty_pts, outer_shell_pts_arr, interior_solid_pts, stats)`.
    """
    b0_f = np.asarray(b0, dtype=np.float64)
    b1_f = np.asarray(b1, dtype=np.float64)
    span_p = np.maximum(b1_f - b0_f, 1e-4)
    cell = float(np.max(span_p) / float(max(int(grid_res) - 1, 7)))

    nx = max(8, int(round(span_p[0] / cell)) + 1)
    ny = max(8, int(round(span_p[1] / cell)) + 1)
    nz = max(8, int(round(span_p[2] / cell)) + 1)
    xs = np.linspace(b0_f[0], b1_f[0], nx, dtype=np.float32)
    ys = np.linspace(b0_f[1], b1_f[1], ny, dtype=np.float32)
    zs = np.linspace(b0_f[2], b1_f[2], nz, dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]).astype(np.float32)
    rng = np.random.default_rng(int(seed))
    # Tiny deterministic jitter breaks regular-grid coplanarity in 3D Delaunay
    grid_pts = (grid_pts + rng.uniform(-1e-4 * cell, 1e-4 * cell, size=grid_pts.shape).astype(np.float32))

    carved_grid = evaluator.evaluate_hull_only(grid_pts)
    empty_pts = grid_pts[carved_grid]
    uncarved_pts = grid_pts[~carved_grid]
    n_grid_total = int(len(grid_pts))
    n_grid_carved = int(len(empty_pts))

    near_pts = np.empty((0, 3), dtype=np.float32)
    far_pts = np.empty((0, 3), dtype=np.float32)
    n_near_candidates = 0

    if n_grid_carved > 0:
        d_near, _ = evaluator.kdtree.query(empty_pts, k=1, workers=-1)
        d_lo = float(min_dist_cells) * cell
        d_hi = float(max_dist_cells) * cell
        near_mask = (d_near >= d_lo) & (d_near <= d_hi)
        far_mask = d_near > d_hi

        near_cand = empty_pts[near_mask]
        near_d = d_near[near_mask]
        n_near_candidates = int(len(near_cand))

        if n_near_candidates > int(max_near_pts):
            # Prioritize keeping the closest inter-branch gap points, subsample outer buffer
            tight_thresh = min(2.5 * cell, 0.5 * (d_lo + d_hi))
            tight_sel = near_d <= tight_thresh
            n_tight = int(np.sum(tight_sel))
            if n_tight >= int(max_near_pts):
                pick = rng.choice(np.flatnonzero(tight_sel), size=int(max_near_pts), replace=False)
                pick.sort()
                near_pts = near_cand[pick]
            else:
                tight_idx = np.flatnonzero(tight_sel)
                rem_idx = np.flatnonzero(~tight_sel)
                need = int(max_near_pts) - n_tight
                pick_rem = rng.choice(rem_idx, size=min(need, len(rem_idx)), replace=False)
                pick = np.sort(np.concatenate([tight_idx, pick_rem]))
                near_pts = near_cand[pick]
        else:
            near_pts = near_cand

        far_cand = empty_pts[far_mask]
        if len(far_cand) > 0:
            far_pts = far_cand

    # Coarse interior Steiner scaffold from uncarved solid grid points (O_solid >= 0.75)
    interior_pts = np.empty((0, 3), dtype=np.float32)
    n_interior_candidates = 0
    if len(uncarved_pts) > 0 and int(max_interior_pts) > 0 and evaluator.has_depth_field:
        o_unc = evaluator.evaluate_uncarved_occupancy(uncarved_pts)
        solid_cand = uncarved_pts[o_unc >= 0.75]
        if len(solid_cand) > 0:
            d_surf, _ = evaluator.kdtree.query(solid_cand, k=1, workers=-1)
            solid_cand = solid_cand[d_surf >= 0.35 * cell]
        n_interior_candidates = int(len(solid_cand))
        if n_interior_candidates > int(max_interior_pts):
            pick_i = rng.choice(n_interior_candidates, size=int(max_interior_pts), replace=False)
            pick_i.sort()
            interior_pts = solid_cand[pick_i]
        elif n_interior_candidates > 0:
            interior_pts = solid_cand

    # Coarse 6-face bounding-box shell (strictly includes all 8 padded bbox corners)
    fn = max(2, int(face_grid_n))
    fx = np.linspace(b0_f[0], b1_f[0], fn, dtype=np.float32)
    fy = np.linspace(b0_f[1], b1_f[1], fn, dtype=np.float32)
    fz = np.linspace(b0_f[2], b1_f[2], fn, dtype=np.float32)
    bx, by, bz = np.meshgrid(fx, fy, fz, indexing="ij")
    on_face = np.zeros((fn, fn, fn), dtype=bool)
    on_face[0, :, :] = on_face[-1, :, :] = True
    on_face[:, 0, :] = on_face[:, -1, :] = True
    on_face[:, :, 0] = on_face[:, :, -1] = True
    bbox_shell = np.column_stack([bx[on_face], by[on_face], bz[on_face]]).astype(np.float32)
    # Break coplanarity on the 6 outer bbox faces so Delaunay produces zero flat tets
    bbox_shell = (bbox_shell + rng.uniform(-1e-4 * cell, 1e-4 * cell, size=bbox_shell.shape).astype(np.float32))

    # Supplement bbox boundary shell with subsampled far-field carved points up to ~outer_shell_pts
    n_far_target = max(0, int(outer_shell_pts) - len(bbox_shell))
    if n_far_target > 0 and len(far_pts) > 0:
        if len(far_pts) > n_far_target:
            pick_f = rng.choice(len(far_pts), size=n_far_target, replace=False)
            pick_f.sort()
            far_sub = far_pts[pick_f]
        else:
            far_sub = far_pts
        outer_pts = np.concatenate([bbox_shell, far_sub], axis=0).astype(np.float32)
        n_far_kept = int(len(far_sub))
    else:
        outer_pts = bbox_shell
        n_far_kept = 0

    stats = {
        "scaffold_grid_shape": [int(nx), int(ny), int(nz)],
        "scaffold_grid_cell": round(float(cell), 6),
        "scaffold_grid_total": n_grid_total,
        "scaffold_grid_carved": n_grid_carved,
        "scaffold_near_candidates": n_near_candidates,
        "scaffold_near_empty_pts": int(len(near_pts)),
        "scaffold_interior_candidates": n_interior_candidates,
        "scaffold_interior_solid_pts": int(len(interior_pts)),
        "scaffold_bbox_face_pts": int(len(bbox_shell)),
        "scaffold_far_empty_pts": n_far_kept,
        "scaffold_outer_shell_pts": int(len(outer_pts)),
    }
    return (
        np.ascontiguousarray(near_pts, dtype=np.float32),
        np.ascontiguousarray(outer_pts, dtype=np.float32),
        np.ascontiguousarray(interior_pts, dtype=np.float32),
        stats,
    )


def build_positively_oriented_tets(verts: np.ndarray) -> np.ndarray:
    """Run 3D Delaunay triangulation and enforce positive signed volume on every tetrahedron."""
    tri = Delaunay(verts.astype(np.float64), qhull_options="QJ")
    tets = np.ascontiguousarray(tri.simplices, dtype=np.int32)
    v0 = verts[tets[:, 0]].astype(np.float64)
    v1 = verts[tets[:, 1]].astype(np.float64)
    v2 = verts[tets[:, 2]].astype(np.float64)
    v3 = verts[tets[:, 3]].astype(np.float64)
    det = np.sum((v1 - v0) * np.cross(v2 - v0, v3 - v0), axis=1)

    # Never drop simplices from the Delaunay complex (preserves topological watertightness)
    neg = det < 0.0
    if np.any(neg):
        tets[neg, 2], tets[neg, 3] = tets[neg, 3].copy(), tets[neg, 2].copy()
    return np.ascontiguousarray(tets, dtype=np.int32)


class OpacityHullFieldEvaluator:
    """
    Chunked GPU evaluator for:
      1) Solid CoMe-Depth + 18-View Alpha-Hull Signed Occupancy Field `O_solid(x) in [0, 1]`
         with smooth isosurface crossing at `tau = 0.50`, solid interior `O_solid = 1.0`,
         and thin-branch preservation (`max(O_solid, O_raw_splats)` only when uncarved,
         `front_c == 0`, and `O_solid < tau`).
         Falls back to continuous 3D Gaussian Opacity Field `O_raw(x)` if `depths_list is None`.
      2) Strengthened 18-View Alpha-Hull Carving V_hull(x):
         Dilate each view's GT alpha by 1 px (3x3 max filter).
         Carve O(x) = 0 if ANY view where point projects inside bounds sees
         dilated_alpha < alpha_carve_thresh (whole: 0.04) or < closeup_carve_thresh (closeup: 0.05).
    """

    def __init__(
        self,
        xyz_act: np.ndarray,
        scales_act: np.ndarray,
        quats_act: np.ndarray,
        opac_act: np.ndarray,
        views: dict[str, Any],
        device: torch.device,
        knn_k: int = 24,
        batch_size: int = 32_768,
        alpha_carve_thresh: float = 0.04,
        closeup_carve_thresh: float = 0.05,
        whole_carve_min_views: int = 1,
        depths_list: list[torch.Tensor] | None = None,
        scene_diag: float | None = None,
        tau: float = 0.50,
        base_clip_z: float | None = None,
        solid_depth_consensus: bool = False,
    ) -> None:
        self.device = device
        self.n_act = int(len(xyz_act))
        self.knn_k = min(int(knn_k), self.n_act)
        self.batch_size = max(1024, int(batch_size))
        self.alpha_carve_thresh = float(alpha_carve_thresh)
        self.closeup_carve_thresh = float(closeup_carve_thresh)
        self.whole_carve_min_views = max(1, int(whole_carve_min_views))
        self.tau = float(tau)
        self.base_clip_z: float | None = float(base_clip_z) if base_clip_z is not None else None
        self.solid_depth_consensus = bool(solid_depth_consensus)
        self.views = views

        self.kdtree = cKDTree(np.ascontiguousarray(xyz_act, dtype=np.float32))

        # Precompute whitened inverse covariance factor L_i = diag(1 / s_i) @ R_i^T
        # so ||L_i @ (x - mu_i)||^2 == (x - mu_i)^T Sigma_i^-1 (x - mu_i) >= 0.
        Rg = quat_wxyz_to_rotmat_np(quats_act)  # (N, 3, 3)
        inv_s = 1.0 / np.maximum(scales_act, 1e-5).astype(np.float32)  # (N, 3)
        L_np = np.transpose(Rg, (0, 2, 1)) * inv_s[:, :, None]  # (N, 3, 3)

        self.mu_t = torch.from_numpy(np.ascontiguousarray(xyz_act, dtype=np.float32)).to(device)
        self.L_t = torch.from_numpy(np.ascontiguousarray(L_np, dtype=np.float32)).to(device)
        self.opac_t = torch.from_numpy(
            np.ascontiguousarray(np.clip(opac_act, 0.0, 0.999999), dtype=np.float32)
        ).to(device)

        self.R_t = torch.from_numpy(views["R"]).to(device=device, dtype=torch.float32)
        self.t_t = torch.from_numpy(views["t"]).to(device=device, dtype=torch.float32)
        self.K_np = views["K"]
        self.WH = views["WH"]
        self.is_closeup = views["is_closeup"]
        self.alphas_raw = views["alphas_raw"]
        self.alphas_dil = views["alphas_dil"]
        self.n_views = int(views["n_views"])

        lo_p = np.percentile(xyz_act, 0.05, axis=0).astype(np.float64)
        hi_p = np.percentile(xyz_act, 99.95, axis=0).astype(np.float64)
        diag_auto = max(float(np.linalg.norm(hi_p - lo_p)), 1e-4)
        self.scene_diag = max(float(scene_diag), 1e-4) if scene_diag is not None else diag_auto
        span_est = np.maximum(hi_p - lo_p, 1e-4 * self.scene_diag)
        voxel_est = float(np.max(span_est)) / 255.0
        self.band = max(0.0070 * self.scene_diag, 1.6 * voxel_est)
        self.z_near = max(1e-3, 0.015 * self.scene_diag)

        pts_mean = xyz_act.mean(axis=0)[None, :]
        self.ref_px = max(
            float(
                np.median(
                    self.K_np[:, 0]
                    / np.maximum(np.linalg.norm(views["C"] - pts_mean, axis=1), self.z_near)
                )
            ),
            1e-3,
        )

        self.depths_list: list[torch.Tensor] | None = None
        self.disc_maps: list[torch.Tensor] = []
        self.has_depth_field = depths_list is not None and len(depths_list) == self.n_views
        if self.has_depth_field:
            assert depths_list is not None
            self.depths_list = [d.to(device=device, dtype=torch.float32) for d in depths_list]
            disc_thresh = max(3.5 * self.band, 0.012 * self.scene_diag)
            with torch.no_grad():
                for vi in range(self.n_views):
                    dv = self.depths_list[vi]
                    d_hi = torch.where(dv > self.z_near, dv, torch.full_like(dv, 1e9))
                    d_min3 = -F.max_pool2d(-d_hi[None, None, :, :], 3, stride=1, padding=1)[0, 0]
                    self.disc_maps.append(
                        (dv > self.z_near) & (d_min3 < 1e8) & ((dv - d_min3) > disc_thresh)
                    )
                    del d_hi, d_min3

    def solid_depth_consensus_settings(self) -> dict[str, Any]:
        """Return name and configuration for optional multi-view solid-depth consensus."""
        return {
            "enabled": bool(self.solid_depth_consensus),
            "name": SOLID_DEPTH_CONSENSUS_NAME,
            "min_views": int(SOLID_DEPTH_CONSENSUS_MIN_VIEWS),
            "huber_delta": float(SOLID_DEPTH_CONSENSUS_HUBER_DELTA),
            "eps": float(SOLID_DEPTH_CONSENSUS_EPS),
            "excludes_inband_discontinuity": True,
            "preserves_original_vote_thresholds": True,
        }

    @torch.no_grad()
    def _eval_hull_batch(
        self, pts_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate 18-view Alpha-Hull carving on a GPU batch `[B, 3]`."""
        bn = int(pts_t.shape[0])
        close_empty = torch.zeros((bn,), dtype=torch.int16, device=self.device)
        whole_empty = torch.zeros((bn,), dtype=torch.int16, device=self.device)

        for vi in range(self.n_views):
            W_v, H_v = self.WH[vi]
            fx, fy, cx, cy = [float(x) for x in self.K_np[vi]]
            pc = pts_t @ self.R_t[vi].T + self.t_t[vi][None, :]
            zv = pc[:, 2]
            iz = 1.0 / zv.clamp(min=1e-4)
            u = fx * (pc[:, 0] * iz) + cx
            v = fy * (pc[:, 1] * iz) + cy
            in_b = (zv > 1e-3) & (u >= 0.0) & (u < float(W_v)) & (v >= 0.0) & (v < float(H_v))
            if not torch.any(in_b):
                continue
            idx_in = torch.nonzero(in_b, as_tuple=False).squeeze(-1)
            un = u[idx_in].floor().long().clamp(0, W_v - 1)
            vn = v[idx_in].floor().long().clamp(0, H_v - 1)
            a_dil = self.alphas_dil[vi][vn, un]
            thr = self.closeup_carve_thresh if bool(self.is_closeup[vi]) else self.alpha_carve_thresh
            is_emp = a_dil < thr
            if torch.any(is_emp):
                emp_idx = idx_in[is_emp]
                if bool(self.is_closeup[vi]):
                    close_empty[emp_idx] += 1
                else:
                    whole_empty[emp_idx] += 1

        by_close = close_empty >= 1
        by_whole = whole_empty >= self.whole_carve_min_views
        carved_t = by_close | by_whole
        if self.base_clip_z is not None:
            carved_t = carved_t | (pts_t[:, 2] < self.base_clip_z)
        del close_empty, whole_empty
        return carved_t, by_close, by_whole

    @torch.no_grad()
    def _eval_solid_depth_batch(
        self, pts_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate Solid CoMe-Depth Signed Occupancy `O_solid(x) in [0, 1]`, `front_c`,
        and `obs_fg_c` on a GPU batch `[B, 3]` of uncarved points (`V_hull(x) == 1`).
        """
        assert self.depths_list is not None
        bn = int(pts_t.shape[0])
        t_sum = torch.zeros((bn,), dtype=torch.float32, device=self.device)
        w_sum = torch.zeros((bn,), dtype=torch.float32, device=self.device)
        front_c = torch.zeros((bn,), dtype=torch.int16, device=self.device)
        clear_front_c = torch.zeros((bn,), dtype=torch.int16, device=self.device)
        behind_c = torch.zeros((bn,), dtype=torch.int16, device=self.device)
        obs_fg_c = torch.zeros((bn,), dtype=torch.int16, device=self.device)

        use_consensus = self.solid_depth_consensus
        if use_consensus:
            cons_res = torch.zeros((self.n_views, bn), dtype=torch.float32, device=self.device)
            cons_w = torch.zeros((self.n_views, bn), dtype=torch.float32, device=self.device)
            cons_valid = torch.zeros((self.n_views, bn), dtype=torch.bool, device=self.device)
            has_disc_in_band = torch.zeros((bn,), dtype=torch.bool, device=self.device)

        band = self.band
        z_near = self.z_near
        ref_px = self.ref_px

        for vi in range(self.n_views):
            W_v, H_v = self.WH[vi]
            fx, fy, cx, cy = [float(x) for x in self.K_np[vi]]
            pc = pts_t @ self.R_t[vi].T + self.t_t[vi][None, :]
            zv = pc[:, 2]
            iz = 1.0 / zv.clamp(min=1e-4)
            u = fx * (pc[:, 0] * iz) + cx
            v = fy * (pc[:, 1] * iz) + cy
            idx = torch.nonzero(
                (zv > z_near)
                & (u >= 1.0)
                & (u < float(W_v) - 2.0)
                & (v >= 1.0)
                & (v < float(H_v) - 2.0),
                as_tuple=False,
            ).squeeze(-1)
            if idx.numel() == 0:
                continue

            dv_map = self.depths_list[vi]
            av_map = self.alphas_raw[vi]
            un = u[idx].floor().long().clamp(0, W_v - 1)
            vn = v[idx].floor().long().clamp(0, H_v - 1)
            a_s = av_map[vn, un]
            d_nn = dv_map[vn, un]

            uf = u[idx] - 0.5
            vf = v[idx] - 0.5
            u0 = uf.floor().long().clamp(0, W_v - 1)
            v0 = vf.floor().long().clamp(0, H_v - 1)
            u1 = (u0 + 1).clamp(0, W_v - 1)
            v1 = (v0 + 1).clamp(0, H_v - 1)
            fu = (uf - u0.float()).clamp(0.0, 1.0)
            fv = (vf - v0.float()).clamp(0.0, 1.0)
            d00 = dv_map[v0, u0]
            d01 = dv_map[v0, u1]
            d10 = dv_map[v1, u0]
            d11 = dv_map[v1, u1]
            d_min = torch.minimum(torch.minimum(d00, d01), torch.minimum(d10, d11))
            d_max = torch.maximum(torch.maximum(d00, d01), torch.maximum(d10, d11))
            bok = (d_min > z_near) & ((d_max - d_min) <= 2.5 * band)
            d_s = torch.where(
                bok,
                (1.0 - fu) * (1.0 - fv) * d00
                + fu * (1.0 - fv) * d01
                + (1.0 - fu) * fv * d10
                + fu * fv * d11,
                d_nn,
            )
            disc_s = self.disc_maps[vi][vn, un]
            zvi = zv[idx]

            has_d = (a_s >= 0.25) & (d_s > z_near)
            if torch.any(has_d):
                ai = idx[has_d]
                obs_fg_c[ai] += 1
                sdf_v = d_s[has_d] - zvi[has_d]
                da = disc_s[has_d]
                fa = ((~da) & (sdf_v > band)) | (da & (sdf_v > 2.5 * band))
                if torch.any(fa):
                    front_c[ai[fa]] += 1
                cfa = (~da) & (sdf_v > 1.5 * band)
                if torch.any(cfa):
                    clear_front_c[ai[cfa]] += 1
                bh = (~da) & (sdf_v < -0.35 * band)
                if torch.any(bh):
                    behind_c[ai[bh]] += 1
                in_band_any = (sdf_v >= -band) & (sdf_v <= band)
                if use_consensus:
                    disc_in_band = da & in_band_any
                    if torch.any(disc_in_band):
                        has_disc_in_band[ai[disc_in_band]] = True
                in_band = (~da) & in_band_any
                if torch.any(in_band):
                    bi = ai[in_band]
                    wv = (
                        ((fx / zvi[has_d][in_band].clamp(min=z_near)) / ref_px) ** 2
                    ).clamp(0.4, 6.0) * a_s[has_d][in_band]
                    rv = (sdf_v[in_band] / band).clamp(-1.0, 1.0)
                    t_sum[bi] += wv * rv
                    w_sum[bi] += wv
                    if use_consensus:
                        pos_w = wv > 0.0
                        if torch.any(pos_w):
                            bi_p = bi[pos_w]
                            cons_res[vi, bi_p] = rv[pos_w]
                            cons_w[vi, bi_p] = wv[pos_w]
                            cons_valid[vi, bi_p] = True

        # Preserve original carving/behind votes and threshold decisions based on original w_sum.
        is_air = (
            ((clear_front_c >= 2) & (w_sum < 1.2))
            | ((front_c >= 2) & (w_sum < 1.5))
            | ((front_c >= 2) & (behind_c == 0) & (w_sum < 0.8))
        )
        has_w = w_sum > 1e-4

        if use_consensus:
            valid_cnt = cons_valid.sum(dim=0)
            cons_mask = (valid_cnt >= SOLID_DEPTH_CONSENSUS_MIN_VIEWS) & (~has_disc_in_band)
            if torch.any(cons_mask):
                cons_idx = torch.nonzero(cons_mask, as_tuple=False).squeeze(-1)
                r_sub = cons_res[:, cons_idx].transpose(0, 1)
                w_sub = cons_w[:, cons_idx].transpose(0, 1)
                v_sub = cons_valid[:, cons_idx].transpose(0, 1)
                r_for_sort = torch.where(v_sub, r_sub, torch.full_like(r_sub, float("inf")))
                r_sorted, _ = torch.sort(r_for_sort, dim=1)
                cnt_sub = valid_cnt[cons_idx].long()
                lo_idx = ((cnt_sub - 1) // 2).unsqueeze(1)
                hi_idx = (cnt_sub // 2).unsqueeze(1)
                med = 0.5 * (
                    torch.gather(r_sorted, 1, lo_idx) + torch.gather(r_sorted, 1, hi_idx)
                )
                dev = (r_sub - med).abs().clamp(min=SOLID_DEPTH_CONSENSUS_EPS)
                huber = (SOLID_DEPTH_CONSENSUS_HUBER_DELTA / dev).clamp(max=1.0)
                w_eff = torch.where(v_sub, w_sub * huber, torch.zeros_like(w_sub))
                t_sum[cons_idx] = (w_eff * r_sub).sum(dim=1)
                w_sum[cons_idx] = w_eff.sum(dim=1)
                del (
                    cons_idx,
                    r_sub,
                    w_sub,
                    v_sub,
                    r_for_sort,
                    r_sorted,
                    cnt_sub,
                    lo_idx,
                    hi_idx,
                    med,
                    dev,
                    huber,
                    w_eff,
                )
            del cons_res, cons_w, cons_valid, has_disc_in_band, valid_cnt, cons_mask

        phi_norm = (t_sum / w_sum.clamp(min=1e-4)).clamp(-1.0, 1.0)
        o_band = 0.5 * (1.0 - phi_norm)
        min_bh_strict = min(3, max(2, self.n_views // 6))
        min_bh_loose = min(5, max(3, self.n_views // 4))
        min_fg_obs = max(4, self.n_views // 2)
        is_deep = (obs_fg_c >= min_fg_obs) & (
            ((front_c == 0) & (behind_c >= min_bh_strict))
            | ((front_c <= 1) & (behind_c >= min_bh_loose))
        )
        o_solid = torch.where(
            is_air,
            torch.zeros_like(t_sum),
            torch.where(
                has_w,
                o_band,
                torch.where(is_deep, torch.ones_like(t_sum), torch.zeros_like(t_sum)),
            ),
        )
        del t_sum, w_sum, clear_front_c, behind_c, is_air, has_w, phi_norm, o_band, is_deep
        return o_solid, front_c, obs_fg_c

    @torch.no_grad()
    def _eval_raw_opacity_np(self, pts_np: np.ndarray) -> np.ndarray:
        """Evaluate uncarved continuous 3D Gaussian opacity field `O_raw(x)` on a chunk."""
        if len(pts_np) == 0:
            return np.empty((0,), dtype=np.float32)
        _, nn_idx = self.kdtree.query(pts_np, k=self.knn_k, workers=-1)
        if self.knn_k == 1:
            nn_idx = nn_idx[:, None]
        pts_t = torch.from_numpy(pts_np).to(self.device, dtype=torch.float32)
        idx_t = torch.from_numpy(np.ascontiguousarray(nn_idx, dtype=np.int64)).to(self.device)
        dx = pts_t[:, None, :] - self.mu_t[idx_t]                      # [B, K, 3]
        L_sub = self.L_t[idx_t]                                        # [B, K, 3, 3]
        u_w = torch.matmul(L_sub, dx.unsqueeze(-1)).squeeze(-1)        # [B, K, 3]
        m2 = (u_w * u_w).sum(dim=-1).clamp(max=80.0)                   # [B, K]
        alpha_k = (self.opac_t[idx_t] * torch.exp(-0.5 * m2)).clamp(0.0, 0.999999)
        o_raw = (-torch.expm1(torch.log1p(-alpha_k).sum(dim=-1))).clamp(0.0, 1.0)
        res = o_raw.cpu().numpy()
        del pts_t, idx_t, dx, L_sub, u_w, m2, alpha_k, o_raw
        return res

    @torch.no_grad()
    def _eval_uncarved_chunk_np(self, pts_np: np.ndarray) -> np.ndarray:
        """Evaluate uncarved solid occupancy (with thin-branch O_raw preservation) on a chunk."""
        if len(pts_np) == 0:
            return np.empty((0,), dtype=np.float32)
        if self.base_clip_z is not None:
            above = pts_np[:, 2] >= self.base_clip_z
            if not np.all(above):
                out = np.zeros((len(pts_np),), dtype=np.float32)
                if np.any(above):
                    out[above] = self._eval_uncarved_chunk_np(
                        np.ascontiguousarray(pts_np[above], dtype=np.float32)
                    )
                return out
        if not self.has_depth_field:
            return self._eval_raw_opacity_np(pts_np)
        pts_t = torch.from_numpy(pts_np).to(self.device, dtype=torch.float32)
        o_solid_t, front_c_t, obs_fg_c_t = self._eval_solid_depth_batch(pts_t)
        o_comb = o_solid_t.cpu().numpy()
        twig_sel = ((front_c_t == 0) & (obs_fg_c_t >= 2) & (o_solid_t < self.tau)).cpu().numpy()
        del pts_t, o_solid_t, front_c_t, obs_fg_c_t
        if np.any(twig_sel):
            o_raw_twig = self._eval_raw_opacity_np(
                np.ascontiguousarray(pts_np[twig_sel], dtype=np.float32)
            )
            o_comb[twig_sel] = np.maximum(o_comb[twig_sel], o_raw_twig)
        return o_comb

    @torch.no_grad()
    def evaluate_hull_only(self, query_pts: np.ndarray, chunk_size: int = 65_536) -> np.ndarray:
        """Fast GPU-only 18-view Alpha-Hull carve mask (`True` iff V_hull(x) == 0)."""
        m = int(len(query_pts))
        if m == 0:
            return np.empty((0,), dtype=bool)
        carved_out = np.empty((m,), dtype=bool)
        step = max(4096, int(chunk_size))
        for b0 in range(0, m, step):
            b1 = min(m, b0 + step)
            pts_t = torch.from_numpy(np.ascontiguousarray(query_pts[b0:b1], dtype=np.float32)).to(
                self.device, dtype=torch.float32
            )
            carved_t, by_close, by_whole = self._eval_hull_batch(pts_t)
            carved_out[b0:b1] = carved_t.cpu().numpy()
            del pts_t, carved_t, by_close, by_whole
        return carved_out

    @torch.no_grad()
    def evaluate_raw_only(self, query_pts: np.ndarray) -> np.ndarray:
        """Evaluate uncarved `O_raw(x)` in GPU chunks."""
        m = int(len(query_pts))
        if m == 0:
            return np.empty((0,), dtype=np.float32)
        o_out = np.empty((m,), dtype=np.float32)
        for b0 in range(0, m, self.batch_size):
            b1 = min(m, b0 + self.batch_size)
            pts_b_np = np.ascontiguousarray(query_pts[b0:b1], dtype=np.float32)
            o_out[b0:b1] = self._eval_raw_opacity_np(pts_b_np)
        return o_out

    @torch.no_grad()
    def evaluate_uncarved_occupancy(self, query_pts: np.ndarray) -> np.ndarray:
        """Evaluate uncarved `O_solid(x)` (+ thin-branch `O_raw` fallback) in GPU chunks."""
        m = int(len(query_pts))
        if m == 0:
            return np.empty((0,), dtype=np.float32)
        o_out = np.empty((m,), dtype=np.float32)
        for b0 in range(0, m, self.batch_size):
            b1 = min(m, b0 + self.batch_size)
            pts_b_np = np.ascontiguousarray(query_pts[b0:b1], dtype=np.float32)
            o_out[b0:b1] = self._eval_uncarved_chunk_np(pts_b_np)
        return o_out

    @torch.no_grad()
    def evaluate(
        self, query_pts: np.ndarray, return_details: bool = False
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, int]]:
        """
        Evaluate `O(x)` and boolean `carved(x)` for `query_pts` `(M, 3)` float32 in chunks.
        Evaluates Alpha-Hull V_hull(x) first and skips occupancy work on already-carved points.
        Peak GPU VRAM remains well below 2 GB for `batch_size = 32768, K = 24`.
        """
        m = int(len(query_pts))
        if m == 0:
            empty_f = np.empty((0,), dtype=np.float32)
            empty_b = np.empty((0,), dtype=bool)
            if return_details:
                return empty_f, empty_b, {
                    "evaluated": 0,
                    "carved_total": 0,
                    "carved_by_closeup": 0,
                    "carved_by_whole": 0,
                }
            return empty_f, empty_b

        o_out = np.zeros((m,), dtype=np.float32)
        carved_out = np.empty((m,), dtype=bool)
        c_close_total = 0
        c_whole_total = 0

        for b0 in range(0, m, self.batch_size):
            b1 = min(m, b0 + self.batch_size)
            pts_b_np = np.ascontiguousarray(query_pts[b0:b1], dtype=np.float32)
            pts_t = torch.from_numpy(pts_b_np).to(self.device, dtype=torch.float32)

            # (1) 18-View Alpha-Hull Carving V_hull(x)
            carved_t, by_close, by_whole = self._eval_hull_batch(pts_t)
            carved_b = carved_t.cpu().numpy()
            carved_out[b0:b1] = carved_b
            if return_details:
                c_close_total += int(by_close.sum().item())
                c_whole_total += int(by_whole.sum().item())
            del pts_t, carved_t, by_close, by_whole

            # (2) Solid CoMe-Depth Occupancy (or raw Gaussian opacity fallback) on uncarved points
            keep = ~carved_b
            if np.any(keep):
                o_keep = self._eval_uncarved_chunk_np(
                    np.ascontiguousarray(pts_b_np[keep], dtype=np.float32)
                )
                o_out[b0:b1][keep] = o_keep

        if return_details:
            return o_out, carved_out, {
                "evaluated": m,
                "carved_total": int(np.sum(carved_out)),
                "carved_by_closeup": c_close_total,
                "carved_by_whole": c_whole_total,
            }
        return o_out, carved_out

    def release(self) -> None:
        del self.mu_t, self.L_t, self.opac_t, self.R_t, self.t_t
        self.disc_maps.clear()
        self.depths_list = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def _detect_bridging_tets_and_edges(
    del_verts: np.ndarray,
    tets: np.ndarray,
    o_verts: np.ndarray,
    evaluator: OpacityHullFieldEvaluator,
    tau: float,
    bbox_diag: float,
    spatial_hash_cell: float,
    bridge_edge_diag_frac: float = 0.055,
    bridge_centroid_opac_thresh: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """
    Identify bridging tetrahedra (`>= 2` inside corners) and bridging inside-inside edges
    whose centroid/midpoint fails V_hull == 1 (carved by any view) OR spans longer than
    `bridge_edge_diag_frac * bbox_diag` with `O_raw < bridge_centroid_opac_thresh`.
    Returns `(bridge_pts, bridge_scores, n_bridge_tets, n_bridge_edges)`.
    """
    inside = o_verts >= float(tau)
    in_cnt = (
        inside[tets[:, 0]].astype(np.int8)
        + inside[tets[:, 1]].astype(np.int8)
        + inside[tets[:, 2]].astype(np.int8)
        + inside[tets[:, 3]].astype(np.int8)
    )
    cand_tets = tets[in_cnt >= 2]
    if len(cand_tets) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.float32), 0, 0

    long_thresh = float(bridge_edge_diag_frac) * float(bbox_diag)
    opac_thresh = float(bridge_centroid_opac_thresh)

    # (a) Solid-bridge centroids:
    #   - in_cnt == 4: 4-corner tet centroid (entire tet is solid interior)
    #   - in_cnt == 3: 3-inside-corner triangular face centroid (solid triangle crossing gap)
    #   (in_cnt == 2 boundary tets have 2 exterior corners pulling the 4-corner centroid into air,
    #    so their solid strut is checked accurately via inside-inside edge midpoints in (b) below.)
    cent_list: list[np.ndarray] = []
    clen_list: list[np.ndarray] = []

    t4 = tets[in_cnt == 4]
    if len(t4) > 0:
        tv4 = del_verts[t4]
        c4 = tv4.mean(axis=1).astype(np.float32)
        me4 = np.zeros((len(t4),), dtype=np.float32)
        for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
            np.maximum(me4, np.linalg.norm(tv4[:, a] - tv4[:, b], axis=1), out=me4)
        cent_list.append(c4)
        clen_list.append(me4)

    t3 = tets[in_cnt == 3]
    if len(t3) > 0:
        in3 = inside[t3]  # (M3, 4) with exactly 3 True per row
        idx3 = np.flatnonzero(in3).reshape(-1, 3) % 4
        rows3 = np.arange(len(t3), dtype=np.int32)[:, None]
        tri3 = del_verts[t3[rows3, idx3]]  # (M3, 3, 3)
        c3 = tri3.mean(axis=1).astype(np.float32)
        me3 = np.maximum(
            np.maximum(
                np.linalg.norm(tri3[:, 0] - tri3[:, 1], axis=1),
                np.linalg.norm(tri3[:, 1] - tri3[:, 2], axis=1),
            ),
            np.linalg.norm(tri3[:, 2] - tri3[:, 0], axis=1),
        ).astype(np.float32)
        cent_list.append(c3)
        clen_list.append(me3)

    if cent_list:
        centroids = np.concatenate(cent_list, axis=0).astype(np.float32)
        max_edge = np.concatenate(clen_list, axis=0).astype(np.float32)
        c_carved = evaluator.evaluate_hull_only(centroids)
        c_long_sel = (~c_carved) & (max_edge > long_thresh)
        c_bridge = c_carved.copy()
        if np.any(c_long_sel):
            c_oraw = evaluator.evaluate_uncarved_occupancy(centroids[c_long_sel])
            c_bridge[c_long_sel] = c_oraw < opac_thresh
        n_bridge_tets = int(np.sum(c_bridge))
        bridge_centroids = centroids[c_bridge]
        bridge_cent_lens = max_edge[c_bridge]
    else:
        n_bridge_tets = 0
        bridge_centroids = np.empty((0, 3), dtype=np.float32)
        bridge_cent_lens = np.empty((0,), dtype=np.float32)

    # (b) Unique inside-inside edges from all tets with >= 2 inside vertices
    n_del = int(len(del_verts))
    e_u_list: list[np.ndarray] = []
    e_v_list: list[np.ndarray] = []
    for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        ua = cand_tets[:, a]
        vb = cand_tets[:, b]
        both_in = inside[ua] & inside[vb]
        if np.any(both_in):
            e_u_list.append(ua[both_in])
            e_v_list.append(vb[both_in])

    if e_u_list:
        eu = np.concatenate(e_u_list, axis=0)
        ev = np.concatenate(e_v_list, axis=0)
        lo_e = np.minimum(eu, ev).astype(np.int64)
        hi_e = np.maximum(eu, ev).astype(np.int64)
        keys = lo_e * n_del + hi_e
        uniq_k = np.unique(keys)
        uu = (uniq_k // n_del).astype(np.int32)
        vv = (uniq_k % n_del).astype(np.int32)
        elen = np.linalg.norm(del_verts[uu] - del_verts[vv], axis=1).astype(np.float32)

        min_check_edge = max(1.5 * float(spatial_hash_cell), 0.004 * float(bbox_diag))
        check_sel = elen > min_check_edge
        if np.any(check_sel):
            uu_c = uu[check_sel]
            vv_c = vv[check_sel]
            elen_c = elen[check_sel]
            mids = (0.5 * (del_verts[uu_c] + del_verts[vv_c])).astype(np.float32)
            m_carved = evaluator.evaluate_hull_only(mids)
            m_long_sel = (~m_carved) & (elen_c > long_thresh)
            m_bridge = m_carved.copy()
            if np.any(m_long_sel):
                m_oraw = evaluator.evaluate_uncarved_occupancy(mids[m_long_sel])
                m_bridge[m_long_sel] = m_oraw < opac_thresh
            n_bridge_edges = int(np.sum(m_bridge))
            bridge_mids = mids[m_bridge]
            bridge_mid_lens = elen_c[m_bridge]
        else:
            n_bridge_edges = 0
            bridge_mids = np.empty((0, 3), dtype=np.float32)
            bridge_mid_lens = np.empty((0,), dtype=np.float32)
    else:
        n_bridge_edges = 0
        bridge_mids = np.empty((0, 3), dtype=np.float32)
        bridge_mid_lens = np.empty((0,), dtype=np.float32)

    if len(bridge_centroids) == 0 and len(bridge_mids) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.float32), n_bridge_tets, n_bridge_edges

    pts_all = np.concatenate([bridge_mids, bridge_centroids], axis=0).astype(np.float32)
    scores_all = np.concatenate([bridge_mid_lens, bridge_cent_lens], axis=0).astype(np.float32)
    return pts_all, scores_all, n_bridge_tets, n_bridge_edges


def refine_bridging_tets_with_steiner(
    del_verts: np.ndarray,
    tets: np.ndarray,
    o_verts: np.ndarray,
    carved_verts: np.ndarray,
    vert_carve_stats: dict[str, int],
    evaluator: OpacityHullFieldEvaluator,
    tau: float,
    bbox_diag: float,
    spatial_hash_cell: float,
    max_iters: int = 2,
    bridge_edge_diag_frac: float = 0.055,
    bridge_centroid_opac_thresh: float = 0.25,
    max_add_per_iter: int = 30_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int], dict[str, Any]]:
    """
    Watertight Delaunay Steiner refinement:
    Whenever any tetrahedron or inside-inside edge bridges across empty sky (V_hull == 0)
    or spans `> bridge_edge_diag_frac * bbox_diag` with `O_raw < bridge_centroid_opac_thresh`,
    inject its empty-space midpoint/centroid into `del_verts`, evaluate only the newly added
    Steiner vertices, and re-triangulate Delaunay. Marching Tetrahedra then runs on the refined
    simplicial complex without deleting any individual tets, preserving 100% watertightness.
    """
    iters_run = 0
    total_added = 0
    init_bridge_tets = 0
    init_bridge_edges = 0
    dedup_step = max(0.5 * float(spatial_hash_cell), 1e-4 * float(bbox_diag))
    min_sep = max(0.35 * float(spatial_hash_cell), 1e-4 * float(bbox_diag))

    for it in range(int(max_iters)):
        cand_pts, cand_scores, n_bt, n_be = _detect_bridging_tets_and_edges(
            del_verts=del_verts,
            tets=tets,
            o_verts=o_verts,
            evaluator=evaluator,
            tau=tau,
            bbox_diag=bbox_diag,
            spatial_hash_cell=spatial_hash_cell,
            bridge_edge_diag_frac=bridge_edge_diag_frac,
            bridge_centroid_opac_thresh=bridge_centroid_opac_thresh,
        )
        if it == 0:
            init_bridge_tets = n_bt
            init_bridge_edges = n_be
        if len(cand_pts) == 0:
            break

        # Prioritize longest spanning bridges first before deduplicating
        order = np.argsort(-cand_scores)
        cand_pts = cand_pts[order]
        idx_u = _spatial_hash_unique_indices(cand_pts, cand_pts.min(axis=0).astype(np.float64), dedup_step)
        cand_pts = cand_pts[idx_u]

        # Exclude candidates too close to existing Delaunay vertices
        existing_tree = cKDTree(del_verts)
        d_exist, _ = existing_tree.query(cand_pts, k=1, workers=-1)
        cand_pts = cand_pts[d_exist >= min_sep]
        if len(cand_pts) == 0:
            break

        if len(cand_pts) > int(max_add_per_iter):
            cand_pts = cand_pts[: int(max_add_per_iter)]

        cand_pts = np.ascontiguousarray(cand_pts, dtype=np.float32)
        o_new, c_new, stats_new = evaluator.evaluate(cand_pts, return_details=True)
        # Keep strictly exterior Steiner vertices only (should be ~100% of cand_pts)
        ext_sel = o_new < float(tau)
        if not np.any(ext_sel):
            break
        cand_pts = cand_pts[ext_sel]
        o_new = o_new[ext_sel]
        c_new = c_new[ext_sel]

        del_verts = np.ascontiguousarray(np.concatenate([del_verts, cand_pts], axis=0), dtype=np.float32)
        o_verts = np.ascontiguousarray(np.concatenate([o_verts, o_new], axis=0), dtype=np.float32)
        carved_verts = np.ascontiguousarray(np.concatenate([carved_verts, c_new], axis=0), dtype=bool)
        vert_carve_stats = {
            "evaluated": int(len(del_verts)),
            "carved_total": int(np.sum(carved_verts)),
            "carved_by_closeup": int(vert_carve_stats["carved_by_closeup"] + stats_new["carved_by_closeup"]),
            "carved_by_whole": int(vert_carve_stats["carved_by_whole"] + stats_new["carved_by_whole"]),
        }

        tets = build_positively_oriented_tets(del_verts)
        iters_run += 1
        total_added += int(len(cand_pts))
        if len(cand_pts) < 64:
            break

    # Final diagnostic count of remaining bridging tets/edges after refinement
    _, _, rem_bt, rem_be = _detect_bridging_tets_and_edges(
        del_verts=del_verts,
        tets=tets,
        o_verts=o_verts,
        evaluator=evaluator,
        tau=tau,
        bbox_diag=bbox_diag,
        spatial_hash_cell=spatial_hash_cell,
        bridge_edge_diag_frac=bridge_edge_diag_frac,
        bridge_centroid_opac_thresh=bridge_centroid_opac_thresh,
    )
    refine_stats = {
        "bridge_refine_iters_run": int(iters_run),
        "bridge_tets_initial": int(init_bridge_tets),
        "bridge_edges_initial": int(init_bridge_edges),
        "bridge_steiner_added": int(total_added),
        "bridge_tets_remaining": int(rem_bt),
        "bridge_edges_remaining": int(rem_be),
    }
    return del_verts, tets, o_verts, carved_verts, vert_carve_stats, refine_stats


def _build_masked_tet_adj(tets: np.ndarray, mask: np.ndarray, n_v: int) -> csr_matrix:
    """Build undirected Delaunay vertex adjacency over edges whose endpoints both satisfy `mask`."""
    u_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        ua = tets[:, a]
        vb = tets[:, b]
        keep = mask[ua] & mask[vb]
        if np.any(keep):
            u_list.append(ua[keep])
            v_list.append(vb[keep])
    if not u_list:
        return csr_matrix((n_v, n_v), dtype=np.int8)
    u = np.concatenate(u_list, axis=0)
    v = np.concatenate(v_list, axis=0)
    rows = np.concatenate([u, v], axis=0)
    cols = np.concatenate([v, u], axis=0)
    return csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(n_v, n_v),
    )


def fill_delaunay_cavities_and_drop_specks(
    tets: np.ndarray,
    o_verts: np.ndarray,
    carved_verts: np.ndarray,
    tau: float,
    bbox_face_start: int,
    bbox_face_end: int,
    min_inside_component_verts: int = 4,
) -> dict[str, int]:
    """
    Delaunay Topological Cavity Fill & Isolated Inside-Speck Cleanup (in-place on `o_verts`, `carved_verts`):
      1) Find connected components of OUTSIDE vertices (`o_verts < tau`) on the Delaunay graph.
         Any outside component NOT connected to the outer bbox shell (`bbox_face_start:bbox_face_end`)
         is a trapped internal cavity -> flip `o_verts = 0.95`, `carved_verts = False`.
      2) Find connected components of INSIDE vertices (`o_verts >= tau`) on the Delaunay graph.
         Drop tiny isolated inside-vertex specks (`< min_inside_component_verts` vertices) not
         touching the main body -> flip `o_verts = 0.0`.
    """
    n_v = int(len(o_verts))
    if n_v == 0 or len(tets) == 0:
        return {
            "cavity_components_filled": 0,
            "cavity_verts_filled": 0,
            "inside_speck_components_dropped": 0,
            "inside_speck_verts_dropped": 0,
        }

    # Ensure outer bbox shell remains strictly exterior
    o_verts[bbox_face_start:bbox_face_end] = np.float32(0.0)
    carved_verts[bbox_face_start:bbox_face_end] = True

    # (1) Cavity fill on OUTSIDE connected components
    out_mask = o_verts < float(tau)
    n_cav_comps = 0
    n_cav_verts = 0
    if np.any(out_mask) and bbox_face_end > bbox_face_start:
        adj_out = _build_masked_tet_adj(tets, out_mask, n_v)
        n_out_comp, lbl_out = connected_components(adj_out, directed=False)
        bbox_lbls = np.unique(lbl_out[bbox_face_start:bbox_face_end])
        is_ext = np.zeros(n_out_comp, dtype=bool)
        is_ext[bbox_lbls] = True
        trapped = out_mask & (~is_ext[lbl_out])
        n_cav_verts = int(np.sum(trapped))
        if n_cav_verts > 0:
            n_cav_comps = int(len(np.unique(lbl_out[trapped])))
            o_verts[trapped] = np.float32(0.95)
            carved_verts[trapped] = False

    # (2) Drop tiny isolated inside-vertex specks (< min_inside_component_verts) not touching main body
    in_mask = o_verts >= float(tau)
    n_speck_comps = 0
    n_speck_verts = 0
    if np.any(in_mask) and int(min_inside_component_verts) > 1:
        adj_in = _build_masked_tet_adj(tets, in_mask, n_v)
        n_in_comp, lbl_in = connected_components(adj_in, directed=False)
        in_idx = np.flatnonzero(in_mask)
        comp_sizes = np.bincount(lbl_in[in_idx], minlength=n_in_comp)
        main_comp = int(np.argmax(comp_sizes))
        drop_comp = (comp_sizes > 0) & (comp_sizes < int(min_inside_component_verts))
        drop_comp[main_comp] = False
        specks = in_mask & drop_comp[lbl_in]
        n_speck_verts = int(np.sum(specks))
        if n_speck_verts > 0:
            n_speck_comps = int(np.sum(drop_comp))
            o_verts[specks] = np.float32(0.0)

    return {
        "cavity_components_filled": n_cav_comps,
        "cavity_verts_filled": n_cav_verts,
        "inside_speck_components_dropped": n_speck_comps,
        "inside_speck_verts_dropped": n_speck_verts,
    }


def run_marching_tetrahedra_with_binary_search(
    del_verts: np.ndarray,
    tets: np.ndarray,
    o_verts: np.ndarray,
    carved_verts: np.ndarray,
    evaluator: OpacityHullFieldEvaluator,
    tau: float = 0.45,
    bs_steps: int = 6,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Vectorized Marching Tetrahedra with strict sorted-edge vertex deduplication
    and `bs_steps`-step Binary Search on every unique sign-changing edge.
    """
    n_del = int(len(del_verts))
    inside = o_verts >= float(tau)
    mask = (
        inside[tets[:, 0]].astype(np.uint8)
        | (inside[tets[:, 1]].astype(np.uint8) << 1)
        | (inside[tets[:, 2]].astype(np.uint8) << 2)
        | (inside[tets[:, 3]].astype(np.uint8) << 3)
    )
    active_sel = (mask > 0) & (mask < 15)
    act_tets = tets[active_sel]
    act_mask = mask[active_sel]
    n_active_tets = int(len(act_tets))

    if n_active_tets == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.int32),
            {"active_tets": 0, "unique_sign_edges": 0, "bs_steps": int(bs_steps), "bs_carved_out_edges": 0},
        )

    tri_counts = MT_TRI_COUNT[act_mask]
    has_tri2 = tri_counts == 2

    # Emit triangle 1 for all active tets, triangle 2 for 2-in/2-out quad tets
    le1 = MT_TRI_TABLE[act_mask, 0, :]  # (A, 3) local edge indices in 0..5
    t1_idx = np.arange(n_active_tets, dtype=np.int32)
    if np.any(has_tri2):
        t2_idx = np.flatnonzero(has_tri2).astype(np.int32)
        le2 = MT_TRI_TABLE[act_mask[t2_idx], 1, :]
        tri_tet_ids = np.concatenate([t1_idx, t2_idx], axis=0)
        tri_local_edges = np.concatenate([le1, le2], axis=0)
    else:
        tri_tet_ids = t1_idx
        tri_local_edges = le1

    # Map each (tet, local_edge) to sorted global vertex pair (min(u,v), max(u,v))
    local_v0 = TET_LOCAL_EDGES[tri_local_edges, 0]  # (F, 3)
    local_v1 = TET_LOCAL_EDGES[tri_local_edges, 1]  # (F, 3)
    g_u = act_tets[tri_tet_ids[:, None], local_v0]  # (F, 3)
    g_v = act_tets[tri_tet_ids[:, None], local_v1]  # (F, 3)
    e_lo = np.minimum(g_u, g_v).astype(np.int64)
    e_hi = np.maximum(g_u, g_v).astype(np.int64)
    edge_keys = e_lo * int(n_del) + e_hi

    # Strict edge deduplication -> watertight shared vertices across adjacent tetrahedra
    uniq_keys, inv_idx = np.unique(edge_keys.ravel(), return_inverse=True)
    faces = inv_idx.reshape(-1, 3).astype(np.int32)
    uniq_u = (uniq_keys // int(n_del)).astype(np.int32)
    uniq_v = (uniq_keys % int(n_del)).astype(np.int32)

    # Set up binary search brackets: p_in has O >= tau, p_out has O < tau
    u_is_in = inside[uniq_u]
    in_idx = np.where(u_is_in, uniq_u, uniq_v)
    out_idx = np.where(u_is_in, uniq_v, uniq_u)

    p_in = del_verts[in_idx].copy()
    p_out = del_verts[out_idx].copy()
    o_in = o_verts[in_idx].copy()
    o_out = o_verts[out_idx].copy()
    carved_out = carved_verts[out_idx].copy()

    for _ in range(int(bs_steps)):
        p_mid = (0.5 * (p_in + p_out)).astype(np.float32)
        o_mid, c_mid = evaluator.evaluate(p_mid, return_details=False)
        mid_in = o_mid >= float(tau)
        not_in = ~mid_in
        if np.any(mid_in):
            p_in[mid_in] = p_mid[mid_in]
            o_in[mid_in] = o_mid[mid_in]
        if np.any(not_in):
            p_out[not_in] = p_mid[not_in]
            o_out[not_in] = o_mid[not_in]
            carved_out[not_in] = c_mid[not_in]

    # Final sub-interval interpolation (linear when smooth, midpoint on hard alpha-hull step)
    # Clamp strictly inside (0, 1) so o_in == tau cannot collapse distinct edge crossings onto a corner.
    denom = o_in - o_out
    smooth = (~carved_out) & (denom > 1e-5)
    t_lin = np.full((len(uniq_keys),), 0.5, dtype=np.float32)
    if np.any(smooth):
        t_lin[smooth] = np.clip((o_in[smooth] - float(tau)) / denom[smooth], 0.02, 0.98)
    verts = (p_in + t_lin[:, None] * (p_out - p_in)).astype(np.float32)

    return verts, faces, {
        "active_tets": n_active_tets,
        "unique_sign_edges": int(len(uniq_keys)),
        "bs_steps": int(bs_steps),
        "bs_carved_out_edges": int(np.sum(carved_out)),
    }


def extract_method_a_mt(
    splats: dict[str, Any],
    views: dict[str, Any],
    device: torch.device,
    tau: float = 0.50,
    min_opac: float = 0.08,
    knn_k: int = 24,
    eval_batch_size: int = 32_768,
    bs_steps: int = 6,
    target_min_verts: int = 65_000,
    target_max_verts: int = 110_000,
    alpha_carve_thresh: float = 0.04,
    closeup_carve_thresh: float = 0.05,
    whole_carve_min_views: int = 1,
    scaffold_grid_res: int = 64,
    scaffold_min_dist_cells: float = 0.8,
    scaffold_max_dist_cells: float = 6.0,
    scaffold_max_near: int = 45_000,
    scaffold_outer_pts: int = 2_000,
    scaffold_max_interior: int = 8_000,
    bridge_refine_iters: int = 2,
    bridge_edge_diag_frac: float = 0.055,
    bridge_centroid_opac_thresh: float = 0.25,
    depths_list: list[torch.Tensor] | None = None,
    depths_for_orient: list[torch.Tensor] | None = None,
    flat_base_clip: bool = True,
    base_clip_z: float | None = None,
    solid_depth_consensus: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run complete Method A (Solid CoMe-Depth + Alpha-Hull Marching Tetrahedra + Steiner Scaffold + Cavity Fill)."""
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    act_mask = splats["opac"] >= float(min_opac)
    if int(np.sum(act_mask)) < 16:
        act_mask = np.ones(len(splats["xyz"]), dtype=bool)

    xyz_act = np.ascontiguousarray(splats["xyz"][act_mask], dtype=np.float32)
    scales_act = np.ascontiguousarray(splats["scales"][act_mask], dtype=np.float32)
    quats_act = np.ascontiguousarray(splats["quats_wxyz"][act_mask], dtype=np.float32)
    opac_act = np.ascontiguousarray(splats["opac"][act_mask], dtype=np.float32)
    bbox_diag = max(float(np.linalg.norm(xyz_act.max(axis=0) - xyz_act.min(axis=0))), 1e-4)
    lo_pct = np.percentile(xyz_act, 0.05, axis=0).astype(np.float64)
    hi_pct = np.percentile(xyz_act, 99.95, axis=0).astype(np.float64)
    scene_diag = max(float(np.linalg.norm(hi_pct - lo_pct)), 1e-4)

    resolved_base_clip_z: float | None
    if base_clip_z is not None:
        resolved_base_clip_z = float(base_clip_z)
    elif flat_base_clip:
        resolved_base_clip_z = float(np.percentile(xyz_act[:, 2], 0.5))
    else:
        resolved_base_clip_z = None

    if depths_for_orient is None and depths_list is not None:
        depths_for_orient = depths_list

    # (0) Build GPU Solid CoMe-Depth + 18-View Alpha-Hull evaluator BEFORE Delaunay so scaffold can query V_hull & O_solid
    evaluator = OpacityHullFieldEvaluator(
        xyz_act=xyz_act,
        scales_act=scales_act,
        quats_act=quats_act,
        opac_act=opac_act,
        views=views,
        device=device,
        knn_k=knn_k,
        batch_size=eval_batch_size,
        alpha_carve_thresh=alpha_carve_thresh,
        closeup_carve_thresh=closeup_carve_thresh,
        whole_carve_min_views=whole_carve_min_views,
        depths_list=depths_list,
        scene_diag=scene_diag,
        tau=tau,
        base_clip_z=resolved_base_clip_z,
        solid_depth_consensus=solid_depth_consensus,
    )

    # (1) Adaptive surface vertices + Empty-Space & Interior Steiner Scaffold + 3D Delaunay
    t_scaf0 = time.perf_counter()
    del_verts_base, sample_stats = build_adaptive_delaunay_vertices(
        xyz_act,
        scales_act,
        quats_act,
        target_min=target_min_verts,
        target_max=target_max_verts,
    )
    surf_verts = del_verts_base[:-8]
    b0 = del_verts_base[-8:].min(axis=0)
    b1 = del_verts_base[-8:].max(axis=0)

    near_empty_pts, outer_shell_pts, interior_solid_pts, scaffold_stats = build_empty_space_steiner_scaffold(
        b0=b0,
        b1=b1,
        evaluator=evaluator,
        grid_res=scaffold_grid_res,
        min_dist_cells=scaffold_min_dist_cells,
        max_dist_cells=scaffold_max_dist_cells,
        max_near_pts=scaffold_max_near,
        outer_shell_pts=scaffold_outer_pts,
        max_interior_pts=scaffold_max_interior,
    )
    # Inject horizontal exterior Steiner grid just below z_base so Delaunay tetrahedra
    # cross the z = z_base plane cleanly and MT binary search snaps the bottom cap flat.
    base_steiner_pts = np.empty((0, 3), dtype=np.float32)
    if resolved_base_clip_z is not None:
        sh_cell = max(float(sample_stats["spatial_hash_cell"]), 1e-4 * scene_diag)
        z_span = max(float(xyz_act[:, 2].max() - xyz_act[:, 2].min()), 1e-4)
        base_foot = xyz_act[xyz_act[:, 2] <= resolved_base_clip_z + 0.03 * z_span]
        if len(base_foot) < 8:
            base_foot = xyz_act[xyz_act[:, 2] <= float(np.percentile(xyz_act[:, 2], 5.0))]
        xy_margin = max(2.0 * sh_cell, 0.02 * scene_diag)
        x_lo = max(float(b0[0]) + 1e-4, float(base_foot[:, 0].min()) - xy_margin)
        x_hi = min(float(b1[0]) - 1e-4, float(base_foot[:, 0].max()) + xy_margin)
        y_lo = max(float(b0[1]) + 1e-4, float(base_foot[:, 1].min()) - xy_margin)
        y_hi = min(float(b1[1]) - 1e-4, float(base_foot[:, 1].max()) + xy_margin)
        if x_hi > x_lo and y_hi > y_lo:
            step_xy = max(sh_cell, 0.005 * scene_diag)
            nx_b = int(np.clip(round((x_hi - x_lo) / step_xy) + 1, 12, 48))
            ny_b = int(np.clip(round((y_hi - y_lo) / step_xy) + 1, 12, 48))
            gx_b, gy_b = np.meshgrid(
                np.linspace(x_lo, x_hi, nx_b, dtype=np.float32),
                np.linspace(y_lo, y_hi, ny_b, dtype=np.float32),
                indexing="ij",
            )
            z_plane = max(float(b0[2]) + 1e-4, resolved_base_clip_z - 0.5 * sh_cell)
            rng_b = np.random.default_rng(1337)
            jit_xy = rng_b.uniform(-1e-4 * sh_cell, 1e-4 * sh_cell, size=(nx_b * ny_b, 2)).astype(np.float32)
            jit_z = rng_b.uniform(-1e-4 * sh_cell, 1e-4 * sh_cell, size=(nx_b * ny_b,)).astype(np.float32)
            z_vals = np.minimum(
                np.full((nx_b * ny_b,), z_plane, dtype=np.float32) + jit_z,
                np.float32(resolved_base_clip_z - 1e-5),
            )
            base_steiner_pts = np.column_stack(
                [gx_b.ravel() + jit_xy[:, 0], gy_b.ravel() + jit_xy[:, 1], z_vals]
            ).astype(np.float32)

    n_surf = int(len(surf_verts))
    n_interior = int(len(interior_solid_pts))
    n_near = int(len(near_empty_pts))
    n_base_steiner = int(len(base_steiner_pts))
    n_bbox_face = int(scaffold_stats["scaffold_bbox_face_pts"])
    del_verts = np.ascontiguousarray(
        np.concatenate(
            [surf_verts, interior_solid_pts, near_empty_pts, base_steiner_pts, outer_shell_pts],
            axis=0,
        ),
        dtype=np.float32,
    )
    t_scaf = time.perf_counter() - t_scaf0

    t_del0 = time.perf_counter()
    tets = build_positively_oriented_tets(del_verts)
    t_del = time.perf_counter() - t_del0

    # (2) Evaluate O(x) + 18-View Alpha-Hull Carving V_hull(x) on all Delaunay vertices
    t_eval0 = time.perf_counter()
    o_verts, carved_verts, vert_carve_stats = evaluator.evaluate(del_verts, return_details=True)
    # Guarantee the 6-face padded bounding-box shell (including all 8 corners) is strictly exterior (O = 0)
    bbox_face_start = n_surf + n_interior + n_near + n_base_steiner
    bbox_face_end = bbox_face_start + n_bbox_face
    o_verts[bbox_face_start:bbox_face_end] = 0.0
    carved_verts[bbox_face_start:bbox_face_end] = True
    vert_carve_stats["carved_total"] = int(np.sum(carved_verts))
    t_eval = time.perf_counter() - t_eval0

    # (3) Watertight Bridging-Tet & Bridging-Edge Steiner Refinement
    t_ref0 = time.perf_counter()
    del_verts, tets, o_verts, carved_verts, vert_carve_stats, refine_stats = refine_bridging_tets_with_steiner(
        del_verts=del_verts,
        tets=tets,
        o_verts=o_verts,
        carved_verts=carved_verts,
        vert_carve_stats=vert_carve_stats,
        evaluator=evaluator,
        tau=tau,
        bbox_diag=bbox_diag,
        spatial_hash_cell=float(sample_stats["spatial_hash_cell"]),
        max_iters=bridge_refine_iters,
        bridge_edge_diag_frac=bridge_edge_diag_frac,
        bridge_centroid_opac_thresh=bridge_centroid_opac_thresh,
    )
    t_ref = time.perf_counter() - t_ref0

    # (3.5) Delaunay Topological Cavity Fill & Isolated Inside-Speck Removal
    t_cav0 = time.perf_counter()
    cavity_stats = fill_delaunay_cavities_and_drop_specks(
        tets=tets,
        o_verts=o_verts,
        carved_verts=carved_verts,
        tau=tau,
        bbox_face_start=bbox_face_start,
        bbox_face_end=bbox_face_end,
        min_inside_component_verts=4,
    )
    vert_carve_stats["carved_total"] = int(np.sum(carved_verts))
    t_cav = time.perf_counter() - t_cav0

    sample_stats.update(scaffold_stats)
    sample_stats["base_steiner_pts"] = n_base_steiner
    sample_stats["total_delaunay_vertices"] = int(len(del_verts))

    # (4) Vectorized Marching Tetrahedra + 6-Step Binary Search + Watertight Edge Dedup
    t_mt0 = time.perf_counter()
    verts, faces, mt_stats = run_marching_tetrahedra_with_binary_search(
        del_verts=del_verts,
        tets=tets,
        o_verts=o_verts,
        carved_verts=carved_verts,
        evaluator=evaluator,
        tau=tau,
        bs_steps=bs_steps,
    )
    t_mt = time.perf_counter() - t_mt0
    consensus_settings = evaluator.solid_depth_consensus_settings()
    evaluator.release()

    # (5) Dust filtering + outward winding enforcement
    verts, faces, dust_stats = filter_dust_components(verts, faces, min_face_ratio=0.0005)
    faces, orient_stats = orient_faces_outward(
        verts=verts,
        faces=faces,
        views=views,
        device=device,
        depths_list=depths_for_orient,
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        torch.cuda.empty_cache()
    else:
        peak_vram_mb = 0.0

    elapsed_s = time.perf_counter() - t0
    topo = compute_mesh_topology_metrics(verts, faces)
    summary = {
        **topo,
        "runtime_s": round(float(elapsed_s), 3),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "tau": float(tau),
        "min_opac": float(min_opac),
        "knn_k": int(min(knn_k, len(xyz_act))),
        "n_tetrahedra": int(len(tets)),
        "uses_solid_depth_field": bool(depths_list is not None and len(depths_list) == int(views["n_views"])),
        "solid_depth_consensus": bool(solid_depth_consensus),
        "solid_depth_consensus_settings": consensus_settings,
        "base_clip_z": round(float(resolved_base_clip_z), 6) if resolved_base_clip_z is not None else None,
        "timings_s": {
            "scaffold_s": round(t_scaf, 3),
            "delaunay_s": round(t_del, 3),
            "field_eval_s": round(t_eval, 3),
            "bridge_refine_s": round(t_ref, 3),
            "cavity_fill_s": round(t_cav, 3),
            "mt_and_bsearch_s": round(t_mt, 3),
        },
        "sampling_stats": sample_stats,
        "carve_stats": {
            "alpha_carve_thresh": float(alpha_carve_thresh),
            "closeup_carve_thresh": float(closeup_carve_thresh),
            "whole_carve_min_views": int(whole_carve_min_views),
            "delaunay_verts_evaluated": int(vert_carve_stats["evaluated"]),
            "delaunay_verts_carved": int(vert_carve_stats["carved_total"]),
            "delaunay_verts_carved_by_closeup": int(vert_carve_stats["carved_by_closeup"]),
            "delaunay_verts_carved_by_whole": int(vert_carve_stats["carved_by_whole"]),
            "delaunay_verts_inside_tau": int(np.sum(o_verts >= float(tau))),
            **refine_stats,
            **cavity_stats,
            "active_tets": int(mt_stats["active_tets"]),
            "unique_sign_edges": int(mt_stats["unique_sign_edges"]),
            "bs_steps": int(mt_stats["bs_steps"]),
            "bs_carved_out_edges": int(mt_stats["bs_carved_out_edges"]),
            "dust_components_dropped": int(dust_stats["components_dropped"]),
            "dust_faces_dropped": int(dust_stats["faces_dropped"]),
        },
        "orient_stats": orient_stats,
    }
    return verts, faces, summary


# ---------------------------------------------------------------------------
# Method B: Old-Pipeline A/B Baseline (18-View Depth + 256^3 TSDF + Marching Cubes)
# ---------------------------------------------------------------------------


def load_stage4_depth_mod(mod_path: Path = DEFAULT_STAGE4_MOD) -> Any:
    """Dynamically load `mod_s4_01_depth_and_voting.py` to reuse `DepthZBufEngine`."""
    p = Path(mod_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing Stage 4 DepthZBufEngine module: {p}")
    spec = importlib.util.spec_from_file_location("stage4_mod_s4_01_depth", str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec from {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@torch.no_grad()
def _gate_and_repair_single_depth(
    depth: torch.Tensor,
    render_alpha: torch.Tensor,
    gt_alpha: torch.Tensor,
    scene_diag: float,
    gt_thresh: float = 0.30,
    render_thresh: float = 0.20,
) -> torch.Tensor:
    """Gate background depth and repair isolated 5x5 punch-throughs (matches s5v2_01)."""
    z_near = max(1e-3, 0.015 * float(scene_diag))
    punch_tol = max(1e-4, 0.008 * float(scene_diag))
    out = torch.where(
        torch.isfinite(depth)
        & (gt_alpha >= gt_thresh)
        & (render_alpha >= render_thresh)
        & (depth > z_near),
        depth,
        torch.zeros_like(depth),
    )
    H, W = out.shape
    valid = (out > z_near) & torch.isfinite(out)
    pad = F.pad(
        torch.where(valid, out, torch.full_like(out, float("inf"))),
        (2, 2, 2, 2),
        value=float("inf"),
    )
    patches = pad.unfold(0, 5, 1).unfold(1, 5, 1).reshape(H, W, 25)
    ps, _ = torch.sort(patches, dim=-1)
    cnt = torch.isfinite(ps).sum(dim=-1)
    lo = torch.gather(ps, -1, ((cnt - 1).clamp(min=0) // 2).long().unsqueeze(-1)).squeeze(-1)
    hi = torch.gather(ps, -1, (cnt.clamp(min=1) // 2).long().unsqueeze(-1)).squeeze(-1)
    d_med = 0.5 * (lo + hi)
    has_med = (cnt > 0) & torch.isfinite(d_med)
    d_safe = torch.where(has_med, d_med, torch.zeros_like(out))
    agree = (torch.isfinite(patches) & ((patches - d_safe.unsqueeze(-1)).abs() <= punch_tol)).sum(dim=-1)
    fix = has_med & (
        ((~valid) & (gt_alpha > 0.85) & (cnt >= 12))
        | (valid & (render_alpha < 0.50) & (gt_alpha > 0.85) & (agree >= 14) & ((out - d_safe) > punch_tol))
        | (valid & (agree >= 20) & ((out - d_safe).abs() > punch_tol))
    )
    return torch.where(fix, d_safe, out)


@torch.no_grad()
def render_multiview_depths_mixed_res(
    splats: dict[str, Any],
    views: dict[str, Any],
    device: torch.device,
    stage4_mod_path: Path = DEFAULT_STAGE4_MOD,
    batch_size: int = 2,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """
    Render median/z-buffer depths & alpha maps for all 18 views at each view's native
    resolution (e.g. 512x512 whole + 768x768 closeups) using `DepthZBufEngine`.
    """
    s4 = load_stage4_depth_mod(stage4_mod_path)
    engine = s4.DepthZBufEngine(cu_path=s4.DEFAULT_CU_PATH)
    dev = engine.device

    xyz_t = torch.from_numpy(np.ascontiguousarray(splats["xyz"], dtype=np.float32)).to(dev)
    sc_t = torch.from_numpy(np.ascontiguousarray(splats["scales"], dtype=np.float32)).to(dev)
    q_t = torch.from_numpy(np.ascontiguousarray(splats["quats_wxyz"], dtype=np.float32)).to(dev)
    op_t = torch.from_numpy(np.ascontiguousarray(splats["opacity_logit"], dtype=np.float32)).to(dev)
    R_flat_t = torch.from_numpy(np.ascontiguousarray(views["R_flat"], dtype=np.float32)).to(dev)
    C_t = torch.from_numpy(np.ascontiguousarray(views["C"], dtype=np.float32)).to(dev)
    K_t = torch.from_numpy(np.ascontiguousarray(views["K"], dtype=np.float32)).to(dev)

    act = splats["opac"] >= 0.08
    pts_ref = splats["xyz"][act] if int(np.sum(act)) >= 16 else splats["xyz"]
    scene_diag = max(float(np.linalg.norm(pts_ref.max(axis=0) - pts_ref.min(axis=0))), 1e-4)

    n_views = int(views["n_views"])
    depths_out: list[torch.Tensor] = [torch.empty(0)] * n_views
    alphas_out: list[torch.Tensor] = [torch.empty(0)] * n_views

    # Group view indices by native (W, H) so DepthZBufEngine renders at exact resolution
    res_groups: dict[tuple[int, int], list[int]] = {}
    for vi, wh in enumerate(views["WH"]):
        res_groups.setdefault(wh, []).append(vi)

    bs = max(1, int(batch_size))
    for (W_g, H_g), idx_list in res_groups.items():
        for start in range(0, len(idx_list), bs):
            chunk_ids = idx_list[start : start + bs]
            idx_t = torch.tensor(chunk_ids, dtype=torch.long, device=dev)
            d_b, a_b, _ = engine.render_depth_zbuf_batch(
                xyz_t=xyz_t,
                scales_t=sc_t,
                quats_t=q_t,
                opacity_logit_t=op_t,
                cam_R_t=R_flat_t[idx_t],
                cam_C_t=C_t[idx_t],
                cam_K_t=K_t[idx_t],
                W=int(W_g),
                H=int(H_g),
            )
            for bi, vi in enumerate(chunk_ids):
                gt_a = views["alphas_raw"][vi].to(dev)
                repaired = _gate_and_repair_single_depth(d_b[bi], a_b[bi], gt_a, scene_diag)
                depths_out[vi] = repaired.to(device)
                alphas_out[vi] = a_b[bi].to(device)
            del d_b, a_b, idx_t

    del xyz_t, sc_t, q_t, op_t, R_flat_t, C_t, K_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return depths_out, alphas_out


@torch.no_grad()
def fuse_tsdf_256_and_extract_mesh(
    splats: dict[str, Any],
    depths_list: list[torch.Tensor],
    views: dict[str, Any],
    device: torch.device,
    grid_res: int = 256,
    trunc_voxels: float = 2.0,
    slab_z: int = 16,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Old-Pipeline A/B Baseline: Chunked GPU 256^3 Uniform-Voxel TSDF Fusion + Marching Cubes
    + Outward Winding (peak VRAM < 2.5 GB).
    """
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    act = splats["opac"] >= 0.08
    pts_act = splats["xyz"][act] if int(np.sum(act)) >= 16 else splats["xyz"]
    lo = np.percentile(pts_act, 0.01, axis=0).astype(np.float64)
    hi = np.percentile(pts_act, 99.99, axis=0).astype(np.float64)
    scene_diag = max(float(np.linalg.norm(hi - lo)), 1e-4)
    z_near = max(1e-3, 0.015 * scene_diag)

    span = np.maximum(hi - lo, 1e-4 * scene_diag)
    lo_p, hi_p = lo - 0.06 * span, hi + 0.06 * span
    span_p = hi_p - lo_p
    voxel = float(np.max(span_p) / float(max(int(grid_res) - 1, 7)))
    nx, ny, nz = [max(8, min(int(grid_res), int(math.ceil(s / voxel)) + 1)) for s in span_p]
    origin = lo_p.astype(np.float32)
    trunc = float(trunc_voxels) * voxel

    n_views = int(views["n_views"])
    R_t = torch.from_numpy(views["R"]).to(device=device, dtype=torch.float32)
    t_t = torch.from_numpy(views["t"]).to(device=device, dtype=torch.float32)
    K_all = views["K"]
    pts_mean = pts_act.mean(axis=0)[None, :]
    ref_px = max(
        float(np.median(K_all[:, 0] / np.maximum(np.linalg.norm(views["C"] - pts_mean, axis=1), z_near))),
        1e-3,
    )

    # Precompute per-view depth discontinuity maps
    disc_maps: list[torch.Tensor] = []
    disc_thresh = max(3.5 * trunc, 0.012 * scene_diag)
    for vi in range(n_views):
        dv = depths_list[vi]
        d_hi = torch.where(dv > z_near, dv, torch.full_like(dv, 1e9))
        d_min3 = -F.max_pool2d(-d_hi[None, None, :, :], 3, stride=1, padding=1)[0, 0]
        disc_maps.append((dv > z_near) & (d_min3 < 1e8) & ((dv - d_min3) > disc_thresh))
        del d_hi, d_min3

    xs = torch.arange(nx, device=device, dtype=torch.float32) * voxel + float(origin[0])
    ys = torch.arange(ny, device=device, dtype=torch.float32) * voxel + float(origin[1])
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    gxf, gyf = gx.reshape(-1), gy.reshape(-1)
    tsdf = np.ones((nx, ny, nz), dtype=np.float32)

    carved_voxels = 0
    fused_band_voxels = 0
    deep_fill_voxels = 0

    for z0 in range(0, nz, max(1, int(slab_z))):
        z1 = min(z0 + max(1, int(slab_z)), nz)
        dz = z1 - z0
        nv = nx * ny * dz
        zs = torch.arange(z0, z1, device=device, dtype=torch.float32) * voxel + float(origin[2])
        pts = torch.stack(
            [
                gxf[:, None].expand(nx * ny, dz).reshape(-1),
                gyf[:, None].expand(nx * ny, dz).reshape(-1),
                zs[None, :].expand(nx * ny, dz).reshape(-1),
            ],
            dim=-1,
        )
        t_sum = torch.zeros(nv, dtype=torch.float32, device=device)
        w_sum = torch.zeros(nv, dtype=torch.float32, device=device)
        out_c = torch.zeros(nv, dtype=torch.int16, device=device)
        front_c = torch.zeros(nv, dtype=torch.int16, device=device)
        behind_c = torch.zeros(nv, dtype=torch.int16, device=device)

        for vi in range(n_views):
            W_v, H_v = views["WH"][vi]
            fx, fy, cx, cy = [float(x) for x in K_all[vi]]
            pc = pts @ R_t[vi].T + t_t[vi][None, :]
            zv = pc[:, 2]
            iz = 1.0 / zv.clamp(min=1e-4)
            u = fx * (pc[:, 0] * iz) + cx
            v = fy * (pc[:, 1] * iz) + cy
            idx = torch.nonzero(
                (zv > z_near) & (u >= 1.0) & (u < float(W_v) - 2.0) & (v >= 1.0) & (v < float(H_v) - 2.0),
                as_tuple=False,
            ).squeeze(-1)
            if idx.numel() == 0:
                continue

            dv_map = depths_list[vi]
            av_map = views["alphas_raw"][vi]
            un = u[idx].floor().long().clamp(0, W_v - 1)
            vn = v[idx].floor().long().clamp(0, H_v - 1)
            a_s = av_map[vn, un]
            d_nn = dv_map[vn, un]

            uf = u[idx] - 0.5
            vf = v[idx] - 0.5
            u0 = uf.floor().long().clamp(0, W_v - 1)
            v0 = vf.floor().long().clamp(0, H_v - 1)
            u1 = (u0 + 1).clamp(0, W_v - 1)
            v1 = (v0 + 1).clamp(0, H_v - 1)
            fu = (uf - u0.float()).clamp(0.0, 1.0)
            fv = (vf - v0.float()).clamp(0.0, 1.0)
            d00 = dv_map[v0, u0]
            d01 = dv_map[v0, u1]
            d10 = dv_map[v1, u0]
            d11 = dv_map[v1, u1]
            d_min = torch.minimum(torch.minimum(d00, d01), torch.minimum(d10, d11))
            d_max = torch.maximum(torch.maximum(d00, d01), torch.maximum(d10, d11))
            bok = (d_min > z_near) & ((d_max - d_min) <= 2.5 * trunc)
            d_s = torch.where(
                bok,
                (1.0 - fu) * (1.0 - fv) * d00
                + fu * (1.0 - fv) * d01
                + (1.0 - fu) * fv * d10
                + fu * fv * d11,
                d_nn,
            )
            disc_s = disc_maps[vi][vn, un]
            zvi = zv[idx]

            is_air = a_s < 0.04
            if torch.any(is_air):
                out_c[idx[is_air]] += 1
            has_d = (a_s >= 0.25) & (d_s > z_near)
            if torch.any(has_d):
                ai = idx[has_d]
                sdf = d_s[has_d] - zvi[has_d]
                da = disc_s[has_d]
                fa = ((~da) & (sdf > trunc)) | (da & (sdf > 2.5 * trunc))
                if torch.any(fa):
                    front_c[ai[fa]] += 1
                bh = (~da) & (sdf < -0.45 * trunc)
                if torch.any(bh):
                    behind_c[ai[bh]] += 1
                band = (~da) & (sdf >= -trunc) & (sdf <= trunc)
                if torch.any(band):
                    bi = ai[band]
                    wv = (((fx / zvi[has_d][band].clamp(min=z_near)) / ref_px) ** 2).clamp(0.4, 6.0) * a_s[has_d][band]
                    t_sum[bi] += wv * (sdf[band] / trunc).clamp(-1.0, 1.0)
                    w_sum[bi] += wv

        min_bh = min(4, max(2, n_views // 6))
        has_w = w_sum > 1e-4
        deep = (~has_w) & (out_c == 0) & (((front_c == 0) & (behind_c >= 2)) | ((front_c <= 1) & (behind_c >= min_bh)))
        slab = torch.where(
            has_w,
            (t_sum / w_sum.clamp(min=1e-4)).clamp(-1.0, 1.0),
            torch.where(deep, -torch.ones_like(t_sum), torch.ones_like(t_sum)),
        )
        carve_mask = (out_c >= 3) | ((out_c >= 2) & (w_sum < 1.0)) | ((front_c >= 4) & (w_sum < 1.5))
        slab = torch.where(carve_mask, torch.ones_like(slab), slab)

        fused_band_voxels += int(has_w.sum().item())
        deep_fill_voxels += int(deep.sum().item())
        carved_voxels += int((carve_mask & (has_w | deep)).sum().item())

        tsdf[:, :, z0:z1] = slab.view(nx, ny, dz).cpu().numpy()
        del pts, t_sum, w_sum, out_c, front_c, behind_c, slab, has_w, deep, carve_mask

    del disc_maps, xs, ys, gx, gy, gxf, gyf, R_t, t_t
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Morphological cavity fill + remove tiny floating islands + boundary close (matches s5v2_01)
    tsdf[0, :, :] = tsdf[-1, :, :] = tsdf[:, 0, :] = tsdf[:, -1, :] = tsdf[:, :, 0] = tsdf[:, :, -1] = 1.0
    struct6 = ndimage.generate_binary_structure(3, 1)
    solid = tsdf < 0.0
    solid_voxels_raw = int(np.sum(solid))
    lbl, _ = ndimage.label(~solid, structure=struct6)
    cav = (~solid) & (lbl != int(lbl[0, 0, 0]))
    if np.any(cav):
        solid[cav] = True
        tsdf[cav] = np.minimum(tsdf[cav], np.float32(-0.5))
    del lbl, cav

    islands_dropped = 0
    if min(nx, ny, nz) >= 32 and solid_voxels_raw > 0:
        lbl_s, ns = ndimage.label(solid, structure=struct6)
        if ns > 1:
            cnts = np.bincount(lbl_s.ravel())
            keep = cnts >= 14
            keep[0] = False
            keep[int(np.argmax(cnts[1:])) + 1] = True
            islands_dropped = int(np.sum(~keep[1:]))
            drop = solid & (~keep[lbl_s])
            if np.any(drop):
                solid[drop] = False
                tsdf[drop] = np.float32(1.0)
        del lbl_s

    closed = ndimage.binary_closing(solid, structure=struct6, iterations=1)
    closed[0, :, :] = closed[-1, :, :] = closed[:, 0, :] = closed[:, -1, :] = closed[:, :, 0] = closed[:, :, -1] = False
    new_fill = closed & (~solid)
    if np.any(new_fill):
        tsdf[new_fill] = np.minimum(tsdf[new_fill], np.float32(-0.35))
    solid_voxels_final = int(np.sum(tsdf < 0.0))
    del solid, closed, new_fill
    tsdf[0, :, :] = tsdf[-1, :, :] = tsdf[:, 0, :] = tsdf[:, -1, :] = tsdf[:, :, 0] = tsdf[:, :, -1] = 1.0

    if np.min(tsdf) < 0.0 and np.max(tsdf) > 0.0:
        v_mc, f_mc, _, _ = marching_cubes(tsdf, level=0.0, spacing=(voxel, voxel, voxel), allow_degenerate=False)
        verts = (v_mc.astype(np.float32) + origin[None, :]).astype(np.float32)
        faces = f_mc[:, [0, 2, 1]].astype(np.int32)
        cr = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
        faces = faces[np.linalg.norm(cr, axis=1) >= 1e-12]
        verts, faces = compact_mesh(verts, faces)
    else:
        verts = np.empty((0, 3), dtype=np.float32)
        faces = np.empty((0, 3), dtype=np.int32)
    del tsdf

    faces, orient_stats = orient_faces_outward(
        verts=verts,
        faces=faces,
        views=views,
        device=device,
        depths_list=depths_list,
        vis_tol=max(2.5 * voxel, 0.004 * scene_diag),
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        torch.cuda.empty_cache()
    else:
        peak_vram_mb = 0.0

    elapsed_s = time.perf_counter() - t0
    topo = compute_mesh_topology_metrics(verts, faces)
    summary = {
        **topo,
        "runtime_s": round(float(elapsed_s), 3),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "grid_shape": [int(nx), int(ny), int(nz)],
        "voxel_size": round(float(voxel), 6),
        "trunc_voxels": float(trunc_voxels),
        "carve_stats": {
            "total_voxels": int(nx * ny * nz),
            "fused_band_voxels": int(fused_band_voxels),
            "deep_fill_voxels": int(deep_fill_voxels),
            "voxels_carved_silhouette_or_front": int(carved_voxels),
            "solid_voxels_raw": int(solid_voxels_raw),
            "solid_voxels_final": int(solid_voxels_final),
            "voxel_islands_dropped": int(islands_dropped),
        },
        "orient_stats": orient_stats,
    }
    return verts, faces, summary


# ---------------------------------------------------------------------------
# Pipeline Driver & Self-Test
# ---------------------------------------------------------------------------


def save_mesh_npz(
    path: Path,
    verts: np.ndarray,
    faces: np.ndarray,
    z_base: float | None = None,
    include_z_base: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "verts": np.ascontiguousarray(verts, dtype=np.float32),
        "faces": np.ascontiguousarray(faces, dtype=np.int32),
    }
    if include_z_base or z_base is not None:
        payload["z_base"] = np.float32(np.nan if z_base is None else z_base)
    np.savez_compressed(str(path), **payload)


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    t_total0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    views = load_train_views(Path(args.train_meta), device=device)
    come_splats = load_come_splats(Path(args.splats_npz))

    # Determine splat source for Method B (Old-Pipeline TSDF baseline)
    tsdf_source = str(args.tsdf_source)
    raw_ply_path = Path(args.raw_ply)
    if tsdf_source == "raw_ply" and raw_ply_path.is_file():
        tsdf_splats = load_brush_ply(raw_ply_path)
        tsdf_source_used = str(raw_ply_path)
    else:
        tsdf_splats = come_splats
        tsdf_source_used = str(args.splats_npz)

    # Render 18-view CoMe depth maps for Method A (Solid CoMe-Depth + Alpha-Hull MT)
    t_come_depth0 = time.perf_counter()
    come_depths_list, _ = render_multiview_depths_mixed_res(
        splats=come_splats,
        views=views,
        device=device,
        stage4_mod_path=Path(args.stage4_mod),
        batch_size=int(args.depth_batch_size),
    )
    come_depth_render_s = time.perf_counter() - t_come_depth0

    # Method A: Solid CoMe-Depth + Alpha-Hull Marching Tetrahedra + Steiner Scaffold + Cavity Fill
    mt_verts, mt_faces, mt_summary = extract_method_a_mt(
        splats=come_splats,
        views=views,
        device=device,
        tau=float(args.tau),
        min_opac=float(args.min_opac),
        knn_k=int(args.knn_k),
        eval_batch_size=int(args.eval_batch_size),
        bs_steps=int(args.bs_steps),
        target_min_verts=int(args.target_min_verts),
        target_max_verts=int(args.target_max_verts),
        alpha_carve_thresh=float(args.alpha_carve_thresh),
        closeup_carve_thresh=float(args.closeup_carve_thresh),
        whole_carve_min_views=int(args.whole_carve_min_views),
        scaffold_grid_res=int(args.scaffold_grid_res),
        scaffold_max_near=int(args.scaffold_max_near),
        scaffold_outer_pts=int(args.scaffold_outer_pts),
        scaffold_max_interior=int(args.scaffold_max_interior),
        bridge_refine_iters=int(args.bridge_refine_iters),
        bridge_edge_diag_frac=float(args.bridge_edge_diag_frac),
        bridge_centroid_opac_thresh=float(args.bridge_centroid_opac_thresh),
        depths_list=come_depths_list,
        depths_for_orient=come_depths_list,
        flat_base_clip=not bool(args.no_flat_base_clip),
        base_clip_z=args.base_clip_z,
        solid_depth_consensus=bool(args.solid_depth_consensus),
    )
    mt_summary["depth_render_s"] = round(float(come_depth_render_s), 3)
    mt_summary["total_with_depth_s"] = round(float(mt_summary["runtime_s"] + come_depth_render_s), 3)
    mt_out_npz = out_dir / "s3_02_mt_raw_mesh.npz"
    save_mesh_npz(mt_out_npz, mt_verts, mt_faces, z_base=mt_summary["base_clip_z"], include_z_base=True)

    # Render 18-view baseline depths from tsdf_splats (raw_ply) for Method B Old TSDF A/B baseline
    if tsdf_splats is come_splats:
        tsdf_depths_list = come_depths_list
        depth_render_s = come_depth_render_s
    else:
        del come_depths_list
        if device.type == "cuda":
            torch.cuda.empty_cache()
        t_depth0 = time.perf_counter()
        tsdf_depths_list, _ = render_multiview_depths_mixed_res(
            splats=tsdf_splats,
            views=views,
            device=device,
            stage4_mod_path=Path(args.stage4_mod),
            batch_size=int(args.depth_batch_size),
        )
        depth_render_s = time.perf_counter() - t_depth0

    # Method B: Old-Pipeline A/B Baseline (256^3 Uniform TSDF + Marching Cubes)
    tsdf_verts, tsdf_faces, tsdf_summary = fuse_tsdf_256_and_extract_mesh(
        splats=tsdf_splats,
        depths_list=tsdf_depths_list,
        views=views,
        device=device,
        grid_res=int(args.tsdf_grid_res),
        trunc_voxels=float(args.tsdf_trunc_voxels),
        slab_z=int(args.tsdf_slab_z),
    )
    tsdf_summary["depth_render_s"] = round(float(depth_render_s), 3)
    tsdf_summary["total_with_depth_s"] = round(float(tsdf_summary["runtime_s"] + depth_render_s), 3)
    tsdf_summary["splat_source"] = tsdf_source_used
    tsdf_out_npz = out_dir / "s3_02_tsdf_baseline_mesh.npz"
    save_mesh_npz(tsdf_out_npz, tsdf_verts, tsdf_faces)

    total_runtime_s = time.perf_counter() - t_total0
    summary = {
        "total_runtime_s": round(float(total_runtime_s), 3),
        "device": str(device),
        "tau": float(args.tau),
        "base_clip_z": mt_summary["base_clip_z"],
        "inputs": {
            "splats_npz": str(args.splats_npz),
            "raw_ply": str(args.raw_ply),
            "train_meta": str(args.train_meta),
            "n_train_views": int(views["n_views"]),
            "n_whole_views": int(views["n_whole"]),
            "n_closeup_views": int(views["n_closeups"]),
        },
        "outputs": {
            "mt_raw_mesh_npz": str(mt_out_npz),
            "tsdf_baseline_mesh_npz": str(tsdf_out_npz),
        },
        "mt": mt_summary,
        "tsdf": tsdf_summary,
    }
    summary_path = out_dir / "s3_02_extract_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_solid_depth_consensus_cpu_check() -> dict[str, Any]:
    """
    Focused CPU-only verification for `--solid-depth-consensus`:
      1) Exact bit-for-bit default preservation (`solid_depth_consensus=False`).
      2) No-support (deep interior, empty) and under-3 clean view fallback (1 and 2 views).
      3) Observed in-band discontinuity fallback (3+ clean views + 1 in-band `da=True` view).
      4) Robust multi-view Huber reweighting for odd (5) and even (4) view counts, out-of-band
         discontinuity non-interference, and preservation of original carving/behind votes and
         `is_air` threshold decisions based on original `w_sum`.
    """
    t0 = time.perf_counter()
    device = torch.device("cpu")
    n_views = 6
    W = H = 128
    cx = cy = 64.0
    z_cam = 2.0
    scene_diag = 1.0

    # Minimal 16-splat bounding box [-0.5, 0.5]^3 so band == 0.0070 and z_near == 0.015
    corners_8 = np.array(
        [[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)],
        dtype=np.float32,
    )
    xyz_act = np.concatenate([corners_8, 0.5 * corners_8], axis=0).astype(np.float32)
    scales_act = np.full((len(xyz_act), 3), 0.05, dtype=np.float32)
    quats_act = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(xyz_act), 1))
    opac_act = np.full((len(xyz_act),), 0.9, dtype=np.float32)

    # Identical camera pose along +Z with varying focal lengths to exercise non-uniform weights
    fx_views = [100.0, 100.0, 100.0, 100.0, 180.0, 100.0]
    R_eye = np.eye(3, dtype=np.float32)
    t_vec = np.array([0.0, 0.0, z_cam], dtype=np.float32)
    C_vec = np.array([0.0, 0.0, -z_cam], dtype=np.float32)

    R_arr = np.repeat(R_eye[None, :, :], n_views, axis=0)
    t_arr = np.repeat(t_vec[None, :], n_views, axis=0)
    C_arr = np.repeat(C_vec[None, :], n_views, axis=0)
    K_arr = np.asarray([[fx, fx, cx, cy] for fx in fx_views], dtype=np.float32)

    alphas_raw = [torch.zeros((H, W), dtype=torch.float32, device=device) for _ in range(n_views)]
    depths_list = [torch.zeros((H, W), dtype=torch.float32, device=device) for _ in range(n_views)]

    # 9 well-separated test query points in z=0 plane (zv == 2.0 in every view)
    # Grid offsets chosen so projected pixels stay >= 10 px apart and well inside [1, W-2)
    grid_xy = [
        (-0.45, -0.35),  # 0: deep interior (0 in-band, 6 behind)
        (-0.15, -0.35),  # 1: empty / no support (0 views)
        (0.15, -0.35),   # 2: 1 clean in-band view
        (0.45, -0.35),   # 3: 2 clean in-band views (strong disagreement, still <3 -> exact fallback)
        (-0.45, 0.00),   # 4: 4 clean in-band (with outlier) + 1 in-band discontinuity -> exact fallback
        (-0.15, 0.00),   # 5: 5 clean in-band (odd: 4 inliers + 1 heavy outlier) -> consensus
        (0.15, 0.00),    # 6: 4 clean in-band (even: 3 inliers + 1 heavy outlier) -> consensus
        (0.45, 0.00),    # 7: 3 clean in-band + 2 front views; orig w_sum >= 1.5, cons w_sum < 1.5 -> stays non-air
        (-0.45, 0.35),   # 8: 4 clean in-band (with outlier) + 1 out-of-band discontinuity -> consensus still runs
        (-0.15, 0.35),   # 9: 4 clean in-band all-inliers (|r - med| <= 0.35) -> matches original
    ]
    pts_np = np.asarray([[x, y, 0.0] for (x, y) in grid_xy], dtype=np.float32)

    band_ref = 0.0070
    z_near_ref = 0.015
    ref_px_expected = float(np.median(K_arr[:, 0] / z_cam))  # 50.0

    def paint_patch(
        vi: int,
        pt_idx: int,
        sdf_norm: float,
        alpha: float = 1.0,
        add_disc_jump: bool = False,
    ) -> float:
        fx = fx_views[vi]
        x, y = grid_xy[pt_idx]
        u = fx * (x / z_cam) + cx
        v = fx * (y / z_cam) + cy
        un = int(math.floor(u))
        vn = int(math.floor(v))
        d_val = float(z_cam + sdf_norm * band_ref)
        r = 2
        depths_list[vi][vn - r : vn + r + 1, un - r : un + r + 1] = d_val
        alphas_raw[vi][vn - r : vn + r + 1, un - r : un + r + 1] = float(alpha)
        if add_disc_jump:
            # 6 * band drop at immediate 3x3 neighbor triggers disc_maps[vi][vn, un] == True
            # and breaks bilinear bok so d_s == d_nn == d_val.
            depths_list[vi][vn, un + 1] = float(d_val - 6.0 * band_ref)
        w_exp = min(max(((fx / z_cam) / ref_px_expected) ** 2, 0.4), 6.0) * float(alpha)
        return w_exp

    # Point 0: deep interior (all 6 views behind: sdf = -2.0 * band)
    for vi in range(n_views):
        paint_patch(vi, 0, -2.0, alpha=1.0)

    # Point 1: empty (leave alpha=0, depth=0)

    # Point 2: 1 clean in-band view
    paint_patch(0, 2, 0.30, alpha=0.8)

    # Point 3: 2 clean in-band views with strong outlier disagreement (under 3 -> no consensus)
    paint_patch(0, 3, -0.25, alpha=1.0)
    paint_patch(4, 3, 0.90, alpha=1.0)

    # Point 4: 4 clean in-band views (3 inliers + 1 heavy outlier) + 1 in-band discontinuity (vi=5)
    paint_patch(0, 4, -0.15, alpha=1.0)
    paint_patch(1, 4, -0.10, alpha=1.0)
    paint_patch(2, 4, -0.10, alpha=1.0)
    paint_patch(4, 4, 0.95, alpha=1.0)  # heavy weight (180/100)^2 = 3.24
    paint_patch(5, 4, 0.05, alpha=1.0, add_disc_jump=True)

    # Point 5: 5 clean in-band views (odd count: 4 inliers + 1 heavy outlier)
    p5_res = [-0.20, -0.15, -0.15, -0.10, 0.95]
    p5_w = [paint_patch(vi, 5, p5_res[vi], alpha=1.0) for vi in range(5)]

    # Point 6: 4 clean in-band views (even count: 3 inliers + 1 heavy outlier)
    p6_res = [-0.20, -0.10, -0.05, 0.95]
    p6_views = [0, 1, 2, 4]
    p6_w = [paint_patch(vi, 6, p6_res[k], alpha=1.0) for k, vi in enumerate(p6_views)]

    # Point 7: 3 clean in-band views + 2 front views; orig w_sum == 1.80 >= 1.5, cons w_sum == 1.20 < 1.5
    p7_res = [-0.10, -0.10, 0.95]
    p7_alphas = [0.45, 0.45, 0.90]
    p7_views = [0, 1, 2]
    p7_w = [paint_patch(vi, 7, p7_res[k], alpha=p7_alphas[k]) for k, vi in enumerate(p7_views)]
    paint_patch(3, 7, 1.30, alpha=1.0)  # front_c += 1 (not clear_front since 1.30 <= 1.5)
    paint_patch(5, 7, 1.30, alpha=1.0)  # front_c += 1 -> front_c == 2

    # Point 8: 4 clean in-band views (same as Point 6) + 1 out-of-band discontinuity (sdf = +3.0*band)
    for k, vi in enumerate(p6_views):
        paint_patch(vi, 8, p6_res[k], alpha=1.0)
    paint_patch(5, 8, 3.0, alpha=1.0, add_disc_jump=True)

    # Point 9: 4 clean in-band views all within |r - med| <= 0.35 (Huber == 1.0 for all)
    for k, vi in enumerate([0, 1, 2, 4]):
        paint_patch(vi, 9, [-0.10, -0.05, 0.05, 0.15][k], alpha=1.0)

    alphas_dil = [
        F.max_pool2d(a[None, None, :, :], kernel_size=3, stride=1, padding=1)[0, 0]
        for a in alphas_raw
    ]
    views = {
        "n_views": n_views,
        "n_closeups": 1,
        "n_whole": n_views - 1,
        "names": [f"cpu_v{i}.png" for i in range(n_views)],
        "R": R_arr,
        "R_flat": R_arr.reshape(n_views, 9),
        "t": t_arr,
        "C": C_arr,
        "K": K_arr,
        "WH": [(W, H)] * n_views,
        "is_closeup": np.asarray([fx > 120.0 for fx in fx_views], dtype=bool),
        "alphas_raw": alphas_raw,
        "alphas_dil": alphas_dil,
    }

    ev_default = OpacityHullFieldEvaluator(
        xyz_act=xyz_act,
        scales_act=scales_act,
        quats_act=quats_act,
        opac_act=opac_act,
        views=views,
        device=device,
        depths_list=depths_list,
        scene_diag=scene_diag,
        solid_depth_consensus=False,
    )
    ev_cons = OpacityHullFieldEvaluator(
        xyz_act=xyz_act,
        scales_act=scales_act,
        quats_act=quats_act,
        opac_act=opac_act,
        views=views,
        device=device,
        depths_list=depths_list,
        scene_diag=scene_diag,
        solid_depth_consensus=True,
    )

    assert abs(ev_default.band - band_ref) < 1e-7 and abs(ev_default.z_near - z_near_ref) < 1e-7
    # Confirm Point 4 view 5 genuinely triggered disc_maps == True via evaluator init
    u4 = int(math.floor(fx_views[5] * (grid_xy[4][0] / z_cam) + cx))
    v4 = int(math.floor(fx_views[5] * (grid_xy[4][1] / z_cam) + cy))
    assert bool(ev_cons.disc_maps[5][v4, u4].item()), "Expected synthetic discontinuity pixel to be flagged"

    pts_t = torch.from_numpy(pts_np).to(device)
    o_def, fc_def, fg_def = ev_default._eval_solid_depth_batch(pts_t)
    o_def_repeat, fc_def_repeat, fg_def_repeat = ev_default._eval_solid_depth_batch(pts_t)
    o_con, fc_con, fg_con = ev_cons._eval_solid_depth_batch(pts_t)

    # 1) Exact determinism & unchanged votes across all points
    assert torch.equal(o_def, o_def_repeat)
    assert torch.equal(fc_def, fc_def_repeat) and torch.equal(fg_def, fg_def_repeat)
    assert torch.equal(fc_def, fc_con), f"front_c changed: {fc_def} vs {fc_con}"
    assert torch.equal(fg_def, fg_con), f"obs_fg_c changed: {fg_def} vs {fg_con}"

    # 2) Exact bit-for-bit fallback for no-support (0, 1), under-3 views (2, 3), and in-band discontinuity (4)
    for idx_exact in (0, 1, 2, 3, 4):
        assert torch.equal(o_def[idx_exact], o_con[idx_exact]), (
            f"Expected exact fallback at pt {idx_exact}: def={o_def[idx_exact].item()} con={o_con[idx_exact].item()}"
        )
    assert float(o_con[0].item()) == 1.0 and float(o_con[1].item()) == 0.0

    # Helper for exact analytic Huber consensus expectation
    def expected_huber_occ(res_vals: list[float], w_vals: list[float]) -> tuple[float, float]:
        med_v = float(np.median(np.asarray(res_vals, dtype=np.float64)))
        t_c = 0.0
        w_c = 0.0
        for rv, wv in zip(res_vals, w_vals):
            hf = min(1.0, SOLID_DEPTH_CONSENSUS_HUBER_DELTA / max(abs(rv - med_v), SOLID_DEPTH_CONSENSUS_EPS))
            we = wv * hf
            t_c += we * rv
            w_c += we
        phi_c = max(-1.0, min(1.0, t_c / max(w_c, 1e-4)))
        return 0.5 * (1.0 - phi_c), w_c

    # 3) Robust odd-count (5 views) consensus
    o5_exp, _ = expected_huber_occ(p5_res, p5_w)
    assert abs(float(o_con[5].item()) - o5_exp) < 1e-5, f"pt5 mismatch: {o_con[5].item()} vs {o5_exp}"
    assert float(o_con[5].item()) > float(o_def[5].item()) + 0.05, (
        f"pt5 outlier not sufficiently downweighted: def={o_def[5].item()} con={o_con[5].item()}"
    )

    # 4) Robust even-count (4 views) consensus
    o6_exp, _ = expected_huber_occ(p6_res, p6_w)
    assert abs(float(o_con[6].item()) - o6_exp) < 1e-5, f"pt6 mismatch: {o_con[6].item()} vs {o6_exp}"
    assert float(o_con[6].item()) > float(o_def[6].item()) + 0.05

    # 5) Threshold preservation based on original w_sum (pt7: orig w_sum == 1.80 >= 1.5, cons w_sum == 1.20 < 1.5)
    o7_exp, w7_cons = expected_huber_occ(p7_res, p7_w)
    assert sum(p7_w) >= 1.5 and w7_cons < 1.5
    assert int(fc_con[7].item()) == 2
    assert float(o_con[7].item()) > 0.0, "pt7 was wrongly carved to air using reweighted w_sum!"
    assert abs(float(o_con[7].item()) - o7_exp) < 1e-5, f"pt7 mismatch: {o_con[7].item()} vs {o7_exp}"

    # 6) Out-of-band discontinuity on view 5 does NOT block consensus on pt8
    assert abs(float(o_con[8].item()) - o6_exp) < 1e-5, f"pt8 mismatch: {o_con[8].item()} vs {o6_exp}"

    # 7) All-inlier agreement (Huber == 1.0) matches original estimate
    assert abs(float(o_con[9].item()) - float(o_def[9].item())) < 1e-6

    # 8) Settings & CLI flag contract checks
    s_def = ev_default.solid_depth_consensus_settings()
    s_con = ev_cons.solid_depth_consensus_settings()
    assert s_def["enabled"] is False and s_con["enabled"] is True
    assert s_con["name"] == SOLID_DEPTH_CONSENSUS_NAME
    assert s_con["min_views"] == 3 and abs(s_con["huber_delta"] - 0.35) < 1e-9
    assert parse_args([]).solid_depth_consensus is False
    assert parse_args(["--solid-depth-consensus"]).solid_depth_consensus is True

    ev_default.release()
    ev_cons.release()

    report = {
        "cpu_check": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "settings_default": s_def,
        "settings_enabled": s_con,
        "cases": {
            "pt0_deep_interior": {"def": round(float(o_def[0]), 6), "con": round(float(o_con[0]), 6)},
            "pt1_no_support": {"def": round(float(o_def[1]), 6), "con": round(float(o_con[1]), 6)},
            "pt2_1view_fallback": {"def": round(float(o_def[2]), 6), "con": round(float(o_con[2]), 6)},
            "pt3_2view_fallback": {"def": round(float(o_def[3]), 6), "con": round(float(o_con[3]), 6)},
            "pt4_inband_disc_fallback": {"def": round(float(o_def[4]), 6), "con": round(float(o_con[4]), 6)},
            "pt5_5view_odd_robust": {"def": round(float(o_def[5]), 6), "con": round(float(o_con[5]), 6)},
            "pt6_4view_even_robust": {"def": round(float(o_def[6]), 6), "con": round(float(o_con[6]), 6)},
            "pt7_orig_wsum_threshold": {
                "orig_w_sum": round(sum(p7_w), 4),
                "cons_w_sum": round(w7_cons, 4),
                "def": round(float(o_def[7]), 6),
                "con": round(float(o_con[7]), 6),
            },
            "pt8_outofband_disc_still_robust": {"def": round(float(o_def[8]), 6), "con": round(float(o_con[8]), 6)},
            "pt9_all_inliers_identity": {"def": round(float(o_def[9]), 6), "con": round(float(o_con[9]), 6)},
        },
    }
    print(json.dumps(report, indent=2))
    return report


def run_self_test() -> None:
    """Synthetic end-to-end verification on a GPU sphere (12 whole + 6 closeup cameras)."""
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(7)

    # Synthetic solid sphere of 2500 Gaussians (radius 0.40) + 1 floating outlier to verify carving
    n_s = 2500
    r_s = 0.40
    phi = np.arccos(1.0 - 2.0 * rng.random(n_s))
    theta = 2.0 * np.pi * rng.random(n_s)
    rad = r_s * (0.75 + 0.25 * rng.random(n_s) ** (1.0 / 3.0))
    xyz = np.column_stack(
        [rad * np.sin(phi) * np.cos(theta), rad * np.sin(phi) * np.sin(theta), rad * np.cos(phi)]
    ).astype(np.float32)
    xyz = np.vstack([xyz, np.array([[0.85, 0.0, 0.0]], dtype=np.float32)])  # floating outlier
    n_tot = len(xyz)
    splats = {
        "xyz": xyz,
        "scales": np.full((n_tot, 3), 0.055, dtype=np.float32),
        "quats_wxyz": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_tot, 1)),
        "opacity_logit": np.full((n_tot,), 2.2, dtype=np.float32),
        "opac": np.full((n_tot,), 0.90, dtype=np.float32),
    }

    # Build 18 synthetic cameras (12 whole 96x96 + 6 closeups 128x128)
    cam_dirs = []
    for k in range(12):
        az = 2.0 * math.pi * k / 12.0
        el = math.radians(-10.0 if k < 8 else 35.0)
        cam_dirs.append([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    for k in range(6):
        az = 2.0 * math.pi * k / 6.0 + 0.25
        el = math.radians(15.0)
        cam_dirs.append([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])

    R_list, t_list, C_list, K_list, WH_list, is_close = [], [], [], [], [], []
    alphas_raw, alphas_dil, depths_list = [], [], []

    for vi, dvec in enumerate(cam_dirs):
        close = vi >= 12
        W = H = 128 if close else 96
        f_px = 180.0 if close else 110.0
        C = (np.asarray(dvec, dtype=np.float64) * 1.6).astype(np.float64)
        fwd = -C / np.linalg.norm(C)
        up_ref = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        right = np.cross(fwd, up_ref)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.vstack([right, down, fwd]).astype(np.float64)
        t = -(R @ C)

        uu, vv = np.meshgrid(np.arange(W, dtype=np.float64) + 0.5, np.arange(H, dtype=np.float64) + 0.5)
        dx = (uu - W * 0.5) / f_px
        dy = (vv - H * 0.5) / f_px
        inv_l = 1.0 / np.sqrt(dx * dx + dy * dy + 1.0)
        rd = (dx * inv_l)[..., None] * R[0] + (dy * inv_l)[..., None] * R[1] + inv_l[..., None] * R[2]
        b = np.sum(C[None, None, :] * rd, axis=-1)
        disc = b * b - (float(np.dot(C, C)) - r_s * r_s)
        hit = disc > 0.0
        depth_np = np.zeros((H, W), dtype=np.float32)
        alpha_np = np.zeros((H, W), dtype=np.float32)
        depth_np[hit] = ((-b[hit] - np.sqrt(disc[hit])) * inv_l[hit]).astype(np.float32)
        alpha_np[hit] = 1.0

        a_t = torch.from_numpy(alpha_np).to(device)
        a_d = F.max_pool2d(a_t[None, None], 3, stride=1, padding=1)[0, 0]
        R_list.append(R.astype(np.float32))
        t_list.append(t.astype(np.float32))
        C_list.append(C.astype(np.float32))
        K_list.append([f_px, f_px, W * 0.5, H * 0.5])
        WH_list.append((W, H))
        is_close.append(close)
        alphas_raw.append(a_t)
        alphas_dil.append(a_d)
        depths_list.append(torch.from_numpy(depth_np).to(device))

    views = {
        "n_views": 18,
        "n_closeups": 6,
        "n_whole": 12,
        "names": [f"v{i}.png" for i in range(18)],
        "R": np.stack(R_list, axis=0),
        "R_flat": np.stack([r.reshape(9) for r in R_list], axis=0),
        "t": np.stack(t_list, axis=0),
        "C": np.stack(C_list, axis=0),
        "K": np.asarray(K_list, dtype=np.float32),
        "WH": WH_list,
        "is_closeup": np.asarray(is_close, dtype=bool),
        "alphas_raw": alphas_raw,
        "alphas_dil": alphas_dil,
    }

    mt_v, mt_f, mt_sum = extract_method_a_mt(
        splats=splats,
        views=views,
        device=device,
        tau=0.50,
        knn_k=24,
        eval_batch_size=8192,
        bs_steps=6,
        target_min_verts=3000,
        target_max_verts=5000,
        scaffold_grid_res=28,
        scaffold_max_near=3000,
        scaffold_outer_pts=300,
        scaffold_max_interior=1500,
        bridge_refine_iters=2,
        depths_list=depths_list,
        depths_for_orient=depths_list,
        flat_base_clip=False,
    )
    assert mt_sum["V"] > 200 and mt_sum["F"] > 400
    assert mt_sum["watertight"], f"MT mesh not watertight: {mt_sum}"
    assert mt_sum["open_edges"] == 0 and mt_sum["non_manifold_edges"] == 0
    assert abs(mt_sum["genus_est"]) <= 2, f"MT genus too high on sphere: {mt_sum}"
    assert mt_sum["carve_stats"]["delaunay_verts_carved"] > 500, f"Too few carved verts: {mt_sum['carve_stats']}"
    assert float(np.max(np.linalg.norm(mt_v, axis=1))) < 0.55, "Outlier was not carved!"
    assert mt_sum["base_clip_z"] is None, f"Expected base_clip_z=None on floating sphere: {mt_sum}"

    tsdf_v, tsdf_f, tsdf_sum = fuse_tsdf_256_and_extract_mesh(
        splats=splats,
        depths_list=depths_list,
        views=views,
        device=device,
        grid_res=64,
        trunc_voxels=2.0,
        slab_z=16,
    )
    assert tsdf_sum["V"] > 200 and tsdf_sum["F"] > 400
    assert tsdf_sum["watertight"], f"TSDF mesh not watertight: {tsdf_sum}"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        save_mesh_npz(td_p / "s3_02_mt_raw_mesh.npz", mt_v, mt_f, z_base=mt_sum["base_clip_z"], include_z_base=True)
        save_mesh_npz(td_p / "s3_02_tsdf_baseline_mesh.npz", tsdf_v, tsdf_f)
        with np.load(str(td_p / "s3_02_mt_raw_mesh.npz")) as z:
            assert z["verts"].dtype == np.float32 and z["faces"].dtype == np.int32
            assert z["z_base"].dtype == np.float32 and bool(np.isnan(z["z_base"]))
        with np.load(str(td_p / "s3_02_tsdf_baseline_mesh.npz")) as z:
            assert z["verts"].dtype == np.float32 and z["faces"].dtype == np.int32

    topo_keys = (
        "V",
        "F",
        "open_edges",
        "non_manifold_edges",
        "watertight",
        "n_components",
        "euler_characteristic",
        "genus_est",
    )
    print(
        json.dumps(
            {
                "self_test": "PASS",
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "mt": {k: mt_sum[k] for k in topo_keys},
                "tsdf": {k: tsdf_sum[k] for k in topo_keys},
            },
            indent=2,
        )
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 3.1: Adaptive 3D Opacity-Field Marching Tetrahedra vs 256^3 TSDF Baseline"
    )
    p.add_argument("--splats-npz", type=str, default=str(DEFAULT_SPLATS_NPZ))
    p.add_argument("--raw-ply", type=str, default=str(DEFAULT_RAW_PLY))
    p.add_argument("--train-meta", type=str, default=str(DEFAULT_TRAIN_META))
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    p.add_argument("--stage4-mod", type=str, default=str(DEFAULT_STAGE4_MOD))
    p.add_argument("--tau", type=float, default=0.50, help="Opacity-field isosurface threshold (default: 0.50)")
    p.add_argument("--min-opac", type=float, default=0.08, help="Minimum active splat opacity")
    p.add_argument("--knn-k", type=int, default=24, help="kNN Gaussians per query point")
    p.add_argument("--eval-batch-size", type=int, default=32768, help="GPU chunk size for O(x) evaluation")
    p.add_argument("--bs-steps", type=int, default=6, help="Binary search refinement steps on sign-changing edges")
    p.add_argument("--target-min-verts", type=int, default=65000, help="Target min surface Delaunay vertices")
    p.add_argument("--target-max-verts", type=int, default=110000, help="Target max surface Delaunay vertices")
    p.add_argument("--alpha-carve-thresh", type=float, default=0.04, help="1-px dilated GT alpha carve threshold (whole views)")
    p.add_argument("--closeup-carve-thresh", type=float, default=0.05, help="1-px dilated GT alpha carve threshold (closeup views)")
    p.add_argument("--whole-carve-min-views", type=int, default=1, help="Min whole views seeing empty alpha to carve (1 = any view)")
    p.add_argument("--scaffold-grid-res", type=int, default=64, help="3D grid resolution for empty-space Steiner scaffold")
    p.add_argument("--scaffold-max-near", type=int, default=45000, help="Max near-surface empty Steiner points")
    p.add_argument("--scaffold-outer-pts", type=int, default=2000, help="Coarse outer shell Steiner point budget")
    p.add_argument("--scaffold-max-interior", type=int, default=8000, help="Max solid-interior Steiner points")
    p.add_argument("--bridge-refine-iters", type=int, default=2, help="Watertight bridging-tet Steiner refinement passes")
    p.add_argument("--bridge-edge-diag-frac", type=float, default=0.055, help="Long bridging edge threshold as fraction of bbox diag")
    p.add_argument("--bridge-centroid-opac-thresh", type=float, default=0.25, help="Uncarved long-bridge O_raw threshold")
    p.add_argument("--no-flat-base-clip", action="store_true", help="Disable deterministic horizontal trunk base clip plane")
    p.add_argument("--base-clip-z", type=float, default=None, help="Explicit Z-up base clip plane (default: p0.5 of active splats when flat base clip enabled)")
    p.add_argument(
        "--solid-depth-consensus",
        action="store_true",
        help="Opt-in robust multi-view median/Huber in-band depth consensus in Method A solid depth field",
    )
    p.add_argument(
        "--tsdf-source",
        type=str,
        choices=("raw_ply", "come_splats"),
        default="raw_ply",
        help="Splat source for Old-Pipeline TSDF baseline (falls back to come_splats if raw_ply missing)",
    )
    p.add_argument("--tsdf-grid-res", type=int, default=256, help="Uniform TSDF grid resolution")
    p.add_argument("--tsdf-trunc-voxels", type=float, default=2.0, help="TSDF truncation band in voxels")
    p.add_argument("--tsdf-slab-z", type=int, default=16, help="Z-slab chunk size for GPU TSDF fusion")
    p.add_argument("--depth-batch-size", type=int, default=2, help="Views per batch in DepthZBufEngine")
    p.add_argument(
        "--check-solid-depth-consensus",
        action="store_true",
        help="Run focused CPU unit check for --solid-depth-consensus and exit",
    )
    p.add_argument("--self-test", action="store_true", help="Run synthetic GPU self-test and exit")
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.check_solid_depth_consensus:
        run_solid_depth_consensus_cpu_check()
        return
    if args.self_test:
        run_self_test()
        return
    summary = run_pipeline(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
