#!/usr/bin/env python3
"""
Stage M1: Paper 3 Tier 1 Part-Aware Surfel-DCA + Tier 2 NVRTC Median Depth & 2.5D Depth-DCA.

Pipeline Stages:
  1. Load 36 filename-sorted COLMAP poses and 36 full-resolution (1536x1536) RGBA images
     (extracting float32 RGB and alpha masks).
  2. Load Plan B Stage 2b PLY (`planB_v5_1536.ply`) and Stage 3 parts NPZ
     (`planB_v5_1536_parts.npz`) keeping all per-splat arrays aligned; filter `opac >= 0.02`
     and run strict 36-view frame-aware Visual-Hull alpha pruning.
  3. Paper 3 Tier 1 (Part-Aware Surfel-DCA `E(n, mu, z)` on GPU, < 2.2 GB VRAM):
     - Build k=7 kNN graph, deduplicate undirected edges, and DROP cross-part edges
       (`yolo_id[i] != yolo_id[j]`) so normals/positions never bleed across parts.
     - Run block-alternating Paper 3 DCA optimizing surfel normals `n_i`, tangent-plane
       co-planarity `(n_bar_e . (mu_i - mu_j))^2`, and crease indicators `z_e in [0, 1]`.
     - Verify explicit DC identity `max |E - (G - H)|` and monotonic descent `E^{k+1} <= E^k`.
     - Conservatively update smooth opaque surfels (`z_splat < 0.5 & opac >= 0.35 & s_mid >= 0.75*s_med`).
  4. Paper 3 Tier 2 (NVRTC Median Depth 36x1024x1024 + 5x5 Repair + 2.5D Depth-DCA):
     - Render 36 depths via `render_36_views_median_depth_cuda` from raw `PLANB_PLY` splats.
     - Apply 5x5 quantile punch-through repair inside foreground alpha.
     - Run calibrated Paper 3 2.5D Depth-DCA in mini-batches of 6 (< 450 MB VRAM,
       `s_d=0.0040`, `lam_over_s2=10.0`, `dca_iters=6`, `pcg_iters=18`, Chambolle-Pock TV-Box).
  5. Save `m1_dca_surfels.npz`, `m1_dca_depths_1024.npz`, and `m1_report.json` inside
     `out_dir / "m1_surfel_depth"`, and free all GPU memory before returning.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F


# Frozen Input Contracts (read-only)
PLANB_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_planB_v5_1536_parts")
PLANB_PLY = PLANB_DIR / "stage2b_v5_1536" / "planB_v5_1536.ply"
PLANB_PARTS_NPZ = PLANB_DIR / "stage3_parts" / "planB_v5_1536_parts.npz"
SCENE_IMG_DIR = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\clean_colmap_scene\images"
)
SPARSE_TXT_DIR = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\sparse_txt\0"
)
NVRTC_DEPTH_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_turbo_sloyd_1280")
DEFAULT_STAGE5_OUT_DIR = PLANB_DIR / "stage5_paper3_mesh_glb"

SH_C0 = 0.28209479177387814

if str(NVRTC_DEPTH_DIR) not in sys.path:
    sys.path.insert(0, str(NVRTC_DEPTH_DIR))

from mod_nvrtc_fast_depth_rgb import render_36_views_median_depth_cuda  # noqa: E402


__all__ = [
    "PLANB_DIR",
    "PLANB_PLY",
    "PLANB_PARTS_NPZ",
    "SCENE_IMG_DIR",
    "SPARSE_TXT_DIR",
    "NVRTC_DEPTH_DIR",
    "DEFAULT_STAGE5_OUT_DIR",
    "load_colmap_poses",
    "load_36_rgba_images",
    "load_ply_splats",
    "visual_hull_alpha_prune",
    "build_part_aware_knn_graph",
    "solve_paper3_dca_on_surfel_graph_gpu",
    "repair_punch_through_depth_5x5",
    "solve_paper3_depth_dca_gpu",
    "run_stage_m1",
    "run_self_test",
]


def _resolve_device(device: str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device '{device}', but torch.cuda.is_available() is False.")
    return dev


def _vram_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)


def _reset_vram_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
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
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


# ---------------------------------------------------------------------------
# Step 1 & 2: COLMAP Poses, RGBA Images, Aligned PLY & Parts Loading
# ---------------------------------------------------------------------------


def load_colmap_poses(sparse_txt_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse COLMAP `cameras.txt` and `images.txt`, returning first camera and filename-sorted poses."""
    sparse_txt_dir = Path(sparse_txt_dir)
    cams: dict[int, dict[str, Any]] = {}
    for raw in (sparse_txt_dir / "cameras.txt").read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        cam_id = int(toks[0])
        model = toks[1]
        w, h = int(toks[2]), int(toks[3])
        p = [float(x) for x in toks[4:]]
        if model == "SIMPLE_PINHOLE":
            fx = fy = p[0]
            cx = p[1] if len(p) >= 2 else 0.5 * w
            cy = p[2] if len(p) >= 3 else 0.5 * h
        elif model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"):
            fx = p[0]
            fy = p[1]
            cx = p[2] if len(p) >= 3 else 0.5 * w
            cy = p[3] if len(p) >= 4 else 0.5 * h
        else:
            fx = fy = p[0]
            cx = 0.5 * w
            cy = 0.5 * h
        cams[cam_id] = {"w": w, "h": h, "fx": fx, "fy": fy, "cx": cx, "cy": cy}

    if not cams:
        raise RuntimeError(f"No cameras parsed from {sparse_txt_dir / 'cameras.txt'}")

    img_lines = [
        ln.strip()
        for ln in (sparse_txt_dir / "images.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    poses: list[dict[str, Any]] = []
    for i in range(0, len(img_lines), 2):
        toks = img_lines[i].split()
        qw, qx, qy, qz = (float(x) for x in toks[1:5])
        tx, ty, tz = (float(x) for x in toks[5:8])
        cam_id = int(toks[8])
        name = " ".join(toks[9:])

        nrm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if nrm <= 1e-12:
            raise ValueError(f"Zero-norm quaternion in COLMAP pose '{name}'")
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
        poses.append({"name": name, "R": R, "t": tvec, "C": C, "cam": cams[cam_id]})

    if not poses:
        raise RuntimeError(f"No poses parsed from {sparse_txt_dir / 'images.txt'}")
    poses.sort(key=lambda d: d["name"])
    return cams[next(iter(cams))], poses


def load_36_rgba_images(img_dir: Path, view_names: list[str], max_workers: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Load RGBA images in parallel, returning `rgb_f32 (V, H, W, 3)` and `alpha_f32 (V, H, W)`."""
    img_dir = Path(img_dir)

    def _read_one(name: str) -> tuple[np.ndarray, np.ndarray]:
        path = img_dir / name
        im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise FileNotFoundError(f"Missing RGBA image: {path}")
        if im.ndim == 2:
            rgb = np.repeat(im[:, :, None], 3, axis=2).astype(np.float32) * (1.0 / 255.0)
            alp = np.ones(im.shape[:2], dtype=np.float32)
        elif im.shape[2] == 3:
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
            alp = np.ones(im.shape[:2], dtype=np.float32)
        else:
            rgba = cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA).astype(np.float32) * (1.0 / 255.0)
            rgb = np.ascontiguousarray(rgba[:, :, :3], dtype=np.float32)
            alp = np.ascontiguousarray(rgba[:, :, 3], dtype=np.float32)
        return rgb, alp

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_read_one, view_names))

    rgb_f32 = np.stack([r[0] for r in results], axis=0).astype(np.float32, copy=False)
    alpha_f32 = np.stack([r[1] for r in results], axis=0).astype(np.float32, copy=False)
    return rgb_f32, alpha_f32


def load_ply_splats(ply_path: Path) -> dict[str, Any]:
    """Load binary little-endian 3DGS PLY into aligned float32 numpy arrays."""
    ply_path = Path(ply_path)
    if not ply_path.is_file():
        raise FileNotFoundError(f"Missing PLY file: {ply_path}")

    with ply_path.open("rb") as f:
        props: list[str] = []
        n_verts = 0
        fmt = ""
        in_vertex = False
        while True:
            raw = f.readline()
            if not raw:
                raise EOFError(f"Unexpected EOF in PLY header: {ply_path}")
            ln = raw.decode("ascii", errors="replace").strip()
            if ln.startswith("format "):
                fmt = ln.split()[1]
            elif ln.startswith("element "):
                toks = ln.split()
                if len(toks) >= 3 and toks[1] == "vertex":
                    n_verts = int(toks[2])
                    in_vertex = True
                else:
                    in_vertex = False
            elif ln.startswith("property ") and in_vertex:
                toks = ln.split()
                if len(toks) >= 3 and toks[1] != "list":
                    props.append(toks[2])
            elif ln == "end_header":
                break

        if fmt != "binary_little_endian":
            raise ValueError(f"Unsupported PLY format '{fmt}' in {ply_path}")
        dtype = np.dtype([(p, "<f4") for p in props])
        arr = np.fromfile(f, dtype=dtype, count=n_verts)

    if len(arr) != n_verts:
        raise ValueError(f"Truncated PLY {ply_path}: expected {n_verts}, got {len(arr)}")

    xyz = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32)
    opac_logit = np.clip(arr["opacity"].astype(np.float64), -40.0, 40.0)
    opac = (1.0 / (1.0 + np.exp(-opac_logit))).astype(np.float32)

    log_scales = np.column_stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]]).astype(np.float64)
    scales = np.exp(np.clip(log_scales, -30.0, 15.0)).astype(np.float32)

    quats = np.column_stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]]).astype(np.float32)
    quats /= np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-12)

    sh_dc = np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).astype(np.float32)
    rgb_sh0 = np.clip(0.5 + SH_C0 * sh_dc, 0.0, 1.0).astype(np.float32)

    rest_names = [p for p in props if p.startswith("f_rest_")]
    n_rest = len(rest_names)
    if n_rest > 0:
        n_coeffs = n_rest // 3
        sh_deg = int(round(math.sqrt(n_coeffs + 1) - 1))
        sh_rest_raw = np.column_stack([arr[f"f_rest_{i}"] for i in range(n_rest)]).astype(np.float32)
    else:
        n_coeffs = 0
        sh_deg = 0
        sh_rest_raw = np.empty((n_verts, 0), dtype=np.float32)

    return {
        "n_splats": int(n_verts),
        "props": props,
        "xyz": xyz,
        "opac": opac,
        "scales": scales,
        "quats": quats,
        "sh_dc": sh_dc,
        "rgb_sh0": rgb_sh0,
        "sh_degree": sh_deg,
        "n_coeffs": n_coeffs,
        "sh_rest_raw": sh_rest_raw,
    }


def _quat_wxyz_to_rotmat_torch(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


@torch.no_grad()
def visual_hull_alpha_prune(
    xyz_np: np.ndarray,
    opac_np: np.ndarray,
    scales_np: np.ndarray,
    quats_np: np.ndarray,
    poses: list[dict[str, Any]],
    alphas_full: np.ndarray,
    device: torch.device,
    min_opac: float = 0.02,
    safety_dilate_px: int = 5,
    max_outside_views: int = 1,
) -> tuple[np.ndarray, torch.Tensor, dict[str, int]]:
    """
    Strict frame-aware 36-view Visual-Hull pruning on full-res alpha masks.
    Returns `(keep_mask_np, view_dir_acc_gpu_kept, counts_dict)`.
    """
    n = len(xyz_np)
    finite_mask = (
        np.all(np.isfinite(xyz_np), axis=1)
        & np.isfinite(opac_np)
        & np.all(np.isfinite(scales_np), axis=1)
        & np.all(np.isfinite(quats_np), axis=1)
    )
    opac_mask = finite_mask & (opac_np >= min_opac)

    xyz_t = torch.from_numpy(np.where(np.isfinite(xyz_np), xyz_np, 0.0).astype(np.float32)).to(device)
    outside_count = torch.zeros(n, dtype=torch.int32, device=device)
    inside_count = torch.zeros(n, dtype=torch.int32, device=device)
    view_dir_acc = torch.zeros((n, 3), dtype=torch.float32, device=device)

    k_sz = 2 * int(safety_dilate_px) + 1
    is_u8 = alphas_full.dtype == np.uint8

    for i, pose in enumerate(poses):
        a_np = alphas_full[i]
        H0, W0 = int(a_np.shape[0]), int(a_np.shape[1])
        a_t = torch.from_numpy(a_np).to(device=device, dtype=torch.float32)[None, None]
        if is_u8:
            a_t = a_t * (1.0 / 255.0)
        if safety_dilate_px > 0:
            a_dil = F.max_pool2d(a_t, kernel_size=k_sz, stride=1, padding=safety_dilate_px)[0, 0]
        else:
            a_dil = a_t[0, 0]

        R = torch.from_numpy(np.asarray(pose["R"], dtype=np.float32)).to(device)
        t = torch.from_numpy(np.asarray(pose["t"], dtype=np.float32)).to(device)
        C = torch.from_numpy(np.asarray(pose["C"], dtype=np.float32)).to(device)
        cam = pose["cam"]
        sx = float(W0) / max(float(cam.get("w", W0)), 1.0)
        sy = float(H0) / max(float(cam.get("h", H0)), 1.0)
        fx = float(cam["fx"]) * sx
        fy = float(cam["fy"]) * sy
        cx = float(cam["cx"]) * sx
        cy = float(cam["cy"]) * sy

        p_cam = xyz_t @ R.T + t[None, :]
        z = p_cam[:, 2]
        inv_z = 1.0 / z.clamp(min=1e-4)
        u = fx * (p_cam[:, 0] * inv_z) + cx
        v = fy * (p_cam[:, 1] * inv_z) + cy

        in_frustum = (z > 0.25) & (u >= 2.0) & (u < float(W0 - 2)) & (v >= 2.0) & (v < float(H0 - 2))
        idx = torch.nonzero(in_frustum, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue

        ui = u[idx].long().clamp(0, W0 - 1)
        vi = v[idx].long().clamp(0, H0 - 1)
        a_samp = a_dil[vi, ui]

        is_out = a_samp < 0.03
        is_in = a_samp >= 0.12
        if torch.any(is_out):
            outside_count[idx[is_out]] += 1
        if torch.any(is_in):
            in_idx = idx[is_in]
            inside_count[in_idx] += 1
            vd = C[None, :] - xyz_t[in_idx]
            dist = vd.norm(dim=-1, keepdim=True).clamp(min=1e-4)
            view_dir_acc[in_idx] += (vd / dist) * (1.0 / dist)

    opac_t = torch.from_numpy(opac_mask).to(device)
    vh_t = (outside_count <= max_outside_views) & (inside_count >= 1)
    keep_t = opac_t & vh_t
    keep_np = keep_t.cpu().numpy()
    vda_kept = view_dir_acc[keep_t].clone()

    del xyz_t, outside_count, inside_count, view_dir_acc, opac_t, vh_t, keep_t
    counts = {
        "raw_splats": int(n),
        "after_opac_filter": int(opac_mask.sum()),
        "kept_splats": int(keep_np.sum()),
        "pruned_total": int(n - int(keep_np.sum())),
        "pruned_low_opac_or_nonfinite": int(n - int(opac_mask.sum())),
        "pruned_visual_hull_floaters": int(int(opac_mask.sum()) - int(keep_np.sum())),
    }
    return keep_np, vda_kept, counts


# ---------------------------------------------------------------------------
# Step 3: Paper 3 Tier 1 Part-Aware Surfel-DCA E(n, mu, z)
# ---------------------------------------------------------------------------


def build_part_aware_knn_graph(
    xyz_np: np.ndarray,
    yolo_id_np: np.ndarray,
    k_nn: int = 7,
    max_jump_mult: float = 3.2,
    min_max_d: float = 0.018,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """
    Build k=7 kNN graph, deduplicate undirected edges `(u < v)`, and DROP cross-part edges
    where `yolo_id[u] != yolo_id[v]` so Paper 3 DCA never smooths across object boundaries.
    """
    n = int(len(xyz_np))
    if n < 2:
        empty_i = np.empty((0,), dtype=np.int64)
        empty_f = np.empty((0,), dtype=np.float32)
        return empty_i, empty_i, empty_f, {
            "knn_raw_directed_edges": 0,
            "knn_dedup_undirected_edges": 0,
            "cross_part_edges_dropped": 0,
            "intra_part_edges_kept": 0,
        }

    k_eff = min(int(k_nn), n - 1)
    tree = cKDTree(xyz_np)
    dists, nbrs = tree.query(xyz_np, k=k_eff + 1, workers=-1)
    dists = dists[:, 1:].astype(np.float32)
    nbrs = nbrs[:, 1:].astype(np.int64)

    src = np.repeat(np.arange(n, dtype=np.int64), k_eff)
    dst = nbrs.reshape(-1)
    d_flat = dists.reshape(-1)

    local_med = np.median(dists[:, : min(4, k_eff)], axis=1)
    max_d = np.maximum(local_med * max_jump_mult, min_max_d)
    valid_e = (src != dst) & (d_flat <= np.repeat(max_d, k_eff))

    src_v = src[valid_e]
    dst_v = dst[valid_e]
    d_v = d_flat[valid_e]
    raw_directed = int(len(src_v))

    u_all = np.minimum(src_v, dst_v)
    v_all = np.maximum(src_v, dst_v)
    keys = u_all.astype(np.int64) * np.int64(n) + v_all.astype(np.int64)
    _, uniq_idx = np.unique(keys, return_index=True)

    u_dedup = u_all[uniq_idx]
    v_dedup = v_all[uniq_idx]
    d_dedup = d_v[uniq_idx]
    dedup_count = int(len(u_dedup))

    same_part = yolo_id_np[u_dedup] == yolo_id_np[v_dedup]
    cross_dropped = int((~same_part).sum())

    u_e = np.ascontiguousarray(u_dedup[same_part], dtype=np.int64)
    v_e = np.ascontiguousarray(v_dedup[same_part], dtype=np.int64)
    d_e = np.ascontiguousarray(d_dedup[same_part], dtype=np.float32)

    graph_stats = {
        "knn_raw_directed_edges": raw_directed,
        "knn_dedup_undirected_edges": dedup_count,
        "cross_part_edges_dropped": cross_dropped,
        "intra_part_edges_kept": int(len(u_e)),
    }
    return u_e, v_e, d_e, graph_stats


@torch.no_grad()
def solve_paper3_dca_on_surfel_graph_gpu(
    mu0: torch.Tensor,
    n0: torch.Tensor,
    w_fid: torch.Tensor,
    e_i: torch.Tensor,
    e_j: torch.Tensor,
    w_edge: torch.Tensor,
    edge_len: torch.Tensor,
    s_n: float = 0.25,
    s_p: float = 0.0045,
    alpha_p: float = 0.30,
    mu_pos_weight: float = 16.0,
    lam: float = 1.65,
    beta: float = 0.62,
    gamma: float = 0.14,
    huber_delta: float = 0.28,
    max_pos_shift: torch.Tensor | None = None,
    outer_dca_iters: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[float], dict[str, Any]]:
    """
    Paper 3 Surfel-DCA Solver on Part-Aware 3D Surfel Graph `(N, M_edges)`:
      E(n, mu, z) = sum_i W_i * psi_delta(||n_i - n_i^0||) + (mu_pos/2) sum_i W_i ||mu_i - mu_i^0||^2 / s_p^2
                  + lam * sum_e w_e (1 - z_e) [ ||n_i - n_j||^2 / s_n^2 + alpha_p (n_bar_e . (mu_i - mu_j))^2 / s_p^2 ]
                  + beta * sum_e l_e z_e + gamma * sum_e z_e (1 - z_e)
    Verifies explicit DC identity `max |E_direct - (G - H)|` and strict monotonic descent `E^{k+1} <= E^k`.
    """
    n_pts = int(mu0.shape[0])
    m_edges = int(e_i.shape[0])
    dev = mu0.device
    inv_sn2 = 1.0 / (s_n * s_n)
    inv_sp2 = 1.0 / (s_p * s_p)

    if m_edges == 0:
        z_empty = torch.empty((0,), dtype=torch.float32, device=dev)
        return n0.clone(), mu0.clone(), z_empty, [0.0], {
            "outer_dca_iters": outer_dca_iters,
            "dc_identity_err_max": 0.0,
            "energy_init": 0.0,
            "energy_final": 0.0,
            "energy_drop_pct": 0.0,
            "monotonic_descent_verified": True,
            "crease_edges_count": 0,
            "crease_edges_pct": 0.0,
            "smooth_region_normal_jitter_deg_before": 0.0,
            "smooth_region_normal_jitter_deg_after": 0.0,
            "crease_region_dihedral_deg_before": 0.0,
            "crease_region_dihedral_deg_after": 0.0,
            "mean_pos_shift_mm": 0.0,
        }

    w_fid64 = w_fid.to(torch.float64)
    w64 = w_edge.to(torch.float64)
    l64 = edge_len.to(torch.float64)

    def eval_energy_f64(n_t: torch.Tensor, mu_t: torch.Tensor, z_t: torch.Tensor) -> tuple[float, float, float, float]:
        dn0 = (n_t - n0).to(torch.float64)
        rn = torch.norm(dn0, dim=-1)
        huber = torch.where(rn <= huber_delta, 0.5 * rn * rn, huber_delta * (rn - 0.5 * huber_delta))
        e_data_n = torch.sum(w_fid64 * huber)

        dmu0 = (mu_t - mu0).to(torch.float64)
        e_data_mu = 0.5 * mu_pos_weight * torch.sum(w_fid64 * torch.sum(dmu0 * dmu0, dim=-1) * inv_sp2)
        del dn0, rn, huber, dmu0

        dn_e = (n_t[e_i] - n_t[e_j]).to(torch.float64)
        q_n = torch.sum(dn_e * dn_e, dim=-1) * inv_sn2
        del dn_e

        n_bar = 0.5 * (n_t[e_i] + n_t[e_j]).to(torch.float64)
        n_bar = n_bar / torch.norm(n_bar, dim=-1, keepdim=True).clamp(min=1e-8)
        d_ij = (mu_t[e_i] - mu_t[e_j]).to(torch.float64)
        off_plane = torch.sum(n_bar * d_ij, dim=-1)
        q_e = q_n + alpha_p * (off_plane * off_plane) * inv_sp2
        del n_bar, d_ij, off_plane, q_n

        z64 = z_t.to(torch.float64)
        e_base = e_data_n + e_data_mu + lam * torch.sum(w64 * (1.0 - z64) * q_e) + beta * torch.sum(l64 * z64)
        e_bin_direct = gamma * torch.sum(z64 * (1.0 - z64))
        e_direct = e_base + e_bin_direct
        g_val = e_base + gamma * torch.sum(z64)
        h_val = gamma * torch.sum(z64 * z64)
        del q_e, z64

        e_f = float(e_direct.item())
        g_f = float(g_val.item())
        h_f = float(h_val.item())
        dc_err = abs(e_f - (g_f - h_f))
        return e_f, g_f, h_f, dc_err

    n_cur = n0.clone()
    mu_cur = mu0.clone()

    dn_init = n0[e_i] - n0[e_j]
    q_init = (dn_init * dn_init).sum(dim=-1) * inv_sn2
    ratio0 = (lam * w_edge * q_init) / (beta * edge_len).clamp(min=1e-8)
    z_cur = torch.sigmoid(4.0 * (ratio0 - 1.0)).clamp(0.0, 1.0)
    del dn_init, q_init, ratio0

    e0, _, _, max_dc_err = eval_energy_f64(n_cur, mu_cur, z_cur)
    energy_trace: list[float] = [e0]

    for _ in range(outer_dca_iters):
        n_prev = n_cur.clone()
        mu_prev = mu_cur.clone()
        z_prev = z_cur.clone()
        e_prev = energy_trace[-1]

        # ---- Substep 1: Convex Normal Subproblem (IRLS + Jacobi-PCG) ----
        c_n = lam * w_edge * (1.0 - z_cur) * inv_sn2
        deg_n = torch.zeros(n_pts, dtype=torch.float32, device=dev)
        deg_n.index_add_(0, e_i, c_n)
        deg_n.index_add_(0, e_j, c_n)

        n_try = n_cur.clone()
        for _irls in range(2):
            r_n = (n_try - n0).norm(dim=-1).clamp(min=1e-8)
            w_h = torch.where(r_n <= huber_delta, torch.ones_like(r_n), huber_delta / r_n)
            diag_d = (w_fid * w_h).clamp(min=1e-5)
            inv_m = 1.0 / (diag_d + 2.0 * deg_n).clamp(min=1e-8)

            def mv_n(x_t: torch.Tensor) -> torch.Tensor:
                y = diag_d[:, None] * x_t
                flux = (2.0 * c_n)[:, None] * (x_t[e_i] - x_t[e_j])
                y.index_add_(0, e_i, flux)
                y.index_add_(0, e_j, -flux)
                return y

            rhs = diag_d[:, None] * n0
            r = rhs - mv_n(n_try)
            zp = inv_m[:, None] * r
            p = zp.clone()
            rz = float((r.double() * zp.double()).sum().item())
            for _cg in range(18):
                if rz < 1e-13:
                    break
                ap = mv_n(p)
                pap = float((p.double() * ap.double()).sum().item())
                if pap <= 1e-16:
                    break
                alp = rz / pap
                n_try = n_try + alp * p
                r = r - alp * ap
                zp = inv_m[:, None] * r
                rz_new = float((r.double() * zp.double()).sum().item())
                p = zp + (rz_new / max(rz, 1e-20)) * p
                rz = rz_new
            n_try = n_try / n_try.norm(dim=-1, keepdim=True).clamp(min=1e-8)

        e_n, _, _, err_n = eval_energy_f64(n_try, mu_cur, z_cur)
        max_dc_err = max(max_dc_err, err_n)
        if e_n <= e_prev:
            n_cur = n_try
            e_mid1 = e_n
        else:
            accepted = False
            e_mid1 = e_prev
            for step_a in (0.5, 0.25, 0.1):
                n_bt = (1.0 - step_a) * n_prev + step_a * n_try
                n_bt = n_bt / n_bt.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                e_bt, _, _, err_bt = eval_energy_f64(n_bt, mu_cur, z_cur)
                max_dc_err = max(max_dc_err, err_bt)
                if e_bt <= e_prev:
                    n_cur = n_bt
                    e_mid1 = e_bt
                    accepted = True
                    break
            if not accepted:
                n_cur = n_prev
                e_mid1 = e_prev

        # ---- Substep 2: Convex Tangent-Plane Co-Planarity Update on mu ----
        n_bar = 0.5 * (n_cur[e_i] + n_cur[e_j])
        n_bar = n_bar / n_bar.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        c_p = lam * alpha_p * w_edge * (1.0 - z_cur) * inv_sp2
        diag_p = (mu_pos_weight * w_fid * inv_sp2).clamp(min=1e-4)

        deg_p = torch.zeros(n_pts, dtype=torch.float32, device=dev)
        deg_p.index_add_(0, e_i, c_p)
        deg_p.index_add_(0, e_j, c_p)
        inv_mp = 1.0 / (diag_p + 2.0 * deg_p).clamp(min=1e-8)

        mu_try = mu_cur.clone()

        def mv_mu(x_t: torch.Tensor) -> torch.Tensor:
            y = diag_p[:, None] * x_t
            proj = ((x_t[e_i] - x_t[e_j]) * n_bar).sum(dim=-1, keepdim=True)
            flux = (2.0 * c_p)[:, None] * proj * n_bar
            y.index_add_(0, e_i, flux)
            y.index_add_(0, e_j, -flux)
            return y

        rhs_p = diag_p[:, None] * mu0
        r = rhs_p - mv_mu(mu_try)
        zp = inv_mp[:, None] * r
        p = zp.clone()
        rz = float((r.double() * zp.double()).sum().item())
        for _cg in range(14):
            if rz < 1e-13:
                break
            ap = mv_mu(p)
            pap = float((p.double() * ap.double()).sum().item())
            if pap <= 1e-16:
                break
            alp = rz / pap
            mu_try = mu_try + alp * p
            r = r - alp * ap
            zp = inv_mp[:, None] * r
            rz_new = float((r.double() * zp.double()).sum().item())
            p = zp + (rz_new / max(rz, 1e-20)) * p
            rz = rz_new

        if max_pos_shift is not None:
            delta = mu_try - mu0
            dnorm = delta.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            scale_clamp = torch.minimum(torch.ones_like(dnorm), max_pos_shift[:, None] / dnorm)
            mu_try = mu0 + delta * scale_clamp

        e_mu, _, _, err_mu = eval_energy_f64(n_cur, mu_try, z_cur)
        max_dc_err = max(max_dc_err, err_mu)
        if e_mu <= e_mid1:
            mu_cur = mu_try
            e_mid2 = e_mu
        else:
            accepted_mu = False
            e_mid2 = e_mid1
            for step_a in (0.5, 0.25):
                mu_bt = mu_prev + step_a * (mu_try - mu_prev)
                e_bt, _, _, err_bt = eval_energy_f64(n_cur, mu_bt, z_cur)
                max_dc_err = max(max_dc_err, err_bt)
                if e_bt <= e_mid1:
                    mu_cur = mu_bt
                    e_mid2 = e_bt
                    accepted_mu = True
                    break
            if not accepted_mu:
                mu_cur = mu_prev
                e_mid2 = e_mid1

        # ---- Substep 3: Exact DC Linearization Update on Crease Indicators z_e in [0, 1] ----
        dn_c = n_cur[e_i] - n_cur[e_j]
        q_nc = (dn_c * dn_c).sum(dim=-1) * inv_sn2
        nb_c = 0.5 * (n_cur[e_i] + n_cur[e_j])
        nb_c = nb_c / nb_c.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        op_c = (nb_c * (mu_cur[e_i] - mu_cur[e_j])).sum(dim=-1)
        q_cur = q_nc + alpha_p * (op_c * op_c) * inv_sp2

        lin_coeff = beta * edge_len - lam * w_edge * q_cur + gamma * (1.0 - 2.0 * z_prev)
        z_cand = torch.where(lin_coeff < 0.0, torch.ones_like(z_cur), torch.zeros_like(z_cur))
        e_z, _, _, err_z = eval_energy_f64(n_cur, mu_cur, z_cand)
        max_dc_err = max(max_dc_err, err_z)
        if e_z <= e_mid2:
            z_cur = z_cand
            energy_trace.append(e_z)
        else:
            z_cur = z_prev
            energy_trace.append(e_mid2)

    dn_raw = (n0[e_i] - n0[e_j]).norm(dim=-1)
    dn_dca = (n_cur[e_i] - n_cur[e_j]).norm(dim=-1)
    ang_raw = 2.0 * torch.asin((0.5 * dn_raw).clamp(0.0, 1.0)) * (180.0 / math.pi)
    ang_dca = 2.0 * torch.asin((0.5 * dn_dca).clamp(0.0, 1.0)) * (180.0 / math.pi)
    smooth_e = z_cur < 0.5
    crease_e = z_cur >= 0.5
    monotonic = all(energy_trace[i + 1] <= energy_trace[i] for i in range(len(energy_trace) - 1))

    stats = {
        "outer_dca_iters": int(outer_dca_iters),
        "dc_identity_err_max": float(max_dc_err),
        "energy_init": float(energy_trace[0]),
        "energy_final": float(energy_trace[-1]),
        "energy_drop_pct": round(
            100.0 * (energy_trace[0] - energy_trace[-1]) / max(abs(energy_trace[0]), 1e-12), 2
        ),
        "monotonic_descent_verified": bool(monotonic),
        "crease_edges_count": int(crease_e.sum().item()),
        "crease_edges_pct": round(100.0 * float(crease_e.float().mean().item()), 2),
        "smooth_region_normal_jitter_deg_before": round(float(ang_raw[smooth_e].mean().item()), 3)
        if torch.any(smooth_e)
        else 0.0,
        "smooth_region_normal_jitter_deg_after": round(float(ang_dca[smooth_e].mean().item()), 3)
        if torch.any(smooth_e)
        else 0.0,
        "crease_region_dihedral_deg_before": round(float(ang_raw[crease_e].mean().item()), 3)
        if torch.any(crease_e)
        else 0.0,
        "crease_region_dihedral_deg_after": round(float(ang_dca[crease_e].mean().item()), 3)
        if torch.any(crease_e)
        else 0.0,
        "mean_pos_shift_mm": round(float((mu_cur - mu0).norm(dim=-1).mean().item() * 1000.0), 4),
    }
    return n_cur, mu_cur, z_cur, energy_trace, stats


# ---------------------------------------------------------------------------
# Step 4: Paper 3 Tier 2 NVRTC Median Depth + 5x5 Repair + 2.5D Depth-DCA
# ---------------------------------------------------------------------------


@torch.no_grad()
def repair_punch_through_depth_5x5(
    depths_raw_cpu: torch.Tensor,
    alphas_1024_cpu: torch.Tensor,
    device: torch.device,
    alpha_fg_thresh: float = 0.38,
    alpha_hole_thresh: float = 0.85,
    spike_diff_m: float = 0.008,
    min_valid_nbrs: int = 8,
    batch_size: int = 3,
) -> tuple[torch.Tensor, int]:
    """
    Mask rendered depths by GT foreground alpha and apply 5x5 q35 quantile punch-through repair
    in small mini-batches to stay comfortably under VRAM budgets. Returns `(depths_repaired_cpu, n_repaired)`.
    """
    n_views, h, w = depths_raw_cpu.shape
    depths_out_cpu = torch.empty_like(depths_raw_cpu, dtype=torch.float32)
    n_repaired = 0

    for b0 in range(0, n_views, batch_size):
        b1 = min(b0 + batch_size, n_views)
        d_raw_b = depths_raw_cpu[b0:b1].to(device=device, dtype=torch.float32)
        a_b = alphas_1024_cpu[b0:b1].to(device=device, dtype=torch.float32)

        db = torch.where(a_b > alpha_fg_thresh, d_raw_b, torch.zeros_like(d_raw_b))
        valid_b = db > 0.15

        db_pad = F.pad(
            torch.where(valid_b, db, torch.full_like(db, float("inf"))),
            (2, 2, 2, 2),
            value=float("inf"),
        )
        patches = db_pad.unfold(1, 5, 1).unfold(2, 5, 1).reshape(b1 - b0, h, w, 25)
        p_sorted, _ = torch.sort(patches, dim=-1)
        cnt_v = torch.isfinite(p_sorted).sum(dim=-1)
        q_idx = ((cnt_v - 1).clamp(min=0) * 35 // 100).long().unsqueeze(-1)
        d_q35 = torch.gather(p_sorted, -1, q_idx).squeeze(-1)

        has_nbr = (cnt_v >= min_valid_nbrs) & torch.isfinite(d_q35)
        punch = has_nbr & (
            (valid_b & ((db - d_q35) > spike_diff_m)) | ((~valid_b) & (a_b > alpha_hole_thresh))
        )
        n_repaired += int(punch.sum().item())
        repaired_b = torch.where(punch, d_q35, db)
        depths_out_cpu[b0:b1] = repaired_b.cpu()

        del d_raw_b, a_b, db, valid_b, db_pad, patches, p_sorted, cnt_v, q_idx, d_q35, has_nbr, punch, repaired_b

    _cleanup_cuda(device)
    return depths_out_cpu, n_repaired


def _build_second_diff_masks(mask_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mx = torch.zeros_like(mask_b, dtype=torch.bool)
    my = torch.zeros_like(mask_b, dtype=torch.bool)
    mx[:, :, 1:-1] = mask_b[:, :, :-2] & mask_b[:, :, 1:-1] & mask_b[:, :, 2:]
    my[:, 1:-1, :] = mask_b[:, :-2, :] & mask_b[:, 1:-1, :] & mask_b[:, 2:, :]
    return mx, my


def _apply_Bx(d_t: torch.Tensor, mx: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(d_t)
    out[:, :, 1:-1] = torch.where(mx[:, :, 1:-1], d_t[:, :, 2:] - 2.0 * d_t[:, :, 1:-1] + d_t[:, :, :-2], 0.0)
    return out


def _apply_By(d_t: torch.Tensor, my: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(d_t)
    out[:, 1:-1, :] = torch.where(my[:, 1:-1, :], d_t[:, 2:, :] - 2.0 * d_t[:, 1:-1, :] + d_t[:, :-2, :], 0.0)
    return out


def _apply_BxT(r_t: torch.Tensor) -> torch.Tensor:
    out = -2.0 * r_t
    out[:, :, :-1] += r_t[:, :, 1:]
    out[:, :, 1:] += r_t[:, :, :-1]
    return out


def _apply_ByT(r_t: torch.Tensor) -> torch.Tensor:
    out = -2.0 * r_t
    out[:, :-1, :] += r_t[:, 1:, :]
    out[:, 1:, :] += r_t[:, :-1, :]
    return out


@torch.no_grad()
def _solve_z_chambolle_pock_1d(
    lin_coeff: torch.Tensor,
    z_prev: torch.Tensor,
    active_mask: torch.Tensor,
    eta: float,
    mu_z: float,
    axis: int,
    n_pd_iters: int = 20,
) -> torch.Tensor:
    if eta <= 0.0:
        cand = torch.where(lin_coeff < 0.0, torch.ones_like(z_prev), torch.zeros_like(z_prev))
        return torch.where(active_mask, cand, torch.zeros_like(cand))

    active_f = active_mask.to(torch.float32)
    z_pd = z_prev.clone()
    z_bar = z_prev.clone()
    tau = 0.45
    sigma = 0.45
    denom = 1.0 + tau * mu_z

    if axis == 1:
        valid_pair = (active_mask[:, :-1, :] & active_mask[:, 1:, :]).to(torch.float32)
        p = torch.zeros_like(valid_pair)
        for _ in range(n_pd_iters):
            p = torch.clamp(p + sigma * (z_bar[:, 1:, :] - z_bar[:, :-1, :]), -eta, eta) * valid_pair
            kt_p = torch.zeros_like(z_pd)
            kt_p[:, 1:, :] += p
            kt_p[:, :-1, :] -= p
            z_next = ((z_pd - tau * (lin_coeff + kt_p) + tau * mu_z * z_prev) / denom).clamp(0.0, 1.0) * active_f
            z_bar = 2.0 * z_next - z_pd
            z_pd = z_next
    else:
        valid_pair = (active_mask[:, :, :-1] & active_mask[:, :, 1:]).to(torch.float32)
        p = torch.zeros_like(valid_pair)
        for _ in range(n_pd_iters):
            p = torch.clamp(p + sigma * (z_bar[:, :, 1:] - z_bar[:, :, :-1]), -eta, eta) * valid_pair
            kt_p = torch.zeros_like(z_pd)
            kt_p[:, :, 1:] += p
            kt_p[:, :, :-1] -= p
            z_next = ((z_pd - tau * (lin_coeff + kt_p) + tau * mu_z * z_prev) / denom).clamp(0.0, 1.0) * active_f
            z_bar = 2.0 * z_next - z_pd
            z_pd = z_next

    return z_pd


@torch.no_grad()
def _eval_paper3_depth_energy_f64(
    d_t: torch.Tensor,
    d0_t: torch.Tensor,
    w_t: torch.Tensor,
    mx: torch.Tensor,
    my: torch.Tensor,
    zx: torch.Tensor,
    zy: torch.Tensor,
    lam: float,
    beta: float,
    eta: float,
    gamma: float,
    inv_s2: float,
) -> tuple[float, float, float, float]:
    """
    Evaluate Paper 3 2.5D Depth-DCA energy `E_direct` and DC split `(G, H)` in float64,
    freeing each temporary float64 slab immediately to keep peak VRAM < 450 MB.
    """
    diff = (d_t - d0_t).to(torch.float64)
    e_data = 0.5 * torch.sum(w_t.to(torch.float64) * diff * diff)
    del diff

    bx = _apply_Bx(d_t, mx).to(torch.float64)
    qx = (bx * bx) * inv_s2
    del bx
    zx64 = zx.to(torch.float64)
    mx64 = mx.to(torch.float64)
    e_sx = lam * torch.sum(mx64 * (1.0 - zx64) * qx)
    del qx
    e_cx = beta * torch.sum(mx64 * zx64)
    vx_pair = (mx[:, :-1, :] & mx[:, 1:, :]).to(torch.float64)
    e_tvx = eta * torch.sum(vx_pair * torch.abs(zx64[:, 1:, :] - zx64[:, :-1, :]))
    del vx_pair
    sum_zx = torch.sum(mx64 * zx64)
    sum_zx2 = torch.sum(mx64 * zx64 * zx64)
    e_binx = gamma * torch.sum(mx64 * zx64 * (1.0 - zx64))
    del zx64, mx64

    by = _apply_By(d_t, my).to(torch.float64)
    qy = (by * by) * inv_s2
    del by
    zy64 = zy.to(torch.float64)
    my64 = my.to(torch.float64)
    e_sy = lam * torch.sum(my64 * (1.0 - zy64) * qy)
    del qy
    e_cy = beta * torch.sum(my64 * zy64)
    vy_pair = (my[:, :, :-1] & my[:, :, 1:]).to(torch.float64)
    e_tvy = eta * torch.sum(vy_pair * torch.abs(zy64[:, :, 1:] - zy64[:, :, :-1]))
    del vy_pair
    sum_zy = torch.sum(my64 * zy64)
    sum_zy2 = torch.sum(my64 * zy64 * zy64)
    e_biny = gamma * torch.sum(my64 * zy64 * (1.0 - zy64))
    del zy64, my64

    e_base = e_data + e_sx + e_sy + e_cx + e_cy + e_tvx + e_tvy
    e_direct = e_base + e_binx + e_biny
    g_val = e_base + gamma * (sum_zx + sum_zy)
    h_val = gamma * (sum_zx2 + sum_zy2)

    e_f = float(e_direct.item())
    g_f = float(g_val.item())
    h_f = float(h_val.item())
    dc_err = abs(e_f - (g_f - h_f))
    return e_f, g_f, h_f, dc_err


@torch.no_grad()
def solve_paper3_depth_dca_gpu(
    depths0_cpu: torch.Tensor,
    alphas_cpu: torch.Tensor,
    device: torch.device,
    s_d: float = 0.0040,
    lam_over_s2: float = 10.0,
    dca_iters: int = 6,
    batch_size: int = 6,
    pcg_iters: int = 18,
    n_pd_iters: int = 20,
) -> tuple[torch.Tensor, list[float], dict[str, Any]]:
    """
    Calibrated Paper 3 2.5D Depth-DCA (`E(D, z_x, z_y)`) streamed in mini-batches of 6
    from CPU -> GPU -> CPU so Depth-DCA peak GPU VRAM stays strictly < 450 MB.
    """
    n_views = int(depths0_cpu.shape[0])
    inv_s2 = 1.0 / (s_d * s_d)
    lam = lam_over_s2 * (s_d * s_d)
    beta = 1.05 * lam
    eta = 0.25 * beta
    gamma = 0.15 * beta
    mu_z = 0.02 * beta

    d_out_cpu = torch.empty_like(depths0_cpu, dtype=torch.float32)
    energy_trace_sum = np.zeros(dca_iters + 1, dtype=np.float64)
    max_dc_err = 0.0
    total_cx = total_cy = total_ax = total_ay = 0

    for b0 in range(0, n_views, batch_size):
        b1 = min(b0 + batch_size, n_views)
        d0_b = depths0_cpu[b0:b1].to(device=device, dtype=torch.float32)
        a_b = alphas_cpu[b0:b1].to(device=device, dtype=torch.float32)

        m_b = d0_b > 0.15
        w_b = torch.where(m_b, a_b.clamp(0.45, 1.0), torch.zeros_like(d0_b))
        del a_b
        mx_b, my_b = _build_second_diff_masks(m_b)
        m_f = m_b.to(torch.float32)

        d_cur = d0_b.clone()
        bx0 = _apply_Bx(d_cur, mx_b)
        by0 = _apply_By(d_cur, my_b)
        qx0 = (bx0 * bx0) * inv_s2
        qy0 = (by0 * by0) * inv_s2
        zx = torch.where(mx_b, torch.sigmoid(4.0 * ((lam * qx0) / max(beta, 1e-18) - 1.0)), torch.zeros_like(d_cur))
        zy = torch.where(my_b, torch.sigmoid(4.0 * ((lam * qy0) / max(beta, 1e-18) - 1.0)), torch.zeros_like(d_cur))
        del bx0, by0, qx0, qy0

        e_cur, _, _, err0 = _eval_paper3_depth_energy_f64(
            d_cur, d0_b, w_b, mx_b, my_b, zx, zy, lam, beta, eta, gamma, inv_s2
        )
        max_dc_err = max(max_dc_err, err0)
        energy_trace_sum[0] += e_cur

        for k in range(dca_iters):
            d_prev = d_cur.clone()
            zx_prev = zx.clone()
            zy_prev = zy.clone()
            e_prev = e_cur

            # Substep 1: Convex quadratic D-solve via Jacobi-PCG
            cx = torch.where(mx_b, 2.0 * lam * (1.0 - zx) * inv_s2, torch.zeros_like(d_cur))
            cy = torch.where(my_b, 2.0 * lam * (1.0 - zy) * inv_s2, torch.zeros_like(d_cur))

            diag_a = w_b + 4.0 * cx + 4.0 * cy
            diag_a[:, :, :-1] += cx[:, :, 1:]
            diag_a[:, :, 1:] += cx[:, :, :-1]
            diag_a[:, :-1, :] += cy[:, 1:, :]
            diag_a[:, 1:, :] += cy[:, :-1, :]
            inv_diag = torch.where(m_b, 1.0 / diag_a.clamp(min=1e-8), torch.zeros_like(d_cur))
            del diag_a

            def mv_ad(x_t: torch.Tensor) -> torch.Tensor:
                rx = cx * _apply_Bx(x_t, mx_b)
                ry = cy * _apply_By(x_t, my_b)
                return (w_b * x_t + _apply_BxT(rx) + _apply_ByT(ry)) * m_f

            r = (w_b * d0_b - mv_ad(d_cur)) * m_f
            zp = inv_diag * r
            p = zp.clone()
            rz = float(torch.sum(r.double() * zp.double()).item())
            rz0 = max(rz, 1e-30)

            for _ in range(pcg_iters):
                if rz <= 1e-11 * rz0:
                    break
                ap = mv_ad(p)
                pap = float(torch.sum(p.double() * ap.double()).item())
                if pap <= 1e-30:
                    break
                alp = rz / pap
                d_cur = (d_cur + alp * p) * m_f
                r = (r - alp * ap) * m_f
                zp = inv_diag * r
                rz_new = float(torch.sum(r.double() * zp.double()).item())
                p = zp + (rz_new / max(rz, 1e-30)) * p
                rz = rz_new

            del cx, cy, inv_diag, r, zp, p

            e_mid, _, _, err_m = _eval_paper3_depth_energy_f64(
                d_cur, d0_b, w_b, mx_b, my_b, zx_prev, zy_prev, lam, beta, eta, gamma, inv_s2
            )
            max_dc_err = max(max_dc_err, err_m)
            if e_mid > e_prev:
                accepted_d = False
                for step_a in (0.5, 0.25):
                    d_bt = d_prev + step_a * (d_cur - d_prev)
                    e_bt, _, _, err_bt = _eval_paper3_depth_energy_f64(
                        d_bt, d0_b, w_b, mx_b, my_b, zx_prev, zy_prev, lam, beta, eta, gamma, inv_s2
                    )
                    max_dc_err = max(max_dc_err, err_bt)
                    if e_bt <= e_prev:
                        d_cur = d_bt
                        e_mid = e_bt
                        accepted_d = True
                        break
                if not accepted_d:
                    d_cur = d_prev
                    e_mid = e_prev

            # Substep 2: DC step on z_x, z_y via Chambolle-Pock 1D TV-Box
            bx_c = _apply_Bx(d_cur, mx_b)
            by_c = _apply_By(d_cur, my_b)
            lin_x = beta - lam * (bx_c * bx_c * inv_s2) + gamma * (1.0 - 2.0 * zx_prev)
            lin_y = beta - lam * (by_c * by_c * inv_s2) + gamma * (1.0 - 2.0 * zy_prev)
            del bx_c, by_c

            zx_c = _solve_z_chambolle_pock_1d(lin_x, zx_prev, mx_b, eta=eta, mu_z=mu_z, axis=1, n_pd_iters=n_pd_iters)
            zy_c = _solve_z_chambolle_pock_1d(lin_y, zy_prev, my_b, eta=eta, mu_z=mu_z, axis=2, n_pd_iters=n_pd_iters)
            del lin_x, lin_y

            e_cand, _, _, err_c = _eval_paper3_depth_energy_f64(
                d_cur, d0_b, w_b, mx_b, my_b, zx_c, zy_c, lam, beta, eta, gamma, inv_s2
            )
            max_dc_err = max(max_dc_err, err_c)
            if e_cand <= e_mid:
                zx, zy, e_cur = zx_c, zy_c, e_cand
            else:
                accepted_z = False
                for step_a in (0.5, 0.25, 0.1):
                    zx_bt = (zx_prev + step_a * (zx_c - zx_prev)).clamp(0.0, 1.0)
                    zy_bt = (zy_prev + step_a * (zy_c - zy_prev)).clamp(0.0, 1.0)
                    e_bt, _, _, err_bt = _eval_paper3_depth_energy_f64(
                        d_cur, d0_b, w_b, mx_b, my_b, zx_bt, zy_bt, lam, beta, eta, gamma, inv_s2
                    )
                    max_dc_err = max(max_dc_err, err_bt)
                    if e_bt <= e_mid:
                        zx, zy, e_cur = zx_bt, zy_bt, e_bt
                        accepted_z = True
                        break
                if not accepted_z:
                    zx, zy, e_cur = zx_prev, zy_prev, e_mid

            del d_prev, zx_prev, zy_prev, zx_c, zy_c
            energy_trace_sum[k + 1] += e_cur

        d_out_cpu[b0:b1] = d_cur.cpu()
        total_cx += int(((zx >= 0.5) & mx_b).sum().item())
        total_cy += int(((zy >= 0.5) & my_b).sum().item())
        total_ax += int(mx_b.sum().item())
        total_ay += int(my_b.sum().item())

        del d0_b, m_b, w_b, mx_b, my_b, m_f, d_cur, zx, zy
        _cleanup_cuda(device)

    energy_list = [float(x) for x in energy_trace_sum.tolist()]
    monotonic = all(energy_list[i + 1] <= energy_list[i] for i in range(len(energy_list) - 1))
    stats = {
        "s_d_m": float(s_d),
        "lam_over_s2": float(lam_over_s2),
        "dca_iters": int(dca_iters),
        "pcg_iters": int(pcg_iters),
        "batch_size": int(batch_size),
        "dc_identity_err_max": float(max_dc_err),
        "energy_init": float(energy_list[0]),
        "energy_final": float(energy_list[-1]),
        "energy_drop_pct": round(
            100.0 * (energy_list[0] - energy_list[-1]) / max(abs(energy_list[0]), 1e-12), 2
        ),
        "monotonic_descent_verified": bool(monotonic),
        "crease_fraction_pct": round(100.0 * (total_cx + total_cy) / max(total_ax + total_ay, 1), 3),
    }
    return d_out_cpu, energy_list, stats


# ---------------------------------------------------------------------------
# Main Stage M1 Runner
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_stage_m1(
    out_dir: Path,
    device: str = "cuda",
    *,
    planb_ply: Path = PLANB_PLY,
    planb_parts_npz: Path = PLANB_PARTS_NPZ,
    scene_img_dir: Path = SCENE_IMG_DIR,
    sparse_txt_dir: Path = SPARSE_TXT_DIR,
) -> dict[str, Any]:
    """
    Execute Stage M1:
      - COLMAP pose + 36x1536x1536 RGBA loading
      - Aligned PLY + Part-ID loading + 36-view frame-aware Visual-Hull pruning
      - Paper 3 Tier 1 Part-Aware Surfel-DCA (`yolo_id` cross-part edges dropped)
      - Paper 3 Tier 2 NVRTC Median Depth (`36x1024x1024`) + 5x5 Repair + 2.5D Depth-DCA
      - Save `m1_dca_surfels.npz`, `m1_dca_depths_1024.npz`, `m1_report.json`
    """
    t0 = time.perf_counter()
    dev = _resolve_device(device)
    out_dir = Path(out_dir)
    m1_dir = out_dir / "m1_surfel_depth"
    m1_dir.mkdir(parents=True, exist_ok=True)

    _reset_vram_peak(dev)
    print("=" * 76, flush=True)
    print("[Stage M1] Paper 3 Part-Aware Surfel-DCA + NVRTC Median Depth + 2.5D Depth-DCA", flush=True)
    print("=" * 76, flush=True)

    # 1. Load 36 COLMAP poses & 36 RGBA images (1536x1536)
    t_load0 = time.perf_counter()
    _, poses = load_colmap_poses(sparse_txt_dir)
    view_names = [p["name"] for p in poses]
    rgb_1536_f32, alpha_1536_f32 = load_36_rgba_images(scene_img_dir, view_names)
    rgb_mean_fg = float(rgb_1536_f32[alpha_1536_f32 > 0.5].mean()) if np.any(alpha_1536_f32 > 0.5) else 0.0

    # Downsample alphas to 1024x1024 on CPU/mini-batch GPU before releasing full-res RGB
    n_views = len(poses)
    depth_res = 1024
    alphas_1024_cpu = torch.empty((n_views, depth_res, depth_res), dtype=torch.float32)
    for b0 in range(0, n_views, 6):
        b1 = min(b0 + 6, n_views)
        ab = torch.from_numpy(alpha_1536_f32[b0:b1])[:, None, :, :].to(dev)
        alphas_1024_cpu[b0:b1] = F.interpolate(ab, size=(depth_res, depth_res), mode="area")[:, 0].cpu()
        del ab
    del rgb_1536_f32
    gc.collect()
    t_load_s = time.perf_counter() - t_load0
    print(f"[M1.1 Load ({t_load_s:.2f}s)] {n_views} poses + 1536x1536 RGBA loaded (fg rgb mean={rgb_mean_fg:.4f}).", flush=True)

    # 2. Load PLANB_PLY + PLANB_PARTS_NPZ aligned + opac >= 0.02 + Visual-Hull prune
    t_vh0 = time.perf_counter()
    raw_splats = load_ply_splats(planb_ply)
    with np.load(planb_parts_npz, allow_pickle=False) as parts_npz:
        yolo_raw = np.asarray(parts_npz["instance_id_yolo11n"], dtype=np.int32)
        fastsam_raw = np.asarray(parts_npz["instance_id_fastsam"], dtype=np.int32)
    n_raw = raw_splats["n_splats"]
    if len(yolo_raw) != n_raw or len(fastsam_raw) != n_raw:
        raise ValueError(
            f"Alignment mismatch: PLY has {n_raw} splats, yolo_id has {len(yolo_raw)}, fastsam_id has {len(fastsam_raw)}"
        )

    keep_mask, view_dir_acc, vh_counts = visual_hull_alpha_prune(
        xyz_np=raw_splats["xyz"],
        opac_np=raw_splats["opac"],
        scales_np=raw_splats["scales"],
        quats_np=raw_splats["quats"],
        poses=poses,
        alphas_full=alpha_1536_f32,
        device=dev,
        min_opac=0.02,
        safety_dilate_px=5,
        max_outside_views=1,
    )
    del alpha_1536_f32
    gc.collect()

    xyz_kept = np.ascontiguousarray(raw_splats["xyz"][keep_mask], dtype=np.float32)
    opac_kept = np.ascontiguousarray(raw_splats["opac"][keep_mask], dtype=np.float32)
    scales_kept = np.ascontiguousarray(raw_splats["scales"][keep_mask], dtype=np.float32)
    quats_kept = np.ascontiguousarray(raw_splats["quats"][keep_mask], dtype=np.float32)
    rgb_sh0_kept = np.ascontiguousarray(raw_splats["rgb_sh0"][keep_mask], dtype=np.float32)
    yolo_kept = np.ascontiguousarray(yolo_raw[keep_mask], dtype=np.int32)
    fastsam_kept = np.ascontiguousarray(fastsam_raw[keep_mask], dtype=np.int32)
    n_kept = int(len(xyz_kept))
    t_vh_s = time.perf_counter() - t_vh0
    print(
        f"[M1.2 Visual-Hull Prune ({t_vh_s:.2f}s)] Kept {n_kept:,} / {n_raw:,} splats "
        f"(removed {vh_counts['pruned_total']:,}).",
        flush=True,
    )

    # 3. Paper 3 Tier 1: Part-Aware Surfel-DCA E(n, mu, z)
    t_knn0 = time.perf_counter()
    u_e, v_e, d_e, graph_stats = build_part_aware_knn_graph(xyz_kept, yolo_kept, k_nn=7)
    t_knn_s = time.perf_counter() - t_knn0
    print(
        f"[M1.3a Part-Aware kNN ({t_knn_s:.2f}s)] {graph_stats['intra_part_edges_kept']:,} intra-part edges "
        f"(dropped {graph_stats['cross_part_edges_dropped']:,} cross-part edges).",
        flush=True,
    )

    t_t10 = time.perf_counter()
    xyz_t = torch.from_numpy(xyz_kept).to(dev)
    opac_t = torch.from_numpy(opac_kept).to(dev)
    scales_t = torch.from_numpy(scales_kept).to(dev)
    quats_t = torch.from_numpy(quats_kept).to(dev)
    r_mat = _quat_wxyz_to_rotmat_torch(quats_t)

    min_axis = torch.argmin(scales_t, dim=-1)
    idx_arange = torch.arange(n_kept, device=dev)
    n0 = r_mat[idx_arange, :, min_axis]
    n0 = n0 / n0.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    v_dot = (n0 * view_dir_acc).sum(dim=-1)
    n0 = torch.where(v_dot[:, None] < 0.0, -n0, n0)

    e_i = torch.from_numpy(u_e).to(dev)
    e_j = torch.from_numpy(v_e).to(dev)
    d_et = torch.from_numpy(d_e).to(dev)
    med_d = float(np.median(d_e)) if len(d_e) > 0 else 0.004
    w_edge = torch.exp(-0.5 * (d_et / max(med_d * 1.45, 1e-4)) ** 2).clamp(min=0.05, max=1.0)
    edge_len = (d_et / max(med_d, 1e-4)).clamp(0.4, 2.2)

    if len(d_e) > 0:
        for _ in range(2):
            n_avg = torch.zeros_like(n0)
            n_avg.index_add_(0, e_i, w_edge[:, None] * n0[e_j])
            n_avg.index_add_(0, e_j, w_edge[:, None] * n0[e_i])
            flip = ((n0 * n_avg).sum(dim=-1) < -0.15) & ((n0 * view_dir_acc).sum(dim=-1).abs() < 0.25)
            n0 = torch.where(flip[:, None], -n0, n0)
            n0 = n0 / n0.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    s_sorted, _ = torch.sort(scales_t, dim=-1)
    s_mid = s_sorted[:, 1]
    s_med_global = float(torch.median(s_mid).item()) if n_kept > 0 else 0.004
    w_fid = (
        s_med_global / s_mid.clamp(min=max(s_med_global * 0.42, 1e-6), max=max(s_med_global * 1.85, 2e-6))
    ).clamp(0.55, 2.40)
    max_shift = (0.38 * s_mid).clamp(max=0.0045)

    n_dca, mu_dca, z_dca, tier1_energy_trace, tier1_stats = solve_paper3_dca_on_surfel_graph_gpu(
        mu0=xyz_t,
        n0=n0,
        w_fid=w_fid,
        e_i=e_i,
        e_j=e_j,
        w_edge=w_edge,
        edge_len=edge_len,
        s_n=0.25,
        s_p=max(med_d * 0.85, 0.0035),
        alpha_p=0.30,
        mu_pos_weight=16.0,
        lam=1.65,
        beta=0.62,
        gamma=0.14,
        huber_delta=0.28,
        max_pos_shift=max_shift,
        outer_dca_iters=8,
    )

    z_splat = torch.zeros(n_kept, dtype=torch.float32, device=dev)
    if len(e_i) > 0:
        z_splat.scatter_reduce_(0, e_i, z_dca, reduce="amax", include_self=True)
        z_splat.scatter_reduce_(0, e_j, z_dca, reduce="amax", include_self=True)

    smooth_panel = (z_splat < 0.5) & (opac_t >= 0.35) & (s_mid >= 0.75 * s_med_global)
    scales_new = scales_t.clone()
    min_s_cap = (0.45 * s_mid).clamp(min=1e-5)
    cur_min = scales_new[idx_arange, min_axis]
    scales_new[idx_arange, min_axis] = torch.where(smooth_panel, torch.minimum(cur_min, min_s_cap), cur_min)

    mu_final = torch.where(smooth_panel[:, None], xyz_t + 0.50 * (mu_dca - xyz_t), xyz_t)
    normals_final = n_dca / n_dca.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    n_smooth_panels = int(smooth_panel.sum().item())
    n_crease_surfels = int((z_splat >= 0.5).sum().item())

    xyz_out_np = mu_final.cpu().numpy().astype(np.float32)
    normals_out_np = normals_final.cpu().numpy().astype(np.float32)
    scales_out_np = scales_new.clamp(min=1e-6).cpu().numpy().astype(np.float32)
    z_splat_out_np = z_splat.cpu().numpy().astype(np.float32)

    tier1_peak_mb = _vram_mb(dev)
    del (
        xyz_t,
        opac_t,
        scales_t,
        quats_t,
        r_mat,
        min_axis,
        idx_arange,
        n0,
        v_dot,
        view_dir_acc,
        e_i,
        e_j,
        d_et,
        w_edge,
        edge_len,
        s_sorted,
        s_mid,
        w_fid,
        max_shift,
        n_dca,
        mu_dca,
        z_dca,
        z_splat,
        smooth_panel,
        scales_new,
        min_s_cap,
        cur_min,
        mu_final,
        normals_final,
    )
    _reset_vram_peak(dev)
    t_t1_s = time.perf_counter() - t_t10
    print(
        f"[M1.3b Tier 1 Surfel-DCA ({t_t1_s:.2f}s)] peak_vram={tier1_peak_mb:.1f} MB | "
        f"dc_err={tier1_stats['dc_identity_err_max']:.2e} | drop={tier1_stats['energy_drop_pct']}%",
        flush=True,
    )

    # 4. Paper 3 Tier 2: NVRTC Median Depth (36x1024x1024) + 5x5 Repair + 2.5D Depth-DCA
    t_nvrtc0 = time.perf_counter()
    raw_splats_gpu = {
        "xyz": torch.from_numpy(raw_splats["xyz"]).to(dev),
        "opac": torch.from_numpy(raw_splats["opac"]).to(dev),
        "scales": torch.from_numpy(raw_splats["scales"]).to(dev),
        "quats": torch.from_numpy(raw_splats["quats"]).to(dev),
        "sh_dc": torch.from_numpy(raw_splats["sh_dc"]).to(dev),
        "sh_degree": 0,
        "n_coeffs": 0,
        "sh_rest_raw": torch.empty((n_raw, 0), dtype=torch.float32, device=dev),
    }
    depths_raw_gpu, alphas_raw_gpu, rgbs_raw_gpu = render_36_views_median_depth_cuda(
        raw_splats_gpu, poses, H=depth_res, W=depth_res
    )
    depths_raw_cpu = depths_raw_gpu.cpu()
    tier2_nvrtc_peak_mb = _vram_mb(dev)
    del raw_splats, raw_splats_gpu, depths_raw_gpu, alphas_raw_gpu, rgbs_raw_gpu
    _reset_vram_peak(dev)
    t_nvrtc_s = time.perf_counter() - t_nvrtc0

    t_rep0 = time.perf_counter()
    depths_repaired_cpu, n_punch_repaired = repair_punch_through_depth_5x5(
        depths_raw_cpu=depths_raw_cpu,
        alphas_1024_cpu=alphas_1024_cpu,
        device=dev,
        batch_size=3,
    )
    tier2_repair_peak_mb = _vram_mb(dev)
    del depths_raw_cpu
    _reset_vram_peak(dev)
    t_rep_s = time.perf_counter() - t_rep0
    print(
        f"[M1.4a NVRTC Depth + 5x5 Repair ({t_nvrtc_s + t_rep_s:.2f}s)] "
        f"repaired={n_punch_repaired:,} px | nvrtc_vram={tier2_nvrtc_peak_mb:.1f} MB",
        flush=True,
    )

    t_t20 = time.perf_counter()
    depths_dca_cpu, tier2_energy_trace, tier2_stats = solve_paper3_depth_dca_gpu(
        depths0_cpu=depths_repaired_cpu,
        alphas_cpu=alphas_1024_cpu,
        device=dev,
        s_d=0.0040,
        lam_over_s2=10.0,
        dca_iters=6,
        batch_size=6,
        pcg_iters=18,
        n_pd_iters=20,
    )
    tier2_depth_dca_peak_mb = _vram_mb(dev)
    del depths_repaired_cpu, alphas_1024_cpu
    _cleanup_cuda(dev)
    t_t2_s = time.perf_counter() - t_t20
    print(
        f"[M1.4b Tier 2 Depth-DCA ({t_t2_s:.2f}s)] peak_vram={tier2_depth_dca_peak_mb:.1f} MB | "
        f"dc_err={tier2_stats['dc_identity_err_max']:.2e} | drop={tier2_stats['energy_drop_pct']}%",
        flush=True,
    )

    # 5. Save outputs inside out_dir / "m1_surfel_depth"
    t_save0 = time.perf_counter()
    surfels_npz_path = m1_dir / "m1_dca_surfels.npz"
    depths_npz_path = m1_dir / "m1_dca_depths_1024.npz"
    report_json_path = m1_dir / "m1_report.json"

    np.savez_compressed(
        surfels_npz_path,
        xyz=xyz_out_np,
        normals=normals_out_np,
        opac=opac_kept,
        scales=scales_out_np,
        rgb_sh0=rgb_sh0_kept,
        z_splat=z_splat_out_np,
        yolo_id=yolo_kept,
        fastsam_id=fastsam_kept,
    )
    np.savez_compressed(
        depths_npz_path,
        depths=depths_dca_cpu.numpy().astype(np.float32),
        view_names=np.array(view_names, dtype=np.str_),
    )
    t_save_s = time.perf_counter() - t_save0

    peak_vram_overall_mb = max(
        tier1_peak_mb,
        tier2_nvrtc_peak_mb,
        tier2_repair_peak_mb,
        tier2_depth_dca_peak_mb,
    )
    total_s = time.perf_counter() - t0

    report: dict[str, Any] = {
        "stage": "Stage M1: Paper 3 Tier 1 Part-Aware Surfel-DCA + Tier 2 NVRTC Median Depth & 2.5D Depth-DCA",
        "device": str(dev),
        "inputs": {
            "planb_ply": str(planb_ply),
            "planb_parts_npz": str(planb_parts_npz),
            "scene_img_dir": str(scene_img_dir),
            "sparse_txt_dir": str(sparse_txt_dir),
        },
        "outputs": {
            "m1_dir": str(m1_dir),
            "m1_dca_surfels_npz": str(surfels_npz_path),
            "m1_dca_depths_1024_npz": str(depths_npz_path),
            "m1_report_json": str(report_json_path),
        },
        "counts": {
            **vh_counts,
            **graph_stats,
            "smooth_panel_surfels": n_smooth_panels,
            "crease_surfels": n_crease_surfels,
            "view_count": n_views,
            "depth_res": depth_res,
            "punch_repaired_pixels": n_punch_repaired,
        },
        "cross_part_edges_dropped": graph_stats["cross_part_edges_dropped"],
        "peak_vram_mb": {
            "overall_peak_mb": round(peak_vram_overall_mb, 2),
            "tier1_surfel_dca_mb": round(tier1_peak_mb, 2),
            "tier2_nvrtc_depth_mb": round(tier2_nvrtc_peak_mb, 2),
            "tier2_punch_repair_mb": round(tier2_repair_peak_mb, 2),
            "tier2_depth_dca_mb": round(tier2_depth_dca_peak_mb, 2),
        },
        "timings_s": {
            "load_poses_rgba_s": round(t_load_s, 3),
            "visual_hull_prune_s": round(t_vh_s, 3),
            "part_aware_knn_s": round(t_knn_s, 3),
            "tier1_surfel_dca_s": round(t_t1_s, 3),
            "tier2_nvrtc_depth_s": round(t_nvrtc_s, 3),
            "tier2_punch_repair_s": round(t_rep_s, 3),
            "tier2_depth_dca_s": round(t_t2_s, 3),
            "save_outputs_s": round(t_save_s, 3),
            "total_s": round(total_s, 3),
        },
        "tier1_surfel_dca": {
            **tier1_stats,
            "energy_trace": tier1_energy_trace,
        },
        "tier2_depth_dca": {
            **tier2_stats,
            "energy_trace": tier2_energy_trace,
        },
    }

    report_json_path.write_text(json.dumps(_sanitize_json(report), indent=2, ensure_ascii=False), encoding="utf-8")
    _cleanup_cuda(dev)
    print(f"[Stage M1 DONE in {total_s:.2f}s] Outputs -> {m1_dir}", flush=True)
    return report


# ---------------------------------------------------------------------------
# Self-Test (Zero External File Reads)
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_self_test(device: str = "cuda") -> dict[str, Any]:
    """
    Synthetic verification (500 points + 2x32x32 depth) requiring ZERO external files:
      - Verifies Part-Aware kNN drops cross-part edges (`yolo_id[i] != yolo_id[j]`).
      - Verifies Tier 1 Surfel-DCA DC identity `|E - (G - H)| < 1e-10` and `E^{k+1} <= E^k`.
      - Verifies NVRTC renderer contract on a tiny 1-view 32x32 pose dict (on CUDA).
      - Verifies 5x5 punch-through repair and Tier 2 2.5D Depth-DCA (`batch_size=1` on 2x32x32)
        with `|E - (G - H)| < 1e-10` and `E^{k+1} <= E^k`.
      - Verifies NPZ/JSON serialization round-trip in an auto-cleaned temporary directory.
    """
    t0 = time.perf_counter()
    dev = _resolve_device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    _reset_vram_peak(dev)

    rng = np.random.default_rng(2026)

    # 1. Synthetic 500-point 2-part Surfel-DCA test
    n_pts = 500
    n_half = 250
    u_pts = rng.uniform(-0.25, 0.25, size=(n_pts, 2)).astype(np.float32)
    z_pts = np.concatenate(
        [
            np.zeros(n_half, dtype=np.float32),
            0.005 + 0.35 * np.maximum(u_pts[n_half:, 0], 0.0),
        ]
    )
    xyz_np = np.column_stack([u_pts[:, 0], u_pts[:, 1], z_pts]).astype(np.float32)
    yolo_id = np.concatenate([np.ones(n_half, dtype=np.int32), np.full(n_half, 2, dtype=np.int32)])
    fastsam_id = yolo_id.copy()

    n_raw = np.zeros((n_pts, 3), dtype=np.float32)
    n_raw[:n_half, 2] = 1.0
    n_raw[n_half:] = np.array([-0.33, 0.0, 0.94], dtype=np.float32)
    n_raw += rng.normal(0.0, 0.14, size=(n_pts, 3)).astype(np.float32)
    n_raw /= np.maximum(np.linalg.norm(n_raw, axis=1, keepdims=True), 1e-8)

    opac_np = rng.uniform(0.40, 0.98, size=(n_pts,)).astype(np.float32)
    scales_np = np.column_stack(
        [
            rng.uniform(0.001, 0.003, size=n_pts),
            rng.uniform(0.006, 0.012, size=n_pts),
            rng.uniform(0.010, 0.016, size=n_pts),
        ]
    ).astype(np.float32)
    rgb_sh0_np = rng.uniform(0.1, 0.9, size=(n_pts, 3)).astype(np.float32)

    u_e, v_e, d_e, graph_stats = build_part_aware_knn_graph(xyz_np, yolo_id, k_nn=7, min_max_d=0.10)
    assert graph_stats["cross_part_edges_dropped"] > 0, "Expected cross-part edges between adjacent synthetic parts"
    assert graph_stats["intra_part_edges_kept"] > 0, "Expected intra-part edges"
    assert np.all(yolo_id[u_e] == yolo_id[v_e]), "Cross-part edge leaked into surfel graph"

    xyz_t = torch.from_numpy(xyz_np).to(dev)
    n0_t = torch.from_numpy(n_raw).to(dev)
    opac_t = torch.from_numpy(opac_np).to(dev)
    scales_t = torch.from_numpy(scales_np).to(dev)
    e_i = torch.from_numpy(u_e).to(dev)
    e_j = torch.from_numpy(v_e).to(dev)
    d_et = torch.from_numpy(d_e).to(dev)
    med_d = float(np.median(d_e))
    w_edge = torch.exp(-0.5 * (d_et / max(med_d * 1.45, 1e-4)) ** 2).clamp(min=0.05, max=1.0)
    edge_len = (d_et / max(med_d, 1e-4)).clamp(0.4, 2.2)

    s_mid = torch.sort(scales_t, dim=-1).values[:, 1]
    s_med = float(torch.median(s_mid).item())
    w_fid = (s_med / s_mid.clamp(min=s_med * 0.42, max=s_med * 1.85)).clamp(0.55, 2.40)

    n_dca, mu_dca, z_dca, t1_trace, t1_stats = solve_paper3_dca_on_surfel_graph_gpu(
        mu0=xyz_t,
        n0=n0_t,
        w_fid=w_fid,
        e_i=e_i,
        e_j=e_j,
        w_edge=w_edge,
        edge_len=edge_len,
        s_n=0.25,
        s_p=max(med_d * 0.85, 0.0035),
        alpha_p=0.30,
        mu_pos_weight=16.0,
        lam=1.65,
        beta=0.62,
        gamma=0.14,
        huber_delta=0.28,
        max_pos_shift=(0.38 * s_mid).clamp(max=0.0045),
        outer_dca_iters=8,
    )
    assert t1_stats["dc_identity_err_max"] < 1e-10, f"Tier 1 DC error too large: {t1_stats['dc_identity_err_max']}"
    assert t1_stats["monotonic_descent_verified"], f"Tier 1 non-monotonic trace: {t1_trace}"
    assert t1_trace[-1] <= t1_trace[0], "Tier 1 final energy did not decrease"

    z_splat = torch.zeros(n_pts, dtype=torch.float32, device=dev)
    z_splat.scatter_reduce_(0, e_i, z_dca, reduce="amax", include_self=True)
    z_splat.scatter_reduce_(0, e_j, z_dca, reduce="amax", include_self=True)
    smooth_panel = (z_splat < 0.5) & (opac_t >= 0.35) & (s_mid >= 0.75 * s_med)
    mu_final = torch.where(smooth_panel[:, None], xyz_t + 0.50 * (mu_dca - xyz_t), xyz_t)
    normals_final = n_dca / n_dca.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    # 2. Tiny NVRTC renderer contract check (only when CUDA available)
    nvrtc_checked = False
    if dev.type == "cuda":
        tiny_splats = {
            "xyz": torch.tensor([[0.0, 0.0, 2.0]], dtype=torch.float32, device=dev),
            "opac": torch.tensor([0.95], dtype=torch.float32, device=dev),
            "scales": torch.tensor([[0.08, 0.08, 0.08]], dtype=torch.float32, device=dev),
            "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=dev),
            "sh_dc": torch.tensor([[0.5, 0.5, 0.5]], dtype=torch.float32, device=dev),
            "sh_degree": 0,
            "n_coeffs": 0,
            "sh_rest_raw": torch.empty((1, 0), dtype=torch.float32, device=dev),
        }
        tiny_pose = [
            {
                "name": "syn_000.png",
                "R": np.eye(3, dtype=np.float32),
                "t": np.zeros(3, dtype=np.float32),
                "C": np.zeros(3, dtype=np.float32),
                "cam": {"w": 32, "h": 32, "fx": 32.0, "fy": 32.0, "cx": 16.0, "cy": 16.0},
            }
        ]
        d_nv, a_nv, _ = render_36_views_median_depth_cuda(tiny_splats, tiny_pose, H=32, W=32)
        assert d_nv.shape == (1, 32, 32) and float(a_nv[0, 16, 16].item()) > 0.5
        nvrtc_checked = True
        del tiny_splats, d_nv, a_nv

    # 3. Synthetic 2x32x32 Punch-Through Repair + 2.5D Depth-DCA test
    d0 = torch.zeros((2, 32, 32), dtype=torch.float32)
    a0 = torch.zeros((2, 32, 32), dtype=torch.float32)
    a0[:, 4:28, 4:28] = 1.0
    d0[:, 4:28, 4:16] = 2.00
    d0[:, 4:28, 16:28] = 2.35
    noise = torch.from_numpy(rng.normal(0.0, 0.003, size=(2, 32, 32)).astype(np.float32))
    d0 = torch.where(a0 > 0.5, d0 + noise, torch.zeros_like(d0))
    # Inject synthetic punch-through spikes & dropout inside foreground
    d0[0, 10, 10] = 2.05
    d0[1, 20, 20] = 0.0

    d_rep, n_rep = repair_punch_through_depth_5x5(d0, a0, device=dev, batch_size=1)
    assert n_rep >= 2, f"Expected >= 2 punch-through pixels repaired, got {n_rep}"
    assert abs(float(d_rep[0, 10, 10].item()) - 2.00) < 0.02
    assert abs(float(d_rep[1, 20, 20].item()) - 2.35) < 0.02

    d_dca, t2_trace, t2_stats = solve_paper3_depth_dca_gpu(
        depths0_cpu=d_rep,
        alphas_cpu=a0,
        device=dev,
        s_d=0.0040,
        lam_over_s2=10.0,
        dca_iters=6,
        batch_size=1,
        pcg_iters=18,
    )
    assert d_dca.shape == (2, 32, 32) and bool(torch.isfinite(d_dca).all())
    assert t2_stats["dc_identity_err_max"] < 1e-10, f"Tier 2 DC error too large: {t2_stats['dc_identity_err_max']}"
    assert t2_stats["monotonic_descent_verified"], f"Tier 2 non-monotonic trace: {t2_trace}"
    assert t2_trace[-1] <= t2_trace[0], "Tier 2 final energy did not decrease"

    # 4. Temporary NPZ contract round-trip check
    with tempfile.TemporaryDirectory(prefix="m01_selftest_") as tmp:
        m1_dir = Path(tmp) / "m1_surfel_depth"
        m1_dir.mkdir(parents=True, exist_ok=True)
        surf_p = m1_dir / "m1_dca_surfels.npz"
        dep_p = m1_dir / "m1_dca_depths_1024.npz"
        np.savez_compressed(
            surf_p,
            xyz=mu_final.cpu().numpy().astype(np.float32),
            normals=normals_final.cpu().numpy().astype(np.float32),
            opac=opac_np,
            scales=scales_np,
            rgb_sh0=rgb_sh0_np,
            z_splat=z_splat.cpu().numpy().astype(np.float32),
            yolo_id=yolo_id,
            fastsam_id=fastsam_id,
        )
        np.savez_compressed(
            dep_p,
            depths=d_dca.numpy().astype(np.float32),
            view_names=np.array(["syn_000.png", "syn_001.png"], dtype=np.str_),
        )
        with np.load(surf_p, allow_pickle=False) as s_chk, np.load(dep_p, allow_pickle=False) as d_chk:
            assert set(s_chk.files) == {"xyz", "normals", "opac", "scales", "rgb_sh0", "z_splat", "yolo_id", "fastsam_id"}
            assert set(d_chk.files) == {"depths", "view_names"}
            assert s_chk["yolo_id"].dtype == np.int32 and d_chk["depths"].dtype == np.float32

    peak_mb = _vram_mb(dev)
    del xyz_t, n0_t, opac_t, scales_t, e_i, e_j, d_et, w_edge, edge_len, s_mid, w_fid
    del n_dca, mu_dca, z_dca, z_splat, smooth_panel, mu_final, normals_final
    _cleanup_cuda(dev)

    return {
        "status": "PASS",
        "device": str(dev),
        "nvrtc_contract_checked": nvrtc_checked,
        "synthetic_points": n_pts,
        "cross_part_edges_dropped": graph_stats["cross_part_edges_dropped"],
        "intra_part_edges_kept": graph_stats["intra_part_edges_kept"],
        "tier1_dc_identity_err_max": t1_stats["dc_identity_err_max"],
        "tier1_monotonic_descent": t1_stats["monotonic_descent_verified"],
        "tier1_energy_trace": t1_trace,
        "punch_repaired_pixels": n_rep,
        "tier2_dc_identity_err_max": t2_stats["dc_identity_err_max"],
        "tier2_monotonic_descent": t2_stats["monotonic_descent_verified"],
        "tier2_energy_trace": t2_trace,
        "peak_vram_mb": round(peak_mb, 2),
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage M1: Paper 3 Part-Aware Surfel-DCA + NVRTC Median Depth + 2.5D Depth-DCA"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_STAGE5_OUT_DIR,
        help="Stage 5 root output directory (writes under <out-dir>/m1_surfel_depth).",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Compute device (default: cuda).")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic 500-point + 2x32x32 self-test with zero external file reads.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.self_test:
        res = run_self_test(device=args.device)
        print(json.dumps(_sanitize_json(res), indent=2, ensure_ascii=False))
        return 0

    report = run_stage_m1(out_dir=args.out_dir, device=args.device)
    print(json.dumps(_sanitize_json(report), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
