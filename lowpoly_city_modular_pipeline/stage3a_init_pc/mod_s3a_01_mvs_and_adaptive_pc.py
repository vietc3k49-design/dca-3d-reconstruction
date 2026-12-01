from __future__ import annotations

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import os
import re
import struct
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree


# ---------------------------------------------------------------------------
# Path & COLMAP Sparse Binary Readers (100% self-contained)
# ---------------------------------------------------------------------------

_COLMAP_CAM_MODEL_NUM_PARAMS: Dict[int, Tuple[str, int]] = {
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


def map_image_name_to_priority_png(img_name: str, priority_dir: Path | str) -> Path:
    """Map an image filename (e.g. 'view_000_tierA_....png') to 'priority_dir/view_000.png'."""
    stem = Path(img_name).stem
    m = re.match(r"^(view_\d{3})", stem)
    if not m:
        raise ValueError(f"Image name '{img_name}' does not start with 'view_XXX'.")
    return Path(priority_dir) / f"{m.group(1)}.png"


def _qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert COLMAP quaternion (qw, qx, qy, qz) to 3x3 world-to-camera rotation matrix."""
    qw, qx, qy, qz = [float(x) for x in qvec]
    return np.array(
        [
            [1.0 - 2.0 * qy * qy - 2.0 * qz * qz, 2.0 * qx * qy - 2.0 * qw * qz, 2.0 * qx * qz + 2.0 * qw * qy],
            [2.0 * qx * qy + 2.0 * qw * qz, 1.0 - 2.0 * qx * qx - 2.0 * qz * qz, 2.0 * qy * qz - 2.0 * qw * qx],
            [2.0 * qx * qz - 2.0 * qw * qy, 2.0 * qy * qz + 2.0 * qw * qx, 1.0 - 2.0 * qx * qx - 2.0 * qy * qy],
        ],
        dtype=np.float64,
    )


def _camera_params_to_K(model_id: int, params: np.ndarray) -> np.ndarray:
    """Build 3x3 intrinsic matrix K from COLMAP camera model params."""
    model_name = _COLMAP_CAM_MODEL_NUM_PARAMS.get(model_id, ("UNKNOWN", 0))[0]
    if model_name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        fx = fy = float(params[0])
        cx, cy = float(params[1]), float(params[2])
    elif model_name in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "FOV", "THIN_PRISM_FISHEYE"):
        fx, fy, cx, cy = float(params[0]), float(params[1]), float(params[2]), float(params[3])
    else:
        raise ValueError(f"Unsupported COLMAP camera model_id={model_id}")
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def read_colmap_cameras_bin(path: Path | str) -> Dict[int, dict]:
    """Read COLMAP cameras.bin into dict keyed by camera_id."""
    cameras: Dict[int, dict] = {}
    with open(path, "rb") as fid:
        num_cameras = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num_cameras):
            cam_id, model_id, width, height = struct.unpack("<IiQQ", fid.read(24))
            if model_id not in _COLMAP_CAM_MODEL_NUM_PARAMS:
                raise ValueError(f"Unknown COLMAP camera model_id: {model_id}")
            model_name, num_params = _COLMAP_CAM_MODEL_NUM_PARAMS[model_id]
            params = np.array(struct.unpack(f"<{num_params}d", fid.read(8 * num_params)), dtype=np.float64)
            cameras[cam_id] = {
                "id": cam_id,
                "model_id": model_id,
                "model": model_name,
                "width": int(width),
                "height": int(height),
                "params": params,
                "K": _camera_params_to_K(model_id, params),
            }
    return cameras


def read_colmap_images_bin(path: Path | str) -> Dict[int, dict]:
    """Read COLMAP images.bin into dict keyed by image_id."""
    images: Dict[int, dict] = {}
    with open(path, "rb") as fid:
        num_images = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num_images):
            img_id = struct.unpack("<I", fid.read(4))[0]
            qvec = np.array(struct.unpack("<4d", fid.read(32)), dtype=np.float64)
            tvec = np.array(struct.unpack("<3d", fid.read(24)), dtype=np.float64)
            cam_id = struct.unpack("<I", fid.read(4))[0]
            name_bytes = bytearray()
            while True:
                ch = fid.read(1)
                if not ch or ch == b"\x00":
                    break
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8", errors="replace")
            num_pts2d = struct.unpack("<Q", fid.read(8))[0]
            if num_pts2d > 0:
                fid.seek(num_pts2d * 24, os.SEEK_CUR)
            R = _qvec_to_rotmat(qvec)
            C = -(R.T @ tvec)
            images[img_id] = {
                "id": img_id,
                "qvec": qvec,
                "tvec": tvec,
                "camera_id": cam_id,
                "name": name,
                "R": R.astype(np.float32),
                "C": C.astype(np.float32),
            }
    return images


def load_colmap_extrinsics_intrinsics(
    sparse_dir: Path | str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], Tuple[int, int]]:
    """Load sorted (R, C, K, names, (H, W)) from COLMAP sparse/0 binary folder.

    Convention:
        X_cam = R @ (X_world - C)
        where R is (V, 3, 3) world-to-camera rotation and C is (V, 3) camera center in world coords.
    """
    sparse_path = Path(sparse_dir)
    cameras = read_colmap_cameras_bin(sparse_path / "cameras.bin")
    images = read_colmap_images_bin(sparse_path / "images.bin")
    if not images:
        raise RuntimeError(f"No registered images found in {sparse_path / 'images.bin'}")

    sorted_imgs = sorted(images.values(), key=lambda x: x["name"])
    R_list, C_list, K_list, names = [], [], [], []
    hw_set = set()
    for im in sorted_imgs:
        cam = cameras[im["camera_id"]]
        R_list.append(im["R"])
        C_list.append(im["C"])
        K_list.append(cam["K"])
        names.append(im["name"])
        hw_set.add((cam["height"], cam["width"]))

    if len(hw_set) != 1:
        raise ValueError(f"Expected uniform camera resolution in sparse model, got {hw_set}")
    res_hw = next(iter(hw_set))
    return (
        np.stack(R_list, axis=0).astype(np.float32),
        np.stack(C_list, axis=0).astype(np.float32),
        np.stack(K_list, axis=0).astype(np.float32),
        names,
        res_hw,
    )


# ---------------------------------------------------------------------------
# PLY I/O (Binary Little-Endian & ASCII)
# ---------------------------------------------------------------------------

_PLY_TYPE_MAP = {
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


def read_colmap_ply_xyz_normal_rgb(
    ply_path: Path | str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read binary little-endian or ASCII PLY returning (xyz[N,3], normals[N,3], rgb[N,3])."""
    path = Path(ply_path)
    with open(path, "rb") as f:
        header_lines: List[str] = []
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"Unexpected EOF reading PLY header: {path}")
            line = raw.decode("ascii", errors="replace").strip()
            header_lines.append(line)
            if line == "end_header":
                break
        data_offset = f.tell()

    fmt = None
    num_vertices = 0
    in_vertex = False
    vertex_props: List[Tuple[str, str]] = []
    for line in header_lines:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                num_vertices = int(parts[2])
        elif parts[0] == "property" and in_vertex:
            if parts[1] == "list":
                raise ValueError("List properties on vertex element are not supported")
            vertex_props.append((parts[2], parts[1]))

    if fmt not in ("binary_little_endian", "ascii"):
        raise ValueError(f"Unsupported PLY format '{fmt}' in {path}")

    if num_vertices == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint8),
        )

    prop_names = [p[0] for p in vertex_props]
    if fmt == "binary_little_endian":
        dtype = np.dtype([(name, _PLY_TYPE_MAP[ptype]) for name, ptype in vertex_props])
        with open(path, "rb") as f:
            f.seek(data_offset)
            arr = np.fromfile(f, dtype=dtype, count=num_vertices)
        xyz = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32)
        if all(k in prop_names for k in ("nx", "ny", "nz")):
            normals = np.column_stack([arr["nx"], arr["ny"], arr["nz"]]).astype(np.float32)
        else:
            normals = np.zeros((num_vertices, 3), dtype=np.float32)
        if all(k in prop_names for k in ("red", "green", "blue")):
            rgb = np.column_stack([arr["red"], arr["green"], arr["blue"]]).astype(np.uint8)
        elif all(k in prop_names for k in ("r", "g", "b")):
            rgb = np.column_stack([arr["r"], arr["g"], arr["b"]]).astype(np.uint8)
        else:
            rgb = np.full((num_vertices, 3), 128, dtype=np.uint8)
        return xyz, normals, rgb

    # ASCII PLY
    with open(path, "r", encoding="ascii", errors="replace") as f:
        while True:
            line = f.readline()
            if not line or line.strip() == "end_header":
                break
        rows = []
        for _ in range(num_vertices):
            line = f.readline()
            if not line:
                break
            rows.append([float(tok) for tok in line.strip().split()])
    mat = np.asarray(rows, dtype=np.float64)
    idx_map = {name: i for i, name in enumerate(prop_names)}
    xyz = mat[:, [idx_map["x"], idx_map["y"], idx_map["z"]]].astype(np.float32)
    if all(k in idx_map for k in ("nx", "ny", "nz")):
        normals = mat[:, [idx_map["nx"], idx_map["ny"], idx_map["nz"]]].astype(np.float32)
    else:
        normals = np.zeros((len(xyz), 3), dtype=np.float32)
    if all(k in idx_map for k in ("red", "green", "blue")):
        rgb = np.clip(mat[:, [idx_map["red"], idx_map["green"], idx_map["blue"]]], 0, 255).astype(np.uint8)
    elif all(k in idx_map for k in ("r", "g", "b")):
        rgb = np.clip(mat[:, [idx_map["r"], idx_map["g"], idx_map["b"]]], 0, 255).astype(np.uint8)
    else:
        rgb = np.full((len(xyz), 3), 128, dtype=np.uint8)
    return xyz, normals, rgb


def write_ply_xyz_normal_rgb(
    ply_path: Path | str,
    xyz: np.ndarray,
    normals: np.ndarray,
    rgb: np.ndarray,
    binary: bool = True,
) -> None:
    """Write xyz (float32), normals (float32), rgb (uint8) to PLY (binary_little_endian or ASCII)."""
    path = Path(ply_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz_f = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    n_pts = len(xyz_f)
    if normals is None or len(normals) == 0:
        nrm_f = np.zeros((n_pts, 3), dtype=np.float32)
    else:
        nrm_f = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    if rgb is None or len(rgb) == 0:
        rgb_u = np.full((n_pts, 3), 128, dtype=np.uint8)
    else:
        rgb_u = np.clip(np.asarray(rgb), 0, 255).astype(np.uint8).reshape(-1, 3)

    fmt_line = "format binary_little_endian 1.0" if binary else "format ascii 1.0"
    header = "\n".join(
        [
            "ply",
            fmt_line,
            f"element vertex {n_pts}",
            "property float x",
            "property float y",
            "property float z",
            "property float nx",
            "property float ny",
            "property float nz",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "end_header\n",
        ]
    )

    if binary:
        dtype = np.dtype(
            [
                ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                ("red", "<u1"), ("green", "<u1"), ("blue", "<u1"),
            ]
        )
        rec = np.empty(n_pts, dtype=dtype)
        if n_pts > 0:
            rec["x"], rec["y"], rec["z"] = xyz_f[:, 0], xyz_f[:, 1], xyz_f[:, 2]
            rec["nx"], rec["ny"], rec["nz"] = nrm_f[:, 0], nrm_f[:, 1], nrm_f[:, 2]
            rec["red"], rec["green"], rec["blue"] = rgb_u[:, 0], rgb_u[:, 1], rgb_u[:, 2]
        with open(path, "wb") as f:
            f.write(header.encode("ascii"))
            rec.tofile(f)
    else:
        with open(path, "w", encoding="ascii") as f:
            f.write(header)
            for i in range(n_pts):
                f.write(
                    f"{xyz_f[i,0]:.6f} {xyz_f[i,1]:.6f} {xyz_f[i,2]:.6f} "
                    f"{nrm_f[i,0]:.6f} {nrm_f[i,1]:.6f} {nrm_f[i,2]:.6f} "
                    f"{int(rgb_u[i,0])} {int(rgb_u[i,1])} {int(rgb_u[i,2])}\n"
                )


# ---------------------------------------------------------------------------
# GPU Alpha Visual Hull & Visibility-Aware FastSAM Priority Voting
# ---------------------------------------------------------------------------

def _load_alpha_and_priority_stack(
    names: List[str],
    src_img_dir: Path | str,
    priority_dir: Optional[Path | str],
    eval_size: int,
    alpha_thresh: int,
    dilate_px: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load RGBA alpha masks (dilated) and nearest-resized priority maps onto device."""
    src_dir = Path(src_img_dir)
    alpha_list = []
    pri_list = []

    for name in names:
        img_path = src_dir / name
        rgba = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if rgba is None:
            raise FileNotFoundError(f"Could not read source RGBA image: {img_path}")
        if rgba.ndim == 2:
            alpha = rgba
        elif rgba.shape[2] >= 4:
            alpha = rgba[:, :, 3]
        else:
            alpha = np.full(rgba.shape[:2], 255, dtype=np.uint8)

        if alpha.shape != (eval_size, eval_size):
            alpha_rs = cv2.resize(alpha, (eval_size, eval_size), interpolation=cv2.INTER_AREA)
        else:
            alpha_rs = alpha
        fg = (alpha_rs > alpha_thresh).astype(np.uint8)
        alpha_list.append(fg)

        if priority_dir is not None:
            p_path = map_image_name_to_priority_png(name, priority_dir)
            pmap = cv2.imread(str(p_path), cv2.IMREAD_GRAYSCALE)
            if pmap is None:
                raise FileNotFoundError(f"Could not read priority map: {p_path}")
            if pmap.shape != (eval_size, eval_size):
                pmap_rs = cv2.resize(pmap, (eval_size, eval_size), interpolation=cv2.INTER_NEAREST)
            else:
                pmap_rs = pmap
            pri_list.append(pmap_rs)
        else:
            pri_list.append(np.zeros((eval_size, eval_size), dtype=np.uint8))

    fg_t = torch.from_numpy(np.stack(alpha_list, axis=0)).to(device=device, dtype=torch.float32)  # (V, H, W)
    if dilate_px > 0:
        k = 2 * dilate_px + 1
        fg_t = F.max_pool2d(fg_t.unsqueeze(1), kernel_size=k, stride=1, padding=dilate_px).squeeze(1)
    fg_bool = fg_t > 0.5
    pri_t = torch.from_numpy(np.stack(pri_list, axis=0)).to(device=device, dtype=torch.uint8)
    return fg_bool, pri_t


def _project_points_batched(
    pts_t: torch.Tensor,  # (P, 3)
    R_b: torch.Tensor,    # (B, 3, 3)
    C_b: torch.Tensor,    # (B, 3)
    fx_b: torch.Tensor,   # (B,)
    fy_b: torch.Tensor,   # (B,)
    cx_b: torch.Tensor,   # (B,)
    cy_b: torch.Tensor,   # (B,)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project world points into B cameras. Returns (u, v, z) each of shape (B, P)."""
    # X_cam = (X_world - C) @ R^T  -> (B, P, 3)
    diff = pts_t.unsqueeze(0) - C_b.unsqueeze(1)
    xcam = torch.bmm(diff, R_b.transpose(1, 2))
    z = xcam[:, :, 2]
    z_safe = torch.where(z > 1e-6, z, torch.ones_like(z))
    u = fx_b.unsqueeze(1) * (xcam[:, :, 0] / z_safe) + cx_b.unsqueeze(1)
    v = fy_b.unsqueeze(1) * (xcam[:, :, 1] / z_safe) + cy_b.unsqueeze(1)
    return u, v, z


@torch.no_grad()
def gpu_alpha_visual_hull_and_fastsam_vote(
    xyz: np.ndarray,
    R: np.ndarray,
    C: np.ndarray,
    K: np.ndarray,
    names: List[str],
    src_img_dir: Path | str,
    priority_dir: Optional[Path | str],
    res_hw: Tuple[int, int] = (1536, 1536),
    eval_size: int = 512,
    zbuf_size: int = 384,
    alpha_thresh: int = 16,
    dilate_px: int = 2,
    min_fg_frac: float = 0.92,
    min_in_frame: int = 2,
    z_tol_rel: float = 0.015,
    device: Optional[str | torch.device] = None,
    view_batch_size: int = 8,
    point_chunk_size: int = 250000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Filter raw MVS points via multi-view alpha visual hull and assign FastSAM priority tiers.

    Returns:
        keep_mask: (N,) bool
        priority_tier: (N_kept,) uint8 (2=HIGH, 1=MID, 0=BASE)
        vis_count: (N_kept,) int32
        high_vote_frac: (N_kept,) float32
        hull_stats: summary dictionary including peak VRAM MB
    """
    n_pts = int(len(xyz))
    if n_pts == 0:
        empty_b = np.zeros((0,), dtype=bool)
        empty_u8 = np.zeros((0,), dtype=np.uint8)
        empty_i = np.zeros((0,), dtype=np.int32)
        empty_f = np.zeros((0,), dtype=np.float32)
        return empty_b, empty_u8, empty_i, empty_f, {
            "raw_points": 0, "kept_points": 0, "rejected_points": 0,
            "tier_counts": {"0": 0, "1": 0, "2": 0}, "peak_vram_mb": 0.0,
        }

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    fg_bool, pri_t = _load_alpha_and_priority_stack(
        names, src_img_dir, priority_dir, eval_size, alpha_thresh, dilate_px, dev
    )

    H_src, W_src = int(res_hw[0]), int(res_hw[1])
    sx_e = float(eval_size) / float(W_src)
    sy_e = float(eval_size) / float(H_src)
    sx_z = float(zbuf_size) / float(W_src)
    sy_z = float(zbuf_size) / float(H_src)

    R_t = torch.from_numpy(np.asarray(R, dtype=np.float32)).to(dev)
    C_t = torch.from_numpy(np.asarray(C, dtype=np.float32)).to(dev)
    K_np = np.asarray(K, dtype=np.float32)
    fx_e = torch.from_numpy(K_np[:, 0, 0] * sx_e).to(dev)
    fy_e = torch.from_numpy(K_np[:, 1, 1] * sy_e).to(dev)
    cx_e = torch.from_numpy(K_np[:, 0, 2] * sx_e).to(dev)
    cy_e = torch.from_numpy(K_np[:, 1, 2] * sy_e).to(dev)

    fx_z = torch.from_numpy(K_np[:, 0, 0] * sx_z).to(dev)
    fy_z = torch.from_numpy(K_np[:, 1, 1] * sy_z).to(dev)
    cx_z = torch.from_numpy(K_np[:, 0, 2] * sx_z).to(dev)
    cy_z = torch.from_numpy(K_np[:, 1, 2] * sy_z).to(dev)

    n_views = len(names)
    in_frame_cnt = torch.zeros(n_pts, dtype=torch.int32, device=dev)
    fg_hit_cnt = torch.zeros(n_pts, dtype=torch.int32, device=dev)

    xyz_f32 = np.asarray(xyz, dtype=np.float32)

    # Pass 1: Multi-view alpha visual hull filtering
    for p0 in range(0, n_pts, point_chunk_size):
        p1 = min(n_pts, p0 + point_chunk_size)
        pts_chunk = torch.from_numpy(xyz_f32[p0:p1]).to(dev)
        for v0 in range(0, n_views, view_batch_size):
            v1 = min(n_views, v0 + view_batch_size)
            u, v, z = _project_points_batched(
                pts_chunk, R_t[v0:v1], C_t[v0:v1],
                fx_e[v0:v1], fy_e[v0:v1], cx_e[v0:v1], cy_e[v0:v1]
            )
            in_fr = (z > 1e-4) & (u >= 0.0) & (u < eval_size) & (v >= 0.0) & (v < eval_size)
            ix = torch.floor(u).long().clamp(0, eval_size - 1)
            iy = torch.floor(v).long().clamp(0, eval_size - 1)
            b_idx = torch.arange(v0, v1, device=dev).unsqueeze(1).expand_as(ix)
            fg_vals = fg_bool[b_idx, iy, ix] & in_fr
            in_frame_cnt[p0:p1] += in_fr.sum(dim=0, dtype=torch.int32)
            fg_hit_cnt[p0:p1] += fg_vals.sum(dim=0, dtype=torch.int32)

    fg_frac = fg_hit_cnt.float() / in_frame_cnt.clamp(min=1).float()
    keep_t = (in_frame_cnt >= min_in_frame) & (fg_frac >= min_fg_frac)
    keep_mask = keep_t.cpu().numpy()

    kept_xyz_np = xyz_f32[keep_mask]
    n_kept = int(len(kept_xyz_np))
    if n_kept == 0:
        peak_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)) if dev.type == "cuda" else 0.0
        return keep_mask, np.zeros((0,), dtype=np.uint8), np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32), {
            "raw_points": n_pts, "kept_points": 0, "rejected_points": n_pts,
            "tier_counts": {"0": 0, "1": 0, "2": 0}, "peak_vram_mb": peak_mb,
        }

    bbox_min = kept_xyz_np.min(axis=0)
    bbox_max = kept_xyz_np.max(axis=0)
    scene_diag = float(np.linalg.norm(bbox_max - bbox_min))
    scene_eps = 1e-4 * max(scene_diag, 1.0)

    kept_pts_t = torch.from_numpy(kept_xyz_np).to(dev)
    vis_cnt = torch.zeros(n_kept, dtype=torch.int32, device=dev)
    high_votes = torch.zeros(n_kept, dtype=torch.int32, device=dev)
    mid_votes = torch.zeros(n_kept, dtype=torch.int32, device=dev)

    # Pass 2: Z-buffer occlusion check + visibility-aware FastSAM voting
    for v0 in range(0, n_views, view_batch_size):
        v1 = min(n_views, v0 + view_batch_size)
        B = v1 - v0
        zbuf_flat = torch.full((B * zbuf_size * zbuf_size,), 1e9, dtype=torch.float32, device=dev)

        # Scatter min-depth across all kept points in chunks
        for p0 in range(0, n_kept, point_chunk_size):
            p1 = min(n_kept, p0 + point_chunk_size)
            pts_c = kept_pts_t[p0:p1]
            uz, vz, z = _project_points_batched(
                pts_c, R_t[v0:v1], C_t[v0:v1],
                fx_z[v0:v1], fy_z[v0:v1], cx_z[v0:v1], cy_z[v0:v1]
            )
            in_z = (z > 1e-4) & (uz >= 0.0) & (uz < zbuf_size) & (vz >= 0.0) & (vz < zbuf_size)
            if in_z.any():
                b_grid = torch.arange(B, device=dev).unsqueeze(1).expand_as(uz)
                ix_z = torch.floor(uz[in_z]).long().clamp(0, zbuf_size - 1)
                iy_z = torch.floor(vz[in_z]).long().clamp(0, zbuf_size - 1)
                lin = b_grid[in_z] * (zbuf_size * zbuf_size) + iy_z * zbuf_size + ix_z
                zbuf_flat.scatter_reduce_(0, lin, z[in_z], reduce="amin", include_self=True)

        zbuf_4d = zbuf_flat.view(B, 1, zbuf_size, zbuf_size)
        z_min_3x3 = -F.max_pool2d(-zbuf_4d, kernel_size=3, stride=1, padding=1)
        z_min_3x3 = z_min_3x3.squeeze(1)  # (B, zbuf_size, zbuf_size)

        # Evaluate visibility & sample priority map at visible projections
        for p0 in range(0, n_kept, point_chunk_size):
            p1 = min(n_kept, p0 + point_chunk_size)
            pts_c = kept_pts_t[p0:p1]
            uz, vz, z = _project_points_batched(
                pts_c, R_t[v0:v1], C_t[v0:v1],
                fx_z[v0:v1], fy_z[v0:v1], cx_z[v0:v1], cy_z[v0:v1]
            )
            ue = uz * (float(eval_size) / float(zbuf_size))
            ve = vz * (float(eval_size) / float(zbuf_size))
            in_fr = (
                (z > 1e-4)
                & (uz >= 0.0) & (uz < zbuf_size) & (vz >= 0.0) & (vz < zbuf_size)
                & (ue >= 0.0) & (ue < eval_size) & (ve >= 0.0) & (ve < eval_size)
            )
            ix_z = torch.floor(uz).long().clamp(0, zbuf_size - 1)
            iy_z = torch.floor(vz).long().clamp(0, zbuf_size - 1)
            b_local = torch.arange(B, device=dev).unsqueeze(1).expand_as(ix_z)
            z_ref = z_min_3x3[b_local, iy_z, ix_z]
            vis = in_fr & (z <= z_ref * (1.0 + z_tol_rel) + scene_eps)

            ix_e = torch.floor(ue).long().clamp(0, eval_size - 1)
            iy_e = torch.floor(ve).long().clamp(0, eval_size - 1)
            b_global = torch.arange(v0, v1, device=dev).unsqueeze(1).expand_as(ix_e)
            pval = pri_t[b_global, iy_e, ix_e]

            is_high = vis & (pval >= 220)
            is_mid = vis & (pval >= 140) & (pval < 220)

            vis_cnt[p0:p1] += vis.sum(dim=0, dtype=torch.int32)
            high_votes[p0:p1] += is_high.sum(dim=0, dtype=torch.int32)
            mid_votes[p0:p1] += is_mid.sum(dim=0, dtype=torch.int32)

    vis_denom = vis_cnt.clamp(min=1).float()
    high_frac = high_votes.float() / vis_denom
    mid_plus_high_votes = high_votes + mid_votes
    mid_plus_high_frac = mid_plus_high_votes.float() / vis_denom

    tier2 = (high_votes >= 3) & (high_frac >= 0.25)
    tier1 = (~tier2) & (mid_plus_high_votes >= 3) & (mid_plus_high_frac >= 0.30)
    tier_t = torch.zeros(n_kept, dtype=torch.uint8, device=dev)
    tier_t[tier1] = 1
    tier_t[tier2] = 2

    priority_tier = tier_t.cpu().numpy()
    vis_count_np = vis_cnt.cpu().numpy()
    high_vote_frac_np = high_frac.cpu().numpy().astype(np.float32)

    peak_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)) if dev.type == "cuda" else 0.0
    hull_stats = {
        "raw_points": n_pts,
        "kept_points": n_kept,
        "rejected_points": n_pts - n_kept,
        "rejection_frac": float((n_pts - n_kept) / max(1, n_pts)),
        "tier_counts": {
            "0": int((priority_tier == 0).sum()),
            "1": int((priority_tier == 1).sum()),
            "2": int((priority_tier == 2).sum()),
        },
        "mean_vis_count": float(vis_count_np.mean()) if n_kept > 0 else 0.0,
        "peak_vram_mb": round(peak_mb, 2),
    }
    return keep_mask, priority_tier, vis_count_np, high_vote_frac_np, hull_stats


# ---------------------------------------------------------------------------
# Adaptive 3-Tier & Matched Uniform Voxel Downsampling
# ---------------------------------------------------------------------------

def _voxel_keys_and_starts(pts: np.ndarray, origin: np.ndarray, pitch: float):
    """Quantize pts into voxel indices and compute sort order + group boundaries."""
    ijk = np.floor((pts - origin) / pitch).astype(np.int64)
    ijk -= ijk.min(axis=0, keepdims=True)
    max_c = int(ijk.max()) if len(ijk) > 0 else 0
    if max_c < (1 << 20):
        keys = (ijk[:, 0] << 40) | (ijk[:, 1] << 20) | ijk[:, 2]
        order = np.argsort(keys, kind="mergesort")
        sk = keys[order]
        is_new = np.empty(len(sk), dtype=bool)
        is_new[0] = True
        is_new[1:] = sk[1:] != sk[:-1]
        starts = np.flatnonzero(is_new)
        return order, starts
    # Fallback for extreme aspect ratios / tiny pitches
    view = np.ascontiguousarray(ijk).view(np.dtype((np.void, ijk.dtype.itemsize * 3))).ravel()
    order = np.argsort(view, kind="mergesort")
    sv = view[order]
    is_new = np.empty(len(sv), dtype=bool)
    is_new[0] = True
    is_new[1:] = sv[1:] != sv[:-1]
    starts = np.flatnonzero(is_new)
    return order, starts


def _voxelize_single_group(
    pts: np.ndarray,
    normals: np.ndarray,
    rgb: np.ndarray,
    origin: np.ndarray,
    pitch: float,
    vis_count: Optional[np.ndarray] = None,
    vote_frac: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Aggregate points within each voxel of size `pitch`."""
    if len(pts) == 0:
        return {
            "xyz": np.zeros((0, 3), dtype=np.float32),
            "normals": np.zeros((0, 3), dtype=np.float32),
            "rgb": np.zeros((0, 3), dtype=np.uint8),
            "vis_count": np.zeros((0,), dtype=np.int32),
            "vote_frac": np.zeros((0,), dtype=np.float32),
        }
    order, starts = _voxel_keys_and_starts(pts, origin, pitch)
    counts = np.diff(np.append(starts, len(order))).astype(np.float64)[:, None]

    xyz_c = (np.add.reduceat(pts[order].astype(np.float64), starts, axis=0) / counts).astype(np.float32)

    nrm_sum = np.add.reduceat(normals[order].astype(np.float64), starts, axis=0)
    nrm_norm = np.linalg.norm(nrm_sum, axis=1, keepdims=True)
    nrm_c = np.where(nrm_norm > 1e-8, nrm_sum / np.maximum(nrm_norm, 1e-8), 0.0).astype(np.float32)

    rgb_c = np.clip(
        np.round(np.add.reduceat(rgb[order].astype(np.float64), starts, axis=0) / counts),
        0,
        255,
    ).astype(np.uint8)

    if vis_count is not None:
        vis_c = np.maximum.reduceat(vis_count[order], starts).astype(np.int32)
    else:
        vis_c = np.zeros((len(xyz_c),), dtype=np.int32)
    if vote_frac is not None:
        vf_c = (np.add.reduceat(vote_frac[order].astype(np.float64), starts) / counts[:, 0]).astype(np.float32)
    else:
        vf_c = np.zeros((len(xyz_c),), dtype=np.float32)

    return {
        "xyz": xyz_c,
        "normals": nrm_c,
        "rgb": rgb_c,
        "vis_count": vis_c,
        "vote_frac": vf_c,
    }


def _deduplicate_against_anchors(
    mvs_xyz: np.ndarray,
    anchor_xyz: np.ndarray,
    radius: float,
    anchor_tree: Optional[cKDTree] = None,
) -> np.ndarray:
    """Return boolean mask keeping MVS points farther than `radius` from all anchors."""
    if len(mvs_xyz) == 0 or len(anchor_xyz) == 0 or radius <= 0.0:
        return np.ones(len(mvs_xyz), dtype=bool)
    tree = anchor_tree if anchor_tree is not None else cKDTree(anchor_xyz)
    dists, _ = tree.query(mvs_xyz, k=1, distance_upper_bound=radius)
    return ~np.isfinite(dists)


def _evaluate_adaptive_pitch(
    v_fine: float,
    xyz_tiers: Dict[int, np.ndarray],
    nrm_tiers: Dict[int, np.ndarray],
    rgb_tiers: Dict[int, np.ndarray],
    vis_tiers: Dict[int, Optional[np.ndarray]],
    vf_tiers: Dict[int, Optional[np.ndarray]],
    origin: np.ndarray,
    coarse_ratio: float,
    dca_xyz: np.ndarray,
    dca_tree: Optional[cKDTree],
    compute_attrs: bool = True,
) -> Dict:
    """Run one 3-tier voxelization pass at `v_fine` and deduplicate near lower/DCA tiers."""
    pitches = {2: v_fine, 1: 1.45 * v_fine, 0: coarse_ratio * v_fine}
    tier_out: Dict[int, Dict[str, np.ndarray]] = {}

    for t in (2, 1, 0):
        pts_t = xyz_tiers[t]
        if compute_attrs:
            tier_out[t] = _voxelize_single_group(
                pts_t, nrm_tiers[t], rgb_tiers[t], origin, pitches[t], vis_tiers[t], vf_tiers[t]
            )
        else:
            if len(pts_t) == 0:
                tier_out[t] = {"xyz": np.zeros((0, 3), dtype=np.float32)}
            else:
                order, starts = _voxel_keys_and_starts(pts_t, origin, pitches[t])
                counts = np.diff(np.append(starts, len(order))).astype(np.float64)[:, None]
                xyz_c = (np.add.reduceat(pts_t[order].astype(np.float64), starts, axis=0) / counts).astype(np.float32)
                tier_out[t] = {"xyz": xyz_c}

    # Keep highest tier per overlapping spatial neighborhood (suppress tier 1 near tier 2, tier 0 near tier 2/1)
    xyz_2 = tier_out[2]["xyz"]
    xyz_1 = tier_out[1]["xyz"]
    xyz_0 = tier_out[0]["xyz"]

    keep1 = _deduplicate_against_anchors(xyz_1, xyz_2, 0.5 * v_fine)
    hi_12 = np.vstack([xyz_2, xyz_1[keep1]]) if (len(xyz_2) + int(keep1.sum())) > 0 else np.zeros((0, 3), dtype=np.float32)
    keep0 = _deduplicate_against_anchors(xyz_0, hi_12, 0.5 * pitches[1])

    mvs_xyz_all = np.vstack([xyz_2, xyz_1[keep1], xyz_0[keep0]])
    keep_dca = _deduplicate_against_anchors(mvs_xyz_all, dca_xyz, 0.5 * v_fine, anchor_tree=dca_tree)

    n2 = len(xyz_2)
    n1 = int(keep1.sum())
    k_dca_2 = keep_dca[:n2]
    k_dca_1 = keep_dca[n2:n2 + n1]
    k_dca_0 = keep_dca[n2 + n1:]

    mvs_kept = int(keep_dca.sum())
    n_dca = int(len(dca_xyz))
    if not compute_attrs:
        return {"total": mvs_kept + n_dca, "mvs_kept": mvs_kept}

    sel = {
        2: k_dca_2,
        1: np.flatnonzero(keep1)[k_dca_1],
        0: np.flatnonzero(keep0)[k_dca_0],
    }
    xyz_parts, nrm_parts, rgb_parts, tier_parts, vis_parts, vf_parts = [], [], [], [], [], []
    for t in (2, 1, 0):
        idx = sel[t]
        d = tier_out[t]
        xyz_parts.append(d["xyz"][idx])
        nrm_parts.append(d["normals"][idx])
        rgb_parts.append(d["rgb"][idx])
        tier_parts.append(np.full((len(d["xyz"][idx]),), t, dtype=np.uint8))
        vis_parts.append(d["vis_count"][idx])
        vf_parts.append(d["vote_frac"][idx])

    mvs_total_before_dca = len(mvs_xyz_all)
    return {
        "total": mvs_kept + n_dca,
        "mvs_kept": mvs_kept,
        "mvs_dedup_removed": mvs_total_before_dca - mvs_kept,
        "mvs_xyz": np.vstack(xyz_parts),
        "mvs_normals": np.vstack(nrm_parts),
        "mvs_rgb": np.vstack(rgb_parts),
        "mvs_tier": np.concatenate(tier_parts),
        "mvs_vis": np.concatenate(vis_parts),
        "mvs_vf": np.concatenate(vf_parts),
    }


def adaptive_two_tier_voxel_downsample(
    xyz: np.ndarray,
    normals: np.ndarray,
    rgb: np.ndarray,
    priority_tier: np.ndarray,
    dca_xyz: np.ndarray,
    dca_normals: np.ndarray,
    dca_rgb: np.ndarray,
    target_points: int = 110000,
    coarse_ratio: float = 2.4,
    vis_count: Optional[np.ndarray] = None,
    high_vote_frac: Optional[np.ndarray] = None,
    dca_tier: Optional[np.ndarray] = None,
    dca_vis_count: Optional[np.ndarray] = None,
    dca_vote_frac: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray | float | int]:
    """Quantize MVS points into 3 adaptive voxel scales (tier 2/1/0) and merge 100% of DCA anchors."""
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    normals = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    rgb = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
    priority_tier = np.asarray(priority_tier, dtype=np.uint8).reshape(-1)

    dca_xyz = np.asarray(dca_xyz, dtype=np.float32).reshape(-1, 3)
    dca_normals = np.asarray(dca_normals, dtype=np.float32).reshape(-1, 3)
    dca_rgb = np.asarray(dca_rgb, dtype=np.uint8).reshape(-1, 3)

    n_dca = len(dca_xyz)
    n_raw = len(xyz) + n_dca
    eff_target = min(int(target_points), n_raw)

    dca_t = np.asarray(dca_tier, dtype=np.uint8) if dca_tier is not None else np.zeros((n_dca,), dtype=np.uint8)
    dca_v = np.asarray(dca_vis_count, dtype=np.int32) if dca_vis_count is not None else np.zeros((n_dca,), dtype=np.int32)
    dca_vf = np.asarray(dca_vote_frac, dtype=np.float32) if dca_vote_frac is not None else np.zeros((n_dca,), dtype=np.float32)

    all_pts = np.vstack([xyz, dca_xyz]) if (len(xyz) + n_dca) > 0 else np.zeros((0, 3), dtype=np.float32)
    origin = all_pts.min(axis=0) if len(all_pts) > 0 else np.zeros((3,), dtype=np.float32)
    diag = float(np.linalg.norm(all_pts.max(axis=0) - origin)) if len(all_pts) > 0 else 1.0
    diag = max(diag, 1e-4)

    # Trivial pass-through when total raw <= target_points
    if n_raw <= eff_target or len(xyz) == 0 or eff_target <= n_dca:
        v_fine = diag / 1000.0
        keep_dca = _deduplicate_against_anchors(xyz, dca_xyz, 0.5 * v_fine)
        out_xyz = np.vstack([xyz[keep_dca], dca_xyz])
        out_nrm = np.vstack([normals[keep_dca], dca_normals])
        out_rgb = np.vstack([rgb[keep_dca], dca_rgb])
        out_tier = np.concatenate([priority_tier[keep_dca], dca_t])
        out_src = np.concatenate([np.zeros(int(keep_dca.sum()), dtype=np.uint8), np.ones(n_dca, dtype=np.uint8)])
        vis_m = vis_count[keep_dca] if vis_count is not None else np.zeros(int(keep_dca.sum()), dtype=np.int32)
        vf_m = high_vote_frac[keep_dca] if high_vote_frac is not None else np.zeros(int(keep_dca.sum()), dtype=np.float32)
        return {
            "xyz": out_xyz,
            "normals": out_nrm,
            "rgb": out_rgb,
            "priority_tier": out_tier,
            "vis_count": np.concatenate([vis_m, dca_v]),
            "fastsam_vote_frac": np.concatenate([vf_m, dca_vf]),
            "source_flag": out_src,
            "v_fine": float(v_fine),
            "v_mid": float(1.45 * v_fine),
            "v_coarse": float(coarse_ratio * v_fine),
            "mvs_kept": int(keep_dca.sum()),
            "dca_kept": int(n_dca),
            "mvs_dedup_removed": int(len(xyz) - keep_dca.sum()),
        }

    xyz_tiers = {t: xyz[priority_tier == t] for t in (2, 1, 0)}
    nrm_tiers = {t: normals[priority_tier == t] for t in (2, 1, 0)}
    rgb_tiers = {t: rgb[priority_tier == t] for t in (2, 1, 0)}
    vis_tiers = {t: (vis_count[priority_tier == t] if vis_count is not None else None) for t in (2, 1, 0)}
    vf_tiers = {t: (high_vote_frac[priority_tier == t] if high_vote_frac is not None else None) for t in (2, 1, 0)}
    dca_tree = cKDTree(dca_xyz) if n_dca > 0 else None

    # Bracket [lo, hi] where larger v_fine -> fewer points
    lo = diag * 1e-5
    hi = diag * 0.25
    while _evaluate_adaptive_pitch(
        lo, xyz_tiers, nrm_tiers, rgb_tiers, vis_tiers, vf_tiers, origin, coarse_ratio, dca_xyz, dca_tree, compute_attrs=False
    )["total"] < eff_target and lo > diag * 1e-8:
        hi = lo
        lo *= 0.25
    while _evaluate_adaptive_pitch(
        hi, xyz_tiers, nrm_tiers, rgb_tiers, vis_tiers, vf_tiers, origin, coarse_ratio, dca_xyz, dca_tree, compute_attrs=False
    )["total"] > eff_target and hi < diag * 2.0:
        lo = hi
        hi *= 2.0

    best_v = 0.5 * (lo + hi)
    best_diff = abs(n_raw - eff_target)
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        cnt = _evaluate_adaptive_pitch(
            mid, xyz_tiers, nrm_tiers, rgb_tiers, vis_tiers, vf_tiers, origin, coarse_ratio, dca_xyz, dca_tree, compute_attrs=False
        )["total"]
        diff = abs(cnt - eff_target)
        if diff < best_diff:
            best_diff = diff
            best_v = mid
        if diff <= max(1, int(0.005 * eff_target)):
            best_v = mid
            break
        if cnt > eff_target:
            lo = mid
        else:
            hi = mid

    res = _evaluate_adaptive_pitch(
        best_v, xyz_tiers, nrm_tiers, rgb_tiers, vis_tiers, vf_tiers, origin, coarse_ratio, dca_xyz, dca_tree, compute_attrs=True
    )
    out_xyz = np.vstack([res["mvs_xyz"], dca_xyz])
    out_nrm = np.vstack([res["mvs_normals"], dca_normals])
    out_rgb = np.vstack([res["mvs_rgb"], dca_rgb])
    out_tier = np.concatenate([res["mvs_tier"], dca_t])
    out_vis = np.concatenate([res["mvs_vis"], dca_v])
    out_vf = np.concatenate([res["mvs_vf"], dca_vf])
    out_src = np.concatenate([np.zeros(res["mvs_kept"], dtype=np.uint8), np.ones(n_dca, dtype=np.uint8)])

    return {
        "xyz": out_xyz,
        "normals": out_nrm,
        "rgb": out_rgb,
        "priority_tier": out_tier,
        "vis_count": out_vis,
        "fastsam_vote_frac": out_vf,
        "source_flag": out_src,
        "v_fine": float(best_v),
        "v_mid": float(1.45 * best_v),
        "v_coarse": float(coarse_ratio * best_v),
        "mvs_kept": int(res["mvs_kept"]),
        "dca_kept": int(n_dca),
        "mvs_dedup_removed": int(res["mvs_dedup_removed"]),
    }


def uniform_voxel_downsample_matched(
    xyz: np.ndarray,
    normals: np.ndarray,
    rgb: np.ndarray,
    dca_xyz: np.ndarray,
    dca_normals: np.ndarray,
    dca_rgb: np.ndarray,
    target_points: int,
) -> Dict[str, np.ndarray | float | int]:
    """Binary-search a single uniform voxel pitch matching `target_points` while preserving DCA anchors."""
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    normals = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    rgb = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
    dca_xyz = np.asarray(dca_xyz, dtype=np.float32).reshape(-1, 3)
    dca_normals = np.asarray(dca_normals, dtype=np.float32).reshape(-1, 3)
    dca_rgb = np.asarray(dca_rgb, dtype=np.uint8).reshape(-1, 3)

    n_dca = len(dca_xyz)
    n_raw = len(xyz) + n_dca
    eff_target = min(int(target_points), n_raw)

    all_pts = np.vstack([xyz, dca_xyz]) if n_raw > 0 else np.zeros((0, 3), dtype=np.float32)
    origin = all_pts.min(axis=0) if len(all_pts) > 0 else np.zeros((3,), dtype=np.float32)
    diag = float(np.linalg.norm(all_pts.max(axis=0) - origin)) if len(all_pts) > 0 else 1.0
    diag = max(diag, 1e-4)

    if n_raw <= eff_target or len(xyz) == 0 or eff_target <= n_dca:
        v_unif = diag / 1000.0
        keep_dca = _deduplicate_against_anchors(xyz, dca_xyz, 0.5 * v_unif)
        return {
            "xyz": np.vstack([xyz[keep_dca], dca_xyz]),
            "normals": np.vstack([normals[keep_dca], dca_normals]),
            "rgb": np.vstack([rgb[keep_dca], dca_rgb]),
            "source_flag": np.concatenate([np.zeros(int(keep_dca.sum()), dtype=np.uint8), np.ones(n_dca, dtype=np.uint8)]),
            "v_unif": float(v_unif),
            "mvs_kept": int(keep_dca.sum()),
            "dca_kept": int(n_dca),
            "mvs_dedup_removed": int(len(xyz) - keep_dca.sum()),
        }

    dca_tree = cKDTree(dca_xyz) if n_dca > 0 else None

    def _count_for_pitch(pitch: float) -> int:
        order, starts = _voxel_keys_and_starts(xyz, origin, pitch)
        counts = np.diff(np.append(starts, len(order))).astype(np.float64)[:, None]
        vox_xyz = (np.add.reduceat(xyz[order].astype(np.float64), starts, axis=0) / counts).astype(np.float32)
        keep_d = _deduplicate_against_anchors(vox_xyz, dca_xyz, 0.5 * pitch, anchor_tree=dca_tree)
        return int(keep_d.sum()) + n_dca

    lo = diag * 1e-5
    hi = diag * 0.25
    while _count_for_pitch(lo) < eff_target and lo > diag * 1e-8:
        hi = lo
        lo *= 0.25
    while _count_for_pitch(hi) > eff_target and hi < diag * 2.0:
        lo = hi
        hi *= 2.0

    best_v = 0.5 * (lo + hi)
    best_diff = abs(n_raw - eff_target)
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        cnt = _count_for_pitch(mid)
        diff = abs(cnt - eff_target)
        if diff < best_diff:
            best_diff = diff
            best_v = mid
        if diff <= max(1, int(0.004 * eff_target)):
            best_v = mid
            break
        if cnt > eff_target:
            lo = mid
        else:
            hi = mid

    vox = _voxelize_single_group(xyz, normals, rgb, origin, best_v)
    keep_d = _deduplicate_against_anchors(vox["xyz"], dca_xyz, 0.5 * best_v, anchor_tree=dca_tree)
    mvs_kept = int(keep_d.sum())
    return {
        "xyz": np.vstack([vox["xyz"][keep_d], dca_xyz]),
        "normals": np.vstack([vox["normals"][keep_d], dca_normals]),
        "rgb": np.vstack([vox["rgb"][keep_d], dca_rgb]),
        "source_flag": np.concatenate([np.zeros(mvs_kept, dtype=np.uint8), np.ones(n_dca, dtype=np.uint8)]),
        "v_unif": float(best_v),
        "mvs_kept": mvs_kept,
        "dca_kept": int(n_dca),
        "mvs_dedup_removed": int(len(vox["xyz"]) - mvs_kept),
    }


# ---------------------------------------------------------------------------
# Normal Estimation, Orientation & 1536px Median RGB Backfill
# ---------------------------------------------------------------------------

def estimate_and_orient_normals(
    xyz: np.ndarray,
    normals: np.ndarray,
    R: np.ndarray,
    C: np.ndarray,
    K: np.ndarray,
    k_neighbors: int = 16,
) -> np.ndarray:
    """Fill missing/zero normals via local PCA (cKDTree) and orient toward viewing cameras."""
    pts = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    n_pts = len(pts)
    if n_pts == 0:
        return np.zeros((0, 3), dtype=np.float32)

    if normals is None or len(normals) != n_pts:
        nrm = np.zeros((n_pts, 3), dtype=np.float32)
    else:
        nrm = np.asarray(normals, dtype=np.float32).copy().reshape(-1, 3)

    norms = np.linalg.norm(nrm, axis=1)
    need_est = norms < 1e-6

    if need_est.any():
        k_use = min(k_neighbors, n_pts)
        tree = cKDTree(pts)
        zero_idx = np.flatnonzero(need_est)
        # Batch kNN queries to keep memory bounded
        for i0 in range(0, len(zero_idx), 50000):
            i1 = min(len(zero_idx), i0 + 50000)
            q_idx = zero_idx[i0:i1]
            _, nn_idx = tree.query(pts[q_idx], k=k_use)
            if k_use < 3:
                nrm[q_idx] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                continue
            nbrs = pts[nn_idx]  # (M, k, 3)
            centered = nbrs - nbrs.mean(axis=1, keepdims=True)
            cov = np.einsum("mki,mkj->mij", centered, centered)
            _, eigvecs = np.linalg.eigh(cov)
            nrm[q_idx] = eigvecs[:, :, 0].astype(np.float32)

    # Normalize all vectors
    norms = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(norms > 1e-8, nrm / np.maximum(norms, 1e-8), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))

    # Orient normals toward front-facing cameras (falling back to nearest camera)
    R_arr = np.asarray(R, dtype=np.float32)
    C_arr = np.asarray(C, dtype=np.float32)
    if len(C_arr) > 0:
        fwd = R_arr[:, 2, :]  # (V, 3) camera +Z axis in world space
        for i0 in range(0, n_pts, 50000):
            i1 = min(n_pts, i0 + 50000)
            p_blk = pts[i0:i1]  # (M, 3)
            # Vector from point to camera: (M, V, 3)
            to_cam = C_arr[None, :, :] - p_blk[:, None, :]
            # In front of camera: dot(p - C, fwd) > 0  <=>  dot(to_cam, -fwd) > 0
            depth = np.einsum("mvk,vk->mv", -to_cam, fwd)
            in_front = depth > 1e-4
            dist2 = np.sum(to_cam * to_cam, axis=2)
            dist2_front = np.where(in_front, dist2, 1e18)
            best_v = np.argmin(dist2_front, axis=1)
            has_front = in_front.any(axis=1)
            nearest_any = np.argmin(dist2, axis=1)
            chosen_v = np.where(has_front, best_v, nearest_any)

            ref_dir = C_arr[chosen_v] - p_blk
            dots = np.sum(nrm[i0:i1] * ref_dir, axis=1)
            flip = dots < 0.0
            nrm[i0:i1][flip] *= -1.0

    return nrm.astype(np.float32)


@torch.no_grad()
def backfill_median_rgb_1536(
    xyz: np.ndarray,
    R: np.ndarray,
    C: np.ndarray,
    K: np.ndarray,
    names: List[str],
    src_img_dir: Path | str,
    zbuf_size: int = 384,
    z_tol_rel: float = 0.015,
    alpha_thresh: int = 16,
    fallback_rgb: Optional[np.ndarray] = None,
    device: Optional[str | torch.device] = None,
) -> np.ndarray:
    """Stream full-res RGBA images and compute per-point median RGB across visible foreground views."""
    pts = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    n_pts = len(pts)
    if n_pts == 0:
        return np.zeros((0, 3), dtype=np.uint8)

    n_views = len(names)
    if fallback_rgb is not None and len(fallback_rgb) == n_pts:
        out_rgb = np.asarray(fallback_rgb, dtype=np.uint8).copy().reshape(-1, 3)
    else:
        out_rgb = np.full((n_pts, 3), 128, dtype=np.uint8)

    if n_views == 0:
        return out_rgb

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pts_t = torch.from_numpy(pts).to(dev)
    bbox_min = pts.min(axis=0)
    bbox_max = pts.max(axis=0)
    scene_eps = 1e-4 * max(float(np.linalg.norm(bbox_max - bbox_min)), 1.0)

    R_t = torch.from_numpy(np.asarray(R, dtype=np.float32)).to(dev)
    C_t = torch.from_numpy(np.asarray(C, dtype=np.float32)).to(dev)
    K_np = np.asarray(K, dtype=np.float32)

    rgb_samples = np.zeros((n_pts, n_views, 3), dtype=np.uint8)
    valid_mask = np.zeros((n_pts, n_views), dtype=bool)
    src_dir = Path(src_img_dir)

    for v_idx, name in enumerate(names):
        img_path = src_dir / name
        bgra = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if bgra is None:
            raise FileNotFoundError(f"Could not read source image for RGB backfill: {img_path}")
        H_src, W_src = bgra.shape[:2]
        if bgra.ndim == 2:
            rgb_img = np.stack([bgra, bgra, bgra], axis=2)
            alpha_img = np.full((H_src, W_src), 255, dtype=np.uint8)
        elif bgra.shape[2] >= 4:
            rgb_img = bgra[:, :, [2, 1, 0]]
            alpha_img = bgra[:, :, 3]
        else:
            rgb_img = bgra[:, :, [2, 1, 0]]
            alpha_img = np.full((H_src, W_src), 255, dtype=np.uint8)

        sx_z = float(zbuf_size) / float(W_src)
        sy_z = float(zbuf_size) / float(H_src)
        fx_z = torch.tensor([K_np[v_idx, 0, 0] * sx_z], dtype=torch.float32, device=dev)
        fy_z = torch.tensor([K_np[v_idx, 1, 1] * sy_z], dtype=torch.float32, device=dev)
        cx_z = torch.tensor([K_np[v_idx, 0, 2] * sx_z], dtype=torch.float32, device=dev)
        cy_z = torch.tensor([K_np[v_idx, 1, 2] * sy_z], dtype=torch.float32, device=dev)

        uz, vz, z = _project_points_batched(
            pts_t, R_t[v_idx:v_idx + 1], C_t[v_idx:v_idx + 1], fx_z, fy_z, cx_z, cy_z
        )
        uz, vz, z = uz[0], vz[0], z[0]
        u_full = uz * (float(W_src) / float(zbuf_size))
        v_full = vz * (float(H_src) / float(zbuf_size))

        in_fr = (
            (z > 1e-4)
            & (uz >= 0.0) & (uz < zbuf_size) & (vz >= 0.0) & (vz < zbuf_size)
            & (u_full >= 0.0) & (u_full < W_src) & (v_full >= 0.0) & (v_full < H_src)
        )
        if not in_fr.any():
            continue

        zbuf_flat = torch.full((zbuf_size * zbuf_size,), 1e9, dtype=torch.float32, device=dev)
        ix_z = torch.floor(uz).long().clamp(0, zbuf_size - 1)
        iy_z = torch.floor(vz).long().clamp(0, zbuf_size - 1)
        lin = iy_z[in_fr] * zbuf_size + ix_z[in_fr]
        zbuf_flat.scatter_reduce_(0, lin, z[in_fr], reduce="amin", include_self=True)
        z_min_3x3 = -F.max_pool2d(-zbuf_flat.view(1, 1, zbuf_size, zbuf_size), 3, 1, 1)
        z_min_3x3 = z_min_3x3.view(zbuf_size, zbuf_size)

        z_ref = z_min_3x3[iy_z, ix_z]
        vis = (in_fr & (z <= z_ref * (1.0 + z_tol_rel) + scene_eps)).cpu().numpy()

        ix_f = np.clip(np.floor(u_full.cpu().numpy()).astype(np.int64), 0, W_src - 1)
        iy_f = np.clip(np.floor(v_full.cpu().numpy()).astype(np.int64), 0, H_src - 1)
        fg_ok = vis & (alpha_img[iy_f, ix_f] > alpha_thresh)
        if fg_ok.any():
            valid_mask[fg_ok, v_idx] = True
            rgb_samples[fg_ok, v_idx] = rgb_img[iy_f[fg_ok], ix_f[fg_ok]]

    counts = valid_mask.sum(axis=1)
    for k in range(1, n_views + 1):
        idx = np.flatnonzero(counts == k)
        if len(idx) == 0:
            continue
        vals = rgb_samples[idx][valid_mask[idx]].reshape(len(idx), k, 3)
        if k == 1:
            out_rgb[idx] = vals[:, 0, :]
        else:
            s = np.sort(vals, axis=1)
            if k % 2 == 1:
                out_rgb[idx] = s[:, k // 2, :]
            else:
                hi = s[:, k // 2, :].astype(np.uint16)
                lo = s[:, k // 2 - 1, :].astype(np.uint16)
                out_rgb[idx] = ((lo + hi) // 2).astype(np.uint8)

    return out_rgb


# ---------------------------------------------------------------------------
# Self-Test Suite (CPU, lightweight, synthetic multi-view geometry)
# ---------------------------------------------------------------------------

def _look_at_w2c(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 1.0, 0.0])) -> np.ndarray:
    """Build world-to-camera rotation matrix R where +Z_cam points from eye toward target."""
    z_cam = target - eye
    z_cam = z_cam / np.linalg.norm(z_cam)
    x_cam = np.cross(up, z_cam)
    if np.linalg.norm(x_cam) < 1e-6:
        x_cam = np.cross(np.array([0.0, 0.0, 1.0]), z_cam)
    x_cam = x_cam / np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    return np.stack([x_cam, y_cam, z_cam], axis=0).astype(np.float32)


def _fibonacci_sphere_points(n: int, radius: float) -> np.ndarray:
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    x = radius * np.sin(phi) * np.cos(theta)
    y = radius * np.cos(phi)
    z = radius * np.sin(phi) * np.sin(theta)
    return np.stack([x, y, z], axis=1).astype(np.float32)


def _cube_surface_points(center: np.ndarray, half_size: float, per_axis: int) -> np.ndarray:
    lin = np.linspace(-half_size, half_size, per_axis, dtype=np.float32)
    u, v = np.meshgrid(lin, lin)
    u, v = u.ravel(), v.ravel()
    o = np.full_like(u, half_size)
    faces = [
        np.stack([o, u, v], axis=1), np.stack([-o, u, v], axis=1),
        np.stack([u, o, v], axis=1), np.stack([u, -o, v], axis=1),
        np.stack([u, v, o], axis=1), np.stack([u, v, -o], axis=1),
    ]
    return np.vstack(faces) + center[None, :]


def _render_synthetic_rgba_and_priority(
    eye: np.ndarray,
    R: np.ndarray,
    K: np.ndarray,
    H: int,
    W: int,
    sphere_r: float,
    cubes: List[Tuple[np.ndarray, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Analytical ray-sphere & ray-AABB renderer for exact occlusion + alpha + priority ground truth."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    dirs_cam = np.stack([(xx + 0.5 - cx) / fx, (yy + 0.5 - cy) / fy, np.ones_like(xx)], axis=-1)
    dirs_world = dirs_cam @ R  # (H, W, 3) since R^T maps cam->world
    dirs_world /= np.linalg.norm(dirs_world, axis=-1, keepdims=True)

    t_best = np.full((H, W), 1e9, dtype=np.float32)
    hit_id = np.zeros((H, W), dtype=np.int32)  # 0=bg, 1=sphere, 2=cube

    # Ray-sphere centered at origin
    b = 2.0 * np.sum(dirs_world * eye[None, None, :], axis=-1)
    c = float(np.dot(eye, eye) - sphere_r * sphere_r)
    disc = b * b - 4.0 * c
    hit_s = disc > 0.0
    t_s = np.where(hit_s, 0.5 * (-b - np.sqrt(np.maximum(disc, 0.0))), 1e9)
    valid_s = hit_s & (t_s > 0.0) & (t_s < t_best)
    t_best = np.where(valid_s, t_s, t_best)
    hit_id = np.where(valid_s, 1, hit_id)

    # Ray-AABB for small cubes
    inv_d = 1.0 / np.where(np.abs(dirs_world) > 1e-8, dirs_world, 1e-8)
    for c_center, c_half in cubes:
        bmin = c_center - c_half
        bmax = c_center + c_half
        t0 = (bmin[None, None, :] - eye[None, None, :]) * inv_d
        t1 = (bmax[None, None, :] - eye[None, None, :]) * inv_d
        tmin = np.max(np.minimum(t0, t1), axis=-1)
        tmax = np.min(np.maximum(t0, t1), axis=-1)
        hit_c = (tmax >= np.maximum(tmin, 0.0)) & (tmin < t_best)
        t_best = np.where(hit_c, tmin, t_best)
        hit_id = np.where(hit_c, 2, hit_id)

    bgra = np.zeros((H, W, 4), dtype=np.uint8)
    bgra[hit_id == 1] = [40, 40, 220, 255]   # BGR: red sphere
    bgra[hit_id == 2] = [230, 80, 40, 255]   # BGR: blue cube
    pmap = np.zeros((H, W), dtype=np.uint8)
    pmap[hit_id == 1] = 100
    pmap[hit_id == 2] = 255
    return bgra, pmap


def run_self_test() -> None:
    print("=== Stage 3a Module Self-Test (CPU Lightweight) ===")
    rng = np.random.default_rng(42)

    # 1. Filename mapping test
    pdir = Path("/tmp/priority_maps")
    assert map_image_name_to_priority_png("view_007_tierA_mid_full_el+28_az210.png", pdir) == pdir / "view_007.png"
    assert map_image_name_to_priority_png("view_042.png", pdir) == pdir / "view_042.png"
    try:
        map_image_name_to_priority_png("bad_name.png", pdir)
        raise AssertionError("Expected ValueError on bad image name")
    except ValueError:
        pass
    print("[PASS] 1. map_image_name_to_priority_png")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 2. PLY binary & ASCII round-trip test
        test_xyz = rng.normal(size=(64, 3)).astype(np.float32)
        test_nrm = rng.normal(size=(64, 3)).astype(np.float32)
        test_nrm /= np.linalg.norm(test_nrm, axis=1, keepdims=True)
        test_rgb = rng.integers(0, 256, size=(64, 3), dtype=np.uint8)
        for is_bin in (True, False):
            ply_p = tmp / f"test_{'bin' if is_bin else 'asc'}.ply"
            write_ply_xyz_normal_rgb(ply_p, test_xyz, test_nrm, test_rgb, binary=is_bin)
            rx, rn, rc = read_colmap_ply_xyz_normal_rgb(ply_p)
            assert np.allclose(rx, test_xyz, atol=1e-5)
            assert np.allclose(rn, test_nrm, atol=1e-5)
            assert np.array_equal(rc, test_rgb)
        print("[PASS] 2. read_colmap_ply_xyz_normal_rgb & write_ply_xyz_normal_rgb (binary + ASCII)")

        # 3. Synthetic multi-view sphere + small cubes + floaters + occlusion
        H = W = 256
        f = 290.0
        K_single = np.array([[f, 0.0, W * 0.5], [0.0, f, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
        sphere_r = 0.58
        cubes = [
            (np.array([0.96, 0.0, 0.0], dtype=np.float32), 0.14),
            (np.array([-0.96, 0.12, 0.0], dtype=np.float32), 0.14),
        ]

        img_dir = tmp / "images"
        pri_dir = tmp / "priority_maps"
        img_dir.mkdir(parents=True, exist_ok=True)
        pri_dir.mkdir(parents=True, exist_ok=True)

        # 24 orbital cameras
        cam_eyes, R_list, C_list, K_list, names = [], [], [], [], []
        for i in range(24):
            az = 2.0 * np.pi * i / 24.0
            el = 0.25 if (i % 2 == 0) else -0.18
            dist = 2.8
            eye = np.array([dist * np.cos(el) * np.cos(az), dist * np.sin(el), dist * np.cos(el) * np.sin(az)], dtype=np.float32)
            R_v = _look_at_w2c(eye, np.zeros(3, dtype=np.float32))
            name = f"view_{i:03d}_test.png"
            bgra, pmap = _render_synthetic_rgba_and_priority(eye, R_v, K_single, H, W, sphere_r, cubes)
            cv2.imwrite(str(img_dir / name), bgra)
            cv2.imwrite(str(pri_dir / f"view_{i:03d}.png"), pmap)
            cam_eyes.append(eye)
            R_list.append(R_v)
            C_list.append(eye)
            K_list.append(K_single)
            names.append(name)

        R_arr = np.stack(R_list, axis=0)
        C_arr = np.stack(C_list, axis=0)
        K_arr = np.stack(K_list, axis=0)

        sphere_pts = _fibonacci_sphere_points(12000, sphere_r)
        cube_pts = np.vstack([_cube_surface_points(c, h, 24) for c, h in cubes])
        # Background floaters far outside visual hull
        floater_pts = _fibonacci_sphere_points(300, 1.55)
        raw_xyz = np.vstack([sphere_pts, cube_pts, floater_pts])
        raw_nrm = np.zeros_like(raw_xyz)
        raw_rgb = np.full((len(raw_xyz), 3), 128, dtype=np.uint8)

        # Also test occlusion blocking explicitly: points INSIDE the sphere along X-axis (hidden behind sphere+cubes)
        # Wait: points strictly on the outer surface of the sphere behind cubes wrt one side shouldn't get cube votes.
        keep_mask, p_tier, vis_cnt, high_vf, hull_stats = gpu_alpha_visual_hull_and_fastsam_vote(
            raw_xyz, R_arr, C_arr, K_arr, names, img_dir, pri_dir,
            res_hw=(H, W), eval_size=256, zbuf_size=192,
            alpha_thresh=16, dilate_px=2, min_fg_frac=0.92, min_in_frame=2,
            z_tol_rel=0.015, device="cpu", view_batch_size=8,
        )

        n_s = len(sphere_pts)
        n_c = len(cube_pts)
        floater_kept = int(keep_mask[n_s + n_c:].sum())
        sphere_kept = int(keep_mask[:n_s].sum())
        cube_kept = int(keep_mask[n_s:n_s + n_c].sum())
        assert floater_kept == 0, f"Expected 0 floaters kept, got {floater_kept}"
        assert sphere_kept > 0.95 * n_s, f"Expected >95% sphere kept, got {sphere_kept}/{n_s}"
        assert cube_kept > 0.90 * n_c, f"Expected >90% cube kept, got {cube_kept}/{n_c}"

        kept_is_sphere = keep_mask[:n_s]
        kept_is_cube = keep_mask[n_s:n_s + n_c]
        sphere_tier = p_tier[:sphere_kept]
        cube_tier = p_tier[sphere_kept:sphere_kept + cube_kept]
        # Verify occlusion blocked false high-priority votes on sphere points behind cubes
        sphere_tier2_frac = float((sphere_tier == 2).mean())
        cube_tier2_frac = float((cube_tier == 2).mean())
        cube_vis = vis_cnt[sphere_kept:sphere_kept + cube_kept]
        cube_vis3_tier2_frac = float((cube_tier[cube_vis >= 3] == 2).mean())
        assert sphere_tier2_frac < 0.05, f"Occlusion failed: {sphere_tier2_frac:.3f} of sphere misclassified as tier 2"
        assert cube_tier2_frac > 0.70, f"Expected >70% cube points as tier 2, got {cube_tier2_frac:.3f}"
        assert cube_vis3_tier2_frac > 0.90, f"Expected >90% visible cube points as tier 2, got {cube_vis3_tier2_frac:.3f}"

        # Explicit interior occlusion probe: points deep inside sphere directly behind cubes cannot see cube pixels
        inner_probe = np.array([[0.35, 0.0, 0.0], [-0.35, 0.10, 0.0]], dtype=np.float32)
        km_p, pt_p, vc_p, _, _ = gpu_alpha_visual_hull_and_fastsam_vote(
            np.vstack([sphere_pts, cube_pts, inner_probe]),
            R_arr, C_arr, K_arr, names, img_dir, pri_dir,
            res_hw=(H, W), eval_size=256, zbuf_size=192,
            device="cpu", view_batch_size=8,
        )
        assert vc_p[-2:].max() == 0, f"Interior occluded probe should have vis_count=0, got {vc_p[-2:]}"
        print(f"[PASS] 3. Alpha Visual Hull & Occlusion-Aware FastSAM Voting "
              f"(floaters={floater_kept}/{len(floater_pts)}, cube_tier2={cube_tier2_frac:.1%}, sphere_tier2={sphere_tier2_frac:.1%})")

        # 4. Adaptive 2-tier voxel downsample + density ratio >= 3.0x
        mvs_xyz = raw_xyz[keep_mask]
        mvs_nrm = raw_nrm[keep_mask]
        mvs_rgb = raw_rgb[keep_mask]
        dca_xyz = _fibonacci_sphere_points(50, sphere_r)
        dca_nrm = np.zeros_like(dca_xyz)
        dca_rgb = np.full((len(dca_xyz), 3), 200, dtype=np.uint8)

        target = 2500
        ad_res = adaptive_two_tier_voxel_downsample(
            mvs_xyz, mvs_nrm, mvs_rgb, p_tier,
            dca_xyz, dca_nrm, dca_rgb,
            target_points=target, coarse_ratio=2.4,
            vis_count=vis_cnt, high_vote_frac=high_vf,
        )
        n_out = len(ad_res["xyz"])
        assert abs(n_out - target) <= 0.05 * target, f"Adaptive count {n_out} outside ±5% of {target}"
        assert int(ad_res["source_flag"].sum()) == len(dca_xyz), "DCA anchors were not 100% preserved"

        # Verify >= 3.0x surface density ratio on tier == 2 vs tier == 0
        mvs_only = ad_res["source_flag"] == 0
        t2_pts = ad_res["xyz"][mvs_only & (ad_res["priority_tier"] == 2)]
        t0_pts = ad_res["xyz"][mvs_only & (ad_res["priority_tier"] == 0)]
        d2, _ = cKDTree(t2_pts).query(t2_pts, k=2)
        d0, _ = cKDTree(t0_pts).query(t0_pts, k=2)
        nn2 = float(np.median(d2[:, 1]))
        nn0 = float(np.median(d0[:, 1]))
        density_ratio = (nn0 / nn2) ** 2
        assert density_ratio >= 3.0, f"Expected >= 3.0x surface density ratio on tier 2 vs 0, got {density_ratio:.2f}x"
        print(f"[PASS] 4. Adaptive Voxel Downsample (N_out={n_out}, target={target}, density_ratio={density_ratio:.2f}x >= 3.0x)")

        # 5. Matched uniform baseline
        unif_res = uniform_voxel_downsample_matched(
            mvs_xyz, mvs_nrm, mvs_rgb, dca_xyz, dca_nrm, dca_rgb, target_points=n_out
        )
        n_unif = len(unif_res["xyz"])
        assert abs(n_unif - n_out) <= 0.03 * n_out, f"Uniform count {n_unif} outside ±3% of {n_out}"
        assert int(unif_res["source_flag"].sum()) == len(dca_xyz)
        print(f"[PASS] 5. Uniform Matched Baseline (N_unif={n_unif} vs N_ad={n_out}, diff={abs(n_unif-n_out)/n_out:.2%})")

        # 6. Normal estimation & camera orientation
        nrm_est = estimate_and_orient_normals(ad_res["xyz"], ad_res["normals"], R_arr, C_arr, K_arr)
        nrm_len = np.linalg.norm(nrm_est, axis=1)
        assert np.allclose(nrm_len, 1.0, atol=1e-4)
        # Check sphere points (tier 0) orient outward
        outward_frac = float((np.sum(nrm_est[mvs_only & (ad_res["priority_tier"] == 0)] * t0_pts, axis=1) > 0).mean())
        assert outward_frac > 0.97, f"Expected >97% outward normals on sphere, got {outward_frac:.3f}"
        print(f"[PASS] 6. estimate_and_orient_normals (outward={outward_frac:.1%})")

        # 7. RGB median backfill
        rgb_bf = backfill_median_rgb_1536(
            ad_res["xyz"], R_arr, C_arr, K_arr, names, img_dir,
            zbuf_size=192, z_tol_rel=0.015, device="cpu"
        )
        t0_rgb = rgb_bf[mvs_only & (ad_res["priority_tier"] == 0)]
        t2_rgb = rgb_bf[mvs_only & (ad_res["priority_tier"] == 2)]
        assert t0_rgb[:, 0].mean() > 190 and t0_rgb[:, 2].mean() < 70, f"Sphere RGB mismatch: {t0_rgb.mean(axis=0)}"
        assert t2_rgb[:, 2].mean() > 200 and t2_rgb[:, 0].mean() < 70, f"Cube RGB mismatch: {t2_rgb.mean(axis=0)}"
        print(f"[PASS] 7. backfill_median_rgb_1536 (sphere_mean={t0_rgb.mean(axis=0).round(1)}, cube_mean={t2_rgb.mean(axis=0).round(1)})")

    print("=== ALL STAGE 3A SELF-TESTS PASSED ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3a MVS & Adaptive FastSAM Init PC Module")
    parser.add_argument("--self-test", action="store_true", help="Run lightweight CPU self-tests")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
