#!/usr/bin/env python3
"""
Stage M4: Part-Aware `xatlas` 4K UV Unwrapping + True-Mesh GPU Z-Buffer Top-4 Close-Up Texture Bake
+ PyTorch CUDA Differentiable 4K Texture Refinement (`L1 + Sobel Edge Loss`)
+ Part-Isolated Crevice Inpainting + 8-px Dilation + Strict Sloyd / glTF 2.0 `.GLB` Export:
  - `planB_paper3_unified.glb` (single mesh primitive, `COLOR_0 = False`, strict Sloyd validated)
  - `planB_paper3_multipart_yolo4.glb` (4 named nodes: `person`, `potted_plant`, `bench_1`, `bench_2`)
  - `planB_paper3_multipart_fastsam7.glb` (7 named nodes: `part_1`..`part_7`)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import struct
import sys
import tempfile
import time
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
import xatlas

SLOYD_VALIDATOR_DIR = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_turbo_sloyd_1280"
)
if str(SLOYD_VALIDATOR_DIR) not in sys.path:
    sys.path.insert(0, str(SLOYD_VALIDATOR_DIR))

from mod_clean_mesh_and_chart_uv import validate_glb_for_sloyd  # noqa: E402


SCENE_IMG_DIR = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\clean_colmap_scene\images"
)
SPARSE_TXT_DIR = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\sparse_txt\0"
)
R_ZUP_TO_YUP = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
    dtype=np.float32,
)

__all__ = [
    "SCENE_IMG_DIR",
    "SPARSE_TXT_DIR",
    "R_ZUP_TO_YUP",
    "run_stage_m4",
]


# ---------------------------------------------------------------------------
# Helpers: Device, JSON, Mesh Integrity, COLMAP Pose & Image I/O
# ---------------------------------------------------------------------------

def _resolve_device(device: str | torch.device) -> torch.device:
    req = torch.device(device) if isinstance(device, str) else device
    if req.type == "cuda" and torch.cuda.is_available():
        return req
    return torch.device("cpu")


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
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _safe_unit_normals_np(normals: np.ndarray, fallback: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    n = np.nan_to_num(np.asarray(normals, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lengths = np.linalg.norm(n, axis=1, keepdims=True)
    fb = np.empty_like(n)
    fb[:, 0] = fallback[0]
    fb[:, 1] = fallback[1]
    fb[:, 2] = fallback[2]
    return np.where(lengths > 1e-8, n / np.maximum(lengths, 1e-8), fb).astype(np.float32)


def _decode_meta_json(raw_val: Any) -> list[dict[str, Any]]:
    if isinstance(raw_val, np.ndarray):
        raw_val = raw_val.item()
    if isinstance(raw_val, (bytes, bytearray)):
        raw_val = raw_val.decode("utf-8")
    if isinstance(raw_val, str):
        parsed = json.loads(raw_val)
    else:
        parsed = raw_val
    if isinstance(parsed, dict):
        for key in ("object_meta", "parts", "items"):
            if isinstance(parsed.get(key), list):
                return [dict(x) for x in parsed[key]]
        out_list: list[dict[str, Any]] = []
        for k, v in parsed.items():
            if isinstance(v, dict):
                item = dict(v)
                if "object_id" not in item and "part_id" not in item:
                    try:
                        item["object_id"] = int(k)
                    except (TypeError, ValueError):
                        pass
                out_list.append(item)
        return out_list
    if isinstance(parsed, list):
        return [dict(x) for x in parsed]
    raise ValueError(f"Unsupported part metadata JSON structure: {type(parsed)}")


def _find_m3_npz(out_dir: Path, m3_npz_path: Path | None) -> Path:
    if m3_npz_path is not None:
        p = Path(m3_npz_path)
        if not p.is_file():
            raise FileNotFoundError(f"Specified M3 NPZ does not exist: {p}")
        return p

    direct = out_dir / "m3_mesh_before_after.npz"
    if direct.is_file():
        return direct

    for cand_dir in (
        out_dir / "m3_paper3_mesh",
        out_dir / "m3_dca_mesh",
        out_dir / "m3_paper3_dca",
        out_dir / "m3_dca_refiner",
        out_dir / "m3_mesh",
    ):
        cand = cand_dir / "m3_mesh_before_after.npz"
        if cand.is_file():
            return cand

    matches = sorted(out_dir.glob("m3*/m3_mesh_before_after.npz"))
    if not matches:
        matches = sorted(out_dir.rglob("m3_mesh_before_after.npz"))
    if not matches:
        raise FileNotFoundError(f"Could not find m3_mesh_before_after.npz inside {out_dir}")
    return matches[0]


def _load_colmap_txt_poses(sparse_txt_dir: Path) -> list[dict[str, Any]]:
    cams_path = sparse_txt_dir / "cameras.txt"
    imgs_path = sparse_txt_dir / "images.txt"
    if not cams_path.is_file() or not imgs_path.is_file():
        raise FileNotFoundError(f"Missing cameras.txt or images.txt in {sparse_txt_dir}")

    cams: dict[int, dict[str, float]] = {}
    for raw in cams_path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        toks = s.split()
        cam_id = int(toks[0])
        model = toks[1]
        w, h = int(toks[2]), int(toks[3])
        params = [float(x) for x in toks[4:]]
        if model == "SIMPLE_PINHOLE":
            fx = fy = params[0]
            cx = params[1] if len(params) >= 2 else 0.5 * w
            cy = params[2] if len(params) >= 3 else 0.5 * h
        elif model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"):
            fx = params[0]
            fy = params[1]
            cx = params[2] if len(params) >= 3 else 0.5 * w
            cy = params[3] if len(params) >= 4 else 0.5 * h
        else:
            fx = fy = params[0]
            cx = 0.5 * w
            cy = 0.5 * h
        cams[cam_id] = {
            "w": float(w),
            "h": float(h),
            "fx": float(fx),
            "fy": float(fy),
            "cx": float(cx),
            "cy": float(cy),
        }

    lines = [
        ln.strip()
        for ln in imgs_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    poses: list[dict[str, Any]] = []
    for i in range(0, len(lines), 2):
        toks = lines[i].split()
        qw, qx, qy, qz = (float(x) for x in toks[1:5])
        tx, ty, tz = (float(x) for x in toks[5:8])
        cam_id = int(toks[8])
        name = " ".join(toks[9:])

        nrm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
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
        poses.append(
            {
                "name": name,
                "R": R,
                "t": tvec,
                "C": C,
                "w": cam["w"],
                "h": cam["h"],
                "fx": cam["fx"],
                "fy": cam["fy"],
                "cx": cam["cx"],
                "cy": cam["cy"],
            }
        )

    poses.sort(key=lambda p: p["name"])
    return poses


@torch.no_grad()
def _load_and_dilate_rgba_gpu(
    img_dir: Path,
    names: list[str],
    device: torch.device,
    alpha_thresh: float = 0.74,
    dilate_iters: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load RGBA views and dilate interior foreground RGB outward by 3 px to eliminate fringe bleed."""
    def _read_rgba(name: str) -> np.ndarray:
        p = img_dir / name
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise FileNotFoundError(f"Missing view image: {p}")
        if im.ndim == 2:
            rgb = np.repeat(im[:, :, None], 3, axis=2)
            a = np.full(im.shape[:2], 255, dtype=np.uint8)
            return np.dstack([rgb, a])
        if im.shape[2] == 3:
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            a = np.full(im.shape[:2], 255, dtype=np.uint8)
            return np.dstack([rgb, a])
        return cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA)

    with ThreadPoolExecutor(max_workers=min(12, max(1, len(names)))) as ex:
        rgba_list = list(ex.map(_read_rgba, names))

    stack_u8 = np.stack(rgba_list, axis=0)
    n_views, h_im, w_im, _ = stack_u8.shape

    k3_rgb = torch.ones((3, 1, 3, 3), dtype=torch.float32, device=device)
    k3_1 = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=device)

    img_dtype = torch.float16 if device.type == "cuda" else torch.float32
    out_rgb = torch.empty((n_views, 3, h_im, w_im), dtype=img_dtype, device=device)
    out_alpha = torch.empty((n_views, 1, h_im, w_im), dtype=img_dtype, device=device)

    batch = 6
    for i0 in range(0, n_views, batch):
        i1 = min(i0 + batch, n_views)
        t_chunk = (
            torch.from_numpy(stack_u8[i0:i1]).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2)
            * (1.0 / 255.0)
        )
        rgb = t_chunk[:, :3, :, :]
        alp = t_chunk[:, 3:4, :, :]

        valid = alp > alpha_thresh
        clean_rgb = torch.where(valid, rgb, torch.zeros_like(rgb))
        for _ in range(dilate_iters):
            sum_rgb = F.conv2d(clean_rgb, k3_rgb, padding=1, groups=3)
            cnt = F.conv2d(valid.to(torch.float32), k3_1, padding=1)
            fill = (~valid) & (cnt > 0.5)
            clean_rgb = torch.where(fill, sum_rgb / cnt.clamp(min=1.0), clean_rgb)
            valid = valid | fill

        out_rgb[i0:i1] = clean_rgb.clamp(0.0, 1.0).to(img_dtype)
        out_alpha[i0:i1] = alp.clamp(0.0, 1.0).to(img_dtype)

    return out_rgb, out_alpha


def _enforce_face_winding(
    verts: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, int, float]:
    """Ensure every triangle has `(v1-v0)x(v2-v0) . avg_normal > 0`."""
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


# ---------------------------------------------------------------------------
# Step 1: Part-Aware `xatlas` UV Unwrapping
# ---------------------------------------------------------------------------

def _partition_face_indices_spatial(
    verts: np.ndarray,
    faces: np.ndarray,
    face_ids: np.ndarray,
    max_chunk_faces: int = 4000,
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


def _get_yolo_uv_weights(
    part_ids: list[int],
    part_meta_yolo4: list[dict[str, Any]],
) -> dict[int, float]:
    meta_by_id: dict[int, dict[str, Any]] = {}
    for item in part_meta_yolo4:
        pid = item.get("object_id", item.get("part_id"))
        if pid is not None:
            meta_by_id[int(pid)] = item

    weights: dict[int, float] = {}
    for pid in part_ids:
        item = meta_by_id.get(int(pid), {})
        tag = str(
            item.get("auto_tag") or item.get("node_name") or item.get("display_name") or ""
        ).lower()
        if int(pid) == 1 or "person" in tag:
            weights[int(pid)] = 1.25
        else:
            weights[int(pid)] = 1.00
    return weights


def _unwrap_parts_xatlas_4k(
    v_split: np.ndarray,
    n_split: np.ndarray,
    f_split: np.ndarray,
    face_part_yolo4: np.ndarray,
    part_meta_yolo4: list[dict[str, Any]],
    tex_size: int = 4096,
    max_chunk_faces: int = 4000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Run `xatlas` UV parameterization strictly per `YOLO-4` part (no cross-part UV islands),
    weighting `person` (part 1) at `uv_weight=1.25` vs `1.0`, and pack into ONE `tex_size x tex_size`
    atlas with effective padding >= 4 px and all UVs strictly in `[0.0005, 0.9995]`.
    """
    t0 = time.perf_counter()
    unique_pids = [int(x) for x in sorted(np.unique(face_part_yolo4).tolist())]
    uv_weights = _get_yolo_uv_weights(unique_pids, part_meta_yolo4)

    atlas = xatlas.Atlas()
    chunk_records: list[dict[str, Any]] = []

    for pid in unique_pids:
        part_fids = np.flatnonzero(face_part_yolo4 == pid).astype(np.int32)
        if len(part_fids) == 0:
            continue
        w_area = float(uv_weights[pid])
        pos_scale = math.sqrt(w_area)
        chunks = _partition_face_indices_spatial(v_split, f_split, part_fids, max_chunk_faces=max_chunk_faces)

        for c_fids in chunks:
            sub_f = f_split[c_fids]
            uv_idx, inv = np.unique(sub_f, return_inverse=True)
            pos_chunk = np.ascontiguousarray(v_split[uv_idx] * pos_scale, dtype=np.float32)
            nrm_chunk = np.ascontiguousarray(n_split[uv_idx], dtype=np.float32)
            idx_chunk = np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.uint32)
            atlas.add_mesh(pos_chunk, idx_chunk, nrm_chunk)
            chunk_records.append(
                {
                    "part_id": pid,
                    "uv_weight": w_area,
                    "orig_fids": c_fids,
                    "uv_idx": uv_idx,
                    "sub_f": sub_f,
                }
            )

    if not chunk_records:
        raise ValueError("No valid triangles to unwrap with xatlas")

    co = xatlas.ChartOptions()
    co.fix_winding = False
    co.max_iterations = 1

    po = xatlas.PackOptions()
    po.resolution = int(tex_size)
    po.padding = max(4, int(math.ceil(8.0 * float(tex_size) / 4096.0)))
    po.bilinear = True
    po.rotate_charts = True
    po.rotate_charts_to_axis = True
    po.blockAlign = False
    po.bruteForce = False
    po.create_image = False

    atlas.generate(co, po)
    max_wh = max(int(atlas.width), int(atlas.height), 1)
    eff_pad_px = float(po.padding) * (float(tex_size) / float(max_wh))
    if eff_pad_px < 4.2:
        po.padding = max(po.padding + 2, int(math.ceil(4.5 * float(max_wh) / float(tex_size))))
        atlas.generate(co, po)
        max_wh = max(int(atlas.width), int(atlas.height), 1)
        eff_pad_px = float(po.padding) * (float(tex_size) / float(max_wh))

    margin = max(0.0006, min(0.02, 4.0 / float(tex_size)))
    uv_scale = 1.0 - 2.0 * margin

    all_verts: list[np.ndarray] = []
    all_norms: list[np.ndarray] = []
    all_uvs: list[np.ndarray] = []
    uv_faces_out = np.empty_like(f_split, dtype=np.int32)

    v_offset = 0
    part_uv_area: dict[int, float] = {pid: 0.0 for pid in unique_pids}
    part_3d_area: dict[int, float] = {pid: 0.0 for pid in unique_pids}
    part_uv_verts: dict[int, int] = {pid: 0 for pid in unique_pids}

    for mesh_i, rec in enumerate(chunk_records):
        vmapping, indices, uvs = atlas.get_mesh(mesh_i)
        c_fids = rec["orig_fids"]
        uv_idx = rec["uv_idx"]
        pid = rec["part_id"]

        if len(indices) != len(c_fids):
            raise RuntimeError(
                f"xatlas chunk face count mismatch on part {pid}: got {len(indices)} vs {len(c_fids)}"
            )

        orig_vert_ids = uv_idx[vmapping]
        # Verify face vertex correspondence matches input chunk order
        mapped_faces_orig_vid = orig_vert_ids[indices]
        if not np.array_equal(mapped_faces_orig_vid, rec["sub_f"]):
            # Re-check via geometric positions if vertex indices were aliased
            if float(np.max(np.abs(v_split[mapped_faces_orig_vid] - v_split[rec["sub_f"]]))) > 1e-5:
                raise RuntimeError(f"xatlas reordered triangles on part {pid}, chunk {mesh_i}")

        v_chunk = v_split[orig_vert_ids].astype(np.float32)
        n_chunk = n_split[orig_vert_ids].astype(np.float32)
        uv_norm = margin + uv_scale * np.clip(uvs.astype(np.float32), 0.0, 1.0)
        uv_norm = np.clip(uv_norm, 0.0005, 0.9995).astype(np.float32)

        all_verts.append(v_chunk)
        all_norms.append(n_chunk)
        all_uvs.append(uv_norm)
        uv_faces_out[c_fids] = indices.astype(np.int32) + v_offset

        tri_uv = uv_norm[indices]
        area_uv = 0.5 * np.abs(
            (tri_uv[:, 1, 0] - tri_uv[:, 0, 0]) * (tri_uv[:, 2, 1] - tri_uv[:, 0, 1])
            - (tri_uv[:, 2, 0] - tri_uv[:, 0, 0]) * (tri_uv[:, 1, 1] - tri_uv[:, 0, 1])
        ).sum()
        tri_3d = v_chunk[indices]
        area_3d = 0.5 * np.linalg.norm(
            np.cross(tri_3d[:, 1] - tri_3d[:, 0], tri_3d[:, 2] - tri_3d[:, 0]), axis=1
        ).sum()

        part_uv_area[pid] += float(area_uv)
        part_3d_area[pid] += float(area_3d)
        part_uv_verts[pid] += int(len(v_chunk))
        v_offset += int(len(v_chunk))

    uv_verts = np.vstack(all_verts).astype(np.float32)
    uv_normals = _safe_unit_normals_np(np.vstack(all_norms))
    uv_coords = np.vstack(all_uvs).astype(np.float32)

    per_part_density = {}
    for pid in unique_pids:
        a3 = max(part_3d_area[pid], 1e-9)
        per_part_density[str(pid)] = {
            "uv_weight": uv_weights[pid],
            "uv_vertices": part_uv_verts[pid],
            "area_3d_m2": round(part_3d_area[pid], 5),
            "area_uv_frac": round(part_uv_area[pid], 5),
            "uv_per_m2": round(part_uv_area[pid] / a3, 4),
        }

    atlas_stats = {
        "xatlas_width": int(atlas.width),
        "xatlas_height": int(atlas.height),
        "target_tex_size": int(tex_size),
        "xatlas_charts": int(atlas.chart_count),
        "xatlas_utilization": round(float(atlas.utilization), 4),
        "pack_padding_raw_px": int(po.padding),
        "effective_padding_px": round(eff_pad_px * uv_scale, 2),
        "uv_range": [round(float(uv_coords.min()), 6), round(float(uv_coords.max()), 6)],
        "total_uv_vertices": int(len(uv_verts)),
        "total_triangles": int(len(uv_faces_out)),
        "per_yolo_part_density": per_part_density,
        "uv_atlas_time_s": round(time.perf_counter() - t0, 3),
    }
    return uv_verts, uv_normals, uv_coords, uv_faces_out, atlas_stats


# ---------------------------------------------------------------------------
# Step 2: True-Mesh GPU Z-Buffer + 4K G-Buffer + Top-4 Close-Up Texture Bake
# ---------------------------------------------------------------------------

def _iter_pixel_box_batches(
    box_cnt: torch.Tensor,
    valid_fids: torch.Tensor,
    max_expanded: int = 2_200_000,
    small_thresh: int = 16384,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Split valid triangle IDs into small batched groups + single mega-triangles."""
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
def _rasterize_true_mesh_zbuf_and_uv_gpu(
    verts_t: torch.Tensor,
    uvs_t: torch.Tensor,
    faces_t: torch.Tensor,
    poses: list[dict[str, Any]],
    device: torch.device,
    res: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU triangle Z-buffer rasterizer across all camera views at `res x res`.
    Packs `(depth_q << 24) | tri_id` into `int64` and runs `scatter_reduce_('amin')`.
    Handles both small mesh faces and large bounding-box triangles cleanly.
    """
    n_views = len(poses)
    H = W = int(res)
    depths_out = torch.zeros((n_views, H, W), dtype=torch.float32, device=device)
    uv_maps_out = torch.full((n_views, H, W, 2), -2.0, dtype=torch.float32, device=device)
    valid_fg_out = torch.zeros((n_views, H, W), dtype=torch.bool, device=device)

    tri_v = verts_t[faces_t]
    tri_fn = torch.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0], dim=-1)
    tri_fn = tri_fn / tri_fn.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    tri_fc = tri_v.mean(dim=1)

    BIG_KEY = (1 << 60)

    for vi, p in enumerate(poses):
        R_t = torch.from_numpy(p["R"]).to(device)
        t_t = torch.from_numpy(p["t"]).to(device)
        C_t = torch.from_numpy(p["C"]).to(device)

        sx, sy = float(W) / p["w"], float(H) / p["h"]
        fx, fy = p["fx"] * sx, p["fy"] * sy
        cx, cy = p["cx"] * sx, p["cy"] * sy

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
            (f_zv.min(dim=1).values > 0.10)
            & (cos_f > 0.02)
            & (f_px.max(dim=1).values >= 0.0)
            & (f_px.min(dim=1).values < float(W))
            & (f_py.max(dim=1).values >= 0.0)
            & (f_py.min(dim=1).values < float(H))
            & (box_cnt > 0)
        )
        valid_fids = torch.nonzero(keep, as_tuple=False).squeeze(-1)
        key_buf = torch.full((H * W,), BIG_KEY, dtype=torch.int64, device=device)

        small_batches, mega_fids = _iter_pixel_box_batches(box_cnt, valid_fids)

        def _rasterize_zbuf_subset(f_sub: torch.Tensor, px: torch.Tensor, py: torch.Tensor, rep: torch.Tensor) -> None:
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
            _rasterize_zbuf_subset(f_sub, px, py, rep)

        for fid in mega_fids:
            f_sub = fid.unsqueeze(0)
            xs = torch.arange(int(x0[fid].item()), int(x1[fid].item()) + 1, device=device)
            ys = torch.arange(int(y0[fid].item()), int(y1[fid].item()) + 1, device=device)
            row_step = max(1, 2_000_000 // max(len(xs), 1))
            for y_s in range(0, len(ys), row_step):
                yy = ys[y_s : y_s + row_step]
                gy, gx = torch.meshgrid(yy, xs, indexing="ij")
                px = gx.reshape(-1)
                py = gy.reshape(-1)
                rep = torch.zeros(len(px), dtype=torch.long, device=device)
                _rasterize_zbuf_subset(f_sub, px, py, rep)

        hit = key_buf < BIG_KEY
        if torch.any(hit):
            hit_pix = torch.nonzero(hit, as_tuple=False).squeeze(-1)
            kv = key_buf[hit_pix]
            z_hit = (kv >> 24).float() * (1.0 / 262144.0)
            tri_hit = (kv & 0xFFFFFF).long()
            depths_out.view(n_views, -1)[vi, hit_pix] = z_hit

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
            uv_maps_out.view(n_views, -1, 2)[vi, hit_pix] = uv_interp * 2.0 - 1.0
            valid_fg_out.view(n_views, -1)[vi, hit_pix] = cos_f[tri_hit] >= 0.18

    return depths_out, uv_maps_out, valid_fg_out


@torch.no_grad()
def _rasterize_uv_gbuffer_gpu(
    verts_t: torch.Tensor,
    nrms_t: torch.Tensor,
    uvs_t: torch.Tensor,
    faces_t: torch.Tensor,
    face_pid_t: torch.Tensor,
    tex_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rasterize `(tex_size, tex_size)` UV G-buffer (`g_pos`, `g_nrm`, `g_pid`, `g_cov`)."""
    H = W = int(tex_size)
    g_pos = torch.zeros((H * W, 3), dtype=torch.float32, device=device)
    g_nrm = torch.zeros((H * W, 3), dtype=torch.float32, device=device)
    g_pid = torch.full((H * W,), -1, dtype=torch.int32, device=device)
    g_cov = torch.zeros(H * W, dtype=torch.bool, device=device)

    tri_uv = uvs_t[faces_t] * torch.tensor([float(W), float(H)], device=device)
    u0 = (torch.floor(tri_uv[:, :, 0].min(dim=1).values).long() - 1).clamp(0, W - 1)
    u1 = (torch.ceil(tri_uv[:, :, 0].max(dim=1).values).long() + 1).clamp(0, W - 1)
    v0 = (torch.floor(tri_uv[:, :, 1].min(dim=1).values).long() - 1).clamp(0, H - 1)
    v1 = (torch.ceil(tri_uv[:, :, 1].max(dim=1).values).long() + 1).clamp(0, H - 1)
    bw = (u1 - u0 + 1).clamp(min=1)
    bh = (v1 - v0 + 1).clamp(min=1)
    cnts = bw * bh

    all_fids = torch.arange(len(faces_t), dtype=torch.long, device=device)
    small_batches, mega_fids = _iter_pixel_box_batches(cnts, all_fids, max_expanded=2_500_000, small_thresh=16384)

    def _rasterize_gbuf_subset(f_ids: torch.Tensor, px: torch.Tensor, py: torch.Tensor, rep: torch.Tensor) -> None:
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
        g_pid[flat_pix] = face_pid_t[rf]
        g_cov[flat_pix] = True

    for f_ids in small_batches:
        cnt_c = cnts[f_ids]
        tot_c = int(cnt_c.sum().item())
        rep = torch.repeat_interleave(torch.arange(len(f_ids), device=device), cnt_c)
        offs = torch.cumsum(cnt_c, dim=0) - cnt_c
        loc = torch.arange(tot_c, device=device) - offs[rep]
        bw_r = bw[f_ids][rep]
        px = u0[f_ids][rep] + (loc % bw_r)
        py = v0[f_ids][rep] + (loc // bw_r)
        _rasterize_gbuf_subset(f_ids, px, py, rep)

    for fid in mega_fids:
        f_sub = fid.unsqueeze(0)
        xs = torch.arange(int(u0[fid].item()), int(u1[fid].item()) + 1, device=device)
        ys = torch.arange(int(v0[fid].item()), int(v1[fid].item()) + 1, device=device)
        row_step = max(1, 2_000_000 // max(len(xs), 1))
        for y_s in range(0, len(ys), row_step):
            yy = ys[y_s : y_s + row_step]
            gy, gx = torch.meshgrid(yy, xs, indexing="ij")
            px = gx.reshape(-1)
            py = gy.reshape(-1)
            rep = torch.zeros(len(px), dtype=torch.long, device=device)
            _rasterize_gbuf_subset(f_sub, px, py, rep)

    return g_pos, g_nrm, g_pid, g_cov


def _sobel_grad(img_bchw: torch.Tensor) -> torch.Tensor:
    gx = img_bchw[:, :, :, 2:] - img_bchw[:, :, :, :-2]
    gy = img_bchw[:, :, 2:, :] - img_bchw[:, :, :-2, :]
    return torch.cat([gx[:, :, 1:-1, :], gy[:, :, :, 1:-1]], dim=1)


# ---------------------------------------------------------------------------
# Step 5: Multi-Node & Unified glTF 2.0 `.GLB` Export + Validation
# ---------------------------------------------------------------------------

def _derive_yolo_node_names(
    part_ids: list[int],
    part_meta_yolo4: list[dict[str, Any]],
) -> list[str]:
    meta_by_id: dict[int, dict[str, Any]] = {}
    for item in part_meta_yolo4:
        pid = item.get("object_id", item.get("part_id"))
        if pid is not None:
            meta_by_id[int(pid)] = item

    raw_bases: list[str] = []
    for pid in part_ids:
        item = meta_by_id.get(int(pid), {})
        if item.get("node_name"):
            base = str(item["node_name"]).strip().lower()
        else:
            tag = str(item.get("auto_tag") or "").strip()
            if not tag and item.get("display_name"):
                m = re.search(r"\(([^)]+)\)", str(item["display_name"]))
                if m:
                    tag = m.group(1).strip()
            if not tag or tag.lower() == "auto_3d":
                base = f"part_{pid}"
            else:
                base = re.sub(r"[^a-z0-9]+", "_", tag.lower()).strip("_") or f"part_{pid}"
        raw_bases.append(base)

    counts: dict[str, int] = {}
    for b in raw_bases:
        counts[b] = counts.get(b, 0) + 1

    seen: dict[str, int] = {}
    names: list[str] = []
    for b in raw_bases:
        if counts[b] > 1 and not re.search(r"_\d+$", b):
            seen[b] = seen.get(b, 0) + 1
            names.append(f"{b}_{seen[b]}")
        else:
            names.append(b)
    return names


def _derive_fastsam_node_names(
    part_ids: list[int],
    part_meta_fastsam7: list[dict[str, Any]],
) -> list[str]:
    meta_by_id: dict[int, dict[str, Any]] = {}
    for item in part_meta_fastsam7:
        pid = item.get("object_id", item.get("part_id"))
        if pid is not None:
            meta_by_id[int(pid)] = item

    names: list[str] = []
    for pid in part_ids:
        item = meta_by_id.get(int(pid), {})
        if item.get("node_name"):
            names.append(str(item["node_name"]))
        else:
            names.append(f"part_{int(pid)}")
    return names


def _build_compacted_part_primitives(
    verts_yup: np.ndarray,
    normals_yup: np.ndarray,
    uv_coords: np.ndarray,
    uv_faces: np.ndarray,
    face_part_ids: np.ndarray,
    part_ids: list[int],
    node_names: list[str],
) -> list[dict[str, Any]]:
    mesh_parts: list[dict[str, Any]] = []
    for pid, name in zip(part_ids, node_names):
        f_mask = face_part_ids == pid
        if not np.any(f_mask):
            continue
        p_faces = uv_faces[f_mask]
        uniq_v, inv = np.unique(p_faces, return_inverse=True)
        mesh_parts.append(
            {
                "part_id": int(pid),
                "name": str(name),
                "verts": np.ascontiguousarray(verts_yup[uniq_v], dtype=np.float32),
                "normals": np.ascontiguousarray(normals_yup[uniq_v], dtype=np.float32),
                "uvs": np.ascontiguousarray(uv_coords[uniq_v], dtype=np.float32),
                "faces": np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int32),
            }
        )
    if not mesh_parts:
        raise ValueError("No non-empty part meshes available for GLB export")
    return mesh_parts


def _write_glb_from_parts(
    out_glb: Path,
    mesh_parts: list[dict[str, Any]],
    png_bytes: bytes,
    metallic: float = 0.0,
    roughness: float = 0.82,
) -> dict[str, Any]:
    """Write a self-contained binary glTF 2.0 `.glb` sharing one embedded PNG & PBR material."""
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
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

    for mi, part in enumerate(mesh_parts):
        pos = np.ascontiguousarray(part["verts"], dtype="<f4")
        nrm = np.ascontiguousarray(part["normals"], dtype="<f4")
        uv = np.ascontiguousarray(part["uvs"], dtype="<f4")
        idx = np.ascontiguousarray(part["faces"].reshape(-1), dtype="<u4")

        bv_pos = _append_bv(pos.tobytes(), target=34962)
        bv_nrm = _append_bv(nrm.tobytes(), target=34962)
        bv_uv = _append_bv(uv.tobytes(), target=34962)
        bv_idx = _append_bv(idx.tobytes(), target=34963)

        acc_pos = len(accessors)
        accessors.append(
            {
                "bufferView": bv_pos,
                "componentType": 5126,
                "count": int(len(pos)),
                "type": "VEC3",
                "min": pos.min(axis=0).astype(float).tolist(),
                "max": pos.max(axis=0).astype(float).tolist(),
            }
        )
        acc_nrm = len(accessors)
        accessors.append(
            {"bufferView": bv_nrm, "componentType": 5126, "count": int(len(nrm)), "type": "VEC3"}
        )
        acc_uv = len(accessors)
        accessors.append(
            {"bufferView": bv_uv, "componentType": 5126, "count": int(len(uv)), "type": "VEC2"}
        )
        acc_idx = len(accessors)
        accessors.append(
            {"bufferView": bv_idx, "componentType": 5125, "count": int(idx.size), "type": "SCALAR"}
        )

        meshes.append(
            {
                "name": part["name"],
                "primitives": [
                    {
                        "attributes": {"POSITION": acc_pos, "NORMAL": acc_nrm, "TEXCOORD_0": acc_uv},
                        "indices": acc_idx,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        )
        nodes.append({"mesh": mi, "name": part["name"]})

    bv_png = _append_bv(png_bytes, target=None)
    tail = (4 - (cur % 4)) % 4
    if tail:
        bin_parts.append(b"\x00" * tail)
    bin_blob = b"".join(bin_parts)

    gltf = {
        "asset": {"version": "2.0", "generator": "Plan B Stage 5 M4 Paper3 xatlas DiffTex4K"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "materials": [
            {
                "name": "PlanB_Paper3_PBR_4K",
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
        "images": [{"bufferView": bv_png, "mimeType": "image/png", "name": "atlas_4k_srgb"}],
        "textures": [{"sampler": 0, "source": 0}],
        "meshes": meshes,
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
        struct.pack("<III", 0x46546C67, 2, total_len)
        + struct.pack("<II", len(jb), 0x4E4F534A)
        + jb
        + struct.pack("<II", len(bin_blob), 0x004E4942)
        + bin_blob
    )
    return {"node_names": [n["name"] for n in nodes], "file_mb": round(out_glb.stat().st_size / 1e6, 3)}


def _validate_exported_glb(
    glb_path: Path,
    expected_tex_size: int,
    expected_node_names: list[str],
) -> dict[str, Any]:
    val = validate_glb_for_sloyd(
        glb_path,
        expected_tex_size=(expected_tex_size, expected_tex_size),
        allow_color_0=False,
        strict=True,
    )
    raw = glb_path.read_bytes()
    json_len, _ = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    nodes = gltf.get("nodes", [])
    actual_names = [n.get("name") for n in nodes]
    if actual_names != expected_node_names:
        raise ValueError(f"{glb_path.name}: node names {actual_names} != expected {expected_node_names}")
    if len(gltf.get("images", [])) != 1 or len(gltf.get("materials", [])) != 1:
        raise ValueError(f"{glb_path.name}: expected 1 shared image & 1 shared material")
    for ni, n in enumerate(nodes):
        if n.get("mesh") != ni:
            raise ValueError(f"{glb_path.name}: node {ni} mesh index {n.get('mesh')} != {ni}")
    val["node_names"] = actual_names
    val["node_count"] = len(actual_names)
    return val


# ---------------------------------------------------------------------------
# Main Stage M4 Pipeline
# ---------------------------------------------------------------------------

def run_stage_m4(
    out_dir: Path,
    device: str = "cuda",
    tex_size: int = 4096,
    diff_opt_steps: int = 140,
    m3_npz_path: Path | None = None,
    img_dir: Path = SCENE_IMG_DIR,
    sparse_txt_dir: Path = SPARSE_TXT_DIR,
) -> dict[str, Any]:
    """
    Execute Stage M4:
      1. Part-aware `xatlas` UV unwrapping per `YOLO-4` part (`person` weight 1.25 vs 1.0)
      2. True-Mesh GPU Z-Buffer Top-4 close-up texture bake (`(fx/z)^2 * cos^2`, `cos>=0.18`, `alpha>=0.70`, `depth<=10mm`)
      3. Differentiable `L1 + Sobel Edge` 4K texture optimization (`diff_opt_steps=80`, < 3.5 GB VRAM)
      4. Part-isolated crevice inpainting + 8-px dilation -> `atlas_4k_srgb.png`
      5. Z-up -> Y-up (`y_min == 0.0`) + unified & multipart (`yolo4`, `fastsam7`) `.GLB` export & validation.
    """
    t_total0 = time.perf_counter()
    out_dir = Path(out_dir)
    m4_dir = out_dir / "m4_glb_export"
    m4_dir.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # 0. Load M3 split mesh + part metadata
    npz_in_path = _find_m3_npz(out_dir, m3_npz_path)
    with np.load(npz_in_path, allow_pickle=False) as m3_npz:
        v_split = np.asarray(m3_npz["v_split"], dtype=np.float32)
        n_split = _safe_unit_normals_np(m3_npz["n_split"])
        f_split = np.asarray(m3_npz["f_split"], dtype=np.int32)
        face_crease = np.asarray(m3_npz["face_crease"], dtype=np.float32)
        face_part_yolo4 = np.asarray(m3_npz["face_part_yolo4"], dtype=np.int32)
        face_part_fastsam7 = np.asarray(m3_npz["face_part_fastsam7"], dtype=np.int32)
        part_meta_yolo4 = _decode_meta_json(m3_npz["part_meta_yolo4_json"])
        part_meta_fastsam7 = _decode_meta_json(m3_npz["part_meta_fastsam7_json"])

    # Drop any degenerate triangles consistently across face arrays
    distinct = (
        (f_split[:, 0] != f_split[:, 1])
        & (f_split[:, 1] != f_split[:, 2])
        & (f_split[:, 2] != f_split[:, 0])
    )
    tri0 = v_split[f_split[:, 0]]
    cross_norm = np.linalg.norm(
        np.cross(v_split[f_split[:, 1]] - tri0, v_split[f_split[:, 2]] - tri0),
        axis=1,
    )
    keep_f = distinct & (cross_norm >= 1e-11)
    if not np.all(keep_f):
        f_split = f_split[keep_f]
        face_crease = face_crease[keep_f]
        face_part_yolo4 = face_part_yolo4[keep_f]
        face_part_fastsam7 = face_part_fastsam7[keep_f]

    f_split, n_flipped_in, min_dot_in = _enforce_face_winding(v_split, n_split, f_split)

    # 1. Part-Aware xatlas UV Unwrapping (Z-up canonical unrolled mesh)
    uv_verts, uv_normals, uv_coords, uv_faces, atlas_stats = _unwrap_parts_xatlas_4k(
        v_split=v_split,
        n_split=n_split,
        f_split=f_split,
        face_part_yolo4=face_part_yolo4,
        part_meta_yolo4=part_meta_yolo4,
        tex_size=tex_size,
    )
    uv_faces, n_flipped_uv, min_dot_uv = _enforce_face_winding(uv_verts, uv_normals, uv_faces)

    # 2. Load COLMAP poses + 36 RGBAs + True-Mesh Z-Buffer + 4K G-Buffer (in Z-up!)
    t_zb0 = time.perf_counter()
    poses = _load_colmap_txt_poses(Path(sparse_txt_dir))
    names = [p["name"] for p in poses]
    rgb_dil_gpu, alpha_gpu = _load_and_dilate_rgba_gpu(
        Path(img_dir), names, dev, alpha_thresh=0.74, dilate_iters=3
    )
    _, _, Hi, Wi = rgb_dil_gpu.shape
    zbuf_res = 1024 if min(Hi, Wi) >= 1024 else min(Hi, Wi)

    verts_t = torch.from_numpy(uv_verts).to(dev)
    nrms_t = torch.from_numpy(uv_normals).to(dev)
    uvs_t = torch.from_numpy(uv_coords).to(dev)
    faces_t = torch.from_numpy(uv_faces).to(device=dev, dtype=torch.long)
    face_pid_t = torch.from_numpy(face_part_yolo4).to(device=dev, dtype=torch.int32)

    mesh_depths, uv_maps_1k, valid_fg_1k = _rasterize_true_mesh_zbuf_and_uv_gpu(
        verts_t, uvs_t, faces_t, poses, dev, res=zbuf_res
    )
    g_pos, g_nrm, g_pid, g_cov = _rasterize_uv_gbuffer_gpu(
        verts_t, nrms_t, uvs_t, faces_t, face_pid_t, tex_size, dev
    )
    del verts_t, nrms_t, uvs_t, faces_t, face_pid_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    t_zbuf = time.perf_counter() - t_zb0

    cov_idx = torch.nonzero(g_cov, as_tuple=False).squeeze(-1)
    n_cov = int(cov_idx.numel())

    # 3. True-Mesh Z-Buffer Top-4 Close-Up Texture Bake
    t_bk0 = time.perf_counter()
    H = W = int(tex_size)
    tex_init = torch.zeros((H * W, 3), dtype=torch.float32, device=dev)
    seen_mask = torch.zeros(H * W, dtype=torch.bool, device=dev)

    R_all = [torch.from_numpy(p["R"]).to(dev) for p in poses]
    t_all = [torch.from_numpy(p["t"]).to(dev) for p in poses]
    C_all = [torch.from_numpy(p["C"]).to(dev) for p in poses]

    alpha_eroded = -F.max_pool2d(-alpha_gpu.float(), kernel_size=5, stride=1, padding=2)

    chunk_sz = 260_000
    TOP_K = 4
    with torch.no_grad():
        for c0 in range(0, n_cov, chunk_sz):
            c1 = min(c0 + chunk_sz, n_cov)
            idx_c = cov_idx[c0:c1]
            K = len(idx_c)
            P = g_pos[idx_c]
            N = g_nrm[idx_c]

            top_w = torch.zeros((K, TOP_K), dtype=torch.float32, device=dev)
            top_rgb = torch.zeros((K, TOP_K, 3), dtype=torch.float32, device=dev)

            for vi, p in enumerate(poses):
                sx, sy = float(Wi) / p["w"], float(Hi) / p["h"]
                fx, fy = p["fx"] * sx, p["fy"] * sy
                cx, cy = p["cx"] * sx, p["cy"] * sy

                pc = P @ R_all[vi].T + t_all[vi][None, :]
                zv = pc[:, 2]
                u = fx * (pc[:, 0] / zv.clamp(min=1e-4)) + cx
                v = fy * (pc[:, 1] / zv.clamp(min=1e-4)) + cy

                in_v = (zv > 0.15) & (u >= 2.0) & (u < Wi - 3.0) & (v >= 2.0) & (v < Hi - 3.0)
                if not torch.any(in_v):
                    continue
                ii = torch.nonzero(in_v, as_tuple=False).squeeze(-1)
                zv_i = zv[ii]

                ud = (u[ii] * (zbuf_res / float(Wi))).round().long().clamp(0, zbuf_res - 1)
                vd = (v[ii] * (zbuf_res / float(Hi))).round().long().clamp(0, zbuf_res - 1)
                d_m = mesh_depths[vi, vd, ud]

                vdir = C_all[vi][None, :] - P[ii]
                vdir = vdir / vdir.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                cos_th = (N[ii] * vdir).sum(dim=-1).clamp(min=0.0)

                vis = (d_m > 0.10) & ((zv_i - d_m) <= 0.010) & (cos_th >= 0.18)
                if not torch.any(vis):
                    continue
                ii = ii[vis]
                zv_i = zv_i[vis]
                cos_th = cos_th[vis]

                gx = (u[ii] / float(Wi - 1)) * 2.0 - 1.0
                gy = (v[ii] / float(Hi - 1)) * 2.0 - 1.0
                grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)
                col_s = F.grid_sample(
                    rgb_dil_gpu[vi : vi + 1].float(), grid, mode="bilinear", align_corners=True
                )[0, :, :, 0].T
                alp_e = F.grid_sample(
                    alpha_eroded[vi : vi + 1], grid, mode="bilinear", align_corners=True
                )[0, 0, :, 0]

                good = alp_e >= 0.70
                if not torch.any(good):
                    continue
                ii = ii[good]
                col_s = col_s[good]
                alp_e = alp_e[good]
                cos_th = cos_th[good]
                zv_i = zv_i[good]

                w_px = ((fx / zv_i.clamp(min=0.3)) / 1000.0) ** 2
                w_tot = w_px * (cos_th ** 2) * alp_e

                min_vals, min_slot = top_w[ii].min(dim=1)
                better = w_tot > min_vals
                if torch.any(better):
                    upd_rows = ii[better]
                    slots = min_slot[better]
                    top_w[upd_rows, slots] = w_tot[better]
                    top_rgb[upd_rows, slots] = col_s[better]

            w_sum = top_w.sum(dim=1)
            has_v = w_sum > 1e-8
            if torch.any(has_v):
                blended = (top_w[has_v, :, None] * top_rgb[has_v]).sum(dim=1) / w_sum[has_v, None]
                tex_init[idx_c[has_v]] = blended.clamp(0.0, 1.0)
                seen_mask[idx_c[has_v]] = True

    t_bake = time.perf_counter() - t_bk0

    # Release bake-only GPU buffers before 4K differentiable optimization (< 2.0 GB VRAM peak)
    del g_nrm, mesh_depths, R_all, t_all, C_all
    g_pos_cpu = g_pos.cpu()
    del g_pos
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 4. PyTorch Differentiable Texture Optimization (`L1 + Sobel Edge Loss`, < 3.5 GB VRAM)
    t_opt0 = time.perf_counter()
    n_views = len(poses)
    with torch.no_grad():
        uv_maps_cpu = uv_maps_1k.cpu()
        del uv_maps_1k
        valid_opt_cpu = torch.empty((n_views, zbuf_res, zbuf_res), dtype=torch.bool)
        gt_rgb_cpu = torch.empty((n_views, 3, zbuf_res, zbuf_res), dtype=torch.float32)
        for v0 in range(0, n_views, 6):
            v1 = min(v0 + 6, n_views)
            rgb_b = F.interpolate(rgb_dil_gpu[v0:v1].float(), size=(zbuf_res, zbuf_res), mode="area")
            alp_b = F.interpolate(alpha_eroded[v0:v1], size=(zbuf_res, zbuf_res), mode="area")[:, 0]
            gt_rgb_cpu[v0:v1] = rgb_b.cpu()
            valid_opt_cpu[v0:v1] = (valid_fg_1k[v0:v1] & (alp_b >= 0.85)).cpu()

    del rgb_dil_gpu, alpha_gpu, alpha_eroded, valid_fg_1k
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    img_init_4d = tex_init.view(H, W, 3).permute(2, 0, 1).unsqueeze(0).contiguous()
    del tex_init

    loss_first = 0.0
    loss_last = 0.0
    if diff_opt_steps > 0 and n_views > 0:
        tex_param = img_init_4d.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([tex_param], lr=0.014)
        rng = np.random.default_rng(42)
        batch_v = min(2, n_views)
        non_blk = dev.type == "cuda"

        for step in range(int(diff_opt_steps)):
            v_sel = rng.choice(n_views, size=batch_v, replace=False)
            grid_b = uv_maps_cpu[v_sel].to(dev, non_blocking=non_blk)
            mask_b = valid_opt_cpu[v_sel].to(dev, non_blocking=non_blk).unsqueeze(1)
            tgt_b = gt_rgb_cpu[v_sel].to(dev, non_blocking=non_blk)

            pred_b = F.grid_sample(
                tex_param.expand(batch_v, -1, -1, -1),
                grid_b,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            mask_f = mask_b.float()
            l1_loss = ((pred_b - tgt_b).abs() * mask_f).sum() / mask_f.sum().clamp(min=1.0) / 3.0

            mask_in = (-F.max_pool2d(-mask_f, kernel_size=3, stride=1, padding=1) > 0.99)[
                :, :, 1:-1, 1:-1
            ]
            g_pred = _sobel_grad(pred_b)
            g_tgt = _sobel_grad(tgt_b)
            edge_loss = (
                ((g_pred - g_tgt).abs() * mask_in.float()).sum()
                / mask_in.float().sum().clamp(min=1.0)
                / 6.0
            )
            anchor_loss = F.mse_loss(tex_param, img_init_4d)
            loss = l1_loss + 0.22 * edge_loss + 0.02 * anchor_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                tex_param.clamp_(0.0, 1.0)

            lv = float(loss.item())
            if step == 0:
                loss_first = lv
            loss_last = lv

        img_4d = tex_param.detach().clone()
        del tex_param, opt
    else:
        img_4d = img_init_4d.clone()

    del img_init_4d, uv_maps_cpu, valid_opt_cpu, gt_rgb_cpu
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    t_opt = time.perf_counter() - t_opt0

    # 5. Part-Isolated Crevice Inpainting + 8-px Chart Dilation
    t_inp0 = time.perf_counter()
    with torch.no_grad():
        valid_4d = seen_mask.view(1, 1, H, W)
        cov_4d = g_cov.view(1, 1, H, W)
        pid_4d = g_pid.view(1, 1, H, W)
        n_unseen_init = int((g_cov & (~seen_mask)).sum().item())

        img_4d = img_4d * valid_4d.float()
        k3_rgb = torch.ones((3, 1, 3, 3), dtype=torch.float32, device=dev)
        k3_1 = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=dev)

        unique_pids = [int(x) for x in sorted(np.unique(face_part_yolo4).tolist())]
        for pid_val in unique_pids:
            part_cov = pid_4d == pid_val
            for _ in range(20):
                part_valid = part_cov & valid_4d
                s_rgb = F.conv2d(img_4d * part_valid.float(), k3_rgb, padding=1, groups=3)
                cnt = F.conv2d(part_valid.float(), k3_1, padding=1)
                fill = part_cov & (~valid_4d) & (cnt > 0.5)
                if not torch.any(fill):
                    break
                img_4d = torch.where(fill, s_rgb / cnt.clamp(min=1.0), img_4d)
                valid_4d = valid_4d | fill

        still_unseen = (cov_4d & (~valid_4d)).view(-1)
        n_crevice = int(still_unseen.sum().item())
        if n_crevice > 0:
            flat_img = img_4d[0].permute(1, 2, 0).reshape(-1, 3)
            g_pos_np = g_pos_cpu.numpy()
            for pid_val in unique_pids:
                un_p = torch.nonzero(still_unseen & (g_pid == pid_val), as_tuple=False).squeeze(-1)
                if un_p.numel() == 0:
                    continue
                seen_p = torch.nonzero(seen_mask & (g_pid == pid_val), as_tuple=False).squeeze(-1)
                if seen_p.numel() == 0:
                    seen_p = torch.nonzero(seen_mask, as_tuple=False).squeeze(-1)
                if seen_p.numel() > 0:
                    step_s = max(1, int(seen_p.numel() // 120_000))
                    sub_s = seen_p[::step_s]
                    tree_s = cKDTree(g_pos_np[sub_s.cpu().numpy()])
                    _, nn = tree_s.query(g_pos_np[un_p.cpu().numpy()], k=1, workers=-1)
                    flat_img[un_p] = flat_img[sub_s[torch.from_numpy(nn).to(dev)]]
            img_4d = flat_img.view(H, W, 3).permute(2, 0, 1).unsqueeze(0).contiguous()
            valid_4d = cov_4d.clone()

        # 8-pixel chart dilation so mipmaps never sample dark gutter pixels
        for _ in range(8):
            s_rgb = F.conv2d(img_4d, k3_rgb, padding=1, groups=3)
            cnt = F.conv2d(valid_4d.float(), k3_1, padding=1)
            fill = (~valid_4d) & (cnt > 0.5)
            img_4d = torch.where(fill, s_rgb / cnt.clamp(min=1.0), img_4d)
            valid_4d = valid_4d | fill

        tex_u8 = (
            torch.round(img_4d[0].permute(1, 2, 0).clamp(0.0, 1.0) * 255.0)
            .to(torch.uint8)
            .cpu()
            .numpy()
        )

    del img_4d, g_pos_cpu, g_pid, g_cov, seen_mask, valid_4d, cov_4d, pid_4d
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    t_inpaint = time.perf_counter() - t_inp0

    atlas_png_path = m4_dir / "atlas_4k_srgb.png"
    bgr = cv2.cvtColor(tex_u8, cv2.COLOR_RGB2BGR)
    ok, png_buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError("Failed to encode atlas_4k_srgb.png")
    png_bytes = png_buf.tobytes()
    atlas_png_path.write_bytes(png_bytes)

    # 6. Z-up -> Y-up Conversion + Standing Alignment (y_min == 0.0) + Winding Verification
    t_exp0 = time.perf_counter()
    verts_yup = (uv_verts @ R_ZUP_TO_YUP.T).astype(np.float32)
    normals_yup = _safe_unit_normals_np(uv_normals @ R_ZUP_TO_YUP.T, fallback=(0.0, 1.0, 0.0))
    y_shift = -float(verts_yup[:, 1].min())
    verts_yup[:, 1] = (verts_yup[:, 1].astype(np.float64) + y_shift).astype(np.float32)

    uv_faces, n_flipped_yup, min_dot_yup = _enforce_face_winding(verts_yup, normals_yup, uv_faces)
    if min_dot_yup <= 0.0:
        raise RuntimeError(f"Face winding check failed after Z->Y conversion: min_dot={min_dot_yup}")

    # 7. Export 3 Valid glTF 2.0 .GLB Files sharing identical atlas & UVs
    unified_glb = m4_dir / "planB_paper3_unified.glb"
    yolo4_glb = m4_dir / "planB_paper3_multipart_yolo4.glb"
    fastsam7_glb = m4_dir / "planB_paper3_multipart_fastsam7.glb"

    unified_parts = [
        {
            "part_id": 0,
            "name": "EasternSwordsman_Paper3_Unified",
            "verts": verts_yup,
            "normals": normals_yup,
            "uvs": uv_coords,
            "faces": uv_faces,
        }
    ]
    u_info = _write_glb_from_parts(unified_glb, unified_parts, png_bytes, metallic=0.0, roughness=0.82)
    u_val = _validate_exported_glb(unified_glb, tex_size, u_info["node_names"])

    yolo_pids = [int(x) for x in sorted(np.unique(face_part_yolo4).tolist())]
    yolo_names = _derive_yolo_node_names(yolo_pids, part_meta_yolo4)
    yolo_parts = _build_compacted_part_primitives(
        verts_yup, normals_yup, uv_coords, uv_faces, face_part_yolo4, yolo_pids, yolo_names
    )
    y_info = _write_glb_from_parts(yolo4_glb, yolo_parts, png_bytes, metallic=0.0, roughness=0.82)
    y_val = _validate_exported_glb(yolo4_glb, tex_size, y_info["node_names"])

    fs_pids = [int(x) for x in sorted(np.unique(face_part_fastsam7).tolist())]
    fs_names = _derive_fastsam_node_names(fs_pids, part_meta_fastsam7)
    fs_parts = _build_compacted_part_primitives(
        verts_yup, normals_yup, uv_coords, uv_faces, face_part_fastsam7, fs_pids, fs_names
    )
    f_info = _write_glb_from_parts(fastsam7_glb, fs_parts, png_bytes, metallic=0.0, roughness=0.82)
    f_val = _validate_exported_glb(fastsam7_glb, tex_size, f_info["node_names"])
    t_export = time.perf_counter() - t_exp0

    # 8. Save Canonical UV Mesh Pack NPZ + Report JSON
    uv_pack_npz = m4_dir / "m4_uv_mesh_pack.npz"
    np.savez_compressed(
        uv_pack_npz,
        verts=np.ascontiguousarray(verts_yup, dtype=np.float32),
        normals=np.ascontiguousarray(normals_yup, dtype=np.float32),
        uvs=np.ascontiguousarray(uv_coords, dtype=np.float32),
        faces=np.ascontiguousarray(uv_faces, dtype=np.int32),
        face_crease=np.ascontiguousarray(face_crease, dtype=np.float32),
        face_part_yolo4=np.ascontiguousarray(face_part_yolo4, dtype=np.int32),
        face_part_fastsam7=np.ascontiguousarray(face_part_fastsam7, dtype=np.int32),
        part_meta_yolo4_json=np.array(json.dumps(part_meta_yolo4)),
        part_meta_fastsam7_json=np.array(json.dumps(part_meta_fastsam7)),
        R_zup_to_yup=np.ascontiguousarray(R_ZUP_TO_YUP, dtype=np.float32),
        y_shift=np.array([y_shift], dtype=np.float32),
    )

    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 2)
        if dev.type == "cuda"
        else 0.0
    )

    report = {
        "stage": "Stage M4: Part-Aware xatlas 4K UV + GPU Z-Buffer Top-4 Bake + DiffTex4K + Sloyd GLB Export",
        "device": str(dev),
        "input_m3_npz": str(npz_in_path),
        "peak_vram_mb": peak_vram_mb,
        "timings_s": {
            "xatlas_uv_s": atlas_stats["uv_atlas_time_s"],
            "zbuf_and_gbuf_s": round(t_zbuf, 3),
            "top4_bake_s": round(t_bake, 3),
            "diff_opt_s": round(t_opt, 3),
            "inpaint_and_dilate_s": round(t_inpaint, 3),
            "glb_and_pack_export_s": round(t_export, 3),
            "total_m4_s": round(time.perf_counter() - t_total0, 3),
        },
        "atlas_stats": atlas_stats,
        "bake_stats": {
            "covered_texels": n_cov,
            "coverage_pct": round(100.0 * n_cov / float(H * W), 2),
            "unseen_before_inpaint_pct": round(100.0 * n_unseen_init / max(n_cov, 1), 2),
            "crevice_kdtree_fallback_pct": round(100.0 * n_crevice / max(n_cov, 1), 2),
            "top_k": TOP_K,
            "cos_min": 0.18,
            "alpha_min": 0.70,
            "depth_diff_max_m": 0.010,
        },
        "diff_opt_stats": {
            "steps": int(diff_opt_steps),
            "loss_init": round(loss_first, 5),
            "loss_final": round(loss_last, 5),
        },
        "winding_and_transform": {
            "R_zup_to_yup": R_ZUP_TO_YUP.tolist(),
            "y_shift": round(y_shift, 6),
            "y_min_after": round(float(verts_yup[:, 1].min()), 6),
            "flipped_faces_zup": n_flipped_in,
            "flipped_faces_uv": n_flipped_uv,
            "flipped_faces_yup": n_flipped_yup,
            "min_face_normal_dot": round(min_dot_yup, 6),
        },
        "glb_exports": {
            "unified": {**u_info, "validator": u_val},
            "multipart_yolo4": {**y_info, "validator": y_val},
            "multipart_fastsam7": {**f_info, "validator": f_val},
        },
        "outputs": {
            "m4_dir": str(m4_dir),
            "atlas_png": str(atlas_png_path),
            "unified_glb": str(unified_glb),
            "yolo4_glb": str(yolo4_glb),
            "fastsam7_glb": str(fastsam7_glb),
            "uv_mesh_pack_npz": str(uv_pack_npz),
            "report_json": str(m4_dir / "m4_report.json"),
        },
    }

    report_clean = _sanitize_json(report)
    (m4_dir / "m4_report.json").write_text(
        json.dumps(report_clean, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report_clean


# ---------------------------------------------------------------------------
# Self-Test (2-Part Cube xatlas + Multi-Node & Unified GLB + Strict Sloyd)
# ---------------------------------------------------------------------------

def _make_split_cube(
    center: tuple[float, float, float],
    half: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a 24-vertex, 12-triangle sharp-creased CCW cube."""
    cx, cy, cz = center
    h = float(half)
    # 6 faces: (normal, 4 corners in CCW order looking from outside)
    face_defs = [
        ((0.0, 0.0, 1.0), [(-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h)]),
        ((0.0, 0.0, -1.0), [(-h, h, -h), (h, h, -h), (h, -h, -h), (-h, -h, -h)]),
        ((1.0, 0.0, 0.0), [(h, -h, -h), (h, h, -h), (h, h, h), (h, -h, h)]),
        ((-1.0, 0.0, 0.0), [(-h, h, -h), (-h, -h, -h), (-h, -h, h), (-h, h, h)]),
        ((0.0, 1.0, 0.0), [(h, h, -h), (-h, h, -h), (-h, h, h), (h, h, h)]),
        ((0.0, -1.0, 0.0), [(-h, -h, -h), (h, -h, -h), (h, -h, h), (-h, -h, h)]),
    ]
    verts, norms, faces = [], [], []
    for fi, (n, corners) in enumerate(face_defs):
        base = fi * 4
        for vx, vy, vz in corners:
            verts.append([cx + vx, cy + vy, cz + vz])
            norms.append(list(n))
        faces.append([base, base + 1, base + 2])
        faces.append([base, base + 2, base + 3])
    return (
        np.array(verts, dtype=np.float32),
        np.array(norms, dtype=np.float32),
        np.array(faces, dtype=np.int32),
    )


def _render_synthetic_cube_views(
    verts: np.ndarray,
    faces: np.ndarray,
    face_rgb: np.ndarray,
    img_dir: Path,
    sparse_txt_dir: Path,
    res: int = 256,
) -> None:
    """Render 8 synthetic RGBA views + COLMAP cameras.txt / images.txt using exact pinhole projection."""
    img_dir.mkdir(parents=True, exist_ok=True)
    sparse_txt_dir.mkdir(parents=True, exist_ok=True)

    W = H = int(res)
    fx = fy = float(res) * 1.15
    cx = cy = 0.5 * float(res)

    (sparse_txt_dir / "cameras.txt").write_text(
        f"# Camera list\n1 PINHOLE {W} {H} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}\n",
        encoding="utf-8",
    )

    tri_v = verts[faces]
    tri_fn = np.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0])
    tri_fn /= np.maximum(np.linalg.norm(tri_fn, axis=1, keepdims=True), 1e-12)
    target = verts.mean(axis=0)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    img_lines = ["# Image list"]
    views_cfg = [
        (0.0, 22.0),
        (90.0, 22.0),
        (180.0, 22.0),
        (270.0, 22.0),
        (45.0, -24.0),
        (135.0, -24.0),
        (225.0, -24.0),
        (315.0, -24.0),
    ]

    ys, xs = np.mgrid[0:H, 0:W]
    px_c = xs.astype(np.float32) + 0.5
    py_c = ys.astype(np.float32) + 0.5

    for vi, (az_deg, el_deg) in enumerate(views_cfg):
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        C = target + 2.8 * np.array(
            [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
            dtype=np.float64,
        )
        fwd = (target - C)
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd], axis=0)
        t = -R @ C

        # Rotation matrix -> COLMAP quaternion (qw, qx, qy, qz)
        tr = float(np.trace(R))
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            qw = 0.25 * s
            qx = (R[2, 1] - R[1, 2]) / s
            qy = (R[0, 2] - R[2, 0]) / s
            qz = (R[1, 0] - R[0, 1]) / s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            qw = (R[2, 1] - R[1, 2]) / s
            qx = 0.25 * s
            qy = (R[0, 1] + R[1, 0]) / s
            qz = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            qw = (R[0, 2] - R[2, 0]) / s
            qx = (R[0, 1] + R[1, 0]) / s
            qy = 0.25 * s
            qz = (R[1, 2] + R[2, 1]) / s
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            qw = (R[1, 0] - R[0, 1]) / s
            qx = (R[0, 2] + R[2, 0]) / s
            qy = (R[1, 2] + R[2, 1]) / s
            qz = 0.25 * s

        name = f"syn_view_{vi:02d}.png"
        img_lines.append(f"{vi + 1} {qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f} {t[0]:.10f} {t[1]:.10f} {t[2]:.10f} 1 {name}")
        img_lines.append("")

        p_cam = verts @ R.astype(np.float32).T + t.astype(np.float32)[None, :]
        zv = p_cam[:, 2]
        u = fx * (p_cam[:, 0] / zv) + cx
        v = fy * (p_cam[:, 1] / zv) + cy

        zbuf = np.full((H, W), np.inf, dtype=np.float32)
        rgba = np.zeros((H, W, 4), dtype=np.uint8)
        for fi, f in enumerate(faces):
            ax, ay = u[f[0]], v[f[0]]
            bx, by = u[f[1]], v[f[1]]
            cx_v, cy_v = u[f[2]], v[f[2]]
            den = (bx - ax) * (cy_v - ay) - (cx_v - ax) * (by - ay)
            if abs(den) < 1e-8:
                continue
            w1 = ((px_c - ax) * (cy_v - ay) - (cx_v - ax) * (py_c - ay)) / den
            w2 = ((bx - ax) * (py_c - ay) - (px_c - ax) * (by - ay)) / den
            w0 = 1.0 - w1 - w2
            ins = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(ins):
                continue
            z_p = 1.0 / (w0[ins] / zv[f[0]] + w1[ins] / zv[f[1]] + w2[ins] / zv[f[2]])
            yy, xx = np.nonzero(ins)
            closer = z_p < zbuf[yy, xx]
            if np.any(closer):
                yc, xc = yy[closer], xx[closer]
                zbuf[yc, xc] = z_p[closer]
                # Bright vibrant RGB with mild spatial modulation so Sobel gradient is rich
                base_c = face_rgb[fi]
                shade = 0.85 + 0.15 * np.sin(0.15 * xc + 0.15 * yc)
                col_u8 = np.clip(np.round(base_c[None, :] * shade[:, None] * 255.0), 0, 255).astype(np.uint8)
                rgba[yc, xc, :3] = col_u8
                rgba[yc, xc, 3] = 255

        bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        cv2.imwrite(str(img_dir / name), bgra)

    (sparse_txt_dir / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")


def _run_self_test(device: str = "cuda", tex_size: int = 512, diff_steps: int = 12) -> dict[str, Any]:
    """Run synthetic 2-part cube xatlas + GPU bake + diff opt + unified & multi-node GLB strict test."""
    t0 = time.perf_counter()
    v1, n1, f1 = _make_split_cube(center=(0.0, 0.0, 0.35), half=0.35)
    v2, n2, f2 = _make_split_cube(center=(1.05, 0.15, 0.28), half=0.28)

    v_split = np.vstack([v1, v2]).astype(np.float32)
    n_split = np.vstack([n1, n2]).astype(np.float32)
    f_split = np.vstack([f1, f2 + len(v1)]).astype(np.int32)
    n_f = len(f_split)

    face_crease = np.ones((n_f,), dtype=np.float32)
    face_part_yolo4 = np.concatenate(
        [np.ones((len(f1),), dtype=np.int32), np.full((len(f2),), 2, dtype=np.int32)]
    )
    # 3-part FastSAM partition (split cube 2 top/bottom vs sides) to exercise separate grouping
    face_part_fastsam7 = np.concatenate(
        [
            np.ones((len(f1),), dtype=np.int32),
            np.full((4,), 2, dtype=np.int32),
            np.full((len(f2) - 4,), 3, dtype=np.int32),
        ]
    )

    part_meta_yolo4 = [
        {"object_id": 1, "display_name": "Obj_1 (person)", "auto_tag": "person"},
        {"object_id": 2, "display_name": "Obj_2 (bench)", "auto_tag": "bench"},
    ]
    part_meta_fastsam7 = [
        {"object_id": 1, "display_name": "Obj_1 (auto_3d)", "auto_tag": "auto_3d"},
        {"object_id": 2, "display_name": "Obj_2 (auto_3d)", "auto_tag": "auto_3d"},
        {"object_id": 3, "display_name": "Obj_3 (auto_3d)", "auto_tag": "auto_3d"},
    ]

    face_rgb = np.vstack(
        [
            np.tile(np.array([[0.22, 0.62, 0.94]], dtype=np.float32), (len(f1), 1)),
            np.tile(np.array([[0.94, 0.56, 0.18]], dtype=np.float32), (len(f2), 1)),
        ]
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        m3_dir = tmp / "m3_paper3_mesh"
        m3_dir.mkdir(parents=True, exist_ok=True)
        m3_npz = m3_dir / "m3_mesh_before_after.npz"
        np.savez_compressed(
            m3_npz,
            v_split=v_split,
            n_split=n_split,
            f_split=f_split,
            face_crease=face_crease,
            face_part_yolo4=face_part_yolo4,
            face_part_fastsam7=face_part_fastsam7,
            part_meta_yolo4_json=np.array(json.dumps(part_meta_yolo4)),
            part_meta_fastsam7_json=np.array(json.dumps(part_meta_fastsam7)),
        )

        img_dir = tmp / "clean_images"
        sparse_dir = tmp / "sparse_txt" / "0"
        _render_synthetic_cube_views(v_split, f_split, face_rgb, img_dir, sparse_dir, res=256)

        rep = run_stage_m4(
            out_dir=tmp,
            device=device,
            tex_size=tex_size,
            diff_opt_steps=diff_steps,
            m3_npz_path=m3_npz,
            img_dir=img_dir,
            sparse_txt_dir=sparse_dir,
        )

        dens = rep["atlas_stats"]["per_yolo_part_density"]
        ratio_uv = dens["1"]["uv_per_m2"] / max(dens["2"]["uv_per_m2"], 1e-6)
        assert ratio_uv > 1.10, f"Expected person uv_weight=1.25 > part 2, got ratio={ratio_uv:.3f}"
        assert rep["winding_and_transform"]["y_min_after"] == 0.0
        assert rep["winding_and_transform"]["min_face_normal_dot"] > 0.99

        with np.load(rep["outputs"]["uv_mesh_pack_npz"], allow_pickle=False) as pack:
            req_keys = {
                "verts",
                "normals",
                "uvs",
                "faces",
                "face_crease",
                "face_part_yolo4",
                "face_part_fastsam7",
                "part_meta_yolo4_json",
                "part_meta_fastsam7_json",
                "R_zup_to_yup",
                "y_shift",
            }
            assert req_keys.issubset(pack.files), f"Missing NPZ keys: {req_keys - set(pack.files)}"
            assert float(pack["uvs"].min()) >= 0.0005 and float(pack["uvs"].max()) <= 0.9995

        for k in ("unified", "multipart_yolo4", "multipart_fastsam7"):
            assert rep["glb_exports"][k]["validator"]["valid"] is True

        return {
            "status": "PASS",
            "self_test_time_s": round(time.perf_counter() - t0, 3),
            "uv_weight_ratio_p1_vs_p2": round(ratio_uv, 4),
            "report_summary": {
                "device": rep["device"],
                "peak_vram_mb": rep["peak_vram_mb"],
                "atlas_stats": rep["atlas_stats"],
                "bake_stats": rep["bake_stats"],
                "diff_opt_stats": rep["diff_opt_stats"],
                "glb_nodes": {
                    k: rep["glb_exports"][k]["node_names"]
                    for k in ("unified", "multipart_yolo4", "multipart_fastsam7")
                },
                "glb_valid": {
                    k: rep["glb_exports"][k]["validator"]["valid"]
                    for k in ("unified", "multipart_yolo4", "multipart_fastsam7")
                },
            },
        }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage M4: Part-Aware xatlas 4K UV + DiffTex4K + Sloyd/Multi-Node GLB Export"
    )
    parser.add_argument("--out-dir", type=Path, help="Stage 5 root output directory containing M3 NPZ")
    parser.add_argument("--tex-size", type=int, default=4096, help="UV atlas PNG resolution (default: 4096)")
    parser.add_argument("--diff-steps", type=int, default=80, help="Differentiable texture opt steps (default: 80)")
    parser.add_argument("--device", type=str, default="cuda", help="PyTorch device (default: cuda)")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic 2-part cube verification")
    args = parser.parse_args()

    if args.self_test:
        res = _run_self_test(
            device=args.device,
            tex_size=args.tex_size if args.tex_size != 4096 else 512,
            diff_steps=args.diff_steps if args.diff_steps != 80 else 12,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.out_dir is None:
        parser.error("--out-dir is required unless --self-test is specified")

    rep = run_stage_m4(
        out_dir=args.out_dir,
        device=args.device,
        tex_size=args.tex_size,
        diff_opt_steps=args.diff_steps,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
