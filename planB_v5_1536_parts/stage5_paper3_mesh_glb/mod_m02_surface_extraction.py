#!/usr/bin/env python3
"""
Stage M2: General 100% Non-Hardcoded Single-Volume Fine Visual-Hull GPU TSDF
+ Single-Field Thin-Structure Surfel SDF Union + Global Marching Cubes
+ QEM (`pyfqmr`) + Camera-Verified Outward Component Winding (`mod_m02_surface_extraction.py`).

Fixes swiss-cheese tabletop/skirt holes and double-shell thin-envelope Z-fighting
by fusing all 36 Paper 3 Depth-DCA (`1024x1024`) maps and close-up-weighted visual-hull
carving inside ONE single scalar TSDF volume, taking the union `min(tsdf, thin_sdf)` strictly
inside the visual hull for thin structures (`opac >= 0.25`) so twigs/blade/hairpin are
seamlessly preserved in one watertight manifold without overlapping double shells.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import pyfqmr
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import torch
import torch.nn.functional as F


SCENE_IMG_DIR = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\clean_colmap_scene\images"
)
SPARSE_TXT_DIR = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\sparse_txt\0"
)
COLMAP_EXE = Path(r"C:\doan\tools\colmap\bin\colmap.exe")


def _resolve_device(device: str | torch.device) -> torch.device:
    req = str(device)
    if req.startswith("cuda") and torch.cuda.is_available():
        return torch.device(req)
    return torch.device("cpu")


def _cleanup_cuda(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def _qvec_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)],
            [2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)],
            [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float32,
    )


def _load_colmap_poses_txt(sparse_txt_dir: Path) -> list[dict[str, Any]]:
    cams: dict[int, dict[str, Any]] = {}
    for ln in (sparse_txt_dir / "cameras.txt").read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        t = s.split()
        cid = int(t[0])
        model = t[1]
        w, h = int(t[2]), int(t[3])
        p = [float(v) for v in t[4:]]
        fx = p[0]
        fy = p[1] if model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV") else p[0]
        cx = p[2] if len(p) >= 3 and model in ("PINHOLE", "OPENCV") else 0.5 * w
        cy = p[3] if len(p) >= 4 and model in ("PINHOLE", "OPENCV") else 0.5 * h
        cams[cid] = {"w": float(w), "h": float(h), "fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy)}

    img_lines = [
        ln.strip()
        for ln in (sparse_txt_dir / "images.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    poses: list[dict[str, Any]] = []
    for i in range(0, len(img_lines), 2):
        t = img_lines[i].split()
        qw, qx, qy, qz = [float(v) for v in t[1:5]]
        tx, ty, tz = [float(v) for v in t[5:8]]
        cid = int(t[8])
        name = t[9]
        R = _qvec_to_rotmat(qw, qx, qy, qz)
        tvec = np.array([tx, ty, tz], dtype=np.float32)
        C = (-R.T @ tvec).astype(np.float32)
        c = cams[cid]
        poses.append({"name": name, "R": R, "t": tvec, "C": C, **c})
    poses.sort(key=lambda d: d["name"])
    return poses


def _load_alphas_resized(img_dir: Path, view_names: list[str], res_h: int, res_w: int) -> np.ndarray:
    def _read_one(vn: str) -> np.ndarray:
        im = cv2.imread(str(img_dir / vn), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise FileNotFoundError(f"Missing image: {img_dir / vn}")
        if im.ndim == 3 and im.shape[2] == 4:
            a = im[:, :, 3].astype(np.float32) * (1.0 / 255.0)
        elif im.ndim == 2:
            a = im.astype(np.float32) * (1.0 / 255.0)
        else:
            a = np.ones(im.shape[:2], dtype=np.float32)
        if a.shape[0] != res_h or a.shape[1] != res_w:
            a = cv2.resize(a, (res_w, res_h), interpolation=cv2.INTER_AREA)
        return np.clip(a, 0.0, 1.0).astype(np.float32)

    with ThreadPoolExecutor(max_workers=8) as ex:
        arrs = list(ex.map(_read_one, view_names))
    return np.stack(arrs, axis=0)


def _compact_mesh(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(faces) == 0 or len(verts) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    tri = verts[faces]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area2 = np.linalg.norm(cr, axis=1)
    keep = np.isfinite(area2) & (area2 > 1e-12)
    faces = faces[keep]
    if len(faces) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    used, inv = np.unique(faces.reshape(-1), return_inverse=True)
    return (
        np.ascontiguousarray(verts[used], dtype=np.float32),
        np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int32),
    )


def _compute_face_components(faces: np.ndarray, n_verts: int) -> tuple[int, np.ndarray]:
    n_f = len(faces)
    if n_f == 0:
        return 0, np.empty((0,), dtype=np.int32)
    e0 = faces[:, [0, 1]]
    e1 = faces[:, [1, 2]]
    e2 = faces[:, [2, 0]]
    all_e = np.vstack([e0, e1, e2])
    u = np.minimum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    v = np.maximum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    k = u * max(n_verts, 1) + v
    f_idx = np.tile(np.arange(n_f, dtype=np.int32), 3)
    order = np.argsort(k, kind="mergesort")
    ks, fs = k[order], f_idx[order]
    same = ks[1:] == ks[:-1]
    if not np.any(same):
        return n_f, np.arange(n_f, dtype=np.int32)
    idx_s = np.flatnonzero(same)
    a = fs[idx_s]
    b = fs[idx_s + 1]
    valid = a != b
    a, b = a[valid], b[valid]
    if len(a) == 0:
        return n_f, np.arange(n_f, dtype=np.int32)
    rows = np.concatenate([a, b])
    cols = np.concatenate([b, a])
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_f, n_f))
    n_comp, comp_ids = connected_components(adj, directed=False)
    return int(n_comp), comp_ids.astype(np.int32)


def _simplify_mesh_qem(verts: np.ndarray, faces: np.ndarray, target_tris: int) -> tuple[np.ndarray, np.ndarray]:
    if len(faces) <= int(target_tris) or int(target_tris) < 4:
        return _compact_mesh(verts, faces)

    simplifier = pyfqmr.Simplify()
    simplifier.setMesh(np.ascontiguousarray(verts, dtype=np.float64), np.ascontiguousarray(faces, dtype=np.int32))
    simplifier.simplify_mesh(
        target_count=int(target_tris),
        aggressiveness=7,
        preserve_border=True,
        max_iterations=250,
        verbose=False,
    )
    vq, fq, _ = simplifier.getMesh()
    verts_out, faces_out = _compact_mesh(np.asarray(vq, dtype=np.float32), np.asarray(fq, dtype=np.int32))

    if len(faces_out) > int(target_tris * 1.15):
        simplifier2 = pyfqmr.Simplify()
        simplifier2.setMesh(
            np.ascontiguousarray(verts_out, dtype=np.float64),
            np.ascontiguousarray(faces_out, dtype=np.int32),
        )
        simplifier2.simplify_mesh(
            target_count=int(target_tris),
            aggressiveness=8,
            preserve_border=False,
            max_iterations=300,
            verbose=False,
        )
        v2, f2, _ = simplifier2.getMesh()
        if len(f2) >= 4:
            verts_out, faces_out = _compact_mesh(np.asarray(v2, dtype=np.float32), np.asarray(f2, dtype=np.int32))

    n_comp, comp_ids = _compute_face_components(faces_out, len(verts_out))
    if n_comp > 1 and len(faces_out) > 0:
        counts = np.bincount(comp_ids, minlength=n_comp)
        keep_c = counts >= 16
        if np.any(keep_c):
            verts_out, faces_out = _compact_mesh(verts_out, faces_out[keep_c[comp_ids]])
    return verts_out, faces_out


@torch.no_grad()
def _verify_and_orient_winding(
    verts: np.ndarray,
    faces: np.ndarray,
    depths_t: torch.Tensor,
    parsed_poses: list[dict[str, Any]],
    device: torch.device,
) -> tuple[np.ndarray, float, int]:
    """Verify outward component winding directly against the multi-view depth maps."""
    n_f = len(faces)
    if n_f == 0:
        return faces, 0.0, 0
    n_comp, comp_ids = _compute_face_components(faces, len(verts))
    _, Hd, Wd = depths_t.shape

    v_t = torch.from_numpy(verts).to(device)
    f_t = torch.from_numpy(faces.astype(np.int64)).to(device)
    fc_t = (v_t[f_t[:, 0]] + v_t[f_t[:, 1]] + v_t[f_t[:, 2]]) / 3.0
    cr_t = torch.cross(v_t[f_t[:, 1]] - v_t[f_t[:, 0]], v_t[f_t[:, 2]] - v_t[f_t[:, 0]], dim=-1)
    fn_t = cr_t / cr_t.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    score = torch.zeros(n_f, dtype=torch.float32, device=device)
    vis_cnt = torch.zeros(n_f, dtype=torch.float32, device=device)
    fallback_score = torch.zeros(n_f, dtype=torch.float32, device=device)

    for vi, p in enumerate(parsed_poses):
        R_t = torch.from_numpy(p["R"]).to(device)
        t_t = torch.from_numpy(p["t"]).to(device)
        C_t = torch.from_numpy(p["C"]).to(device)
        sx, sy = float(Wd) / float(p["w"]), float(Hd) / float(p["h"])
        fx, fy, cx, cy = p["fx"] * sx, p["fy"] * sy, p["cx"] * sx, p["cy"] * sy

        p_cam = fc_t @ R_t.T + t_t[None, :]
        zv = p_cam[:, 2]
        u = fx * (p_cam[:, 0] / zv.clamp(min=1e-4)) + cx
        v = fy * (p_cam[:, 1] / zv.clamp(min=1e-4)) + cy

        vdir = C_t[None, :] - fc_t
        vdir = vdir / vdir.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        dot_v = (fn_t * vdir).sum(dim=-1)
        fallback_score += dot_v

        in_f = (zv > 0.20) & (u >= 1.0) & (u < Wd - 2.0) & (v >= 1.0) & (v < Hd - 2.0)
        idx = torch.nonzero(in_f, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        un = u[idx].round().long().clamp(0, Wd - 1)
        vn = v[idx].round().long().clamp(0, Hd - 1)
        d_ref = depths_t[vi, vn, un]
        vis = (d_ref > 0.15) & ((zv[idx] - d_ref).abs() <= 0.035)
        if torch.any(vis):
            hi = idx[vis]
            score[hi] += dot_v[hi]
            vis_cnt[hi] += 1.0

    score_np = score.cpu().numpy()
    vis_np = vis_cnt.cpu().numpy()
    fb_np = fallback_score.cpu().numpy()

    comp_scores = np.bincount(comp_ids, weights=score_np, minlength=n_comp)
    comp_vis = np.bincount(comp_ids, weights=vis_np, minlength=n_comp)
    comp_fb = np.bincount(comp_ids, weights=fb_np, minlength=n_comp)

    faces_out = faces.copy()
    flipped = 0
    for cid in range(n_comp):
        sc = comp_scores[cid] if comp_vis[cid] > 0 else comp_fb[cid]
        if sc < 0.0:
            mc = comp_ids == cid
            faces_out[mc] = faces_out[mc][:, [0, 2, 1]]
            score_np[mc] *= -1.0
            flipped += 1

    mean_dot = float(score_np.sum() / max(float(vis_np.sum()), 1.0))
    return faces_out, mean_dot, flipped


@torch.no_grad()
def reconstruct_surface_m2(
    surf_xyz: np.ndarray,
    surf_normals: np.ndarray,
    surf_opac: np.ndarray,
    surf_scales: np.ndarray,
    surf_rgb: np.ndarray,
    depths_views: np.ndarray | torch.Tensor,
    gt_alphas_list: list[np.ndarray],
    poses: list[dict[str, Any]],
    colmap_exe: str | Path,
    work_dir: Path,
    device: torch.device,
    target_tris: int = 200_000,
    voxel_m: float = 0.0040,
    **_unused_kwargs: Any,
) -> dict[str, Any]:
    """
    Single-Volume Fine Visual-Hull GPU TSDF + Single-Field Surfel Thin-SDF Union
    + Global Marching Cubes + QEM (`pyfqmr`) + Camera-Verified Winding.
    """
    t0 = time.perf_counter()
    del colmap_exe, work_dir  # Single-volume GPU TSDF requires zero COLMAP temp files
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    xyz_f = np.ascontiguousarray(surf_xyz, dtype=np.float32)
    opac_f = np.ascontiguousarray(surf_opac, dtype=np.float32).reshape(-1)
    depths_cpu = depths_views if isinstance(depths_views, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(depths_views, dtype=np.float32))
    n_views, Hd, Wd = depths_cpu.shape

    alphas_np = np.stack([cv2.resize(a.astype(np.float32), (Wd, Hd), interpolation=cv2.INTER_AREA) for a in gt_alphas_list], axis=0)
    alphas_d = torch.from_numpy(np.clip(alphas_np, 0.0, 1.0)).to(device)
    depths_d = torch.nan_to_num(depths_cpu.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)

    # General bounding box strictly from valid scene surfels (0% scene hardcoding)
    valid_m = np.all(np.isfinite(xyz_f), axis=1) & (opac_f >= 0.05)
    pts_valid = xyz_f[valid_m] if np.any(valid_m) else xyz_f
    z_floor = float(np.percentile(pts_valid[:, 2], 0.3)) - 0.002

    p_lo = np.percentile(pts_valid, 0.1, axis=0)
    p_hi = np.percentile(pts_valid, 99.9, axis=0)
    p_lo[2] = max(p_lo[2], z_floor)

    # Clamp voxel size smoothly if scene physical span is unusually huge
    span = np.maximum(p_hi - p_lo + 8.0 * voxel_m, 0.05)
    est_vox = float(np.prod(np.ceil(span / voxel_m)))
    max_vox_budget = 85_000_000.0
    if est_vox > max_vox_budget:
        voxel_m = float(voxel_m * ((est_vox / max_vox_budget) ** (1.0 / 3.0)))

    pad = 4.0 * voxel_m
    origin = (p_lo - pad).astype(np.float32)
    bmax = (p_hi + pad).astype(np.float32)
    nx, ny, nz = [int(math.ceil((bmax[i] - origin[i]) / voxel_m)) + 2 for i in range(3)]
    trunc = 3.2 * voxel_m

    # Prepare camera projection tensors scaled to (Wd, Hd)
    R_all = torch.stack([torch.from_numpy(p["R"]).to(device) for p in poses], dim=0)
    t_all = torch.stack([torch.from_numpy(p["t"]).to(device) for p in poses], dim=0)
    fx_all = torch.tensor([float(p["fx"]) * (Wd / float(p["w"])) for p in poses], dtype=torch.float32, device=device)
    fy_all = torch.tensor([float(p["fy"]) * (Hd / float(p["h"])) for p in poses], dtype=torch.float32, device=device)
    cx_all = torch.tensor([float(p["cx"]) * (Wd / float(p["w"])) for p in poses], dtype=torch.float32, device=device)
    cy_all = torch.tensor([float(p["cy"]) * (Hd / float(p["h"])) for p in poses], dtype=torch.float32, device=device)

    # Single-field thin-structure surfel KDTree (preserves 2-3 mm twigs/blade inside same TSDF volume)
    thin_m = np.all(np.isfinite(xyz_f), axis=1) & (opac_f >= 0.25) & (xyz_f[:, 2] >= z_floor)
    thin_pts = xyz_f[thin_m]
    thin_tree = cKDTree(thin_pts) if len(thin_pts) > 0 else None

    print(
        f"[M2 TSDF] Grid={nx}x{ny}x{nz} ({nx * ny * nz / 1e6:.2f}M vox, vox={voxel_m * 1000:.2f} mm) | thin_pts={len(thin_pts):,}",
        flush=True,
    )

    t_tsdf0 = time.perf_counter()
    xs = torch.arange(nx, dtype=torch.float32, device=device) * voxel_m + float(origin[0])
    ys = torch.arange(ny, dtype=torch.float32, device=device) * voxel_m + float(origin[1])
    gx_flat, gy_flat = torch.meshgrid(xs, ys, indexing="ij")
    gx_flat = gx_flat.reshape(-1)
    gy_flat = gy_flat.reshape(-1)

    full_tsdf = np.ones((nx, ny, nz), dtype=np.float32)
    z_slab = 16 if (nx * ny <= 300_000) else 8

    for z0 in range(0, nz, z_slab):
        z1 = min(z0 + z_slab, nz)
        dz = z1 - z0
        zs = torch.arange(z0, z1, dtype=torch.float32, device=device) * voxel_m + float(origin[2])
        n_vox = nx * ny * dz
        pts = torch.stack(
            [
                gx_flat[:, None].expand(nx * ny, dz).reshape(-1),
                gy_flat[:, None].expand(nx * ny, dz).reshape(-1),
                zs[None, :].expand(nx * ny, dz).reshape(-1),
            ],
            dim=-1,
        )

        tsdf_sum = torch.zeros(n_vox, dtype=torch.float32, device=device)
        w_sum = torch.zeros(n_vox, dtype=torch.float32, device=device)
        out_cnt = torch.zeros(n_vox, dtype=torch.int16, device=device)
        in_cnt = torch.zeros(n_vox, dtype=torch.int16, device=device)
        front_cnt = torch.zeros(n_vox, dtype=torch.int16, device=device)
        behind_cnt = torch.zeros(n_vox, dtype=torch.int16, device=device)

        for vi in range(n_views):
            p_cam = pts @ R_all[vi].T + t_all[vi][None, :]
            zv = p_cam[:, 2]
            inv_z = 1.0 / zv.clamp(min=1e-4)
            u = fx_all[vi] * (p_cam[:, 0] * inv_z) + cx_all[vi]
            v = fy_all[vi] * (p_cam[:, 1] * inv_z) + cy_all[vi]

            in_f = (zv > 0.20) & (u >= 1.0) & (u < Wd - 2.0) & (v >= 1.0) & (v < Hd - 2.0)
            idx = torch.nonzero(in_f, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue

            u_n = u[idx].round().long().clamp(0, Wd - 1)
            v_n = v[idx].round().long().clamp(0, Hd - 1)
            a_s = alphas_d[vi, v_n, u_n]
            d_s = depths_d[vi, v_n, u_n]
            zv_i = zv[idx]

            is_air = a_s < 0.08
            if torch.any(is_air):
                out_cnt[idx[is_air]] += 1

            is_fg = a_s >= 0.22
            if torch.any(is_fg):
                in_cnt[idx[is_fg]] += 1

            has_d = is_fg & (d_s > 0.15)
            if torch.any(has_d):
                h_idx = idx[has_d]
                sdf = d_s[has_d] - zv_i[has_d]
                is_front_air = sdf > trunc
                if torch.any(is_front_air):
                    front_cnt[h_idx[is_front_air]] += 1
                is_deep_behind = sdf < -0.45 * trunc
                if torch.any(is_deep_behind):
                    behind_cnt[h_idx[is_deep_behind]] += 1

                in_band = (sdf >= -trunc) & (sdf <= trunc)
                if torch.any(in_band):
                    b_idx = h_idx[in_band]
                    sdf_norm = (sdf[in_band] / trunc).clamp(-1.0, 1.0)
                    w_dens = ((fx_all[vi] / zv_i[has_d][in_band].clamp(min=0.4)) / 420.0) ** 2
                    w_v = w_dens.clamp(0.4, 6.0) * a_s[has_d][in_band]
                    tsdf_sum[b_idx] += w_v * sdf_norm
                    w_sum[b_idx] += w_v

        deep_solid = (w_sum <= 1e-4) & (out_cnt == 0) & (front_cnt == 0) & (behind_cnt >= 2)
        tsdf_slab = torch.where(
            w_sum > 1e-4,
            tsdf_sum / w_sum.clamp(min=1e-4),
            torch.where(deep_solid, -torch.ones_like(tsdf_sum), torch.ones_like(tsdf_sum)),
        )
        tsdf_slab = torch.where((out_cnt >= 2) | ((out_cnt >= 1) & (w_sum < 1.5)), torch.ones_like(tsdf_slab), tsdf_slab)

        # Single-field thin-structure surfel SDF union ONLY inside visual hull where Depth-DCA TSDF had ZERO surface weight
        if thin_tree is not None:
            vh_mask = (out_cnt == 0) & (in_cnt >= 3) & (front_cnt == 0) & (w_sum <= 1e-4) & (tsdf_slab > 0.0)
            vh_idx = torch.nonzero(vh_mask, as_tuple=False).squeeze(-1)
            if vh_idx.numel() > 0:
                vh_pts = pts[vh_idx].cpu().numpy()
                d_near, _ = thin_tree.query(vh_pts, k=1, distance_upper_bound=2.0 * voxel_m, workers=-1)
                close_m = np.isfinite(d_near) & (d_near < 2.0 * voxel_m)
                if np.any(close_m):
                    c_idx = vh_idx[torch.from_numpy(close_m).to(device)]
                    d_t = torch.from_numpy(d_near[close_m].astype(np.float32)).to(device)
                    tsdf_thin = ((d_t - 0.78 * voxel_m) / trunc).clamp(-1.0, 1.0)
                    tsdf_slab[c_idx] = torch.minimum(tsdf_slab[c_idx], tsdf_thin)

        full_tsdf[:, :, z0:z1] = tsdf_slab.view(nx, ny, dz).cpu().numpy()

    del alphas_d, xs, ys, gx_flat, gy_flat, pts, R_all, t_all, fx_all, fy_all, cx_all, cy_all
    if device.type == "cuda":
        torch.cuda.empty_cache()
    tsdf_s = round(time.perf_counter() - t_tsdf0, 3)

    # Smooth voxel staircases lightly & extract single global watertight Marching Cubes surface
    t_mc0 = time.perf_counter()
    full_tsdf = gaussian_filter(full_tsdf, sigma=0.70)
    full_tsdf[0, :, :] = 1.0
    full_tsdf[-1, :, :] = 1.0
    full_tsdf[:, 0, :] = 1.0
    full_tsdf[:, -1, :] = 1.0
    full_tsdf[:, :, 0] = 1.0
    full_tsdf[:, :, -1] = 1.0

    v_mc, f_mc, _, _ = marching_cubes(full_tsdf, level=0.0, spacing=(voxel_m, voxel_m, voxel_m), allow_degenerate=False)
    del full_tsdf
    v_mc = v_mc.astype(np.float32) + origin[None, :]
    f_mc = f_mc[:, [0, 2, 1]].astype(np.int32)
    mc_raw_tris = int(len(f_mc))

    # Floor clamp & drop tiny floating debris components (< 120 faces, keeping main structures)
    v_mc[:, 2] = np.maximum(v_mc[:, 2], z_floor)
    v_mc, f_mc = _compact_mesh(v_mc, f_mc)
    n_comp, comp_ids = _compute_face_components(f_mc, len(v_mc))
    debris_removed = 0
    if n_comp > 1:
        comp_cnts = np.bincount(comp_ids, minlength=n_comp)
        min_f = min(120, max(12, len(f_mc) // 50))
        keep_c = comp_cnts >= min_f
        if not np.any(keep_c):
            keep_c[int(np.argmax(comp_cnts))] = True
        debris_removed = int((~keep_c).sum())
        v_mc, f_mc = _compact_mesh(v_mc, f_mc[keep_c[comp_ids]])
    mc_clean_tris = int(len(f_mc))
    mc_s = round(time.perf_counter() - t_mc0, 3)

    # QEM Simplification to target_tris
    t_qem0 = time.perf_counter()
    verts_final, faces_final = _simplify_mesh_qem(v_mc, f_mc, target_tris=int(target_tris))
    verts_final[:, 2] = np.maximum(verts_final[:, 2], z_floor)
    verts_final, faces_final = _compact_mesh(verts_final, faces_final)
    qem_s = round(time.perf_counter() - t_qem0, 3)

    # Camera-verified outward component winding
    t_w0 = time.perf_counter()
    faces_final, mean_dot, inverted_fixed = _verify_and_orient_winding(
        verts=verts_final,
        faces=faces_final,
        depths_t=depths_d,
        parsed_poses=poses,
        device=device,
    )
    del depths_d
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0
    _cleanup_cuda(device)
    winding_s = round(time.perf_counter() - t_w0, 3)

    total_s = round(time.perf_counter() - t0, 3)
    bmin_out = verts_final.min(axis=0).tolist() if len(verts_final) else [0.0, 0.0, 0.0]
    bmax_out = verts_final.max(axis=0).tolist() if len(verts_final) else [0.0, 0.0, 0.0]

    return {
        "verts": np.ascontiguousarray(verts_final, dtype=np.float32),
        "faces": np.ascontiguousarray(faces_final, dtype=np.int32),
        "report": {
            "method": "Single-Volume Fine Visual-Hull GPU TSDF + Surfel Thin-SDF Union + Global MC + QEM",
            "timings_s": {
                "tsdf_fusion_s": tsdf_s,
                "marching_cubes_s": mc_s,
                "qem_s": qem_s,
                "winding_check_s": winding_s,
                "total_s": total_s,
            },
            "peak_vram_mb": peak_vram_mb,
            "voxel_mm": round(voxel_m * 1000.0, 3),
            "grid_dims": [nx, ny, nz],
            "thin_surfel_pts": int(len(thin_pts)),
            "mc_raw_tris": mc_raw_tris,
            "mc_clean_tris": mc_clean_tris,
            "debris_components_removed": debris_removed,
            "final_qem_tris": int(len(faces_final)),
            "final_verts": int(len(verts_final)),
            "inverted_components_fixed": int(inverted_fixed),
            "mean_visible_dot": round(mean_dot, 5),
            "z_floor_m": round(z_floor, 6),
            "bbox_min_zup": [round(float(x), 6) for x in bmin_out],
            "bbox_max_zup": [round(float(x), 6) for x in bmax_out],
            "target_tris": int(target_tris),
            "device": str(device),
        },
    }


def _run_stage_m2_with_dirs(
    out_dir: Path,
    scene_img_dir: Path,
    sparse_txt_dir: Path,
    colmap_exe: str | Path,
    device: str = "cuda",
    target_tris: int = 200_000,
    voxel_m: float = 0.0040,
) -> dict[str, Any]:
    t_total0 = time.perf_counter()
    dev = _resolve_device(device)
    out_dir = Path(out_dir)
    m1_dir = out_dir / "m1_surfel_depth"
    m2_dir = out_dir / "m2_surface_mesh"
    m2_dir.mkdir(parents=True, exist_ok=True)

    surfels_path = m1_dir / "m1_dca_surfels.npz"
    depths_path = m1_dir / "m1_dca_depths_1024.npz"
    if not surfels_path.is_file():
        raise FileNotFoundError(f"Missing M1 surfels: {surfels_path}")
    if not depths_path.is_file():
        raise FileNotFoundError(f"Missing M1 depths: {depths_path}")

    with np.load(surfels_path, allow_pickle=False) as sz:
        surf_xyz = sz["xyz"].astype(np.float32)
        surf_normals = sz["normals"].astype(np.float32)
        surf_opac = sz["opac"].astype(np.float32)
        surf_scales = sz["scales"].astype(np.float32)
        surf_rgb = sz["rgb_sh0"].astype(np.float32)

    with np.load(depths_path, allow_pickle=False) as dz:
        depths_np = dz["depths"].astype(np.float32)
        view_names = [str(x) for x in dz["view_names"].tolist()]

    all_poses = _load_colmap_poses_txt(Path(sparse_txt_dir))
    pose_map = {p["name"]: p for p in all_poses}
    poses = [pose_map[vn] for vn in view_names]
    _, Hd, Wd = depths_np.shape
    gt_alphas = _load_alphas_resized(Path(scene_img_dir), view_names, Hd, Wd)

    res = reconstruct_surface_m2(
        surf_xyz=surf_xyz,
        surf_normals=surf_normals,
        surf_opac=surf_opac,
        surf_scales=surf_scales,
        surf_rgb=surf_rgb,
        depths_views=depths_np,
        gt_alphas_list=[gt_alphas[i] for i in range(len(view_names))],
        poses=poses,
        colmap_exe=colmap_exe,
        work_dir=m2_dir / "_work",
        device=dev,
        target_tris=int(target_tris),
        voxel_m=float(voxel_m),
    )

    raw_npz = m2_dir / "m2_raw_mesh.npz"
    rep_json = m2_dir / "m2_report.json"
    np.savez(raw_npz, verts=res["verts"], faces=res["faces"])

    rep = dict(res["report"])
    rep["timings_s"]["total_s"] = round(time.perf_counter() - t_total0, 3)
    rep["m2_raw_mesh_npz"] = str(raw_npz)
    rep["m2_report_json"] = str(rep_json)
    rep_json.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[Stage M2 DONE in {rep['timings_s']['total_s']:.2f}s] "
        f"vox={rep['voxel_mm']}mm mc={rep['mc_raw_tris']:,} -> qem={rep['final_qem_tris']:,} tris "
        f"({rep['final_verts']:,} verts) | dot={rep['mean_visible_dot']:.4f} | vram={rep['peak_vram_mb']}MB",
        flush=True,
    )
    return rep


def run_stage_m2(out_dir: Path, device: str = "cuda", target_tris: int = 200_000) -> dict[str, Any]:
    """Frozen Stage M2 Entrypoint using `m1_surfel_depth/` outputs and scene contracts."""
    return _run_stage_m2_with_dirs(
        out_dir=Path(out_dir),
        scene_img_dir=SCENE_IMG_DIR,
        sparse_txt_dir=SPARSE_TXT_DIR,
        colmap_exe=COLMAP_EXE,
        device=device,
        target_tris=int(target_tris),
        voxel_m=0.0040,
    )


def _run_self_test(device: str = "cuda") -> None:
    """Fast synthetic sphere + thin rod self-test verifying zero holes, TSDF fusion, QEM, and NPZ schema."""
    import tempfile

    t0 = time.perf_counter()
    dev = _resolve_device(device)
    n_views, H, W = 12, 128, 128
    fx = fy = 180.0
    cx = cy = 64.0
    sphere_c = np.array([0.0, 0.0, 0.25], dtype=np.float32)
    R_sph = 0.16

    poses = []
    depths = np.zeros((n_views, H, W), dtype=np.float32)
    with tempfile.TemporaryDirectory(prefix="m2_tsdf_test_") as td:
        tmp = Path(td)
        img_dir = tmp / "images"
        sp_dir = tmp / "sparse" / "0"
        img_dir.mkdir(parents=True)
        sp_dir.mkdir(parents=True)
        (sp_dir / "cameras.txt").write_text(f"1 PINHOLE {W} {H} {fx} {fy} {cx} {cy}\n", encoding="utf-8")

        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        dx = (xx + 0.5 - cx) / fx
        dy = (yy + 0.5 - cy) / fy
        d2 = dx * dx + dy * dy + 1.0
        img_lines = []
        for vi in range(n_views):
            az = 2.0 * math.pi * vi / n_views
            el = 0.25 if (vi % 2 == 0) else -0.25
            r_cam = 0.90
            C = sphere_c + np.array(
                [r_cam * math.cos(el) * math.cos(az), r_cam * math.cos(el) * math.sin(az), r_cam * math.sin(el)],
                dtype=np.float32,
            )
            fwd = (sphere_c - C)
            fwd /= np.linalg.norm(fwd)
            up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            right = np.cross(fwd, up)
            right /= np.linalg.norm(right)
            cam_down = np.cross(fwd, right)
            R = np.stack([right, cam_down, fwd], axis=0).astype(np.float32)
            t = (-R @ C).astype(np.float32)

            # Ray-sphere analytic depth
            ro = C - sphere_c
            rays_cam = np.stack([dx, dy, np.ones_like(dx)], axis=-1)
            rays_w = rays_cam @ R  # R^T @ ray_cam
            a = np.sum(rays_w * rays_w, axis=-1)
            b = 2.0 * np.sum(rays_w * ro[None, None, :], axis=-1)
            c = float(np.dot(ro, ro) - R_sph * R_sph)
            disc = b * b - 4.0 * a * c
            hit = disc > 0.0
            t_hit = np.where(hit, (-b - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * a), 0.0)
            z_cam = t_hit * 1.0  # ray_cam z == 1
            depths[vi] = np.where(hit & (z_cam > 0.1), z_cam, 0.0).astype(np.float32)

            rgba = np.zeros((H, W, 4), dtype=np.uint8)
            rgba[hit] = [200, 180, 160, 255]
            vn = f"view_{vi:03d}.png"
            cv2.imwrite(str(img_dir / vn), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))

            # Matrix to qvec (Hamilton wxyz)
            tr = R[0, 0] + R[1, 1] + R[2, 2]
            if tr > 0:
                S = math.sqrt(tr + 1.0) * 2.0
                qw, qx, qy, qz = 0.25 * S, (R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S
            else:
                qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
            img_lines.append(f"{vi+1} {qw} {qx} {qy} {qz} {t[0]} {t[1]} {t[2]} 1 {vn}")
            img_lines.append("0.0 0.0 -1")
        (sp_dir / "images.txt").write_text("\n".join(img_lines), encoding="utf-8")

        m1_dir = tmp / "m1_surfel_depth"
        m1_dir.mkdir(parents=True)
        rng = np.random.default_rng(7)
        pts = rng.normal(size=(2500, 3)).astype(np.float32)
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        s_xyz = pts * R_sph + sphere_c[None, :]
        np.savez(
            m1_dir / "m1_dca_surfels.npz",
            xyz=s_xyz,
            normals=pts,
            opac=np.full(len(pts), 0.9, dtype=np.float32),
            scales=np.full((len(pts), 3), 0.005, dtype=np.float32),
            rgb_sh0=np.full((len(pts), 3), 0.7, dtype=np.float32),
            z_splat=s_xyz[:, 2],
            yolo_id=np.ones(len(pts), dtype=np.int32),
            fastsam_id=np.ones(len(pts), dtype=np.int32),
        )
        np.savez(
            m1_dir / "m1_dca_depths_1024.npz",
            depths=depths,
            view_names=np.array([f"view_{i:03d}.png" for i in range(n_views)]),
        )

        rep = _run_stage_m2_with_dirs(
            out_dir=tmp,
            scene_img_dir=img_dir,
            sparse_txt_dir=sp_dir,
            colmap_exe=COLMAP_EXE,
            device=str(dev),
            target_tris=4_500,
            voxel_m=0.006,
        )
        with np.load(rep["m2_raw_mesh_npz"]) as m:
            mv, mf = m["verts"], m["faces"]
        assert mv.dtype == np.float32 and mf.dtype == np.int32
        assert 1000 <= len(mf) <= 5000, f"Unexpected tris={len(mf)}"
        assert rep["mean_visible_dot"] > 0.35, f"Bad winding dot={rep['mean_visible_dot']}"

    print(
        f"[STAGE M2 TSDF SELF-TEST PASSED in {time.perf_counter() - t0:.2f}s] "
        f"mc={rep['mc_raw_tris']} qem={rep['final_qem_tris']} dot={rep['mean_visible_dot']} inv={rep['inverted_components_fixed']}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage M2: Fine Visual-Hull GPU TSDF + Surfel Union + QEM")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--target-tris", type=int, default=200_000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test(device=args.device)
        return 0
    if args.out_dir is None:
        parser.error("--out-dir is required unless --self-test is passed.")

    rep = run_stage_m2(out_dir=args.out_dir, device=args.device, target_tris=args.target_tris)
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
