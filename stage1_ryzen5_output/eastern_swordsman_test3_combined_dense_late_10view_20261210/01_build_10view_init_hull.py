#!/usr/bin/env python3
"""
Step 1: Pure-Geometry 4-View Visual Hull & Adaptive Superellipse (Lp) Hull Builder.

Constructs two Gaussian initialization volumes from 4 strictly orthogonal 1536x1536
RGBA views (`cameras_meta.json`, Sketchfab Z-up world meters):
  1. `init_baseline_visual_hull.npz`: Raw 4-view Visual Hull baseline (`N_base = 32000`,
     85% slightly smoothed marching-cubes surface + 15% jittered interior voxels).
  2. `init_connected_superellipse.npz`: Upgraded Adaptive Superellipse (Lp) Hull
     (`N_up = 38000`) where per-slice, per-component Lp exponents `p_c in [2.0, 4.8]`
     are estimated purely from classical horizontal luminance rim-shading profiles
     across unoccluded views (flat tabletop -> high p ~ 4.2-4.8; curved cloak/head/
     skirt -> low p ~ 2.0-2.4), carved in two passes with 3D connected-component
     filtering and 3D EDT propagation, followed by SDF marching cubes and z-buffered
     (max(0, n . view_dir))^2 color projection.

Outputs (written into the script directory):
  - init_baseline_visual_hull.npz
  - init_connected_superellipse.npz
  - step1_hull_comparison_topdown.png
  - step1_hull_metrics.json

100% pure geometry & classical shading (0% Deep Learning).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, label, map_coordinates
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import torch

OUT_DIR = Path(__file__).resolve().parent
CAP_DIR = OUT_DIR / "capture_1536"
META_PATH = CAP_DIR / "cameras_meta.json"

T_FULL = np.array([-0.327704, 0.215656, 0.642498], dtype=np.float64)


@dataclass
class CameraView:
    """Calibrated COLMAP-convention pinhole camera and RGBA/luminance buffers."""

    index: int
    label: str
    width: int
    height: int
    fl_x: float
    fl_y: float
    cx: float
    cy: float
    R: np.ndarray  # (3, 3) float64, w2c_colmap_R
    t: np.ndarray  # (3,) float64, w2c_colmap_t
    C: np.ndarray  # (3,) float64, world camera center (eye)
    rgb: np.ndarray  # (H, W, 3) float32 in [0, 1]
    alpha: np.ndarray  # (H, W) float32 in [0, 1]
    lum: np.ndarray  # (H, W) float32 Rec.709 luminance


def load_4view_cameras(
    meta_path: Path = META_PATH,
) -> tuple[list[CameraView], np.ndarray, float]:
    """Load `cameras_meta.json` and all 4 RGBA PNGs; verify `R @ C + t == 0`."""
    cap_dir = meta_path.parent
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    frames = meta["frames"]
    if len(frames) != 10:
        raise ValueError(f"Expected 10 frames in {meta_path}, found {len(frames)}")

    views: list[CameraView] = []
    for idx, fr in enumerate(frames):
        img_path = cap_dir / fr["file_path"]
        img = Image.open(img_path).convert("RGBA")
        w, h = int(fr["width"]), int(fr["height"])
        if img.size != (w, h):
            raise ValueError(f"Image size mismatch for {img_path}: {img.size} vs {(w, h)}")

        arr = np.asarray(img, dtype=np.float32) * (1.0 / 255.0)
        rgb = arr[..., :3]
        alpha = arr[..., 3]
        lum = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)

        R = np.asarray(fr["w2c_colmap_R"], dtype=np.float64)
        t = np.asarray(fr["w2c_colmap_t"], dtype=np.float64)
        C = np.asarray(fr["eye"], dtype=np.float64)
        if R.shape != (3, 3) or t.shape != (3,) or C.shape != (3,):
            raise ValueError(f"Invalid extrinsics shape in frame {idx}")
        err = float(np.max(np.abs(R @ C + t)))
        assert err < 1e-4, f"Camera {idx} extrinsics inconsistency: max(|R @ C + t|) = {err:.6e}"

        views.append(
            CameraView(
                index=idx,
                label=str(fr.get("label", f"view_{idx:02d}")),
                width=w,
                height=h,
                fl_x=float(fr["fl_x"]),
                fl_y=float(fr["fl_y"]),
                cx=float(fr["cx"]),
                cy=float(fr["cy"]),
                R=R,
                t=t,
                C=C,
                rgb=rgb,
                alpha=alpha,
                lum=lum,
            )
        )

    centers = np.stack([v.C for v in views], axis=0)
    scene_center = np.mean(centers, axis=0).astype(np.float32)
    cam_extent = float(np.max(np.linalg.norm(centers - scene_center.astype(np.float64), axis=1)))
    return views, scene_center, cam_extent


def carve_visual_hull_grid(
    views: list[CameraView],
    origin: np.ndarray,
    voxel: float,
    shape: tuple[int, int, int],
    alpha_thresh: float = 0.15,
    z_min: float = 0.25,
) -> np.ndarray:
    """
    Carve a uniform 3D Visual Hull boolean grid `(nx, ny, nz)`.

    A voxel center `(x, y, z)` is inside iff `z_cam > z_min`, `(u, v)` lies
    within image bounds, and `alpha >= alpha_thresh` across ALL 4 views.
    Uses PyTorch CUDA in Z-slabs when available, falling back cleanly to NumPy.
    """
    nx, ny, nz = shape
    use_cuda = torch.cuda.is_available()

    if use_cuda:
        device = torch.device("cuda")
        ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
        xs = torch.arange(nx, device=device, dtype=torch.float32) * float(voxel) + ox
        ys = torch.arange(ny, device=device, dtype=torch.float32) * float(voxel) + oy
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        gx_flat = gx.reshape(-1)
        gy_flat = gy.reshape(-1)

        alphas_t = [torch.from_numpy(v.alpha).to(device) for v in views]
        Rs_t = [torch.from_numpy(v.R.astype(np.float32)).to(device) for v in views]
        ts_t = [torch.from_numpy(v.t.astype(np.float32)).to(device) for v in views]

        vh_mask = np.zeros((nx, ny, nz), dtype=bool)
        slab_z = 32
        with torch.no_grad():
            for z0 in range(0, nz, slab_z):
                z1 = min(z0 + slab_z, nz)
                dz = z1 - z0
                zs = torch.arange(z0, z1, device=device, dtype=torch.float32) * float(voxel) + oz
                pts = torch.stack(
                    [
                        gx_flat[:, None].expand(nx * ny, dz).reshape(-1),
                        gy_flat[:, None].expand(nx * ny, dz).reshape(-1),
                        zs[None, :].expand(nx * ny, dz).reshape(-1),
                    ],
                    dim=-1,
                )
                inside = torch.ones(pts.shape[0], dtype=torch.bool, device=device)
                for vi, view in enumerate(views):
                    p_cam = pts @ Rs_t[vi].T + ts_t[vi][None, :]
                    zc = p_cam[:, 2]
                    inv_z = 1.0 / zc.clamp(min=1e-4)
                    u = view.fl_x * (p_cam[:, 0] * inv_z) + view.cx
                    v = view.fl_y * (p_cam[:, 1] * inv_z) + view.cy
                    in_b = (
                        (zc > z_min)
                        & (u >= 0.0)
                        & (u <= view.width - 1.0)
                        & (v >= 0.0)
                        & (v <= view.height - 1.0)
                    )
                    idx = torch.nonzero(in_b & inside, as_tuple=False).squeeze(-1)
                    inside_next = torch.zeros_like(inside)
                    if idx.numel() > 0:
                        ui = torch.round(u[idx]).long().clamp(0, view.width - 1)
                        vi_px = torch.round(v[idx]).long().clamp(0, view.height - 1)
                        inside_next[idx] = alphas_t[vi][vi_px, ui] >= alpha_thresh
                    inside = inside_next
                vh_mask[:, :, z0:z1] = inside.view(nx, ny, dz).cpu().numpy()
        torch.cuda.empty_cache()
        return vh_mask

    # Vectorized NumPy CPU fallback
    xs = origin[0] + np.arange(nx, dtype=np.float64) * voxel
    ys = origin[1] + np.arange(ny, dtype=np.float64) * voxel
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gx_f = gx.reshape(-1)
    gy_f = gy.reshape(-1)

    vh_mask = np.zeros((nx, ny, nz), dtype=bool)
    for iz in range(nz):
        zw = origin[2] + iz * voxel
        pts = np.column_stack([gx_f, gy_f, np.full_like(gx_f, zw)])
        inside = np.ones(pts.shape[0], dtype=bool)
        for view in views:
            p_cam = pts @ view.R.T + view.t[None, :]
            zc = p_cam[:, 2]
            inv_z = 1.0 / np.maximum(zc, 1e-4)
            u = view.fl_x * (p_cam[:, 0] * inv_z) + view.cx
            v = view.fl_y * (p_cam[:, 1] * inv_z) + view.cy
            in_b = (
                inside
                & (zc > z_min)
                & (u >= 0.0)
                & (u <= view.width - 1.0)
                & (v >= 0.0)
                & (v <= view.height - 1.0)
            )
            if np.any(in_b):
                ui = np.rint(u[in_b]).astype(np.int64).clip(0, view.width - 1)
                vi_px = np.rint(v[in_b]).astype(np.int64).clip(0, view.height - 1)
                in_b[in_b] = view.alpha[vi_px, ui] >= alpha_thresh
            inside = in_b
        vh_mask[:, :, iz] = inside.reshape(nx, ny)
    return vh_mask


def compute_tight_bbox_64(
    views: list[CameraView],
    center: np.ndarray = T_FULL,
    half_extent: float = 2.2,
    grid_n: int = 64,
    pad_voxels: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Carve a coarse 64^3 Visual Hull over `center +/- half_extent`, pad by 3 voxels."""
    coarse_voxel = (2.0 * half_extent) / float(grid_n - 1)
    coarse_origin = center.astype(np.float64) - half_extent
    vh_coarse = carve_visual_hull_grid(
        views, coarse_origin, coarse_voxel, (grid_n, grid_n, grid_n)
    )
    if not np.any(vh_coarse):
        raise RuntimeError("Coarse 64^3 Visual Hull is empty; check camera extrinsics and alpha!")

    ixs, iys, izs = np.nonzero(vh_coarse)
    min_idx = np.array([ixs.min(), iys.min(), izs.min()], dtype=np.float64)
    max_idx = np.array([ixs.max(), iys.max(), izs.max()], dtype=np.float64)
    bbox_lo = (coarse_origin + (min_idx - pad_voxels) * coarse_voxel).astype(np.float32)
    bbox_hi = (coarse_origin + (max_idx + pad_voxels) * coarse_voxel).astype(np.float32)
    return bbox_lo, bbox_hi


def compute_fine_grid_spec(
    bbox_lo: np.ndarray,
    bbox_hi: np.ndarray,
    max_axis: int = 192,
) -> tuple[tuple[int, int, int], np.ndarray, np.ndarray, float]:
    """Compute uniform cubic voxel grid `(nx, ny, nz)` with max dimension `max_axis`."""
    lo = bbox_lo.astype(np.float64)
    hi = bbox_hi.astype(np.float64)
    ext = hi - lo
    max_ext = float(np.max(ext))
    voxel = max_ext / float(max_axis - 1)

    dims = [
        min(max_axis, max(8, int(np.ceil(ext[d] / voxel - 1e-6)) + 1))
        for d in range(3)
    ]
    shape = (dims[0], dims[1], dims[2])
    span = np.array([dims[0] - 1, dims[1] - 1, dims[2] - 1], dtype=np.float64) * voxel
    mid = 0.5 * (lo + hi)
    origin = (mid - 0.5 * span).astype(np.float32)
    return shape, origin, span.astype(np.float32), float(voxel)


def _sample_field_gradient(
    field: np.ndarray,
    pts: np.ndarray,
    origin: np.ndarray,
    voxel: float,
) -> np.ndarray:
    """Trilinearly interpolate `grad(field)` at world positions `pts` `[N, 3]`."""
    gx, gy, gz = np.gradient(field.astype(np.float32), float(voxel))
    coords = ((pts.astype(np.float64) - origin[None, :].astype(np.float64)) / float(voxel)).T
    gx_p = map_coordinates(gx, coords, order=1, mode="nearest")
    gy_p = map_coordinates(gy, coords, order=1, mode="nearest")
    gz_p = map_coordinates(gz, coords, order=1, mode="nearest")
    return np.column_stack([gx_p, gy_p, gz_p]).astype(np.float32)


def sample_mesh_surface(
    verts: np.ndarray,
    faces: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    field: np.ndarray,
    origin: np.ndarray,
    voxel: float,
    field_outward_sign: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Uniformly sample `n_samples` points on mesh triangles by area and compute
    smooth outward unit normals oriented via `field_outward_sign * grad(field) > 0`.
    """
    v0 = verts[faces[:, 0]].astype(np.float64)
    v1 = verts[faces[:, 1]].astype(np.float64)
    v2 = verts[faces[:, 2]].astype(np.float64)
    cross_p = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross_p, axis=1)
    valid = dbl_area > 1e-12
    if not np.any(valid):
        raise RuntimeError("Extracted marching-cubes mesh has zero valid surface area")

    faces_v = faces[valid]
    cross_v = cross_p[valid]
    areas = 0.5 * dbl_area[valid]
    face_normals = cross_v / np.maximum(dbl_area[valid][:, None], 1e-12)

    # Orient face normals outward using gradient at triangle centroids
    centroids = (verts[faces_v[:, 0]] + verts[faces_v[:, 1]] + verts[faces_v[:, 2]]) / 3.0
    grad_c = _sample_field_gradient(field, centroids, origin, voxel) * float(field_outward_sign)
    flip_f = np.sum(face_normals * grad_c, axis=1) < 0.0
    face_normals[flip_f] *= -1.0

    # Accumulate area-weighted smooth vertex normals
    vert_normals = np.zeros((len(verts), 3), dtype=np.float64)
    weighted_fn = face_normals * areas[:, None]
    for k in range(3):
        np.add.at(vert_normals, faces_v[:, k], weighted_fn)
    vn_norm = np.linalg.norm(vert_normals, axis=1, keepdims=True)
    vert_normals = np.where(vn_norm > 1e-12, vert_normals / np.maximum(vn_norm, 1e-12), 0.0)

    probs = areas / areas.sum()
    tri_idx = rng.choice(len(faces_v), size=n_samples, replace=True, p=probs)
    r1 = rng.random(n_samples)
    r2 = rng.random(n_samples)
    sr1 = np.sqrt(r1)
    b0 = 1.0 - sr1
    b1 = sr1 * (1.0 - r2)
    b2 = sr1 * r2

    fv0 = verts[faces_v[tri_idx, 0]].astype(np.float64)
    fv1 = verts[faces_v[tri_idx, 1]].astype(np.float64)
    fv2 = verts[faces_v[tri_idx, 2]].astype(np.float64)
    pts = (b0[:, None] * fv0 + b1[:, None] * fv1 + b2[:, None] * fv2).astype(np.float32)

    n0 = vert_normals[faces_v[tri_idx, 0]]
    n1 = vert_normals[faces_v[tri_idx, 1]]
    n2 = vert_normals[faces_v[tri_idx, 2]]
    normals = b0[:, None] * n0 + b1[:, None] * n1 + b2[:, None] * n2
    n_len = np.linalg.norm(normals, axis=1, keepdims=True)
    bad = (n_len[:, 0] < 1e-8)
    normals = np.where(bad[:, None], face_normals[tri_idx], normals / np.maximum(n_len, 1e-12))

    # Enforce final outward orientation via SDF/field gradient at exact sample points
    grad_p = _sample_field_gradient(field, pts, origin, voxel) * float(field_outward_sign)
    grad_len = np.linalg.norm(grad_p, axis=1)
    flip_p = (grad_len > 1e-7) & (np.sum(normals * grad_p, axis=1) < 0.0)
    normals[flip_p] *= -1.0
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return pts, normals.astype(np.float32)


def build_zbuffers_from_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    views: list[CameraView],
    zbuf_res: int = 512,
) -> list[np.ndarray]:
    """
    Rasterize a watertight mesh Z-buffer `(zbuf_res, zbuf_res)` per view using
    15-point regular barycentric triangle subdivision (zero triangle holes).
    """
    bary = []
    for i in range(5):
        for j in range(5 - i):
            b0 = i * 0.25
            b1 = j * 0.25
            bary.append((b0, b1, 1.0 - b0 - b1))
    bary_np = np.asarray(bary, dtype=np.float32)  # (15, 3)

    v_f32 = verts.astype(np.float32)
    f_i64 = faces.astype(np.int64)
    n_faces = len(f_i64)
    use_cuda = torch.cuda.is_available()

    zbufs: list[np.ndarray] = []
    if use_cuda:
        device = torch.device("cuda")
        v_t = torch.from_numpy(v_f32).to(device)
        f_t = torch.from_numpy(f_i64).to(device)
        b_t = torch.from_numpy(bary_np).to(device)
        Rs_t = [torch.from_numpy(vw.R.astype(np.float32)).to(device) for vw in views]
        ts_t = [torch.from_numpy(vw.t.astype(np.float32)).to(device) for vw in views]

        z_t_list = [
            torch.full((zbuf_res * zbuf_res,), 1e6, dtype=torch.float32, device=device)
            for _ in views
        ]
        chunk_faces = 49152
        with torch.no_grad():
            for f0 in range(0, n_faces, chunk_faces):
                f1 = min(f0 + chunk_faces, n_faces)
                tri = v_t[f_t[f0:f1]]  # (C, 3, 3)
                # (C, 15, 3) -> (C*15, 3)
                pts = torch.einsum("mb,cbd->cmd", b_t, tri).reshape(-1, 3)
                for vi, vw in enumerate(views):
                    sx = float(zbuf_res) / float(vw.width)
                    sy = float(zbuf_res) / float(vw.height)
                    p_cam = pts @ Rs_t[vi].T + ts_t[vi][None, :]
                    zc = p_cam[:, 2]
                    inv_z = 1.0 / zc.clamp(min=1e-4)
                    uz = torch.round((vw.fl_x * p_cam[:, 0] * inv_z + vw.cx) * sx).long()
                    vz = torch.round((vw.fl_y * p_cam[:, 1] * inv_z + vw.cy) * sy).long()
                    ok = (zc > 0.25) & (uz >= 0) & (uz < zbuf_res) & (vz >= 0) & (vz < zbuf_res)
                    if torch.any(ok):
                        flat_idx = vz[ok] * zbuf_res + uz[ok]
                        z_t_list[vi].scatter_reduce_(
                            0, flat_idx, zc[ok], reduce="amin", include_self=True
                        )
        zbufs = [zt.view(zbuf_res, zbuf_res).cpu().numpy() for zt in z_t_list]
        torch.cuda.empty_cache()
        return zbufs

    # CPU NumPy fallback
    z_list = [np.full((zbuf_res * zbuf_res,), 1e6, dtype=np.float32) for _ in views]
    chunk_faces = 32768
    for f0 in range(0, n_faces, chunk_faces):
        f1 = min(f0 + chunk_faces, n_faces)
        tri = v_f32[f_i64[f0:f1]]  # (C, 3, 3)
        pts = np.einsum("mb,cbd->cmd", bary_np, tri).reshape(-1, 3)
        for vi, vw in enumerate(views):
            sx = float(zbuf_res) / float(vw.width)
            sy = float(zbuf_res) / float(vw.height)
            p_cam = pts @ vw.R.astype(np.float32).T + vw.t.astype(np.float32)[None, :]
            zc = p_cam[:, 2]
            inv_z = 1.0 / np.maximum(zc, 1e-4)
            uz = np.rint((vw.fl_x * p_cam[:, 0] * inv_z + vw.cx) * sx).astype(np.int64)
            vz = np.rint((vw.fl_y * p_cam[:, 1] * inv_z + vw.cy) * sy).astype(np.int64)
            ok = (zc > 0.25) & (uz >= 0) & (uz < zbuf_res) & (vz >= 0) & (vz < zbuf_res)
            if np.any(ok):
                flat_idx = vz[ok] * zbuf_res + uz[ok]
                np.minimum.at(z_list[vi], flat_idx, zc[ok])
    return [z_flat.reshape(zbuf_res, zbuf_res) for z_flat in z_list]


def _bilinear_sample_premul_rgba(
    premul_rgba: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Bilinearly sample premultiplied RGB (`rgb * alpha`) and unpremultiply by alpha
    so zero-alpha background pixels never bleed dark fringes into foreground edges.
    """
    h, w, _ = premul_rgba.shape
    uc = np.clip(u, 0.0, w - 1.0001)
    vc = np.clip(v, 0.0, h - 1.0001)
    u0 = np.floor(uc).astype(np.int64)
    v0 = np.floor(vc).astype(np.int64)
    du = (uc - u0).astype(np.float32)[:, None]
    dv = (vc - v0).astype(np.float32)[:, None]

    c00 = premul_rgba[v0, u0]
    c10 = premul_rgba[v0, u0 + 1]
    c01 = premul_rgba[v0 + 1, u0]
    c11 = premul_rgba[v0 + 1, u0 + 1]
    interp = (
        (1.0 - du) * (1.0 - dv) * c00
        + du * (1.0 - dv) * c10
        + (1.0 - du) * dv * c01
        + du * dv * c11
    )
    a_samp = interp[:, 3]
    rgb_samp = interp[:, :3] / np.maximum(a_samp[:, None], 1e-4)
    return rgb_samp.astype(np.float32), a_samp.astype(np.float32)


def project_points_color_zbuffered(
    pts: np.ndarray,
    normals: np.ndarray,
    views: list[CameraView],
    zbuffers: list[np.ndarray],
    voxel: float,
    zbuf_res: int = 512,
) -> np.ndarray:
    """
    Project 3D points `[N, 3]` onto the 4 calibrated RGBA views with mesh Z-buffer
    visibility and `(max(0, n . view_dir))^2` angle weighting, with nearest-angle
    foreground fallback for occluded crevices/interior points. Clamped to `[0.02, 0.98]`.
    """
    n_pts = len(pts)
    pts_f64 = pts.astype(np.float64)
    normals_f64 = normals.astype(np.float64)

    rgb_per_view = np.zeros((len(views), n_pts, 3), dtype=np.float32)
    alpha_per_view = np.zeros((len(views), n_pts), dtype=np.float32)
    cos_per_view = np.zeros((len(views), n_pts), dtype=np.float32)
    fg_per_view = np.zeros((len(views), n_pts), dtype=bool)
    vis_per_view = np.zeros((len(views), n_pts), dtype=bool)
    u_per_view = np.zeros((len(views), n_pts), dtype=np.float32)
    v_per_view = np.zeros((len(views), n_pts), dtype=np.float32)

    z_tol = 1.8 * float(voxel)

    for vi, vw in enumerate(views):
        premul = np.empty((vw.height, vw.width, 4), dtype=np.float32)
        premul[..., :3] = vw.rgb * vw.alpha[..., None]
        premul[..., 3] = vw.alpha

        p_cam = pts_f64 @ vw.R.T + vw.t[None, :]
        zc = p_cam[:, 2]
        inv_z = 1.0 / np.maximum(zc, 1e-4)
        u = vw.fl_x * (p_cam[:, 0] * inv_z) + vw.cx
        v = vw.fl_y * (p_cam[:, 1] * inv_z) + vw.cy
        u_per_view[vi] = u.astype(np.float32)
        v_per_view[vi] = v.astype(np.float32)

        in_img = (
            (zc > 0.25)
            & (u >= 0.0)
            & (u <= vw.width - 1.0)
            & (v >= 0.0)
            & (v <= vw.height - 1.0)
        )
        rgb_s, a_s = _bilinear_sample_premul_rgba(premul, u, v)
        rgb_per_view[vi] = rgb_s
        alpha_per_view[vi] = a_s
        fg_ok = in_img & (a_s >= 0.15)
        fg_per_view[vi] = fg_ok

        # Check Z-buffer visibility at 512x512 resolution
        uz = np.clip(np.rint(u * (zbuf_res / float(vw.width))).astype(np.int64), 0, zbuf_res - 1)
        vz = np.clip(np.rint(v * (zbuf_res / float(vw.height))).astype(np.int64), 0, zbuf_res - 1)
        zb = zbuffers[vi][vz, uz]
        # Only if nearest zbuf cell had no mesh hit, probe immediate 3x3 minimum
        empty_cell = zb > 1e5
        if np.any(empty_cell):
            zb_pad = np.pad(zbuffers[vi], 1, mode="constant", constant_values=1e6)
            ue = uz[empty_cell] + 1
            ve = vz[empty_cell] + 1
            zb_min3 = np.minimum.reduce(
                [
                    zb_pad[ve + dy, ue + dx]
                    for dy in (-1, 0, 1)
                    for dx in (-1, 0, 1)
                ]
            )
            zb[empty_cell] = zb_min3

        vis_per_view[vi] = fg_ok & ((zb > 1e5) | (zc <= zb + z_tol))

        v_dir = vw.C[None, :] - pts_f64
        v_dir /= np.maximum(np.linalg.norm(v_dir, axis=1, keepdims=True), 1e-8)
        cos_per_view[vi] = np.sum(normals_f64 * v_dir, axis=1).astype(np.float32)

    ang_w = np.maximum(0.0, cos_per_view) ** 2
    w_primary = np.where(vis_per_view, ang_w, 0.0)
    w_sum = np.sum(w_primary, axis=0)

    rgb_out = np.zeros((n_pts, 3), dtype=np.float32)
    has_primary = w_sum > 1e-6
    if np.any(has_primary):
        num = np.sum(w_primary[:, has_primary, None] * rgb_per_view[:, has_primary, :], axis=0)
        rgb_out[has_primary] = num / w_sum[has_primary, None]

    # Fallback 1: occluded in primary pass, but inside foreground alpha in >= 1 view
    need_fb = ~has_primary
    if np.any(need_fb):
        fb_idx = np.nonzero(need_fb)[0]
        has_fg = np.any(fg_per_view[:, fb_idx], axis=0)
        if np.any(has_fg):
            idx_fg = fb_idx[has_fg]
            # Pick view with maximum (n . view_dir) among foreground-valid views
            scores = np.where(fg_per_view[:, idx_fg], cos_per_view[:, idx_fg], -1e9)
            best_v = np.argmax(scores, axis=0)
            rgb_out[idx_fg] = rgb_per_view[best_v, idx_fg]

        # Fallback 2: outside foreground alpha in all 4 views -> nearest fg pixel in best-angle view
        no_fg = fb_idx[~has_fg]
        if len(no_fg) > 0:
            best_v2 = np.argmax(cos_per_view[:, no_fg], axis=0)
            for vi, vw in enumerate(views):
                sel = no_fg[best_v2 == vi]
                if len(sel) == 0:
                    continue
                _, nn_idx = distance_transform_edt(vw.alpha < 0.15, return_indices=True)
                ur = np.clip(np.rint(u_per_view[vi, sel]).astype(np.int64), 0, vw.width - 1)
                vr = np.clip(np.rint(v_per_view[vi, sel]).astype(np.int64), 0, vw.height - 1)
                fy = nn_idx[0, vr, ur]
                fx = nn_idx[1, vr, ur]
                rgb_out[sel] = vw.rgb[fy, fx]

    return np.clip(rgb_out, 0.02, 0.98).astype(np.float32)


def compute_median_nn(xyz: np.ndarray) -> float:
    """Compute scalar median of 3-nearest-neighbor distances via `cKDTree(k=4)`."""
    tree = cKDTree(xyz.astype(np.float64))
    dists, _ = tree.query(xyz.astype(np.float64), k=4, workers=-1)
    nn_dist = np.mean(dists[:, 1:4], axis=1)
    return float(np.median(nn_dist))


def build_baseline_visual_hull(
    views: list[CameraView],
    vh_mask: np.ndarray,
    origin: np.ndarray,
    voxel: float,
    scene_center: np.ndarray,
    cam_extent: float,
    bbox_lo: np.ndarray,
    bbox_hi: np.ndarray,
    out_npz: Path,
    n_base: int = 32000,
) -> dict[str, Any]:
    """
    Build & save `init_baseline_visual_hull.npz`:
      - Slight Gaussian smooth (`sigma=0.45`) + marching cubes (`level=0.5`)
      - Mix 85% surface points + 15% jittered interior hull points (`0.5 * voxel`)
      - Project z-buffered colors, `scale = 0.95 * median_nn`, `opacity = 0.55`
    """
    rng = np.random.default_rng(42)
    vh_smooth = gaussian_filter(vh_mask.astype(np.float32), sigma=0.45)
    vh_smooth[0, :, :] = 0.0
    vh_smooth[-1, :, :] = 0.0
    vh_smooth[:, 0, :] = 0.0
    vh_smooth[:, -1, :] = 0.0
    vh_smooth[:, :, 0] = 0.0
    vh_smooth[:, :, -1] = 0.0

    verts_local, faces_base, _, _ = marching_cubes(
        vh_smooth, level=0.5, spacing=(voxel, voxel, voxel), allow_degenerate=False
    )
    verts_base = verts_local.astype(np.float32) + origin[None, :]

    n_surf = int(round(0.85 * n_base))
    n_int = n_base - n_surf

    # vh_smooth is 1 inside and 0 outside -> outward direction is -grad(vh_smooth)
    xyz_surf, n_surf_vec = sample_mesh_surface(
        verts_base, faces_base, n_surf, rng, vh_smooth, origin, voxel, field_outward_sign=-1.0
    )

    # Interior 15% jittered inside vh_mask voxel cells
    occ_idx = np.argwhere(vh_mask)
    if len(occ_idx) == 0:
        raise RuntimeError("Fine vh_mask has zero inside voxels")
    pick = rng.choice(len(occ_idx), size=n_int, replace=(len(occ_idx) < n_int))
    jitter = (rng.random((n_int, 3)) - 0.5) * float(voxel)
    xyz_int = (
        origin[None, :].astype(np.float64)
        + occ_idx[pick].astype(np.float64) * float(voxel)
        + jitter
    ).astype(np.float32)

    grad_int = -_sample_field_gradient(vh_smooth, xyz_int, origin, voxel)
    gn = np.linalg.norm(grad_int, axis=1, keepdims=True)
    radial = xyz_int - scene_center[None, :]
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-6)
    n_int_vec = np.where(gn > 1e-6, grad_int / np.maximum(gn, 1e-6), radial).astype(np.float32)

    xyz_base = np.vstack([xyz_surf, xyz_int]).astype(np.float32)
    normals_base = np.vstack([n_surf_vec, n_int_vec]).astype(np.float32)

    zbufs_base = build_zbuffers_from_mesh(verts_base, faces_base, views, zbuf_res=512)
    rgb_base = project_points_color_zbuffered(
        xyz_base, normals_base, views, zbufs_base, voxel, zbuf_res=512
    )

    median_nn = compute_median_nn(xyz_base)
    scale_base = np.full(n_base, 0.95 * median_nn, dtype=np.float32)
    opacity_base = np.full(n_base, 0.55, dtype=np.float32)

    np.savez(
        out_npz,
        xyz=xyz_base,
        rgb=rgb_base,
        scale=scale_base,
        opacity=opacity_base,
        scene_center=scene_center.astype(np.float32),
        cam_extent=np.float32(cam_extent),
        bbox_lo=bbox_lo.astype(np.float32),
        bbox_hi=bbox_hi.astype(np.float32),
        vh_mask=vh_mask.astype(bool),
    )

    return {
        "n_base_pts": int(n_base),
        "base_median_nn_mm": float(median_nn * 1000.0),
    }


def _project_component_spans(
    comps: list[dict[str, Any]],
    z_world: float,
    views: list[CameraView],
) -> list[list[tuple[float, float, float, float]]]:
    """Project each 2D slice component's XY bbox at height `z_world` into all 4 views."""
    all_proj: list[list[tuple[float, float, float, float]]] = []
    for c in comps:
        cx_c, cy_c, a_c, b_c = c["cx"], c["cy"], c["a"], c["b"]
        corners = np.array(
            [
                [cx_c - a_c, cy_c - b_c, z_world],
                [cx_c + a_c, cy_c - b_c, z_world],
                [cx_c - a_c, cy_c + b_c, z_world],
                [cx_c + a_c, cy_c + b_c, z_world],
                [cx_c, cy_c, z_world],
            ],
            dtype=np.float64,
        )
        per_view: list[tuple[float, float, float, float]] = []
        for vw in views:
            pc = corners @ vw.R.T + vw.t[None, :]
            zc = np.maximum(pc[:, 2], 1e-4)
            us = vw.fl_x * (pc[:, 0] / zc) + vw.cx
            vs = vw.fl_y * (pc[:, 1] / zc) + vw.cy
            per_view.append(
                (float(us[:4].min()), float(us[:4].max()), float(vs[4]), float(pc[4, 2]))
            )
        all_proj.append(per_view)
    return all_proj


def estimate_slice_component_p(
    comp_proj: list[list[tuple[float, float, float, float]]],
    ci: int,
    views: list[CameraView],
    voxel: float,
) -> float:
    """
    Estimate superellipse exponent `p_c in [2.0, 4.8]` purely from classical
    horizontal luminance rim-shading profiles across unoccluded views at slice `v_px`.

    Flat planar faces (tabletop) keep `L_edge / L_center` near 1.0 with low horizontal
    shading variation -> higher `p_c ~ 4.2-4.8`. Curved shapes (cloak, head, skirt)
    exhibit strong limb darkening / rim drop or fold variation -> lower `p_c ~ 2.0-2.4`.
    """
    n_comps = len(comp_proj)
    unoccluded_scores: list[float] = []
    all_scores: list[float] = []

    for vi, vw in enumerate(views):
        u0f, u1f, vcf, zcf = comp_proj[ci][vi]
        if zcf <= 0.25 or vcf < 1.0 or vcf > vw.height - 2.0:
            continue

        span_w = max(1.0, u1f - u0f)
        occluded = False
        for cj in range(n_comps):
            if cj == ci:
                continue
            o0, o1, _, oz = comp_proj[cj][vi]
            inter = max(0.0, min(u1f, o1) - max(u0f, o0))
            if inter > 0.55 * span_w and oz < zcf - 2.0 * voxel:
                occluded = True
                break

        vp = int(np.clip(round(vcf), 1, vw.height - 2))
        u0 = max(0, int(np.floor(u0f)) - 2)
        u1 = min(vw.width, int(np.ceil(u1f)) + 3)
        if u1 - u0 < 12:
            continue

        band_a = vw.alpha[vp - 1 : vp + 2, u0:u1]
        band_l = vw.lum[vp - 1 : vp + 2, u0:u1]
        fg = (band_a >= 0.15).any(axis=0)
        if int(fg.sum()) < 16:
            continue

        wa = np.where(band_a >= 0.15, band_a, 0.0)
        prof = (band_l * wa).sum(axis=0) / np.maximum(wa.sum(axis=0), 1e-4)

        run_lbl, n_runs = label(fg)
        min_run = max(16, int(0.18 * (u1 - u0)))
        run_scores: list[float] = []
        for rk in range(1, n_runs + 1):
            rm = run_lbl == rk
            if int(rm.sum()) < min_run:
                continue
            seg = prof[rm]
            # Trim outermost 4% (>=2px) to exclude alpha edge transitions / adjacent overlap
            trim = max(2, int(0.04 * len(seg)))
            if len(seg) > 2 * trim + 8:
                seg = seg[trim:-trim]

            n_seg = len(seg)
            edge_n = max(2, int(0.10 * n_seg))
            l_center = float(np.median(seg[n_seg // 4 : 3 * n_seg // 4]))
            l_left = float(np.median(seg[:edge_n]))
            l_right = float(np.median(seg[-edge_n:]))

            r_left = min(l_left, l_center) / max(l_left, l_center, 1e-4)
            r_right = min(l_right, l_center) / max(l_right, l_center, 1e-4)
            r_rim = 0.5 * min(r_left, r_right) + 0.25 * (r_left + r_right)

            mean_l = max(float(np.mean(seg)), 1e-4)
            cv = float(np.std(seg)) / mean_l
            d1 = float(np.mean(np.abs(np.diff(seg)))) / mean_l
            flat_score = r_rim * float(np.exp(-1.5 * cv)) * float(np.exp(-3.0 * d1))
            run_scores.append(flat_score)

        if run_scores:
            best_run = max(run_scores)
            all_scores.append(best_run)
            if not occluded:
                unoccluded_scores.append(best_run)

    scores = unoccluded_scores if unoccluded_scores else all_scores
    if not scores:
        return 2.2

    s_desc = sorted(scores, reverse=True)
    # Second-flattest view rejects single-view fill-light flatness while preserving >=2 flat box faces
    f_stat = s_desc[1] if len(s_desc) >= 2 else s_desc[0]
    f_agg = 0.65 * f_stat + 0.35 * float(np.mean(scores))
    t = float(np.clip((f_agg - 0.55) / (0.80 - 0.55), 0.0, 1.0))
    return float(2.0 + 2.8 * (t ** 1.4))


def smooth_component_p_along_z(
    slice_comps: list[list[dict[str, Any]]],
    voxel: float,
    sigma_z: float = 1.5,
) -> None:
    """Gently smooth `p_c` along Z weighted by component area and XY overlap."""
    nz = len(slice_comps)
    raw_p = [[c["p"] for c in comps] for comps in slice_comps]
    inv_2s2 = 0.5 / (sigma_z * sigma_z)

    for iz in range(nz):
        for ci, c in enumerate(slice_comps[iz]):
            w_sum = 0.0
            p_sum = 0.0
            for dz in (-2, -1, 0, 1, 2):
                jz = iz + dz
                if jz < 0 or jz >= nz:
                    continue
                wz = float(np.exp(-dz * dz * inv_2s2))
                for cj, nb in enumerate(slice_comps[jz]):
                    dist_xy = float(np.hypot(c["cx"] - nb["cx"], c["cy"] - nb["cy"]))
                    reach = max(c["a"], c["b"], nb["a"], nb["b"]) + 3.0 * voxel
                    if dist_xy <= reach:
                        w = wz * float(nb["area"])
                        w_sum += w
                        p_sum += w * raw_p[jz][cj]
            c["p_smooth"] = float(np.clip(p_sum / max(w_sum, 1e-8), 2.0, 4.8))


def build_adaptive_superellipse_hull(
    views: list[CameraView],
    vh_mask: np.ndarray,
    origin: np.ndarray,
    voxel: float,
    span: np.ndarray,
    scene_center: np.ndarray,
    cam_extent: float,
    bbox_lo: np.ndarray,
    bbox_hi: np.ndarray,
    out_npz: Path,
    n_up: int = 38000,
) -> dict[str, Any]:
    """
    Build & save `init_connected_superellipse.npz` using two-pass adaptive Lp
    carving, 3D connected-component noise removal, 3D EDT propagation, and SDF MC.
    """
    nx, ny, nz = vh_mask.shape
    rho_grid = np.full((nx, ny, nz), 2.0, dtype=np.float32)
    center_xy_grid = np.zeros((nx, ny, nz, 2), dtype=np.float32)

    struct_2d = np.ones((3, 3), dtype=np.int32)
    slice_comps: list[list[dict[str, Any]]] = [[] for _ in range(nz)]

    for iz in range(nz):
        lbl2d, n_comp = label(vh_mask[:, :, iz], structure=struct_2d)
        if n_comp == 0:
            continue
        comps_iz: list[dict[str, Any]] = []
        for cid in range(1, n_comp + 1):
            ixs, iys = np.where(lbl2d == cid)
            area = len(ixs)
            if area < 4:
                continue
            ix0, ix1 = int(ixs.min()), int(ixs.max())
            iy0, iy1 = int(iys.min()), int(iys.max())
            x0, x1 = float(origin[0] + ix0 * voxel), float(origin[0] + ix1 * voxel)
            y0, y1 = float(origin[1] + iy0 * voxel), float(origin[1] + iy1 * voxel)
            cx_c = 0.5 * (x0 + x1)
            cy_c = 0.5 * (y0 + y1)
            a_c = max(0.5 * (x1 - x0), float(voxel))
            b_c = max(0.5 * (y1 - y0), float(voxel))
            comps_iz.append(
                {
                    "ixs": ixs,
                    "iys": iys,
                    "area": area,
                    "cx": cx_c,
                    "cy": cy_c,
                    "a": a_c,
                    "b": b_c,
                    "p": 2.2,
                    "p_smooth": 2.2,
                }
            )
        if not comps_iz:
            continue

        z_world = float(origin[2] + iz * voxel)
        comp_proj = _project_component_spans(comps_iz, z_world, views)
        for ci, comp in enumerate(comps_iz):
            comp["p"] = estimate_slice_component_p(comp_proj, ci, views, voxel)
        slice_comps[iz] = comps_iz

    smooth_component_p_along_z(slice_comps, voxel, sigma_z=1.5)

    # Pass 1: per-slice superellipse evaluation inside valid 2D components
    for iz, comps_iz in enumerate(slice_comps):
        if not comps_iz:
            continue
        for c in comps_iz:
            ixs, iys = c["ixs"], c["iys"]
            p_val = c["p_smooth"]
            xs_c = origin[0] + ixs.astype(np.float64) * voxel
            ys_c = origin[1] + iys.astype(np.float64) * voxel
            nx_t = np.abs(xs_c - c["cx"]) / c["a"]
            ny_t = np.abs(ys_c - c["cy"]) / c["b"]
            rho_c = np.power(
                np.power(nx_t, p_val) + np.power(ny_t, p_val),
                1.0 / p_val,
            )
            rho_grid[ixs, iys, iz] = rho_c.astype(np.float32)
            center_xy_grid[ixs, iys, iz, 0] = np.float32(c["cx"])
            center_xy_grid[ixs, iys, iz, 1] = np.float32(c["cy"])

    carved_mask = vh_mask & (rho_grid <= 1.0)
    if not np.any(carved_mask):
        raise RuntimeError("Carved superellipse hull is empty after Pass 1")

    # Pass 2: 3D connected components (>= 0.5% of carved voxels) + 3D EDT propagation
    struct_3d = np.ones((3, 3, 3), dtype=np.int32)
    lbl3d, n3d = label(carved_mask, structure=struct_3d)
    counts3d = np.bincount(lbl3d.ravel())
    min_3d_vox = max(16, int(0.005 * int(carved_mask.sum())))
    keep_lut = np.zeros(n3d + 1, dtype=bool)
    keep_ids = np.where(counts3d[1:] >= min_3d_vox)[0] + 1
    if len(keep_ids) == 0:
        keep_ids = np.array([int(np.argmax(counts3d[1:])) + 1], dtype=np.int64)
    keep_lut[keep_ids] = True
    carved_mask = keep_lut[lbl3d]

    # Ensure outer border shell is air so SDF marching cubes is closed
    carved_mask[0, :, :] = False
    carved_mask[-1, :, :] = False
    carved_mask[:, 0, :] = False
    carved_mask[:, -1, :] = False
    carved_mask[:, :, 0] = False
    carved_mask[:, :, -1] = False

    edt_out_vox, nearest_idx = distance_transform_edt(~carved_mask, return_indices=True)
    center_xy_grid = center_xy_grid[nearest_idx[0], nearest_idx[1], nearest_idx[2]].astype(
        np.float32
    )
    edt_out_m = edt_out_vox.astype(np.float32) * np.float32(voxel)
    rho_grid[carved_mask] = np.clip(rho_grid[carved_mask], 0.0, 1.0)
    rho_grid[~carved_mask] = (1.0 + edt_out_m[~carved_mask] / 0.12).astype(np.float32)

    # Exact 3D Euclidean Signed Distance Field (negative inside, positive outside)
    edt_in_vox = distance_transform_edt(carved_mask).astype(np.float32)
    raw_sdf = (edt_out_vox.astype(np.float32) - edt_in_vox) * np.float32(voxel)
    sdf_grid = gaussian_filter(raw_sdf, sigma=0.6).astype(np.float32)
    sdf_grid[0, :, :] = np.maximum(sdf_grid[0, :, :], np.float32(voxel))
    sdf_grid[-1, :, :] = np.maximum(sdf_grid[-1, :, :], np.float32(voxel))
    sdf_grid[:, 0, :] = np.maximum(sdf_grid[:, 0, :], np.float32(voxel))
    sdf_grid[:, -1, :] = np.maximum(sdf_grid[:, -1, :], np.float32(voxel))
    sdf_grid[:, :, 0] = np.maximum(sdf_grid[:, :, 0], np.float32(voxel))
    sdf_grid[:, :, -1] = np.maximum(sdf_grid[:, :, -1], np.float32(voxel))

    verts_local, faces_up, _, _ = marching_cubes(
        sdf_grid, level=0.0, spacing=(voxel, voxel, voxel), allow_degenerate=False
    )
    verts_w = verts_local.astype(np.float32) + origin[None, :]

    rng = np.random.default_rng(42)
    xyz_up, normals_up = sample_mesh_surface(
        verts_w, faces_up, n_up, rng, sdf_grid, origin, voxel, field_outward_sign=+1.0
    )

    median_nn = compute_median_nn(xyz_up)
    scale_up = np.full(n_up, 0.85 * median_nn, dtype=np.float32)
    opacity_up = np.full(n_up, 0.72, dtype=np.float32)

    zbufs_up = build_zbuffers_from_mesh(verts_w, faces_up, views, zbuf_res=512)
    rgb_up = project_points_color_zbuffered(
        xyz_up, normals_up, views, zbufs_up, voxel, zbuf_res=512
    )

    np.savez(
        out_npz,
        xyz=xyz_up,
        normals=normals_up,
        rgb=rgb_up,
        scale=scale_up,
        opacity=opacity_up,
        median_nn=np.float32(median_nn),
        scene_center=scene_center.astype(np.float32),
        cam_extent=np.float32(cam_extent),
        bbox_lo=bbox_lo.astype(np.float32),
        bbox_hi=bbox_hi.astype(np.float32),
        origin=origin.astype(np.float32),
        span=span.astype(np.float32),
        voxel=np.float32(voxel),
        sdf_grid=sdf_grid,
        rho_grid=rho_grid,
        center_xy_grid=center_xy_grid,
        carved_mask=carved_mask.astype(bool),
    )

    return {
        "carved_mask": carved_mask,
        "rho_grid": rho_grid,
        "slice_comps": slice_comps,
        "n_3d_components": int(len(keep_ids)),
        "n_up_pts": int(n_up),
        "median_nn_mm": float(median_nn * 1000.0),
    }


def _slice_bbox_fill(mask_2d: np.ndarray) -> float:
    """Compute foreground occupancy fraction inside the 2D tight bounding box."""
    ixs, iys = np.where(mask_2d)
    if len(ixs) == 0:
        return 0.0
    area_bb = int(ixs.max() - ixs.min() + 1) * int(iys.max() - iys.min() + 1)
    return float(mask_2d.sum()) / float(max(area_bb, 1))


def save_comparison_plot_and_metrics(
    vh_mask: np.ndarray,
    carved_mask: np.ndarray,
    rho_grid: np.ndarray,
    slice_comps: list[list[dict[str, Any]]],
    origin: np.ndarray,
    voxel: float,
    out_png: Path,
    out_json: Path,
    metrics_extra: dict[str, Any],
) -> dict[str, Any]:
    """Generate `step1_hull_comparison_topdown.png` and `step1_hull_metrics.json`."""
    occ_z = np.where(vh_mask.any(axis=(0, 1)))[0]
    iz_lo, iz_hi = int(occ_z.min()), int(occ_z.max())
    iz_mid = int(round(iz_lo + 0.58 * (iz_hi - iz_lo)))
    if not np.any(carved_mask[:, :, iz_mid]):
        iz_mid = int(occ_z[len(occ_z) // 2])
    z_mid_m = float(origin[2] + iz_mid * voxel)

    raw_mid = vh_mask[:, :, iz_mid]
    carved_mid = carved_mask[:, :, iz_mid]
    fill_raw_mid = _slice_bbox_fill(raw_mid)
    fill_carved_mid = _slice_bbox_fill(carved_mid)

    raw_vox = int(vh_mask.sum())
    carved_vox = int(carved_mask.sum())
    carved_pct = float((raw_vox - carved_vox) / max(raw_vox, 1) * 100.0)

    # Top-down Z-projection column thickness (meters)
    raw_top = vh_mask.sum(axis=2).astype(np.float32) * float(voxel)
    carved_top = carved_mask.sum(axis=2).astype(np.float32) * float(voxel)
    vmax_top = max(float(raw_top.max()), 1e-3)

    nx, ny, nz = vh_mask.shape
    x_lo, x_hi = float(origin[0]), float(origin[0] + (nx - 1) * voxel)
    y_lo, y_hi = float(origin[1]), float(origin[1] + (ny - 1) * voxel)
    extent_xy = [x_lo, x_hi, y_lo, y_hi]

    p_vals_mid = [round(c["p_smooth"], 2) for c in slice_comps[iz_mid]] if slice_comps[iz_mid] else []
    p_all = [c["p_smooth"] for comps in slice_comps for c in comps]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 11.0), dpi=180)
    fig.patch.set_facecolor("#0f172a")

    panels = [
        (axes[0, 0], raw_top.T, f"Raw Visual Hull — Top-Down Z Thickness\n({raw_vox:,} voxels)", "viridis", vmax_top),
        (axes[0, 1], carved_top.T, f"Adaptive Lp Superellipse — Top-Down Z Thickness\n({carved_vox:,} voxels, -{carved_pct:.1f}% carved)", "viridis", vmax_top),
        (axes[1, 0], raw_mid.T.astype(np.float32), f"Raw Visual Hull — Mid-Body XY Slice (z={z_mid_m:.2f} m)\nBBox Fill = {fill_raw_mid:.3f}", "magma", 1.0),
        (axes[1, 1], carved_mid.T.astype(np.float32), f"Adaptive Lp Superellipse — Mid-Body XY Slice (z={z_mid_m:.2f} m)\nBBox Fill = {fill_carved_mid:.3f} | Lp={p_vals_mid}", "magma", 1.0),
    ]

    for ax, img_data, title, cmap, vmax in panels:
        ax.set_facecolor("#0b1220")
        im = ax.imshow(
            img_data,
            origin="lower",
            extent=extent_xy,
            cmap=cmap,
            vmin=0.0,
            vmax=vmax,
            aspect="equal",
        )
        ax.set_title(title, color="#f1f5f9", fontsize=10.5, pad=8)
        ax.set_xlabel("World X (m)", color="#cbd5e1", fontsize=9)
        ax.set_ylabel("World Y (m)", color="#cbd5e1", fontsize=9)
        ax.tick_params(colors="#94a3b8", labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")
        cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
        cb.ax.tick_params(colors="#94a3b8", labelsize=7.5)

    # Overlay rho = 1.0 contour & component centers on carved mid-body slice
    xs_w = np.linspace(x_lo, x_hi, nx)
    ys_w = np.linspace(y_lo, y_hi, ny)
    axes[1, 1].contour(xs_w, ys_w, rho_grid[:, :, iz_mid].T, levels=[1.0], colors=["#38bdf8"], linewidths=1.2)
    for c in slice_comps[iz_mid]:
        axes[1, 1].plot(c["cx"], c["cy"], marker="+", color="#22d3ee", markersize=7, markeredgewidth=1.4)

    fig.suptitle(
        f"4-View Ortho Visual Hull vs Classical-Shading Adaptive Lp Superellipse ({nx}x{ny}x{nz}, {voxel*1000:.2f} mm/vox)",
        color="#f8fafc",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_png, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    metrics = {
        "elapsed_s": round(float(metrics_extra["elapsed_s"]), 3),
        "grid_shape": [int(nx), int(ny), int(nz)],
        "voxel_mm": round(float(voxel * 1000.0), 4),
        "raw_vh_voxels": raw_vox,
        "carved_voxels": carved_vox,
        "carved_pct": round(carved_pct, 3),
        "n_3d_components": int(metrics_extra["n_3d_components"]),
        "n_base_pts": int(metrics_extra["n_base_pts"]),
        "n_up_pts": int(metrics_extra["n_up_pts"]),
        "median_nn_mm": round(float(metrics_extra["median_nn_mm"]), 4),
        "topdown_fill_raw_mid": round(fill_raw_mid, 4),
        "topdown_fill_carved_mid": round(fill_carved_mid, 4),
        "base_median_nn_mm": round(float(metrics_extra["base_median_nn_mm"]), 4),
        "mid_slice_iz": iz_mid,
        "mid_slice_z_m": round(z_mid_m, 4),
        "p_min": round(float(min(p_all)), 3) if p_all else 2.2,
        "p_max": round(float(max(p_all)), 3) if p_all else 2.2,
    }
    out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> int:
    t0 = time.perf_counter()
    print("=" * 72, flush=True)
    print("[Step 1] 10-View Visual Hull & Adaptive Superellipse (Lp) Hull", flush=True)
    print("=" * 72, flush=True)

    views, scene_center, cam_extent = load_4view_cameras(META_PATH)
    print(f"Loaded {len(views)} views | scene_center={scene_center.tolist()} | cam_extent={cam_extent:.4f} m", flush=True)

    bbox_lo, bbox_hi = compute_tight_bbox_64(views, center=T_FULL, half_extent=2.2, grid_n=64, pad_voxels=3)
    # Test 1 Stage-1 ablation: finer carving grid, same 10 source views.
    shape, origin, span, voxel = compute_fine_grid_spec(bbox_lo, bbox_hi, max_axis=256)
    print(f"Grid {shape} | voxel={voxel*1000:.2f} mm | origin={origin.tolist()} | span={span.tolist()}", flush=True)

    vh_mask = carve_visual_hull_grid(views, origin, voxel, shape, alpha_thresh=0.15, z_min=0.25)
    print(f"Raw Visual Hull voxels: {int(vh_mask.sum()):,}", flush=True)

    base_info = build_baseline_visual_hull(
        views=views,
        vh_mask=vh_mask,
        origin=origin,
        voxel=voxel,
        scene_center=scene_center,
        cam_extent=cam_extent,
        bbox_lo=bbox_lo,
        bbox_hi=bbox_hi,
        out_npz=OUT_DIR / "init_baseline_visual_hull.npz",
        n_base=32000,
    )
    print(f"Saved init_baseline_visual_hull.npz (N={base_info['n_base_pts']}, median_nn={base_info['base_median_nn_mm']:.2f} mm)", flush=True)

    up_info = build_adaptive_superellipse_hull(
        views=views,
        vh_mask=vh_mask,
        origin=origin,
        voxel=voxel,
        span=span,
        scene_center=scene_center,
        cam_extent=cam_extent,
        bbox_lo=bbox_lo,
        bbox_hi=bbox_hi,
        out_npz=OUT_DIR / "init_connected_superellipse.npz",
        n_up=50000,
    )
    print(
        f"Saved init_connected_superellipse.npz (N={up_info['n_up_pts']}, "
        f"3D comps={up_info['n_3d_components']}, median_nn={up_info['median_nn_mm']:.2f} mm)",
        flush=True,
    )

    elapsed = time.perf_counter() - t0
    metrics = save_comparison_plot_and_metrics(
        vh_mask=vh_mask,
        carved_mask=up_info["carved_mask"],
        rho_grid=up_info["rho_grid"],
        slice_comps=up_info["slice_comps"],
        origin=origin,
        voxel=voxel,
        out_png=OUT_DIR / "step1_hull_comparison_topdown.png",
        out_json=OUT_DIR / "step1_hull_metrics.json",
        metrics_extra={
            "elapsed_s": elapsed,
            "n_3d_components": up_info["n_3d_components"],
            "n_base_pts": base_info["n_base_pts"],
            "n_up_pts": up_info["n_up_pts"],
            "median_nn_mm": up_info["median_nn_mm"],
            "base_median_nn_mm": base_info["base_median_nn_mm"],
        },
    )
    print(f"[DONE in {elapsed:.2f}s] Metrics: {json.dumps(metrics)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
