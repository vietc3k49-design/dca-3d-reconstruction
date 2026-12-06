#!/usr/bin/env python3
"""
Stage 1 preparation for simple_japanese_tree (12 RGBA views + known Sketchfab poses).

Builds a clean, Brush-ready COLMAP scene (images/ + sparse/0/ + cameras_meta.json,
no transforms*.json) with colored Visual Hull seed points, a lightweight diagnostic
visual_hull.ply, and stage1_summary.json, while keeping the source capture read-only.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sketchfab_capture.export_colmap_priors import (  # noqa: E402
    DEFAULT_COLMAP_EXE,
    export_and_validate_priors,
    parse_model_analyzer,
    resolve_colmap_image_name,
)

DEFAULT_SOURCE = (
    REPO_ROOT
    / "sketchfab_capture"
    / "output"
    / "simple_japanese_tree_12views"
    / "res_512x512"
)
DEFAULT_OUT_DIR = Path(__file__).resolve().parent


def stage_clean_scene(source_dir: Path, clean_scene_dir: Path) -> dict[str, Any]:
    """Copy cameras_meta.json and referenced PNGs into clean_colmap_scene (source stays read-only)."""
    source_dir = source_dir.resolve()
    meta_src = source_dir / "cameras_meta.json"
    if not meta_src.is_file():
        raise FileNotFoundError(f"Missing cameras_meta.json at: {meta_src}")

    meta = json.loads(meta_src.read_text(encoding="utf-8"))
    frames = meta.get("frames", [])
    if not frames:
        raise ValueError(f"No frames found in {meta_src}")

    clean_scene_dir.mkdir(parents=True, exist_ok=True)
    # Ensure no transforms*.json exists in clean_colmap_scene (Brush must read COLMAP sparse/0)
    for stale in clean_scene_dir.glob("transforms*.json"):
        stale.unlink()

    images_dst = clean_scene_dir / "images"
    if images_dst.exists():
        shutil.rmtree(images_dst)
    images_dst.mkdir(parents=True, exist_ok=True)

    for fr in frames:
        rel = str(fr["file_path"])
        src_img = source_dir / rel
        if not src_img.is_file():
            raise FileNotFoundError(f"Missing source image: {src_img}")
        dst_rel = resolve_colmap_image_name(rel)
        dst_img = images_dst / dst_rel
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_img, dst_img)

    shutil.copy2(meta_src, clean_scene_dir / "cameras_meta.json")
    return meta


def load_views(clean_scene_dir: Path, meta: dict[str, Any], alpha_threshold: int, dilate_px: int) -> list[dict[str, Any]]:
    """Load RGBA images, build branch-preserving dilated foreground masks, and unpack poses."""
    views: list[dict[str, Any]] = []
    struct_3x3 = np.ones((3, 3), dtype=bool)
    for fr in meta["frames"]:
        img_path = clean_scene_dir / str(fr["file_path"])
        with Image.open(img_path) as im:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        h, w = rgba.shape[:2]
        alpha = rgba[:, :, 3]
        fg_raw = alpha >= alpha_threshold
        fg_mask = binary_dilation(fg_raw, structure=struct_3x3, iterations=dilate_px) if dilate_px > 0 else fg_raw
        views.append(
            {
                "name": resolve_colmap_image_name(str(fr["file_path"])),
                "width": w,
                "height": h,
                "fl_x": float(fr["fl_x"]),
                "fl_y": float(fr["fl_y"]),
                "cx": float(fr["cx"]),
                "cy": float(fr["cy"]),
                "R": np.asarray(fr["w2c_colmap_R"], dtype=np.float64),
                "t": np.asarray(fr["w2c_colmap_t"], dtype=np.float64),
                "eye": np.asarray(fr["eye"], dtype=np.float64),
                "target": np.asarray(fr["target"], dtype=np.float64),
                "rgb": rgba[:, :, :3],
                "alpha": alpha,
                "fg_mask": fg_mask,
            }
        )
    return views


def compute_orbit_bounds(views: list[dict[str, Any]]) -> tuple[np.ndarray, float]:
    """Compute cubic bounds centered on shared camera target using orbit distance & framing."""
    targets = np.stack([v["target"] for v in views], axis=0)
    eyes = np.stack([v["eye"] for v in views], axis=0)
    center = targets.mean(axis=0)
    dists = np.linalg.norm(eyes - targets, axis=1)

    # Estimate half-extent from the frustum at target distance, tightened by observed FG radius
    frustum_half = float(
        np.median(
            [
                d * max(v["cx"] / v["fl_x"], (v["width"] - v["cx"]) / v["fl_x"], v["cy"] / v["fl_y"], (v["height"] - v["cy"]) / v["fl_y"])
                for d, v in zip(dists, views)
            ]
        )
    )
    fg_half_estimates: list[float] = []
    for d, v in zip(dists, views):
        ys, xs = np.nonzero(v["fg_mask"])
        if ys.size == 0:
            continue
        max_dx = max(abs(float(xs.min()) - v["cx"]), abs(float(xs.max()) - v["cx"])) / v["fl_x"]
        max_dy = max(abs(float(ys.min()) - v["cy"]), abs(float(ys.max()) - v["cy"])) / v["fl_y"]
        fg_half_estimates.append(float(d * max(max_dx, max_dy)))

    if fg_half_estimates:
        # 12% margin around the observed foreground angular envelope, capped at full frustum
        half_extent = min(frustum_half, max(fg_half_estimates) * 1.12)
    else:
        half_extent = frustum_half
    return center, float(half_extent)


def carve_visual_hull(
    views: list[dict[str, Any]],
    center: np.ndarray,
    half_extent: float,
    grid_res: int,
    z_chunk: int = 8,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Carve binary occupancy grid via chunked CPU projection with positive-depth checks."""
    voxel_size = (2.0 * half_extent) / float(grid_res)
    axes = [
        center[i] - half_extent + (np.arange(grid_res, dtype=np.float64) + 0.5) * voxel_size
        for i in range(3)
    ]
    occ = np.zeros((grid_res, grid_res, grid_res), dtype=bool)
    gx, gy = np.meshgrid(axes[0], axes[1], indexing="ij")
    xy_flat = np.stack([gx.ravel(), gy.ravel()], axis=1)
    n_xy = xy_flat.shape[0]

    for z0 in range(0, grid_res, z_chunk):
        z1 = min(grid_res, z0 + z_chunk)
        nz = z1 - z0
        zs = np.repeat(axes[2][z0:z1], n_xy)
        pts = np.empty((nz * n_xy, 3), dtype=np.float64)
        pts[:, 0] = np.tile(xy_flat[:, 0], nz)
        pts[:, 1] = np.tile(xy_flat[:, 1], nz)
        pts[:, 2] = zs

        keep = np.ones(pts.shape[0], dtype=bool)
        for v in views:
            active = np.flatnonzero(keep)
            if active.size == 0:
                break
            p_cam = pts[active] @ v["R"].T + v["t"]
            z_cam = p_cam[:, 2]
            pos = z_cam > 1e-4
            if not np.any(pos):
                keep[active] = False
                break

            u = np.empty_like(z_cam)
            w_v = np.empty_like(z_cam)
            inv_z = np.zeros_like(z_cam)
            inv_z[pos] = 1.0 / z_cam[pos]
            u = v["fl_x"] * (p_cam[:, 0] * inv_z) + v["cx"]
            w_v = v["fl_y"] * (p_cam[:, 1] * inv_z) + v["cy"]

            ui = np.floor(u).astype(np.int32)
            vi = np.floor(w_v).astype(np.int32)
            in_bounds = pos & (ui >= 0) & (ui < v["width"]) & (vi >= 0) & (vi < v["height"])

            hit = np.zeros_like(in_bounds)
            if np.any(in_bounds):
                hit[in_bounds] = v["fg_mask"][vi[in_bounds], ui[in_bounds]]
            keep[active] = hit

        occ[:, :, z0:z1] = keep.reshape((nz, grid_res, grid_res)).transpose(1, 2, 0)

    origin = center - half_extent
    return occ, origin, voxel_size


def sample_near_surface_points(
    occ: np.ndarray,
    origin: np.ndarray,
    voxel_size: float,
    target_points: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Extract near-surface shell voxels (preserving 1-voxel branches) and sample target_points."""
    interior = np.zeros_like(occ)
    interior[1:-1, 1:-1, 1:-1] = (
        occ[1:-1, 1:-1, 1:-1]
        & occ[:-2, 1:-1, 1:-1]
        & occ[2:, 1:-1, 1:-1]
        & occ[1:-1, :-2, 1:-1]
        & occ[1:-1, 2:, 1:-1]
        & occ[1:-1, 1:-1, :-2]
        & occ[1:-1, 1:-1, 2:]
    )
    surface = occ & ~interior
    surface_count = int(surface.sum())
    if surface_count == 0:
        raise RuntimeError("Visual Hull carving produced 0 occupied voxels.")

    # Compute outward normal estimate from occupancy gradient (-grad(occ))
    occ_f = occ.astype(np.float32)
    gx, gy, gz = np.gradient(occ_f)
    grad = np.stack([-gx, -gy, -gz], axis=-1)

    ijk = np.argwhere(surface)
    # If the outer shell has fewer than 5000 voxels, include a 2nd near-surface layer if available
    if ijk.shape[0] < 5000 and int(occ.sum()) > ijk.shape[0]:
        shell2 = binary_dilation(surface, iterations=1) & occ & ~surface
        ijk_extra = np.argwhere(shell2)
        if ijk_extra.shape[0] > 0:
            ijk = np.concatenate([ijk, ijk_extra], axis=0)

    rng = np.random.default_rng(seed)
    if ijk.shape[0] > target_points:
        chosen = rng.choice(ijk.shape[0], size=target_points, replace=False)
        chosen.sort()
        ijk = ijk[chosen]

    pts = origin[None, :] + (ijk.astype(np.float64) + 0.5) * voxel_size
    normals = grad[ijk[:, 0], ijk[:, 1], ijk[:, 2]].astype(np.float64)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    valid_n = norms[:, 0] > 1e-6
    normals[valid_n] /= norms[valid_n]
    normals[~valid_n] = 0.0
    return pts, normals, surface_count


def color_points_from_views(
    pts: np.ndarray,
    normals: np.ndarray,
    views: list[dict[str, Any]],
    voxel_size: float,
    alpha_threshold: int,
) -> np.ndarray:
    """Color 3D seed points by blending visible, front-facing foreground views with z-buffer check."""
    n_pts = pts.shape[0]
    color_accum = np.zeros((n_pts, 3), dtype=np.float64)
    weight_accum = np.zeros(n_pts, dtype=np.float64)
    has_normal = np.linalg.norm(normals, axis=1) > 0.1
    z_tol = 2.5 * voxel_size

    for v in views:
        p_cam = pts @ v["R"].T + v["t"]
        z_cam = p_cam[:, 2]
        pos = z_cam > 1e-4
        if not np.any(pos):
            continue

        u = v["fl_x"] * (p_cam[:, 0] / np.where(pos, z_cam, 1.0)) + v["cx"]
        w_v = v["fl_y"] * (p_cam[:, 1] / np.where(pos, z_cam, 1.0)) + v["cy"]
        ui = np.floor(u).astype(np.int32)
        vi = np.floor(w_v).astype(np.int32)
        in_b = pos & (ui >= 0) & (ui < v["width"]) & (vi >= 0) & (vi < v["height"])
        idx = np.flatnonzero(in_b)
        if idx.size == 0:
            continue

        u_i = ui[idx]
        v_i = vi[idx]
        z_i = z_cam[idx]

        # Coarse half-res z-buffer so occluded back-facing samples don't bleed onto the front
        zh = max(1, v["height"] // 2)
        zw = max(1, v["width"] // 2)
        zbuf = np.full((zh, zw), np.inf, dtype=np.float64)
        np.minimum.at(zbuf, (v_i // 2, u_i // 2), z_i)
        visible = z_i <= (zbuf[v_i // 2, u_i // 2] + z_tol)

        alpha_i = v["alpha"][v_i, u_i].astype(np.float64)
        rgb_i = v["rgb"][v_i, u_i].astype(np.float64)

        # Prefer solid foreground pixels; allow tiny fallback weight on dilated 1px edge
        alpha_w = np.where(alpha_i >= alpha_threshold, (alpha_i / 255.0) ** 2, 1e-3)
        vis_w = np.where(visible, 1.0, 0.05)

        view_dir = v["eye"][None, :] - pts[idx]
        view_dir /= np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-8)
        cos_ang = np.sum(normals[idx] * view_dir, axis=1)
        front_w = np.where(has_normal[idx], np.clip(cos_ang, 0.05, 1.0), 0.5)

        w_total = alpha_w * vis_w * front_w
        color_accum[idx] += rgb_i * w_total[:, None]
        weight_accum[idx] += w_total

    valid = weight_accum > 0.0
    rgb_out = np.full((n_pts, 3), 128.0, dtype=np.float64)
    rgb_out[valid] = color_accum[valid] / weight_accum[valid, None]
    return np.clip(np.rint(rgb_out), 0, 255).astype(np.uint8)


def write_points3d_txt(path: Path, pts: np.ndarray, rgb: np.ndarray) -> None:
    """Write colored 3D seed points in COLMAP points3D.txt format."""
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write(f"# Number of points: {pts.shape[0]}, mean track length: 0\n")
        for pid, (p, c) in enumerate(zip(pts, rgb), start=1):
            f.write(f"{pid} {p[0]:.9g} {p[1]:.9g} {p[2]:.9g} {int(c[0])} {int(c[1])} {int(c[2])} 0\n")


def write_binary_ply(path: Path, pts: np.ndarray, rgb: np.ndarray) -> None:
    """Write a lightweight binary little-endian XYZ+RGB PLY diagnostic."""
    n = pts.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    pts_f32 = np.ascontiguousarray(pts, dtype=np.float32)
    rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
    with path.open("wb") as f:
        f.write(header)
        for i in range(n):
            f.write(
                struct.pack(
                    "<fffBBB",
                    float(pts_f32[i, 0]),
                    float(pts_f32[i, 1]),
                    float(pts_f32[i, 2]),
                    int(rgb_u8[i, 0]),
                    int(rgb_u8[i, 1]),
                    int(rgb_u8[i, 2]),
                )
            )


def convert_and_analyze_colmap(sparse_dir: Path, colmap_exe: Path) -> dict[str, Any]:
    """Convert COLMAP TXT model to BIN in-place (for Brush) and run model_analyzer."""
    if not colmap_exe.is_file():
        return {"executed": False, "reason": f"colmap.exe not found at {colmap_exe}"}

    proc_conv = subprocess.run(
        [
            str(colmap_exe),
            "model_converter",
            "--input_path",
            str(sparse_dir),
            "--output_path",
            str(sparse_dir),
            "--output_type",
            "BIN",
            "--log_target",
            "stderr",
        ],
        capture_output=True,
        text=True,
    )
    if proc_conv.returncode != 0:
        conv_log = (proc_conv.stdout + "\n" + proc_conv.stderr).strip()
        raise RuntimeError(f"colmap model_converter failed:\n{conv_log}")

    proc_an = subprocess.run(
        [str(colmap_exe), "model_analyzer", "--path", str(sparse_dir), "--log_target", "stderr"],
        capture_output=True,
        text=True,
    )
    an_text = (proc_an.stdout + "\n" + proc_an.stderr).strip()
    if proc_an.returncode != 0:
        raise RuntimeError(f"colmap model_analyzer failed:\n{an_text}")

    parsed = parse_model_analyzer(an_text)
    parsed["executed"] = True
    parsed["bin_files"] = sorted(p.name for p in sparse_dir.glob("*.bin"))
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Prepare Stage 1 Brush-ready COLMAP scene with Visual Hull seeds."
    )
    p.add_argument("--source", type=str, default=str(DEFAULT_SOURCE), help="Read-only source capture dir.")
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR), help="Project run root directory.")
    p.add_argument("--grid-res", type=int, default=104, help="Visual Hull voxel grid resolution per axis (default: 104).")
    p.add_argument("--target-points", type=int, default=8000, help="Target near-surface seed point count (default: 8000).")
    p.add_argument("--alpha-threshold", type=int, default=16, help="Alpha threshold [0..255] for foreground (default: 16).")
    p.add_argument("--dilate-px", type=int, default=1, help="2D mask dilation radius in pixels (default: 1).")
    p.add_argument("--colmap-exe", type=str, default=DEFAULT_COLMAP_EXE, help="Path to colmap.exe.")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for deterministic subsampling (default: 42).")
    return p


def main() -> int:
    t0 = time.perf_counter()
    args = build_arg_parser().parse_args()
    source_dir = Path(args.source).resolve()
    out_dir = Path(args.out_dir).resolve()
    colmap_exe = Path(args.colmap_exe)
    clean_scene_dir = out_dir / "clean_colmap_scene"
    sparse_dir = clean_scene_dir / "sparse" / "0"

    # 1. Stage read-only capture into clean_colmap_scene/
    meta = stage_clean_scene(source_dir=source_dir, clean_scene_dir=clean_scene_dir)
    if sparse_dir.exists():
        shutil.rmtree(sparse_dir)

    # 2. Reuse export_colmap_priors.py on clean_colmap_scene/ -> sparse/0/{cameras,images,points3D}.txt
    priors_report = export_and_validate_priors(
        res_dir=clean_scene_dir,
        out_subdir="sparse/0",
        colmap_exe=colmap_exe,
        check_sift=False,
    )
    aux_summary = clean_scene_dir / "colmap_priors_summary.json"
    if aux_summary.is_file():
        aux_summary.unlink()

    # 3. Carve Visual Hull on modest grid and sample colored near-surface seed points
    views = load_views(
        clean_scene_dir=clean_scene_dir,
        meta=meta,
        alpha_threshold=args.alpha_threshold,
        dilate_px=args.dilate_px,
    )
    center, half_extent = compute_orbit_bounds(views)
    occ, origin, voxel_size = carve_visual_hull(
        views=views,
        center=center,
        half_extent=half_extent,
        grid_res=args.grid_res,
    )
    pts, normals, surface_count = sample_near_surface_points(
        occ=occ,
        origin=origin,
        voxel_size=voxel_size,
        target_points=args.target_points,
        seed=args.seed,
    )
    rgb = color_points_from_views(
        pts=pts,
        normals=normals,
        views=views,
        voxel_size=voxel_size,
        alpha_threshold=args.alpha_threshold,
    )

    # 4. Write points3D.txt, convert to COLMAP BIN, and write diagnostic PLY
    write_points3d_txt(sparse_dir / "points3D.txt", pts, rgb)
    colmap_an = convert_and_analyze_colmap(sparse_dir=sparse_dir, colmap_exe=colmap_exe)

    ply_path = out_dir / "visual_hull.ply"
    write_binary_ply(ply_path, pts, rgb)

    bbox_min = pts.min(axis=0)
    bbox_max = pts.max(axis=0)
    elapsed_s = time.perf_counter() - t0

    registered_views = int(colmap_an.get("registered_images", priors_report["num_frames"]))
    summary: dict[str, Any] = {
        "elapsed_s": round(elapsed_s, 4),
        "registered_views": registered_views,
        "total_views": int(priors_report["num_frames"]),
        "seed_point_count": int(pts.shape[0]),
        "bbox": {
            "min": [round(float(v), 6) for v in bbox_min],
            "max": [round(float(v), 6) for v in bbox_max],
            "extent": [round(float(v), 6) for v in (bbox_max - bbox_min)],
            "center": [round(float(v), 6) for v in (0.5 * (bbox_min + bbox_max))],
        },
        "visual_hull": {
            "grid_res": int(args.grid_res),
            "target_center": [round(float(v), 6) for v in center],
            "half_extent": round(float(half_extent), 6),
            "voxel_size": round(float(voxel_size), 6),
            "alpha_threshold": int(args.alpha_threshold),
            "dilate_px": int(args.dilate_px),
            "occupied_voxels": int(occ.sum()),
            "surface_voxels": int(surface_count),
        },
        "pose_validation": priors_report["validation"],
        "colmap_model_analyzer": colmap_an,
        "paths": {
            "source_readonly": str(source_dir),
            "clean_colmap_scene": str(clean_scene_dir),
            "images_dir": str(clean_scene_dir / "images"),
            "sparse_0_dir": str(sparse_dir),
            "cameras_meta_json": str(clean_scene_dir / "cameras_meta.json"),
            "visual_hull_ply": str(ply_path),
            "stage1_summary_json": str(out_dir / "stage1_summary.json"),
        },
    }
    summary_path = out_dir / "stage1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 70)
    print(" STAGE 1 PREPARATION COMPLETE (simple_japanese_tree)")
    print("=" * 70)
    print(f" - Clean COLMAP Scene : {clean_scene_dir}")
    print(f" - Registered Views   : {registered_views}/{priors_report['num_frames']}")
    print(f" - Visual Hull Grid   : {args.grid_res}^3 (voxel={voxel_size:.4f}, occ={int(occ.sum())}, surface={surface_count})")
    print(f" - Seed Points        : {pts.shape[0]} (written to points3D.txt + BIN + visual_hull.ply)")
    print(f" - Seed BBox Min/Max  : {summary['bbox']['min']} -> {summary['bbox']['max']}")
    print(f" - Elapsed Time       : {elapsed_s:.3f}s")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
