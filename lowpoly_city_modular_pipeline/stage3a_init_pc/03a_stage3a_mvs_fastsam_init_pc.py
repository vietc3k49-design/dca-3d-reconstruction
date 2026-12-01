from __future__ import annotations

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mod_s3a_01_mvs_and_adaptive_pc import (
    adaptive_two_tier_voxel_downsample,
    backfill_median_rgb_1536,
    estimate_and_orient_normals,
    gpu_alpha_visual_hull_and_fastsam_vote,
    load_colmap_extrinsics_intrinsics,
    read_colmap_ply_xyz_normal_rgb,
    uniform_voxel_downsample_matched,
    write_ply_xyz_normal_rgb,
)


PIPE_ROOT = SCRIPT_DIR.parent
STAGE2_SPARSE_DIR = PIPE_ROOT / "stage2_sfm" / "clean_colmap_scene" / "sparse" / "0"
STAGE2_DCA_PLY = PIPE_ROOT / "stage2_sfm" / "sparse_dca_refined.ply"
SRC_IMG_DIR = PIPE_ROOT / "capture_1536" / "images"
PRIORITY_DIR = PIPE_ROOT / "stage1_detect_v2_fastsam" / "priority_maps"
COLMAP_EXE = Path(r"C:\doan\tools\colmap\bin\colmap.exe")

MVS_RGB_DIR = SCRIPT_DIR / "mvs_rgb_1536"
MVS_WS_DIR = SCRIPT_DIR / "mvs_ws"
MVS_RAW_PLY = SCRIPT_DIR / "mvs_raw_fused.ply"

OUT_ADAPTIVE_PLY = SCRIPT_DIR / "init_point_cloud.ply"
OUT_UNIFORM_PLY = SCRIPT_DIR / "init_pc_uniform_baseline.ply"
OUT_META_NPZ = SCRIPT_DIR / "init_point_cloud_meta.npz"
OUT_SUMMARY_JSON = SCRIPT_DIR / "stage3a_summary.json"


def _run_colmap_cmd(cmd: List[str], step_label: str) -> float:
    """Run a COLMAP CLI command, streaming output and raising on non-zero exit."""
    print(f"\n[{step_label}] Running: {' '.join(cmd)}")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    elapsed = time.perf_counter() - t0
    if proc.stdout:
        lines = proc.stdout.strip().splitlines()
        tail = lines[-20:] if len(lines) > 20 else lines
        for ln in tail:
            print(f"  | {ln}")
    if proc.returncode != 0:
        raise RuntimeError(f"{step_label} failed with exit code {proc.returncode}")
    print(f"[{step_label}] Completed in {elapsed:.2f}s")
    return elapsed


def step_3a1_premultiply_rgba(names: List[str], src_img_dir: Path, out_rgb_dir: Path) -> float:
    """Premultiply RGBA images onto black background (zeroing pixels with alpha <= 8)."""
    t0 = time.perf_counter()
    if out_rgb_dir.exists():
        shutil.rmtree(out_rgb_dir)
    out_rgb_dir.mkdir(parents=True, exist_ok=True)

    for name in names:
        src_p = src_img_dir / name
        bgra = cv2.imread(str(src_p), cv2.IMREAD_UNCHANGED)
        if bgra is None:
            raise FileNotFoundError(f"Missing source RGBA image: {src_p}")
        if bgra.ndim == 2:
            out_bgr = np.stack([bgra, bgra, bgra], axis=2)
        elif bgra.shape[2] >= 4:
            alpha = bgra[:, :, 3]
            fg = alpha > 8
            a_scale = (alpha.astype(np.float32) / 255.0)[:, :, None]
            premult = np.round(bgra[:, :, :3].astype(np.float32) * a_scale).clip(0, 255).astype(np.uint8)
            out_bgr = np.zeros_like(bgra[:, :, :3])
            out_bgr[fg] = premult[fg]
        else:
            out_bgr = bgra[:, :, :3]
        ok = cv2.imwrite(str(out_rgb_dir / name), out_bgr)
        if not ok:
            raise RuntimeError(f"Failed writing premultiplied image: {out_rgb_dir / name}")

    elapsed = time.perf_counter() - t0
    print(f"[Step 3a.1] Premultiplied {len(names)} RGBA images into {out_rgb_dir} in {elapsed:.2f}s")
    return elapsed


def step_3a2_undistort(colmap_exe: Path, rgb_dir: Path, sparse_dir: Path, ws_dir: Path) -> float:
    """Run colmap image_undistorter at max_image_size=768 and remove temporary premultiplied dir."""
    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    ws_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(colmap_exe), "image_undistorter",
        "--image_path", str(rgb_dir),
        "--input_path", str(sparse_dir),
        "--output_path", str(ws_dir),
        "--output_type", "COLMAP",
        "--max_image_size", "768",
        "--num_patch_match_src_images", "16",
    ]
    elapsed = _run_colmap_cmd(cmd, "Step 3a.2 image_undistorter")

    if rgb_dir.exists():
        shutil.rmtree(rgb_dir)
        print(f"[Step 3a.2] Removed temporary folder {rgb_dir} to save disk space")
    return elapsed


def step_3a3_patch_match_stereo(colmap_exe: Path, ws_dir: Path) -> float:
    """Run COLMAP CUDA patch_match_stereo."""
    cmd = [
        str(colmap_exe), "patch_match_stereo",
        "--workspace_path", str(ws_dir),
        "--workspace_format", "COLMAP",
        "--PatchMatchStereo.max_image_size", "768",
        "--PatchMatchStereo.gpu_index", "0",
        "--PatchMatchStereo.window_radius", "5",
        "--PatchMatchStereo.num_samples", "15",
        "--PatchMatchStereo.num_iterations", "5",
        "--PatchMatchStereo.geom_consistency", "1",
        "--PatchMatchStereo.filter", "1",
        "--PatchMatchStereo.filter_min_ncc", "0.08",
        "--PatchMatchStereo.filter_min_num_consistent", "2",
        "--PatchMatchStereo.cache_size", "4",
        "--log_target", "stderr",
    ]
    return _run_colmap_cmd(cmd, "Step 3a.3 patch_match_stereo")


def step_3a4_stereo_fusion(colmap_exe: Path, ws_dir: Path, out_ply: Path, min_points_thresh: int = 30000) -> Dict:
    """Run COLMAP stereo_fusion (geometric, with photometric fallback if < 30,000 points)."""
    def _build_cmd(input_type: str, min_num_pixels: int) -> List[str]:
        return [
            str(colmap_exe), "stereo_fusion",
            "--workspace_path", str(ws_dir),
            "--workspace_format", "COLMAP",
            "--input_type", input_type,
            "--output_type", "PLY",
            "--output_path", str(out_ply),
            "--StereoFusion.max_image_size", "768",
            "--StereoFusion.min_num_pixels", str(min_num_pixels),
            "--StereoFusion.max_reproj_error", "2.5",
            "--StereoFusion.max_depth_error", "0.015",
            "--StereoFusion.cache_size", "4",
            "--log_target", "stderr",
        ]

    t_geom = _run_colmap_cmd(_build_cmd("geometric", 3), "Step 3a.4 stereo_fusion (geometric)")
    xyz, nrm, rgb = read_colmap_ply_xyz_normal_rgb(out_ply) if out_ply.exists() else (
        np.zeros((0, 3), dtype=np.float32),
        np.zeros((0, 3), dtype=np.float32),
        np.zeros((0, 3), dtype=np.uint8),
    )
    fusion_mode = "geometric"
    t_photo = 0.0

    if len(xyz) < min_points_thresh:
        print(f"[Step 3a.4] Geometric fusion yielded {len(xyz)} < {min_points_thresh} pts; running photometric fallback...")
        t_photo = _run_colmap_cmd(_build_cmd("photometric", 2), "Step 3a.4 stereo_fusion (photometric fallback)")
        xyz, nrm, rgb = read_colmap_ply_xyz_normal_rgb(out_ply)
        fusion_mode = "photometric_fallback"

    return {
        "fusion_mode": fusion_mode,
        "raw_mvs_count": int(len(xyz)),
        "time_geometric_s": round(t_geom, 3),
        "time_photometric_fallback_s": round(t_photo, 3),
        "xyz": xyz,
        "normals": nrm,
        "rgb": rgb,
    }


def _compute_surface_density_gain(xyz: np.ndarray, priority_tier: np.ndarray, source_flag: np.ndarray) -> float:
    """Measure 2D surface density ratio (tier 2 vs tier 0) via median nearest-neighbor distance."""
    mvs_mask = source_flag == 0
    t2 = xyz[mvs_mask & (priority_tier == 2)]
    t0 = xyz[mvs_mask & (priority_tier == 0)]
    if len(t2) < 10 or len(t0) < 10:
        return 0.0
    d2, _ = cKDTree(t2).query(t2, k=2)
    d0, _ = cKDTree(t0).query(t0, k=2)
    nn2 = float(np.median(d2[:, 1]))
    nn0 = float(np.median(d0[:, 1]))
    if nn2 <= 1e-12:
        return 0.0
    return float((nn0 / nn2) ** 2)


def run_stage3a(
    target_points: int = 110000,
    coarse_ratio: float = 1.75,
    skip_mvs: bool = False,
    force_cpu: bool = False,
) -> Dict:
    """Execute full Stage 3a pipeline."""
    t_all = time.perf_counter()

    # Validate inputs from Stage 1 & Stage 2
    for req_path, label in [
        (STAGE2_SPARSE_DIR / "cameras.bin", "Stage 2 cameras.bin"),
        (STAGE2_SPARSE_DIR / "images.bin", "Stage 2 images.bin"),
        (STAGE2_DCA_PLY, "Stage 2 sparse_dca_refined.ply"),
        (SRC_IMG_DIR, "capture_1536/images"),
        (PRIORITY_DIR, "stage1_detect_v2_fastsam/priority_maps"),
    ]:
        if not req_path.exists():
            raise FileNotFoundError(f"Required input missing ({label}): {req_path}")
    if not skip_mvs and not COLMAP_EXE.exists():
        raise FileNotFoundError(f"COLMAP executable not found: {COLMAP_EXE}")

    R, C, K, names, res_hw = load_colmap_extrinsics_intrinsics(STAGE2_SPARSE_DIR)
    print(f"[Stage 3a] Loaded {len(names)} registered views at resolution {res_hw} from {STAGE2_SPARSE_DIR}")

    timings: Dict[str, float] = {}
    if not skip_mvs:
        timings["step_3a1_premultiply_s"] = round(step_3a1_premultiply_rgba(names, SRC_IMG_DIR, MVS_RGB_DIR), 3)
        timings["step_3a2_undistort_s"] = round(step_3a2_undistort(COLMAP_EXE, MVS_RGB_DIR, STAGE2_SPARSE_DIR, MVS_WS_DIR), 3)
        timings["step_3a3_patch_match_s"] = round(step_3a3_patch_match_stereo(COLMAP_EXE, MVS_WS_DIR), 3)
        fus = step_3a4_stereo_fusion(COLMAP_EXE, MVS_WS_DIR, MVS_RAW_PLY)
        timings["step_3a4_fusion_geom_s"] = fus["time_geometric_s"]
        timings["step_3a4_fusion_photo_s"] = fus["time_photometric_fallback_s"]
        fusion_mode = fus["fusion_mode"]
        raw_xyz, raw_nrm, raw_rgb = fus["xyz"], fus["normals"], fus["rgb"]
    else:
        if not MVS_RAW_PLY.exists():
            raise FileNotFoundError(f"--skip-mvs requested but {MVS_RAW_PLY} does not exist")
        t_rd = time.perf_counter()
        raw_xyz, raw_nrm, raw_rgb = read_colmap_ply_xyz_normal_rgb(MVS_RAW_PLY)
        timings["step_3a4_read_cached_ply_s"] = round(time.perf_counter() - t_rd, 3)
        fusion_mode = "cached_raw_ply"

    dca_xyz, dca_nrm, dca_rgb = read_colmap_ply_xyz_normal_rgb(STAGE2_DCA_PLY)
    print(f"[Stage 3a] Raw MVS points: {len(raw_xyz):,} | DCA anchor points: {len(dca_xyz):,}")

    dev = "cpu" if force_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Step 3a.5a: GPU Alpha Visual Hull + Visibility-Aware FastSAM Priority Voting
    t0 = time.perf_counter()
    keep_mask, mvs_tier, mvs_vis, mvs_vf, hull_stats = gpu_alpha_visual_hull_and_fastsam_vote(
        raw_xyz, R, C, K, names, SRC_IMG_DIR, PRIORITY_DIR,
        res_hw=res_hw, eval_size=512, zbuf_size=384,
        alpha_thresh=16, dilate_px=1, min_fg_frac=0.97, min_in_frame=2,
        z_tol_rel=0.015, device=dev, view_batch_size=8,
    )
    mvs_xyz = raw_xyz[keep_mask]
    mvs_nrm = raw_nrm[keep_mask]
    mvs_rgb = raw_rgb[keep_mask]

    # Vote FastSAM tiers on DCA anchors too (without hull rejection, preserving 100% of anchors)
    _, dca_tier, dca_vis, dca_vf, _ = gpu_alpha_visual_hull_and_fastsam_vote(
        dca_xyz, R, C, K, names, SRC_IMG_DIR, PRIORITY_DIR,
        res_hw=res_hw, eval_size=512, zbuf_size=384,
        alpha_thresh=16, dilate_px=2, min_fg_frac=0.0, min_in_frame=0,
        z_tol_rel=0.015, device=dev, view_batch_size=8,
    )
    timings["step_3a5_hull_and_vote_s"] = round(time.perf_counter() - t0, 3)
    print(
        f"[Step 3a.5a] Visual hull kept {len(mvs_xyz):,}/{len(raw_xyz):,} MVS pts "
        f"(rejected {hull_stats['rejected_points']:,}, tiers={hull_stats['tier_counts']})"
    )

    # Step 3a.5b: Adaptive 3-tier voxel downsample + Matched uniform baseline
    t0 = time.perf_counter()
    ad_res = adaptive_two_tier_voxel_downsample(
        mvs_xyz, mvs_nrm, mvs_rgb, mvs_tier,
        dca_xyz, dca_nrm, dca_rgb,
        target_points=target_points, coarse_ratio=coarse_ratio,
        vis_count=mvs_vis, high_vote_frac=mvs_vf,
        dca_tier=dca_tier, dca_vis_count=dca_vis, dca_vote_frac=dca_vf,
    )
    unif_res = uniform_voxel_downsample_matched(
        mvs_xyz, mvs_nrm, mvs_rgb,
        dca_xyz, dca_nrm, dca_rgb,
        target_points=len(ad_res["xyz"]),
    )
    timings["step_3a5_voxel_downsample_s"] = round(time.perf_counter() - t0, 3)

    # Step 3a.5c: Normal estimation & camera orientation
    t0 = time.perf_counter()
    ad_normals = estimate_and_orient_normals(ad_res["xyz"], ad_res["normals"], R, C, K)
    unif_normals = estimate_and_orient_normals(unif_res["xyz"], unif_res["normals"], R, C, K)
    timings["step_3a5_normals_s"] = round(time.perf_counter() - t0, 3)

    # Step 3a.5d: Crisp 1536px median RGB backfill
    t0 = time.perf_counter()
    ad_rgb = backfill_median_rgb_1536(
        ad_res["xyz"], R, C, K, names, SRC_IMG_DIR,
        zbuf_size=384, z_tol_rel=0.015, fallback_rgb=ad_res["rgb"], device=dev,
    )
    unif_rgb = backfill_median_rgb_1536(
        unif_res["xyz"], R, C, K, names, SRC_IMG_DIR,
        zbuf_size=384, z_tol_rel=0.015, fallback_rgb=unif_res["rgb"], device=dev,
    )
    timings["step_3a5_rgb_backfill_s"] = round(time.perf_counter() - t0, 3)

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        if (dev == "cuda" and torch.cuda.is_available())
        else 0.0
    )

    # Write PLYs, NPZ metadata, and summary JSON
    t0 = time.perf_counter()
    write_ply_xyz_normal_rgb(OUT_ADAPTIVE_PLY, ad_res["xyz"], ad_normals, ad_rgb, binary=True)
    write_ply_xyz_normal_rgb(OUT_UNIFORM_PLY, unif_res["xyz"], unif_normals, unif_rgb, binary=True)

    np.savez_compressed(
        OUT_META_NPZ,
        xyz=ad_res["xyz"].astype(np.float32),
        normals=ad_normals.astype(np.float32),
        rgb=ad_rgb.astype(np.uint8),
        priority_tier=ad_res["priority_tier"].astype(np.uint8),
        fastsam_vote_frac=ad_res["fastsam_vote_frac"].astype(np.float32),
        vis_count=ad_res["vis_count"].astype(np.int32),
        source_flag=ad_res["source_flag"].astype(np.uint8),
        unif_xyz=unif_res["xyz"].astype(np.float32),
        unif_rgb=unif_rgb.astype(np.uint8),
        unif_normals=unif_normals.astype(np.float32),
        unif_source_flag=unif_res["source_flag"].astype(np.uint8),
    )
    timings["step_3a5_write_outputs_s"] = round(time.perf_counter() - t0, 3)
    timings["total_stage3a_s"] = round(time.perf_counter() - t_all, 3)

    measured_density_gain = _compute_surface_density_gain(
        ad_res["xyz"], ad_res["priority_tier"], ad_res["source_flag"]
    )
    theoretical_density_gain = float((ad_res["v_coarse"] / max(ad_res["v_fine"], 1e-12)) ** 2)

    out_tier_counts = {
        "0": int((ad_res["priority_tier"] == 0).sum()),
        "1": int((ad_res["priority_tier"] == 1).sum()),
        "2": int((ad_res["priority_tier"] == 2).sum()),
    }

    summary = {
        "stage": "stage3a_mvs_fastsam_init_pc",
        "device": dev,
        "fusion_mode": fusion_mode,
        "num_views": len(names),
        "raw_mvs_count": int(len(raw_xyz)),
        "post_hull_mvs_count": int(len(mvs_xyz)),
        "hull_rejected_count": int(hull_stats["rejected_points"]),
        "hull_rejection_frac": round(float(hull_stats["rejection_frac"]), 5),
        "post_hull_tier_counts": hull_stats["tier_counts"],
        "dca_anchor_count": int(len(dca_xyz)),
        "adaptive_output": {
            "total_points": int(len(ad_res["xyz"])),
            "mvs_kept": int(ad_res["mvs_kept"]),
            "dca_kept": int(ad_res["dca_kept"]),
            "mvs_dedup_removed": int(ad_res["mvs_dedup_removed"]),
            "tier_counts": out_tier_counts,
            "v_fine": float(ad_res["v_fine"]),
            "v_mid": float(ad_res["v_mid"]),
            "v_coarse": float(ad_res["v_coarse"]),
            "coarse_ratio": float(coarse_ratio),
        },
        "uniform_baseline": {
            "total_points": int(len(unif_res["xyz"])),
            "mvs_kept": int(unif_res["mvs_kept"]),
            "dca_kept": int(unif_res["dca_kept"]),
            "mvs_dedup_removed": int(unif_res["mvs_dedup_removed"]),
            "v_unif": float(unif_res["v_unif"]),
            "count_diff_frac": round(
                abs(len(unif_res["xyz"]) - len(ad_res["xyz"])) / max(1, len(ad_res["xyz"])), 5
            ),
        },
        "density_gain_tier2_vs_tier0": {
            "theoretical_area_ratio": round(theoretical_density_gain, 3),
            "measured_nn_area_ratio": round(measured_density_gain, 3),
        },
        "peak_vram_mb": round(max(peak_vram_mb, float(hull_stats["peak_vram_mb"])), 2),
        "timings_s": timings,
        "artifacts": {
            "init_point_cloud_ply": str(OUT_ADAPTIVE_PLY),
            "init_pc_uniform_baseline_ply": str(OUT_UNIFORM_PLY),
            "init_point_cloud_meta_npz": str(OUT_META_NPZ),
        },
    }
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Stage 3a Complete ===")
    print(f"  Adaptive PC : {len(ad_res['xyz']):,} pts -> {OUT_ADAPTIVE_PLY}")
    print(f"  Uniform PC  : {len(unif_res['xyz']):,} pts -> {OUT_UNIFORM_PLY}")
    print(f"  Tiers (out) : {out_tier_counts}")
    print(f"  Voxels      : v_fine={ad_res['v_fine']:.5f}, v_mid={ad_res['v_mid']:.5f}, "
          f"v_coarse={ad_res['v_coarse']:.5f}, v_unif={unif_res['v_unif']:.5f}")
    print(f"  Density gain: theoretical={theoretical_density_gain:.2f}x, measured_NN={measured_density_gain:.2f}x")
    print(f"  Peak VRAM   : {summary['peak_vram_mb']:.1f} MB | Total time: {timings['total_stage3a_s']:.2f}s")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3a: COLMAP MVS + Alpha Visual Hull + FastSAM Adaptive Init PC")
    parser.add_argument("--target-points", type=int, default=110000, help="Target point count for adaptive/uniform outputs")
    parser.add_argument("--coarse-ratio", type=float, default=1.75, help="Coarse-to-fine voxel ratio (tier 0 vs tier 2)")
    parser.add_argument("--skip-mvs", "--reuse-mvs", dest="skip_mvs", action="store_true", help="Reuse cached mvs_raw_fused.ply and run Step 3a.5 only")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution for PyTorch filtering/backfill")
    args = parser.parse_args()
    run_stage3a(
        target_points=args.target_points,
        coarse_ratio=args.coarse_ratio,
        skip_mvs=args.skip_mvs,
        force_cpu=args.cpu,
    )


if __name__ == "__main__":
    main()
