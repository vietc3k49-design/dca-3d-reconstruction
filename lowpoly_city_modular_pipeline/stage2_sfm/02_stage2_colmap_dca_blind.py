#!/usr/bin/env python3
"""
Stage 2: Purely Geometric Blind SfM (COLMAP 4.2.1 SIFT + C++ Stochastic DCA-BA).

Zero semantic class deletion and zero ground-truth pose leakage into optimization.
GT cameras_meta.json is loaded strictly for post-hoc evaluation metrics and
for populating the diagnostic reference fields of SDCABIN1 while --anchors 0 is enforced.
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import json
import os
import shutil
import sqlite3
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from mod_s2_colmap_dca_io import (
    backfill_true_rgb_from_images,
    cauchy_cost,
    eval_vs_gt,
    load_sketchfab_gt_for_names,
    project,
    read_colmap_bin,
    read_sdca_state,
    similarity,
    transform_sim3,
    write_colmap_sparse_txt,
    write_ply_xyzrgb,
    write_sdcabin1,
)

DEFAULT_STAGE2_DIR = _THIS_DIR
DEFAULT_PIPE_DIR = _THIS_DIR.parent
DEFAULT_SRC_IMG_DIR = DEFAULT_PIPE_DIR / "capture_1536" / "images"
DEFAULT_GT_META_PATH = DEFAULT_PIPE_DIR / "gt_eval" / "cameras_meta.json"
DEFAULT_COLMAP_EXE = Path(r"C:\doan\tools\colmap\bin\colmap.exe")
DEFAULT_SOLVER_BIN = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\stochastic_dca_ryzen5.exe")


def run_step(name: str, cmd: list[str], log_path: Path, env: dict[str, str] | None = None) -> tuple[float, str]:
    """Run a subprocess command synchronously, write combined output to log_path, and check exit code."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Stage2] >>> Running {name} ...", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    elapsed = time.perf_counter() - t0
    combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    log_path.write_text(combined + "\n", encoding="utf-8")
    if proc.returncode != 0:
        tail = combined[-2500:] if len(combined) > 2500 else combined
        raise RuntimeError(f"{name} failed (exit={proc.returncode}):\n{tail}")
    print(f"[Stage2] <<< Finished {name} in {elapsed:.2f}s", flush=True)
    return elapsed, combined


def create_foreground_roi_pgms(
    src_img_dir: Path,
    roi_pgm_dir: Path,
    alpha_threshold: int = 16,
    pad: int = 16,
    align: int = 8,
) -> tuple[dict[str, tuple[int, int, int, int]], tuple[int, int]]:
    """
    Step 2.1: Premultiply RGB by alpha (alpha > alpha_threshold), convert to grayscale,
    crop tight foreground bbox with pad aligned to 8px multiples, and write <stem>.pgm.
    Returns (offsets_by_stem, (width, height)).
    """
    if roi_pgm_dir.exists():
        shutil.rmtree(roi_pgm_dir)
    roi_pgm_dir.mkdir(parents=True, exist_ok=True)

    png_paths = sorted(src_img_dir.glob("*.png"))
    if not png_paths:
        raise FileNotFoundError(f"No PNG images found in {src_img_dir}")

    offsets: dict[str, tuple[int, int, int, int]] = {}
    img_wh: tuple[int, int] | None = None

    for p in png_paths:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None or img.ndim != 3 or img.shape[2] < 4:
            raise ValueError(f"Expected 4-channel RGBA PNG at {p}")
        H, W = int(img.shape[0]), int(img.shape[1])
        if img_wh is None:
            img_wh = (W, H)
        elif img_wh != (W, H):
            raise ValueError(f"Resolution mismatch at {p}: {(W, H)} != {img_wh}")

        bgr = img[:, :, :3]
        alpha = img[:, :, 3]
        fg = alpha > alpha_threshold
        alpha_f = np.where(fg, alpha.astype(np.float32) / 255.0, 0.0)[:, :, None]
        bgr_premul = np.clip(np.round(bgr.astype(np.float32) * alpha_f), 0, 255).astype(np.uint8)
        gray = cv2.cvtColor(bgr_premul, cv2.COLOR_BGR2GRAY)

        ys, xs = np.nonzero(fg)
        if xs.size == 0:
            x0, y0, x1, y1 = 0, 0, W, H
        else:
            x_min, x_max = int(xs.min()), int(xs.max()) + 1
            y_min, y_max = int(ys.min()), int(ys.max()) + 1
            x0 = max(0, ((x_min - pad) // align) * align)
            y0 = max(0, ((y_min - pad) // align) * align)
            x1 = min(W, ((x_max + pad + align - 1) // align) * align)
            y1 = min(H, ((y_max + pad + align - 1) // align) * align)

        roi = gray[y0:y1, x0:x1]
        out_pgm = roi_pgm_dir / f"{p.stem}.pgm"
        if not cv2.imwrite(str(out_pgm), roi):
            raise RuntimeError(f"Failed to write {out_pgm}")
        offsets[p.stem] = (x0, y0, x1 - x0, y1 - y0)

    assert img_wh is not None
    return offsets, img_wh


def shift_keypoints_and_unify_pinhole_db(
    db_path: Path,
    offsets_by_stem: dict[str, tuple[int, int, int, int]],
    width: int = 1536,
    height: int = 1536,
) -> dict[str, int]:
    """
    Step 2.3: Shift keypoints (x, y) by (+x0, +y0) and unify cameras/rigs/frames/images
    in COLMAP database.db to a single shared PINHOLE camera (camera_id=1).
    """
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        required = {"cameras", "images", "keypoints"}
        missing = required - tables
        if missing:
            raise RuntimeError(f"COLMAP database missing required tables: {sorted(missing)}")

        img_rows = conn.execute("SELECT image_id, name FROM images ORDER BY image_id").fetchall()
        shifted_imgs = 0
        shifted_kps = 0
        for image_id, name in img_rows:
            stem = Path(str(name)).stem
            if stem not in offsets_by_stem:
                raise KeyError(f"No ROI offset found for image {name!r} (stem={stem!r})")
            x0, y0, _, _ = offsets_by_stem[stem]
            kp_row = conn.execute(
                "SELECT rows, cols, data FROM keypoints WHERE image_id = ?",
                (int(image_id),),
            ).fetchone()
            if kp_row is not None and kp_row[0] > 0 and kp_row[2] is not None:
                n_rows, n_cols, blob = int(kp_row[0]), int(kp_row[1]), kp_row[2]
                arr = np.frombuffer(blob, dtype="<f4").reshape(n_rows, n_cols).copy()
                arr[:, 0] += float(x0)
                arr[:, 1] += float(y0)
                conn.execute(
                    "UPDATE keypoints SET data = ? WHERE image_id = ?",
                    (arr.tobytes(), int(image_id)),
                )
                shifted_kps += n_rows
            shifted_imgs += 1

        f_init = 1.2 * float(max(width, height))
        params_blob = struct.pack("<4d", f_init, f_init, 0.5 * float(width), 0.5 * float(height))

        cam1 = conn.execute("SELECT camera_id FROM cameras WHERE camera_id = 1").fetchone()
        if cam1 is None:
            conn.execute(
                "INSERT INTO cameras (camera_id, model, width, height, params, prior_focal_length) "
                "VALUES (1, 1, ?, ?, ?, 0)",
                (int(width), int(height), params_blob),
            )
        else:
            conn.execute(
                "UPDATE cameras SET model = 1, width = ?, height = ?, params = ?, prior_focal_length = 0 "
                "WHERE camera_id = 1",
                (int(width), int(height), params_blob),
            )

        conn.execute("UPDATE images SET camera_id = 1")

        if "rigs" in tables:
            rig1 = conn.execute("SELECT rig_id FROM rigs WHERE rig_id = 1").fetchone()
            if rig1 is None:
                conn.execute("INSERT INTO rigs (rig_id, ref_sensor_id, ref_sensor_type) VALUES (1, 1, 0)")
            else:
                conn.execute("UPDATE rigs SET ref_sensor_id = 1, ref_sensor_type = 0 WHERE rig_id = 1")
            if "frames" in tables:
                conn.execute("UPDATE frames SET rig_id = 1")
            if "frame_data" in tables:
                conn.execute("UPDATE frame_data SET sensor_id = 1, sensor_type = 0")
            if "rig_sensors" in tables:
                conn.execute("DELETE FROM rig_sensors")
            conn.execute("DELETE FROM rigs WHERE rig_id != 1")

        conn.execute("DELETE FROM cameras WHERE camera_id != 1")

        fk_errors = conn.execute("PRAGMA foreign_key_check").fetchall()
        if fk_errors:
            raise RuntimeError(f"SQLite PRAGMA foreign_key_check failed: {fk_errors[:5]}")
        conn.commit()
    finally:
        conn.close()

    return {"shifted_images": shifted_imgs, "shifted_keypoints": shifted_kps}


def compute_blind_canonical_sim3(
    R_raw: np.ndarray,
    C_raw: np.ndarray,
    X_raw: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    100% blind coordinate normalization (zero GT used):
      - center = median(X_raw)
      - scale = 1.0 / median(||C_raw - center||)
      - Q_canon (det=+1) aligns average camera-up (-R_i[1, :]) to +Z
    Returns (scale, Q_canon, t_canon) for transform_sim3(R_raw, C_raw, X_raw, scale, Q_canon, t_canon).
    """
    center = np.median(X_raw, axis=0)
    radii = np.linalg.norm(C_raw - center[None, :], axis=1)
    med_rad = float(np.median(radii))
    if med_rad <= 1e-12:
        raise ValueError(f"Degenerate camera radius median={med_rad}")
    scale = 1.0 / med_rad

    # In COLMAP convention, +Y_cam points down, so camera-up in world coords is -R[i, 1, :].
    up_avg = np.mean(-R_raw[:, 1, :], axis=0)
    up_norm = float(np.linalg.norm(up_avg))
    if up_norm <= 1e-12:
        Q_canon = np.eye(3, dtype=np.float64)
    else:
        z_src = up_avg / up_norm
        z_dst = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        v = np.cross(z_src, z_dst)
        c = float(np.dot(z_src, z_dst))
        v_norm = float(np.linalg.norm(v))
        if v_norm < 1e-12:
            Q_canon = np.eye(3, dtype=np.float64) if c > 0.0 else np.diag([1.0, -1.0, -1.0])
        else:
            vx = np.array(
                [
                    [0.0, -v[2], v[1]],
                    [v[2], 0.0, -v[0]],
                    [-v[1], v[0], 0.0],
                ],
                dtype=np.float64,
            )
            Q_canon = np.eye(3, dtype=np.float64) + vx + (vx @ vx) * (1.0 / (1.0 + c))

    # Enforce exact SO(3) orthogonality & det = +1
    U, _, Vt = np.linalg.svd(Q_canon)
    D = np.ones(3, dtype=np.float64)
    D[-1] = np.linalg.det(U @ Vt)
    Q_canon = U @ np.diag(D) @ Vt
    t_canon = -scale * (Q_canon @ center)
    return scale, Q_canon, t_canon


def deterministic_holdout_mask(pi: np.ndarray, n_pts: int) -> np.ndarray:
    """Return boolean train mask holding out 1 obs per point with track >= 5 deterministically."""
    train = np.ones(len(pi), dtype=bool)
    for j in range(n_pts):
        js = np.flatnonzero(pi == j)
        if len(js) >= 5:
            train[js[(j * 7919 + 17) % len(js)]] = False
    return train


def build_colmap_commands(
    colmap_exe: Path,
    db_path: Path,
    roi_pgm_dir: Path,
    sparse_raw_dir: Path,
    retry_relaxed: bool = False,
) -> dict[str, list[str]]:
    """Construct exact COLMAP 4.2.1 CLI commands for Steps 2.2, 2.4, and 2.5."""
    exe = str(colmap_exe)
    fe_cmd = [
        exe,
        "feature_extractor",
        "--database_path", str(db_path),
        "--image_path", str(roi_pgm_dir),
        "--ImageReader.camera_model", "PINHOLE",
        "--ImageReader.single_camera", "0",
        "--FeatureExtraction.type", "SIFT",
        "--FeatureExtraction.use_gpu", "1",
        "--FeatureExtraction.num_threads", "-1",
        "--SiftExtraction.first_octave", "0",
        "--SiftExtraction.max_num_features", "8192",
        "--SiftExtraction.peak_threshold", "0.004",
        "--default_random_seed", "42",
        "--log_target", "stderr",
    ]
    em_cmd = [
        exe,
        "exhaustive_matcher",
        "--database_path", str(db_path),
        "--FeatureMatching.use_gpu", "1",
        "--FeatureMatching.guided_matching", "1",
        "--FeatureMatching.num_threads", "-1",
        "--SiftMatching.max_ratio", "0.80",
        "--SiftMatching.max_distance", "0.70",
        "--SiftMatching.cross_check", "1",
        "--TwoViewGeometry.max_num_trials", "1000",
        "--TwoViewGeometry.min_num_inliers", "15",
        "--TwoViewGeometry.random_seed", "42",
        "--default_random_seed", "42",
        "--log_target", "stderr",
    ]
    mp_cmd = [
        exe,
        "mapper",
        "--database_path", str(db_path),
        "--image_path", str(roi_pgm_dir),
        "--output_path", str(sparse_raw_dir),
        "--Mapper.num_threads", "-1",
        "--Mapper.ba_min_num_residuals_for_cpu_multi_threading", "2000",
        "--Mapper.multiple_models", "0",
        "--Mapper.extract_colors", "0",
        "--Mapper.ba_refine_focal_length", "1",
        "--Mapper.ba_refine_principal_point", "0",
        "--Mapper.ba_refine_extra_params", "0",
        "--Mapper.ba_local_num_images", "6",
        "--Mapper.ba_local_max_num_iterations", "12",
        "--Mapper.ba_local_max_refinements", "1",
        "--Mapper.ba_global_frames_ratio", "1.35",
        "--Mapper.ba_global_points_ratio", "1.35",
        "--Mapper.ba_global_max_num_iterations", "35",
        "--Mapper.ba_global_max_refinements", "2",
        "--Mapper.ba_global_ignore_redundant_points3D", "1",
        "--Mapper.abs_pose_max_error", "4.0",
        "--Mapper.abs_pose_min_num_inliers", "25",
        "--Mapper.abs_pose_min_inlier_ratio", "0.15" if retry_relaxed else "0.20",
        "--Mapper.random_seed", "42",
        "--default_random_seed", "42",
        "--log_target", "stderr",
    ]
    if retry_relaxed:
        mp_cmd.extend(["--Mapper.init_min_tri_angle", "8"])
    return {
        "feature_extractor": fe_cmd,
        "exhaustive_matcher": em_cmd,
        "mapper": mp_cmd,
    }


def run_pipeline(
    stage2_dir: Path,
    src_img_dir: Path,
    gt_meta_path: Path,
    colmap_exe: Path,
    solver_bin: Path,
) -> dict:
    """Execute full Stage 2 blind SfM + C++ Stochastic DCA-BA pipeline."""
    t_total0 = time.perf_counter()
    stage2_dir.mkdir(parents=True, exist_ok=True)
    log_dir = stage2_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    roi_pgm_dir = stage2_dir / "roi_pgm"
    db_path = stage2_dir / "database.db"
    sparse_raw_dir = stage2_dir / "sparse_raw"
    sparse_txt_dir = stage2_dir / "sparse_txt"
    clean_scene_dir = stage2_dir / "clean_colmap_scene"

    for d in (roi_pgm_dir, sparse_raw_dir, sparse_txt_dir, clean_scene_dir):
        if d.exists():
            shutil.rmtree(d)
    if db_path.exists():
        db_path.unlink()

    png_files = sorted(src_img_dir.glob("*.png"))
    expected_views = len(png_files)
    if expected_views == 0:
        raise FileNotFoundError(f"No PNGs found in {src_img_dir}")

    # Step 2.1: Lossless Foreground ROI-Crop .pgm
    t0 = time.perf_counter()
    offsets_by_stem, (img_w, img_h) = create_foreground_roi_pgms(src_img_dir, roi_pgm_dir, alpha_threshold=16, pad=16, align=8)
    t_roi = time.perf_counter() - t0
    (stage2_dir / "roi_offsets.json").write_text(
        json.dumps({"width": img_w, "height": img_h, "offsets": offsets_by_stem}, indent=2),
        encoding="utf-8",
    )
    print(f"[Stage2] Step 2.1 ROI-crop PGM: {len(offsets_by_stem)} views in {t_roi:.2f}s", flush=True)

    # Step 2.2: COLMAP feature_extractor
    cmds = build_colmap_commands(colmap_exe, db_path, roi_pgm_dir, sparse_raw_dir, retry_relaxed=False)
    t_fe, _ = run_step("COLMAP feature_extractor", cmds["feature_extractor"], log_dir / "01_feature_extractor.log")

    # Step 2.3: SQLite keypoint shift & single shared PINHOLE unification
    t0 = time.perf_counter()
    shift_info = shift_keypoints_and_unify_pinhole_db(db_path, offsets_by_stem, width=img_w, height=img_h)
    t_shift = time.perf_counter() - t0
    print(
        f"[Stage2] Step 2.3 DB shift+unify: {shift_info['shifted_images']} imgs, "
        f"{shift_info['shifted_keypoints']} keypoints in {t_shift:.3f}s",
        flush=True,
    )

    # Step 2.4: COLMAP exhaustive_matcher
    t_em, _ = run_step("COLMAP exhaustive_matcher", cmds["exhaustive_matcher"], log_dir / "02_exhaustive_matcher.log")

    # Step 2.5: COLMAP mapper (with single retry if < expected_views)
    sparse_raw_dir.mkdir(parents=True, exist_ok=True)
    t_map, _ = run_step("COLMAP mapper", cmds["mapper"], log_dir / "03_mapper.log")
    model0_raw = sparse_raw_dir / "0"
    retried = False
    if not (model0_raw / "images.bin").exists():
        raise RuntimeError(f"COLMAP mapper failed to produce {model0_raw / 'images.bin'}")
    cams_raw, imgs_raw, pts_raw = read_colmap_bin(model0_raw)
    min_req_views = int(np.ceil(0.85 * expected_views))
    if len(imgs_raw) < expected_views and len(imgs_raw) < min_req_views:
        retried = True
        print(
            f"[Stage2] Registered {len(imgs_raw)}/{expected_views} (<{min_req_views}); retrying mapper with relaxed pose ratio...",
            flush=True,
        )
        shutil.rmtree(sparse_raw_dir)
        sparse_raw_dir.mkdir(parents=True, exist_ok=True)
        cmds_retry = build_colmap_commands(colmap_exe, db_path, roi_pgm_dir, sparse_raw_dir, retry_relaxed=True)
        t_map_retry, _ = run_step("COLMAP mapper (retry)", cmds_retry["mapper"], log_dir / "03b_mapper_retry.log")
        t_map += t_map_retry
        cams_raw, imgs_raw, pts_raw = read_colmap_bin(model0_raw)

    registered_raw_views = len(imgs_raw)
    all_input_names = sorted(p.name for p in png_files)
    raw_reg_names = {Path(im["name"]).stem + ".png" for im in imgs_raw.values()}
    unregistered_views = sorted(set(all_input_names) - raw_reg_names)

    # Step 2.5b: 100% Blind Track-Support Quality Gate (no GT used!)
    # Iterative pruning ensures every retained camera has >= 15 observations on >=3-view tracks
    # and every retained 3D point has >= 3 retained camera observations (guarantees DCA-BA coverage).
    min_3view_obs_per_cam = 15
    active_ids = set(imgs_raw.keys())
    active_pids = [pid for pid, pt in pts_raw.items() if len(pt["track"]) >= 3]
    pruned_weak_ids: set[int] = set()
    while True:
        cam_obs_cnt: dict[int, int] = {iid: 0 for iid in active_ids}
        next_pids: list[int] = []
        for pid in active_pids:
            valid_tr = [(iid, p2) for iid, p2 in pts_raw[pid]["track"] if iid in active_ids]
            if len(valid_tr) >= 3:
                next_pids.append(pid)
                for iid, _ in valid_tr:
                    cam_obs_cnt[iid] += 1
        weak_now = {iid for iid, cnt in cam_obs_cnt.items() if cnt < min_3view_obs_per_cam}
        active_pids = next_pids
        if not weak_now:
            break
        pruned_weak_ids.update(weak_now)
        active_ids -= weak_now

    pruned_weak_views = sorted(Path(imgs_raw[iid]["name"]).stem + ".png" for iid in pruned_weak_ids)
    if unregistered_views or pruned_weak_views:
        print(
            f"[Stage2] Blind quality gate: raw={registered_raw_views}/{expected_views}, "
            f"retained={len(active_ids)}/{expected_views}, "
            f"unregistered={len(unregistered_views)}, pruned_weak(<{min_3view_obs_per_cam} 3-view obs)={len(pruned_weak_views)}",
            flush=True,
        )

    if len(active_ids) < min_req_views:
        raise RuntimeError(
            f"Only {len(active_ids)}/{expected_views} clean views retained after blind quality gate "
            f"(minimum required >= {min_req_views})"
        )

    # Step 2.6: Blind Canonical Normalization + C++ Stochastic DCA-BA
    # Normalize .pgm -> .png and sort deterministically by view filename
    img_records = []
    for img_id in active_ids:
        im = imgs_raw[img_id]
        norm_name = Path(im["name"]).stem + ".png"
        img_records.append((norm_name, img_id, im))
    img_records.sort(key=lambda x: x[0])

    names = [rec[0] for rec in img_records]
    ids_sorted = [rec[1] for rec in img_records]
    idx_map = {img_id: i for i, img_id in enumerate(ids_sorted)}

    kept_pids = sorted(active_pids)
    pidx_map = {pid: j for j, pid in enumerate(kept_pids)}

    R_raw = np.array([imgs_raw[i]["R"] for i in ids_sorted], dtype=np.float64)
    C_raw = np.array([imgs_raw[i]["C"] for i in ids_sorted], dtype=np.float64)
    K = np.array([cams_raw[imgs_raw[i]["camera_id"]]["params"][:4] for i in ids_sorted], dtype=np.float64)
    X_raw = np.array([pts_raw[pid]["xyz"] for pid in kept_pids], dtype=np.float64)

    obs_rows: list[tuple[int, int, float, float]] = []
    for pid in kept_pids:
        pj = pidx_map[pid]
        for img_id, p2d_idx in pts_raw[pid]["track"]:
            if img_id not in idx_map:
                continue
            u, v, _ = imgs_raw[img_id]["points2D"][p2d_idx]
            obs_rows.append((idx_map[img_id], pj, float(u), float(v)))
    obs_arr = np.array(obs_rows, dtype=np.float64)
    ci = obs_arr[:, 0].astype(np.int64)
    pi = obs_arr[:, 1].astype(np.int64)
    uv = obs_arr[:, 2:4].astype(np.float64)

    # 100% blind canonical Sim(3) normalization (NO GT used!)
    s_canon, Q_canon, t_canon = compute_blind_canonical_sim3(R_raw, C_raw, X_raw)
    R_canon, C_canon, X_canon = transform_sim3(R_raw, C_raw, X_raw, s_canon, Q_canon, t_canon)

    # Load GT strictly for post-hoc evaluation (and diagnostic reference fields in SDCABIN1 with --anchors 0)
    Rgt_world, Cgt_world, fx_gt = load_sketchfab_gt_for_names(gt_meta_path, names)
    s_gt2can, Q_gt2can, t_gt2can = similarity(Cgt_world, C_canon, scale=True)
    Rgt_eval = Rgt_world @ Q_gt2can.T
    Cgt_eval = s_gt2can * (Cgt_world @ Q_gt2can.T) + t_gt2can

    train_mask = deterministic_holdout_mask(pi, len(X_canon))
    cit, pit, uvt = ci[train_mask], pi[train_mask], uv[train_mask]
    cie, pie, uve = ci[~train_mask], pi[~train_mask], uv[~train_mask]

    prob_bin = stage2_dir / "dca_problem.bin"
    dca_json = stage2_dir / "dca_result.json"
    dca_state = stage2_dir / "dca_state.bin"
    write_sdcabin1(
        {
            "R": R_canon,
            "C": C_canon,
            "X": X_canon,
            "K": K,
            "ci": cit,
            "pi": pit,
            "uv": uvt,
            "Rgt": Rgt_eval,
            "Cgt": Cgt_eval,
            "ci_test": cie,
            "pi_test": pie,
            "uv_test": uve,
            "anchor_idx": np.zeros((0,), dtype=np.uint32),
            "anchor_xyz": np.zeros((0, 3), dtype=np.float64),
        },
        prob_bin,
        unit=1.0,
    )

    env = os.environ.copy()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = "1"
    t_dca, _ = run_step(
        "stochastic_dca_ryzen5.exe (--anchors 0 --seed 11 --full-reuse --no-warmup)",
        [
            str(solver_bin),
            "--input", str(prob_bin),
            "--output", str(dca_json),
            "--state", str(dca_state),
            "--anchors", "0",
            "--seed", "11",
            "--full-reuse",
            "--no-warmup",
        ],
        log_dir / "04_dca_solver.log",
        env=env,
    )
    dca_report = json.loads(dca_json.read_text(encoding="utf-8"))
    R_out, C_out, X_out = read_sdca_state(dca_state)

    # Backfill true RGB colors from 56 RGBA PNGs
    colors_raw = backfill_true_rgb_from_images(X_canon, R_canon, C_canon, K, names, src_img_dir)
    colors_out = backfill_true_rgb_from_images(X_out, R_out, C_out, K, names, src_img_dir)

    # Step 2.7: Post-Hoc Evaluation & Export
    pred_tr_before, _ = project(R_canon, C_canon, X_canon, cit, pit, K)
    pred_te_before, _ = project(R_canon, C_canon, X_canon, cie, pie, K)
    pred_tr_after, _ = project(R_out, C_out, X_out, cit, pit, K)
    pred_te_after, _ = project(R_out, C_out, X_out, cie, pie, K)
    pred_all_after, _ = project(R_out, C_out, X_out, ci, pi, K)

    err_tr_before = np.linalg.norm(pred_tr_before - uvt, axis=1)
    err_te_before = np.linalg.norm(pred_te_before - uve, axis=1)
    err_tr_after = np.linalg.norm(pred_tr_after - uvt, axis=1)
    err_te_after = np.linalg.norm(pred_te_after - uve, axis=1)
    err_all_after = np.linalg.norm(pred_all_after - uv, axis=1)

    gt_orbit_radius = float(np.mean(np.linalg.norm(Cgt_world - Cgt_world.mean(0), axis=1)))
    eval_before = eval_vs_gt(R_canon, C_canon, Rgt_world, Cgt_world)
    eval_after = eval_vs_gt(R_out, C_out, Rgt_world, Cgt_world)

    fx_est_px = float(K[0, 0])
    focal_error_pct = abs(fx_est_px - fx_gt) / fx_gt * 100.0
    center_rmse_rel_before = eval_before["center_rmse_world"] / gt_orbit_radius * 100.0
    center_rmse_rel_after = eval_after["center_rmse_world"] / gt_orbit_radius * 100.0

    # Export sparse_txt/0 -> clean_colmap_scene/sparse/0 (BIN) + clean_colmap_scene/images/
    sparse_txt0 = sparse_txt_dir / "0"
    clean_sparse0 = clean_scene_dir / "sparse" / "0"
    clean_images_dir = clean_scene_dir / "images"
    clean_sparse0.mkdir(parents=True, exist_ok=True)
    clean_images_dir.mkdir(parents=True, exist_ok=True)

    txt_stats = write_colmap_sparse_txt(
        sparse_txt0,
        R_out,
        C_out,
        X_out,
        K,
        np.array([img_w, img_h], dtype=np.int64),
        names,
        colors_out,
        ci,
        pi,
        uv,
        err_all_after,
    )
    t_conv, _ = run_step(
        "COLMAP model_converter (TXT -> BIN)",
        [
            str(colmap_exe),
            "model_converter",
            "--input_path", str(sparse_txt0),
            "--output_path", str(clean_sparse0),
            "--output_type", "BIN",
            "--log_target", "stderr",
        ],
        log_dir / "05_model_converter.log",
    )

    for nm in names:
        shutil.copy2(src_img_dir / nm, clean_images_dir / nm)

    copied_pngs = sorted(clean_images_dir.glob("*.png"))
    assert len(copied_pngs) == len(names), f"Expected {len(names)} PNGs, got {len(copied_pngs)}"
    forbidden_json = list(clean_scene_dir.rglob("transforms*.json")) + list(clean_scene_dir.rglob("cameras_meta.json"))
    assert len(forbidden_json) == 0, f"Forbidden GT JSON found inside clean_colmap_scene: {forbidden_json}"

    write_ply_xyzrgb(stage2_dir / "sparse_colmap_raw.ply", X_canon, colors_raw)
    write_ply_xyzrgb(stage2_dir / "sparse_dca_refined.ply", X_out, colors_out)

    per_view_errors = [
        {
            "view_idx": i,
            "name": names[i],
            "rot_deg_before": round(eval_before["per_view_rot_deg"][i], 6),
            "rot_deg_after": round(eval_after["per_view_rot_deg"][i], 6),
            "center_err_world_before": round(eval_before["per_view_center_err_world"][i], 4),
            "center_err_world_after": round(eval_after["per_view_center_err_world"][i], 4),
            "center_err_rel_pct_after": round(eval_after["per_view_center_err_world"][i] / gt_orbit_radius * 100.0, 6),
        }
        for i in range(len(names))
    ]

    summary = {
        "pipeline": "stage2_colmap_dca_blind",
        "blind_sfm": True,
        "gt_anchors_used": 0,
        "registered_raw_views": int(registered_raw_views),
        "registered_views": len(names),
        "expected_views": expected_views,
        "total_input_views": expected_views,
        "unregistered_views": unregistered_views,
        "pruned_weak_views": pruned_weak_views,
        "min_3view_obs_per_cam_gate": int(min_3view_obs_per_cam),
        "mapper_retried": retried,
        "num_points3D": int(len(X_out)),
        "num_obs_total": int(len(ci)),
        "num_obs_train": int(len(cit)),
        "num_obs_test": int(len(cie)),
        "image_size": [img_w, img_h],
        "fx_est_px": fx_est_px,
        "fy_est_px": float(K[0, 1]),
        "cx_px": float(K[0, 2]),
        "cy_px": float(K[0, 3]),
        "fx_gt_px": fx_gt,
        "focal_error_pct": focal_error_pct,
        "gt_orbit_radius_world": gt_orbit_radius,
        "before_dca_ba": {
            "rot_mean_deg": eval_before["rot_mean_deg"],
            "rot_median_deg": eval_before["rot_median_deg"],
            "rot_max_deg": eval_before["rot_max_deg"],
            "center_rmse_world": eval_before["center_rmse_world"],
            "center_rmse_rel_pct": center_rmse_rel_before,
            "reproj_train_mean_px": float(err_tr_before.mean()),
            "reproj_test_mean_px": float(err_te_before.mean()) if err_te_before.size else 0.0,
            "cauchy_train": cauchy_cost(R_canon, C_canon, X_canon, cit, pit, uvt, K, 2.0),
        },
        "after_dca_ba": {
            "rot_mean_deg": eval_after["rot_mean_deg"],
            "rot_median_deg": eval_after["rot_median_deg"],
            "rot_max_deg": eval_after["rot_max_deg"],
            "center_rmse_world": eval_after["center_rmse_world"],
            "center_rmse_rel_pct": center_rmse_rel_after,
            "reproj_train_mean_px": float(err_tr_after.mean()),
            "reproj_test_mean_px": float(err_te_after.mean()) if err_te_after.size else 0.0,
            "cauchy_train": cauchy_cost(R_out, C_out, X_out, cit, pit, uvt, K, 2.0),
        },
        "dca_solver_report": dca_report,
        "colmap_txt_stats": txt_stats,
        "timings_s": {
            "roi_pgm": round(t_roi, 3),
            "feature_extractor": round(t_fe, 3),
            "db_shift_unify": round(t_shift, 3),
            "exhaustive_matcher": round(t_em, 3),
            "mapper": round(t_map, 3),
            "dca_ba": round(t_dca, 3),
            "model_converter": round(t_conv, 3),
            "total": round(time.perf_counter() - t_total0, 3),
        },
        "per_view_errors": per_view_errors,
    }
    (stage2_dir / "stage2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"[Stage2] DONE: {len(names)}/{expected_views} views, {len(X_out)} pts | "
        f"fx={fx_est_px:.3f} (GT={fx_gt:.3f}, err={focal_error_pct:.3f}%) | "
        f"rot_mean={eval_after['rot_mean_deg']:.4f} deg (max={eval_after['rot_max_deg']:.4f}) | "
        f"center_rmse_rel={center_rmse_rel_after:.4f}% | "
        f"reproj_tr={err_tr_after.mean():.4f}px, reproj_te={err_te_after.mean():.4f}px",
        flush=True,
    )
    return summary


def _run_self_test() -> None:
    """CPU-only dry-run verification of ROI-crop PGM, SQLite DB shift/unify, blind Sim(3), and CLI builders."""
    rng = np.random.default_rng(2026)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # 1. Test Step 2.1 ROI-crop PGM on synthetic 1536x1536 RGBA PNGs
        src_dir = tmp_dir / "imgs"
        roi_dir = tmp_dir / "roi_pgm"
        src_dir.mkdir()
        for idx, (bx0, by0, bw, bh) in enumerate([(105, 203, 300, 400), (512, 600, 250, 180)]):
            rgba = np.zeros((1536, 1536, 4), dtype=np.uint8)
            # Background noise with alpha <= 16 must be zeroed out
            rgba[:, :, :3] = 200
            rgba[:, :, 3] = 10
            rgba[by0 : by0 + bh, bx0 : bx0 + bw] = (120, 180, 240, 255)
            cv2.imwrite(str(src_dir / f"view_{idx:03d}.png"), rgba)

        offsets, (w, h) = create_foreground_roi_pgms(src_dir, roi_dir, alpha_threshold=16, pad=16, align=8)
        assert (w, h) == (1536, 1536)
        x0, y0, rw, rh = offsets["view_000"]
        assert x0 % 8 == 0 and y0 % 8 == 0 and rw % 8 == 0 and rh % 8 == 0
        assert x0 <= 105 - 16 and y0 <= 203 - 16
        pgm = cv2.imread(str(roi_dir / "view_000.pgm"), cv2.IMREAD_UNCHANGED)
        assert pgm is not None and pgm.ndim == 2 and pgm.shape == (rh, rw)
        assert int(pgm[0, 0]) == 0, "Background with alpha <= 16 should be zeroed"

        # 2. Test Step 2.3 SQLite keypoint shift + COLMAP 4.2 schema unification + FK check
        db_path = tmp_dir / "database.db"
        conn = sqlite3.connect(str(db_path))
        conn.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE rigs (rig_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, ref_sensor_id INTEGER NOT NULL, ref_sensor_type INTEGER NOT NULL);
            CREATE TABLE rig_sensors (rig_id INTEGER NOT NULL, sensor_id INTEGER NOT NULL, sensor_type INTEGER NOT NULL, sensor_from_rig BLOB, FOREIGN KEY(rig_id) REFERENCES rigs(rig_id) ON DELETE CASCADE);
            CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, model INTEGER NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL, params BLOB, prior_focal_length INTEGER NOT NULL);
            CREATE TABLE frames (frame_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, rig_id INTEGER NOT NULL, FOREIGN KEY(rig_id) REFERENCES rigs(rig_id) ON DELETE CASCADE);
            CREATE TABLE frame_data (frame_id INTEGER NOT NULL, data_id INTEGER NOT NULL, sensor_id INTEGER NOT NULL, sensor_type INTEGER NOT NULL, FOREIGN KEY(frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE);
            CREATE TABLE images (image_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, name TEXT NOT NULL UNIQUE, camera_id INTEGER NOT NULL, FOREIGN KEY(camera_id) REFERENCES cameras(camera_id));
            CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY NOT NULL, rows INTEGER NOT NULL, cols INTEGER NOT NULL, data BLOB, FOREIGN KEY(image_id) REFERENCES images(image_id) ON DELETE CASCADE);
            """
        )
        p_init = struct.pack("<4d", 500.0, 500.0, 160.0, 200.0)
        conn.execute("INSERT INTO cameras (camera_id, model, width, height, params, prior_focal_length) VALUES (1, 1, 320, 400, ?, 0)", (p_init,))
        conn.execute("INSERT INTO cameras (camera_id, model, width, height, params, prior_focal_length) VALUES (2, 1, 280, 200, ?, 0)", (p_init,))
        conn.execute("INSERT INTO rigs (rig_id, ref_sensor_id, ref_sensor_type) VALUES (1, 1, 0), (2, 2, 0)")
        conn.execute("INSERT INTO rig_sensors (rig_id, sensor_id, sensor_type, sensor_from_rig) VALUES (2, 1, 0, NULL)")
        conn.execute("INSERT INTO images (image_id, name, camera_id) VALUES (1, 'view_000.pgm', 1), (2, 'view_001.pgm', 2)")
        conn.execute("INSERT INTO frames (frame_id, rig_id) VALUES (1, 1), (2, 2)")
        conn.execute("INSERT INTO frame_data (frame_id, data_id, sensor_id, sensor_type) VALUES (1, 1, 1, 0), (2, 2, 2, 0)")
        kp0 = np.array([[10.0, 20.0, 1.0, 0.0, 0.0, 1.0], [30.0, 40.0, 1.0, 0.0, 0.0, 1.0]], dtype="<f4")
        kp1 = np.array([[5.0, 6.0, 1.0, 0.0, 0.0, 1.0]], dtype="<f4")
        conn.execute("INSERT INTO keypoints (image_id, rows, cols, data) VALUES (1, 2, 6, ?)", (kp0.tobytes(),))
        conn.execute("INSERT INTO keypoints (image_id, rows, cols, data) VALUES (2, 1, 6, ?)", (kp1.tobytes(),))
        conn.commit()
        conn.close()

        shift_res = shift_keypoints_and_unify_pinhole_db(db_path, offsets, width=1536, height=1536)
        assert shift_res == {"shifted_images": 2, "shifted_keypoints": 3}

        conn = sqlite3.connect(str(db_path))
        cams = conn.execute("SELECT camera_id, model, width, height, params, prior_focal_length FROM cameras").fetchall()
        assert len(cams) == 1 and cams[0][:4] == (1, 1, 1536, 1536) and cams[0][5] == 0
        assert cams[0][4] == struct.pack("<4d", 1.2 * 1536, 1.2 * 1536, 768.0, 768.0)
        assert conn.execute("SELECT DISTINCT camera_id FROM images").fetchall() == [(1,)]
        assert conn.execute("SELECT * FROM rigs").fetchall() == [(1, 1, 0)]
        assert conn.execute("SELECT * FROM rig_sensors").fetchall() == []
        assert conn.execute("SELECT DISTINCT rig_id FROM frames").fetchall() == [(1,)]
        assert conn.execute("SELECT DISTINCT sensor_id FROM frame_data").fetchall() == [(1,)]
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        kp0_after = np.frombuffer(conn.execute("SELECT data FROM keypoints WHERE image_id=1").fetchone()[0], dtype="<f4").reshape(2, 6)
        assert np.allclose(kp0_after[:, 0], kp0[:, 0] + offsets["view_000"][0])
        assert np.allclose(kp0_after[:, 1], kp0[:, 1] + offsets["view_000"][1])
        conn.close()

        # 3. Test Step 2.6 Blind Canonical Normalization
        # Create tilted camera rig whose average camera-up points along [1, 1, 1]/sqrt(3)
        z_up = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
        x_ax = np.cross(np.array([0.0, 0.0, 1.0]), z_up)
        x_ax /= np.linalg.norm(x_ax)
        y_down = -z_up
        R_base = np.vstack([x_ax, y_down, np.cross(x_ax, y_down)])
        R_raw = np.repeat(R_base[None, :, :], 6, axis=0)
        X_raw = rng.normal(size=(25, 3)) * 2.0 + np.array([10.0, -5.0, 3.0])
        C_raw = np.array([[float(np.cos(a)), float(np.sin(a)), 0.2] for a in np.linspace(0, 5.0, 6)]) * 7.0 + np.median(X_raw, axis=0)

        sc, Qc, tc = compute_blind_canonical_sim3(R_raw, C_raw, X_raw)
        assert abs(np.linalg.det(Qc) - 1.0) < 1e-12
        Rc, Cc, Xc = transform_sim3(R_raw, C_raw, X_raw, sc, Qc, tc)
        assert np.allclose(np.median(Xc @ Qc, axis=0), 0.0, atol=1e-12)
        assert abs(float(np.median(np.linalg.norm(Cc, axis=1))) - 1.0) < 1e-12
        avg_up_after = np.mean(-Rc[:, 1, :], axis=0)
        avg_up_after /= np.linalg.norm(avg_up_after)
        assert np.allclose(avg_up_after, [0.0, 0.0, 1.0], atol=1e-12)

        # 4. Test holdout split & CLI builder
        pi_syn = np.repeat(np.arange(4), [4, 5, 6, 3])
        mask = deterministic_holdout_mask(pi_syn, 4)
        assert int((~mask).sum()) == 2
        cmds = build_colmap_commands(DEFAULT_COLMAP_EXE, db_path, roi_dir, tmp_dir / "sparse_raw", retry_relaxed=True)
        assert "--Mapper.init_min_tri_angle" in cmds["mapper"]
        assert "--SiftExtraction.first_octave" in cmds["feature_extractor"]

    print("[SELF-TEST] 02_stage2_colmap_dca_blind.py: ALL CHECKS PASSED")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 Blind COLMAP SIFT + C++ Stochastic DCA-BA")
    parser.add_argument("--stage2-dir", type=Path, default=DEFAULT_STAGE2_DIR)
    parser.add_argument("--src-img-dir", type=Path, default=DEFAULT_SRC_IMG_DIR)
    parser.add_argument("--gt-meta", type=Path, default=DEFAULT_GT_META_PATH)
    parser.add_argument("--colmap-exe", type=Path, default=DEFAULT_COLMAP_EXE)
    parser.add_argument("--solver-bin", type=Path, default=DEFAULT_SOLVER_BIN)
    parser.add_argument("--self-test", action="store_true", help="Run CPU-only dry-run & helper verification")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return 0

    run_pipeline(
        stage2_dir=args.stage2_dir,
        src_img_dir=args.src_img_dir,
        gt_meta_path=args.gt_meta,
        colmap_exe=args.colmap_exe,
        solver_bin=args.solver_bin,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
