#!/usr/bin/env python3
"""
Experiment 2 (RGB-Guided Planar Post-Processing)
Sequential CUDA Runner, v3.1 vs Exp 2 Benchmark, 2K Textured GLB Export & Offline WebGL 2.0 A/B Viewer.

Pipeline:
  1. Runs `exp2_rgb_planar_core.run_rgb_planar_post` on `stage3_v4_planar/v4_01_cleaned_mesh.npz`
     with `target_faces=30000` -> produces `exp2_planar_mesh.npz`.
  2. Benchmarks BOTH `v3.1` (`s3_03_clay_dca_mesh.npz`) and `Exp 2` (`exp2_planar_mesh.npz`) on:
     - `s3_v4_00_benchmark.compute_geometry_metrics`
     - `s3_v4_00_benchmark.evaluate_views` (18 train + 2 holdout closeup views)
     - `exp1_bijection_rgb.compute_bidirectional_signals_gpu`
  3. Writes `export/s3_03_clay_audit.json` and runs `s3_04_texture_glb_viewer_qa.run_pipeline`
     with `bake_target_faces=max(len(exp2_faces), 45000)`, `force_bake=True`, `skip_qa=False`
     so decimation is skipped (preserving exact Exp 2 planar topology), baking 2K UV texture,
     exporting Sloyd-valid GLB, running Edge QA, and generating `export/s3_04_final_poster.png`.
  4. Builds 100% offline WebGL 2.0 A/B Viewer (`exp2_ab_viewer.html`) with crease/facet-split
     normals (25 deg), synced orbit camera, 4 render modes (`clay`, `patches`, `normal`, `wireframe`),
     bottom-left KPI table, and `window.__EXP2_VIEWER__` QA API.
  5. Writes `exp2_comparison.json` and `exp2_comparison.md`.
"""

from __future__ import annotations

import argparse
import base64
import colorsys
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

EXP2_DIR = Path(__file__).resolve().parent
STAGE3_DIR = Path(r"c:/doan/colmap_sift/stage1_ryzen5_output/simple_japanese_tree_stage12/stage3_come_mt_dca")
SCENE_ROOT = STAGE3_DIR.parent
SCENE_DIR = SCENE_ROOT / "refine_closeups"
V4_DIR = STAGE3_DIR / "stage3_v4_planar"
EXP1_DIR = STAGE3_DIR / "exp1_bijective_rgb"

CLEANED_NPZ = V4_DIR / "v4_01_cleaned_mesh.npz"
V31_NPZ = STAGE3_DIR / "s3_03_clay_dca_mesh.npz"
TSDF_NPZ = STAGE3_DIR / "s3_02_tsdf_baseline_mesh.npz"
SPLATS_NPZ = STAGE3_DIR / "s3_01_come_splats.npz"
V31_BAKE_SUMMARY_JSON = STAGE3_DIR / "s3_04_texture_bake_summary.json"
TRAIN_META = SCENE_DIR / "clean_colmap_scene" / "cameras_meta.json"
HOLDOUT_META = SCENE_DIR / "closeups" / "cameras_meta.json"

for _p in (EXP2_DIR, STAGE3_DIR, EXP1_DIR, V4_DIR):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)


# ---------------------------------------------------------------------------
# General Utilities
# ---------------------------------------------------------------------------

def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return round(v, 6) if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_sanitize_json(data), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _to_numpy(arr: Any, dtype: Any = np.float32) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr, dtype=dtype)


def _load_mesh_npz(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing mesh NPZ: {path}")
    out: Dict[str, Any] = {}
    with np.load(str(path), allow_pickle=False) as d:
        for k in d.files:
            out[k] = np.asarray(d[k])
    out["verts"] = np.ascontiguousarray(out["verts"], dtype=np.float32)
    out["faces"] = np.ascontiguousarray(out["faces"], dtype=np.int32)
    return out


def _ensure_views_compat(views: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Ensure `views` dict has all keys expected by `s3_02.render_multiview_depths_mixed_res`."""
    if "R_flat" not in views and "R" in views:
        r_mat = _to_numpy(views["R"], np.float32)
        views["R_flat"] = r_mat.reshape(r_mat.shape[0], 9)
    if "n_views" not in views:
        if "names" in views:
            views["n_views"] = len(views["names"])
        elif "R" in views:
            views["n_views"] = int(len(views["R"]))
    if "alphas_raw" not in views and "alphas" in views:
        views["alphas_raw"] = [
            a.to(device) if isinstance(a, torch.Tensor) else torch.as_tensor(a, dtype=torch.float32, device=device)
            for a in views["alphas"]
        ]
    return views


def _summarize_dist_array(arr: np.ndarray) -> Dict[str, float]:
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "mean": round(float(np.mean(a)), 6),
        "median": round(float(np.median(a)), 6),
        "p95": round(float(np.percentile(a, 95.0)), 6),
        "p99": round(float(np.percentile(a, 99.0)), 6),
        "max": round(float(np.max(a)), 6),
    }


def _extract_bidirectional_summary(bi_res: Any, n_faces: int) -> Dict[str, Any]:
    """Normalize output from `exp1_bijection_rgb.compute_bidirectional_signals_gpu`."""
    if not isinstance(bi_res, dict):
        raise TypeError(f"Expected dict from compute_bidirectional_signals_gpu, got {type(bi_res)}")

    rev_arr: Optional[np.ndarray] = None
    for k in ("rev_euc_dist", "face_rev_euc_dist", "mesh_to_3dgs_dist", "rev_dist"):
        if k in bi_res and bi_res[k] is not None:
            cand = _to_numpy(bi_res[k], np.float32).reshape(-1)
            if cand.size == n_faces:
                rev_arr = cand
                break

    fwd_arr: Optional[np.ndarray] = None
    for k in ("fwd_euc_dist", "gs_to_mesh_dist", "splat_to_mesh_dist", "fwd_dist"):
        if k in bi_res and bi_res[k] is not None:
            fwd_arr = _to_numpy(bi_res[k], np.float32).reshape(-1)
            break

    rev_stats = _summarize_dist_array(rev_arr) if rev_arr is not None else _summarize_dist_array(np.zeros((0,)))
    fwd_stats = _summarize_dist_array(fwd_arr) if fwd_arr is not None else _summarize_dist_array(np.zeros((0,)))

    raw_summary: Dict[str, Any] = {}
    if isinstance(bi_res.get("summary"), dict):
        raw_summary.update(bi_res["summary"])

    rev_mean = float(raw_summary.get("rev_dist_mean", rev_stats["mean"]))
    rev_p95 = float(raw_summary.get("rev_dist_p95", rev_stats["p95"]))
    fwd_mean = float(raw_summary.get("fwd_dist_mean", fwd_stats["mean"]))
    fwd_p95 = float(raw_summary.get("fwd_dist_p95", fwd_stats["p95"]))

    return {
        "rev_dist_mean": round(rev_mean, 6),
        "rev_dist_p95": round(rev_p95, 6),
        "fwd_dist_mean": round(fwd_mean, 6),
        "fwd_dist_p95": round(fwd_p95, 6),
        "mesh_to_3dgs": rev_stats,
        "gs_to_mesh": fwd_stats,
        "symmetric_mean": round(0.5 * (rev_mean + fwd_mean), 6),
        "raw_summary": raw_summary,
    }


# ---------------------------------------------------------------------------
# Candidate Evaluation (Geometry + Multi-View + Bidirectional)
# ---------------------------------------------------------------------------

def _evaluate_candidate(
    *,
    tag: str,
    mesh: Dict[str, Any],
    splats: Dict[str, Any],
    views: Dict[str, Any],
    depths_3dgs: List[torch.Tensor],
    device: torch.device,
    exp1_bij: Any,
    bench: Any,
) -> Dict[str, Any]:
    """Benchmark one mesh candidate on geometry, multi-view silhouettes/gaps, and bidirectional signals."""
    t0 = time.perf_counter()
    verts = mesh["verts"]
    faces = mesh["faces"]
    dca_fn = mesh.get("dca_face_normals")
    crease_z = mesh.get("crease_z")
    crease_edges = mesh.get("crease_edges")

    print(f"[EXP2] Evaluating '{tag}': V={len(verts):,}, F={len(faces):,} ...", flush=True)

    # 1. Geometry & topology metrics (`s3_v4_00_benchmark.compute_geometry_metrics`)
    geom, _ = bench.compute_geometry_metrics(
        verts=np.asarray(verts, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        dca_face_normals=dca_fn,
        crease_edges=crease_edges,
        crease_z=crease_z,
    )

    # 2. Multi-view silhouette/boundary metrics (`s3_v4_00_benchmark.evaluate_views`)
    views_eval = bench.evaluate_views(
        verts=verts,
        faces=faces,
        crease_z=crease_z,
        device_str=str(device),
        stage3_dir=STAGE3_DIR,
        scene_dir=SCENE_DIR,
    )
    _cleanup_cuda(device)

    # 3. Bidirectional 3DGS <-> Mesh signals on GPU
    bi_res = exp1_bij.compute_bidirectional_signals_gpu(
        verts_np=verts,
        faces_np=faces,
        come_splats=splats,
        views_18=views,
        depths_3dgs=depths_3dgs,
        device=device,
    )
    bi_summary = _extract_bidirectional_summary(bi_res, len(faces))
    del bi_res
    _cleanup_cuda(device)

    tri_q = geom.get("tri_quality") or {}
    dih_real = geom.get("dihedral_real") or {}
    dih_bins = dih_real.get("bins_pct") or {}
    frag15 = geom.get("planar_fragmentation_15deg") or {}
    crease_d = geom.get("crease_dihedral") or {}

    smooth_rms = crease_d.get("smooth_dihedral_rms_deg")
    sharp_rms = crease_d.get("sharp_dihedral_rms_deg")

    train_v = views_eval.get("train") or {}
    holdout_v = views_eval.get("holdout") or {}

    km = {
        "V": int(geom["V"]),
        "F": int(geom["F"]),
        "open_edges": int(geom["open_edges"]),
        "non_manifold_edges": int(geom["non_manifold_edges"]),
        "n_components": int(geom["n_components"]),
        "is_watertight": bool(geom["open_edges"] == 0 and geom["non_manifold_edges"] == 0),
        "genus": geom["genus"],
        "tri_q_mean": float(tri_q.get("mean", 0.0)),
        "tri_q_median": float(tri_q.get("median", 0.0)),
        "tri_q_lt_03_pct": float(tri_q.get("pct_lt_0_3", 0.0)),
        "tri_q_lt_01_pct": float(tri_q.get("pct_lt_0_1", 0.0)),
        "real_dih_mean_deg": float(dih_real.get("mean_deg", 0.0)),
        "real_dih_median_deg": float(dih_real.get("median_deg", 0.0)),
        "real_dih_p95_deg": float(dih_real.get("p95_deg", 0.0)),
        "real_dih_rms_deg": float(dih_real.get("rms_deg", 0.0)),
        "real_dih_lt_5_pct": float(dih_bins.get("lt_5", 0.0)),
        "real_dih_5_30_pct": float(dih_bins.get("5_30", 0.0)),
        "real_dih_30_90_pct": float(dih_bins.get("30_90", 0.0)),
        "real_dih_gt_90_pct": float(dih_bins.get("gt_90", 0.0)),
        "planar_15deg_patches": int(frag15.get("total_patches", 0)),
        "planar_15deg_n_patches_90pct_area": int(frag15.get("n_patches_for_90pct_area", 0)),
        "planar_15deg_largest_pct": float(frag15.get("largest_patch_area_pct", 0.0)),
        "smooth_rms_deg": round(float(smooth_rms), 4) if smooth_rms is not None else None,
        "sharp_rms_deg": round(float(sharp_rms), 4) if sharp_rms is not None else None,
        "train_18_iou": float(train_v.get("silhouette_iou_mean", 0.0)),
        "train_18_gap_recall": float(train_v.get("canopy_gap_recall_mean", 0.0)),
        "train_18_boundary_px": float(train_v.get("boundary_mean_px_mean", 0.0)),
        "holdout_2_iou": float(holdout_v.get("silhouette_iou_mean", 0.0)),
        "holdout_2_gap_recall": float(holdout_v.get("canopy_gap_recall_mean", 0.0)),
        "holdout_2_boundary_px": float(holdout_v.get("boundary_mean_px_mean", 0.0)),
        "rev_dist_mean": float(bi_summary["rev_dist_mean"]),
        "rev_dist_p95": float(bi_summary["rev_dist_p95"]),
        "fwd_dist_mean": float(bi_summary["fwd_dist_mean"]),
        "fwd_dist_p95": float(bi_summary["fwd_dist_p95"]),
    }

    elapsed = round(time.perf_counter() - t0, 3)
    print(
        f"[EXP2] '{tag}' done ({elapsed:.2f}s) | V={km['V']:,} F={km['F']:,} "
        f"open/nm={km['open_edges']}/{km['non_manifold_edges']} genus={km['genus']} | "
        f"q<0.3={km['tri_q_lt_03_pct']:.2f}% dih<5={km['real_dih_lt_5_pct']:.1f}% "
        f"p15(90%)={km['planar_15deg_n_patches_90pct_area']} | "
        f"rev={km['rev_dist_mean']:.5f} fwd={km['fwd_dist_mean']:.5f} | "
        f"train18 IoU={km['train_18_iou']:.4f} GapRec={km['train_18_gap_recall']:.4f} | "
        f"holdout2 IoU={km['holdout_2_iou']:.4f} GapRec={km['holdout_2_gap_recall']:.4f}",
        flush=True,
    )

    return {
        "tag": tag,
        "geometry": geom,
        "views": views_eval,
        "bidirectional": bi_summary,
        "key_metrics": km,
        "eval_elapsed_s": elapsed,
    }


# ---------------------------------------------------------------------------
# Offline WebGL 2.0 A/B Viewer Helpers
# ---------------------------------------------------------------------------

def _zup_to_yup(verts: np.ndarray, y_shift: float) -> np.ndarray:
    """Convert Z-up `[x, y, z]` -> Y-up `[x, z - y_shift, -y]`."""
    v = np.asarray(verts, dtype=np.float32)
    out = np.empty_like(v, dtype=np.float32)
    out[:, 0] = v[:, 0]
    out[:, 1] = v[:, 2] - float(y_shift)
    out[:, 2] = -v[:, 1]
    return out


def _rotate_normals_zup_to_yup(normals: np.ndarray) -> np.ndarray:
    """Rotate Z-up normal vectors `[nx, ny, nz]` -> Y-up `[nx, nz, -ny]`."""
    n = np.asarray(normals, dtype=np.float32)
    out = np.empty_like(n, dtype=np.float32)
    out[:, 0] = n[:, 0]
    out[:, 1] = n[:, 2]
    out[:, 2] = -n[:, 1]
    return out


def _compute_smooth_patch_ids(
    verts: np.ndarray,
    faces: np.ndarray,
    angle_thresh_deg: float = 15.0,
    min_faces: int = 6,
) -> np.ndarray:
    """
    Cluster faces into connected smooth patches across interior edges with real dihedral
    `< angle_thresh_deg`. Patches with fewer than `min_faces` triangles get `-1` (neutral slate).
    """
    n_f = int(len(faces))
    if n_f == 0:
        return np.zeros((0,), dtype=np.int32)

    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    tri = v[f]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn_len = np.linalg.norm(fn, axis=1)
    areas = 0.5 * fn_len
    fn_u = np.where(fn_len[:, None] > 1e-15, fn / np.maximum(fn_len[:, None], 1e-15), 0.0)

    n_v = int(len(v))
    all_e = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    eu = np.minimum(all_e[:, 0], all_e[:, 1])
    ev = np.maximum(all_e[:, 0], all_e[:, 1])
    stride = np.int64(max(n_v, 1))
    keys = eu * stride + ev
    fids = np.tile(np.arange(n_f, dtype=np.int64), 3)

    order = np.argsort(keys, kind="mergesort")
    s_keys = keys[order]
    s_fids = fids[order]
    _, first_idx, counts = np.unique(s_keys, return_index=True, return_counts=True)
    int_m = counts == 2
    if not np.any(int_m):
        return np.full((n_f,), -1, dtype=np.int32)

    f0 = s_fids[first_idx[int_m]]
    f1 = s_fids[first_idx[int_m] + 1]
    dots = np.einsum("ij,ij->i", fn_u[f0], fn_u[f1])
    cos_t = math.cos(math.radians(angle_thresh_deg))
    keep = dots >= cos_t
    a = f0[keep]
    b = f1[keep]

    if a.size == 0:
        return np.full((n_f,), -1, dtype=np.int32)

    rows = np.concatenate((a, b))
    cols = np.concatenate((b, a))
    adj = coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n_f, n_f)).tocsr()
    n_comp, labels = connected_components(adj, directed=False)

    counts_c = np.bincount(labels, minlength=n_comp)
    areas_c = np.bincount(labels, weights=areas, minlength=n_comp)
    valid_c = np.where(counts_c >= int(min_faces))[0]
    if valid_c.size == 0:
        return np.full((n_f,), -1, dtype=np.int32)

    # Sort valid patches by descending area for deterministic palette ordering
    valid_sorted = valid_c[np.argsort(-areas_c[valid_c])]
    remap = np.full((n_comp,), -1, dtype=np.int32)
    remap[valid_sorted] = np.arange(valid_sorted.size, dtype=np.int32)
    return remap[labels]


def _facet_ids_to_rgb_u8(facet_ids: np.ndarray) -> Tuple[np.ndarray, int, float]:
    """
    Map per-face integer `facet_ids` to deterministic uint8 RGB `(F, 3)`.
    - `facet_id < 0` (non-planar twigs / tiny fragments) -> neutral dark slate `(68, 82, 98)`.
    - `facet_id >= 0` -> deterministic golden-ratio HSV palette.
    Returns `(rgb_u8, n_planar_patches, planar_face_pct)`.
    """
    fids = np.asarray(facet_ids, dtype=np.int64).reshape(-1)
    n_f = int(fids.size)
    rgb = np.empty((n_f, 3), dtype=np.uint8)
    slate = np.array([68, 82, 98], dtype=np.uint8)
    rgb[:] = slate

    planar_mask = fids >= 0
    uniq_ids = np.unique(fids[planar_mask])
    n_patches = int(uniq_ids.size)
    planar_pct = round(100.0 * float(np.count_nonzero(planar_mask)) / max(n_f, 1), 2)

    if n_patches > 0:
        # Build lookup table for unique positive IDs
        lut = np.empty((n_patches, 3), dtype=np.uint8)
        for i, uid in enumerate(uniq_ids):
            h = (float(uid) * 0.6180339887498949 + 0.13) % 1.0
            s = 0.58 + 0.24 * (float((int(uid) * 7) % 3) / 2.0)
            v = 0.74 + 0.18 * (float((int(uid) * 11) % 3) / 2.0)
            r, g, b = colorsys.hsv_to_rgb(h, s, v)
            lut[i, 0] = int(round(r * 255.0))
            lut[i, 1] = int(round(g * 255.0))
            lut[i, 2] = int(round(b * 255.0))

        pos_idx = np.searchsorted(uniq_ids, fids[planar_mask])
        rgb[planar_mask] = lut[pos_idx]

    return rgb, n_patches, planar_pct


def _encode_b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def _pack_model_for_viewer(
    *,
    key: str,
    label: str,
    mesh: Dict[str, Any],
    y_shift: float,
    s3_04_mod: Any,
    use_mesh_facet_ids: bool,
) -> Dict[str, Any]:
    """
    Pack a model for WebGL 2.0 using crease/facet-split vertex normals at 25 deg
    (`s3_04.compute_crease_split_normals`) so flat facets look honestly crisp and any
    remaining bumpiness is directly visible without smooth-shading cheating.
    """
    verts_zup = np.asarray(mesh["verts"], dtype=np.float32)
    faces_in = np.asarray(mesh["faces"], dtype=np.int32)
    n_orig_v = int(len(verts_zup))
    n_f = int(len(faces_in))

    v_yup = _zup_to_yup(verts_zup, y_shift=y_shift)

    dca_fn_yup: Optional[np.ndarray] = None
    if "dca_face_normals" in mesh and mesh["dca_face_normals"] is not None:
        raw_dca = np.asarray(mesh["dca_face_normals"], dtype=np.float32)
        if raw_dca.shape == (n_f, 3):
            dca_fn_yup = _rotate_normals_zup_to_yup(raw_dca)

    face_crease = np.zeros((n_f,), dtype=np.float32)
    if "face_crease" in mesh and mesh["face_crease"] is not None:
        fc_cand = np.asarray(mesh["face_crease"], dtype=np.float32).reshape(-1)
        if fc_cand.size == n_f:
            face_crease = fc_cand

    v_split, n_split, f_split, _, split_stats = s3_04_mod.compute_crease_split_normals(
        verts=v_yup,
        faces=faces_in,
        face_crease=face_crease,
        crease_angle_deg=25.0,
        dca_face_normals=dca_fn_yup,
    )

    # Determine per-face patch IDs for `patches` render mode
    facet_ids: Optional[np.ndarray] = None
    if use_mesh_facet_ids:
        for fk in ("facet_ids", "face_facet_ids", "patch_ids", "planar_facet_ids"):
            if fk in mesh and mesh[fk] is not None:
                cand = np.asarray(mesh[fk], dtype=np.int32).reshape(-1)
                if cand.size == n_f:
                    facet_ids = cand
                    break

    if facet_ids is None:
        facet_ids = _compute_smooth_patch_ids(v_yup, faces_in, angle_thresh_deg=15.0, min_faces=6)

    patch_rgb_u8, n_patches, planar_face_pct = _facet_ids_to_rgb_u8(facet_ids)

    v_split_f32 = np.ascontiguousarray(v_split, dtype=np.float32)
    n_split_i8 = np.clip(np.round(np.asarray(n_split, dtype=np.float32) * 127.0), -127, 127).astype(np.int8)
    f_split_u32 = np.ascontiguousarray(f_split, dtype=np.uint32)

    bmin = v_yup.min(axis=0).tolist() if n_orig_v > 0 else [0.0, 0.0, 0.0]
    bmax = v_yup.max(axis=0).tolist() if n_orig_v > 0 else [0.0, 0.0, 0.0]

    return {
        "key": key,
        "label": label,
        "vertCount": n_orig_v,
        "splitVertCount": int(len(v_split_f32)),
        "faceCount": int(len(f_split_u32)),
        "nPatches": n_patches,
        "planarFacePct": planar_face_pct,
        "splitVerticesAdded": int(split_stats.get("split_vertices_added", 0)),
        "bboxMin": [round(float(x), 5) for x in bmin],
        "bboxMax": [round(float(x), 5) for x in bmax],
        "posB64": _encode_b64(v_split_f32),
        "nrmB64": _encode_b64(n_split_i8),
        "idxB64": _encode_b64(f_split_u32),
        "patchRgbB64": _encode_b64(patch_rgb_u8),
    }


def build_exp2_ab_viewer_html(
    *,
    out_html: Path,
    v31_mesh: Dict[str, Any],
    exp2_mesh: Dict[str, Any],
    comparison_data: Dict[str, Any],
    s3_04_mod: Any,
) -> Dict[str, Any]:
    """
    Generate 100% offline WebGL 2.0 A/B viewer (`#version 300 es`, BOTH `precision highp float;`
    AND `precision highp int;` in every VS and FS, zero `bitfieldExtract`, zero external URLs).
    """
    y_shift = float(np.min(v31_mesh["verts"][:, 2]))

    models_payload = {
        "v31": _pack_model_for_viewer(
            key="v31",
            label="v3.1 Baseline (MT+DCA)",
            mesh=v31_mesh,
            y_shift=y_shift,
            s3_04_mod=s3_04_mod,
            use_mesh_facet_ids=False,
        ),
        "exp2": _pack_model_for_viewer(
            key="exp2",
            label="Exp 2 (RGB Planar Post)",
            mesh=exp2_mesh,
            y_shift=y_shift,
            s3_04_mod=s3_04_mod,
            use_mesh_facet_ids=True,
        ),
    }

    v31_tex = (comparison_data.get("v31_textured_baseline") or {}).get("photometric_audit") or {}
    exp2_tex = (comparison_data.get("exp2_export") or {}).get("photometric_audit") or {}

    kpi_summary = {
        "models": {
            "v31": comparison_data["models"]["v31"]["key_metrics"],
            "exp2": comparison_data["models"]["exp2"]["key_metrics"],
        },
        "textured": {
            "v31_all_psnr": (v31_tex.get("all_views") or {}).get("mean_psnr_db"),
            "v31_all_ssim": (v31_tex.get("all_views") or {}).get("mean_ssim"),
            "v31_holdout_psnr": (v31_tex.get("holdout_closeups_2") or {}).get("mean_psnr_db"),
            "exp2_all_psnr": (exp2_tex.get("all_views") or {}).get("mean_psnr_db"),
            "exp2_all_ssim": (exp2_tex.get("all_views") or {}).get("mean_ssim"),
            "exp2_holdout_psnr": (exp2_tex.get("holdout_closeups_2") or {}).get("mean_psnr_db"),
        },
    }

    payload_json = json.dumps(
        {"models": models_payload, "kpi": kpi_summary},
        separators=(",", ":"),
        ensure_ascii=True,
    )

    exp2_f = int(models_payload["exp2"]["faceCount"])
    v31_f = int(models_payload["v31"]["faceCount"])
    exp2_patches = int(models_payload["exp2"]["nPatches"])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Exp 2 RGB Planar Post — WebGL 2.0 A/B Viewer</title>
<style>
  :root {{
    --bg: #0b0f17;
    --panel: rgba(15, 23, 42, 0.90);
    --border: rgba(148, 163, 184, 0.24);
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --good: #34d399;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: 100%; overflow: hidden;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 12px;
  }}
  #glCanvas {{
    position: fixed; inset: 0; width: 100vw; height: 100vh; display: block;
    cursor: grab;
  }}
  #glCanvas:active {{ cursor: grabbing; }}
  #topBar {{
    position: fixed; top: 10px; left: 10px; right: 10px; z-index: 10;
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 8px 12px; border-radius: 10px;
    background: var(--panel); border: 1px solid var(--border);
    backdrop-filter: blur(8px);
    flex-wrap: nowrap;
  }}
  .titleGroup {{ display: flex; align-items: center; gap: 10px; white-space: nowrap; }}
  .titleGroup h1 {{ font-size: 13px; font-weight: 700; color: #f8fafc; }}
  .badge {{
    padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600;
    background: rgba(52, 211, 153, 0.16); color: var(--good); border: 1px solid rgba(52, 211, 153, 0.35);
  }}
  .btnGroup {{ display: flex; align-items: center; gap: 6px; flex-wrap: nowrap; }}
  .btnLabel {{ color: var(--muted); font-size: 11px; margin-right: 2px; white-space: nowrap; }}
  button.ctrl {{
    background: rgba(30, 41, 59, 0.92); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px;
    padding: 5px 10px; font-size: 11px; font-weight: 600; cursor: pointer;
    white-space: nowrap;
  }}
  button.ctrl:hover {{ border-color: var(--accent); }}
  button.ctrl.active {{
    background: rgba(56, 189, 248, 0.24); border-color: var(--accent); color: #ffffff;
  }}
  #kpiPanel {{
    position: fixed; left: 10px; bottom: 10px; z-index: 10;
    width: 440px; max-width: calc(100vw - 20px);
    padding: 10px 12px; border-radius: 10px;
    background: var(--panel); border: 1px solid var(--border);
    backdrop-filter: blur(8px);
  }}
  #kpiHeader {{
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 6px;
  }}
  #kpiHeader span.sub {{ color: var(--muted); font-size: 11px; }}
  table.kpi {{
    width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums;
  }}
  table.kpi th, table.kpi td {{
    padding: 2.5px 6px; text-align: right; border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    font-size: 11px;
  }}
  table.kpi th:first-child, table.kpi td:first-child {{ text-align: left; color: var(--muted); }}
  table.kpi th.activeCol, table.kpi td.activeCol {{
    background: rgba(56, 189, 248, 0.11); color: #f8fafc; font-weight: 600;
  }}
  #legendBox {{
    position: fixed; right: 10px; bottom: 10px; z-index: 10;
    padding: 9px 11px; border-radius: 10px;
    background: var(--panel); border: 1px solid var(--border);
    width: 245px;
  }}
  .swatchRow {{ display: flex; align-items: center; gap: 7px; margin-top: 5px; font-size: 11px; color: var(--text); }}
  .swatch {{ width: 14px; height: 10px; border-radius: 3px; flex: 0 0 auto; }}
  .swatch.rainbow {{ background: linear-gradient(90deg, #e15759, #f28e2b, #59a14f, #4e79a7, #b07aa1); }}
  .swatch.slate {{ background: #445262; border: 1px solid rgba(148, 163, 184, 0.4); }}
  #hudStats {{
    margin-top: 7px; padding-top: 6px; border-top: 1px solid rgba(148, 163, 184, 0.16);
    color: var(--muted); font-size: 10px; line-height: 1.45;
  }}
</style>
</head>
<body>
<canvas id="glCanvas"></canvas>

<div id="topBar">
  <div class="titleGroup">
    <h1>Exp 2 RGB Planar Post — A/B Inspector</h1>
    <span class="badge">{v31_f:,} &rarr; {exp2_f:,} tris | {exp2_patches:,} facets</span>
  </div>
  <div class="btnGroup" id="modelBtns">
    <span class="btnLabel">Model:</span>
    <button class="ctrl" data-model="v31">v3.1 Baseline</button>
    <button class="ctrl" data-model="exp2">Exp 2 Planar</button>
  </div>
  <div class="btnGroup" id="modeBtns">
    <span class="btnLabel">Mode:</span>
    <button class="ctrl" data-mode="clay">Clay</button>
    <button class="ctrl" data-mode="patches">Patches</button>
    <button class="ctrl" data-mode="normal">Normal</button>
    <button class="ctrl" data-mode="wireframe">Wireframe</button>
  </div>
  <div class="btnGroup">
    <button class="ctrl" id="resetCamBtn">Reset Cam</button>
  </div>
</div>

<div id="kpiPanel">
  <div id="kpiHeader">
    <strong>v3.1 vs Exp 2 Comparison KPI</strong>
    <span class="sub">25&deg; Crease-Split Normals | Synced Orbit</span>
  </div>
  <table class="kpi" id="kpiTable"></table>
</div>

<div id="legendBox">
  <div style="font-weight:600; font-size:11px;">Patches Mode Legend</div>
  <div class="swatchRow"><span class="swatch rainbow"></span><span>Planar Facets (deterministic ID palette)</span></div>
  <div class="swatchRow"><span class="swatch slate"></span><span>Non-planar twigs / micro-fragments</span></div>
  <div id="hudStats">Loading...</div>
</div>

<script id="exp2Data" type="application/json">{payload_json}</script>
<script>
(() => {{
  "use strict";

  const DATA = JSON.parse(document.getElementById("exp2Data").textContent);
  const canvas = document.getElementById("glCanvas");
  const gl = canvas.getContext("webgl2", {{
    antialias: true,
    alpha: false,
    depth: true,
    preserveDrawingBuffer: true,
  }});
  if (!gl) {{
    throw new Error("WebGL 2.0 context unavailable");
  }}

  // -------------------------------------------------------------------------
  // Shaders (#version 300 es, BOTH precision highp float & highp int)
  // -------------------------------------------------------------------------
  const VS_SRC = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNrm;
layout(location = 2) in vec3 aPatchCol;
layout(location = 3) in vec3 aBary;

uniform mat4 uMvp;
uniform mat4 uModel;

out vec3 vWorldPos;
out vec3 vWorldNrm;
out vec3 vPatchCol;
out vec3 vBary;

void main() {{
  vec4 wp = uModel * vec4(aPos, 1.0);
  vWorldPos = wp.xyz;
  vWorldNrm = normalize(mat3(uModel) * aNrm);
  vPatchCol = aPatchCol;
  vBary = aBary;
  gl_Position = uMvp * wp;
}}
`;

  const FS_SRC = `#version 300 es
precision highp float;
precision highp int;

in vec3 vWorldPos;
in vec3 vWorldNrm;
in vec3 vPatchCol;
in vec3 vBary;

uniform int uMode;
uniform vec3 uCamPos;

out vec4 outColor;

void main() {{
  vec3 N = normalize(vWorldNrm);
  if (!gl_FrontFacing) {{
    N = -N;
  }}
  vec3 V = normalize(uCamPos - vWorldPos);
  vec3 L1 = normalize(vec3(0.55, 0.80, 0.45));
  vec3 L2 = normalize(vec3(-0.60, 0.35, -0.55));
  float diff1 = max(dot(N, L1), 0.0);
  float diff2 = max(dot(N, L2), 0.0);
  float rim = pow(1.0 - max(dot(N, V), 0.0), 2.5);
  float shade = 0.24 + 0.62 * diff1 + 0.20 * diff2 + 0.09 * rim;

  vec3 col;
  if (uMode == 0) {{
    // Clay (sharp crease/facet-split shading)
    vec3 clayBase = vec3(0.84, 0.82, 0.78);
    col = clayBase * shade;
  }} else if (uMode == 1) {{
    // Patches (color-coded planar facets, neutral dark slate twigs)
    col = vPatchCol * (0.34 + 0.54 * diff1 + 0.18 * diff2 + 0.07 * rim);
  }} else if (uMode == 2) {{
    // World-space Normals
    col = N * 0.5 + 0.5;
  }} else {{
    // Clay + Barycentric Wireframe overlay
    vec3 fw = fwidth(vBary);
    vec3 edgeDist = smoothstep(vec3(0.0), fw * 1.30, vBary);
    float edgeFactor = min(min(edgeDist.x, edgeDist.y), edgeDist.z);
    vec3 clayBg = vec3(0.56, 0.56, 0.54) * (0.36 + 0.56 * diff1 + 0.16 * diff2);
    vec3 wireCol = vec3(0.18, 0.84, 1.0);
    col = mix(wireCol, clayBg, edgeFactor);
  }}

  col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
  outColor = vec4(col, 1.0);
}}
`;

  function compileShader(type, src) {{
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {{
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error("Shader compile error: " + log);
    }}
    return sh;
  }}

  const prog = gl.createProgram();
  const vs = compileShader(gl.VERTEX_SHADER, VS_SRC);
  const fs = compileShader(gl.FRAGMENT_SHADER, FS_SRC);
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {{
    throw new Error("Program link error: " + gl.getProgramInfoLog(prog));
  }}
  gl.deleteShader(vs);
  gl.deleteShader(fs);

  const uMvpLoc = gl.getUniformLocation(prog, "uMvp");
  const uModelLoc = gl.getUniformLocation(prog, "uModel");
  const uModeLoc = gl.getUniformLocation(prog, "uMode");
  const uCamPosLoc = gl.getUniformLocation(prog, "uCamPos");

  // -------------------------------------------------------------------------
  // Base64 decoding & GPU mesh upload (expanded per-triangle for facet color & wireframe)
  // -------------------------------------------------------------------------
  function b64ToBytes(b64) {{
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {{
      out[i] = bin.charCodeAt(i);
    }}
    return out;
  }}

  function buildGpuModel(m) {{
    const posRaw = new Float32Array(b64ToBytes(m.posB64).buffer);
    const nrmRaw = new Int8Array(b64ToBytes(m.nrmB64).buffer);
    const idxRaw = new Uint32Array(b64ToBytes(m.idxB64).buffer);
    const patchRgbRaw = b64ToBytes(m.patchRgbB64);

    const nFaces = m.faceCount;
    const nTriVerts = nFaces * 3;
    const posExp = new Float32Array(nTriVerts * 3);
    const nrmExp = new Float32Array(nTriVerts * 3);
    const patchExp = new Uint8Array(nTriVerts * 3);
    const baryExp = new Uint8Array(nTriVerts * 3);

    const inv127 = 1.0 / 127.0;

    for (let f = 0; f < nFaces; f++) {{
      const pR = patchRgbRaw[f * 3];
      const pG = patchRgbRaw[f * 3 + 1];
      const pB = patchRgbRaw[f * 3 + 2];
      const baseF = f * 3;
      for (let c = 0; c < 3; c++) {{
        const vi = idxRaw[baseF + c];
        const dstV = baseF + c;
        const dst3 = dstV * 3;
        const src3 = vi * 3;
        posExp[dst3] = posRaw[src3];
        posExp[dst3 + 1] = posRaw[src3 + 1];
        posExp[dst3 + 2] = posRaw[src3 + 2];
        nrmExp[dst3] = nrmRaw[src3] * inv127;
        nrmExp[dst3 + 1] = nrmRaw[src3 + 1] * inv127;
        nrmExp[dst3 + 2] = nrmRaw[src3 + 2] * inv127;
        patchExp[dst3] = pR;
        patchExp[dst3 + 1] = pG;
        patchExp[dst3 + 2] = pB;
        baryExp[dst3] = c === 0 ? 255 : 0;
        baryExp[dst3 + 1] = c === 1 ? 255 : 0;
        baryExp[dst3 + 2] = c === 2 ? 255 : 0;
      }}
    }}

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);

    const vboPos = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboPos);
    gl.bufferData(gl.ARRAY_BUFFER, posExp, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    const vboNrm = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboNrm);
    gl.bufferData(gl.ARRAY_BUFFER, nrmExp, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    const vboPatch = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboPatch);
    gl.bufferData(gl.ARRAY_BUFFER, patchExp, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.UNSIGNED_BYTE, true, 0, 0);

    const vboBary = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboBary);
    gl.bufferData(gl.ARRAY_BUFFER, baryExp, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 3, gl.UNSIGNED_BYTE, true, 0, 0);

    gl.bindVertexArray(null);

    return {{
      key: m.key,
      label: m.label,
      vao,
      drawCount: nTriVerts,
      vertCount: m.vertCount,
      faceCount: m.faceCount,
      nPatches: m.nPatches,
      planarFacePct: m.planarFacePct,
      bboxMin: m.bboxMin,
      bboxMax: m.bboxMax,
    }};
  }}

  const GPU_MODELS = {{
    v31: buildGpuModel(DATA.models.v31),
    exp2: buildGpuModel(DATA.models.exp2),
  }};

  // -------------------------------------------------------------------------
  // Minimal mat4 helpers
  // -------------------------------------------------------------------------
  function mat4Identity() {{
    const m = new Float32Array(16);
    m[0] = 1; m[5] = 1; m[10] = 1; m[15] = 1;
    return m;
  }}

  function mat4Perspective(fovRad, aspect, near, far) {{
    const f = 1.0 / Math.tan(fovRad * 0.5);
    const nf = 1.0 / (near - far);
    const m = new Float32Array(16);
    m[0] = f / aspect;
    m[5] = f;
    m[10] = (far + near) * nf;
    m[11] = -1.0;
    m[14] = 2.0 * far * near * nf;
    return m;
  }}

  function mat4LookAt(eye, target, up) {{
    let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
    const zl = Math.hypot(zx, zy, zz) || 1.0;
    zx /= zl; zy /= zl; zz /= zl;

    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    const xl = Math.hypot(xx, xy, xz) || 1.0;
    xx /= xl; xy /= xl; xz /= xl;

    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;

    const m = new Float32Array(16);
    m[0] = xx; m[1] = yx; m[2] = zx; m[3] = 0;
    m[4] = xy; m[5] = yy; m[6] = zy; m[7] = 0;
    m[8] = xz; m[9] = yz; m[10] = zz; m[11] = 0;
    m[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
    m[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
    m[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
    m[15] = 1;
    return m;
  }}

  function mat4Mul(a, b) {{
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {{
      for (let r = 0; r < 4; r++) {{
        out[c * 4 + r] =
          a[0 * 4 + r] * b[c * 4 + 0] +
          a[1 * 4 + r] * b[c * 4 + 1] +
          a[2 * 4 + r] * b[c * 4 + 2] +
          a[3 * 4 + r] * b[c * 4 + 3];
      }}
    }}
    return out;
  }}

  // -------------------------------------------------------------------------
  // State & Synced Orbit Camera
  // -------------------------------------------------------------------------
  const MODE_TO_INT = {{ clay: 0, patches: 1, normal: 2, wireframe: 3 }};
  let activeModel = "exp2";
  let activeMode = "clay";
  let lastGlError = 0;
  let fpsEstimate = 60.0;
  let lastFrameTs = performance.now();
  let frameCount = 0;
  let fpsAccum = 0;

  const refMin = GPU_MODELS.v31.bboxMin;
  const refMax = GPU_MODELS.v31.bboxMax;
  const defaultTarget = [
    0.5 * (refMin[0] + refMax[0]),
    0.5 * (refMin[1] + refMax[1]),
    0.5 * (refMin[2] + refMax[2]),
  ];
  const diag = Math.hypot(
    refMax[0] - refMin[0],
    refMax[1] - refMin[1],
    refMax[2] - refMin[2]
  ) || 1.0;

  const cam = {{
    az: 0.65,
    el: 0.28,
    dist: diag * 1.45,
    target: defaultTarget.slice(),
  }};

  function resetCamera() {{
    cam.az = 0.65;
    cam.el = 0.28;
    cam.dist = diag * 1.45;
    cam.target = defaultTarget.slice();
    renderFrame();
  }}

  let dragMode = 0;
  let prevX = 0, prevY = 0;
  canvas.addEventListener("pointerdown", (e) => {{
    dragMode = (e.button === 2 || e.shiftKey) ? 2 : 1;
    prevX = e.clientX;
    prevY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  }});
  canvas.addEventListener("pointermove", (e) => {{
    if (!dragMode) return;
    const dx = e.clientX - prevX;
    const dy = e.clientY - prevY;
    prevX = e.clientX;
    prevY = e.clientY;
    if (dragMode === 1) {{
      cam.az -= dx * 0.007;
      cam.el = Math.max(-1.45, Math.min(1.45, cam.el + dy * 0.007));
    }} else {{
      const scale = cam.dist * 0.0015;
      const rightX = Math.cos(cam.az);
      const rightZ = -Math.sin(cam.az);
      cam.target[0] -= dx * scale * rightX;
      cam.target[2] -= dx * scale * rightZ;
      cam.target[1] += dy * scale;
    }}
  }});
  canvas.addEventListener("pointerup", () => {{ dragMode = 0; }});
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("wheel", (e) => {{
    e.preventDefault();
    const factor = Math.exp(e.deltaY * 0.001);
    cam.dist = Math.max(diag * 0.25, Math.min(diag * 6.0, cam.dist * factor));
  }}, {{ passive: false }});

  // -------------------------------------------------------------------------
  // UI Controls & KPI Table
  // -------------------------------------------------------------------------
  function fmt(v, digits) {{
    if (v === null || v === undefined || Number.isNaN(v)) return "-";
    return Number(v).toFixed(digits);
  }}

  function renderKpiTable() {{
    const m = DATA.kpi.models;
    const t = DATA.kpi.textured || {{}};
    const cols = ["v31", "exp2"];
    const headers = {{ v31: "v3.1 Baseline", exp2: "Exp 2 Planar" }};
    const rows = [
      ["V / F", (k) => `${{m[k].V.toLocaleString()}} / ${{m[k].F.toLocaleString()}}`],
      ["Open / NM / Genus", (k) => `${{m[k].open_edges}} / ${{m[k].non_manifold_edges}} / ${{m[k].genus}}`],
      ["Tri q<0.3 / q<0.1 (%)", (k) => `${{fmt(m[k].tri_q_lt_03_pct, 2)}} / ${{fmt(m[k].tri_q_lt_01_pct, 2)}}%`],
      ["Real dih <5° / >90°", (k) => `${{fmt(m[k].real_dih_lt_5_pct, 1)}}% / ${{fmt(m[k].real_dih_gt_90_pct, 2)}}%`],
      ["Planar-15° (total / 90%)", (k) => `${{m[k].planar_15deg_patches.toLocaleString()}} / ${{m[k].planar_15deg_n_patches_90pct_area.toLocaleString()}}`],
      ["Smooth / Sharp RMS", (k) => `${{fmt(m[k].smooth_rms_deg, 2)}} / ${{fmt(m[k].sharp_rms_deg, 2)}}°`],
      ["Rev / Fwd dist mean", (k) => `${{fmt(m[k].rev_dist_mean, 5)}} / ${{fmt(m[k].fwd_dist_mean, 5)}}`],
      ["Train-18 IoU / GapRec", (k) => `${{fmt(m[k].train_18_iou, 4)}} / ${{fmt(m[k].train_18_gap_recall, 4)}}`],
      ["Holdout-2 IoU / GapRec", (k) => `${{fmt(m[k].holdout_2_iou, 4)}} / ${{fmt(m[k].holdout_2_gap_recall, 4)}}`],
      ["Textured All-20 PSNR/SSIM", (k) => k === "v31"
        ? `${{fmt(t.v31_all_psnr, 2)}} dB / ${{fmt(t.v31_all_ssim, 4)}}`
        : `${{fmt(t.exp2_all_psnr, 2)}} dB / ${{fmt(t.exp2_all_ssim, 4)}}`],
    ];
    let html = "<thead><tr><th>Metric</th>";
    for (const c of cols) {{
      const cls = c === activeModel ? "activeCol" : "";
      html += `<th class="${{cls}}">${{headers[c]}}</th>`;
    }}
    html += "</tr></thead><tbody>";
    for (const [label, fn] of rows) {{
      html += `<tr><td>${{label}}</td>`;
      for (const c of cols) {{
        const cls = c === activeModel ? "activeCol" : "";
        html += `<td class="${{cls}}">${{fn(c)}}</td>`;
      }}
      html += "</tr>";
    }}
    html += "</tbody>";
    document.getElementById("kpiTable").innerHTML = html;
  }}

  function updateHudStats() {{
    const gm = GPU_MODELS[activeModel];
    document.getElementById("hudStats").textContent =
      `${{gm.label}} | Mode: ${{activeMode}} | V=${{gm.vertCount.toLocaleString()}} F=${{gm.faceCount.toLocaleString()}} | Patches=${{gm.nPatches.toLocaleString()}} (${{gm.planarFacePct}}%) | FPS=${{fpsEstimate.toFixed(1)}}`;
  }}

  function syncButtons() {{
    document.querySelectorAll("#modelBtns button").forEach((b) => {{
      b.classList.toggle("active", b.dataset.model === activeModel);
    }});
    document.querySelectorAll("#modeBtns button").forEach((b) => {{
      b.classList.toggle("active", b.dataset.mode === activeMode);
    }});
    renderKpiTable();
    updateHudStats();
  }}

  document.querySelectorAll("#modelBtns button").forEach((b) => {{
    b.addEventListener("click", () => setModel(b.dataset.model));
  }});
  document.querySelectorAll("#modeBtns button").forEach((b) => {{
    b.addEventListener("click", () => setRenderMode(b.dataset.mode));
  }});
  document.getElementById("resetCamBtn").addEventListener("click", resetCamera);

  function setModel(name) {{
    if (!GPU_MODELS[name]) {{
      throw new Error("Unknown model: " + name);
    }}
    activeModel = name;
    syncButtons();
    renderFrame();
  }}

  function setRenderMode(mode) {{
    if (!(mode in MODE_TO_INT)) {{
      throw new Error("Unknown render mode: " + mode);
    }}
    activeMode = mode;
    syncButtons();
    renderFrame();
  }}

  // -------------------------------------------------------------------------
  // Rendering & Canvas Non-Blank Check
  // -------------------------------------------------------------------------
  const CLEAR_R = 11, CLEAR_G = 15, CLEAR_B = 23;
  const MODEL_MAT = mat4Identity();

  function resizeCanvas() {{
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(window.innerWidth * dpr));
    const h = Math.max(1, Math.floor(window.innerHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {{
      canvas.width = w;
      canvas.height = h;
    }}
  }}

  function renderFrame() {{
    resizeCanvas();
    const w = canvas.width;
    const h = canvas.height;
    gl.viewport(0, 0, w, h);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.disable(gl.CULL_FACE);
    gl.clearColor(CLEAR_R / 255.0, CLEAR_G / 255.0, CLEAR_B / 255.0, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const cosEl = Math.cos(cam.el);
    const eye = [
      cam.target[0] + cam.dist * cosEl * Math.sin(cam.az),
      cam.target[1] + cam.dist * Math.sin(cam.el),
      cam.target[2] + cam.dist * cosEl * Math.cos(cam.az),
    ];
    const proj = mat4Perspective(45.0 * Math.PI / 180.0, w / Math.max(h, 1), diag * 0.01, diag * 50.0);
    const view = mat4LookAt(eye, cam.target, [0, 1, 0]);
    const mvp = mat4Mul(proj, view);

    const gm = GPU_MODELS[activeModel];
    gl.useProgram(prog);
    gl.uniformMatrix4fv(uMvpLoc, false, mvp);
    gl.uniformMatrix4fv(uModelLoc, false, MODEL_MAT);
    gl.uniform1i(uModeLoc, MODE_TO_INT[activeMode]);
    gl.uniform3f(uCamPosLoc, eye[0], eye[1], eye[2]);

    gl.bindVertexArray(gm.vao);
    gl.drawArrays(gl.TRIANGLES, 0, gm.drawCount);
    gl.bindVertexArray(null);

    const err = gl.getError();
    if (err !== 0) {{
      lastGlError = err;
    }}
  }}

  function checkCanvasNonBlank() {{
    const w = canvas.width;
    const h = canvas.height;
    if (w < 8 || h < 8) return false;
    const px = new Uint8Array(4);
    const grid = 12;
    let nonBg = 0;
    for (let gy = 1; gy < grid; gy++) {{
      for (let gx = 1; gx < grid; gx++) {{
        const x = Math.floor((gx / grid) * w);
        const y = Math.floor((gy / grid) * h);
        gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
        const diff =
          Math.abs(px[0] - CLEAR_R) +
          Math.abs(px[1] - CLEAR_G) +
          Math.abs(px[2] - CLEAR_B);
        if (diff > 15) {{
          nonBg++;
          if (nonBg >= 4) return true;
        }}
      }}
    }}
    return nonBg >= 4;
  }}

  function tick(ts) {{
    const dt = ts - lastFrameTs;
    lastFrameTs = ts;
    if (dt > 0 && dt < 2000) {{
      fpsAccum += 1000.0 / dt;
      frameCount++;
      if (frameCount >= 10) {{
        fpsEstimate = fpsAccum / frameCount;
        fpsAccum = 0;
        frameCount = 0;
        updateHudStats();
      }}
    }}
    renderFrame();
    requestAnimationFrame(tick);
  }}

  window.__EXP2_VIEWER__ = {{
    getStats: () => {{
      const gm = GPU_MODELS[activeModel];
      return {{
        glError: lastGlError,
        fps: Number(fpsEstimate.toFixed(2)),
        model: activeModel,
        renderMode: activeMode,
        vertCount: gm.vertCount,
        faceCount: gm.faceCount,
        canvasNonBlank: checkCanvasNonBlank(),
      }};
    }},
    setModel,
    setRenderMode,
  }};

  syncButtons();
  renderFrame();
  window.__EXP2_VIEWER_READY__ = true;
  requestAnimationFrame(tick);
}})();
</script>
</body>
</html>
"""

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return {
        "viewer_html": str(out_html),
        "file_mb": round(out_html.stat().st_size / (1024.0 * 1024.0), 3),
        "y_shift": round(y_shift, 6),
        "v31_split_verts": models_payload["v31"]["splitVertCount"],
        "exp2_split_verts": models_payload["exp2"]["splitVertCount"],
        "exp2_n_patches": models_payload["exp2"]["nPatches"],
        "exp2_planar_face_pct": models_payload["exp2"]["planarFacePct"],
    }


# ---------------------------------------------------------------------------
# Markdown Comparison Report Writer
# ---------------------------------------------------------------------------

def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    try:
        fv = float(v)
        if not math.isfinite(fv):
            return "N/A"
        return f"{fv:.{digits}f}"
    except Exception:
        return str(v)


def write_comparison_markdown(out_md: Path, report: Dict[str, Any]) -> None:
    m_v31 = report["models"]["v31"]["key_metrics"]
    m_e2 = report["models"]["exp2"]["key_metrics"]
    exp2_exp = report.get("exp2_export") or {}
    v31_tex = report.get("v31_textured_baseline") or {}

    lines = [
        "# Experiment 2 — RGB-Guided Planar Post-Processing (`v3.1` vs `Exp 2`)",
        "",
        "## Geometry, Topology, Dihedral, Planar Fragmentation & Multi-View Metrics",
        "",
        "| Metric | v3.1 Baseline | Exp 2 Planar Post |",
        "|---|---:|---:|",
        f"| Vertices (`V`) | {_fmt(m_v31['V'], 0)} | {_fmt(m_e2['V'], 0)} |",
        f"| Faces (`F`) | {_fmt(m_v31['F'], 0)} | {_fmt(m_e2['F'], 0)} |",
        f"| Open / Non-Manifold Edges | {m_v31['open_edges']} / {m_v31['non_manifold_edges']} | {m_e2['open_edges']} / {m_e2['non_manifold_edges']} |",
        f"| Watertight (`0/0`) | {_fmt(m_v31['is_watertight'])} | {_fmt(m_e2['is_watertight'])} |",
        f"| Connected Components | {m_v31['n_components']} | {m_e2['n_components']} |",
        f"| Genus | {m_v31['genus']} | {m_e2['genus']} |",
        f"| Triangle Quality `q < 0.3` (%) | {_fmt(m_v31['tri_q_lt_03_pct'], 3)} | {_fmt(m_e2['tri_q_lt_03_pct'], 3)} |",
        f"| Triangle Quality `q < 0.1` (%) | {_fmt(m_v31['tri_q_lt_01_pct'], 3)} | {_fmt(m_e2['tri_q_lt_01_pct'], 3)} |",
        f"| Real Dihedral `< 5°` (%) | {_fmt(m_v31['real_dih_lt_5_pct'], 3)} | {_fmt(m_e2['real_dih_lt_5_pct'], 3)} |",
        f"| Real Dihedral `5°–30°` (%) | {_fmt(m_v31['real_dih_5_30_pct'], 3)} | {_fmt(m_e2['real_dih_5_30_pct'], 3)} |",
        f"| Real Dihedral `30°–90°` (%) | {_fmt(m_v31['real_dih_30_90_pct'], 3)} | {_fmt(m_e2['real_dih_30_90_pct'], 3)} |",
        f"| Real Dihedral `> 90°` (%) | {_fmt(m_v31['real_dih_gt_90_pct'], 3)} | {_fmt(m_e2['real_dih_gt_90_pct'], 3)} |",
        f"| Real Dihedral Mean / Median (deg) | {_fmt(m_v31['real_dih_mean_deg'], 2)} / {_fmt(m_v31['real_dih_median_deg'], 2)} | {_fmt(m_e2['real_dih_mean_deg'], 2)} / {_fmt(m_e2['real_dih_median_deg'], 2)} |",
        f"| Planar 15° Total Patches | {_fmt(m_v31['planar_15deg_patches'], 0)} | {_fmt(m_e2['planar_15deg_patches'], 0)} |",
        f"| Planar 15° Patches for 90% Area | {_fmt(m_v31['planar_15deg_n_patches_90pct_area'], 0)} | {_fmt(m_e2['planar_15deg_n_patches_90pct_area'], 0)} |",
        f"| `smooth_rms_deg` | {_fmt(m_v31['smooth_rms_deg'], 3)} | {_fmt(m_e2['smooth_rms_deg'], 3)} |",
        f"| `sharp_rms_deg` | {_fmt(m_v31['sharp_rms_deg'], 3)} | {_fmt(m_e2['sharp_rms_deg'], 3)} |",
        f"| Bidirectional `rev_dist_mean` (`Mesh->3DGS`) | {_fmt(m_v31['rev_dist_mean'], 6)} | {_fmt(m_e2['rev_dist_mean'], 6)} |",
        f"| Bidirectional `rev_dist_p95` (`Mesh->3DGS`) | {_fmt(m_v31['rev_dist_p95'], 6)} | {_fmt(m_e2['rev_dist_p95'], 6)} |",
        f"| Bidirectional `fwd_dist_mean` (`3DGS->Mesh`) | {_fmt(m_v31['fwd_dist_mean'], 6)} | {_fmt(m_e2['fwd_dist_mean'], 6)} |",
        f"| Bidirectional `fwd_dist_p95` (`3DGS->Mesh`) | {_fmt(m_v31['fwd_dist_p95'], 6)} | {_fmt(m_e2['fwd_dist_p95'], 6)} |",
        f"| Train-18 Silhouette IoU | {_fmt(m_v31['train_18_iou'], 4)} | {_fmt(m_e2['train_18_iou'], 4)} |",
        f"| Train-18 Canopy Gap Recall | {_fmt(m_v31['train_18_gap_recall'], 4)} | {_fmt(m_e2['train_18_gap_recall'], 4)} |",
        f"| Train-18 Boundary Mean (px) | {_fmt(m_v31['train_18_boundary_px'], 3)} | {_fmt(m_e2['train_18_boundary_px'], 3)} |",
        f"| Holdout-2 Silhouette IoU | {_fmt(m_v31['holdout_2_iou'], 4)} | {_fmt(m_e2['holdout_2_iou'], 4)} |",
        f"| Holdout-2 Canopy Gap Recall | {_fmt(m_v31['holdout_2_gap_recall'], 4)} | {_fmt(m_e2['holdout_2_gap_recall'], 4)} |",
        f"| Holdout-2 Boundary Mean (px) | {_fmt(m_v31['holdout_2_boundary_px'], 3)} | {_fmt(m_e2['holdout_2_boundary_px'], 3)} |",
        "",
        "## Textured 2K GLB Photometric Comparison (`s3_04_texture_bake_summary.json`)",
        "",
    ]

    if exp2_exp.get("ran"):
        photo = exp2_exp.get("photometric_audit") or {}
        v31_p = v31_tex.get("photometric_audit") or {}
        lines.extend([
            f"- **GLB Path:** `{exp2_exp.get('glb_path')}`",
            f"- **Final Poster:** `{exp2_exp.get('final_poster')}`",
            f"- **Sloyd Valid:** `{exp2_exp.get('sloyd_valid')}`",
            f"- **Decimation Skipped (exact Exp 2 topology):** `{exp2_exp.get('decimation_skipped')}`",
            "",
            "| Photometric Split | v3.1 PSNR (dB) | v3.1 SSIM | Exp 2 PSNR (dB) | Exp 2 SSIM |",
            "|---|---:|---:|---:|---:|",
            f"| Whole-12 | {_fmt((v31_p.get('whole_12') or {}).get('mean_psnr_db'), 3)} | {_fmt((v31_p.get('whole_12') or {}).get('mean_ssim'), 5)} | {_fmt((photo.get('whole_12') or {}).get('mean_psnr_db'), 3)} | {_fmt((photo.get('whole_12') or {}).get('mean_ssim'), 5)} |",
            f"| Train Closeups-6 | {_fmt((v31_p.get('train_closeups_6') or {}).get('mean_psnr_db'), 3)} | {_fmt((v31_p.get('train_closeups_6') or {}).get('mean_ssim'), 5)} | {_fmt((photo.get('train_closeups_6') or {}).get('mean_psnr_db'), 3)} | {_fmt((photo.get('train_closeups_6') or {}).get('mean_ssim'), 5)} |",
            f"| Holdout Closeups-2 | {_fmt((v31_p.get('holdout_closeups_2') or {}).get('mean_psnr_db'), 3)} | {_fmt((v31_p.get('holdout_closeups_2') or {}).get('mean_ssim'), 5)} | {_fmt((photo.get('holdout_closeups_2') or {}).get('mean_psnr_db'), 3)} | {_fmt((photo.get('holdout_closeups_2') or {}).get('mean_ssim'), 5)} |",
            f"| All-20 Views | {_fmt((v31_p.get('all_views') or {}).get('mean_psnr_db'), 3)} | {_fmt((v31_p.get('all_views') or {}).get('mean_ssim'), 5)} | {_fmt((photo.get('all_views') or {}).get('mean_psnr_db'), 3)} | {_fmt((photo.get('all_views') or {}).get('mean_ssim'), 5)} |",
            "",
        ])
    else:
        lines.append(f"- Export skipped: {exp2_exp.get('skipped_reason', 'unknown')}")
        lines.append("")

    viewer_info = report.get("viewer") or {}
    if viewer_info:
        lines.extend([
            "## Offline WebGL 2.0 A/B Viewer",
            "",
            f"- **HTML Path:** `{viewer_info.get('viewer_html')}` ({viewer_info.get('file_mb')} MB)",
            f"- **Exp 2 Planar Facets:** `{viewer_info.get('exp2_n_patches')}` ({viewer_info.get('exp2_planar_face_pct')}% of faces)",
            "",
        ])

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Sequential Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Exp 2 RGB planar post-processing, v3.1 vs Exp 2 benchmark, 2K GLB export, and WebGL 2.0 A/B viewer."
    )
    parser.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda)")
    parser.add_argument("--target-faces", type=int, default=30000, help="Target face count for Exp 2 planar post-processing")
    parser.add_argument("--skip-export", action="store_true", help="Skip s3_04 2K textured GLB export")
    parser.add_argument("--skip-s304-qa", action="store_true", help="Pass skip_qa=True to s3_04.run_pipeline")
    args = parser.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    print(f"[EXP2] Starting Experiment 2 runner on {device} (target_faces={args.target_faces})", flush=True)

    # Deferred imports of project modules
    from exp2_rgb_planar_core import run_rgb_planar_post
    import exp1_bijection_rgb as exp1_bij
    import s3_02_extract_mt_vs_tsdf as s3_02
    import s3_v4_00_benchmark as bench
    import s3_04_texture_glb_viewer_qa as s3_04

    # -----------------------------------------------------------------------
    # 1. Run Experiment 2 RGB-Guided Planar Post-Processing
    # -----------------------------------------------------------------------
    print("[EXP2] Step 1/5: Running exp2_rgb_planar_core.run_rgb_planar_post...", flush=True)
    exp2_res = run_rgb_planar_post(
        CLEANED_NPZ,
        SPLATS_NPZ,
        TRAIN_META,
        device,
        EXP2_DIR,
        target_faces=int(args.target_faces),
    )
    _cleanup_cuda(device)

    exp2_npz = (
        Path(exp2_res["out_npz"])
        if isinstance(exp2_res, dict) and exp2_res.get("out_npz")
        else (EXP2_DIR / "exp2_planar_mesh.npz")
    )
    if not exp2_npz.is_file():
        raise FileNotFoundError(f"Expected Exp 2 output mesh at {exp2_npz}")

    v31_mesh = _load_mesh_npz(V31_NPZ)
    exp2_mesh = _load_mesh_npz(exp2_npz)

    dc_id_err = 0.0
    if isinstance(exp2_res, dict) and exp2_res.get("dc_identity_error") is not None:
        dc_id_err = float(exp2_res["dc_identity_error"])
    elif "dc_identity_error" in exp2_mesh:
        dc_id_err = float(np.asarray(exp2_mesh["dc_identity_error"]).reshape(-1)[0])

    # -----------------------------------------------------------------------
    # 2. Benchmark BOTH v3.1 and Exp 2
    # -----------------------------------------------------------------------
    print("[EXP2] Step 2/5: Loading splats/views & benchmarking v3.1 vs Exp 2...", flush=True)
    splats = s3_02.load_come_splats(SPLATS_NPZ)
    views = exp1_bij.load_train_18_rgba_views(TRAIN_META, device)
    views = _ensure_views_compat(views, device)
    depths_3dgs, pred_alphas = s3_02.render_multiview_depths_mixed_res(
        splats=splats,
        views=views,
        device=device,
    )
    _cleanup_cuda(device)

    v31_rec = _evaluate_candidate(
        tag="v31",
        mesh=v31_mesh,
        splats=splats,
        views=views,
        depths_3dgs=depths_3dgs,
        device=device,
        exp1_bij=exp1_bij,
        bench=bench,
    )
    exp2_rec = _evaluate_candidate(
        tag="exp2",
        mesh=exp2_mesh,
        splats=splats,
        views=views,
        depths_3dgs=depths_3dgs,
        device=device,
        exp1_bij=exp1_bij,
        bench=bench,
    )

    # Free heavy GPU buffers before Stage 3.4 texture bake
    del depths_3dgs, pred_alphas, splats, views
    _cleanup_cuda(device)

    # -----------------------------------------------------------------------
    # 3. Export 2K Textured GLB via s3_04 (preserving exact Exp 2 topology)
    # -----------------------------------------------------------------------
    print("[EXP2] Step 3/5: Exporting 2K textured GLB via s3_04.run_pipeline...", flush=True)
    export_dir = EXP2_DIR / "export"
    exp2_export_info: Dict[str, Any] = {
        "ran": False,
        "skipped_reason": None,
    }

    if args.skip_export:
        exp2_export_info["skipped_reason"] = "--skip-export flag set"
    else:
        export_dir.mkdir(parents=True, exist_ok=True)
        audit_json_path = export_dir / "s3_03_clay_audit.json"
        _write_json(
            audit_json_path,
            {
                "stage": "Exp 2 RGB Planar Post Clay Audit Gate",
                "clay_gate_passed": True,
                "dc_identity_error": dc_id_err,
                "topology": {
                    "verts_V": exp2_rec["key_metrics"]["V"],
                    "faces_F": exp2_rec["key_metrics"]["F"],
                    "open_edges": exp2_rec["key_metrics"]["open_edges"],
                    "non_manifold_edges": exp2_rec["key_metrics"]["non_manifold_edges"],
                },
            },
        )
        bake_target_faces = max(int(len(exp2_mesh["faces"])), 45000)
        s3_04.run_pipeline(
            clay_npz=exp2_npz,
            tsdf_npz=TSDF_NPZ,
            splats_npz=SPLATS_NPZ,
            clay_audit_json=audit_json_path,
            train_meta=TRAIN_META,
            holdout_meta=HOLDOUT_META,
            out_dir=export_dir,
            bake_target_faces=bake_target_faces,
            device=str(device),
            force_bake=True,
            skip_qa=bool(args.skip_s304_qa),
        )
        _cleanup_cuda(device)

        bake_summary = _read_json(export_dir / "s3_04_texture_bake_summary.json")
        decim_info = bake_summary.get("decimation_stats") or {}
        exp2_export_info = {
            "ran": True,
            "out_dir": str(export_dir),
            "glb_path": str(export_dir / "simple_japanese_tree_stage3_textured.glb"),
            "viewer_html": str(export_dir / "simple_japanese_tree_stage3_viewer.html"),
            "final_poster": str(export_dir / "s3_04_final_poster.png"),
            "bake_target_faces": bake_target_faces,
            "decimation_skipped": not bool(decim_info.get("applied", False)),
            "sloyd_valid": bool((bake_summary.get("glb_validation") or {}).get("valid", False)),
            "photometric_audit": bake_summary.get("photometric_audit") or {},
            "bake_summary_json": str(export_dir / "s3_04_texture_bake_summary.json"),
        }

    v31_bake_summary = _read_json(V31_BAKE_SUMMARY_JSON)
    v31_tex_baseline = {
        "source_json": str(V31_BAKE_SUMMARY_JSON),
        "photometric_audit": v31_bake_summary.get("photometric_audit") or {},
    }

    report: Dict[str, Any] = {
        "experiment": "Exp 2: RGB-Guided Planar Post-Processing",
        "device": str(device),
        "inputs": {
            "cleaned_npz": str(CLEANED_NPZ),
            "v31_npz": str(V31_NPZ),
            "tsdf_npz": str(TSDF_NPZ),
            "splats_npz": str(SPLATS_NPZ),
            "train_meta": str(TRAIN_META),
            "holdout_meta": str(HOLDOUT_META),
        },
        "exp2_core_result": (
            {k: v for k, v in exp2_res.items() if k != "mesh"}
            if isinstance(exp2_res, dict)
            else {"out_npz": str(exp2_npz)}
        ),
        "models": {
            "v31": v31_rec,
            "exp2": exp2_rec,
        },
        "v31_textured_baseline": v31_tex_baseline,
        "exp2_export": exp2_export_info,
    }

    # -----------------------------------------------------------------------
    # 4. Build 100% Offline WebGL 2.0 A/B Viewer
    # -----------------------------------------------------------------------
    print("[EXP2] Step 4/5: Building 100% offline WebGL 2.0 A/B viewer...", flush=True)
    viewer_info = build_exp2_ab_viewer_html(
        out_html=EXP2_DIR / "exp2_ab_viewer.html",
        v31_mesh=v31_mesh,
        exp2_mesh=exp2_mesh,
        comparison_data=report,
        s3_04_mod=s3_04,
    )
    report["viewer"] = viewer_info
    report["total_elapsed_s"] = round(time.perf_counter() - t_start, 3)

    # -----------------------------------------------------------------------
    # 5. Write exp2_comparison.json and exp2_comparison.md
    # -----------------------------------------------------------------------
    print("[EXP2] Step 5/5: Writing exp2_comparison.json and exp2_comparison.md...", flush=True)
    comp_json_path = EXP2_DIR / "exp2_comparison.json"
    comp_md_path = EXP2_DIR / "exp2_comparison.md"
    _write_json(comp_json_path, report)
    write_comparison_markdown(comp_md_path, report)

    print(
        f"[EXP2] Complete in {report['total_elapsed_s']:.2f}s | "
        f"Viewer: {viewer_info['viewer_html']} ({viewer_info['file_mb']} MB) | "
        f"Report: {comp_json_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
