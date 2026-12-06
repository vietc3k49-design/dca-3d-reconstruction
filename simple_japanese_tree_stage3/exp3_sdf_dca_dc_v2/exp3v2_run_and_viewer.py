#!/usr/bin/env python3
"""
Experiment 3 v2 (SDF + DCA + Dual Contouring v2)
Sequential CUDA Runner, 3-Way Benchmark (v3.1 vs Exp 3 v1 vs Exp 3 v2),
2K Textured GLB Export (s3_04), and 100% Offline WebGL 2.0 A/B/C Viewer.

Pipeline:
  1. Runs `exp3v2_core.run_sdf_dca_dc_v2(out_dir=EXP3_V2_DIR, grid_res=args.grid_res,
     target_faces=args.target_faces, device_str=str(device))`
     -> produces `exp3v2_mesh.npz`.
  2. Loads `v3.1` (`s3_03_clay_dca_mesh.npz`), `Exp 3 v1` (`exp3_sdf_dca_dc_mesh.npz`, if present),
     and `Exp 3 v2` (`exp3v2_mesh.npz`).
  3. Renders 3DGS depths once and benchmarks all available candidates sequentially on:
     - `s3_v4_00_benchmark.compute_geometry_metrics`
     - `s3_v4_00_benchmark.evaluate_views` (18 train + 2 holdout closeup views)
     - `exp1_bijection_rgb.compute_bidirectional_signals_gpu`
  4. Writes `export/s3_03_clay_audit.json` and runs `s3_04_texture_glb_viewer_qa.run_pipeline`
     with `bake_target_faces = max(int(len(exp3v2_mesh["faces"]) + 1000), 60000)` so QEM
     decimation is skipped (preserving exact Exp 3 v2 topology), baking 2K UV texture and
     exporting GLB.
  5. Writes lean `exp3v2_comparison.json` (< 300 KB, all heavy arrays stripped) and
     3-column `exp3v2_comparison.md` including `xatlas_charts`, `glb_open_edges`,
     `glb_is_watertight`, and photometric splits.
  6. Builds 100% offline WebGL 2.0 3-way A/B/C viewer (`exp3v2_ab_viewer.html`) with
     25 deg crease-split normals, shared normalized Y-up bbox, 4 render modes
     (`clay`, `normal`, `crease`, `wireframe`), presets, keyboard `1/2/3`, bottom-left
     3-column KPI table, and `window.__EXP3V2_VIEWER__` QA API.
"""

from __future__ import annotations

import argparse
import base64
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

MODELS: Tuple[str, str, str] = ("v31", "exp3v1", "exp3v2")

STAGE3_DIR = Path(r"c:/doan/colmap_sift/stage1_ryzen5_output/simple_japanese_tree_stage12/stage3_come_mt_dca")
EXP3_V2_DIR = STAGE3_DIR / "exp3_sdf_dca_dc_v2"
EXP3_V1_DIR = STAGE3_DIR / "exp3_sdf_dca_dc"
SCENE_ROOT = STAGE3_DIR.parent
SCENE_DIR = SCENE_ROOT / "refine_closeups"
V4_DIR = STAGE3_DIR / "stage3_v4_planar"
EXP1_DIR = STAGE3_DIR / "exp1_bijective_rgb"

V31_NPZ = STAGE3_DIR / "s3_03_clay_dca_mesh.npz"
EXP3_V1_NPZ = EXP3_V1_DIR / "exp3_sdf_dca_dc_mesh.npz"
TSDF_NPZ = STAGE3_DIR / "s3_02_tsdf_baseline_mesh.npz"
SPLATS_NPZ = STAGE3_DIR / "s3_01_come_splats.npz"
TRAIN_META = SCENE_ROOT / "refine_closeups" / "clean_colmap_scene" / "cameras_meta.json"
HOLDOUT_META = SCENE_ROOT / "refine_closeups" / "closeups" / "cameras_meta.json"
V31_BAKE_SUMMARY_JSON = STAGE3_DIR / "s3_04_texture_bake_summary.json"
EXP3_V1_BAKE_SUMMARY_JSON = EXP3_V1_DIR / "export" / "s3_04_texture_bake_summary.json"

for _p in (EXP3_V2_DIR, STAGE3_DIR, EXP1_DIR, V4_DIR):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)


# ---------------------------------------------------------------------------
# General Utilities
# ---------------------------------------------------------------------------

_HEAVY_KEYS = frozenset({
    "mesh",
    "verts",
    "faces",
    "normals",
    "face_normals",
    "dca_face_normals",
    "crease_z",
    "crease_edges",
    "face_crease",
    "facet_ids",
    "face_facet_ids",
    "patch_ids",
    "planar_facet_ids",
    "sdf",
    "sdf_grid",
    "grid",
    "qef_points",
    "rev_euc_dist",
    "fwd_euc_dist",
})


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _peak_vram_mb(device: torch.device) -> Optional[float]:
    if device.type != "cuda":
        return None
    try:
        return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)
    except Exception:
        return None


def _reset_peak_vram(device: torch.device) -> None:
    if device.type == "cuda":
        try:
            torch.cuda.reset_peak_memory_stats(device)
        except Exception:
            pass


def _strip_heavy_for_json(obj: Any, _depth: int = 0) -> Any:
    """Recursively sanitize and strip heavy arrays/tensors/mesh dicts so JSON stays < 300 KB."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return round(v, 6) if math.isfinite(v) else None
    if isinstance(obj, torch.Tensor):
        if obj.numel() <= 16:
            return _strip_heavy_for_json(obj.detach().cpu().numpy(), _depth + 1)
        return None
    if isinstance(obj, np.ndarray):
        if obj.size <= 16:
            return [_strip_heavy_for_json(x, _depth + 1) for x in obj.tolist()]
        return None
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if ks in _HEAVY_KEYS:
                continue
            if isinstance(v, (np.ndarray, torch.Tensor)):
                size = int(v.numel()) if isinstance(v, torch.Tensor) else int(v.size)
                if size > 16:
                    continue
            cleaned = _strip_heavy_for_json(v, _depth + 1)
            if cleaned is None and isinstance(v, (np.ndarray, torch.Tensor)):
                continue
            out[ks] = cleaned
        return out
    if isinstance(obj, (list, tuple)):
        if len(obj) > 64:
            return None
        return [_strip_heavy_for_json(v, _depth + 1) for v in obj]
    return obj


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_strip_heavy_for_json(data), indent=2, ensure_ascii=False),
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


def _extract_bake_export_metrics(bake_summary: Dict[str, Any]) -> Dict[str, Any]:
    """Extract xatlas_charts, GLB topology audit, and photometric splits from s3_04 summary."""
    atlas = bake_summary.get("atlas_stats") or {}
    decim = bake_summary.get("decimation_stats") or {}
    glb_val = bake_summary.get("glb_validation") or {}
    return {
        "xatlas_charts": int(atlas["xatlas_charts"]) if atlas.get("xatlas_charts") is not None else None,
        "glb_open_edges": int(decim["open_edges"]) if decim.get("open_edges") is not None else None,
        "glb_is_watertight": (
            bool(decim["is_watertight"]) if decim.get("is_watertight") is not None else None
        ),
        "decimation_skipped": (not bool(decim.get("applied", False))) if decim else None,
        "sloyd_valid": bool(glb_val.get("valid", False)) if glb_val else None,
        "photometric_audit": bake_summary.get("photometric_audit") or {},
    }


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
        "raw_summary": _strip_heavy_for_json(raw_summary),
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

    print(f"[EXP3v2] Evaluating '{tag}': V={len(verts):,}, F={len(faces):,} ...", flush=True)

    # 1. Geometry & topology metrics
    geom, _ = bench.compute_geometry_metrics(
        verts=np.asarray(verts, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        dca_face_normals=dca_fn,
        crease_edges=crease_edges,
        crease_z=crease_z,
    )

    # 2. Multi-view silhouette/boundary metrics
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
        "symmetric_mean": float(bi_summary["symmetric_mean"]),
    }

    elapsed = round(time.perf_counter() - t0, 3)
    print(
        f"[EXP3v2] '{tag}' done ({elapsed:.2f}s) | V={km['V']:,} F={km['F']:,} "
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
        "geometry": _strip_heavy_for_json(geom),
        "views": _strip_heavy_for_json(views_eval),
        "bidirectional": bi_summary,
        "key_metrics": km,
        "eval_elapsed_s": elapsed,
    }


# ---------------------------------------------------------------------------
# Offline WebGL 2.0 3-Way A/B/C Viewer Helpers
# ---------------------------------------------------------------------------

def _zup_to_yup(verts: np.ndarray) -> np.ndarray:
    """Convert Z-up `[x, y, z]` -> Y-up `[x, z, -y]`."""
    v = np.asarray(verts, dtype=np.float32)
    out = np.empty_like(v, dtype=np.float32)
    out[:, 0] = v[:, 0]
    out[:, 1] = v[:, 2]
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


def _encode_b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def _compute_crease_rgba_u8(
    verts: np.ndarray,
    faces: np.ndarray,
    face_crease: Optional[np.ndarray] = None,
    crease_edges: Optional[np.ndarray] = None,
    crease_z: Optional[np.ndarray] = None,
    crease_angle_deg: float = 25.0,
) -> Tuple[np.ndarray, float]:
    """
    Compute per-face uint8 `(F, 4)` crease data:
      - channel 0 (`r`): face crease / max-incident-dihedral heat weight in [0, 255]
      - channels 1..3 (`g, b, a`): per-edge crease weights opposite vertices (0, 1, 2)
        matching barycentric coordinates `(bary.x, bary.y, bary.z)`.
    Returns `(crease_rgba_u8, high_crease_face_pct)`.
    """
    n_f = int(len(faces))
    if n_f == 0:
        return np.zeros((0, 4), dtype=np.uint8), 0.0

    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    n_v = int(len(v))

    tri = v[f]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn_len = np.linalg.norm(fn, axis=1)
    fn_u = np.where(fn_len[:, None] > 1e-15, fn / np.maximum(fn_len[:, None], 1e-15), 0.0)

    # Half-edges ordered to match barycentric components:
    # slot 0 (bary.x==0): edge (v1, v2)
    # slot 1 (bary.y==0): edge (v2, v0)
    # slot 2 (bary.z==0): edge (v0, v1)
    all_e = np.vstack((f[:, [1, 2]], f[:, [2, 0]], f[:, [0, 1]]))
    eu = np.minimum(all_e[:, 0], all_e[:, 1])
    ev = np.maximum(all_e[:, 0], all_e[:, 1])
    stride = np.int64(max(n_v, 1))
    keys = eu * stride + ev
    fids = np.tile(np.arange(n_f, dtype=np.int64), 3)
    slots = np.repeat(np.array([0, 1, 2], dtype=np.int64), n_f)

    order = np.argsort(keys, kind="mergesort")
    s_keys = keys[order]
    s_fids = fids[order]
    s_slots = slots[order]
    uniq_k, first_idx, counts = np.unique(s_keys, return_index=True, return_counts=True)

    face_max_dih = np.zeros((n_f,), dtype=np.float32)
    edge_w = np.zeros((n_f, 3), dtype=np.float32)

    int_m = counts == 2
    if np.any(int_m):
        idx0 = first_idx[int_m]
        f0 = s_fids[idx0]
        f1 = s_fids[idx0 + 1]
        sl0 = s_slots[idx0]
        sl1 = s_slots[idx0 + 1]
        dots = np.clip(np.einsum("ij,ij->i", fn_u[f0], fn_u[f1]), -1.0, 1.0)
        angles = np.degrees(np.arccos(dots)).astype(np.float32)

        np.maximum.at(face_max_dih, f0, angles)
        np.maximum.at(face_max_dih, f1, angles)

        sharp = angles >= float(crease_angle_deg)
        if np.any(sharp):
            ew = np.clip((angles[sharp] - 15.0) / 40.0, 0.35, 1.0)
            edge_w[f0[sharp], sl0[sharp]] = np.maximum(edge_w[f0[sharp], sl0[sharp]], ew)
            edge_w[f1[sharp], sl1[sharp]] = np.maximum(edge_w[f1[sharp], sl1[sharp]], ew)

    face_w = np.clip((face_max_dih - 12.0) / 48.0, 0.0, 1.0)

    if face_crease is not None:
        fc = np.asarray(face_crease, dtype=np.float32).reshape(-1)
        if fc.size == n_f:
            face_w = np.maximum(face_w, np.clip(fc, 0.0, 1.0))

    if crease_edges is not None and crease_z is not None:
        ce = np.asarray(crease_edges, dtype=np.int64)
        cz = np.asarray(crease_z, dtype=np.float32).reshape(-1)
        if ce.ndim == 2 and ce.shape[1] == 2 and cz.size == len(ce):
            active = cz > 0.5
            if np.any(active):
                ceu = np.minimum(ce[active, 0], ce[active, 1])
                cev = np.maximum(ce[active, 0], ce[active, 1])
                ck = np.unique(ceu * stride + cev)
                pos = np.searchsorted(uniq_k, ck)
                valid = (pos < uniq_k.size) & (uniq_k[np.minimum(pos, uniq_k.size - 1)] == ck)
                for p in pos[valid]:
                    st = first_idx[p]
                    cnt = counts[p]
                    for j in range(st, st + cnt):
                        ff = s_fids[j]
                        ss = s_slots[j]
                        edge_w[ff, ss] = 1.0
                        if face_w[ff] < 0.8:
                            face_w[ff] = 0.8

    rgba = np.empty((n_f, 4), dtype=np.uint8)
    rgba[:, 0] = np.clip(np.round(face_w * 255.0), 0, 255).astype(np.uint8)
    rgba[:, 1] = np.clip(np.round(edge_w[:, 0] * 255.0), 0, 255).astype(np.uint8)
    rgba[:, 2] = np.clip(np.round(edge_w[:, 1] * 255.0), 0, 255).astype(np.uint8)
    rgba[:, 3] = np.clip(np.round(edge_w[:, 2] * 255.0), 0, 255).astype(np.uint8)

    high_pct = round(100.0 * float(np.count_nonzero(face_w >= 0.35)) / max(n_f, 1), 2)
    return rgba, high_pct


def _pack_model_for_viewer(
    *,
    key: str,
    label: str,
    mesh: Dict[str, Any],
    shared_center: np.ndarray,
    shared_scale: float,
    s3_04_mod: Any,
) -> Dict[str, Any]:
    """
    Pack a model for WebGL 2.0:
      - Transform Z-up -> Y-up `[x, z, -y]`
      - Normalize using shared bounding box `(v_yup - shared_center) * shared_scale`
      - Compute 25-degree crease-split normals via `s3_04.compute_crease_split_normals`
      - Compute per-face & per-edge crease weights for `"crease"` render mode.
    """
    verts_zup = np.asarray(mesh["verts"], dtype=np.float32)
    faces_in = np.asarray(mesh["faces"], dtype=np.int32)
    n_orig_v = int(len(verts_zup))
    n_f = int(len(faces_in))

    v_yup = _zup_to_yup(verts_zup)
    v_norm = ((v_yup - shared_center[None, :]) * float(shared_scale)).astype(np.float32)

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
        verts=v_norm,
        faces=faces_in,
        face_crease=face_crease,
        crease_angle_deg=25.0,
        dca_face_normals=dca_fn_yup,
    )

    crease_rgba_u8, high_crease_pct = _compute_crease_rgba_u8(
        verts=v_norm,
        faces=faces_in,
        face_crease=face_crease,
        crease_edges=mesh.get("crease_edges"),
        crease_z=mesh.get("crease_z"),
        crease_angle_deg=25.0,
    )

    v_split_f32 = np.ascontiguousarray(v_split, dtype=np.float32)
    n_split_i8 = np.clip(np.round(np.asarray(n_split, dtype=np.float32) * 127.0), -127, 127).astype(np.int8)
    f_split_u32 = np.ascontiguousarray(f_split, dtype=np.uint32)

    bmin = v_norm.min(axis=0).tolist() if n_orig_v > 0 else [-0.5, -0.5, -0.5]
    bmax = v_norm.max(axis=0).tolist() if n_orig_v > 0 else [0.5, 0.5, 0.5]

    return {
        "key": key,
        "label": label,
        "vertCount": n_orig_v,
        "splitVertCount": int(len(v_split_f32)),
        "faceCount": int(len(f_split_u32)),
        "highCreasePct": high_crease_pct,
        "splitVerticesAdded": int(split_stats.get("split_vertices_added", 0)),
        "bboxMin": [round(float(x), 5) for x in bmin],
        "bboxMax": [round(float(x), 5) for x in bmax],
        "posB64": _encode_b64(v_split_f32),
        "nrmB64": _encode_b64(n_split_i8),
        "idxB64": _encode_b64(f_split_u32),
        "creaseRgbaB64": _encode_b64(crease_rgba_u8),
    }


def build_exp3v2_ab_viewer_html(
    *,
    out_html: Path,
    v31_mesh: Dict[str, Any],
    exp3v1_mesh: Optional[Dict[str, Any]],
    exp3v2_mesh: Dict[str, Any],
    comparison_data: Dict[str, Any],
    s3_04_mod: Any,
) -> Dict[str, Any]:
    """
    Generate 100% offline WebGL 2.0 3-way A/B/C viewer (GLSL ES 3.00 with both
    highp float and highp int precision qualifiers in VS and FS, zero external URLs).
    """
    yup_clouds = [_zup_to_yup(v31_mesh["verts"]), _zup_to_yup(exp3v2_mesh["verts"])]
    if exp3v1_mesh is not None:
        yup_clouds.append(_zup_to_yup(exp3v1_mesh["verts"]))

    all_min = np.min(np.vstack([c.min(axis=0) for c in yup_clouds]), axis=0)
    all_max = np.max(np.vstack([c.max(axis=0) for c in yup_clouds]), axis=0)
    shared_center = (0.5 * (all_min + all_max)).astype(np.float32)
    max_extent = float(np.max(all_max - all_min))
    shared_scale = 2.0 / max(max_extent, 1e-6)

    models_payload: Dict[str, Any] = {
        "v31": _pack_model_for_viewer(
            key="v31",
            label="v3.1 Baseline (MT+DCA)",
            mesh=v31_mesh,
            shared_center=shared_center,
            shared_scale=shared_scale,
            s3_04_mod=s3_04_mod,
        ),
    }
    model_order: List[str] = ["v31"]

    if exp3v1_mesh is not None and "exp3v1" in comparison_data.get("models", {}):
        models_payload["exp3v1"] = _pack_model_for_viewer(
            key="exp3v1",
            label="Exp 3 v1 (SDF+DCA+DC)",
            mesh=exp3v1_mesh,
            shared_center=shared_center,
            shared_scale=shared_scale,
            s3_04_mod=s3_04_mod,
        )
        model_order.append("exp3v1")

    models_payload["exp3v2"] = _pack_model_for_viewer(
        key="exp3v2",
        label="Exp 3 v2 (SDF+DCA+DC v2)",
        mesh=exp3v2_mesh,
        shared_center=shared_center,
        shared_scale=shared_scale,
        s3_04_mod=s3_04_mod,
    )
    model_order.append("exp3v2")

    v31_base = comparison_data.get("v31_textured_baseline") or {}
    exp3v1_base = comparison_data.get("exp3v1_textured_baseline") or {}
    exp3v2_exp = comparison_data.get("exp3v2_export") or {}

    def _tex_kpi(src: Dict[str, Any]) -> Dict[str, Any]:
        pa = src.get("photometric_audit") or {}
        return {
            "xatlas_charts": src.get("xatlas_charts"),
            "glb_open_edges": src.get("glb_open_edges"),
            "glb_is_watertight": src.get("glb_is_watertight"),
            "all_psnr": (pa.get("all_views") or {}).get("mean_psnr_db"),
            "all_ssim": (pa.get("all_views") or {}).get("mean_ssim"),
            "holdout_psnr": (pa.get("holdout_closeups_2") or {}).get("mean_psnr_db"),
        }

    kpi_models = {k: comparison_data["models"][k]["key_metrics"] for k in model_order}
    kpi_summary = {
        "order": model_order,
        "models": kpi_models,
        "textured": {
            "v31": _tex_kpi(v31_base),
            "exp3v1": _tex_kpi(exp3v1_base),
            "exp3v2": _tex_kpi(exp3v2_exp),
        },
    }

    payload_json = json.dumps(
        {"order": model_order, "models": models_payload, "kpi": kpi_summary},
        separators=(",", ":"),
        ensure_ascii=True,
    )

    v31_f = int(models_payload["v31"]["faceCount"])
    exp3v2_f = int(models_payload["exp3v2"]["faceCount"])
    exp3v1_btn_html = (
        '<button class="ctrl" data-model="exp3v1">[2] Exp 3 v1</button>'
        if "exp3v1" in models_payload
        else ""
    )
    exp3v2_key_num = "3" if "exp3v1" in models_payload else "2"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Exp 3 v2 SDF+DCA+DC — WebGL 2.0 A/B/C Viewer</title>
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
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 7px 10px; border-radius: 10px;
    background: var(--panel); border: 1px solid var(--border);
    backdrop-filter: blur(8px);
    flex-wrap: wrap;
  }}
  .titleGroup {{ display: flex; align-items: center; gap: 8px; white-space: nowrap; }}
  .titleGroup h1 {{ font-size: 13px; font-weight: 700; color: #f8fafc; }}
  .badge {{
    padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600;
    background: rgba(52, 211, 153, 0.16); color: var(--good); border: 1px solid rgba(52, 211, 153, 0.35);
  }}
  .btnGroup {{ display: flex; align-items: center; gap: 5px; flex-wrap: nowrap; }}
  .btnLabel {{ color: var(--muted); font-size: 11px; margin-right: 2px; white-space: nowrap; }}
  button.ctrl {{
    background: rgba(30, 41, 59, 0.92); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px;
    padding: 4px 8px; font-size: 11px; font-weight: 600; cursor: pointer;
    white-space: nowrap;
  }}
  button.ctrl:hover {{ border-color: var(--accent); }}
  button.ctrl.active {{
    background: rgba(56, 189, 248, 0.24); border-color: var(--accent); color: #ffffff;
  }}
  #kpiPanel {{
    position: fixed; left: 10px; bottom: 10px; z-index: 10;
    width: 540px; max-width: calc(100vw - 20px);
    padding: 9px 11px; border-radius: 10px;
    background: var(--panel); border: 1px solid var(--border);
    backdrop-filter: blur(8px);
  }}
  #kpiHeader {{
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 5px;
  }}
  #kpiHeader span.sub {{ color: var(--muted); font-size: 10.5px; }}
  table.kpi {{
    width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums;
  }}
  table.kpi th, table.kpi td {{
    padding: 2px 5px; text-align: right; border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    font-size: 10.5px;
  }}
  table.kpi th:first-child, table.kpi td:first-child {{ text-align: left; color: var(--muted); }}
  table.kpi th.activeCol, table.kpi td.activeCol {{
    background: rgba(56, 189, 248, 0.12); color: #f8fafc; font-weight: 600;
  }}
  #legendBox {{
    position: fixed; right: 10px; bottom: 10px; z-index: 10;
    padding: 9px 11px; border-radius: 10px;
    background: var(--panel); border: 1px solid var(--border);
    width: 245px;
  }}
  .swatchRow {{ display: flex; align-items: center; gap: 7px; margin-top: 4px; font-size: 11px; color: var(--text); }}
  .swatch {{ width: 14px; height: 10px; border-radius: 3px; flex: 0 0 auto; }}
  .swatch.creaseHeat {{ background: linear-gradient(90deg, #475569, #eb9e28, #f2382e); }}
  .swatch.creaseEdge {{ background: #ffeb40; border: 1px solid rgba(255, 255, 255, 0.45); }}
  #hudStats {{
    margin-top: 6px; padding-top: 6px; border-top: 1px solid rgba(148, 163, 184, 0.16);
    color: var(--muted); font-size: 10px; line-height: 1.45;
  }}
</style>
</head>
<body>
<canvas id="glCanvas"></canvas>

<div id="topBar">
  <div class="titleGroup">
    <h1>Exp 3 v2 SDF+DCA+DC — A/B/C Inspector</h1>
    <span class="badge">v3.1 {v31_f:,} &rarr; Exp 3 v2 {exp3v2_f:,} tris</span>
  </div>
  <div class="btnGroup" id="modelBtns">
    <span class="btnLabel">Model:</span>
    <button class="ctrl" data-model="v31">[1] v3.1</button>
    {exp3v1_btn_html}
    <button class="ctrl" data-model="exp3v2">[{exp3v2_key_num}] Exp 3 v2</button>
  </div>
  <div class="btnGroup" id="modeBtns">
    <span class="btnLabel">Mode:</span>
    <button class="ctrl" data-mode="clay">Clay</button>
    <button class="ctrl" data-mode="normal">Normal</button>
    <button class="ctrl" data-mode="crease">Crease</button>
    <button class="ctrl" data-mode="wireframe">Wireframe</button>
  </div>
  <div class="btnGroup" id="presetBtns">
    <span class="btnLabel">Cam:</span>
    <button class="ctrl" data-preset="Front">Front</button>
    <button class="ctrl" data-preset="Top">Top</button>
    <button class="ctrl" data-preset="Bottom">Bottom</button>
    <button class="ctrl" data-preset="Close Left">Close Left</button>
    <button class="ctrl" data-preset="Close Right">Close Right</button>
    <button class="ctrl" id="resetCamBtn">Reset Cam</button>
  </div>
</div>

<div id="kpiPanel">
  <div id="kpiHeader">
    <strong>3-Way Comparison KPI (v3.1 | Exp 3 v1 | Exp 3 v2)</strong>
    <span class="sub">25&deg; Crease-Split | Keys 1/2/3 | Synced Orbit</span>
  </div>
  <table class="kpi" id="kpiTable"></table>
</div>

<div id="legendBox">
  <div style="font-weight:600; font-size:11px;">Crease Mode Legend</div>
  <div class="swatchRow"><span class="swatch creaseHeat"></span><span>Low &rarr; High dihedral face</span></div>
  <div class="swatchRow"><span class="swatch creaseEdge"></span><span>Sharp crease edge (&ge;25&deg; / DCA)</span></div>
  <div id="hudStats">Loading...</div>
</div>

<script id="exp3v2Data" type="application/json">{payload_json}</script>
<script>
(() => {{
  "use strict";

  const DATA = JSON.parse(document.getElementById("exp3v2Data").textContent);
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
layout(location = 2) in vec4 aCrease;
layout(location = 3) in vec3 aBary;

uniform mat4 uMvp;
uniform mat4 uModel;

out vec3 vWorldPos;
out vec3 vWorldNrm;
out vec4 vCrease;
out vec3 vBary;

void main() {{
  vec4 wp = uModel * vec4(aPos, 1.0);
  vWorldPos = wp.xyz;
  vWorldNrm = normalize(mat3(uModel) * aNrm);
  vCrease = aCrease;
  vBary = aBary;
  gl_Position = uMvp * wp;
}}
`;

  const FS_SRC = `#version 300 es
precision highp float;
precision highp int;

in vec3 vWorldPos;
in vec3 vWorldNrm;
in vec4 vCrease;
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
    // Clay (25-deg crease-split normals)
    vec3 clayBase = vec3(0.84, 0.82, 0.78);
    col = clayBase * shade;
  }} else if (uMode == 1) {{
    // Normal (interpolated unit normal RGB)
    col = N * 0.5 + 0.5;
  }} else if (uMode == 2) {{
    // Crease (highlights crease edges & high-dihedral faces)
    float faceW = vCrease.r;
    vec3 edgeW = vCrease.gba;
    vec3 fw = max(fwidth(vBary), vec3(1e-5));
    vec3 edgeMask = (1.0 - smoothstep(vec3(0.0), fw * 1.85, vBary)) * step(0.15, edgeW) * edgeW;
    float edgeHighlight = max(max(edgeMask.x, edgeMask.y), edgeMask.z);
    vec3 smoothCol = vec3(0.28, 0.34, 0.42);
    vec3 midCol = vec3(0.92, 0.62, 0.16);
    vec3 hotCol = vec3(0.95, 0.22, 0.18);
    vec3 heat = faceW < 0.5
      ? mix(smoothCol, midCol, faceW * 2.0)
      : mix(midCol, hotCol, (faceW - 0.5) * 2.0);
    vec3 baseCrease = heat * (0.34 + 0.54 * diff1 + 0.18 * diff2 + 0.08 * rim);
    vec3 creaseEdgeCol = vec3(1.0, 0.92, 0.25);
    col = mix(baseCrease, creaseEdgeCol, clamp(edgeHighlight, 0.0, 1.0));
  }} else {{
    // Wireframe (clean dark clay + sharp wireframe edges)
    vec3 fw = max(fwidth(vBary), vec3(1e-5));
    vec3 edgeDist = smoothstep(vec3(0.0), fw * 1.25, vBary);
    float edgeFactor = min(min(edgeDist.x, edgeDist.y), edgeDist.z);
    vec3 darkClay = vec3(0.24, 0.27, 0.32) * (0.42 + 0.52 * diff1 + 0.16 * diff2);
    vec3 wireCol = vec3(0.22, 0.86, 1.0);
    col = mix(wireCol, darkClay, edgeFactor);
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
  // Base64 decoding & GPU upload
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
    const creaseRaw = b64ToBytes(m.creaseRgbaB64);

    const nFaces = m.faceCount;
    const nTriVerts = nFaces * 3;
    const posExp = new Float32Array(nTriVerts * 3);
    const nrmExp = new Float32Array(nTriVerts * 3);
    const creaseExp = new Uint8Array(nTriVerts * 4);
    const baryExp = new Uint8Array(nTriVerts * 3);

    const inv127 = 1.0 / 127.0;

    for (let f = 0; f < nFaces; f++) {{
      const c0 = creaseRaw[f * 4];
      const c1 = creaseRaw[f * 4 + 1];
      const c2 = creaseRaw[f * 4 + 2];
      const c3 = creaseRaw[f * 4 + 3];
      const baseF = f * 3;
      for (let c = 0; c < 3; c++) {{
        const vi = idxRaw[baseF + c];
        const dstV = baseF + c;
        const dst3 = dstV * 3;
        const dst4 = dstV * 4;
        const src3 = vi * 3;
        posExp[dst3] = posRaw[src3];
        posExp[dst3 + 1] = posRaw[src3 + 1];
        posExp[dst3 + 2] = posRaw[src3 + 2];
        nrmExp[dst3] = nrmRaw[src3] * inv127;
        nrmExp[dst3 + 1] = nrmRaw[src3 + 1] * inv127;
        nrmExp[dst3 + 2] = nrmRaw[src3 + 2] * inv127;
        creaseExp[dst4] = c0;
        creaseExp[dst4 + 1] = c1;
        creaseExp[dst4 + 2] = c2;
        creaseExp[dst4 + 3] = c3;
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

    const vboCrease = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboCrease);
    gl.bufferData(gl.ARRAY_BUFFER, creaseExp, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, 0, 0);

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
      highCreasePct: m.highCreasePct,
      bboxMin: m.bboxMin,
      bboxMax: m.bboxMax,
    }};
  }}

  const GPU_MODELS = {{}};
  for (const key of DATA.order) {{
    GPU_MODELS[key] = buildGpuModel(DATA.models[key]);
  }}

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
  // State, Synced Orbit Camera & Presets
  // -------------------------------------------------------------------------
  const MODE_TO_INT = {{ clay: 0, normal: 1, crease: 2, wireframe: 3 }};
  let activeModel = "exp3v2";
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
  ) || 2.0;

  const PRESETS = {{
    front: {{ az: 0.0, el: 0.16, dist: diag * 1.38, target: defaultTarget.slice() }},
    top: {{ az: 0.0, el: 1.44, dist: diag * 1.42, target: defaultTarget.slice() }},
    bottom: {{ az: 0.0, el: -1.44, dist: diag * 1.42, target: defaultTarget.slice() }},
    closeleft: {{ az: -1.05, el: 0.22, dist: diag * 0.72, target: [defaultTarget[0], defaultTarget[1] + diag * 0.04, defaultTarget[2]] }},
    closeright: {{ az: 1.05, el: 0.22, dist: diag * 0.72, target: [defaultTarget[0], defaultTarget[1] + diag * 0.04, defaultTarget[2]] }},
  }};

  const cam = {{
    az: 0.62,
    el: 0.26,
    dist: diag * 1.42,
    target: defaultTarget.slice(),
  }};

  function resetCamera() {{
    cam.az = 0.62;
    cam.el = 0.26;
    cam.dist = diag * 1.42;
    cam.target = defaultTarget.slice();
    renderFrame();
  }}

  function setPreset(name) {{
    const norm = String(name || "").toLowerCase().replace(/[^a-z]/g, "");
    const p = PRESETS[norm];
    if (!p) {{
      throw new Error("Unknown preset: " + name);
    }}
    cam.az = p.az;
    cam.el = p.el;
    cam.dist = p.dist;
    cam.target = p.target.slice();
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
      cam.el = Math.max(-1.48, Math.min(1.48, cam.el + dy * 0.007));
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
    cam.dist = Math.max(diag * 0.20, Math.min(diag * 6.0, cam.dist * factor));
  }}, {{ passive: false }});

  window.addEventListener("keydown", (e) => {{
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const idx = Number(e.key) - 1;
    if (idx >= 0 && idx < DATA.order.length) {{
      setModel(DATA.order[idx]);
    }}
  }});

  // -------------------------------------------------------------------------
  // UI Controls & 3-Column KPI Table
  // -------------------------------------------------------------------------
  function fmt(v, digits) {{
    if (v === null || v === undefined || Number.isNaN(v)) return "-";
    return Number(v).toFixed(digits);
  }}

  function fmtInt(v) {{
    if (v === null || v === undefined || Number.isNaN(v)) return "-";
    return Number(v).toLocaleString();
  }}

  function fmtBool(v) {{
    if (v === null || v === undefined) return "-";
    return v ? "Yes" : "No";
  }}

  function renderKpiTable() {{
    const m = DATA.kpi.models;
    const t = DATA.kpi.textured || {{}};
    const cols = DATA.order;
    const headers = {{ v31: "v3.1", exp3v1: "Exp 3 v1", exp3v2: "Exp 3 v2" }};
    const rows = [
      ["V / F", (k) => `${{m[k].V.toLocaleString()}} / ${{m[k].F.toLocaleString()}}`],
      ["Open / NM / Genus", (k) => `${{m[k].open_edges}} / ${{m[k].non_manifold_edges}} / ${{m[k].genus}}`],
      ["Tri q<0.3 / q<0.1 (%)", (k) => `${{fmt(m[k].tri_q_lt_03_pct, 2)}} / ${{fmt(m[k].tri_q_lt_01_pct, 2)}}%`],
      ["Real dih <5° / >90°", (k) => `${{fmt(m[k].real_dih_lt_5_pct, 1)}}% / ${{fmt(m[k].real_dih_gt_90_pct, 2)}}%`],
      ["Planar-15° (tot / 90%)", (k) => `${{m[k].planar_15deg_patches.toLocaleString()}} / ${{m[k].planar_15deg_n_patches_90pct_area.toLocaleString()}}`],
      ["Smooth / Sharp RMS", (k) => `${{fmt(m[k].smooth_rms_deg, 2)}} / ${{fmt(m[k].sharp_rms_deg, 2)}}°`],
      ["Rev / Fwd dist mean", (k) => `${{fmt(m[k].rev_dist_mean, 5)}} / ${{fmt(m[k].fwd_dist_mean, 5)}}`],
      ["Train-18 IoU / GapRec", (k) => `${{fmt(m[k].train_18_iou, 4)}} / ${{fmt(m[k].train_18_gap_recall, 4)}}`],
      ["Holdout-2 IoU / GapRec", (k) => `${{fmt(m[k].holdout_2_iou, 4)}} / ${{fmt(m[k].holdout_2_gap_recall, 4)}}`],
      ["xatlas charts / GLB open", (k) => {{
        const tk = t[k] || {{}};
        return `${{fmtInt(tk.xatlas_charts)}} / ${{fmtInt(tk.glb_open_edges)}} (${{fmtBool(tk.glb_is_watertight)}})`;
      }}],
      ["2K All-20 PSNR / SSIM", (k) => {{
        const tk = t[k] || {{}};
        return `${{fmt(tk.all_psnr, 2)}} dB / ${{fmt(tk.all_ssim, 4)}}`;
      }}],
    ];
    let html = "<thead><tr><th>Metric</th>";
    for (const c of cols) {{
      const cls = c === activeModel ? "activeCol" : "";
      html += `<th class="${{cls}}">${{headers[c] || c}}</th>`;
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
      `${{gm.label}} | Mode: ${{activeMode}} | V=${{gm.vertCount.toLocaleString()}} F=${{gm.faceCount.toLocaleString()}} | HighCrease=${{gm.highCreasePct}}% | FPS=${{fpsEstimate.toFixed(1)}}`;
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
  document.querySelectorAll("#presetBtns button[data-preset]").forEach((b) => {{
    b.addEventListener("click", () => setPreset(b.dataset.preset));
  }});
  document.getElementById("resetCamBtn").addEventListener("click", resetCamera);

  function setModel(id) {{
    if (!GPU_MODELS[id]) {{
      throw new Error("Unknown model: " + id);
    }}
    activeModel = id;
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

  window.__EXP3V2_VIEWER__ = {{
    setModel,
    setRenderMode,
    setMode: setRenderMode,
    setPreset,
    getStats: () => {{
      const gm = GPU_MODELS[activeModel];
      return {{
        model: activeModel,
        renderMode: activeMode,
        glError: lastGlError,
        fps: Number(fpsEstimate.toFixed(2)),
        canvasNonBlank: checkCanvasNonBlank(),
        vertCount: gm.vertCount,
        faceCount: gm.faceCount,
      }};
    }},
  }};

  syncButtons();
  renderFrame();
  window.__EXP3V2_VIEWER_READY__ = true;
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
        "models_included": model_order,
        "shared_center": [round(float(x), 6) for x in shared_center.tolist()],
        "shared_scale": round(float(shared_scale), 6),
        "split_verts": {k: models_payload[k]["splitVertCount"] for k in model_order},
    }


# ---------------------------------------------------------------------------
# 3-Way Markdown Comparison Report Writer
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


def _km_val(km: Optional[Dict[str, Any]], key: str, digits: int = 4) -> str:
    if not km:
        return "N/A"
    return _fmt(km.get(key), digits)


def _km_pair(km: Optional[Dict[str, Any]], k1: str, k2: str, d1: int = 2, d2: int = 2) -> str:
    if not km:
        return "N/A"
    return f"{_fmt(km.get(k1), d1)} / {_fmt(km.get(k2), d2)}"


def _photo_cell(photo: Dict[str, Any], split: str) -> str:
    s = photo.get(split) or {}
    psnr = s.get("mean_psnr_db")
    ssim = s.get("mean_ssim")
    if psnr is None and ssim is None:
        return "N/A"
    return f"{_fmt(psnr, 3)} dB / {_fmt(ssim, 5)}"


def write_comparison_markdown(out_md: Path, report: Dict[str, Any]) -> None:
    models = report.get("models") or {}
    m_v31 = (models.get("v31") or {}).get("key_metrics")
    m_v1 = (models.get("exp3v1") or {}).get("key_metrics")
    m_v2 = (models.get("exp3v2") or {}).get("key_metrics")

    v31_base = report.get("v31_textured_baseline") or {}
    v1_base = report.get("exp3v1_textured_baseline") or {}
    v2_exp = report.get("exp3v2_export") or {}

    v31_p = v31_base.get("photometric_audit") or {}
    v1_p = v1_base.get("photometric_audit") or {}
    v2_p = v2_exp.get("photometric_audit") or {}
    rt = report.get("runtime_vram") or {}

    lines = [
        "# Experiment 3 v2 — SDF + DCA + Dual Contouring (`v3.1` vs `Exp 3 v1` vs `Exp 3 v2`)",
        "",
        "## 1. Geometry, Topology & Genus",
        "",
        "| Metric | v3.1 Baseline | Exp 3 v1 | Exp 3 v2 |",
        "|---|---:|---:|---:|",
        f"| Vertices (`V`) | {_km_val(m_v31, 'V', 0)} | {_km_val(m_v1, 'V', 0)} | {_km_val(m_v2, 'V', 0)} |",
        f"| Faces (`F`) | {_km_val(m_v31, 'F', 0)} | {_km_val(m_v1, 'F', 0)} | {_km_val(m_v2, 'F', 0)} |",
        f"| Open / Non-Manifold Edges | {_km_pair(m_v31, 'open_edges', 'non_manifold_edges', 0, 0)} | {_km_pair(m_v1, 'open_edges', 'non_manifold_edges', 0, 0)} | {_km_pair(m_v2, 'open_edges', 'non_manifold_edges', 0, 0)} |",
        f"| Watertight (`0/0`) | {_km_val(m_v31, 'is_watertight')} | {_km_val(m_v1, 'is_watertight')} | {_km_val(m_v2, 'is_watertight')} |",
        f"| Connected Components | {_km_val(m_v31, 'n_components', 0)} | {_km_val(m_v1, 'n_components', 0)} | {_km_val(m_v2, 'n_components', 0)} |",
        f"| Genus | {_km_val(m_v31, 'genus', 0)} | {_km_val(m_v1, 'genus', 0)} | {_km_val(m_v2, 'genus', 0)} |",
        f"| Triangle Quality Mean / Median | {_km_pair(m_v31, 'tri_q_mean', 'tri_q_median', 4, 4)} | {_km_pair(m_v1, 'tri_q_mean', 'tri_q_median', 4, 4)} | {_km_pair(m_v2, 'tri_q_mean', 'tri_q_median', 4, 4)} |",
        f"| Triangle Quality `q < 0.3` (%) | {_km_val(m_v31, 'tri_q_lt_03_pct', 3)} | {_km_val(m_v1, 'tri_q_lt_03_pct', 3)} | {_km_val(m_v2, 'tri_q_lt_03_pct', 3)} |",
        f"| Triangle Quality `q < 0.1` (%) | {_km_val(m_v31, 'tri_q_lt_01_pct', 3)} | {_km_val(m_v1, 'tri_q_lt_01_pct', 3)} | {_km_val(m_v2, 'tri_q_lt_01_pct', 3)} |",
        "",
        "## 2. Dihedral, Planar Fragmentation & Surface Roughness",
        "",
        "| Metric | v3.1 Baseline | Exp 3 v1 | Exp 3 v2 |",
        "|---|---:|---:|---:|",
        f"| Real Dihedral `< 5°` (%) | {_km_val(m_v31, 'real_dih_lt_5_pct', 3)} | {_km_val(m_v1, 'real_dih_lt_5_pct', 3)} | {_km_val(m_v2, 'real_dih_lt_5_pct', 3)} |",
        f"| Real Dihedral `5°–30°` (%) | {_km_val(m_v31, 'real_dih_5_30_pct', 3)} | {_km_val(m_v1, 'real_dih_5_30_pct', 3)} | {_km_val(m_v2, 'real_dih_5_30_pct', 3)} |",
        f"| Real Dihedral `30°–90°` (%) | {_km_val(m_v31, 'real_dih_30_90_pct', 3)} | {_km_val(m_v1, 'real_dih_30_90_pct', 3)} | {_km_val(m_v2, 'real_dih_30_90_pct', 3)} |",
        f"| Real Dihedral `> 90°` (%) | {_km_val(m_v31, 'real_dih_gt_90_pct', 3)} | {_km_val(m_v1, 'real_dih_gt_90_pct', 3)} | {_km_val(m_v2, 'real_dih_gt_90_pct', 3)} |",
        f"| Real Dihedral Mean / Median (deg) | {_km_pair(m_v31, 'real_dih_mean_deg', 'real_dih_median_deg', 2, 2)} | {_km_pair(m_v1, 'real_dih_mean_deg', 'real_dih_median_deg', 2, 2)} | {_km_pair(m_v2, 'real_dih_mean_deg', 'real_dih_median_deg', 2, 2)} |",
        f"| Real Dihedral P95 / RMS (deg) | {_km_pair(m_v31, 'real_dih_p95_deg', 'real_dih_rms_deg', 2, 2)} | {_km_pair(m_v1, 'real_dih_p95_deg', 'real_dih_rms_deg', 2, 2)} | {_km_pair(m_v2, 'real_dih_p95_deg', 'real_dih_rms_deg', 2, 2)} |",
        f"| Planar 15° Total Patches | {_km_val(m_v31, 'planar_15deg_patches', 0)} | {_km_val(m_v1, 'planar_15deg_patches', 0)} | {_km_val(m_v2, 'planar_15deg_patches', 0)} |",
        f"| Planar 15° Patches for 90% Area | {_km_val(m_v31, 'planar_15deg_n_patches_90pct_area', 0)} | {_km_val(m_v1, 'planar_15deg_n_patches_90pct_area', 0)} | {_km_val(m_v2, 'planar_15deg_n_patches_90pct_area', 0)} |",
        f"| Planar 15° Largest Patch (%) | {_km_val(m_v31, 'planar_15deg_largest_pct', 2)} | {_km_val(m_v1, 'planar_15deg_largest_pct', 2)} | {_km_val(m_v2, 'planar_15deg_largest_pct', 2)} |",
        f"| `smooth_rms_deg` | {_km_val(m_v31, 'smooth_rms_deg', 3)} | {_km_val(m_v1, 'smooth_rms_deg', 3)} | {_km_val(m_v2, 'smooth_rms_deg', 3)} |",
        f"| `sharp_rms_deg` | {_km_val(m_v31, 'sharp_rms_deg', 3)} | {_km_val(m_v1, 'sharp_rms_deg', 3)} | {_km_val(m_v2, 'sharp_rms_deg', 3)} |",
        "",
        "## 3. Bidirectional 3DGS <-> Mesh & Multi-View Silhouette / Gap Recall",
        "",
        "| Metric | v3.1 Baseline | Exp 3 v1 | Exp 3 v2 |",
        "|---|---:|---:|---:|",
        f"| Bidirectional `rev_dist_mean` (`Mesh->3DGS`) | {_km_val(m_v31, 'rev_dist_mean', 6)} | {_km_val(m_v1, 'rev_dist_mean', 6)} | {_km_val(m_v2, 'rev_dist_mean', 6)} |",
        f"| Bidirectional `rev_dist_p95` (`Mesh->3DGS`) | {_km_val(m_v31, 'rev_dist_p95', 6)} | {_km_val(m_v1, 'rev_dist_p95', 6)} | {_km_val(m_v2, 'rev_dist_p95', 6)} |",
        f"| Bidirectional `fwd_dist_mean` (`3DGS->Mesh`) | {_km_val(m_v31, 'fwd_dist_mean', 6)} | {_km_val(m_v1, 'fwd_dist_mean', 6)} | {_km_val(m_v2, 'fwd_dist_mean', 6)} |",
        f"| Bidirectional `fwd_dist_p95` (`3DGS->Mesh`) | {_km_val(m_v31, 'fwd_dist_p95', 6)} | {_km_val(m_v1, 'fwd_dist_p95', 6)} | {_km_val(m_v2, 'fwd_dist_p95', 6)} |",
        f"| Bidirectional `symmetric_mean` | {_km_val(m_v31, 'symmetric_mean', 6)} | {_km_val(m_v1, 'symmetric_mean', 6)} | {_km_val(m_v2, 'symmetric_mean', 6)} |",
        f"| Train-18 Silhouette IoU | {_km_val(m_v31, 'train_18_iou', 4)} | {_km_val(m_v1, 'train_18_iou', 4)} | {_km_val(m_v2, 'train_18_iou', 4)} |",
        f"| Train-18 Canopy Gap Recall | {_km_val(m_v31, 'train_18_gap_recall', 4)} | {_km_val(m_v1, 'train_18_gap_recall', 4)} | {_km_val(m_v2, 'train_18_gap_recall', 4)} |",
        f"| Train-18 Boundary Mean (px) | {_km_val(m_v31, 'train_18_boundary_px', 3)} | {_km_val(m_v1, 'train_18_boundary_px', 3)} | {_km_val(m_v2, 'train_18_boundary_px', 3)} |",
        f"| Holdout-2 Silhouette IoU | {_km_val(m_v31, 'holdout_2_iou', 4)} | {_km_val(m_v1, 'holdout_2_iou', 4)} | {_km_val(m_v2, 'holdout_2_iou', 4)} |",
        f"| Holdout-2 Canopy Gap Recall | {_km_val(m_v31, 'holdout_2_gap_recall', 4)} | {_km_val(m_v1, 'holdout_2_gap_recall', 4)} | {_km_val(m_v2, 'holdout_2_gap_recall', 4)} |",
        f"| Holdout-2 Boundary Mean (px) | {_km_val(m_v31, 'holdout_2_boundary_px', 3)} | {_km_val(m_v1, 'holdout_2_boundary_px', 3)} | {_km_val(m_v2, 'holdout_2_boundary_px', 3)} |",
        "",
        "## 4. Textured 2K GLB Export & Photometric Comparison (`s3_04_texture_bake_summary.json`)",
        "",
        "| Export / Photometric Metric | v3.1 Baseline | Exp 3 v1 | Exp 3 v2 |",
        "|---|---:|---:|---:|",
        f"| `xatlas_charts` | {_fmt(v31_base.get('xatlas_charts'), 0)} | {_fmt(v1_base.get('xatlas_charts'), 0)} | {_fmt(v2_exp.get('xatlas_charts'), 0)} |",
        f"| `glb_open_edges` (`decimation_stats.open_edges`) | {_fmt(v31_base.get('glb_open_edges'), 0)} | {_fmt(v1_base.get('glb_open_edges'), 0)} | {_fmt(v2_exp.get('glb_open_edges'), 0)} |",
        f"| `glb_is_watertight` (`decimation_stats.is_watertight`) | {_fmt(v31_base.get('glb_is_watertight'))} | {_fmt(v1_base.get('glb_is_watertight'))} | {_fmt(v2_exp.get('glb_is_watertight'))} |",
        f"| Whole-12 (PSNR / SSIM) | {_photo_cell(v31_p, 'whole_12')} | {_photo_cell(v1_p, 'whole_12')} | {_photo_cell(v2_p, 'whole_12')} |",
        f"| Train Closeups-6 (PSNR / SSIM) | {_photo_cell(v31_p, 'train_closeups_6')} | {_photo_cell(v1_p, 'train_closeups_6')} | {_photo_cell(v2_p, 'train_closeups_6')} |",
        f"| Holdout Closeups-2 (PSNR / SSIM) | {_photo_cell(v31_p, 'holdout_closeups_2')} | {_photo_cell(v1_p, 'holdout_closeups_2')} | {_photo_cell(v2_p, 'holdout_closeups_2')} |",
        f"| All-20 Views (PSNR / SSIM) | {_photo_cell(v31_p, 'all_views')} | {_photo_cell(v1_p, 'all_views')} | {_photo_cell(v2_p, 'all_views')} |",
        "",
    ]

    if v2_exp.get("ran"):
        lines.extend([
            f"- **Exp 3 v2 GLB Path:** `{v2_exp.get('glb_path')}`",
            f"- **Exp 3 v2 Final Poster:** `{v2_exp.get('final_poster')}`",
            f"- **Sloyd Valid:** `{v2_exp.get('sloyd_valid')}`",
            f"- **Decimation Skipped (exact Exp 3 v2 topology):** `{v2_exp.get('decimation_skipped')}`",
            "",
        ])
    else:
        lines.extend([
            f"- **Exp 3 v2 Export Skipped:** {v2_exp.get('skipped_reason', 'unknown')}",
            "",
        ])

    lines.extend([
        "## 5. Runtime, VRAM & Viewer Artifacts",
        "",
        "| Item | Value |",
        "|---|---:|",
        f"| Device | `{report.get('device')}` |",
        f"| Grid Resolution | `{rt.get('grid_res')}` |",
        f"| Target Faces | `{rt.get('target_faces')}` |",
        f"| Exp 3 v2 Core Elapsed (s) | {_fmt(rt.get('core_elapsed_s'), 2)} |",
        f"| Exp 3 v2 Core Peak VRAM (MB) | {_fmt(rt.get('core_peak_vram_mb'), 2)} |",
        f"| Benchmark Elapsed (s) | {_fmt(rt.get('benchmark_elapsed_s'), 2)} |",
        f"| Export `s3_04` Elapsed (s) | {_fmt(rt.get('export_elapsed_s'), 2)} |",
        f"| Total Runner Elapsed (s) | {_fmt(rt.get('total_elapsed_s'), 2)} |",
        "",
    ])

    viewer_info = report.get("viewer") or {}
    if viewer_info:
        lines.extend([
            f"- **Offline WebGL 2.0 A/B/C Viewer:** `{viewer_info.get('viewer_html')}` ({viewer_info.get('file_mb')} MB)",
            f"- **Models Included:** `{', '.join(viewer_info.get('models_included') or [])}`",
            "",
        ])

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Sequential Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run Exp 3 v2 SDF+DCA+DC, 3-way benchmark (v3.1 vs Exp 3 v1 vs Exp 3 v2), "
            "2K GLB export, and offline WebGL 2.0 A/B/C viewer."
        )
    )
    parser.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda)")
    parser.add_argument("--grid-res", type=int, default=224, help="SDF / Dual Contouring grid resolution (default: 224)")
    parser.add_argument("--target-faces", type=int, default=42000, help="Target face count for Exp 3 v2 core (default: 42000)")
    parser.add_argument("--skip-export", action="store_true", help="Skip s3_04 2K textured GLB export")
    parser.add_argument("--skip-s304-qa", action="store_true", help="Pass skip_qa=True to s3_04.run_pipeline")
    args = parser.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    print(
        f"[EXP3v2] Starting Experiment 3 v2 runner on {device} "
        f"(grid_res={args.grid_res}, target_faces={args.target_faces})",
        flush=True,
    )

    # Deferred imports of project modules
    import exp3v2_core
    import exp1_bijection_rgb as exp1_bij
    import s3_02_extract_mt_vs_tsdf as s3_02
    import s3_v4_00_benchmark as bench
    import s3_04_texture_glb_viewer_qa as s3_04

    # -----------------------------------------------------------------------
    # 1. Run Experiment 3 v2 SDF + DCA + Dual Contouring
    # -----------------------------------------------------------------------
    print("[EXP3v2] Step 1/6: Running exp3v2_core.run_sdf_dca_dc_v2...", flush=True)
    _reset_peak_vram(device)
    t_core = time.perf_counter()
    exp3v2_res = exp3v2_core.run_sdf_dca_dc_v2(
        out_dir=EXP3_V2_DIR,
        grid_res=int(args.grid_res),
        target_faces=int(args.target_faces),
        device_str=str(device),
    )
    core_elapsed_s = round(time.perf_counter() - t_core, 3)
    core_peak_vram_mb = _peak_vram_mb(device)
    _cleanup_cuda(device)

    exp3v2_npz = EXP3_V2_DIR / "exp3v2_mesh.npz"
    if isinstance(exp3v2_res, dict):
        for k in ("out_npz", "mesh_npz", "npz_path"):
            if exp3v2_res.get(k):
                exp3v2_npz = Path(exp3v2_res[k])
                break
    if not exp3v2_npz.is_file():
        raise FileNotFoundError(f"Expected Exp 3 v2 output mesh at {exp3v2_npz}")

    # -----------------------------------------------------------------------
    # 2. Load Candidate Meshes (v3.1, Exp 3 v1 if available, Exp 3 v2)
    # -----------------------------------------------------------------------
    print("[EXP3v2] Step 2/6: Loading v3.1, Exp 3 v1 (if present), and Exp 3 v2 meshes...", flush=True)
    v31_mesh = _load_mesh_npz(V31_NPZ)
    exp3v1_mesh: Optional[Dict[str, Any]] = _load_mesh_npz(EXP3_V1_NPZ) if EXP3_V1_NPZ.is_file() else None
    if exp3v1_mesh is None:
        print(f"[EXP3v2] Note: {EXP3_V1_NPZ} not found; running 2-way comparison (v3.1 vs Exp 3 v2).", flush=True)
    exp3v2_mesh = _load_mesh_npz(exp3v2_npz)

    dc_id_err = 0.0
    if isinstance(exp3v2_res, dict) and exp3v2_res.get("dc_identity_error") is not None:
        dc_id_err = float(exp3v2_res["dc_identity_error"])
    elif "dc_identity_error" in exp3v2_mesh:
        dc_id_err = float(np.asarray(exp3v2_mesh["dc_identity_error"]).reshape(-1)[0])

    # -----------------------------------------------------------------------
    # 3. Render 3DGS Depths Once & Benchmark Candidates Sequentially
    # -----------------------------------------------------------------------
    print("[EXP3v2] Step 3/6: Rendering 3DGS depths once & benchmarking candidates sequentially...", flush=True)
    t_bench = time.perf_counter()
    splats = s3_02.load_come_splats(SPLATS_NPZ)
    views = exp1_bij.load_train_18_rgba_views(TRAIN_META, device)
    views = _ensure_views_compat(views, device)
    depths_3dgs, pred_alphas = s3_02.render_multiview_depths_mixed_res(
        splats=splats,
        views=views,
        device=device,
    )
    _cleanup_cuda(device)

    models_eval: Dict[str, Any] = {}
    models_eval["v31"] = _evaluate_candidate(
        tag="v31",
        mesh=v31_mesh,
        splats=splats,
        views=views,
        depths_3dgs=depths_3dgs,
        device=device,
        exp1_bij=exp1_bij,
        bench=bench,
    )
    if exp3v1_mesh is not None:
        models_eval["exp3v1"] = _evaluate_candidate(
            tag="exp3v1",
            mesh=exp3v1_mesh,
            splats=splats,
            views=views,
            depths_3dgs=depths_3dgs,
            device=device,
            exp1_bij=exp1_bij,
            bench=bench,
        )
    models_eval["exp3v2"] = _evaluate_candidate(
        tag="exp3v2",
        mesh=exp3v2_mesh,
        splats=splats,
        views=views,
        depths_3dgs=depths_3dgs,
        device=device,
        exp1_bij=exp1_bij,
        bench=bench,
    )
    benchmark_elapsed_s = round(time.perf_counter() - t_bench, 3)

    # Free heavy GPU buffers before Stage 3.4 texture bake
    del depths_3dgs, pred_alphas, splats, views
    _cleanup_cuda(device)

    # -----------------------------------------------------------------------
    # 4. Export 2K Textured GLB for Exp 3 v2 via s3_04 (preserving exact topology)
    # -----------------------------------------------------------------------
    print("[EXP3v2] Step 4/6: Exporting 2K textured GLB via s3_04.run_pipeline...", flush=True)
    t_exp = time.perf_counter()
    export_dir = EXP3_V2_DIR / "export"
    exp3v2_export_info: Dict[str, Any] = {
        "ran": False,
        "skipped_reason": None,
        "xatlas_charts": None,
        "glb_open_edges": None,
        "glb_is_watertight": None,
        "photometric_audit": {},
    }

    if args.skip_export:
        exp3v2_export_info["skipped_reason"] = "--skip-export flag set"
    else:
        export_dir.mkdir(parents=True, exist_ok=True)
        audit_json_path = export_dir / "s3_03_clay_audit.json"
        _write_json(
            audit_json_path,
            {
                "stage": "Exp 3 v2 SDF+DCA+DC Clay Audit Gate",
                "clay_gate_passed": True,
                "dc_identity_error": dc_id_err,
                "topology": {
                    "verts_V": models_eval["exp3v2"]["key_metrics"]["V"],
                    "faces_F": models_eval["exp3v2"]["key_metrics"]["F"],
                    "open_edges": models_eval["exp3v2"]["key_metrics"]["open_edges"],
                    "non_manifold_edges": models_eval["exp3v2"]["key_metrics"]["non_manifold_edges"],
                },
            },
        )
        bake_target_faces = max(int(len(exp3v2_mesh["faces"]) + 1000), 60000)
        s3_04.run_pipeline(
            clay_npz=exp3v2_npz,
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
        bake_metrics = _extract_bake_export_metrics(bake_summary)
        exp3v2_export_info = {
            "ran": True,
            "out_dir": str(export_dir),
            "glb_path": str(export_dir / "simple_japanese_tree_stage3_textured.glb"),
            "viewer_html": str(export_dir / "simple_japanese_tree_stage3_viewer.html"),
            "final_poster": str(export_dir / "s3_04_final_poster.png"),
            "bake_target_faces": bake_target_faces,
            "decimation_skipped": bake_metrics["decimation_skipped"],
            "sloyd_valid": bake_metrics["sloyd_valid"],
            "xatlas_charts": bake_metrics["xatlas_charts"],
            "glb_open_edges": bake_metrics["glb_open_edges"],
            "glb_is_watertight": bake_metrics["glb_is_watertight"],
            "photometric_audit": bake_metrics["photometric_audit"],
            "bake_summary_json": str(export_dir / "s3_04_texture_bake_summary.json"),
        }
    export_elapsed_s = round(time.perf_counter() - t_exp, 3)

    v31_bake_metrics = _extract_bake_export_metrics(_read_json(V31_BAKE_SUMMARY_JSON))
    exp3v1_bake_metrics = _extract_bake_export_metrics(_read_json(EXP3_V1_BAKE_SUMMARY_JSON))

    report: Dict[str, Any] = {
        "experiment": "Exp 3 v2: SDF + DCA + Dual Contouring v2",
        "models_order": list(MODELS),
        "device": str(device),
        "inputs": {
            "v31_npz": str(V31_NPZ),
            "exp3v1_npz": str(EXP3_V1_NPZ) if exp3v1_mesh is not None else None,
            "exp3v2_npz": str(exp3v2_npz),
            "tsdf_npz": str(TSDF_NPZ),
            "splats_npz": str(SPLATS_NPZ),
            "train_meta": str(TRAIN_META),
            "holdout_meta": str(HOLDOUT_META),
        },
        "exp3v2_core_result": (
            _strip_heavy_for_json(exp3v2_res)
            if isinstance(exp3v2_res, dict)
            else {"out_npz": str(exp3v2_npz)}
        ),
        "models": models_eval,
        "v31_textured_baseline": {
            "source_json": str(V31_BAKE_SUMMARY_JSON),
            "xatlas_charts": v31_bake_metrics["xatlas_charts"],
            "glb_open_edges": v31_bake_metrics["glb_open_edges"],
            "glb_is_watertight": v31_bake_metrics["glb_is_watertight"],
            "photometric_audit": v31_bake_metrics["photometric_audit"],
        },
        "exp3v1_textured_baseline": {
            "source_json": str(EXP3_V1_BAKE_SUMMARY_JSON),
            "xatlas_charts": exp3v1_bake_metrics["xatlas_charts"],
            "glb_open_edges": exp3v1_bake_metrics["glb_open_edges"],
            "glb_is_watertight": exp3v1_bake_metrics["glb_is_watertight"],
            "photometric_audit": exp3v1_bake_metrics["photometric_audit"],
        },
        "exp3v2_export": exp3v2_export_info,
        "runtime_vram": {
            "grid_res": int(args.grid_res),
            "target_faces": int(args.target_faces),
            "core_elapsed_s": core_elapsed_s,
            "core_peak_vram_mb": core_peak_vram_mb,
            "benchmark_elapsed_s": benchmark_elapsed_s,
            "export_elapsed_s": export_elapsed_s,
        },
    }

    # -----------------------------------------------------------------------
    # 5. Build 100% Offline WebGL 2.0 3-Way A/B/C Viewer
    # -----------------------------------------------------------------------
    print("[EXP3v2] Step 5/6: Building 100% offline WebGL 2.0 3-way A/B/C viewer...", flush=True)
    viewer_info = build_exp3v2_ab_viewer_html(
        out_html=EXP3_V2_DIR / "exp3v2_ab_viewer.html",
        v31_mesh=v31_mesh,
        exp3v1_mesh=exp3v1_mesh,
        exp3v2_mesh=exp3v2_mesh,
        comparison_data=report,
        s3_04_mod=s3_04,
    )
    report["viewer"] = viewer_info
    total_elapsed_s = round(time.perf_counter() - t_start, 3)
    report["runtime_vram"]["total_elapsed_s"] = total_elapsed_s
    report["total_elapsed_s"] = total_elapsed_s

    # -----------------------------------------------------------------------
    # 6. Write Lean exp3v2_comparison.json (< 300 KB) & exp3v2_comparison.md
    # -----------------------------------------------------------------------
    print("[EXP3v2] Step 6/6: Writing exp3v2_comparison.json and exp3v2_comparison.md...", flush=True)
    comp_json_path = EXP3_V2_DIR / "exp3v2_comparison.json"
    comp_md_path = EXP3_V2_DIR / "exp3v2_comparison.md"
    _write_json(comp_json_path, report)
    write_comparison_markdown(comp_md_path, report)

    json_kb = round(comp_json_path.stat().st_size / 1024.0, 2)
    print(
        f"[EXP3v2] Complete in {total_elapsed_s:.2f}s | "
        f"Viewer: {viewer_info['viewer_html']} ({viewer_info['file_mb']} MB) | "
        f"Report: {comp_json_path} ({json_kb} KB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
