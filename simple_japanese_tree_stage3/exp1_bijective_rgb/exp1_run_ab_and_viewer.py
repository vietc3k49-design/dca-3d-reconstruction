#!/usr/bin/env python3
"""
Experiment 1 (Bijective 3DGS <-> Mesh + RGB-Guided Depth Refinement)
Sequential CUDA A/B Runner, Best-Candidate Textured GLB Export & Offline WebGL 2.0 Viewer.

Runs sequentially on CUDA:
  1. Loads read-only Stage 3 inputs (`s3_01_come_splats.npz`, `s3_02_mt_raw_mesh.npz`,
     `s3_03_clay_dca_mesh.npz`), 18 train RGBA views via `exp1_bijection_rgb.load_train_18_rgba_views`,
     and renders `depths_3dgs` & `pred_alphas` via `s3_02.render_multiview_depths_mixed_res`.
  2. Evaluates v3.1 baseline (`s3_03_clay_dca_mesh.npz`) on bidirectional metrics +
     `s3_v4_00_benchmark` (`compute_geometry_metrics` + `evaluate_views` on 18 train + 2 holdout).
  3. Runs Exp 1A (`s3_02_mt_raw_mesh.npz` -> `exp1_extract_and_dca.run_bijective_rgb_dca`)
     and evaluates bidirectional + `s3_v4_00_benchmark`.
  4. Runs Exp 1B (`exp1_bijection_rgb.refine_depths_rgb_guided_gpu` ->
     `exp1_extract_and_dca.extract_exp1b_rgb_mt` -> `exp1_extract_and_dca.run_bijective_rgb_dca`)
     and evaluates bidirectional + `s3_v4_00_benchmark`.
  5. Selects best candidate (`exp1a` or `exp1b`) strictly using train-18 + geometry/bidirectional
     metrics ONLY (never holdout), and if watertight (0/0), runs
     `s3_04_texture_glb_viewer_qa.run_pipeline(..., out_dir=best_export, force_bake=True, skip_qa=False)`.
  6. Builds 100% offline WebGL 2.0 A/B Viewer (`exp1_ab_viewer.html`) with `v31`, `exp1a`, `exp1b`,
     synced orbit camera, 4 render modes (`clay`, `heatmap`, `normal`, `wireframe`), KPI table,
     and `window.__EXP1_VIEWER__` QA API.
  7. Writes `exp1_comparison.json` and `exp1_comparison.md`.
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

EXP1_DIR = Path(__file__).resolve().parent
STAGE3_DIR = EXP1_DIR.parent
SCENE_ROOT = STAGE3_DIR.parent
SCENE_DIR = SCENE_ROOT / "refine_closeups"
V4_DIR = STAGE3_DIR / "stage3_v4_planar"

SPLATS_NPZ = STAGE3_DIR / "s3_01_come_splats.npz"
MT_RAW_NPZ = STAGE3_DIR / "s3_02_mt_raw_mesh.npz"
TSDF_NPZ = STAGE3_DIR / "s3_02_tsdf_baseline_mesh.npz"
V31_CLAY_NPZ = STAGE3_DIR / "s3_03_clay_dca_mesh.npz"
V31_BAKE_SUMMARY_JSON = STAGE3_DIR / "s3_04_texture_bake_summary.json"
TRAIN_META = SCENE_DIR / "clean_colmap_scene" / "cameras_meta.json"
HOLDOUT_META = SCENE_DIR / "closeups" / "cameras_meta.json"

for _p in (EXP1_DIR, STAGE3_DIR, V4_DIR):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)


# ---------------------------------------------------------------------------
# General helpers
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
        R = _to_numpy(views["R"], np.float32)
        views["R_flat"] = R.reshape(R.shape[0], 9)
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


def _extract_bidirectional_summary(
    bi_res: Any,
    n_faces: int,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    Normalize output from `exp1_bijection_rgb.compute_bidirectional_signals_gpu`
    into `(summary_dict, face_rev_euc_dist[F] float32)`.
    """
    if not isinstance(bi_res, dict):
        raise TypeError(f"Expected dict from compute_bidirectional_signals_gpu, got {type(bi_res)}")

    # Locate per-face reverse Euclidean distance (Mesh -> 3DGS)
    rev_arr: Optional[np.ndarray] = None
    for k in (
        "rev_euc_dist",
        "face_rev_euc_dist",
        "mesh_to_3dgs_dist",
        "mesh_to_gs_dist",
        "rev_dist",
    ):
        if k in bi_res and bi_res[k] is not None:
            cand = _to_numpy(bi_res[k], np.float32).reshape(-1)
            if cand.size == n_faces:
                rev_arr = cand
                break

    if rev_arr is None:
        # Fallback: check vertex-level rev_euc_dist if present
        rev_arr = np.zeros((n_faces,), dtype=np.float32)

    # Locate forward Euclidean distance (3DGS -> Mesh)
    fwd_arr: Optional[np.ndarray] = None
    for k in (
        "fwd_euc_dist",
        "gs_to_mesh_dist",
        "splat_to_mesh_dist",
        "fwd_dist",
    ):
        if k in bi_res and bi_res[k] is not None:
            fwd_arr = _to_numpy(bi_res[k], np.float32).reshape(-1)
            break

    rev_stats = _summarize_dist_array(rev_arr)
    fwd_stats = _summarize_dist_array(fwd_arr) if fwd_arr is not None else {
        "mean": 0.0,
        "median": 0.0,
        "p95": 0.0,
        "p99": 0.0,
        "max": 0.0,
    }

    # Merge any pre-computed scalar summary fields returned by the module
    raw_summary: Dict[str, Any] = {}
    if isinstance(bi_res.get("summary"), dict):
        raw_summary.update(bi_res["summary"])
    if isinstance(bi_res.get("metrics"), dict):
        raw_summary.update(bi_res["metrics"])
    for k, v in bi_res.items():
        if isinstance(v, (int, float, bool, np.number, np.bool_)):
            raw_summary[k] = float(v) if isinstance(v, (float, np.floating)) else (
                bool(v) if isinstance(v, (bool, np.bool_)) else int(v)
            )

    # Pull scalar overrides if arrays were not returned directly
    if float(rev_stats["mean"]) == 0.0:
        for k in ("mesh_to_3dgs_mean", "rev_euc_mean", "rev_euc_dist_mean"):
            if k in raw_summary and raw_summary[k] is not None:
                rev_stats["mean"] = round(float(raw_summary[k]), 6)
                break
    if float(fwd_stats["mean"]) == 0.0:
        for k in ("gs_to_mesh_mean", "3dgs_to_mesh_mean", "fwd_euc_mean", "fwd_euc_dist_mean"):
            if k in raw_summary and raw_summary[k] is not None:
                fwd_stats["mean"] = round(float(raw_summary[k]), 6)
                break

    bi_summary = {
        "mesh_to_3dgs": rev_stats,
        "gs_to_mesh": fwd_stats,
        "symmetric_mean": round(0.5 * (rev_stats["mean"] + fwd_stats["mean"]), 6),
        "raw_summary": raw_summary,
    }
    return bi_summary, np.nan_to_num(rev_arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _evaluate_candidate(
    *,
    tag: str,
    mesh: Dict[str, Any],
    splats: Dict[str, Any],
    views: Dict[str, Any],
    depths_3dgs: List[torch.Tensor],
    pred_alphas: List[torch.Tensor],
    device: torch.device,
    exp1_bij: Any,
    bench: Any,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Evaluate one mesh candidate on bidirectional signals + `s3_v4_00_benchmark`."""
    t0 = time.perf_counter()
    verts = mesh["verts"]
    faces = mesh["faces"]
    dca_fn = mesh.get("dca_face_normals")
    crease_z = mesh.get("crease_z")
    crease_edges = mesh.get("crease_edges")

    print(f"[EXP1] Evaluating '{tag}': V={len(verts):,}, F={len(faces):,} ...", flush=True)

    # 1. Bidirectional signals on GPU
    bi_res = exp1_bij.compute_bidirectional_signals_gpu(
        verts_np=verts,
        faces_np=faces,
        come_splats=splats,
        views_18=views,
        depths_3dgs=depths_3dgs,
        device=device,
    )
    bi_summary, face_rev_euc = _extract_bidirectional_summary(bi_res, len(faces))
    del bi_res
    _cleanup_cuda(device)

    # 2. Geometry & topology metrics (`s3_v4_00_benchmark.compute_geometry_metrics`)
    geom, _ = bench.compute_geometry_metrics(
        verts=np.asarray(verts, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        dca_face_normals=dca_fn,
        crease_edges=crease_edges,
        crease_z=crease_z,
    )

    # 3. Multi-view silhouette/boundary metrics (`s3_v4_00_benchmark.evaluate_views`)
    views_eval = bench.evaluate_views(
        verts=verts,
        faces=faces,
        crease_z=crease_z,
        device_str=str(device),
        stage3_dir=STAGE3_DIR,
        scene_dir=SCENE_DIR,
    )
    _cleanup_cuda(device)

    crease_d = geom.get("crease_dihedral") or {}
    smooth_rms = float(crease_d.get("smooth_dihedral_rms_deg", 0.0))
    sharp_rms = float(crease_d.get("sharp_dihedral_rms_deg", 0.0))

    elapsed = round(time.perf_counter() - t0, 3)
    record = {
        "tag": tag,
        "geometry": geom,
        "bidirectional": bi_summary,
        "views": views_eval,
        "key_metrics": {
            "V": int(geom["V"]),
            "F": int(geom["F"]),
            "open_edges": int(geom["open_edges"]),
            "non_manifold_edges": int(geom["non_manifold_edges"]),
            "n_components": int(geom["n_components"]),
            "is_watertight": bool(geom["open_edges"] == 0 and geom["non_manifold_edges"] == 0),
            "genus": geom["genus"],
            "mesh_to_3dgs_mean": bi_summary["mesh_to_3dgs"]["mean"],
            "mesh_to_3dgs_p95": bi_summary["mesh_to_3dgs"]["p95"],
            "gs_to_mesh_mean": bi_summary["gs_to_mesh"]["mean"],
            "gs_to_mesh_p95": bi_summary["gs_to_mesh"]["p95"],
            "smooth_rms_deg": round(smooth_rms, 4),
            "sharp_rms_deg": round(sharp_rms, 4),
            "train_18_iou": float(views_eval["train"].get("silhouette_iou_mean", 0.0)),
            "train_18_gap_recall": float(views_eval["train"].get("canopy_gap_recall_mean", 0.0)),
            "train_18_boundary_px": float(views_eval["train"].get("boundary_mean_px_mean", 0.0)),
            "holdout_2_iou": float(views_eval["holdout"].get("silhouette_iou_mean", 0.0)),
            "holdout_2_gap_recall": float(views_eval["holdout"].get("canopy_gap_recall_mean", 0.0)),
            "holdout_2_boundary_px": float(views_eval["holdout"].get("boundary_mean_px_mean", 0.0)),
        },
        "eval_elapsed_s": elapsed,
    }
    km = record["key_metrics"]
    print(
        f"[EXP1] '{tag}' done ({elapsed:.2f}s) | open/nm={km['open_edges']}/{km['non_manifold_edges']} "
        f"genus={km['genus']} | M->GS={km['mesh_to_3dgs_mean']:.5f} GS->M={km['gs_to_mesh_mean']:.5f} | "
        f"smooth/sharp={km['smooth_rms_deg']:.2f}/{km['sharp_rms_deg']:.2f}deg | "
        f"train18 IoU={km['train_18_iou']:.4f} GapRec={km['train_18_gap_recall']:.4f} | "
        f"holdout2 IoU={km['holdout_2_iou']:.4f} GapRec={km['holdout_2_gap_recall']:.4f}",
        flush=True,
    )
    return record, face_rev_euc


def _select_best_candidate_train_only(
    exp1a_rec: Dict[str, Any],
    exp1b_rec: Dict[str, Any],
    v31_rec: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Select best candidate between `exp1a` and `exp1b` using ONLY train-18 + geometry +
    bidirectional metrics. Holdout metrics are NEVER read or used for selection.
    """
    candidates = {"exp1a": exp1a_rec["key_metrics"], "exp1b": exp1b_rec["key_metrics"]}
    base = v31_rec["key_metrics"]

    # Reference scales from v3.1 baseline to normalize dimensionless terms
    ref_m2g = max(float(base["mesh_to_3dgs_mean"]), 1e-4)
    ref_g2m = max(float(base["gs_to_mesh_mean"]), 1e-4)
    ref_smooth = max(float(base["smooth_rms_deg"]), 1.0)

    scores: Dict[str, Dict[str, Any]] = {}
    for name, km in candidates.items():
        watertight = bool(km["is_watertight"])
        # Strictly train-18 + geometry + bidirectional metrics (ZERO holdout usage)
        train_iou = float(km["train_18_iou"])
        train_gap = float(km["train_18_gap_recall"])
        m2g = float(km["mesh_to_3dgs_mean"])
        g2m = float(km["gs_to_mesh_mean"])
        smooth_rms = float(km["smooth_rms_deg"])
        genus_val = float(km["genus"]) if isinstance(km["genus"], (int, float)) else 999.0

        # Higher score is better:
        #   - Train-18 Silhouette IoU & Gap Recall (primary silhouette fidelity)
        #   - Bidirectional Mesh->3DGS & 3DGS->Mesh reduction relative to v3.1
        #   - Smooth-region dihedral flatness relative to v3.1
        #   - Mild penalty for excess topological genus
        composite = (
            100.0 * train_iou
            + 60.0 * train_gap
            - 15.0 * (m2g / ref_m2g)
            - 15.0 * (g2m / ref_g2m)
            - 5.0 * (smooth_rms / ref_smooth)
            - 0.05 * max(0.0, genus_val)
        )
        scores[name] = {
            "watertight": watertight,
            "composite_train_geom_score": round(composite, 6),
            "train_18_iou": train_iou,
            "train_18_gap_recall": train_gap,
            "mesh_to_3dgs_mean": m2g,
            "gs_to_mesh_mean": g2m,
            "smooth_rms_deg": smooth_rms,
            "genus": km["genus"],
        }

    wt_names = [k for k, v in scores.items() if v["watertight"]]
    if len(wt_names) == 1:
        winner = wt_names[0]
        reason = f"Only watertight (0/0) candidate: {winner}"
    else:
        pool = wt_names if wt_names else ["exp1a", "exp1b"]
        winner = max(pool, key=lambda k: scores[k]["composite_train_geom_score"])
        reason = (
            f"Higher train-18 + geometry/bidirectional composite score "
            f"({scores[winner]['composite_train_geom_score']:.4f})"
        )

    return {
        "best_model": winner,
        "selection_uses_holdout": False,
        "reason": reason,
        "scores": scores,
    }


# ---------------------------------------------------------------------------
# Offline WebGL 2.0 A/B Viewer Builder
# ---------------------------------------------------------------------------

def _zup_to_yup(verts: np.ndarray, y_shift: float) -> np.ndarray:
    """Convert Z-up `[x, y, z]` -> Y-up `[x, z, -y]` and shift Y by `-y_shift`."""
    v = np.asarray(verts, dtype=np.float32)
    out = np.empty_like(v, dtype=np.float32)
    out[:, 0] = v[:, 0]
    out[:, 1] = v[:, 2] - float(y_shift)
    out[:, 2] = -v[:, 1]
    return out


def _compute_vertex_normals_yup(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    vn = np.zeros_like(v, dtype=np.float64)
    if len(f) > 0:
        tri = v[f]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        np.add.at(vn, f[:, 0], fn)
        np.add.at(vn, f[:, 1], fn)
        np.add.at(vn, f[:, 2], fn)
    nrm = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(nrm > 1e-12, vn / np.maximum(nrm, 1e-12), np.array([0.0, 1.0, 0.0]))
    return vn.astype(np.float32)


def _encode_b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def _pack_model_for_viewer(
    *,
    key: str,
    label: str,
    verts_zup: np.ndarray,
    faces: np.ndarray,
    face_rev_euc: np.ndarray,
    y_shift: float,
    err_vmax: float,
) -> Dict[str, Any]:
    v_yup = _zup_to_yup(verts_zup, y_shift=y_shift)
    f_u32 = np.ascontiguousarray(faces, dtype=np.uint32)
    vn_yup = _compute_vertex_normals_yup(v_yup, f_u32)

    # Quantize vertex normals to int8 [-127, 127] for compact HTML payload
    vn_i8 = np.clip(np.round(vn_yup * 127.0), -127, 127).astype(np.int8)

    # Quantize per-face Mesh->3DGS error to uint8 [0, 255] on shared [0, err_vmax]
    e_norm = np.clip(np.asarray(face_rev_euc, dtype=np.float32) / max(err_vmax, 1e-6), 0.0, 1.0)
    e_u8 = np.clip(np.round(e_norm * 255.0), 0, 255).astype(np.uint8)

    bmin = v_yup.min(axis=0).tolist()
    bmax = v_yup.max(axis=0).tolist()
    return {
        "key": key,
        "label": label,
        "vertCount": int(len(v_yup)),
        "faceCount": int(len(f_u32)),
        "bboxMin": [round(float(x), 5) for x in bmin],
        "bboxMax": [round(float(x), 5) for x in bmax],
        "posB64": _encode_b64(v_yup.astype(np.float32)),
        "nrmB64": _encode_b64(vn_i8),
        "idxB64": _encode_b64(f_u32),
        "errB64": _encode_b64(e_u8),
    }


def build_exp1_ab_viewer_html(
    *,
    out_html: Path,
    v31_mesh: Dict[str, Any],
    exp1a_mesh: Dict[str, Any],
    exp1b_mesh: Dict[str, Any],
    v31_err: np.ndarray,
    exp1a_err: np.ndarray,
    exp1b_err: np.ndarray,
    comparison_data: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Generate 100% offline WebGL 2.0 A/B viewer (`#version 300 es`, BOTH `precision highp float;`
    AND `precision highp int;` in every VS and FS, zero `bitfieldExtract`, zero external URLs).
    """
    # Shared Y-shift (from v3.1 Z-min) so all 3 models align identically in Y-up space
    y_shift = float(np.min(v31_mesh["verts"][:, 2]))

    # Shared heatmap upper bound (p98 across all 3 models) for fair visual comparison
    all_err = np.concatenate([v31_err.reshape(-1), exp1a_err.reshape(-1), exp1b_err.reshape(-1)])
    all_err = all_err[np.isfinite(all_err)]
    err_vmax = float(np.percentile(all_err, 98.0)) if all_err.size > 0 else 0.05
    err_vmax = max(err_vmax, 1e-4)

    models_payload = {
        "v31": _pack_model_for_viewer(
            key="v31",
            label="v3.1 Baseline",
            verts_zup=v31_mesh["verts"],
            faces=v31_mesh["faces"],
            face_rev_euc=v31_err,
            y_shift=y_shift,
            err_vmax=err_vmax,
        ),
        "exp1a": _pack_model_for_viewer(
            key="exp1a",
            label="Exp 1A (Bijective RGB DCA)",
            verts_zup=exp1a_mesh["verts"],
            faces=exp1a_mesh["faces"],
            face_rev_euc=exp1a_err,
            y_shift=y_shift,
            err_vmax=err_vmax,
        ),
        "exp1b": _pack_model_for_viewer(
            key="exp1b",
            label="Exp 1B (RGB-Depth MT + DCA)",
            verts_zup=exp1b_mesh["verts"],
            faces=exp1b_mesh["faces"],
            face_rev_euc=exp1b_err,
            y_shift=y_shift,
            err_vmax=err_vmax,
        ),
    }

    best_model = str(comparison_data.get("selection", {}).get("best_model", "exp1b"))
    kpi_summary = {
        "bestModel": best_model,
        "errVmax": round(err_vmax, 6),
        "models": {
            "v31": comparison_data["models"]["v31"]["key_metrics"],
            "exp1a": comparison_data["models"]["exp1a"]["key_metrics"],
            "exp1b": comparison_data["models"]["exp1b"]["key_metrics"],
        },
    }

    payload_json = json.dumps(
        {"models": models_payload, "kpi": kpi_summary},
        separators=(",", ":"),
        ensure_ascii=True,
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Exp 1 Bijective RGB — WebGL 2.0 A/B Viewer</title>
<style>
  :root {{
    --bg: #0b0f17;
    --panel: rgba(15, 23, 42, 0.90);
    --border: rgba(148, 163, 184, 0.22);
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
    padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600;
    background: rgba(56, 189, 248, 0.16); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.35);
  }}
  .btnGroup {{ display: flex; align-items: center; gap: 6px; flex-wrap: nowrap; }}
  .btnLabel {{ color: var(--muted); font-size: 11px; margin-right: 2px; white-space: nowrap; }}
  button.ctrl {{
    background: rgba(30, 41, 59, 0.9); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px;
    padding: 5px 9px; font-size: 11px; font-weight: 600; cursor: pointer;
    white-space: nowrap;
  }}
  button.ctrl:hover {{ border-color: var(--accent); }}
  button.ctrl.active {{
    background: rgba(56, 189, 248, 0.24); border-color: var(--accent); color: #ffffff;
  }}
  #kpiPanel {{
    position: fixed; left: 10px; bottom: 10px; z-index: 10;
    width: 470px; max-width: calc(100vw - 20px);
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
    padding: 3px 6px; text-align: right; border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    font-size: 11px;
  }}
  table.kpi th:first-child, table.kpi td:first-child {{ text-align: left; color: var(--muted); }}
  table.kpi th.activeCol, table.kpi td.activeCol {{
    background: rgba(56, 189, 248, 0.10); color: #f8fafc; font-weight: 600;
  }}
  #legendBox {{
    position: fixed; right: 10px; bottom: 10px; z-index: 10;
    padding: 8px 10px; border-radius: 10px;
    background: var(--panel); border: 1px solid var(--border);
    width: 210px;
  }}
  #legendGrad {{
    height: 10px; border-radius: 4px; margin: 5px 0 3px 0;
    background: linear-gradient(90deg, #30123b, #4145ab, #2ab07f, #faba39, #d23105, #7a0403);
  }}
  .legendLabels {{ display: flex; justify-content: space-between; color: var(--muted); font-size: 10px; }}
  #hudStats {{
    margin-top: 6px; padding-top: 6px; border-top: 1px solid rgba(148, 163, 184, 0.14);
    color: var(--muted); font-size: 10px; line-height: 1.45;
  }}
</style>
</head>
<body>
<canvas id="glCanvas"></canvas>

<div id="topBar">
  <div class="titleGroup">
    <h1>Exp 1 Bijective RGB — A/B Inspector</h1>
    <span class="badge" id="bestBadge">Best: {best_model}</span>
  </div>
  <div class="btnGroup" id="modelBtns">
    <span class="btnLabel">Model:</span>
    <button class="ctrl" data-model="v31">v3.1</button>
    <button class="ctrl" data-model="exp1a">Exp 1A</button>
    <button class="ctrl" data-model="exp1b">Exp 1B</button>
  </div>
  <div class="btnGroup" id="modeBtns">
    <span class="btnLabel">Mode:</span>
    <button class="ctrl" data-mode="clay">Clay</button>
    <button class="ctrl" data-mode="heatmap">Heatmap</button>
    <button class="ctrl" data-mode="normal">Normal</button>
    <button class="ctrl" data-mode="wireframe">Wireframe</button>
  </div>
  <div class="btnGroup">
    <button class="ctrl" id="resetCamBtn">Reset Cam</button>
  </div>
</div>

<div id="kpiPanel">
  <div id="kpiHeader">
    <strong>Side-by-Side Comparison KPI</strong>
    <span class="sub">Synced Orbit Camera | Z-up &rarr; Y-up</span>
  </div>
  <table class="kpi" id="kpiTable"></table>
</div>

<div id="legendBox">
  <div style="font-weight:600; font-size:11px;">Heatmap: Mesh &rarr; 3DGS (Turbo)</div>
  <div id="legendGrad"></div>
  <div class="legendLabels">
    <span>0.000</span>
    <span id="errMidLabel">{err_vmax * 0.5:.4f}</span>
    <span id="errMaxLabel">&ge;{err_vmax:.4f}</span>
  </div>
  <div id="hudStats">Loading...</div>
</div>

<script id="exp1Data" type="application/json">{payload_json}</script>
<script>
(() => {{
  "use strict";

  const DATA = JSON.parse(document.getElementById("exp1Data").textContent);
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
  // Shaders (#version 300 es, BOTH precision highp float & highp int, NO bitfieldExtract)
  // -------------------------------------------------------------------------
  const VS_SRC = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNrm;
layout(location = 2) in float aErr;
layout(location = 3) in vec3 aBary;

uniform mat4 uMvp;
uniform mat4 uModel;

out vec3 vWorldPos;
out vec3 vWorldNrm;
out float vErr;
out vec3 vBary;

void main() {{
  vec4 wp = uModel * vec4(aPos, 1.0);
  vWorldPos = wp.xyz;
  vWorldNrm = normalize(mat3(uModel) * aNrm);
  vErr = aErr;
  vBary = aBary;
  gl_Position = uMvp * wp;
}}
`;

  const FS_SRC = `#version 300 es
precision highp float;
precision highp int;

in vec3 vWorldPos;
in vec3 vWorldNrm;
in float vErr;
in vec3 vBary;

uniform int uMode;
uniform vec3 uCamPos;

out vec4 outColor;

vec3 turboColormap(float x) {{
  float t = clamp(x, 0.0, 1.0);
  vec4 rPoly = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
  vec4 gPoly = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
  vec4 bPoly = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
  vec2 rPoly2 = vec2(-152.94239396, 59.28637943);
  vec2 gPoly2 = vec2(4.27729857, 2.82956604);
  vec2 bPoly2 = vec2(-89.90310912, 27.34824973);

  float t2 = t * t;
  float t3 = t2 * t;
  float t4 = t2 * t2;
  float t5 = t4 * t;
  vec4 v4 = vec4(1.0, t, t2, t3);
  vec2 v2 = vec2(t4, t5);
  return clamp(vec3(
    dot(v4, rPoly) + dot(v2, rPoly2),
    dot(v4, gPoly) + dot(v2, gPoly2),
    dot(v4, bPoly) + dot(v2, bPoly2)
  ), 0.0, 1.0);
}}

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
  float shade = 0.24 + 0.62 * diff1 + 0.20 * diff2 + 0.10 * rim;

  vec3 col;
  if (uMode == 0) {{
    // Clay
    vec3 clayBase = vec3(0.84, 0.82, 0.78);
    col = clayBase * shade;
  }} else if (uMode == 1) {{
    // Heatmap (face Mesh -> 3DGS rev_euc_dist via Turbo colormap)
    vec3 hCol = turboColormap(vErr);
    col = hCol * (0.45 + 0.60 * diff1 + 0.15 * diff2);
  }} else if (uMode == 2) {{
    // Normal
    col = N * 0.5 + 0.5;
  }} else {{
    // Wireframe over subtle clay
    vec3 fw = fwidth(vBary);
    vec3 edgeDist = smoothstep(vec3(0.0), fw * 1.35, vBary);
    float edgeFactor = min(min(edgeDist.x, edgeDist.y), edgeDist.z);
    vec3 clayBg = vec3(0.22, 0.26, 0.33) * (0.45 + 0.55 * diff1);
    vec3 wireCol = vec3(0.30, 0.85, 1.0);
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
  // Base64 decoding & GPU mesh upload (expanded per-triangle for exact per-face heatmap & wireframe)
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
    const errRaw = b64ToBytes(m.errB64);

    const nFaces = m.faceCount;
    const nTriVerts = nFaces * 3;
    const posExp = new Float32Array(nTriVerts * 3);
    const nrmExp = new Float32Array(nTriVerts * 3);
    const errExp = new Float32Array(nTriVerts);
    const baryExp = new Uint8Array(nTriVerts * 3);

    const inv127 = 1.0 / 127.0;
    const inv255 = 1.0 / 255.0;

    for (let f = 0; f < nFaces; f++) {{
      const eVal = errRaw[f] * inv255;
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
        errExp[dstV] = eVal;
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

    const vboErr = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboErr);
    gl.bufferData(gl.ARRAY_BUFFER, errExp, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 0, 0);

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
      bboxMin: m.bboxMin,
      bboxMax: m.bboxMax,
    }};
  }}

  const GPU_MODELS = {{
    v31: buildGpuModel(DATA.models.v31),
    exp1a: buildGpuModel(DATA.models.exp1a),
    exp1b: buildGpuModel(DATA.models.exp1b),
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
    let zl = Math.hypot(zx, zy, zz) || 1.0;
    zx /= zl; zy /= zl; zz /= zl;

    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    let xl = Math.hypot(xx, xy, xz) || 1.0;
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
  const MODE_TO_INT = {{ clay: 0, heatmap: 1, normal: 2, wireframe: 3 }};
  let activeModel = GPU_MODELS[DATA.kpi.bestModel] ? DATA.kpi.bestModel : "v31";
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

  // Mouse orbit/pan/zoom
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
    const cols = ["v31", "exp1a", "exp1b"];
    const headers = {{ v31: "v3.1", exp1a: "Exp 1A", exp1b: "Exp 1B" }};
    const rows = [
      ["V / F", (k) => `${{m[k].V.toLocaleString()}} / ${{m[k].F.toLocaleString()}}`],
      ["Open / NM", (k) => `${{m[k].open_edges}} / ${{m[k].non_manifold_edges}}`],
      ["Genus", (k) => `${{m[k].genus}}`],
      ["Mesh->3DGS mean", (k) => fmt(m[k].mesh_to_3dgs_mean, 5)],
      ["3DGS->Mesh mean", (k) => fmt(m[k].gs_to_mesh_mean, 5)],
      ["Smooth / Sharp RMS", (k) => `${{fmt(m[k].smooth_rms_deg, 2)}} / ${{fmt(m[k].sharp_rms_deg, 2)}}°`],
      ["Train-18 IoU / GapRec", (k) => `${{fmt(m[k].train_18_iou, 4)}} / ${{fmt(m[k].train_18_gap_recall, 4)}}`],
      ["Holdout-2 IoU / GapRec", (k) => `${{fmt(m[k].holdout_2_iou, 4)}} / ${{fmt(m[k].holdout_2_gap_recall, 4)}}`],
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

  function syncButtons() {{
    document.querySelectorAll("#modelBtns button").forEach((b) => {{
      b.classList.toggle("active", b.dataset.model === activeModel);
    }});
    document.querySelectorAll("#modeBtns button").forEach((b) => {{
      b.classList.toggle("active", b.dataset.mode === activeMode);
    }});
    renderKpiTable();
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
        const gm = GPU_MODELS[activeModel];
        document.getElementById("hudStats").textContent =
          `${{gm.label}} | Mode: ${{activeMode}} | V=${{gm.vertCount.toLocaleString()}} F=${{gm.faceCount.toLocaleString()}} | FPS=${{fpsEstimate.toFixed(1)}}`;
      }}
    }}
    renderFrame();
    requestAnimationFrame(tick);
  }}

  // Public QA & automation API
  window.__EXP1_VIEWER__ = {{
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
  window.__EXP1_VIEWER_READY__ = true;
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
        "err_vmax": round(err_vmax, 6),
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
    m_1a = report["models"]["exp1a"]["key_metrics"]
    m_1b = report["models"]["exp1b"]["key_metrics"]
    sel = report["selection"]
    best_exp = report.get("best_export") or {}
    v31_tex = report.get("v31_textured_baseline") or {}

    lines = [
        "# Experiment 1 — Bijective 3DGS <-> Mesh & RGB-Guided Depth Comparison",
        "",
        f"- **Selected Best Candidate (train-18 + geometry/bidirectional ONLY):** `{sel['best_model']}`",
        f"- **Selection uses holdout:** `{sel['selection_uses_holdout']}`",
        f"- **Selection reason:** {sel['reason']}",
        "",
        "## Geometry, Topology, Bidirectional & Multi-View Metrics",
        "",
        "| Metric | v3.1 Baseline | Exp 1A (Bijective RGB DCA) | Exp 1B (RGB-Depth MT + DCA) |",
        "|---|---:|---:|---:|",
        f"| Vertices (`V`) | {_fmt(m_v31['V'], 0)} | {_fmt(m_1a['V'], 0)} | {_fmt(m_1b['V'], 0)} |",
        f"| Faces (`F`) | {_fmt(m_v31['F'], 0)} | {_fmt(m_1a['F'], 0)} | {_fmt(m_1b['F'], 0)} |",
        f"| Open / Non-Manifold Edges | {m_v31['open_edges']} / {m_v31['non_manifold_edges']} | {m_1a['open_edges']} / {m_1a['non_manifold_edges']} | {m_1b['open_edges']} / {m_1b['non_manifold_edges']} |",
        f"| Watertight (`0/0`) | {_fmt(m_v31['is_watertight'])} | {_fmt(m_1a['is_watertight'])} | {_fmt(m_1b['is_watertight'])} |",
        f"| Connected Components | {m_v31['n_components']} | {m_1a['n_components']} | {m_1b['n_components']} |",
        f"| Genus | {m_v31['genus']} | {m_1a['genus']} | {m_1b['genus']} |",
        f"| Bidirectional `Mesh->3DGS` mean | {_fmt(m_v31['mesh_to_3dgs_mean'], 6)} | {_fmt(m_1a['mesh_to_3dgs_mean'], 6)} | {_fmt(m_1b['mesh_to_3dgs_mean'], 6)} |",
        f"| Bidirectional `Mesh->3DGS` p95 | {_fmt(m_v31['mesh_to_3dgs_p95'], 6)} | {_fmt(m_1a['mesh_to_3dgs_p95'], 6)} | {_fmt(m_1b['mesh_to_3dgs_p95'], 6)} |",
        f"| Bidirectional `3DGS->Mesh` mean | {_fmt(m_v31['gs_to_mesh_mean'], 6)} | {_fmt(m_1a['gs_to_mesh_mean'], 6)} | {_fmt(m_1b['gs_to_mesh_mean'], 6)} |",
        f"| Bidirectional `3DGS->Mesh` p95 | {_fmt(m_v31['gs_to_mesh_p95'], 6)} | {_fmt(m_1a['gs_to_mesh_p95'], 6)} | {_fmt(m_1b['gs_to_mesh_p95'], 6)} |",
        f"| `smooth_rms_deg` | {_fmt(m_v31['smooth_rms_deg'], 3)} | {_fmt(m_1a['smooth_rms_deg'], 3)} | {_fmt(m_1b['smooth_rms_deg'], 3)} |",
        f"| `sharp_rms_deg` | {_fmt(m_v31['sharp_rms_deg'], 3)} | {_fmt(m_1a['sharp_rms_deg'], 3)} | {_fmt(m_1b['sharp_rms_deg'], 3)} |",
        f"| Train-18 Silhouette IoU | {_fmt(m_v31['train_18_iou'], 4)} | {_fmt(m_1a['train_18_iou'], 4)} | {_fmt(m_1b['train_18_iou'], 4)} |",
        f"| Train-18 Canopy Gap Recall | {_fmt(m_v31['train_18_gap_recall'], 4)} | {_fmt(m_1a['train_18_gap_recall'], 4)} | {_fmt(m_1b['train_18_gap_recall'], 4)} |",
        f"| Holdout-2 Silhouette IoU | {_fmt(m_v31['holdout_2_iou'], 4)} | {_fmt(m_1a['holdout_2_iou'], 4)} | {_fmt(m_1b['holdout_2_iou'], 4)} |",
        f"| Holdout-2 Canopy Gap Recall | {_fmt(m_v31['holdout_2_gap_recall'], 4)} | {_fmt(m_1a['holdout_2_gap_recall'], 4)} | {_fmt(m_1b['holdout_2_gap_recall'], 4)} |",
        "",
        "## Best-Candidate Textured 2K GLB Export (`best_export/`)",
        "",
    ]

    if best_exp.get("ran"):
        photo = best_exp.get("photometric_audit") or {}
        v31_p = v31_tex.get("photometric_audit") or {}
        lines.extend([
            f"- **Exported Candidate:** `{best_exp.get('candidate')}`",
            f"- **GLB Path:** `{best_exp.get('glb_path')}`",
            f"- **Sloyd Valid:** `{best_exp.get('sloyd_valid')}`",
            "",
            "| Photometric Split | v3.1 Textured PSNR (dB) | v3.1 Textured SSIM | Best Export PSNR (dB) | Best Export SSIM |",
            "|---|---:|---:|---:|---:|",
            f"| Whole-12 | {_fmt((v31_p.get('whole_12') or {}).get('mean_psnr_db'), 3)} | {_fmt((v31_p.get('whole_12') or {}).get('mean_ssim'), 5)} | {_fmt((photo.get('whole_12') or {}).get('mean_psnr_db'), 3)} | {_fmt((photo.get('whole_12') or {}).get('mean_ssim'), 5)} |",
            f"| Train Closeups-6 | {_fmt((v31_p.get('train_closeups_6') or {}).get('mean_psnr_db'), 3)} | {_fmt((v31_p.get('train_closeups_6') or {}).get('mean_ssim'), 5)} | {_fmt((photo.get('train_closeups_6') or {}).get('mean_psnr_db'), 3)} | {_fmt((photo.get('train_closeups_6') or {}).get('mean_ssim'), 5)} |",
            f"| Holdout Closeups-2 | {_fmt((v31_p.get('holdout_closeups_2') or {}).get('mean_psnr_db'), 3)} | {_fmt((v31_p.get('holdout_closeups_2') or {}).get('mean_ssim'), 5)} | {_fmt((photo.get('holdout_closeups_2') or {}).get('mean_psnr_db'), 3)} | {_fmt((photo.get('holdout_closeups_2') or {}).get('mean_ssim'), 5)} |",
            f"| All-20 Views | {_fmt((v31_p.get('all_views') or {}).get('mean_psnr_db'), 3)} | {_fmt((v31_p.get('all_views') or {}).get('mean_ssim'), 5)} | {_fmt((photo.get('all_views') or {}).get('mean_psnr_db'), 3)} | {_fmt((photo.get('all_views') or {}).get('mean_ssim'), 5)} |",
            "",
        ])
    else:
        lines.append(f"- Skipped: {best_exp.get('skipped_reason', 'Not watertight 0/0')}")
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Sequential Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run Exp 1A/1B A/B pipeline, best export, and WebGL 2.0 viewer.")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda)")
    parser.add_argument("--skip-export", action="store_true", help="Skip Stage 3.4 textured GLB export")
    args = parser.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    print(f"[EXP1] Starting sequential A/B runner on {device}", flush=True)

    # Deferred imports of project modules
    import s3_02_extract_mt_vs_tsdf as s3_02
    import s3_03_paper3_dca_clay as s3_03
    import s3_04_texture_glb_viewer_qa as s3_04
    import s3_v4_00_benchmark as bench
    import exp1_bijection_rgb as exp1_bij
    import exp1_extract_and_dca as exp1_dca

    # -----------------------------------------------------------------------
    # 1. Load read-only inputs & render 3DGS multiview depths/alphas
    # -----------------------------------------------------------------------
    print("[EXP1] Step 1/7: Loading read-only inputs & rendering 3DGS depths/alphas...", flush=True)
    splats = s3_02.load_come_splats(SPLATS_NPZ)
    mt_raw_mesh = _load_mesh_npz(MT_RAW_NPZ)
    v31_mesh = _load_mesh_npz(V31_CLAY_NPZ)
    z_base_1a = (
        float(mt_raw_mesh["z_base"])
        if "z_base" in mt_raw_mesh
        else float(np.min(mt_raw_mesh["verts"][:, 2]))
    )

    views = exp1_bij.load_train_18_rgba_views(TRAIN_META, device)
    views = _ensure_views_compat(views, device)

    depths_3dgs, pred_alphas = s3_02.render_multiview_depths_mixed_res(
        splats=splats,
        views=views,
        device=device,
    )
    _cleanup_cuda(device)

    # -----------------------------------------------------------------------
    # 2. Evaluate v3.1 baseline
    # -----------------------------------------------------------------------
    print("[EXP1] Step 2/7: Evaluating v3.1 baseline...", flush=True)
    v31_rec, v31_face_err = _evaluate_candidate(
        tag="v31",
        mesh=v31_mesh,
        splats=splats,
        views=views,
        depths_3dgs=depths_3dgs,
        pred_alphas=pred_alphas,
        device=device,
        exp1_bij=exp1_bij,
        bench=bench,
    )

    # -----------------------------------------------------------------------
    # 3. Run Exp 1A: s3_02_mt_raw_mesh.npz -> run_bijective_rgb_dca
    # -----------------------------------------------------------------------
    print("[EXP1] Step 3/7: Running Exp 1A (Bijective RGB DCA on s3_02_mt_raw_mesh)...", flush=True)
    exp1a_npz = EXP1_DIR / "exp1a_clay_dca_mesh.npz"
    exp1_dca.run_bijective_rgb_dca(
        verts_in=mt_raw_mesh["verts"],
        faces_in=mt_raw_mesh["faces"],
        come_splats=splats,
        views_18=views,
        depths_3dgs=depths_3dgs,
        z_base=z_base_1a,
        s3_03_mod=s3_03,
        biject_mod=exp1_bij,
        device=device,
        out_npz=exp1a_npz,
    )
    _cleanup_cuda(device)

    exp1a_mesh = _load_mesh_npz(exp1a_npz)
    exp1a_rec, exp1a_face_err = _evaluate_candidate(
        tag="exp1a",
        mesh=exp1a_mesh,
        splats=splats,
        views=views,
        depths_3dgs=depths_3dgs,
        pred_alphas=pred_alphas,
        device=device,
        exp1_bij=exp1_bij,
        bench=bench,
    )

    # -----------------------------------------------------------------------
    # 4. Run Exp 1B: refine_depths_rgb_guided_gpu -> extract_exp1b_rgb_mt -> run_bijective_rgb_dca
    # -----------------------------------------------------------------------
    print("[EXP1] Step 4/7: Running Exp 1B (RGB-Guided Depth Refine -> MT -> Bijective RGB DCA)...", flush=True)
    depths_refined = exp1_bij.refine_depths_rgb_guided_gpu(
        depths_list=depths_3dgs,
        pred_alphas_list=pred_alphas,
        views_18=views,
        device=device,
    )
    refine_stats = {"n_views_refined": len(depths_refined)}
    _cleanup_cuda(device)

    exp1b_mt_npz = EXP1_DIR / "exp1b_mt_raw_mesh.npz"
    exp1_dca.extract_exp1b_rgb_mt(
        come_splats=splats,
        views_18=views,
        refined_depths_18=depths_refined,
        pred_alphas_18=pred_alphas,
        s3_02_mod=s3_02,
        device=device,
        out_npz=exp1b_mt_npz,
    )
    _cleanup_cuda(device)

    exp1b_mt_mesh = _load_mesh_npz(exp1b_mt_npz)
    z_base_1b = (
        float(exp1b_mt_mesh["z_base"])
        if "z_base" in exp1b_mt_mesh
        else float(np.min(exp1b_mt_mesh["verts"][:, 2]))
    )
    exp1b_npz = EXP1_DIR / "exp1b_clay_dca_mesh.npz"
    exp1_dca.run_bijective_rgb_dca(
        verts_in=exp1b_mt_mesh["verts"],
        faces_in=exp1b_mt_mesh["faces"],
        come_splats=splats,
        views_18=views,
        depths_3dgs=depths_refined,
        z_base=z_base_1b,
        s3_03_mod=s3_03,
        biject_mod=exp1_bij,
        device=device,
        out_npz=exp1b_npz,
    )
    _cleanup_cuda(device)

    exp1b_mesh = _load_mesh_npz(exp1b_npz)
    exp1b_rec, exp1b_face_err = _evaluate_candidate(
        tag="exp1b",
        mesh=exp1b_mesh,
        splats=splats,
        views=views,
        depths_3dgs=depths_3dgs,
        pred_alphas=pred_alphas,
        device=device,
        exp1_bij=exp1_bij,
        bench=bench,
    )

    # Free depth tensors before Stage 3.4 texture baking
    del depths_3dgs, depths_refined, pred_alphas, mt_raw_mesh, exp1b_mt_mesh
    _cleanup_cuda(device)

    # -----------------------------------------------------------------------
    # 5. Select best candidate (train-18 + geometry/bidirectional ONLY) & export GLB
    # -----------------------------------------------------------------------
    print("[EXP1] Step 5/7: Selecting best candidate (train-18 + geometry/bidirectional ONLY)...", flush=True)
    selection = _select_best_candidate_train_only(exp1a_rec, exp1b_rec, v31_rec)
    best_model = selection["best_model"]
    best_npz = exp1a_npz if best_model == "exp1a" else exp1b_npz
    best_rec = exp1a_rec if best_model == "exp1a" else exp1b_rec
    best_is_wt = bool(best_rec["key_metrics"]["is_watertight"])
    print(f"[EXP1] Selected '{best_model}' (watertight={best_is_wt}) — {selection['reason']}", flush=True)

    best_export_info: Dict[str, Any] = {
        "ran": False,
        "candidate": best_model,
        "watertight_0_0": best_is_wt,
        "skipped_reason": None,
    }
    if args.skip_export:
        best_export_info["skipped_reason"] = "--skip-export flag set"
    elif not best_is_wt:
        best_export_info["skipped_reason"] = (
            f"Candidate '{best_model}' is not watertight 0/0 "
            f"(open={best_rec['key_metrics']['open_edges']}, nm={best_rec['key_metrics']['non_manifold_edges']})"
        )
    else:
        best_export_dir = EXP1_DIR / "best_export"
        best_export_dir.mkdir(parents=True, exist_ok=True)
        temp_audit_json = best_export_dir / "s3_03_clay_audit.json"
        _write_json(
            temp_audit_json,
            {
                "stage": f"Exp 1 ({best_model}) Temporary Clay Audit Gate",
                "clay_gate_passed": True,
                "candidate": best_model,
                "topology": {
                    "verts_V": best_rec["key_metrics"]["V"],
                    "faces_F": best_rec["key_metrics"]["F"],
                    "open_edges": best_rec["key_metrics"]["open_edges"],
                    "non_manifold_edges": best_rec["key_metrics"]["non_manifold_edges"],
                },
            },
        )
        print(f"[EXP1] Exporting 2K textured GLB + viewer for '{best_model}' -> {best_export_dir}...", flush=True)
        s3_04.run_pipeline(
            clay_npz=best_npz,
            tsdf_npz=TSDF_NPZ,
            splats_npz=SPLATS_NPZ,
            clay_audit_json=temp_audit_json,
            train_meta=TRAIN_META,
            holdout_meta=HOLDOUT_META,
            out_dir=best_export_dir,
            device=str(device),
            force_bake=True,
            skip_qa=False,
        )
        _cleanup_cuda(device)

        bake_summary = _read_json(best_export_dir / "s3_04_texture_bake_summary.json")
        best_export_info = {
            "ran": True,
            "candidate": best_model,
            "watertight_0_0": True,
            "out_dir": str(best_export_dir),
            "glb_path": str(best_export_dir / "simple_japanese_tree_stage3_textured.glb"),
            "viewer_html": str(best_export_dir / "simple_japanese_tree_stage3_viewer.html"),
            "sloyd_valid": bool((bake_summary.get("glb_validation") or {}).get("valid", False)),
            "photometric_audit": bake_summary.get("photometric_audit"),
        }

    # Load v3.1 textured baseline summary if available
    v31_bake_summary = _read_json(V31_BAKE_SUMMARY_JSON)
    v31_textured_baseline = {
        "present": bool(v31_bake_summary),
        "photometric_audit": v31_bake_summary.get("photometric_audit"),
    }

    # Assemble comparison report (needed for embedded viewer KPI table)
    comparison_report: Dict[str, Any] = {
        "experiment": "Exp 1 — Bijective 3DGS <-> Mesh + RGB-Guided Depth Refinement",
        "device": str(device),
        "inputs": {
            "splats_npz": str(SPLATS_NPZ),
            "mt_raw_npz": str(MT_RAW_NPZ),
            "v31_clay_npz": str(V31_CLAY_NPZ),
            "train_meta": str(TRAIN_META),
            "holdout_meta": str(HOLDOUT_META),
        },
        "models": {
            "v31": v31_rec,
            "exp1a": exp1a_rec,
            "exp1b": exp1b_rec,
        },
        "exp1b_depth_refine_stats": refine_stats,
        "selection": selection,
        "best_export": best_export_info,
        "v31_textured_baseline": v31_textured_baseline,
    }

    # -----------------------------------------------------------------------
    # 6. Build 100% offline WebGL 2.0 A/B Viewer
    # -----------------------------------------------------------------------
    print("[EXP1] Step 6/7: Building offline WebGL 2.0 A/B viewer (exp1_ab_viewer.html)...", flush=True)
    viewer_html = EXP1_DIR / "exp1_ab_viewer.html"
    viewer_info = build_exp1_ab_viewer_html(
        out_html=viewer_html,
        v31_mesh=v31_mesh,
        exp1a_mesh=exp1a_mesh,
        exp1b_mesh=exp1b_mesh,
        v31_err=v31_face_err,
        exp1a_err=exp1a_face_err,
        exp1b_err=exp1b_face_err,
        comparison_data=comparison_report,
    )
    comparison_report["viewer"] = viewer_info
    comparison_report["elapsed_s"] = round(time.perf_counter() - t_start, 3)

    # -----------------------------------------------------------------------
    # 7. Write exp1_comparison.json and exp1_comparison.md
    # -----------------------------------------------------------------------
    print("[EXP1] Step 7/7: Writing exp1_comparison.json and exp1_comparison.md...", flush=True)
    comp_json = EXP1_DIR / "exp1_comparison.json"
    comp_md = EXP1_DIR / "exp1_comparison.md"
    _write_json(comp_json, comparison_report)
    write_comparison_markdown(comp_md, comparison_report)

    print(
        f"[EXP1] ALL DONE in {comparison_report['elapsed_s']:.2f}s | "
        f"Best={best_model} | Viewer={viewer_html.name} ({viewer_info['file_mb']} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
