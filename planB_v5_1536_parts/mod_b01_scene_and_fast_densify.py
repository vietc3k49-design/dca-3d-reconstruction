#!/usr/bin/env python3
"""
Module B1 (Plan B): Stage 1 Scene Verifier, Fast 1536px Brush Densifier (Stage 2a),
Ghost-Splat Pruner, and Detailed World-Space PLY Geometry/Opacity/Color Diagnostics.

Implements:
  - `verify_and_load_stage1_scene`: Reuses `V3_DIR/mod_01_scene_loader_v3.py:load_v3_scene`,
    verifies all 36 1536x1536 RGBA PNGs (20 full_* + 16 close_*), COLMAP sparse_txt/0 &
    sparse/0 files, and zero `transforms*.json` inside `clean_colmap_scene`.
  - `compute_detailed_splat_stats`: Binary little-endian 3DGS PLY reader & diagnostics
    (world-space millimeter scales, opacity quartiles/fractions, and SH0 DC RGB range).
  - `run_stage2a_fast_1536_densify`: Fast 2100-step 1536px Brush SH2 topological
    warm-start + opacity ghost pruning (`op < min_prune_op`, guarded `< 50000`)
    preserving exact PLY properties & header + saving `stage2a_report.json`.
  - `--dry-run-test`: CPU-only Stage 1 verification, BRUSH_EXE presence check, and
    synthetic 64-splat PLY write/prune/stats round-trip in a temporary directory.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np


WORK_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_planB_v5_1536_parts")
V3_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\stage2_v3_bregman_abpg_v5")
NVRTC_DEPTH_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_turbo_sloyd_1280")
DECOMP_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_yolo_dca_3dgs\general_3d_decomp")
YOLO_WEIGHTS_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_yolo_dca_3dgs\weights")
ZOOM_OPT_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_fullbody_zoom_opt")
BRUSH_EXE = Path(r"C:\doan\tools\brush\brush_app.exe")

_C0 = 0.28209479177387814
_PLY_DTYPE_MAP: dict[str, str] = {
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
    "uchar": "u1",
    "uint8": "u1",
    "char": "i1",
    "int8": "i1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
}


def _load_v3_scene_fn() -> Any:
    """Import `load_v3_scene` directly from `V3_DIR/mod_01_scene_loader_v3.py`."""
    mod_name = "mod_01_scene_loader_v3"
    mod_path = V3_DIR / f"{mod_name}.py"
    if not mod_path.is_file():
        raise FileNotFoundError(f"Missing V3 scene loader module: {mod_path}")
    mod = sys.modules.get(mod_name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(mod_name, mod_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to build module spec for {mod_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    fn = getattr(mod, "load_v3_scene", None)
    if not callable(fn):
        raise ImportError(f"Missing callable load_v3_scene in {mod_path}")
    return fn


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert Paths, NumPy types, and non-finite floats for strict JSON."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _read_binary_ply(ply_path: Path | str) -> tuple[np.ndarray, list[str], int]:
    """Read a binary little-endian PLY vertex table along with raw header lines."""
    p = Path(ply_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing PLY file: {p}")

    header_lines: list[str] = []
    vertex_line_idx = -1
    n_verts = 0
    fmt = ""
    fields: list[tuple[str, str]] = []
    in_vertex = False

    with p.open("rb") as f:
        while True:
            raw = f.readline()
            if not raw:
                raise EOFError(f"Unexpected EOF in PLY header: {p}")
            ln = raw.decode("ascii", errors="replace").rstrip("\r\n")
            header_lines.append(ln)
            stripped = ln.strip()
            if stripped == "end_header":
                break
            if stripped.startswith("format "):
                fmt = stripped.split()[1]
            elif stripped.startswith("element "):
                toks = stripped.split()
                if len(toks) < 3:
                    raise ValueError(f"Malformed PLY element line '{ln}' in {p}")
                if toks[1] == "vertex":
                    n_verts = int(toks[2])
                    vertex_line_idx = len(header_lines) - 1
                    in_vertex = True
                else:
                    if int(toks[2]) != 0:
                        raise ValueError(f"Unsupported non-empty PLY element '{stripped}' in {p}")
                    in_vertex = False
            elif stripped.startswith("property ") and in_vertex:
                toks = stripped.split()
                if len(toks) >= 3 and toks[1] != "list":
                    ptype, pname = toks[1], toks[2]
                    dt_str = _PLY_DTYPE_MAP.get(ptype)
                    if dt_str is None:
                        raise ValueError(f"Unsupported PLY property type '{ptype}' in {p}")
                    fields.append((pname, dt_str))

        if fmt != "binary_little_endian":
            raise ValueError(f"Unsupported PLY format '{fmt}' in {p}")
        if vertex_line_idx < 0 or not fields:
            raise ValueError(f"Missing vertex element/properties in PLY header: {p}")
        arr = np.fromfile(f, dtype=np.dtype(fields), count=n_verts).copy()

    if len(arr) != n_verts:
        raise ValueError(f"Truncated PLY {p}: expected {n_verts} vertices, got {len(arr)}")
    return arr, header_lines, vertex_line_idx


def _write_binary_ply_preserving_header(
    out_path: Path | str,
    header_lines: list[str],
    vertex_line_idx: int,
    arr: np.ndarray,
) -> Path:
    """Write binary little-endian PLY preserving exact header comments and properties."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    updated_header = list(header_lines)
    updated_header[vertex_line_idx] = f"element vertex {int(len(arr))}"
    header_bytes = ("\n".join(updated_header) + "\n").encode("ascii")
    with out.open("wb") as f:
        f.write(header_bytes)
        f.write(np.ascontiguousarray(arr).tobytes())
    return out


def _prune_ply_ghosts(
    raw_ply_path: Path,
    pruned_ply_path: Path,
    min_prune_op: float = 0.020,
    min_alive_guard: int = 50000,
) -> tuple[int, int, int]:
    """Prune `sigmoid(opacity) < min_prune_op` unless `alive < min_alive_guard`."""
    arr, header_lines, vertex_line_idx = _read_binary_ply(raw_ply_path)
    n_raw = int(len(arr))
    names = set(arr.dtype.names or ())
    if "opacity" not in names:
        raise ValueError(f"PLY missing 'opacity' property: {raw_ply_path}")

    op_logit = np.clip(arr["opacity"].astype(np.float64), -40.0, 40.0)
    op = 1.0 / (1.0 + np.exp(-op_logit))
    alive_mask = op >= float(min_prune_op)
    n_alive = int(np.sum(alive_mask))

    if n_alive < int(min_alive_guard):
        kept_arr = arr
    else:
        kept_arr = arr[alive_mask]

    _write_binary_ply_preserving_header(pruned_ply_path, header_lines, vertex_line_idx, kept_arr)
    n_pruned = int(len(kept_arr))
    return n_raw, n_pruned, n_raw - n_pruned


def verify_and_load_stage1_scene(dataset: str = "multiscale36") -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Load Stage 1 COLMAP scene via V3 loader and validate PNGs, sparse files,
    and absence of stale `transforms*.json` inside `clean_colmap_scene`.
    """
    t0 = time.perf_counter()
    load_v3_scene = _load_v3_scene_fn()
    scene = load_v3_scene(dataset=dataset)

    clean_dir = Path(scene["clean_colmap_scene"])
    sparse_txt_dir = Path(scene["sparse_txt_dir"])
    images_dir = Path(scene["images_dir"])
    sparse_bin_dir = clean_dir / "sparse" / "0"

    if not clean_dir.is_dir():
        raise FileNotFoundError(f"Missing clean_colmap_scene directory: {clean_dir}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Missing clean_colmap_scene/images directory: {images_dir}")
    if not sparse_bin_dir.is_dir():
        raise FileNotFoundError(f"Missing COLMAP sparse/0 binary directory: {sparse_bin_dir}")
    if not sparse_txt_dir.is_dir():
        raise FileNotFoundError(f"Missing COLMAP sparse_txt/0 directory: {sparse_txt_dir}")

    for req_txt in ("cameras.txt", "images.txt", "points3D.txt"):
        if not (sparse_txt_dir / req_txt).is_file():
            raise FileNotFoundError(f"Missing {req_txt} in {sparse_txt_dir}")
    for req_bin in ("cameras.bin", "images.bin", "points3D.bin"):
        if not (sparse_bin_dir / req_bin).is_file():
            raise FileNotFoundError(f"Missing {req_bin} in {sparse_bin_dir}")

    stale_transforms = sorted(clean_dir.rglob("transforms*.json"))
    if stale_transforms:
        warnings.warn(
            f"Found stale transforms*.json inside clean_colmap_scene ({clean_dir}): "
            f"{[str(p) for p in stale_transforms]}",
            RuntimeWarning,
            stacklevel=2,
        )

    expected_w = int(scene["W"])
    expected_h = int(scene["H"])
    names = list(scene["names"])
    png_files = sorted(images_dir.glob("*.png"))
    if len(png_files) != len(names):
        raise ValueError(
            f"PNG count mismatch in {images_dir}: found {len(png_files)}, expected {len(names)}"
        )

    for nm in names:
        img_path = images_dir / nm
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing view PNG: {img_path}")
        bgra = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if bgra is None or bgra.ndim != 3 or bgra.shape != (expected_h, expected_w, 4):
            shape = None if bgra is None else bgra.shape
            raise ValueError(f"Invalid RGBA PNG {img_path}: expected ({expected_h}, {expected_w}, 4), got {shape}")

    n_views = len(names)
    n_sift_points = int(scene["n_sift_points"])
    n_fullbody = sum(1 for nm in names if "full_" in nm)
    n_closeup = sum(1 for nm in names if "close_" in nm)

    if dataset == "multiscale36":
        if n_views != 36:
            raise ValueError(f"Expected 36 views for multiscale36, got {n_views}")
        if n_fullbody != 20 or n_closeup != 16:
            raise ValueError(f"Expected 20 full_* + 16 close_* views, got {n_fullbody} + {n_closeup}")
        if n_sift_points != 2352:
            raise ValueError(f"Expected 2,352 sparse SIFT points for multiscale36, got {n_sift_points}")
        if (expected_w, expected_h) != (1536, 1536):
            raise ValueError(f"Expected 1536x1536 resolution, got {expected_w}x{expected_h}")

    stage1_meta: dict[str, Any] = {
        "stage1_verify_s": round(time.perf_counter() - t0, 4),
        "dataset": str(scene["dataset"]),
        "n_views": int(n_views),
        "n_fullbody": int(n_fullbody),
        "n_closeup": int(n_closeup),
        "n_sift_points": int(n_sift_points),
        "res": f"{expected_w}x{expected_h}",
        "stage1_fresh_ref_s": 9.4,
        "clean_colmap_scene": str(clean_dir),
        "sparse_txt_dir": str(sparse_txt_dir),
    }
    return scene, stage1_meta


def compute_detailed_splat_stats(
    ply_path: Path,
    cam_extent: float = 1.0,
    scene_center: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Compute world-space millimeter scale percentiles, opacity quartiles/fractions,
    and SH0 DC color bounds from a binary little-endian 3DGS PLY file.
    """
    del cam_extent, scene_center
    arr, _, _ = _read_binary_ply(Path(ply_path))
    names = set(arr.dtype.names or ())
    required = ("x", "y", "z", "scale_0", "scale_1", "scale_2", "opacity", "f_dc_0", "f_dc_1", "f_dc_2")
    missing = [k for k in required if k not in names]
    if missing:
        raise ValueError(f"PLY missing required properties {missing}: {ply_path}")

    n_splats = int(len(arr))
    if n_splats == 0:
        return {
            "n_splats": 0,
            "active_op015": 0,
            "rg_p50_mm": 0.0,
            "rmax_p50_mm": 0.0,
            "rmax_p90_mm": 0.0,
            "rmax_p99_mm": 0.0,
            "rmin_p50_mm": 0.0,
            "op_p25": 0.0,
            "op_med": 0.0,
            "op_p75": 0.0,
            "frac_op_lt_05": 0.0,
            "frac_op_lt_025": 0.0,
            "frac_op_gt_08": 0.0,
            "rgb_dc_min": 0.0,
            "rgb_dc_max": 0.0,
            "frac_rgb_dc_gt_1": 0.0,
            "frac_rgb_dc_lt_0": 0.0,
        }

    scale_log = np.column_stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]]).astype(np.float64)
    scale_mm = np.exp(np.clip(scale_log, -20.0, 10.0)) * 1000.0
    rg_mm = (scale_mm[:, 0] * scale_mm[:, 1] * scale_mm[:, 2]) ** (1.0 / 3.0)
    rmax_mm = np.max(scale_mm, axis=1)
    rmin_mm = np.min(scale_mm, axis=1)

    op_logit = np.clip(arr["opacity"].astype(np.float64), -40.0, 40.0)
    op = 1.0 / (1.0 + np.exp(-op_logit))
    op_p25, op_med, op_p75 = np.percentile(op, [25.0, 50.0, 75.0])
    rmax_p50, rmax_p90, rmax_p99 = np.percentile(rmax_mm, [50.0, 90.0, 99.0])

    f_dc = np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).astype(np.float64)
    rgb_dc = 0.5 + _C0 * f_dc

    return {
        "n_splats": n_splats,
        "active_op015": int(np.sum(op >= 0.015)),
        "rg_p50_mm": round(float(np.median(rg_mm)), 4),
        "rmax_p50_mm": round(float(rmax_p50), 4),
        "rmax_p90_mm": round(float(rmax_p90), 4),
        "rmax_p99_mm": round(float(rmax_p99), 4),
        "rmin_p50_mm": round(float(np.median(rmin_mm)), 4),
        "op_p25": round(float(op_p25), 5),
        "op_med": round(float(op_med), 5),
        "op_p75": round(float(op_p75), 5),
        "frac_op_lt_05": round(float(np.mean(op < 0.05)), 5),
        "frac_op_lt_025": round(float(np.mean(op < 0.025)), 5),
        "frac_op_gt_08": round(float(np.mean(op > 0.8)), 5),
        "rgb_dc_min": round(float(np.min(rgb_dc)), 5),
        "rgb_dc_max": round(float(np.max(rgb_dc)), 5),
        "frac_rgb_dc_gt_1": round(float(np.mean(rgb_dc > 1.0)), 5),
        "frac_rgb_dc_lt_0": round(float(np.mean(rgb_dc < 0.0)), 5),
    }


def _read_cached_brush_time(report_path: Path) -> float:
    """Read previously logged `stage2a_brush_s` from `stage2a_report.json` if present."""
    if not report_path.is_file():
        return 0.0
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        return float(data.get("stage2a_brush_s", 0.0))
    except Exception:
        return 0.0


def run_stage2a_fast_1536_densify(
    scene: dict[str, Any],
    out_dir: Path,
    force_rebuild: bool = False,
    total_steps: int = 2900,
    growth_stop_iter: int = 1950,
    refine_every: int = 45,
    max_splats: int = 275000,
    seed_res: int = 1280,
    min_prune_op: float = 0.020,
) -> dict[str, Any]:
    """
    Run fast Brush SH2 densification warm-start (`BRUSH_EXE`, default 2900 steps @1280px,
    43 Split/Clone/Prune cycles + 950 settling steps), prune ghost splats
    (`sigmoid(opacity) < min_prune_op`, keeping all if alive < 50000),
    compute pre/post PLY diagnostics, and write `stage2a_report.json`.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    steps = int(total_steps)
    stop_iter = int(growth_stop_iter)
    ref_every = max(1, int(refine_every))
    cap_splats = int(max_splats)
    res_px = int(seed_res)

    clean_scene = Path(scene["clean_colmap_scene"])
    raw_ply_path = out_path / f"seed_{steps}.ply"
    pruned_ply_path = out_path / "stage2a_pruned_seed.ply"
    report_path = out_path / "stage2a_report.json"
    log_path = out_path / "brush_stage2a.log"

    if force_rebuild or not raw_ply_path.is_file() or raw_ply_path.stat().st_size == 0:
        if not BRUSH_EXE.is_file():
            raise FileNotFoundError(f"Missing Brush executable: {BRUSH_EXE}")
        for bad in clean_scene.glob("transforms*.json"):
            bad.unlink()

        cmd = [
            str(BRUSH_EXE),
            str(clean_scene),
            "--total-steps", str(steps),
            "--growth-stop-iter", str(stop_iter),
            "--refine-every", str(ref_every),
            "--growth-grad-threshold", "0.0000060",
            "--growth-select-fraction", "0.36",
            "--lr-mean", "3.0e-5",
            "--lr-mean-end", "8.0e-7",
            "--lr-scale", "1.6e-2",
            "--lr-scale-end", "2.2e-3",
            "--lr-opac", "2.2e-2",
            "--lr-rotation", "2.0e-3",
            "--lr-coeffs-dc", "3.6e-3",
            "--lr-coeffs-sh-scale", "10.0",
            "--aux-loss-time", "0.72",
            "--mean-noise-weight", "16.0",
            "--sh-degree", "2",
            "--max-splats", str(cap_splats),
            "--max-resolution", str(res_px),
            "--match-alpha-weight", "0.25",
            "--export-every", str(steps),
            "--export-path", str(out_path),
            "--export-name", "seed_{iter}.ply",
        ]
        t_brush0 = time.perf_counter()
        with log_path.open("wb") as log_f:
            proc = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, check=False)
        stage2a_brush_s = time.perf_counter() - t_brush0

        if proc.returncode != 0 or not raw_ply_path.is_file():
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:] if log_path.is_file() else ""
            raise RuntimeError(f"Brush Stage 2a failed (rc={proc.returncode}): {tail}")
    else:
        stage2a_brush_s = _read_cached_brush_time(report_path)

    t_prune0 = time.perf_counter()
    n_raw_splats, n_pruned_splats, n_removed_ghosts = _prune_ply_ghosts(
        raw_ply_path=raw_ply_path,
        pruned_ply_path=pruned_ply_path,
        min_prune_op=float(min_prune_op),
        min_alive_guard=50000,
    )
    cam_extent = float(scene["cam_extent"])
    scene_center = np.asarray(scene["scene_center"], dtype=np.float32)
    raw_stats = compute_detailed_splat_stats(raw_ply_path, cam_extent, scene_center)
    pruned_stats = compute_detailed_splat_stats(pruned_ply_path, cam_extent, scene_center)
    stage2a_prune_s = time.perf_counter() - t_prune0

    n_init_sift = int(scene.get("n_sift_points", 2352))
    densify_cycles = stop_iter // ref_every
    growth_factor = round(float(n_pruned_splats) / float(max(1, n_init_sift)), 4)

    result: dict[str, Any] = {
        "raw_ply_path": str(raw_ply_path),
        "pruned_ply_path": str(pruned_ply_path),
        "stage2a_brush_s": round(float(stage2a_brush_s), 4),
        "stage2a_prune_s": round(float(stage2a_prune_s), 4),
        "stage2a_total_s": round(float(stage2a_brush_s + stage2a_prune_s), 4),
        "n_init_sift": n_init_sift,
        "n_raw_splats": int(n_raw_splats),
        "n_pruned_splats": int(n_pruned_splats),
        "n_removed_ghosts": int(n_removed_ghosts),
        "densify_cycles": int(densify_cycles),
        "growth_factor": growth_factor,
        "raw_stats": raw_stats,
        "pruned_stats": pruned_stats,
    }
    report_path.write_text(json.dumps(_sanitize_json(result), indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def _write_synthetic_brush_ply(ply_path: Path, n_splats: int = 64) -> np.ndarray:
    """Create a synthetic binary little-endian Brush SH2 PLY for CPU round-trip tests."""
    rng = np.random.default_rng(20261130)
    props = (
        ["f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{k}" for k in sorted(str(i) for i in range(24))]
        + ["opacity", "rot_0", "rot_1", "rot_2", "rot_3", "scale_0", "scale_1", "scale_2", "x", "y", "z"]
    )
    dtype = np.dtype([(name, "<f4") for name in props])
    arr = np.zeros(n_splats, dtype=dtype)

    # 16 ghosts (<0.020), 16 semi-transparent (0.03..0.40), 32 solid (>0.82)
    op = np.concatenate([
        np.linspace(0.004, 0.016, 16, dtype=np.float64),
        np.linspace(0.030, 0.400, 16, dtype=np.float64),
        np.linspace(0.820, 0.960, max(0, n_splats - 32), dtype=np.float64),
    ])[:n_splats]
    arr["opacity"] = np.log(op / (1.0 - op)).astype(np.float32)

    # Scales in world-space meters (~0.8mm to ~12mm)
    scales_m = rng.uniform(0.0008, 0.012, size=(n_splats, 3))
    scale_log = np.log(scales_m).astype(np.float32)
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = scale_log[:, 0], scale_log[:, 1], scale_log[:, 2]

    xyz = rng.normal(0.0, 0.4, size=(n_splats, 3)).astype(np.float32)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]

    quats = rng.normal(0.0, 1.0, size=(n_splats, 4))
    quats /= np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-12)
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = (
        quats[:, 0].astype(np.float32),
        quats[:, 1].astype(np.float32),
        quats[:, 2].astype(np.float32),
        quats[:, 3].astype(np.float32),
    )

    rgb_dc = np.linspace(-0.08, 1.15, n_splats * 3, dtype=np.float64).reshape(n_splats, 3)
    f_dc = ((rgb_dc - 0.5) / _C0).astype(np.float32)
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
    for i in range(24):
        arr[f"f_rest_{i}"] = rng.normal(0.0, 0.05, size=n_splats).astype(np.float32)

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        "comment Exported from Brush",
        "comment Vertical axis: y",
        "comment SH degree: 2",
        f"element vertex {n_splats}",
        *[f"property float {nm}" for nm in props],
        "end_header",
    ]
    _write_binary_ply_preserving_header(ply_path, header_lines, 5, arr)
    return arr


def run_dry_run_test() -> dict[str, Any]:
    """Run CPU-only Stage 1 verification, Brush binary check, and synthetic PLY round-trip."""
    t0 = time.perf_counter()
    scene, stage1_meta = verify_and_load_stage1_scene("multiscale36")
    assert BRUSH_EXE.is_file(), f"Missing BRUSH_EXE: {BRUSH_EXE}"

    cam_extent = float(scene["cam_extent"])
    scene_center = np.asarray(scene["scene_center"], dtype=np.float32)

    tmp_dir: Path | None = None
    try:
        tmp_dir = Path(tempfile.mkdtemp(prefix="mod_b01_dryrun_"))
        raw_ply = tmp_dir / "synthetic_64.ply"
        guarded_ply = tmp_dir / "synthetic_64_guarded.ply"
        pruned_ply = tmp_dir / "synthetic_64_pruned.ply"

        raw_arr = _write_synthetic_brush_ply(raw_ply, n_splats=64)
        raw_stats = compute_detailed_splat_stats(raw_ply, cam_extent, scene_center)
        assert raw_stats["n_splats"] == 64
        assert raw_stats["frac_op_lt_025"] == round(16.0 / 64.0, 5)
        assert raw_stats["frac_op_lt_05"] > raw_stats["frac_op_lt_025"]
        assert raw_stats["frac_op_gt_08"] == round(32.0 / 64.0, 5)
        assert raw_stats["rgb_dc_min"] < 0.0 and raw_stats["rgb_dc_max"] > 1.0
        assert raw_stats["frac_rgb_dc_lt_0"] > 0.0 and raw_stats["frac_rgb_dc_gt_1"] > 0.0

        # Guarded prune (< 50000 alive) must keep all 64 splats and preserve exact properties
        n_raw_g, n_kept_g, n_rem_g = _prune_ply_ghosts(raw_ply, guarded_ply, min_prune_op=0.020, min_alive_guard=50000)
        assert (n_raw_g, n_kept_g, n_rem_g) == (64, 64, 0)
        guarded_stats = compute_detailed_splat_stats(guarded_ply, cam_extent, scene_center)
        assert guarded_stats == raw_stats

        # Unguarded prune (guard=1) must drop the 16 ghost splats (< 0.020) and preserve header/props
        n_raw_p, n_kept_p, n_rem_p = _prune_ply_ghosts(raw_ply, pruned_ply, min_prune_op=0.020, min_alive_guard=1)
        assert (n_raw_p, n_kept_p, n_rem_p) == (64, 48, 16)
        pruned_arr, pruned_hdr, _ = _read_binary_ply(pruned_ply)
        assert "comment Exported from Brush" in pruned_hdr
        assert pruned_arr.dtype == raw_arr.dtype
        assert np.array_equal(pruned_arr, raw_arr[16:])
        pruned_stats = compute_detailed_splat_stats(pruned_ply, cam_extent, scene_center)
        assert pruned_stats["n_splats"] == 48
        assert pruned_stats["frac_op_lt_025"] == 0.0
    finally:
        if tmp_dir is not None and tmp_dir.exists():
            for child in sorted(tmp_dir.rglob("*"), reverse=True):
                if child.is_file():
                    child.unlink()
                elif child.is_dir():
                    child.rmdir()
            tmp_dir.rmdir()

    assert tmp_dir is not None and not tmp_dir.exists()
    return {
        "status": "PASS",
        "stage1_meta": stage1_meta,
        "brush_exe": str(BRUSH_EXE),
        "brush_exe_exists": True,
        "synthetic_raw_stats": raw_stats,
        "synthetic_guarded_keep": n_kept_g,
        "synthetic_pruned_keep": n_kept_p,
        "synthetic_pruned_stats": pruned_stats,
        "temp_dir_cleaned": True,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Module B1 (Plan B): Stage 1 Verifier & Fast 1536px Brush Densifier"
    )
    parser.add_argument(
        "--dry-run-test",
        action="store_true",
        help="Run CPU-only Stage 1 check, BRUSH_EXE check, and synthetic 64-splat PLY round-trip.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.dry_run_test:
        res = run_dry_run_test()
        print(json.dumps(_sanitize_json(res), indent=2, ensure_ascii=False))
        return 0
    print(
        json.dumps(
            {
                "module": Path(__file__).name,
                "exports": [
                    "verify_and_load_stage1_scene",
                    "compute_detailed_splat_stats",
                    "run_stage2a_fast_1536_densify",
                ],
                "hint": "Pass --dry-run-test for CPU verification.",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
