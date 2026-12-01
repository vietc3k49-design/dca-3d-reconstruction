#!/usr/bin/env python3
"""
Module B05: Close-up Sharpness Poster, 3D Parts + Convergence Poster, and Master Benchmark Report.

Outputs inside `WORK_DIR`:
  1. `planB_closeup_sharpness_poster.png` (4x6 comparison poster @1024px bg=0.12)
  2. `planB_3d_parts_and_convergence_poster.png` (FastSAM-S + YOLO11n-seg 3D parts + V5 curves + 4-way bars)
  3. `planB_master_report.json` (Full timing, V5 telemetry, geometry, 3D parts, QA, & benchmark deltas)
"""

from __future__ import annotations

import argparse
import gc
import importlib
import importlib.util
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np


WORK_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_planB_v5_1536_parts")
V3_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\stage2_v3_bregman_abpg_v5")

OLD36_PLY = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\gs_out\s3_dca_splats_4400.ply"
)
V3_HYBRID_PLY = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage2_v3_bregman_abpg_v5\out_v3_hybrid\eastern_v3_hybrid.ply"
)
PURE_DCA_REPORT = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_yolo_dca_3dgs\stage4_dca_phase2\outputs\yolo11n_seg_phase2\stage4_phase2_report.json"
)
PURE_DCA_STAGE5_QA_REPORT = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_yolo_dca_3dgs\stage5_3stage_viewer\outputs\yolo11n_seg_3stage\stage5_viewer_qa_report.json"
)
V3_SUMMARY_JSON = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage2_v3_bregman_abpg_v5\ab_v3_comparison_summary.json"
)

CLOSEUP_VIEW_SPECS: tuple[tuple[str, str], ...] = (
    ("view_022_close_face_el+06_az275.png", "Front Face Macro"),
    ("view_027_close_face_el+14_az145.png", "Back Hair/Cape Macro"),
    ("view_029_close_plum_el+18_az290.png", "Plum Blossoms Macro"),
    ("view_032_close_table_el+44_az275.png", "Carved Table Macro"),
)

PARTS_VIEW_SPECS: tuple[tuple[str, str], ...] = (
    ("view_009_full_mid_el+12_az270.png", "Front (view_009)"),
    ("view_005_full_mid_el+12_az150.png", "Back (view_005)"),
    ("view_003_full_mid_el+12_az090.png", "Side (view_003)"),
    ("view_022_close_face_el+06_az275.png", "Face Close-up (view_022)"),
)

DARK_BG = "#0b0f17"
PANEL_BG = "#111827"


def _to_float(val: Any, default: float = 0.0) -> float:
    """Safely coerce value to finite float, falling back to `default`."""
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _pick_float(d: dict[str, Any] | None, keys: tuple[str, ...], default: float = 0.0) -> float:
    """Return the first finite float found in `d` among `keys`."""
    if not isinstance(d, dict):
        return default
    for k in keys:
        if k in d and d[k] is not None and not isinstance(d[k], bool):
            try:
                f = float(d[k])
                if math.isfinite(f):
                    return f
            except (TypeError, ValueError):
                continue
    return default


def _pick_int(d: dict[str, Any] | None, keys: tuple[str, ...], default: int = 0) -> int:
    """Return the first valid int found in `d` among `keys`."""
    if not isinstance(d, dict):
        return default
    for k in keys:
        if k in d and d[k] is not None and not isinstance(d[k], bool):
            try:
                return int(d[k])
            except (TypeError, ValueError):
                continue
    return default


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy/Path objects and non-finite floats for strict JSON output."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        f = float(obj)
        return round(f, 6) if math.isfinite(f) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    """Read JSON dict from `path`, returning `{}` when missing or invalid."""
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _clear_cuda() -> None:
    """Release temporary GPU allocations cleanly between sequential model renders."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _load_v3_engine_cls() -> Any:
    """Import `FastGpuQP2BregmanSh2Engine` from `V3_DIR/mod_02_nvrtc_bregman_sh2_engine.py`."""
    if str(V3_DIR) not in sys.path:
        sys.path.insert(0, str(V3_DIR))
    mod = importlib.import_module("mod_02_nvrtc_bregman_sh2_engine")
    return mod.FastGpuQP2BregmanSh2Engine


def _load_ply_tensors_fallback(ply_path: Path, scene: dict[str, Any], device: Any) -> tuple[Any, Any]:
    """Fallback world-space binary little-endian PLY loader -> `(params [N,13], sh_rest [N,8,3])`."""
    import torch

    type_map = {
        "float": "<f4",
        "float32": "<f4",
        "double": "<f8",
        "float64": "<f8",
        "uchar": "u1",
        "uint8": "u1",
        "int": "<i4",
        "int32": "<i4",
    }
    with Path(ply_path).open("rb") as f:
        props: list[str] = []
        dtypes: list[tuple[str, str]] = []
        n_verts = 0
        fmt = "binary_little_endian"
        while True:
            raw = f.readline()
            if not raw:
                raise EOFError(f"Unexpected EOF in PLY header: {ply_path}")
            ln = raw.decode("ascii", errors="replace").strip()
            if ln.startswith("format "):
                fmt = ln.split()[1]
            elif ln.startswith("element vertex "):
                n_verts = int(ln.split()[2])
            elif ln.startswith("property "):
                toks = ln.split()
                if len(toks) >= 3 and toks[1] != "list":
                    ptype, pname = toks[1], toks[2]
                    if ptype not in type_map:
                        raise ValueError(f"Unsupported PLY property type '{ptype}' in {ply_path}")
                    props.append(pname)
                    dtypes.append((pname, type_map[ptype]))
            elif ln == "end_header":
                break
        if fmt != "binary_little_endian":
            raise ValueError(f"Unsupported PLY format '{fmt}' in {ply_path}")
        arr = np.fromfile(f, dtype=np.dtype(dtypes), count=n_verts).copy()

    n = int(len(arr))
    sc = np.asarray(scene["scene_center"], dtype=np.float32).reshape(1, 3)
    ext = max(float(scene["cam_extent"]), 1e-6)
    c0 = 0.28209479177387814

    p_np = np.zeros((n, 13), dtype=np.float32)
    p_np[:, 0:3] = (np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32) - sc) / ext
    p_np[:, 3:6] = np.column_stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]]).astype(np.float32) - math.log(ext)

    q = np.column_stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]]).astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    q *= np.where(q[:, 0:1] < 0.0, -1.0, 1.0)
    sin_half = np.linalg.norm(q[:, 1:4], axis=1, keepdims=True)
    ang = 2.0 * np.arctan2(sin_half, np.clip(q[:, 0:1], -1.0, 1.0))
    axis = q[:, 1:4] / np.maximum(sin_half, 1e-12)
    p_np[:, 6:9] = np.where(sin_half > 1e-8, axis * ang, 2.0 * q[:, 1:4]).astype(np.float32)

    p_np[:, 9] = np.clip(arr["opacity"].astype(np.float32), -11.0, 11.0)
    f_dc_np = np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).astype(np.float32)
    p_np[:, 10:13] = np.clip(0.5 + c0 * f_dc_np, -2.5, 3.5)

    sh_np = np.zeros((n, 8, 3), dtype=np.float32)
    n_rest = sum(1 for pr in props if pr.startswith("f_rest_"))
    if n_rest >= 3:
        n_coeffs = n_rest // 3
        k_lim = min(8, n_coeffs)
        for ch in range(3):
            for k in range(k_lim):
                fname = f"f_rest_{ch * n_coeffs + k}"
                if fname in arr.dtype.names:
                    sh_np[:, k, ch] = arr[fname].astype(np.float32)

    return torch.from_numpy(p_np).to(device), torch.from_numpy(sh_np).to(device)


def _load_ply_to_norm(ply_path: Path, scene: dict[str, Any], device: Any) -> tuple[Any, Any]:
    """Load PLY using sibling `mod_b02_v5_qp2_1536_solver.load_ply_to_norm_tensors` when present."""
    if str(WORK_DIR) not in sys.path:
        sys.path.insert(0, str(WORK_DIR))
    mod_b02_path = WORK_DIR / "mod_b02_v5_qp2_1536_solver.py"
    if mod_b02_path.is_file():
        try:
            mod_b02 = importlib.import_module("mod_b02_v5_qp2_1536_solver")
            if hasattr(mod_b02, "load_ply_to_norm_tensors"):
                return mod_b02.load_ply_to_norm_tensors(ply_path, scene, device)
        except Exception:
            pass
    return _load_ply_tensors_fallback(ply_path, scene, device)


def _resolve_view_indices(scene: dict[str, Any], specs: tuple[tuple[str, str], ...]) -> list[tuple[int, str, str]]:
    """Resolve `(scene_idx, view_name, display_label)` from exact name or prefix fallback."""
    names = [str(n) for n in scene["names"]]
    resolved: list[tuple[int, str, str]] = []
    used: set[int] = set()
    for target_name, label in specs:
        idx = names.index(target_name) if target_name in names else -1
        if idx < 0:
            prefix = target_name.split("_", 2)
            key = f"{prefix[0]}_{prefix[1]}" if len(prefix) >= 2 else target_name
            for cand_i, cand_name in enumerate(names):
                if cand_i not in used and key in cand_name:
                    idx = cand_i
                    break
        if idx < 0:
            raise KeyError(f"View '{target_name}' not found in scene['names'] ({len(names)} views)")
        used.add(idx)
        resolved.append((idx, names[idx], label))
    return resolved


def _load_gt_1024_composite(img_path: Path, eval_res: int, bg_rgb: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load GT RGBA PNG, area-downsample premultiplied RGBA to `eval_res`, composite over `bg_rgb`."""
    im = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(f"Missing GT image: {img_path}")
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGRA)
    elif im.shape[2] == 3:
        alpha_full = np.full(im.shape[:2] + (1,), 255, dtype=np.uint8)
        im = np.concatenate([im, alpha_full], axis=2)
    rgba = cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA).astype(np.float32) * (1.0 / 255.0)
    if rgba.shape[0] != eval_res or rgba.shape[1] != eval_res:
        pre = rgba[:, :, :3] * rgba[:, :, 3:4]
        pre_s = cv2.resize(pre, (eval_res, eval_res), interpolation=cv2.INTER_AREA)
        a_s = np.clip(cv2.resize(rgba[:, :, 3], (eval_res, eval_res), interpolation=cv2.INTER_AREA), 0.0, 1.0)
        bg_arr = np.asarray(bg_rgb, dtype=np.float32).reshape(1, 1, 3)
        comp = np.clip(pre_s + (1.0 - a_s[:, :, None]) * bg_arr, 0.0, 1.0)
    else:
        a_s = np.clip(rgba[:, :, 3], 0.0, 1.0)
        bg_arr = np.asarray(bg_rgb, dtype=np.float32).reshape(1, 1, 3)
        comp = np.clip(rgba[:, :, :3] * a_s[:, :, None] + (1.0 - a_s[:, :, None]) * bg_arr, 0.0, 1.0)
    u8 = np.clip(np.rint(comp * 255.0), 0, 255).astype(np.uint8)
    return comp.astype(np.float32), a_s.astype(np.float32), u8


def _compute_grad_energy_and_ten(comp_f32: np.ndarray, fg_mask: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[np.ndarray, float]:
    """Compute Sobel Tenengrad map `[H,W]` and foreground bbox mean Tenengrad."""
    lum = 0.299 * comp_f32[:, :, 0] + 0.587 * comp_f32[:, :, 1] + 0.114 * comp_f32[:, :, 2]
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    grad_map = gx * gx + gy * gy
    y0, y1, x0, x1 = bbox
    m_bb = fg_mask[y0:y1, x0:x1]
    ten_val = float(grad_map[y0:y1, x0:x1][m_bb].mean()) if np.any(m_bb) else 0.0
    return grad_map, ten_val


def _compute_25x_zoom_roi(
    gt_u8: np.ndarray,
    gt_alpha: np.ndarray,
    grad_map: np.ndarray | None,
) -> tuple[int, int, int, int]:
    """Compute 40% (`2.5x` zoom) square ROI centered on sharpest foreground detail."""
    h, w = gt_u8.shape[:2]
    side = min(min(h, w), max(64, int(round(0.40 * min(h, w)))))
    fg = gt_alpha > 0.15
    ys, xs = np.where(fg)
    if len(xs) < 64:
        cx, cy = w // 2, h // 2
    else:
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        cx, cy = int(np.median(xs)), int(np.median(ys))
        if grad_map is not None:
            ge = grad_map * fg.astype(np.float32)
            half = side // 2
            best_score = -1.0
            for cand_y in range(max(half, y_min), min(h - half + 1, y_max + 1), 16):
                for cand_x in range(max(half, x_min), min(w - half + 1, x_max + 1), 16):
                    sc = float(ge[cand_y - half : cand_y + half, cand_x - half : cand_x + half].sum())
                    if sc > best_score:
                        best_score = sc
                        cx, cy = cand_x, cand_y
    half = side // 2
    rx0 = max(0, min(w - side, cx - half))
    ry0 = max(0, min(h - side, cy - half))
    return rx0, ry0, rx0 + side, ry0 + side


def _extract_model_header_time(eval_dicts: dict[str, Any] | None, key: str, default_s: float | None = None) -> str:
    """Format model timing badge for column headers."""
    if isinstance(eval_dicts, dict):
        sub = eval_dicts.get(key)
        if isinstance(sub, dict):
            t_v = _pick_float(sub, ("wall_seconds", "time_s", "core_compute_s", "stage2a_total_s", "total_s"), -1.0)
            if t_v > 0.0:
                return f"{t_v:.1f}s"
        top_t = _pick_float(eval_dicts, (f"{key}_time_s", f"{key}_s"), -1.0)
        if top_t > 0.0:
            return f"{top_t:.1f}s"
    return f"{default_s:.1f}s" if default_s is not None else ""


def _assemble_closeup_poster(
    rows_data: list[dict[str, Any]],
    model_headers: dict[str, str],
    out_png: Path,
    eval_res: int = 1024,
) -> Path:
    """Assemble 4-row x 6-column dark-mode sharpness poster from rendered RGB uint8 arrays."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(26.0, 17.5), dpi=160, facecolor=DARK_BG)
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(
        len(rows_data),
        6,
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.0, 1.0, 2.35]},
    )
    if len(rows_data) == 1:
        axes = np.expand_dims(axes, axis=0)

    col_specs = [
        ("old36", f"Old 36 ({model_headers.get('old36', '503.7s')})", "#fbbf24"),
        ("v3_hybrid", f"v3 Hybrid @1024 ({model_headers.get('v3_hybrid', '318.2s')})", "#38bdf8"),
        ("stage2a", f"Plan B Seed ({model_headers.get('stage2a', 'Stage 2a')})", "#a78bfa"),
        ("planB", f"Plan B Final ({model_headers.get('planB', 'V5 @1536')})", "#34d399"),
    ]

    for r_idx, row in enumerate(rows_data):
        gt_u8 = row["gt_u8"]
        gt_a = row["gt_alpha"]
        grad_map = row.get("gt_grad_map")
        rx0, ry0, rx1, ry1 = _compute_25x_zoom_roi(gt_u8, gt_a, grad_map)
        row["zoom_roi"] = [rx0, ry0, rx1, ry1]

        ax_gt = axes[r_idx, 0]
        ax_gt.imshow(gt_u8)
        ax_gt.set_title(
            f"GT: {row['label']}\n{row['view_name']} | Ten {row['gt_ten']:.4f}",
            color="#e2e8f0",
            fontsize=8.3,
            fontweight="bold",
        )
        ax_gt.axis("off")

        for c_off, (m_key, m_hdr, col_hex) in enumerate(col_specs, start=1):
            m = row["models"][m_key]
            ax = axes[r_idx, c_off]
            ax.imshow(m["rgb_u8"])
            ax.set_title(
                f"{m_hdr}\nPSNR {m['psnr_db']:.2f} | BB {m['bbox_psnr_db']:.2f} dB | Ten {m['tenengrad_pct']:.1f}%",
                color=col_hex,
                fontsize=8.3,
                fontweight="bold",
            )
            ax.axis("off")

        v3_m = row["models"]["v3_hybrid"]
        pb_m = row["models"]["planB"]
        z_gt = cv2.resize(gt_u8[ry0:ry1, rx0:rx1], (340, 340), interpolation=cv2.INTER_LINEAR)
        z_v3 = cv2.resize(v3_m["rgb_u8"][ry0:ry1, rx0:rx1], (340, 340), interpolation=cv2.INTER_LINEAR)
        z_pb = cv2.resize(pb_m["rgb_u8"][ry0:ry1, rx0:rx1], (340, 340), interpolation=cv2.INTER_LINEAR)
        div = np.full((340, 6, 3), 20, dtype=np.uint8)
        zoom_strip = np.concatenate([z_gt, div, z_v3, div, z_pb], axis=1)

        d_psnr = pb_m["psnr_db"] - v3_m["psnr_db"]
        d_bb = pb_m["bbox_psnr_db"] - v3_m["bbox_psnr_db"]
        d_ten = pb_m["tenengrad_pct"] - v3_m["tenengrad_pct"]

        ax_z = axes[r_idx, 5]
        ax_z.imshow(zoom_strip)
        ax_z.set_title(
            f"2.5x Zoom: GT  |  v3 Hybrid  |  Plan B Final\n"
            f"Plan B vs v3: {d_psnr:+.2f} dB | BB {d_bb:+.2f} dB | Ten {d_ten:+.1f}%",
            color="#fff6d6",
            fontsize=8.3,
            fontweight="bold",
        )
        ax_z.axis("off")

    fig.suptitle(
        f"Eastern Swordsman Plan B (V5 + ABPG-g + Bregman-KL @1536 -> eval @{eval_res}px, bg=0.12) — Close-up Sharpness Poster",
        color="#fff6d6",
        fontsize=14.0,
        fontweight="bold",
        y=0.988,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.964))
    canvas.draw()
    fig.savefig(out_png, facecolor=DARK_BG, dpi=160)
    return out_png


def render_planB_closeup_sharpness_poster(
    scene: dict[str, Any],
    old36_ply: Path | str,
    v3_hybrid_ply: Path | str,
    stage2a_ply: Path | str,
    planB_ply: Path | str,
    eval_dicts: dict[str, Any] | None,
    out_png: Path | str,
) -> dict[str, Any]:
    """
    Sequentially load 1 model at a time onto GPU, render 4 critical macro views at 1024x1024
    (`bg=(0.12, 0.12, 0.12)`) matching `evaluate_ply_36views_1024` intrinsics, and assemble
    `planB_closeup_sharpness_poster.png` (4x6 dark-mode layout + 2.5x zoom crops).
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for render_planB_closeup_sharpness_poster")

    t0 = time.perf_counter()
    eval_res = 1024
    bg_val = 0.12
    bg_rgb = (bg_val, bg_val, bg_val)
    device = torch.device("cuda")

    resolved_views = _resolve_view_indices(scene, CLOSEUP_VIEW_SPECS)
    view_idxs = [v[0] for v in resolved_views]
    images_dir = Path(scene["images_dir"])
    full_w = max(int(scene["W"]), 1)
    k_scale = float(eval_res) / float(full_w)

    cR_all = torch.as_tensor(np.asarray(scene["R"], dtype=np.float32)[view_idxs], device=device)
    cC_all = torch.as_tensor(np.asarray(scene["C"], dtype=np.float32)[view_idxs], device=device)
    cK_all = torch.as_tensor(np.asarray(scene["K_1536"], dtype=np.float32)[view_idxs] * k_scale, device=device)

    gt_records: list[dict[str, Any]] = []
    for _, vname, vlabel in resolved_views:
        gt_comp, gt_a, gt_u8 = _load_gt_1024_composite(images_dir / vname, eval_res, bg_rgb)
        fg = gt_a > 0.15
        ys, xs = np.where(fg)
        if len(xs) > 0 and len(ys) > 0:
            bbox = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
        else:
            bbox = (0, eval_res, 0, eval_res)
        grad_map, gt_ten = _compute_grad_energy_and_ten(gt_comp, fg, bbox)
        gt_records.append(
            {
                "view_name": vname,
                "label": vlabel,
                "gt_comp": gt_comp,
                "gt_alpha": gt_a,
                "gt_u8": gt_u8,
                "fg": fg,
                "bbox": bbox,
                "gt_ten": gt_ten,
                "gt_grad_map": grad_map,
            }
        )

    engine_cls = _load_v3_engine_cls()
    engine = engine_cls(cu_path=V3_DIR / "gpu_qp2_v3_kernels.cu")

    model_paths: list[tuple[str, Path]] = [
        ("old36", Path(old36_ply)),
        ("v3_hybrid", Path(v3_hybrid_ply)),
        ("stage2a", Path(stage2a_ply)),
        ("planB", Path(planB_ply)),
    ]
    rendered_per_model: dict[str, list[dict[str, Any]]] = {}

    for m_key, ply_path in model_paths:
        if not ply_path.is_file():
            raise FileNotFoundError(f"Missing PLY for '{m_key}': {ply_path}")
        print(f"[B05 Poster] Sequential GPU render @1024px: {m_key} ({ply_path.name})...", flush=True)
        params, sh_rest = _load_ply_to_norm(ply_path, scene, device)
        pred_imgs: list[np.ndarray] = []
        # Micro-batch 2 views at a time so 6 GB VRAM stays well under headroom
        for s in range(0, len(view_idxs), 2):
            e = min(s + 2, len(view_idxs))
            out_img, out_T = engine.render_views(
                params,
                sh_rest,
                cR_all[s:e],
                cC_all[s:e],
                cK_all[s:e],
                eval_res,
                eval_res,
                bg_rgb=bg_rgb,
                use_sh=True,
            )
            clamped = torch.clamp(out_img, 0.0, 1.0).detach().cpu().numpy()
            for bi in range(e - s):
                pred_imgs.append(clamped[bi])
            del out_img, out_T, clamped

        del params, sh_rest
        _clear_cuda()

        m_rows: list[dict[str, Any]] = []
        for idx_v, pred_f32 in enumerate(pred_imgs):
            rec = gt_records[idx_v]
            gt_comp = rec["gt_comp"]
            y0, y1, x0, x1 = rec["bbox"]
            mse_full = float(np.mean((pred_f32 - gt_comp) ** 2))
            psnr_db = -10.0 * math.log10(max(mse_full, 1e-10))
            mse_bb = float(np.mean((pred_f32[y0:y1, x0:x1] - gt_comp[y0:y1, x0:x1]) ** 2))
            bb_psnr_db = -10.0 * math.log10(max(mse_bb, 1e-10))
            _, ten_p = _compute_grad_energy_and_ten(pred_f32, rec["fg"], rec["bbox"])
            ten_pct = 100.0 * ten_p / max(rec["gt_ten"], 1e-12)
            pred_u8 = np.clip(np.rint(pred_f32 * 255.0), 0, 255).astype(np.uint8)
            m_rows.append(
                {
                    "psnr_db": round(psnr_db, 3),
                    "bbox_psnr_db": round(bb_psnr_db, 3),
                    "tenengrad_pred": round(ten_p, 6),
                    "tenengrad_pct": round(ten_pct, 1),
                    "rgb_u8": pred_u8,
                }
            )
        rendered_per_model[m_key] = m_rows

    del engine, cR_all, cC_all, cK_all
    _clear_cuda()

    rows_data: list[dict[str, Any]] = []
    for idx_v, rec in enumerate(gt_records):
        rows_data.append(
            {
                "view_name": rec["view_name"],
                "label": rec["label"],
                "gt_u8": rec["gt_u8"],
                "gt_alpha": rec["gt_alpha"],
                "gt_ten": rec["gt_ten"],
                "gt_grad_map": rec["gt_grad_map"],
                "models": {m_key: rendered_per_model[m_key][idx_v] for m_key, _ in model_paths},
            }
        )

    v3_ref = _read_json_if_exists(V3_SUMMARY_JSON)
    old_def = _pick_float((v3_ref.get("references") or {}).get("old_hardcoded_36"), ("wall_seconds",), 503.74)
    v3_def = _pick_float(v3_ref.get("v3_hybrid"), ("wall_seconds",), 318.25)

    model_headers = {
        "old36": _extract_model_header_time(eval_dicts, "old36", old_def),
        "v3_hybrid": _extract_model_header_time(eval_dicts, "v3_hybrid", v3_def),
        "stage2a": _extract_model_header_time(eval_dicts, "stage2a", None) or "Stage 2a",
        "planB": _extract_model_header_time(eval_dicts, "planB", None) or "V5 @1536",
    }

    out_path = Path(out_png)
    _assemble_closeup_poster(rows_data, model_headers, out_path, eval_res=eval_res)

    summary_views = [
        {
            "label": r["label"],
            "view_name": r["view_name"],
            "zoom_roi": r.get("zoom_roi"),
            **{
                f"{mk}_psnr_db": r["models"][mk]["psnr_db"]
                for mk in ("old36", "v3_hybrid", "stage2a", "planB")
            },
            **{
                f"{mk}_bbox_psnr_db": r["models"][mk]["bbox_psnr_db"]
                for mk in ("old36", "v3_hybrid", "stage2a", "planB")
            },
            **{
                f"{mk}_ten_pct": r["models"][mk]["tenengrad_pct"]
                for mk in ("old36", "v3_hybrid", "stage2a", "planB")
            },
        }
        for r in rows_data
    ]

    elapsed_s = round(time.perf_counter() - t0, 3)
    return {
        "poster_png": str(out_path),
        "eval_res": eval_res,
        "bg": bg_val,
        "elapsed_s": elapsed_s,
        "views": summary_views,
    }


def _normalize_palette_f32(palette_raw: np.ndarray | None) -> np.ndarray:
    """Normalize palette array to shape `[P, 3]` float32 in `[0, 1]`."""
    if palette_raw is None or palette_raw.size == 0:
        return np.array(
            [
                [0.45, 0.48, 0.54],
                [0.22, 0.71, 1.00],
                [1.00, 0.56, 0.22],
                [0.20, 0.85, 0.55],
                [0.85, 0.35, 0.90],
                [0.98, 0.80, 0.20],
            ],
            dtype=np.float32,
        )
    pal = np.asarray(palette_raw, dtype=np.float32)
    if pal.ndim == 1:
        pal = pal.reshape(-1, 3)
    if pal.max() > 1.5:
        pal = pal / 255.0
    return np.clip(pal[:, :3], 0.0, 1.0).astype(np.float32)


def _decode_json_scalar(val: Any) -> Any:
    """Decode JSON stored inside a `.npz` 0-D scalar / bytes / string entry."""
    if val is None:
        return None
    if isinstance(val, np.ndarray):
        if val.ndim == 0:
            val = val.item()
        elif val.size == 1:
            val = val.reshape(-1)[0]
    if isinstance(val, bytes):
        val = val.decode("utf-8", errors="replace")
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return json.loads(s)
        except Exception:
            return None
    return val


def _map_ids_to_colors(
    ids: np.ndarray,
    palette_f32: np.ndarray,
    meta_obj: Any = None,
) -> np.ndarray:
    """Map integer part/instance IDs `[N]` (1-based `OBJECT_PALETTE_RGB` convention) to RGB `[N, 3]` float32."""
    ids_i = np.asarray(ids, dtype=np.int64).reshape(-1)
    p = max(1, len(palette_f32))
    out = np.tile(np.array([0.45, 0.48, 0.54], dtype=np.float32), (len(ids_i), 1))

    pos_mask = ids_i > 0
    if np.any(pos_mask):
        idx_1based = (ids_i[pos_mask] - 1) % p
        out[pos_mask] = palette_f32[idx_1based]

    # Honor explicit color_rgb from part metadata when provided
    items = meta_obj.get("parts") or meta_obj.get("objects") if isinstance(meta_obj, dict) else meta_obj
    if isinstance(items, list):
        for it in items:
            if not isinstance(it, dict):
                continue
            oid = _pick_int(it, ("object_id", "part_id", "id"), -1)
            col = it.get("color_rgb")
            if oid >= 0 and isinstance(col, (list, tuple)) and len(col) >= 3:
                c_arr = np.asarray(col[:3], dtype=np.float32)
                if float(c_arr.max()) > 1.5:
                    c_arr = c_arr / 255.0
                out[ids_i == oid] = np.clip(c_arr, 0.0, 1.0)
    return out.astype(np.float32)


def _extract_stage3_time_s(stage3_rep: dict[str, Any] | None) -> float:
    """Read Stage 3 wall seconds from either top-level keys or nested `timings.total_s`."""
    if not isinstance(stage3_rep, dict):
        return 0.0
    v = _pick_float(stage3_rep, ("stage3_parts_s", "elapsed_s", "total_s", "wall_s"), -1.0)
    if v >= 0.0:
        return v
    return _pick_float(stage3_rep.get("timings"), ("total_s", "elapsed_s", "wall_s"), 0.0)


def _extract_stage3_parts_npz(stage3_rep: dict[str, Any] | None) -> str:
    """Resolve parts NPZ path from `stage3_rep` top-level or nested `outputs.parts_npz`."""
    if isinstance(stage3_rep, dict):
        top = stage3_rep.get("parts_npz_path") or stage3_rep.get("parts_npz")
        if top:
            return str(top)
        outs = stage3_rep.get("outputs")
        if isinstance(outs, dict) and (outs.get("parts_npz") or outs.get("parts_npz_path")):
            return str(outs.get("parts_npz") or outs.get("parts_npz_path"))
    return str(WORK_DIR / "stage3_parts" / "planB_v5_1536_parts.npz")


def _summarize_part_meta(meta_obj: Any, ids: np.ndarray, default_tag: str) -> tuple[int, str]:
    """Extract part count and concise label summary from `part_meta_*_json` or `instance_id`."""
    ids_i = np.asarray(ids, dtype=np.int64)
    pos_ids = sorted(int(v) for v in np.unique(ids_i) if int(v) > 0)
    n_parts = len(pos_ids) if pos_ids else int(len(np.unique(ids_i)))

    labels: list[str] = []
    if isinstance(meta_obj, dict):
        items = meta_obj.get("parts") or meta_obj.get("objects") or []
        if isinstance(items, list):
            for it in items[:4]:
                if isinstance(it, dict):
                    nm = str(it.get("label") or it.get("name") or it.get("display_name") or f"P{it.get('id', '?')}")
                    labels.append(nm)
            n_parts = max(n_parts, len(items))
    elif isinstance(meta_obj, list):
        for it in meta_obj[:4]:
            if isinstance(it, dict):
                nm = str(it.get("label") or it.get("name") or it.get("display_name") or f"P{it.get('id', '?')}")
                labels.append(nm)
        n_parts = max(n_parts, len(meta_obj))

    if labels:
        suffix = ", ".join(labels) + (", ..." if n_parts > len(labels) else "")
        return n_parts, f"{default_tag}: {n_parts} parts ({suffix})"
    return n_parts, f"{default_tag}: {n_parts} 3D parts"


def _load_reference_benchmarks() -> dict[str, dict[str, float]]:
    """Read reference benchmarks from `V3_SUMMARY_JSON` and `PURE_DCA_REPORT` with fallbacks."""
    v3_sum = _read_json_if_exists(V3_SUMMARY_JSON)
    pure_rep = _read_json_if_exists(PURE_DCA_REPORT)
    pure_s5 = _read_json_if_exists(PURE_DCA_STAGE5_QA_REPORT)

    old_ref = (v3_sum.get("references") or {}).get("old_hardcoded_36") or {}
    v3_hyb = v3_sum.get("v3_hybrid") or {}
    v3_ev = v3_hyb.get("eval_1024") or {}

    pure_ov = pure_rep.get("after_phase2_overall") or {}
    pure_tm = pure_rep.get("full_pipeline_timing_s") or {}
    pure_core_s = _pick_float(pure_tm, ("total_core_compute_s",), 556.808)
    pure_s5_build_s = _pick_float(pure_s5, ("viewer_build_s",), 2.102)
    pure_total_s = pure_core_s + pure_s5_build_s

    return {
        "old36": {
            "time_s": _pick_float(old_ref, ("wall_seconds",), 503.74),
            "psnr_db": _pick_float(old_ref, ("mean_psnr_db",), 35.556),
            "bbox_psnr_db": _pick_float(old_ref, ("mean_bbox_psnr_db",), 33.037),
            "alpha_iou": _pick_float(old_ref, ("mean_alpha_iou",), 0.98855),
            "tenengrad_ratio": _pick_float(old_ref, ("tenengrad_ratio_vs_gt",), 0.9409),
            "n_splats": float(_pick_int(old_ref, ("n_splats",), 280000)),
        },
        "pure_dca": {
            "time_s": round(pure_total_s, 2),
            "core_compute_s": round(pure_core_s, 3),
            "psnr_db": _pick_float(pure_ov, ("mean_psnr_db",), 38.283),
            "bbox_psnr_db": _pick_float(pure_ov, ("mean_bbox_psnr_db",), 34.566),
            "ssim": _pick_float(pure_ov, ("mean_ssim",), 0.98576),
            "alpha_iou": _pick_float(pure_ov, ("mean_alpha_iou",), 0.97985),
            "tenengrad_ratio": _pick_float(pure_ov, ("tenengrad_ratio_vs_gt",), 0.8599),
            "n_splats": float(_pick_int(pure_ov, ("n_splats",), 185000)),
        },
        "v3_hybrid": {
            "time_s": _pick_float(v3_hyb, ("wall_seconds",), 318.248),
            "stage2a_s": _pick_float(v3_hyb, ("stage2a_seed_seconds",), 210.178),
            "stage2b_s": _pick_float(v3_hyb, ("stage2b_qp_seconds",), 108.07),
            "psnr_db": _pick_float(v3_ev, ("mean_psnr_db",), 36.88),
            "bbox_psnr_db": _pick_float(v3_ev, ("mean_bbox_psnr_db",), 34.361),
            "ssim": _pick_float(v3_ev, ("mean_ssim",), 0.9817),
            "alpha_iou": _pick_float(v3_ev, ("mean_alpha_iou",), 0.99033),
            "tenengrad_ratio": _pick_float(v3_ev, ("tenengrad_ratio_vs_gt",), 0.8724),
            "fullbody_20_psnr_db": _pick_float(v3_ev, ("fullbody_20_psnr_db",), 37.279),
            "closeup_16_psnr_db": _pick_float(v3_ev, ("closeup_16_psnr_db",), 36.381),
            "back_views_psnr_db": _pick_float(v3_ev, ("back_views_psnr_db",), 37.056),
            "n_splats": float(_pick_int(v3_ev, ("n_splats",), 256709)),
        },
    }


def _style_dark_chart_ax(ax: Any) -> None:
    """Apply uniform dark-mode styling to Matplotlib axes."""
    ax.set_facecolor(PANEL_BG)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35, color="#475569")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")
    ax.tick_params(colors="#cbd5e1", labelsize=8.5)


def _plot_convergence_axis(
    ax_conv: Any,
    history: list[dict[str, Any]],
    refs: dict[str, dict[str, float]],
    seed_psnr: float | None,
) -> None:
    """Plot Stage 2b Paper-V5 + ABPG-g + Bregman-KL PSNR & Loss convergence curves."""
    _style_dark_chart_ax(ax_conv)
    ax_r = ax_conv.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.spines["bottom"].set_visible(False)
    ax_r.spines["right"].set_color("#34d399")
    ax_r.tick_params(axis="y", colors="#34d399", labelsize=8.5)

    xs: list[float] = []
    losses: list[float] = []
    ema_losses: list[float] = []
    psnrs: list[float] = []
    for i, row in enumerate(history or []):
        if not isinstance(row, dict):
            continue
        xv = _pick_float(row, ("wall_s", "elapsed_s", "global_step", "step"), float(i))
        lv = _pick_float(row, ("monitor_loss", "loss", "total_loss"), -1.0)
        ev = _pick_float(row, ("ema_loss", "monitor_loss", "loss"), lv)
        pv = _pick_float(row, ("monitor_psnr", "monitor_psnr_db", "psnr_db", "psnr"), -1.0)
        if lv >= 0.0 and pv > 0.0:
            xs.append(xv)
            losses.append(lv)
            ema_losses.append(ev if ev >= 0.0 else lv)
            psnrs.append(pv)

    if xs:
        ax_conv.plot(xs, losses, color="#fb7185", lw=1.7, alpha=0.82, label="Monitor Loss")
        ax_conv.plot(xs, ema_losses, color="#fbbf24", lw=2.0, ls="--", label="EMA Loss")
        ax_r.plot(xs, psnrs, color="#34d399", lw=2.4, marker="o", ms=3.8, label="Monitor PSNR (dB)")
    else:
        ax_conv.text(0.5, 0.5, "No Stage 2b history points", transform=ax_conv.transAxes, ha="center", color="#94a3b8")

    old_p = refs["old36"]["psnr_db"]
    v3_p = refs["v3_hybrid"]["psnr_db"]
    ax_r.axhline(old_p, color="#f59e0b", lw=1.3, ls=":", label=f"Old 36 ({old_p:.2f} dB)")
    ax_r.axhline(v3_p, color="#38bdf8", lw=1.3, ls="--", label=f"v3 Hybrid ({v3_p:.2f} dB)")
    if seed_psnr is not None and seed_psnr > 0.0:
        ax_r.axhline(seed_psnr, color="#a78bfa", lw=1.2, ls="-.", label=f"Plan B Seed ({seed_psnr:.2f} dB)")

    if psnrs:
        all_p = psnrs + [old_p, v3_p] + ([seed_psnr] if seed_psnr else [])
        span = max(max(all_p) - min(all_p), 0.8)
        ax_r.set_ylim(min(all_p) - 0.12 * span, max(all_p) + 0.18 * span)

    ax_conv.set_title("(a) Stage 2b Paper-V5 + ABPG-g + Bregman-KL Convergence", color="#f8fafc", fontsize=11.0, fontweight="bold")
    ax_conv.set_xlabel("Stage 2b Wall Time (s)", color="#cbd5e1", fontsize=9.0)
    ax_conv.set_ylabel("Monitor / EMA Loss", color="#fb7185", fontsize=9.0)
    ax_r.set_ylabel("Monitor PSNR (dB)", color="#34d399", fontsize=9.0, labelpad=8)

    h1, l1 = ax_conv.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    if h1 or h2:
        ax_conv.legend(
            h1 + h2,
            l1 + l2,
            loc="center right",
            fontsize=7.6,
            facecolor=DARK_BG,
            edgecolor="#334155",
            labelcolor="#e2e8f0",
        )


def _plot_benchmark_bars(
    sub_axes: list[Any],
    bench_entries: list[dict[str, Any]],
) -> None:
    """Plot 3 crisp bar charts (Time s, PSNR dB, Tenengrad %) for the 4-way benchmark."""
    labels = [e["short_label"] for e in bench_entries]
    colors = [e["color"] for e in bench_entries]
    x_pos = np.arange(len(bench_entries), dtype=np.float64)

    metric_specs = [
        ("time_s", "Core Time (s) ↓", "{:.1f}s", 0.0, 1.22),
        ("psnr_db", "Mean PSNR @1024 (dB) ↑", "{:.2f}", None, None),
        ("tenengrad_pct", "Tenengrad vs GT (%) ↑", "{:.1f}%", None, None),
    ]

    for ax, (m_key, title, fmt, y_lo_fix, y_hi_mul) in zip(sub_axes, metric_specs):
        _style_dark_chart_ax(ax)
        vals = [float(e[m_key]) for e in bench_entries]
        bars = ax.bar(
            x_pos,
            vals,
            width=0.58,
            color=colors,
            edgecolor=["#ffffff" if e["highlight"] else "#0b0f17" for e in bench_entries],
            linewidth=[1.6 if e["highlight"] else 0.7 for e in bench_entries],
        )
        vmin, vmax = (min(vals), max(vals)) if vals else (0.0, 1.0)
        if y_lo_fix is not None and y_hi_mul is not None:
            ax.set_ylim(y_lo_fix, max(vmax * y_hi_mul, 1.0))
        else:
            pad = max((vmax - vmin) * 0.45, 2.0)
            ax.set_ylim(max(0.0, vmin - pad * 0.75), vmax + pad * 0.65)

        y_range = ax.get_ylim()[1] - ax.get_ylim()[0]
        for bar, val, e in zip(bars, vals, bench_entries):
            ax.text(
                bar.get_x() + 0.5 * bar.get_width(),
                val + 0.025 * y_range,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold" if e["highlight"] else "normal",
                color="#6ee7b7" if e["highlight"] else "#e2e8f0",
            )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, fontsize=8.2, color="#cbd5e1", linespacing=1.15)
        ax.set_title(title, color="#f8fafc", fontsize=9.8, fontweight="bold")


def _assemble_parts_and_convergence_poster(
    fastsam_imgs: list[np.ndarray],
    yolo_imgs: list[np.ndarray],
    view_titles: list[str],
    fastsam_banner: str,
    yolo_banner: str,
    history: list[dict[str, Any]],
    refs: dict[str, dict[str, float]],
    seed_psnr: float | None,
    bench_entries: list[dict[str, Any]],
    suptitle: str,
    out_png: Path,
) -> Path:
    """Assemble unified 3D parts render grid + convergence curve + 4-way benchmark poster."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(22.5, 16.2), dpi=160, facecolor=DARK_BG)
    canvas = FigureCanvasAgg(fig)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.0, 1.32], hspace=0.30, wspace=0.14)

    for col_i in range(4):
        ax_f = fig.add_subplot(gs[0, col_i])
        ax_f.imshow(fastsam_imgs[col_i])
        prefix = f"{fastsam_banner}\n" if col_i == 0 else "\n"
        ax_f.set_title(f"{prefix}{view_titles[col_i]}", color="#38bdf8" if col_i == 0 else "#cbd5e1", fontsize=8.8, fontweight="bold")
        ax_f.axis("off")

        ax_y = fig.add_subplot(gs[1, col_i])
        ax_y.imshow(yolo_imgs[col_i])
        prefix_y = f"{yolo_banner}\n" if col_i == 0 else "\n"
        ax_y.set_title(f"{prefix_y}{view_titles[col_i]}", color="#34d399" if col_i == 0 else "#cbd5e1", fontsize=8.8, fontweight="bold")
        ax_y.axis("off")

    gs_bottom = gs[2, :].subgridspec(1, 2, width_ratios=[1.02, 1.28], wspace=0.22)
    ax_conv = fig.add_subplot(gs_bottom[0, 0])
    _plot_convergence_axis(ax_conv, history, refs, seed_psnr)

    gs_bars = gs_bottom[0, 1].subgridspec(1, 3, wspace=0.45)
    sub_axes = [fig.add_subplot(gs_bars[0, k]) for k in range(3)]
    _plot_benchmark_bars(sub_axes, bench_entries)

    fig.suptitle(suptitle, color="#fff6d6", fontsize=13.5, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.045, right=0.965, top=0.945, bottom=0.055)
    canvas.draw()
    fig.savefig(out_png, facecolor=DARK_BG, dpi=160)
    return out_png


def render_planB_parts_and_convergence_poster(
    scene: dict[str, Any],
    parts_npz_path: Path | str,
    stage2b_report: dict[str, Any],
    stage3_report: dict[str, Any],
    master_timing: dict[str, Any],
    out_png: Path | str,
) -> dict[str, Any]:
    """
    Color micro-splats via `palette_rgb` for both `instance_id_fastsam` and `instance_id_yolo11n`,
    render 4 views (`view_009`, `view_005`, `view_003`, `view_022`) with `use_sh=False`, and save
    `planB_3d_parts_and_convergence_poster.png` combining 3D parts, Stage 2b curves, & 4-way benchmark bars.
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for render_planB_parts_and_convergence_poster")

    t0 = time.perf_counter()
    npz_p = Path(parts_npz_path)
    if not npz_p.is_file():
        raise FileNotFoundError(f"Missing parts NPZ: {npz_p}")

    resolved_views = _resolve_view_indices(scene, PARTS_VIEW_SPECS)
    view_idxs = [v[0] for v in resolved_views]
    view_titles = [v[2] for v in resolved_views]

    render_res = 768
    k_scale = float(render_res) / float(max(int(scene["W"]), 1))
    device = torch.device("cuda")
    cR = torch.as_tensor(np.asarray(scene["R"], dtype=np.float32)[view_idxs], device=device)
    cC = torch.as_tensor(np.asarray(scene["C"], dtype=np.float32)[view_idxs], device=device)
    cK = torch.as_tensor(np.asarray(scene["K_1536"], dtype=np.float32)[view_idxs] * k_scale, device=device)

    with np.load(npz_p, allow_pickle=True) as zf:
        params_np = np.asarray(zf["params_norm"], dtype=np.float32).copy()
        ids_fast = np.asarray(zf["instance_id_fastsam"]).reshape(-1)
        ids_yolo = np.asarray(zf["instance_id_yolo11n"]).reshape(-1)
        pal_f32 = _normalize_palette_f32(zf["palette_rgb"] if "palette_rgb" in zf else None)
        meta_fast = _decode_json_scalar(zf["part_meta_fastsam_json"]) if "part_meta_fastsam_json" in zf else None
        meta_yolo = _decode_json_scalar(zf["part_meta_yolo11n_json"]) if "part_meta_yolo11n_json" in zf else None

        # Ensure normalized geometry matches `scene` if NPZ stored a different center/extent
        if "scene_center" in zf and "cam_extent" in zf:
            sc_npz = np.asarray(zf["scene_center"], dtype=np.float32).reshape(1, 3)
            ext_npz = float(np.asarray(zf["cam_extent"]).item())
            sc_scn = np.asarray(scene["scene_center"], dtype=np.float32).reshape(1, 3)
            ext_scn = max(float(scene["cam_extent"]), 1e-6)
            if float(np.max(np.abs(sc_npz - sc_scn))) > 1e-5 or abs(ext_npz - ext_scn) > 1e-5:
                xyz_w = params_np[:, 0:3] * ext_npz + sc_npz
                params_np[:, 0:3] = (xyz_w - sc_scn) / ext_scn
                params_np[:, 3:6] = params_np[:, 3:6] + math.log(max(ext_npz, 1e-6) / ext_scn)

    cols_fast = _map_ids_to_colors(ids_fast, pal_f32, meta_fast)
    cols_yolo = _map_ids_to_colors(ids_yolo, pal_f32, meta_yolo)
    n_fast, fast_banner = _summarize_part_meta(meta_fast, ids_fast, "FastSAM-S 3D")
    n_yolo, yolo_banner = _summarize_part_meta(meta_yolo, ids_yolo, "YOLO11n-seg 3D")

    engine_cls = _load_v3_engine_cls()
    engine = engine_cls(cu_path=V3_DIR / "gpu_qp2_v3_kernels.cu")
    params_gpu = torch.from_numpy(params_np).to(device)
    bg_parts = (0.08, 0.10, 0.14)

    def _render_colored(col_np: np.ndarray) -> list[np.ndarray]:
        params_gpu[:, 10:13] = torch.from_numpy(col_np).to(device)
        imgs: list[np.ndarray] = []
        for s in range(0, len(view_idxs), 2):
            e = min(s + 2, len(view_idxs))
            out_img, out_T = engine.render_views(
                params_gpu,
                None,
                cR[s:e],
                cC[s:e],
                cK[s:e],
                render_res,
                render_res,
                bg_rgb=bg_parts,
                use_sh=False,
            )
            arr_u8 = np.clip(np.rint(torch.clamp(out_img, 0.0, 1.0).detach().cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
            for bi in range(e - s):
                imgs.append(arr_u8[bi])
            del out_img, out_T, arr_u8
        return imgs

    t_ren0 = time.perf_counter()
    fastsam_imgs = _render_colored(cols_fast)
    yolo_imgs = _render_colored(cols_yolo)
    parts_render_s = round(time.perf_counter() - t_ren0, 3)

    del params_gpu, cR, cC, cK, engine
    _clear_cuda()

    refs = _load_reference_benchmarks()
    final_eval = stage2b_report.get("final_eval_1024") or {}
    seed_eval = stage2b_report.get("seed_eval_1024") or {}
    planb_psnr = _pick_float(final_eval, ("mean_psnr_db", "psnr_db"), 0.0)
    planb_ten_pct = _pick_float(final_eval, ("tenengrad_ratio_vs_gt",), 0.0) * 100.0
    planb_core_s = _pick_float(
        master_timing,
        ("core_compute_s", "total_core_s"),
        _pick_float(stage2b_report, ("stage2b_qp_s",), 0.0),
    )
    seed_psnr = _pick_float(seed_eval, ("mean_psnr_db", "psnr_db"), -1.0)
    seed_psnr_opt = seed_psnr if seed_psnr > 0.0 else None

    bench_entries = [
        {
            "key": "old36",
            "short_label": f"Old 36\n({refs['old36']['time_s']:.0f}s)",
            "time_s": refs["old36"]["time_s"],
            "psnr_db": refs["old36"]["psnr_db"],
            "tenengrad_pct": refs["old36"]["tenengrad_ratio"] * 100.0,
            "color": "#fbbf24",
            "highlight": False,
        },
        {
            "key": "pure_dca",
            "short_label": f"Pure-DCA*\n({refs['pure_dca']['time_s']:.0f}s)",
            "time_s": refs["pure_dca"]["time_s"],
            "psnr_db": refs["pure_dca"]["psnr_db"],
            "tenengrad_pct": refs["pure_dca"]["tenengrad_ratio"] * 100.0,
            "color": "#a78bfa",
            "highlight": False,
        },
        {
            "key": "v3_hybrid",
            "short_label": f"v3 Hyb\n({refs['v3_hybrid']['time_s']:.0f}s)",
            "time_s": refs["v3_hybrid"]["time_s"],
            "psnr_db": refs["v3_hybrid"]["psnr_db"],
            "tenengrad_pct": refs["v3_hybrid"]["tenengrad_ratio"] * 100.0,
            "color": "#38bdf8",
            "highlight": False,
        },
        {
            "key": "planB",
            "short_label": f"Plan B\n({planb_core_s:.0f}s)",
            "time_s": planb_core_s,
            "psnr_db": planb_psnr,
            "tenengrad_pct": planb_ten_pct,
            "color": "#10b981",
            "highlight": True,
        },
    ]

    history = stage2b_report.get("history") if isinstance(stage2b_report, dict) else []
    suptitle = (
        f"Plan B: 3D-First Parts (FastSAM-S {n_fast} / YOLO11n {n_yolo}) + V5/ABPG/Bregman Convergence "
        f"({planb_psnr:.2f} dB, Ten {planb_ten_pct:.1f}%, Core {planb_core_s:.1f}s)"
    )

    out_path = Path(out_png)
    _assemble_parts_and_convergence_poster(
        fastsam_imgs=fastsam_imgs,
        yolo_imgs=yolo_imgs,
        view_titles=view_titles,
        fastsam_banner=fast_banner,
        yolo_banner=yolo_banner,
        history=history or [],
        refs=refs,
        seed_psnr=seed_psnr_opt,
        bench_entries=bench_entries,
        suptitle=suptitle,
        out_png=out_path,
    )

    return {
        "poster_png": str(out_path),
        "render_s": parts_render_s,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "fastsam_n_parts": n_fast,
        "yolo11n_n_parts": n_yolo,
        "views_rendered": [v[1] for v in resolved_views],
        "stage3_parts_s": _extract_stage3_time_s(stage3_report),
        "benchmark_series": bench_entries,
    }


def _extract_eval_summary(eval_dict: dict[str, Any] | None) -> dict[str, Any]:
    """Extract standard @1024px evaluation metrics from a `stage2b_rep` eval block."""
    if not isinstance(eval_dict, dict):
        return {}
    keys = (
        "n_splats",
        "eval_res",
        "n_views",
        "mean_psnr_db",
        "mean_bbox_psnr_db",
        "mean_ssim",
        "mean_alpha_iou",
        "tenengrad_ratio_vs_gt",
        "fullbody_20_psnr_db",
        "closeup_16_psnr_db",
        "back_views_psnr_db",
        "back_views_tenengrad_ratio",
    )
    out = {k: eval_dict[k] for k in keys if k in eval_dict}
    if "per_tier" in eval_dict and isinstance(eval_dict["per_tier"], dict):
        out["per_tier"] = {
            tk: {
                mk: tv[mk]
                for mk in ("n_views", "mean_psnr_db", "mean_bbox_psnr_db", "mean_ssim", "mean_alpha_iou", "tenengrad_ratio_vs_gt")
                if isinstance(tv, dict) and mk in tv
            }
            for tk, tv in eval_dict["per_tier"].items()
        }
    return out


def compile_master_report(
    stage1_meta: dict[str, Any],
    stage2a_rep: dict[str, Any],
    stage2b_rep: dict[str, Any],
    stage3_rep: dict[str, Any],
    stage4_rep: dict[str, Any],
    stage5_rep: dict[str, Any],
    subagent_authoring_s: float,
    out_json: Path | str,
) -> dict[str, Any]:
    """
    Compile full Plan B master benchmark report comparing against `Old 36`, `v3 Hybrid`,
    and `Pure-DCA` references, including full timing breakdown, V5 telemetry, geometry,
    3D parts summary, and Playwright QA pass status.
    """
    refs = _load_reference_benchmarks()

    s_author_s = round(_to_float(subagent_authoring_s, 0.0), 3)
    s1_s = round(_pick_float(stage1_meta, ("stage1_verify_s", "verify_s", "elapsed_s", "load_s"), 0.0), 3)
    s2a_brush_s = round(_pick_float(stage2a_rep, ("stage2a_brush_s",), 0.0), 3)
    s2a_prune_s = round(_pick_float(stage2a_rep, ("stage2a_prune_s",), 0.0), 3)
    s2b_pack_s = round(_pick_float(stage2b_rep, ("vram_pack_s", "stage2b_vram_pack_s"), 0.0), 3)
    s2b_qp_s = round(_pick_float(stage2b_rep, ("stage2b_qp_s",), 0.0), 3)
    s2b_eval_s = round(
        _pick_float(stage2b_rep, ("eval_seed_s",), 0.0) + _pick_float(stage2b_rep, ("eval_final_s",), 0.0),
        3,
    )
    core_compute_s = round(s1_s + s2a_brush_s + s2a_prune_s + s2b_pack_s + s2b_qp_s, 3)

    s3_s = round(_extract_stage3_time_s(stage3_rep), 3)
    core_plus_parts_s = round(core_compute_s + s3_s, 3)
    s4_s = round(
        _pick_float(
            stage4_rep,
            ("stage4_viewers_qa_s", "stage4_wall_s", "elapsed_s", "total_s", "wall_s"),
            _pick_float(stage4_rep.get("timings") if isinstance(stage4_rep, dict) else None, ("total_s", "elapsed_s"), 0.0),
        ),
        3,
    )
    s5_s = round(_pick_float(stage5_rep, ("stage5_posters_s", "elapsed_s", "total_s", "wall_s"), 0.0), 3)
    total_pipeline_wall_s = round(core_compute_s + s2b_eval_s + s3_s + s4_s + s5_s, 3)
    total_with_authoring_s = round(total_pipeline_wall_s + s_author_s, 3)

    timing_breakdown = {
        "subagent_authoring_s": s_author_s,
        "stage1_verify_s": s1_s,
        "stage2a_brush_s": s2a_brush_s,
        "stage2a_prune_s": s2a_prune_s,
        "stage2b_vram_pack_s": s2b_pack_s,
        "stage2b_qp_s": s2b_qp_s,
        "core_compute_s": core_compute_s,
        "stage2b_eval_s": s2b_eval_s,
        "stage3_parts_s": s3_s,
        "core_plus_parts_s": core_plus_parts_s,
        "stage4_viewers_qa_s": s4_s,
        "stage5_posters_s": s5_s,
        "total_pipeline_wall_s": total_pipeline_wall_s,
        "total_with_authoring_s": total_with_authoring_s,
    }

    seed_ev = _extract_eval_summary(stage2b_rep.get("seed_eval_1024"))
    final_ev = _extract_eval_summary(stage2b_rep.get("final_eval_1024"))

    pb_psnr = _pick_float(final_ev, ("mean_psnr_db",), 0.0)
    pb_bb = _pick_float(final_ev, ("mean_bbox_psnr_db",), 0.0)
    pb_ssim = _pick_float(final_ev, ("mean_ssim",), 0.0)
    pb_aiou = _pick_float(final_ev, ("mean_alpha_iou",), 0.0)
    pb_ten = _pick_float(final_ev, ("tenengrad_ratio_vs_gt",), 0.0)
    pb_full20 = _pick_float(final_ev, ("fullbody_20_psnr_db",), 0.0)
    pb_close16 = _pick_float(final_ev, ("closeup_16_psnr_db",), 0.0)
    pb_back = _pick_float(final_ev, ("back_views_psnr_db",), 0.0)

    seed_psnr = _pick_float(seed_ev, ("mean_psnr_db",), 0.0)
    seed_bb = _pick_float(seed_ev, ("mean_bbox_psnr_db",), 0.0)
    seed_ssim = _pick_float(seed_ev, ("mean_ssim",), 0.0)
    seed_aiou = _pick_float(seed_ev, ("mean_alpha_iou",), 0.0)
    seed_ten = _pick_float(seed_ev, ("tenengrad_ratio_vs_gt",), 0.0)

    old_r = refs["old36"]
    v3_r = refs["v3_hybrid"]
    dca_r = refs["pure_dca"]

    safe_core = max(core_compute_s, 1e-6)
    safe_core_parts = max(core_plus_parts_s, 1e-6)

    comparisons = {
        "planB_vs_old36": {
            "psnr_gain_db": round(pb_psnr - old_r["psnr_db"], 3),
            "bbox_psnr_gain_db": round(pb_bb - old_r["bbox_psnr_db"], 3),
            "alpha_iou_diff": round(pb_aiou - old_r["alpha_iou"], 5),
            "tenengrad_diff_pct": round((pb_ten - old_r["tenengrad_ratio"]) * 100.0, 2),
            "core_speedup": round(old_r["time_s"] / safe_core, 3),
            "time_saved_s": round(old_r["time_s"] - core_compute_s, 3),
            "beat_old36_psnr": bool(pb_psnr > old_r["psnr_db"]),
            "beat_old36_speed": bool(core_compute_s < old_r["time_s"]),
        },
        "planB_vs_v3_hybrid": {
            "psnr_gain_db": round(pb_psnr - v3_r["psnr_db"], 3),
            "bbox_psnr_gain_db": round(pb_bb - v3_r["bbox_psnr_db"], 3),
            "ssim_diff": round(pb_ssim - v3_r["ssim"], 5),
            "alpha_iou_diff": round(pb_aiou - v3_r["alpha_iou"], 5),
            "tenengrad_diff_pct": round((pb_ten - v3_r["tenengrad_ratio"]) * 100.0, 2),
            "fullbody_20_psnr_diff_db": round(pb_full20 - v3_r["fullbody_20_psnr_db"], 3) if pb_full20 > 0 else None,
            "closeup_16_psnr_diff_db": round(pb_close16 - v3_r["closeup_16_psnr_db"], 3) if pb_close16 > 0 else None,
            "back_views_psnr_diff_db": round(pb_back - v3_r["back_views_psnr_db"], 3) if pb_back > 0 else None,
            "core_speedup": round(v3_r["time_s"] / safe_core, 3),
            "time_saved_s": round(v3_r["time_s"] - core_compute_s, 3),
            "beat_v3_psnr": bool(pb_psnr > v3_r["psnr_db"]),
        },
        "planB_vs_pure_dca": {
            "psnr_diff_db": round(pb_psnr - dca_r["psnr_db"], 3),
            "bbox_psnr_diff_db": round(pb_bb - dca_r["bbox_psnr_db"], 3),
            "tenengrad_diff_pct": round((pb_ten - dca_r["tenengrad_ratio"]) * 100.0, 2),
            "core_speedup": round(dca_r["core_compute_s"] / safe_core, 3),
            "core_plus_parts_speedup": round(dca_r["time_s"] / safe_core_parts, 3),
            "dataset_note": "Plan B evaluated on multiscale36 (with 16 macro closeups); Pure-DCA evaluated on uniform36.",
        },
        "planB_seed_to_final": {
            "psnr_gain_db": round(pb_psnr - seed_psnr, 3) if seed_psnr > 0 else None,
            "bbox_psnr_gain_db": round(pb_bb - seed_bb, 3) if seed_bb > 0 else None,
            "ssim_diff": round(pb_ssim - seed_ssim, 5) if seed_ssim > 0 else None,
            "alpha_iou_diff": round(pb_aiou - seed_aiou, 5) if seed_aiou > 0 else None,
            "tenengrad_diff_pct": round((pb_ten - seed_ten) * 100.0, 2) if seed_ten > 0 else None,
        },
    }

    v5_telemetry = {
        "total_updates": _pick_int(stage2b_rep, ("total_updates",), 0),
        "accepted_groups": _pick_int(stage2b_rep, ("accepted_groups",), 0),
        "rejected_groups": _pick_int(stage2b_rep, ("rejected_groups",), 0),
        "rollback_rate_pct": round(_pick_float(stage2b_rep, ("rollback_rate_pct",), 0.0), 2),
        "max_kkt_residual": stage2b_rep.get("max_kkt_residual"),
        "peak_vram_mb": round(_pick_float(stage2b_rep, ("peak_vram_mb",), 0.0), 1),
        "stop_reason": stage2b_rep.get("stop_reason"),
        "controller_state": stage2b_rep.get("v5_telemetry") or {},
    }

    splat_geometry = {
        "n_raw_splats_2a": _pick_int(stage2a_rep, ("n_raw_splats",), 0),
        "n_pruned_splats_2a": _pick_int(stage2a_rep, ("n_pruned_splats",), 0),
        "pruned_stats_2a": stage2a_rep.get("pruned_stats") or {},
        "final_splat_stats": stage2b_rep.get("final_splat_stats") or {},
    }

    qa_passed = bool(
        stage4_rep.get("qa_passed")
        if "qa_passed" in stage4_rep
        else stage4_rep.get("passed", stage4_rep.get("all_passed", False))
    )

    s4_parts_fps = _pick_float((stage4_rep.get("parts_viewer_qa") or {}).get("fps_info") if isinstance(stage4_rep, dict) else None, ("fps",), 0.0)
    s4_split_fps = _pick_float((stage4_rep.get("split_viewer_qa") or {}).get("fps_info") if isinstance(stage4_rep, dict) else None, ("fps",), 0.0)
    s4_fps = stage4_rep.get("fps") if isinstance(stage4_rep, dict) and stage4_rep.get("fps") is not None else (
        {"parts_viewer_fps": s4_parts_fps, "split_viewer_fps": s4_split_fps} if (s4_parts_fps > 0 or s4_split_fps > 0) else None
    )
    s4_gl_ok = stage4_rep.get("gl_ok") if isinstance(stage4_rep, dict) else None
    s4_gl_err = stage4_rep.get("gl_error") if isinstance(stage4_rep, dict) and stage4_rep.get("gl_error") is not None else (
        0 if s4_gl_ok is True else (1 if s4_gl_ok is False else None)
    )

    report = {
        "experiment": "Eastern Swordsman Plan B (Native 1536px V5+ABPG-g+Bregman-KL + 3D-First Parts + Unclipped WebGL2)",
        "dataset": stage1_meta.get("dataset", "multiscale36"),
        "timing_breakdown_s": timing_breakdown,
        "planB_eval": {
            "seed_eval_1024": seed_ev,
            "final_eval_1024": final_ev,
        },
        "references": refs,
        "comparisons": comparisons,
        "v5_telemetry": v5_telemetry,
        "splat_geometry": splat_geometry,
        "parts_3d_summary": {k: v for k, v in (stage3_rep or {}).items() if k != "history"},
        "viewers_and_qa": {
            "qa_passed": qa_passed,
            "gl_ok": s4_gl_ok,
            "gl_error": s4_gl_err,
            "fps": s4_fps,
            "summary": stage4_rep,
        },
        "posters": stage5_rep,
        "stage1_meta": stage1_meta,
        "stage2a_summary": {
            "raw_ply_path": stage2a_rep.get("raw_ply_path"),
            "pruned_ply_path": stage2a_rep.get("pruned_ply_path"),
            "stage2a_brush_s": s2a_brush_s,
            "stage2a_prune_s": s2a_prune_s,
            "stage2a_total_s": _pick_float(stage2a_rep, ("stage2a_total_s",), s2a_brush_s + s2a_prune_s),
        },
        "artifacts": {
            "planB_ply": stage2b_rep.get("ply_path"),
            "planB_state_npz": stage2b_rep.get("state_npz_path"),
            "parts_npz": _extract_stage3_parts_npz(stage3_rep),
            "closeup_poster_png": stage5_rep.get("closeup_poster_png"),
            "parts_poster_png": stage5_rep.get("parts_poster_png"),
            "master_report_json": str(out_json),
        },
        "qa_passed": qa_passed,
    }

    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_report = _sanitize_json(report)
    out_path.write_text(json.dumps(clean_report, indent=2, ensure_ascii=False), encoding="utf-8")
    return clean_report


def _run_dry_run_test() -> dict[str, Any]:
    """Run CPU-only verification of `compile_master_report` and Matplotlib chart/poster builders."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="planb_b05_dry_") as tmp:
        tmp_dir = Path(tmp)
        stage1_meta = {"dataset": "multiscale36", "n_views": 36, "W": 1536, "H": 1536, "stage1_verify_s": 0.12}
        stage2a_rep = {
            "raw_ply_path": str(tmp_dir / "raw.ply"),
            "pruned_ply_path": str(tmp_dir / "pruned.ply"),
            "stage2a_brush_s": 182.4,
            "stage2a_prune_s": 2.1,
            "stage2a_total_s": 184.5,
            "n_raw_splats": 275000,
            "n_pruned_splats": 258400,
            "pruned_stats": {"op_med": 0.145, "rg_p50_mm": 1.62},
        }
        mock_history = [
            {"global_step": 0, "wall_s": 1.0, "monitor_loss": 0.0085, "ema_loss": 0.0085, "monitor_psnr": 36.25},
            {"global_step": 6, "wall_s": 24.5, "monitor_loss": 0.0072, "ema_loss": 0.0074, "monitor_psnr": 37.18},
            {"global_step": 12, "wall_s": 48.0, "monitor_loss": 0.0063, "ema_loss": 0.0065, "monitor_psnr": 37.76},
            {"global_step": 18, "wall_s": 71.5, "monitor_loss": 0.0058, "ema_loss": 0.0059, "monitor_psnr": 38.05},
        ]
        stage2b_rep = {
            "ply_path": str(tmp_dir / "planB.ply"),
            "state_npz_path": str(tmp_dir / "planB.npz"),
            "vram_pack_s": 1.9,
            "stage2b_qp_s": 71.5,
            "eval_seed_s": 5.2,
            "eval_final_s": 5.4,
            "total_updates": 18,
            "accepted_groups": 6,
            "rejected_groups": 1,
            "rollback_rate_pct": 14.3,
            "max_kkt_residual": 6.4e-9,
            "peak_vram_mb": 4120.5,
            "stop_reason": "epsilon_converged",
            "v5_telemetry": {"lam": 1.15, "G_sh": 0.65, "theta_sh": 0.25},
            "history": mock_history,
            "seed_eval_1024": {
                "n_splats": 258400,
                "mean_psnr_db": 36.25,
                "mean_bbox_psnr_db": 33.75,
                "mean_ssim": 0.9795,
                "mean_alpha_iou": 0.9891,
                "tenengrad_ratio_vs_gt": 0.892,
            },
            "final_eval_1024": {
                "n_splats": 258400,
                "mean_psnr_db": 37.85,
                "mean_bbox_psnr_db": 35.30,
                "mean_ssim": 0.9845,
                "mean_alpha_iou": 0.9918,
                "tenengrad_ratio_vs_gt": 0.935,
                "fullbody_20_psnr_db": 38.12,
                "closeup_16_psnr_db": 37.51,
                "back_views_psnr_db": 37.90,
            },
            "final_splat_stats": {"n_splats": 258400, "op_med": 0.162, "rg_p50_mm": 1.48},
        }
        stage3_rep = {
            "timings": {"total_s": 14.2},
            "outputs": {"parts_npz": str(tmp_dir / "parts.npz")},
            "backends": {
                "fastsam-s": {"num_objects": 12},
                "yolo11n-seg": {"num_objects": 2},
            },
        }
        pal_test = _normalize_palette_f32(np.array([[56, 182, 255], [255, 179, 0]], dtype=np.uint8))
        mapped_test = _map_ids_to_colors(np.array([1, 2, 0], dtype=np.int32), pal_test)
        assert np.allclose(mapped_test[0], pal_test[0]) and np.allclose(mapped_test[1], pal_test[1])
        stage4_rep = {"stage4_viewers_qa_s": 11.8, "qa_passed": True, "gl_error": 0, "fps": 112.4}
        stage5_rep = {
            "stage5_posters_s": 4.5,
            "closeup_poster_png": str(tmp_dir / "closeup.png"),
            "parts_poster_png": str(tmp_dir / "parts.png"),
        }

        report_json = tmp_dir / "planB_master_report.json"
        master = compile_master_report(
            stage1_meta=stage1_meta,
            stage2a_rep=stage2a_rep,
            stage2b_rep=stage2b_rep,
            stage3_rep=stage3_rep,
            stage4_rep=stage4_rep,
            stage5_rep=stage5_rep,
            subagent_authoring_s=42.0,
            out_json=report_json,
        )

        # Verify pure-CPU poster & Matplotlib chart assembly on synthetic tiles
        rng = np.random.default_rng(7)
        mock_img = rng.integers(30, 220, size=(256, 256, 3), dtype=np.uint8)
        mock_alpha = np.zeros((256, 256), dtype=np.float32)
        mock_alpha[40:216, 60:196] = 1.0
        mock_rows = [
            {
                "view_name": vname,
                "label": lbl,
                "gt_u8": mock_img,
                "gt_alpha": mock_alpha,
                "gt_ten": 0.14,
                "gt_grad_map": np.ones((256, 256), dtype=np.float32),
                "models": {
                    mk: {
                        "rgb_u8": mock_img,
                        "psnr_db": 35.5 + i * 0.8,
                        "bbox_psnr_db": 33.0 + i * 0.7,
                        "tenengrad_pct": 87.0 + i * 2.0,
                    }
                    for i, mk in enumerate(("old36", "v3_hybrid", "stage2a", "planB"))
                },
            }
            for vname, lbl in CLOSEUP_VIEW_SPECS
        ]
        closeup_png = _assemble_closeup_poster(
            mock_rows,
            {"old36": "503.7s", "v3_hybrid": "318.2s", "stage2a": "184.5s", "planB": "258.0s"},
            tmp_dir / "closeup.png",
        )

        refs = master["references"]
        pb_core_s = master["timing_breakdown_s"]["core_compute_s"]
        bench_entries = [
            {"key": "old36", "short_label": "Old 36\n(503.7s)", "time_s": refs["old36"]["time_s"], "psnr_db": refs["old36"]["psnr_db"], "tenengrad_pct": refs["old36"]["tenengrad_ratio"] * 100.0, "color": "#fbbf24", "highlight": False},
            {"key": "pure_dca", "short_label": "Pure-DCA*\n(558.9s)", "time_s": refs["pure_dca"]["time_s"], "psnr_db": refs["pure_dca"]["psnr_db"], "tenengrad_pct": refs["pure_dca"]["tenengrad_ratio"] * 100.0, "color": "#a78bfa", "highlight": False},
            {"key": "v3_hybrid", "short_label": "v3 Hyb\n(318.2s)", "time_s": refs["v3_hybrid"]["time_s"], "psnr_db": refs["v3_hybrid"]["psnr_db"], "tenengrad_pct": refs["v3_hybrid"]["tenengrad_ratio"] * 100.0, "color": "#38bdf8", "highlight": False},
            {"key": "planB", "short_label": f"Plan B\n({pb_core_s:.1f}s)", "time_s": pb_core_s, "psnr_db": 37.85, "tenengrad_pct": 93.5, "color": "#10b981", "highlight": True},
        ]
        parts_png = _assemble_parts_and_convergence_poster(
            fastsam_imgs=[mock_img] * 4,
            yolo_imgs=[mock_img] * 4,
            view_titles=[v[1] for v in PARTS_VIEW_SPECS],
            fastsam_banner="FastSAM-S 3D: 12 parts",
            yolo_banner="YOLO11n-seg 3D: 2 parts (person, bench)",
            history=mock_history,
            refs=refs,
            seed_psnr=36.25,
            bench_entries=bench_entries,
            suptitle="Dry-Run Mock Test: Plan B Parts & Convergence",
            out_png=tmp_dir / "parts_and_conv.png",
        )

        assert report_json.is_file() and report_json.stat().st_size > 500
        assert closeup_png.is_file() and closeup_png.stat().st_size > 10000
        assert parts_png.is_file() and parts_png.stat().st_size > 10000
        assert master["timing_breakdown_s"]["core_compute_s"] == round(0.12 + 182.4 + 2.1 + 1.9 + 71.5, 3)

        result = {
            "status": "PASS",
            "gpu_used": False,
            "core_compute_s": master["timing_breakdown_s"]["core_compute_s"],
            "total_pipeline_wall_s": master["timing_breakdown_s"]["total_pipeline_wall_s"],
            "vs_old36_speedup": master["comparisons"]["planB_vs_old36"]["core_speedup"],
            "vs_v3_psnr_gain_db": master["comparisons"]["planB_vs_v3_hybrid"]["psnr_gain_db"],
            "ref_pure_dca_time_s": refs["pure_dca"]["time_s"],
            "closeup_png_bytes": closeup_png.stat().st_size,
            "parts_png_bytes": parts_png.stat().st_size,
            "dry_run_s": round(time.perf_counter() - t0, 3),
        }
    print(json.dumps(result, indent=2))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Module B05: Plan B Posters & Master Benchmark Report.")
    parser.add_argument("--dry-run-test", action="store_true", help="Run CPU-only mock test for charts & master report.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dry_run_test:
        _run_dry_run_test()
        return 0
    print("Use --dry-run-test for standalone CPU verification or run via run_planB_full_pipeline.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
