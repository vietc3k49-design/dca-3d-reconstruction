#!/usr/bin/env python3
"""
Module 4 (Stage 2 v3): Non-Popup Local HTTP Live Dashboard, Fair Stage 2b A/B Runner
(v3 Baseline vs v3 Bregman + ABPG-g + V5), --probe-only Diagnostics, 36-View @1024px +
Geometry Evaluation, Convergence Plots, and GT Comparison Poster.

Features:
- Strictly ZERO auto-popup windows (no cv2 HighGUI / browser auto-launch).
- Completely torch-free `--serve-only` mode via lazy GPU/sibling imports inside
  `_load_training_deps()`.
- Non-blocking `LiveWebStateWriter` using a 1-worker `ThreadPoolExecutor` with atomic
  `os.replace` writes for `live_state/status.json` and 4 JPEG previews.
- Offline-safe Vietnamese dark-mode HTTP dashboard (`http://127.0.0.1:8767/`) polling
  `/api/status` every 800 ms, with Front / 2.5x Zoom Face / Mặt sau-Góc phụ / Error Map
  panels, 2 interactive `<canvas>` charts, EMA stopper gauge, and links to v3 WebGL viewers.
- Dataset-agnostic group handling (`multiscale36` & `uniform36`) using `group_order`,
  `group_labels`, and lossless uint8 (`gt_rgb_u8 + gt_alpha_u8`) + legacy (`gt_premult +
  gt_alpha`) views without ever assuming `"gt_premult"` exists.
- `--probe-only` diagnostic mode evaluating pruned Stage 2a seed vs 1 cycle (6 updates =
  2 groups of 3 steps) of `v3_hybrid` at full 36 views @1024px + geometry stats.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
import gc
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import socket
import sys
import threading
import time
from typing import Any
from urllib.parse import unquote, urlparse

import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np


WORK_DIR = Path(__file__).resolve().parent
LIVE_DIR = WORK_DIR / "live_state"

if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

DEFAULT_GROUP_ORDER: tuple[str, ...] = (
    "full_mid",
    "full_low",
    "full_hi",
    "close_face",
    "close_plum",
    "close_table",
)

DEFAULT_GROUP_LABELS: dict[str, str] = {
    "full_mid": "Full Mid (+12°)",
    "full_low": "Full Low (-6°)",
    "full_hi": "Full High (+36°)",
    "close_face": "Close Face/Sword",
    "close_plum": "Close Plum",
    "close_table": "Close Table (+44°)",
    "tier1_top": "T1 (+38°)",
    "tier2_mid": "T2 (+10°)",
    "tier3_low": "T3 (-16°)",
    "tier4_bot": "T4 (-38°)",
}

OLD_STAGE2_AUDIT_JSON = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\stage2_s3_dca_eval_and_audit.json"
)
OLD_HARDCODED_SUMMARY_JSON = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_uniform36_4tier\uniform36_vs_hardcoded_summary.json"
)
V2_SUMMARY_JSON = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_gpu_qp2_v5_hybrid_v2\ab_v2_comparison_summary.json"
)
BRUSH_METRICS_JSON = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_uniform36_4tier\stage2_uniform36_metrics.json"
)
V1_SUMMARY_JSON = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_gpu_qp2_v5_hybrid\ab_comparison_summary.json"
)

BENCHMARKS: dict[str, float | int] = {
    "old_36_psnr_db": 35.556,
    "old_36_time_s": 503.74,
    "old_36_fullbody_20_psnr_db": 35.393,
    "old_36_closeup_16_psnr_db": 35.759,
    "old_36_bbox_psnr_db": 33.037,
    "old_36_alpha_iou": 0.98855,
    "old_36_tenengrad_ratio": 0.9409,
    "old_36_splats": 280000,
    "multiscale36_brush_psnr_db": 35.722,
    "multiscale36_brush_time_s": 466.82,
    "multiscale36_brush_fullbody_20_psnr_db": 35.433,
    "multiscale36_brush_closeup_16_psnr_db": 36.084,
    "multiscale36_brush_tenengrad_ratio": 0.9579,
    "v2_hybrid_psnr_db": 37.560,
    "v2_hybrid_time_s": 452.155,
    "v2_hybrid_stage2b_s": 205.05,
    "v2_hybrid_updates": 24,
    "v2_hybrid_splats": 327362,
    "v2_hybrid_tenengrad_ratio": 0.9475,
    "v1_hybrid_psnr_db": 31.546,
    "v1_hybrid_time_s": 575.80,
    "v1_hybrid_splats": 12771,
    "brush_4tier_psnr_db": 38.404,
    "brush_4tier_time_s": 1006.26,
    "brush_4tier_splats": 280000,
}

BG_CYCLE: tuple[float, ...] = (0.12,)

VIEWER_SPECS: list[dict[str, str]] = [
    {
        "id": "v3_vs_old36",
        "filename": "eastern_swordsman_v3_vs_old36_viewer.html",
        "url": "/viewers/eastern_swordsman_v3_vs_old36_viewer.html",
        "title": "So sánh 50/50: v3 Hybrid (Bregman + ABPG-g + V5) vs Bản 36 Ảnh Cũ",
        "subtitle": "Kéo rèm trực tiếp đối chiếu v3 Hybrid với bản 36 ảnh cũ (503.74s, 35.56 dB)",
    },
    {
        "id": "v3_hybrid_vs_baseline",
        "filename": "eastern_swordsman_v3_hybrid_vs_baseline_viewer.html",
        "url": "/viewers/eastern_swordsman_v3_hybrid_vs_baseline_viewer.html",
        "title": "So sánh 50/50: v3 Hybrid (Bregman + ABPG-g + V5) vs v3 Baseline",
        "subtitle": "Đối chứng A/B công bằng cùng Stage 2a seed và cùng pha P1_QP2_Full36_1024",
    },
    {
        "id": "v3_hybrid_36cams",
        "filename": "eastern_swordsman_v3_hybrid_36cams_viewer.html",
        "url": "/viewers/eastern_swordsman_v3_hybrid_36cams_viewer.html",
        "title": "Trình xem 3DGS v3 Hybrid + 36 Camera Đa Cự Ly / 4 Tầng",
        "subtitle": "WebGL 2.0 SH2 + 36 khung camera, preset Toàn thân / Cận mặt / Hoa mai / Kiếm",
    },
]

_PLACEHOLDER_JPG_BYTES: bytes | None = None


# ---------------------------------------------------------------------------
# Lazy GPU / Sibling Imports (keeps --serve-only completely torch-free)
# ---------------------------------------------------------------------------
def _load_training_deps() -> dict[str, Any]:
    """Import torch and v3 sibling GPU modules on demand."""
    import torch
    import torch.nn.functional as F

    from mod_01_scene_loader_v3 import (
        build_gpu_vram_views_v3,
        ensure_stage2a_v3_seed,
        get_group_labels,
        get_group_order,
        load_v3_scene,
    )
    from mod_02_nvrtc_bregman_sh2_engine import (
        FastGpuQP2BregmanSh2Engine,
        build_morton_pairs_fast_gpu,
        compute_ply_geometry_stats,
        densify_and_prune_v2,
        evaluate_ply_36views_1024,
        export_world_ply_sh2,
    )
    from mod_03_abpg_bregman_v5_hybrid import (
        AbpgNonMonotoneDampingController,
        AdaptiveEmaConvergenceStopper,
        DecoupledV5AbpgHybridAccelerator,
    )

    return {
        "torch": torch,
        "F": F,
        "get_group_order": get_group_order,
        "get_group_labels": get_group_labels,
        "load_v3_scene": load_v3_scene,
        "build_gpu_vram_views_v3": build_gpu_vram_views_v3,
        "ensure_stage2a_v3_seed": ensure_stage2a_v3_seed,
        "FastGpuQP2BregmanSh2Engine": FastGpuQP2BregmanSh2Engine,
        "build_morton_pairs_fast_gpu": build_morton_pairs_fast_gpu,
        "densify_and_prune_v2": densify_and_prune_v2,
        "export_world_ply_sh2": export_world_ply_sh2,
        "evaluate_ply_36views_1024": evaluate_ply_36views_1024,
        "compute_ply_geometry_stats": compute_ply_geometry_stats,
        "DecoupledV5AbpgHybridAccelerator": DecoupledV5AbpgHybridAccelerator,
        "AbpgNonMonotoneDampingController": AbpgNonMonotoneDampingController,
        "AdaptiveEmaConvergenceStopper": AdaptiveEmaConvergenceStopper,
    }


def _call_with_supported_kwargs(fn: Any, *pos_args: Any, **candidate_kwargs: Any) -> Any:
    """Invoke `fn(*pos_args, ...)` passing only keyword arguments accepted by `fn`."""
    sig = inspect.signature(fn)
    params = sig.parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_varkw:
        return fn(*pos_args, **candidate_kwargs)
    filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
    return fn(*pos_args, **filtered)


def _call_dataset_meta_fn(fn: Any, dataset: str) -> Any:
    """Call `get_group_order` / `get_group_labels` whether they take `dataset` or 0 args."""
    sig = inspect.signature(fn)
    if len(sig.parameters) == 0:
        return fn()
    if "dataset" in sig.parameters:
        return fn(dataset=dataset)
    return fn(dataset)


# ---------------------------------------------------------------------------
# Atomic File, JSON & PLY Helpers
# ---------------------------------------------------------------------------
def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types, Paths, and non-finite floats into strict JSON-safe values."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        val = obj.item()
        if isinstance(val, float) and not math.isfinite(val):
            return None
        return val
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Write bytes to `target.tmp` and replace atomically with Windows retry backoff."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    for attempt in range(6):
        try:
            os.replace(str(tmp), str(target))
            return
        except PermissionError:
            if attempt == 5:
                break
            time.sleep(0.004 * (attempt + 1))
    try:
        if tmp.exists():
            tmp.unlink()
    except OSError:
        pass


def _build_viewer_links(work_dir: Path) -> list[dict[str, Any]]:
    """Return WebGL viewer metadata with live availability check in `work_dir`."""
    out: list[dict[str, Any]] = []
    for spec in VIEWER_SPECS:
        fpath = work_dir / spec["filename"]
        exists = fpath.is_file()
        size_mb = round(fpath.stat().st_size / 1e6, 2) if exists else 0.0
        out.append(
            {
                "id": spec["id"],
                "filename": spec["filename"],
                "url": spec["url"],
                "title": spec["title"],
                "subtitle": spec["subtitle"],
                "exists": exists,
                "size_mb": size_mb,
            }
        )
    return out


def _get_placeholder_jpg_bytes() -> bytes:
    """Create a tiny dark JPEG placeholder in memory so pre-frame <img> requests never 404."""
    global _PLACEHOLDER_JPG_BYTES
    if _PLACEHOLDER_JPG_BYTES is None:
        img = np.full((320, 320, 3), (18, 22, 32), dtype=np.uint8)
        cv2.putText(
            img,
            "Waiting for frame...",
            (58, 165),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (130, 148, 175),
            1,
            cv2.LINE_AA,
        )
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        _PLACEHOLDER_JPG_BYTES = buf.tobytes() if ok else b""
    return _PLACEHOLDER_JPG_BYTES


def _to_rgb_u8(arr: np.ndarray | None, fallback_hw: tuple[int, int] = (512, 512)) -> np.ndarray:
    """Normalize an RGB/RGBA/gray array safely to contiguous uint8 RGB."""
    if arr is None or not isinstance(arr, np.ndarray) or arr.size == 0:
        h, w = fallback_hw
        return np.full((h, w, 3), 24, dtype=np.uint8)
    out = arr
    if out.dtype != np.uint8:
        f = out.astype(np.float32)
        if f.max() <= 1.05:
            f = f * 255.0
        out = np.clip(np.rint(f), 0.0, 255.0).astype(np.uint8)
    if out.ndim == 2:
        out = np.repeat(out[:, :, None], 3, axis=2)
    elif out.shape[2] == 4:
        out = out[:, :, :3]
    return np.ascontiguousarray(out)


def _compute_face_hairpin_roi(ref_rgb_u8: np.ndarray, bg_level_u8: int = 31) -> tuple[int, int, int, int]:
    """Locate 2.5x high-detail ROI `(x0, y0, x1, y1)` across both full-body and close-up views."""
    h, w = ref_rgb_u8.shape[:2]
    diff = np.abs(ref_rgb_u8.astype(np.int16) - int(bg_level_u8)).max(axis=2)
    ys, xs = np.where(diff > 12)
    if len(xs) < 80:
        gray = ref_rgb_u8.mean(axis=2)
        ys, xs = np.where(gray > 14)

    if len(xs) >= 80:
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        fg_h = max(24, y_max - y_min)
        fg_w = max(24, x_max - x_min)
        if fg_h >= int(0.72 * h) and fg_w >= int(0.55 * w):
            # Close-up frame: anchor on highest-detail square patch inside upper/central foreground.
            side = max(48, min(min(h, w), int(0.40 * min(h, w))))
            gray_f = cv2.cvtColor(ref_rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
            gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
            grad_e = (gx * gx + gy * gy) * (diff > 12).astype(np.float32)
            step = max(16, side // 6)
            best_score = -1.0
            best_box = (max(0, (w - side) // 2), max(0, int(0.28 * h) - side // 2))
            for ry in range(0, max(1, h - side + 1), step):
                for rx in range(0, max(1, w - side + 1), step):
                    sc = float(grad_e[ry : ry + side, rx : rx + side].mean())
                    if sc > best_score:
                        best_score = sc
                        best_box = (rx, ry)
            rx0, ry0 = best_box
            return rx0, ry0, rx0 + side, ry0 + side

        upper_mask = ys <= (y_min + int(0.32 * fg_h))
        cx = int(np.median(xs[upper_mask])) if np.any(upper_mask) else (x_min + x_max) // 2
        cy = y_min + int(0.19 * fg_h)
        side = max(48, int(max(0.28 * fg_h, 0.34 * fg_w, 0.24 * min(h, w))))
        side = min(side, min(h, w))
    else:
        cx, cy = w // 2, int(0.25 * h)
        side = max(48, int(0.28 * min(h, w)))

    half = side // 2
    rx0 = max(0, min(w - side, cx - half))
    ry0 = max(0, min(h - side, cy - half))
    return rx0, ry0, rx0 + side, ry0 + side


def _resize_max_side(img_bgr: np.ndarray, max_side: int = 768) -> np.ndarray:
    """Downscale image cleanly for lightweight live JPEG streaming if larger than `max_side`."""
    h, w = img_bgr.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return img_bgr
    scale = max_side / float(m)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)


def _load_ply_structured(ply_path: Path) -> tuple[np.ndarray, list[str]]:
    """Read a binary little-endian 3DGS PLY directly without external script imports."""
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
                raise EOFError(f"Unexpected EOF reading PLY header: {ply_path}")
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
    return arr, props


def _load_ply_to_norm_tensors(
    ply_path: Path,
    scene: dict[str, Any],
    torch_mod: Any,
    device: Any,
) -> tuple[Any, Any]:
    """Load world-space SH2 PLY into normalized `(params [N,13], sh_rest [N,8,3])`."""
    arr, props = _load_ply_structured(ply_path)
    n = int(len(arr))
    sc = np.asarray(scene["scene_center"], dtype=np.float32).reshape(1, 3)
    ext = float(scene["cam_extent"])
    c0 = 0.28209479177387814

    p_np = np.zeros((n, 13), dtype=np.float32)
    p_np[:, 0:3] = (np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32) - sc) / ext
    p_np[:, 3:6] = np.column_stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]]).astype(np.float32) - math.log(ext)

    q = np.column_stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]]).astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w_sign = np.where(q[:, 0:1] < 0.0, -1.0, 1.0)
    q *= w_sign
    sin_half = np.linalg.norm(q[:, 1:4], axis=1, keepdims=True)
    ang = 2.0 * np.arctan2(sin_half, np.clip(q[:, 0:1], -1.0, 1.0))
    axis = q[:, 1:4] / np.maximum(sin_half, 1e-12)
    p_np[:, 6:9] = np.where(sin_half > 1e-8, axis * ang, 2.0 * q[:, 1:4]).astype(np.float32)

    p_np[:, 9] = np.clip(arr["opacity"].astype(np.float32), -11.0, 11.0)
    f_dc_np = np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).astype(np.float32)
    p_np[:, 10:13] = np.clip(0.5 + c0 * f_dc_np, -2.5, 3.5)

    sh_np = np.zeros((n, 8, 3), dtype=np.float32)
    n_rest = sum(1 for pr in props if pr.startswith("f_rest_"))
    if n_rest >= 24:
        n_coeffs = n_rest // 3
        for ch in range(3):
            for k in range(8):
                sh_np[:, k, ch] = arr[f"f_rest_{ch * n_coeffs + k}"].astype(np.float32)

    return torch_mod.from_numpy(p_np).to(device), torch_mod.from_numpy(sh_np).to(device)


# ---------------------------------------------------------------------------
# Async Non-Blocking LiveWebStateWriter
# ---------------------------------------------------------------------------
class LiveWebStateWriter:
    """
    Async single-worker disk state writer for the live HTTP dashboard.
    Coalesces rapid preview frames so GPU training never blocks on disk I/O.
    """

    def __init__(self, live_dir: Path = LIVE_DIR, work_dir: Path | None = None, jpeg_quality: int = 88) -> None:
        self.live_dir = Path(live_dir)
        self.work_dir = Path(work_dir) if work_dir is not None else self.live_dir.parent
        self.live_dir.mkdir(parents=True, exist_ok=True)
        self.jpeg_quality = int(jpeg_quality)

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-web-writer")
        self._lock = threading.Lock()
        self._pending_job: tuple[dict[str, Any], tuple[np.ndarray, np.ndarray, np.ndarray] | None] | None = None
        self._worker_active = False
        self._last_future: Future | None = None
        self._frame_seq = 0
        self._closed = False

    def publish(
        self,
        state: dict[str, Any],
        pred_front_rgb_u8: np.ndarray | None = None,
        gt_front_rgb_u8: np.ndarray | None = None,
        pred_bot_rgb_u8: np.ndarray | None = None,
        blocking: bool = False,
    ) -> None:
        """Queue state JSON and optional preview images for asynchronous atomic disk flush."""
        if self._closed:
            return

        imgs_snap: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        if pred_front_rgb_u8 is not None and gt_front_rgb_u8 is not None and pred_bot_rgb_u8 is not None:
            imgs_snap = (
                np.ascontiguousarray(pred_front_rgb_u8),
                np.ascontiguousarray(gt_front_rgb_u8),
                np.ascontiguousarray(pred_bot_rgb_u8),
            )

        with self._lock:
            if imgs_snap is not None:
                self._frame_seq += 1
            payload = dict(state)
            payload["timestamp"] = datetime.now(timezone.utc).isoformat()
            payload["frame_seq"] = int(self._frame_seq)
            payload.setdefault("benchmarks", dict(BENCHMARKS))
            payload["viewers"] = _build_viewer_links(self.work_dir)
            self._pending_job = (payload, imgs_snap)

            if not self._worker_active:
                self._worker_active = True
                self._last_future = self._executor.submit(self._drain_loop)
            fut = self._last_future

        if blocking and fut is not None:
            fut.result()

    def _encode_and_write_images(
        self,
        pred_front_rgb_u8: np.ndarray,
        gt_front_rgb_u8: np.ndarray,
        pred_bot_rgb_u8: np.ndarray,
    ) -> None:
        """Encode 4 live JPEG panels (`front`, `zoom_face`, `underside`, `errmap`) atomically."""
        q_params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        pf_rgb = _to_rgb_u8(pred_front_rgb_u8)
        gf_rgb = _to_rgb_u8(gt_front_rgb_u8, fallback_hw=pf_rgb.shape[:2])
        pb_rgb = _to_rgb_u8(pred_bot_rgb_u8, fallback_hw=pf_rgb.shape[:2])

        if gf_rgb.shape[:2] != pf_rgb.shape[:2]:
            gf_rgb = cv2.resize(gf_rgb, (pf_rgb.shape[1], pf_rgb.shape[0]), interpolation=cv2.INTER_AREA)

        pf_bgr = cv2.cvtColor(pf_rgb, cv2.COLOR_RGB2BGR)
        pb_bgr = cv2.cvtColor(pb_rgb, cv2.COLOR_RGB2BGR)

        ok1, buf1 = cv2.imencode(".jpg", _resize_max_side(pf_bgr, 768), q_params)
        if ok1:
            _atomic_write_bytes(self.live_dir / "front.jpg", buf1.tobytes())

        rx0, ry0, rx1, ry1 = _compute_face_hairpin_roi(gf_rgb, bg_level_u8=31)
        crop_bgr = pf_bgr[ry0:ry1, rx0:rx1]
        if crop_bgr.size > 0:
            zoom_bgr = cv2.resize(crop_bgr, (640, 640), interpolation=cv2.INTER_LINEAR)
            ok2, buf2 = cv2.imencode(".jpg", zoom_bgr, q_params)
            if ok2:
                _atomic_write_bytes(self.live_dir / "zoom_face.jpg", buf2.tobytes())

        ok3, buf3 = cv2.imencode(".jpg", _resize_max_side(pb_bgr, 768), q_params)
        if ok3:
            _atomic_write_bytes(self.live_dir / "underside.jpg", buf3.tobytes())

        abs_diff = np.abs(pf_rgb.astype(np.float32) - gf_rgb.astype(np.float32)).mean(axis=2)
        err_u8 = np.clip(abs_diff * 5.0, 0.0, 255.0).astype(np.uint8)
        err_small = _resize_max_side(err_u8, 768)
        err_turbo = cv2.applyColorMap(err_small, cv2.COLORMAP_TURBO)
        eh, ew = err_turbo.shape[:2]
        cb_w, cb_h = min(130, max(60, ew // 4)), 10
        cb_x = max(8, ew - cb_w - 12)
        cb_y = max(8, eh - 26)
        grad = np.tile(np.linspace(0, 255, cb_w, dtype=np.uint8), (cb_h, 1))
        err_turbo[cb_y : cb_y + cb_h, cb_x : cb_x + cb_w] = cv2.applyColorMap(grad, cv2.COLORMAP_TURBO)
        cv2.rectangle(err_turbo, (cb_x - 1, cb_y - 1), (cb_x + cb_w, cb_y + cb_h), (200, 210, 225), 1)
        cv2.putText(err_turbo, "0", (cb_x - 2, cb_y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (226, 232, 240), 1, cv2.LINE_AA)
        cv2.putText(err_turbo, ">=51", (cb_x + cb_w - 30, cb_y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (226, 232, 240), 1, cv2.LINE_AA)
        ok4, buf4 = cv2.imencode(".jpg", err_turbo, q_params)
        if ok4:
            _atomic_write_bytes(self.live_dir / "errmap.jpg", buf4.tobytes())

    def _drain_loop(self) -> None:
        """Background worker draining only the newest queued payload."""
        while True:
            with self._lock:
                job = self._pending_job
                self._pending_job = None
                if job is None:
                    self._worker_active = False
                    return
            payload, imgs_snap = job
            try:
                if imgs_snap is not None:
                    self._encode_and_write_images(*imgs_snap)
                clean_payload = _sanitize_json(payload)
                raw = json.dumps(clean_payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
                _atomic_write_bytes(self.live_dir / "status.json", raw)
            except Exception as exc:
                print(f"[LiveWebStateWriter Warn] {exc}", flush=True)

    def flush(self) -> None:
        """Wait for any pending background write to finish."""
        with self._lock:
            fut = self._last_future
        if fut is not None:
            fut.result()

    def close(self, wait: bool = True) -> None:
        """Flush and shut down the 1-worker ThreadPoolExecutor."""
        if not self._closed:
            if wait:
                self.flush()
            self._closed = True
            self._executor.shutdown(wait=wait)


# ---------------------------------------------------------------------------
# Offline-Safe Vietnamese Dark-Mode HTML5 Live Dashboard (v3)
# ---------------------------------------------------------------------------
LIVE_DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<title>Eastern Swordsman 3DGS — Stage 2 v3 (Bregman + ABPG-g + V5) LIVE</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #080d17;
    --surface: #101826;
    --surface-alt: #162032;
    --border: #243248;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --cyan: #22d3ee;
    --emerald: #34d399;
    --gold: #fbbf24;
    --coral: #f87171;
    --violet: #a78bfa;
    --scrollbar-track: #0b1220;
    --scrollbar-thumb: #475569;
    scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);
  }
  @supports not (scrollbar-color: auto) {
    * { scrollbar-width: auto; }
    ::-webkit-scrollbar { width: 10px; height: 10px; }
    ::-webkit-scrollbar-track { background: var(--scrollbar-track); }
    ::-webkit-scrollbar-thumb { background: var(--scrollbar-thumb); border-radius: 5px; }
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: "Segoe UI", system-ui, -apple-system, Roboto, sans-serif;
    line-height: 1.42;
    scrollbar-gutter: stable;
  }
  .page {
    max-inline-size: 1680px;
    margin-inline: auto;
    padding: 14px 18px 28px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .header {
    background: linear-gradient(135deg, #0f172a 0%, #141e33 100%);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 18px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .header-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }
  .title-wrap {
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-inline-size: 0;
  }
  .title {
    margin: 0;
    font-size: 1.18rem;
    font-weight: 700;
    letter-spacing: 0.01em;
    color: #fff6d6;
  }
  .subtitle {
    margin: 0;
    font-size: 0.84rem;
    color: var(--muted);
  }
  .badges-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.80rem;
    font-weight: 700;
    border: 1px solid var(--border);
    background: var(--surface-alt);
    color: var(--text);
  }
  .badge-dot {
    inline-size: 9px;
    block-size: 9px;
    border-radius: 50%;
    background: var(--muted);
  }
  .state-training {
    border-color: rgba(52, 211, 153, 0.6);
    background: rgba(16, 185, 129, 0.14);
    color: #6ee7b7;
  }
  .state-training .badge-dot {
    background: var(--emerald);
    animation: livePulse 1.3s ease-in-out infinite;
  }
  .state-evaluating {
    border-color: rgba(251, 191, 36, 0.6);
    background: rgba(245, 158, 11, 0.14);
    color: #fde68a;
  }
  .state-evaluating .badge-dot { background: var(--gold); }
  .state-completed {
    border-color: rgba(34, 211, 238, 0.6);
    background: rgba(6, 182, 212, 0.16);
    color: #67e8f9;
  }
  .state-completed .badge-dot { background: var(--cyan); }
  @keyframes livePulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.35; transform: scale(0.75); }
  }
  @media (prefers-reduced-motion: reduce) {
    .state-training .badge-dot { animation: none; }
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 8px;
  }
  .kpi {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 11px;
    min-inline-size: 0;
  }
  .kpi-lbl {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .kpi-val {
    font-size: 1.02rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    margin-block-start: 2px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .val-cyan { color: var(--cyan); }
  .val-emerald { color: var(--emerald); }
  .val-gold { color: var(--gold); }
  .val-coral { color: var(--coral); }
  .val-violet { color: var(--violet); }

  .views-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
  }
  @media (max-width: 1180px) {
    .views-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  @media (max-width: 640px) {
    .views-grid { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    min-inline-size: 0;
  }
  .card-head {
    background: var(--surface-alt);
    border-bottom: 1px solid var(--border);
    padding: 8px 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 0.85rem;
    font-weight: 700;
  }
  .card-tag {
    font-size: 0.74rem;
    color: var(--muted);
    font-weight: 600;
  }
  .img-box {
    aspect-ratio: 1 / 1;
    inline-size: 100%;
    background: #0c101a;
    position: relative;
  }
  .img-box img {
    display: block;
    inline-size: 100%;
    block-size: 100%;
    object-fit: contain;
  }

  .charts-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
  }
  @media (max-width: 1060px) {
    .charts-grid { grid-template-columns: 1fr; }
  }
  .chart-body {
    padding: 10px 12px 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    position: relative;
  }
  .canvas-wrap {
    position: relative;
    inline-size: 100%;
    block-size: 310px;
    background: #090e18;
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  .canvas-wrap canvas {
    display: block;
    inline-size: 100%;
    block-size: 100%;
    cursor: crosshair;
  }
  .chart-tooltip {
    position: absolute;
    pointer-events: none;
    background: rgba(15, 23, 42, 0.94);
    border: 1px solid var(--cyan);
    border-radius: 6px;
    padding: 6px 9px;
    font-size: 0.76rem;
    font-variant-numeric: tabular-nums;
    color: var(--text);
    display: none;
    z-index: 5;
    white-space: nowrap;
  }
  .seg-btn-group {
    display: inline-flex;
    border: 1px solid var(--border);
    border-radius: 6px;
    overflow: hidden;
  }
  .seg-btn {
    background: var(--surface);
    color: var(--muted);
    border: 0;
    padding: 4px 9px;
    font-size: 0.75rem;
    font-weight: 600;
    cursor: pointer;
  }
  .seg-btn[aria-pressed="true"] {
    background: rgba(34, 211, 238, 0.2);
    color: var(--cyan);
  }

  .stopper-strip {
    background: #0b111d;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .stopper-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 0.82rem;
  }
  .bar-track {
    position: relative;
    block-size: 18px;
    inline-size: 100%;
    background: #131c2e;
    border: 1px solid var(--border);
    border-radius: 5px;
    overflow: visible;
  }
  .bar-fill {
    block-size: 100%;
    border-radius: 4px;
    transition: inline-size 0.25s ease;
  }
  .bar-eps-line {
    position: absolute;
    inset-block: -4px;
    inline-size: 2px;
    background: var(--coral);
  }
  .patience-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
  }
  .pat-pill {
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--muted);
  }
  .pat-pill.active {
    background: rgba(52, 211, 153, 0.2);
    border-color: var(--emerald);
    color: #6ee7b7;
  }

  .table-wrap {
    overflow: auto;
    max-inline-size: 100%;
    max-block-size: 195px;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: #0b111d;
  }
  table {
    inline-size: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 0.78rem;
    font-variant-numeric: tabular-nums;
  }
  thead {
    position: sticky;
    inset-block-start: 0;
    z-index: 1;
    background: var(--surface-alt);
  }
  th, td {
    padding: 6px 9px;
    border-bottom: 1px solid #1d293d;
    text-align: left;
    white-space: nowrap;
  }
  th { color: var(--muted); font-weight: 700; }
  td.num, th.num { text-align: right; }

  .bottom-section {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .summary-banner {
    background: #0b1322;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 14px;
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 10px;
    font-size: 0.84rem;
  }
  .viewer-links {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 10px;
  }
  .viewer-btn {
    display: flex;
    flex-direction: column;
    gap: 4px;
    padding: 12px 14px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--surface-alt);
    color: var(--text);
    text-decoration: none;
    transition: border-color 0.15s ease, transform 0.15s ease;
  }
  .viewer-btn.ready {
    border-color: rgba(52, 211, 153, 0.55);
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(6, 182, 212, 0.10));
  }
  .viewer-btn.ready:hover {
    border-color: var(--emerald);
    transform: translateY(-1px);
  }
  .viewer-btn.pending {
    opacity: 0.62;
  }
  .viewer-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #fff6d6;
  }
  .viewer-sub {
    font-size: 0.78rem;
    color: var(--muted);
  }
  .viewer-state {
    font-size: 0.75rem;
    font-weight: 700;
    color: var(--emerald);
  }
  .viewer-btn.pending .viewer-state { color: var(--gold); }
</style>
</head>
<body>
<main class="page">
  <header class="header">
    <div class="header-top">
      <div class="title-wrap">
        <h1 class="title">Eastern Swordsman 3DGS — Stage 2 v3 (Bregman + ABPG-g + V5) LIVE</h1>
        <p class="subtitle">
          Bảng điều khiển nội bộ (không pop-up) | Dataset: <span id="datasetTag">--</span> |
          Bregman Opacity + ABPG-g SH2 + Non-Monotone Damping + EMA Stopper |
          Đối chứng: Bản 36 ảnh cũ (35.56 dB / 503.7s) &amp; v2 Hybrid (37.56 dB)
        </p>
      </div>
      <div class="badges-row">
        <span id="runBadge" class="badge state-initializing">
          <span class="badge-dot" aria-hidden="true"></span>
          <span id="runBadgeText">ĐANG KHỞI TẠO</span>
        </span>
        <span id="branchBadge" class="badge">Nhánh: --</span>
        <span id="phaseBadge" class="badge">Pha: --</span>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi"><div class="kpi-lbl">Bước hiện tại (Global / Pha)</div><div id="kpiStep" class="kpi-val val-cyan">--</div></div>
      <div class="kpi"><div class="kpi-lbl">Thời gian / Tốc độ</div><div id="kpiTime" class="kpi-val">--</div></div>
      <div class="kpi"><div class="kpi-lbl">Số đốm hoạt động (Splats)</div><div id="kpiSplats" class="kpi-val val-emerald">--</div></div>
      <div class="kpi"><div class="kpi-lbl">VRAM Đỉnh / Hiện tại</div><div id="kpiVram" class="kpi-val">--</div></div>
      <div class="kpi"><div class="kpi-lbl">Max KKT Residual</div><div id="kpiKkt" class="kpi-val val-gold">--</div></div>
      <div class="kpi"><div class="kpi-lbl">Nhóm Chấp nhận / Từ chối</div><div id="kpiAccRej" class="kpi-val">--</div></div>
      <div class="kpi"><div class="kpi-lbl">Monitor PSNR (8 góc @bg=0.12)</div><div id="kpiPsnr" class="kpi-val val-emerald">--</div></div>
      <div class="kpi"><div class="kpi-lbl">Monitor Loss / EMA Loss</div><div id="kpiLoss" class="kpi-val val-cyan">--</div></div>
      <div class="kpi"><div class="kpi-lbl">Damping λ / ABPG G_sh</div><div id="kpiDamp" class="kpi-val val-violet">--</div></div>
      <div class="kpi"><div class="kpi-lbl">Restarts (SH / Geom)</div><div id="kpiRestarts" class="kpi-val val-gold">--</div></div>
    </div>
  </header>

  <section class="views-grid" aria-label="4 góc nhìn trực tiếp">
    <article class="card">
      <div class="card-head"><span>1. Mặt trước / Toàn cảnh (Live)</span><span class="card-tag">bg=0.12</span></div>
      <div class="img-box"><img id="imgFront" src="/live/front.jpg?s=0" alt="Mặt trước Toàn cảnh Live"></div>
    </article>
    <article class="card">
      <div class="card-head"><span>2. Zoom Mặt &amp; Trâm 2.5×</span><span class="card-tag">Chi tiết SH2</span></div>
      <div class="img-box"><img id="imgZoom" src="/live/zoom_face.jpg?s=0" alt="Zoom Mặt và Trâm 2.5x"></div>
    </article>
    <article class="card">
      <div class="card-head"><span>3. Mặt sau / Góc phụ (Live)</span><span class="card-tag">Đa góc</span></div>
      <div class="img-box"><img id="imgBot" src="/live/underside.jpg?s=0" alt="Mặt sau Góc phụ Live"></div>
    </article>
    <article class="card">
      <div class="card-head"><span>4. Bản đồ sai số |Render - GT| × 5</span><span class="card-tag">Turbo</span></div>
      <div class="img-box"><img id="imgErr" src="/live/errmap.jpg?s=0" alt="Bản đồ sai số Turbo"></div>
    </article>
  </section>

  <section class="charts-grid" aria-label="Biểu đồ hội tụ thời gian thực">
    <article class="card">
      <div class="card-head">
        <span>Biểu đồ 1: PSNR (dB) theo Thời gian / Bước</span>
        <div class="seg-btn-group" role="group" aria-label="Chọn trục hoành biểu đồ PSNR">
          <button id="btnAxisTime" class="seg-btn" type="button" aria-pressed="true">Theo Thời gian (s)</button>
          <button id="btnAxisStep" class="seg-btn" type="button" aria-pressed="false">Theo Bước</button>
        </div>
      </div>
      <div class="chart-body">
        <div class="canvas-wrap">
          <canvas id="chartPsnr"></canvas>
          <div id="tipPsnr" class="chart-tooltip"></div>
        </div>
      </div>
    </article>

    <article class="card">
      <div class="card-head">
        <span>Biểu đồ 2: EMA Loss &amp; Thước Dừng Hội Tụ Δ_EMA &lt;= ε</span>
        <span id="stopReasonTag" class="card-tag">--</span>
      </div>
      <div class="chart-body">
        <div class="canvas-wrap">
          <canvas id="chartEma"></canvas>
          <div id="tipEma" class="chart-tooltip"></div>
        </div>

        <div class="stopper-strip">
          <div class="stopper-row">
            <span id="deltaLabel">Δ_EMA: -- | Ngưỡng ε: --</span>
            <span id="ratioLabel" style="font-weight:700; color:var(--cyan)">--</span>
          </div>
          <div class="bar-track" aria-label="Thanh đo Δ_EMA so với ngưỡng ε">
            <div id="deltaBarFill" class="bar-fill" style="inline-size: 0%; background: var(--cyan);"></div>
            <div id="deltaEpsMark" class="bar-eps-line" style="inset-inline-start: 42%;"></div>
          </div>
          <div class="patience-row" id="patiencePills">
            <span class="pat-pill" id="pat0">0/1</span>
            <span class="pat-pill" id="pat1">1/1</span>
            <span class="pat-pill" id="patConv">ĐÃ HỘI TỤ &lt;= ε</span>
          </div>
        </div>

        <div class="table-wrap" tabindex="0" role="region" aria-labelledby="phaseTableCaption">
          <table>
            <caption id="phaseTableCaption" style="display:none">Bảng lý do dừng theo từng pha</caption>
            <thead>
              <tr>
                <th scope="col">Nhánh</th>
                <th scope="col">Pha</th>
                <th scope="col" class="num">Bước / Trần</th>
                <th scope="col">Lý do dừng</th>
                <th scope="col" class="num">PSNR tốt nhất</th>
                <th scope="col" class="num">Splats</th>
                <th scope="col" class="num">Thời gian</th>
              </tr>
            </thead>
            <tbody id="phaseTableBody">
              <tr><td colspan="7" style="color:var(--muted)">Chưa có pha nào hoàn tất...</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </article>
  </section>

  <section class="bottom-section" aria-label="Tổng kết và Trình xem WebGL 2.0 Offline">
    <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px;">
      <strong style="font-size:0.96rem; color:#fff6d6;">Kết Quả Tổng Hợp Stage 2 v3 &amp; Trình Xem 3D WebGL 2.0 Offline</strong>
      <span id="pollInfo" style="font-size:0.78rem; color:var(--muted);">Đang kết nối /api/status...</span>
    </div>
    <div id="summaryBanner" class="summary-banner">
      <div><strong>Đang chờ hoàn tất đánh giá @1024px 36 góc...</strong><br><span style="color:var(--muted)">Mốc cần vượt: Bản 36 ảnh cũ = 35.556 dB trong 503.74s</span></div>
    </div>
    <div id="viewerLinks" class="viewer-links"></div>
  </section>
</main>

<script>
(function () {
  "use strict";

  let xAxisMode = "time";
  let lastFrameSeq = -1;
  let latestStatus = null;

  const btnTime = document.getElementById("btnAxisTime");
  const btnStep = document.getElementById("btnAxisStep");
  const chartPsnr = document.getElementById("chartPsnr");
  const chartEma = document.getElementById("chartEma");
  const tipPsnr = document.getElementById("tipPsnr");
  const tipEma = document.getElementById("tipEma");

  btnTime.addEventListener("click", function () {
    xAxisMode = "time";
    btnTime.setAttribute("aria-pressed", "true");
    btnStep.setAttribute("aria-pressed", "false");
    if (latestStatus) drawAllCharts(latestStatus);
  });
  btnStep.addEventListener("click", function () {
    xAxisMode = "step";
    btnTime.setAttribute("aria-pressed", "false");
    btnStep.setAttribute("aria-pressed", "true");
    if (latestStatus) drawAllCharts(latestStatus);
  });

  function fmtNum(v, digits) {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "--";
    return Number(v).toFixed(digits);
  }

  function fmtInt(v) {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "--";
    return Math.round(Number(v)).toLocaleString("en-US");
  }

  function setRunBadge(runState) {
    const el = document.getElementById("runBadge");
    const txt = document.getElementById("runBadgeText");
    el.className = "badge";
    if (runState === "training") {
      el.classList.add("state-training");
      txt.textContent = "● ĐANG HUẤN LUYỆN TRỰC TIẾP";
    } else if (runState === "evaluating") {
      el.classList.add("state-evaluating");
      txt.textContent = "◆ ĐANG CHẤM @1024px";
    } else if (runState === "completed") {
      el.classList.add("state-completed");
      txt.textContent = "✓ HOÀN TẤT";
    } else {
      txt.textContent = "◌ ĐANG KHỞI TẠO";
    }
  }

  function sizeCanvasToDisplay(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(260, Math.round(rect.width));
    const h = Math.max(180, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h };
  }

  function drawLineSeries(ctx, pts, mapX, mapY, color, width, dashed) {
    if (!pts || pts.length === 0) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    if (dashed) ctx.setLineDash(dashed);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < pts.length; i++) {
      const x = mapX(pts[i].x);
      const y = mapY(pts[i].y);
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
    ctx.setLineDash([]);
    const last = pts[pts.length - 1];
    if (last && Number.isFinite(last.x) && Number.isFinite(last.y)) {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(mapX(last.x), mapY(last.y), 4.0, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  function drawPsnrChart(st, hoverClientX) {
    const info = sizeCanvasToDisplay(chartPsnr);
    const ctx = info.ctx, w = info.w, h = info.h;
    ctx.clearRect(0, 0, w, h);

    const ml = 52, mr = 18, mt = 32, mb = 30;
    const pw = Math.max(40, w - ml - mr);
    const ph = Math.max(40, h - mt - mb);

    const bm = st.benchmarks || {};
    const oldPsnr = Number(bm.old_36_psnr_db || 35.556);
    const oldTime = Number(bm.old_36_time_s || 503.74);
    const v2Psnr = Number(bm.v2_hybrid_psnr_db || 37.560);

    const bHist = Array.isArray(st.baseline_history) ? st.baseline_history : [];
    const hHist = Array.isArray(st.hybrid_history) ? st.hybrid_history : [];

    const toPt = function (row) {
      const x = xAxisMode === "time" ? Number(row.wall_s || 0) : Number(row.global_step || row.step || 0);
      const y = Number(row.monitor_psnr);
      return { x: x, y: y, row: row };
    };
    const bPts = bHist.map(toPt).filter(function (p) { return Number.isFinite(p.y); });
    const hPts = hHist.map(toPt).filter(function (p) { return Number.isFinite(p.y); });

    let xMax = xAxisMode === "time" ? 60.0 : 60.0;
    let yMin = 28.0, yMax = Math.max(38.0, oldPsnr + 1.5);
    const allPts = bPts.concat(hPts);
    for (let i = 0; i < allPts.length; i++) {
      if (allPts[i].x > xMax) xMax = allPts[i].x;
      if (allPts[i].y - 0.8 < yMin) yMin = Math.floor(allPts[i].y - 1.0);
      if (allPts[i].y + 1.2 > yMax) yMax = Math.ceil(allPts[i].y + 1.2);
    }
    xMax = Math.max(xMax * 1.04, 1.0);
    if (yMax - yMin < 4.0) yMax = yMin + 4.0;

    const mapX = function (x) { return ml + (x / xMax) * pw; };
    const mapY = function (y) { return mt + ph - ((y - yMin) / (yMax - yMin)) * ph; };

    ctx.fillStyle = "#080d16";
    ctx.fillRect(ml, mt, pw, ph);
    ctx.strokeStyle = "#223047";
    ctx.lineWidth = 1;
    ctx.strokeRect(ml, mt, pw, ph);

    ctx.font = "11px sans-serif";
    const yTicks = 5;
    for (let i = 0; i <= yTicks; i++) {
      const f = i / yTicks;
      const yv = yMin + f * (yMax - yMin);
      const py = mapY(yv);
      if (i > 0 && i < yTicks) {
        ctx.strokeStyle = "#192336";
        ctx.beginPath(); ctx.moveTo(ml, py); ctx.lineTo(ml + pw, py); ctx.stroke();
      }
      ctx.fillStyle = "#94a3b8";
      ctx.textAlign = "right";
      ctx.fillText(yv.toFixed(1), ml - 6, py + 4);
    }
    const xTicks = 5;
    for (let i = 0; i <= xTicks; i++) {
      const f = i / xTicks;
      const xv = f * xMax;
      const px = mapX(xv);
      if (i > 0 && i < xTicks) {
        ctx.strokeStyle = "#192336";
        ctx.beginPath(); ctx.moveTo(px, mt); ctx.lineTo(px, mt + ph); ctx.stroke();
      }
      ctx.fillStyle = "#94a3b8";
      ctx.textAlign = "center";
      ctx.fillText(xAxisMode === "time" ? Math.round(xv) + "s" : String(Math.round(xv)), px, mt + ph + 17);
    }

    function drawRefH(val, col, dash, lbl) {
      if (val < yMin || val > yMax) return;
      const py = mapY(val);
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.5;
      ctx.setLineDash(dash);
      ctx.beginPath(); ctx.moveTo(ml, py); ctx.lineTo(ml + pw, py); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = col;
      ctx.textAlign = "left";
      ctx.font = "bold 11px sans-serif";
      ctx.fillText(lbl, ml + 6, Math.max(mt + 12, py - 5));
      ctx.restore();
    }
    drawRefH(oldPsnr, "#fbbf24", [8, 5], "Old 36: " + oldPsnr.toFixed(2) + " dB (" + oldTime.toFixed(1) + "s)");
    if (v2Psnr <= yMax) {
      drawRefH(v2Psnr, "#a78bfa", [3, 4], "v2 Hybrid (uniform36): " + v2Psnr.toFixed(2) + " dB");
    }

    if (xAxisMode === "time" && oldTime <= xMax) {
      const vx = mapX(oldTime);
      ctx.save();
      ctx.strokeStyle = "rgba(251, 191, 36, 0.55)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(vx, mt); ctx.lineTo(vx, mt + ph); ctx.stroke();
      ctx.restore();
    }

    drawLineSeries(ctx, bPts, mapX, mapY, "#22d3ee", 2.0, [7, 4]);
    drawLineSeries(ctx, hPts, mapX, mapY, "#34d399", 2.6, null);

    ctx.font = "bold 11px sans-serif";
    ctx.textAlign = "left";
    ctx.fillStyle = "#22d3ee";
    ctx.fillText("--- v3 Baseline", ml, 18);
    ctx.fillStyle = "#34d399";
    ctx.fillText("━━ v3 Bregman + ABPG-g + V5", ml + 120, 18);

    if (hoverClientX !== null && allPts.length > 0) {
      const rect = chartPsnr.getBoundingClientRect();
      const lx = hoverClientX - rect.left;
      if (lx >= ml && lx <= ml + pw) {
        const targetX = ((lx - ml) / pw) * xMax;
        const nearest = function (arr) {
          if (!arr.length) return null;
          let best = arr[0], bd = Math.abs(arr[0].x - targetX);
          for (let i = 1; i < arr.length; i++) {
            const d = Math.abs(arr[i].x - targetX);
            if (d < bd) { bd = d; best = arr[i]; }
          }
          return best;
        };
        const nb = nearest(bPts);
        const nh = nearest(hPts);
        ctx.strokeStyle = "rgba(226, 232, 240, 0.35)";
        ctx.beginPath(); ctx.moveTo(lx, mt); ctx.lineTo(lx, mt + ph); ctx.stroke();

        const lines = [];
        if (nh) lines.push("v3 Hybrid: " + nh.y.toFixed(2) + " dB @ " + nh.x.toFixed(1) + (xAxisMode === "time" ? "s" : " upd"));
        if (nb) lines.push("v3 Baseline: " + nb.y.toFixed(2) + " dB @ " + nb.x.toFixed(1) + (xAxisMode === "time" ? "s" : " upd"));
        tipPsnr.textContent = lines.join(" | ");
        tipPsnr.style.display = "block";
        tipPsnr.style.left = Math.min(w - 230, Math.max(ml, lx + 10)) + "px";
        tipPsnr.style.top = (mt + 8) + "px";
      } else {
        tipPsnr.style.display = "none";
      }
    }
  }

  function drawEmaChart(st, hoverClientX) {
    const info = sizeCanvasToDisplay(chartEma);
    const ctx = info.ctx, w = info.w, h = info.h;
    ctx.clearRect(0, 0, w, h);

    const ml = 54, mr = 54, mt = 30, mb = 28;
    const pw = Math.max(40, w - ml - mr);
    const ph = Math.max(40, h - mt - mb);

    const bHist = Array.isArray(st.baseline_history) ? st.baseline_history : [];
    const hHist = Array.isArray(st.hybrid_history) ? st.hybrid_history : [];

    const extractEma = function (arr) {
      return arr.map(function (r) {
        const y = r.ema_loss !== undefined && r.ema_loss !== null ? Number(r.ema_loss) : Number(r.monitor_loss);
        return { x: Number(r.wall_s || 0), y: y, row: r };
      }).filter(function (p) { return Number.isFinite(p.y); });
    };
    const extractDelta = function (arr) {
      return arr.map(function (r) {
        const d = r.rel_delta_ema !== undefined && r.rel_delta_ema !== null ? Number(r.rel_delta_ema) : Number(r.rel_delta);
        const ep = Number(r.eps);
        return { x: Number(r.wall_s || 0), y: d > 0 ? Math.log10(d) : NaN, raw: d, epsLog: ep > 0 ? Math.log10(ep) : NaN, eps: ep };
      }).filter(function (p) { return Number.isFinite(p.y); });
    };

    const bEma = extractEma(bHist);
    const hEma = extractEma(hHist);
    const hDel = extractDelta(hHist.length ? hHist : bHist);

    let xMax = 30.0;
    let lMin = 0.0, lMax = 0.06;
    const allE = bEma.concat(hEma);
    if (allE.length) {
      lMin = Math.max(0, Math.min.apply(null, allE.map(function (p) { return p.y; })) * 0.88);
      lMax = Math.max.apply(null, allE.map(function (p) { return p.y; })) * 1.12;
      if (lMax - lMin < 1e-4) lMax = lMin + 0.01;
      for (let i = 0; i < allE.length; i++) if (allE[i].x > xMax) xMax = allE[i].x;
    }
    xMax = Math.max(xMax * 1.04, 1.0);

    const dLogs = hDel.map(function (p) { return p.y; }).concat(hDel.map(function (p) { return p.epsLog; })).filter(Number.isFinite);
    let dMin = -4.2, dMax = -0.8;
    if (dLogs.length) {
      dMin = Math.min(-4.2, Math.floor(Math.min.apply(null, dLogs) - 0.3));
      dMax = Math.max(-0.8, Math.ceil(Math.max.apply(null, dLogs) + 0.3));
    }

    const mapX = function (x) { return ml + (x / xMax) * pw; };
    const mapL = function (v) { return mt + ph - ((v - lMin) / (lMax - lMin)) * ph; };
    const mapD = function (lv) { return mt + ph - ((lv - dMin) / (dMax - dMin)) * ph; };

    ctx.fillStyle = "#080d16";
    ctx.fillRect(ml, mt, pw, ph);
    ctx.strokeStyle = "#223047";
    ctx.strokeRect(ml, mt, pw, ph);

    ctx.font = "11px sans-serif";
    for (let i = 0; i <= 4; i++) {
      const f = i / 4;
      const py = mt + ph - f * ph;
      if (i > 0 && i < 4) {
        ctx.strokeStyle = "#192336";
        ctx.beginPath(); ctx.moveTo(ml, py); ctx.lineTo(ml + pw, py); ctx.stroke();
      }
      ctx.fillStyle = "#34d399";
      ctx.textAlign = "right";
      ctx.fillText((lMin + f * (lMax - lMin)).toFixed(4), ml - 5, py + 4);

      const dExp = dMin + f * (dMax - dMin);
      ctx.fillStyle = "#f87171";
      ctx.textAlign = "left";
      ctx.fillText("1e" + dExp.toFixed(1), ml + pw + 5, py + 4);
    }
    for (let i = 0; i <= 5; i++) {
      const xv = (i / 5) * xMax;
      const px = mapX(xv);
      ctx.fillStyle = "#94a3b8";
      ctx.textAlign = "center";
      ctx.fillText(Math.round(xv) + "s", px, mt + ph + 16);
    }

    if (hDel.length >= 2) {
      ctx.save();
      ctx.strokeStyle = "#f87171";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < hDel.length; i++) {
        if (!Number.isFinite(hDel[i].epsLog)) continue;
        const x = mapX(hDel[i].x), y = mapD(hDel[i].epsLog);
        if (!started) { ctx.moveTo(x, y); started = true; }
        else { ctx.lineTo(x, y); }
      }
      ctx.stroke();
      ctx.restore();
    }

    drawLineSeries(ctx, bEma, mapX, mapL, "#22d3ee", 1.8, [6, 4]);
    drawLineSeries(ctx, hEma, mapX, mapL, "#34d399", 2.4, null);
    drawLineSeries(ctx, hDel, mapX, mapD, "#fbbf24", 1.7, [2, 3]);

    ctx.font = "bold 11px sans-serif";
    ctx.textAlign = "left";
    ctx.fillStyle = "#34d399";
    ctx.fillText("━━ EMA Loss", ml, 18);
    ctx.fillStyle = "#fbbf24";
    ctx.fillText("··· Δ_EMA", ml + 95, 18);
    ctx.fillStyle = "#f87171";
    ctx.fillText("--- Ngưỡng ε", ml + 170, 18);

    if (hoverClientX !== null && allE.length > 0) {
      const rect = chartEma.getBoundingClientRect();
      const lx = hoverClientX - rect.left;
      if (lx >= ml && lx <= ml + pw) {
        const targetX = ((lx - ml) / pw) * xMax;
        const src = hEma.length ? hEma : bEma;
        let best = src[0], bd = Math.abs(src[0].x - targetX);
        for (let i = 1; i < src.length; i++) {
          const d = Math.abs(src[i].x - targetX);
          if (d < bd) { bd = d; best = src[i]; }
        }
        const r = best.row;
        const rd = r.rel_delta_ema !== undefined && r.rel_delta_ema !== null ? Number(r.rel_delta_ema) : Number(r.rel_delta);
        tipEma.textContent = "t=" + best.x.toFixed(1) + "s | EMA=" + best.y.toFixed(5) + " | Δ=" + (Number.isFinite(rd) ? rd.toExponential(2) : "--");
        tipEma.style.display = "block";
        tipEma.style.left = Math.min(w - 230, Math.max(ml, lx + 10)) + "px";
        tipEma.style.top = (mt + 8) + "px";
      } else {
        tipEma.style.display = "none";
      }
    }
  }

  function drawAllCharts(st) {
    drawPsnrChart(st, null);
    drawEmaChart(st, null);
  }

  chartPsnr.addEventListener("mousemove", function (ev) { if (latestStatus) drawPsnrChart(latestStatus, ev.clientX); });
  chartPsnr.addEventListener("mouseleave", function () { tipPsnr.style.display = "none"; });
  chartEma.addEventListener("mousemove", function (ev) { if (latestStatus) drawEmaChart(latestStatus, ev.clientX); });
  chartEma.addEventListener("mouseleave", function () { tipEma.style.display = "none"; });
  window.addEventListener("resize", function () { if (latestStatus) drawAllCharts(latestStatus); });

  function updateStopperGauge(st) {
    const rd = st.rel_delta_ema;
    const eps = Number(st.eps || 0);
    const consec = Number(st.consec_eps || 0);
    const patience = Math.max(1, Number(st.patience || 1));

    document.getElementById("stopReasonTag").textContent = st.stop_info || "--";
    document.getElementById("deltaLabel").textContent =
      "Δ_EMA = " + (rd !== null && rd !== undefined ? Number(rd).toExponential(2) : "--") +
      " | Ngưỡng ε = " + (eps > 0 ? eps.toExponential(2) : "--");

    const fill = document.getElementById("deltaBarFill");
    const epsMark = document.getElementById("deltaEpsMark");
    const ratioLbl = document.getElementById("ratioLabel");

    if (eps > 0) {
      const loLog = Math.log10(eps * 0.1);
      const hiLog = Math.log10(eps * 40.0);
      const epsPct = ((Math.log10(eps) - loLog) / (hiLog - loLog)) * 100;
      epsMark.style.insetInlineStart = epsPct.toFixed(1) + "%";

      if (rd !== null && rd !== undefined && Number(rd) >= 0) {
        const clamped = Math.max(eps * 0.1, Math.min(eps * 40.0, Number(rd)));
        const pct = ((Math.log10(clamped) - loLog) / (hiLog - loLog)) * 100;
        fill.style.inlineSize = Math.max(2, pct).toFixed(1) + "%";
        const ratio = Number(rd) / eps;
        if (ratio <= 1.0) {
          fill.style.background = "var(--emerald)";
          ratioLbl.style.color = "var(--emerald)";
          ratioLbl.textContent = ratio.toFixed(2) + "× ε (Đạt ngưỡng!)";
        } else if (ratio <= 3.0) {
          fill.style.background = "var(--gold)";
          ratioLbl.style.color = "var(--gold)";
          ratioLbl.textContent = ratio.toFixed(2) + "× ε";
        } else {
          fill.style.background = "var(--coral)";
          ratioLbl.style.color = "var(--coral)";
          ratioLbl.textContent = ratio.toFixed(2) + "× ε";
        }
      } else {
        fill.style.inlineSize = "0%";
        ratioLbl.textContent = "Đang khởi động EMA";
      }
    }

    const p0 = document.getElementById("pat0");
    const p1 = document.getElementById("pat1");
    const pC = document.getElementById("patConv");
    p0.textContent = "0/" + patience;
    p1.textContent = "1/" + patience;
    p0.classList.toggle("active", consec === 0 && eps > 0);
    p1.classList.toggle("active", consec >= 1 && consec < patience);
    pC.classList.toggle("active", consec >= patience || String(st.stop_info || "").indexOf("CONVERG") >= 0 || String(st.stop_info || "").indexOf("HỘI TỤ") >= 0);
  }

  function updatePhaseTable(st) {
    const tbody = document.getElementById("phaseTableBody");
    const rows = Array.isArray(st.phase_stop_rows) ? st.phase_stop_rows : [];
    if (rows.length === 0) {
      tbody.innerHTML = '<tr><td colspan="7" style="color:var(--muted)">Đang chạy pha đầu tiên...</td></tr>';
      return;
    }
    tbody.innerHTML = rows.map(function (r) {
      const reason = String(r.stop_reason || "--");
      const reasonCol = reason.indexOf("eps") >= 0 ? "var(--emerald)" : "var(--gold)";
      return "<tr>" +
        "<td>" + escapeHtml(r.branch_label || r.branch_id || "--") + "</td>" +
        "<td>" + escapeHtml(r.phase_name || "--") + "</td>" +
        '<td class="num">' + fmtInt(r.phase_updates) + " / " + fmtInt(r.max_updates) + "</td>" +
        '<td style="font-weight:700; color:' + reasonCol + '">' + escapeHtml(reason) + "</td>" +
        '<td class="num">' + fmtNum(r.best_monitor_psnr, 2) + " dB</td>" +
        '<td class="num">' + fmtInt(r.n_gaussians_after_grow || r.n_splats) + "</td>" +
        '<td class="num">' + fmtNum(r.elapsed_s, 1) + "s</td>" +
      "</tr>";
    }).join("");
  }

  function updateViewersAndSummary(st) {
    const wrap = document.getElementById("viewerLinks");
    const viewers = Array.isArray(st.viewers) ? st.viewers : [];
    wrap.innerHTML = viewers.map(function (v) {
      const cls = v.exists ? "viewer-btn ready" : "viewer-btn pending";
      const stateTxt = v.exists ? ("✓ Sẵn sàng (" + fmtNum(v.size_mb, 2) + " MB) — Nhấn để mở") : "◌ Chờ sinh sau khi huấn luyện xong";
      return '<a class="' + cls + '" href="' + escapeAttr(v.url) + '" target="_blank" rel="noopener">' +
        '<span class="viewer-title">' + escapeHtml(v.title) + "</span>" +
        '<span class="viewer-sub">' + escapeHtml(v.subtitle) + "</span>" +
        '<span class="viewer-state">' + escapeHtml(stateTxt) + "</span>" +
      "</a>";
    }).join("");

    const banner = document.getElementById("summaryBanner");
    const fs = st.final_summary;
    if (!fs) return;
    const hyb = fs.v3_hybrid || fs.v5_hybrid;
    const base = fs.baseline;
    const beat = Boolean(fs.beat_old_36_views);
    let html = "";
    if (hyb && hyb.overall) {
      html += "<div><strong>v3 Bregman + ABPG-g + V5</strong><br>" +
        '<span style="color:var(--emerald); font-weight:700;">' + fmtNum(hyb.overall.mean_psnr_db, 3) + " dB @1024px</span> | " +
        fmtNum(hyb.wall_seconds, 1) + "s | " + fmtInt(hyb.final_active_splats) + " splats | SSIM " + fmtNum(hyb.overall.mean_ssim, 4) + "</div>";
    }
    if (base && base.overall) {
      html += "<div><strong>v3 Baseline</strong><br>" +
        '<span style="color:var(--cyan); font-weight:700;">' + fmtNum(base.overall.mean_psnr_db, 3) + " dB @1024px</span> | " +
        fmtNum(base.wall_seconds, 1) + "s | " + fmtInt(base.final_active_splats) + " splats | SSIM " + fmtNum(base.overall.mean_ssim, 4) + "</div>";
    }
    html += "<div><strong>Đối chứng Bản 36 ảnh cũ (503.74s / 35.556 dB)</strong><br>" +
      '<span style="font-weight:700; color:' + (beat ? "var(--emerald)" : "var(--gold)") + '">' +
      (beat ? "✓ ĐÃ VƯỢT CẢ ĐỘ NÉT LẪN TỐC ĐỘ!" : "Kết quả đối chứng đã hoàn tất") + "</span></div>";
    banner.innerHTML = html;
  }

  function escapeHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  function escapeAttr(s) {
    return escapeHtml(s);
  }

  function applyStatus(st) {
    latestStatus = st;
    setRunBadge(st.run_state);
    document.getElementById("datasetTag").textContent = st.dataset || "multiscale36";
    document.getElementById("branchBadge").textContent = "Nhánh: " + (st.active_branch_label || st.active_branch || "--");
    document.getElementById("phaseBadge").textContent = "Pha: " + (st.phase_name || "--");

    document.getElementById("kpiStep").textContent =
      fmtInt(st.global_step) + " (pha " + fmtInt(st.phase_step) + "/" + fmtInt(st.max_phase_updates) + ")";
    document.getElementById("kpiTime").textContent =
      fmtNum(st.wall_s, 1) + "s (" + fmtNum(st.step_per_s, 2) + " b/s)";
    document.getElementById("kpiSplats").textContent = fmtInt(st.n_splats);
    document.getElementById("kpiVram").textContent = fmtNum(st.vram_mb, 1) + " MB";
    document.getElementById("kpiKkt").textContent =
      st.max_kkt !== null && st.max_kkt !== undefined ? Number(st.max_kkt).toExponential(2) : "--";
    document.getElementById("kpiAccRej").textContent = fmtInt(st.acc_groups) + " / " + fmtInt(st.rej_groups);
    document.getElementById("kpiPsnr").textContent = fmtNum(st.monitor_psnr, 2) + " dB";
    document.getElementById("kpiLoss").textContent =
      fmtNum(st.monitor_loss, 5) + " / " + fmtNum(st.ema_loss, 5);
    document.getElementById("kpiDamp").textContent =
      fmtNum(st.lam, 3) + " / " + fmtNum(st.G_sh, 3);
    document.getElementById("kpiRestarts").textContent =
      fmtInt(st.abpg_sh_restarts) + " / " + fmtInt(st.geom_rs_restarts);

    const seq = Number(st.frame_seq || 0);
    if (seq !== lastFrameSeq) {
      lastFrameSeq = seq;
      const q = "?s=" + seq;
      document.getElementById("imgFront").src = "/live/front.jpg" + q;
      document.getElementById("imgZoom").src = "/live/zoom_face.jpg" + q;
      document.getElementById("imgBot").src = "/live/underside.jpg" + q;
      document.getElementById("imgErr").src = "/live/errmap.jpg" + q;
    }

    drawAllCharts(st);
    updateStopperGauge(st);
    updatePhaseTable(st);
    updateViewersAndSummary(st);

    document.getElementById("pollInfo").textContent =
      "Cập nhật lúc " + new Date().toLocaleTimeString("vi-VN") + " | frame #" + seq;
  }

  async function pollLoop() {
    try {
      const resp = await fetch("/api/status", { cache: "no-store" });
      if (resp.ok) {
        const data = await resp.json();
        applyStatus(data);
      }
    } catch (err) {
      document.getElementById("pollInfo").textContent = "Đang chờ server HTTP...";
    }
    window.setTimeout(pollLoop, 800);
  }

  pollLoop();
})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Local ThreadingHTTPServer (Never Auto-Opens Browser Windows)
# ---------------------------------------------------------------------------
def _make_default_status(work_dir: Path, dataset: str = "multiscale36") -> dict[str, Any]:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset,
        "run_state": "initializing",
        "active_branch": "idle",
        "active_branch_label": "Chờ khởi động",
        "phase_name": "--",
        "global_step": 0,
        "phase_step": 0,
        "max_phase_updates": 0,
        "wall_s": 0.0,
        "step_per_s": 0.0,
        "n_splats": 0,
        "vram_mb": 0.0,
        "max_kkt": 0.0,
        "acc_groups": 0,
        "rej_groups": 0,
        "monitor_psnr": None,
        "monitor_loss": None,
        "ema_loss": None,
        "rel_delta_ema": None,
        "eps": 0.0,
        "consec_eps": 0,
        "patience": 1,
        "lam": 2.45,
        "G_sh": 1.0,
        "theta_sh": 0.0,
        "abpg_sh_restarts": 0,
        "geom_rs_restarts": 0,
        "stop_info": "Đang chờ...",
        "frame_seq": 0,
        "baseline_history": [],
        "hybrid_history": [],
        "phase_stop_rows": [],
        "benchmarks": dict(BENCHMARKS),
        "final_summary": None,
        "viewers": _build_viewer_links(work_dir),
    }


def _is_port_listening(host: str, port: int) -> bool:
    """Detect an already-listening HTTP daemon (avoids Windows SO_REUSEADDR double-bind)."""
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "", "::") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.35)
        return sock.connect_ex((probe_host, int(port))) == 0


def _create_http_server(work_dir: Path, host: str, port: int) -> ThreadingHTTPServer:
    work_root = Path(work_dir).resolve()
    live_root = (work_root / "live_state").resolve()
    live_root.mkdir(parents=True, exist_ok=True)
    html_bytes = LIVE_DASHBOARD_HTML.encode("utf-8")

    class ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    class LiveDashboardHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(self, status: int, content_type: str, body: bytes, no_store: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if no_store:
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            req_path = unquote(parsed.path)

            if req_path in ("/", "/index.html"):
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html_bytes, no_store=True)
                return

            if req_path == "/api/status":
                status_file = live_root / "status.json"
                if status_file.is_file():
                    try:
                        data = json.loads(status_file.read_text(encoding="utf-8"))
                    except Exception:
                        data = _make_default_status(work_root)
                else:
                    data = _make_default_status(work_root)
                data["viewers"] = _build_viewer_links(work_root)
                data.setdefault("benchmarks", dict(BENCHMARKS))
                body = json.dumps(_sanitize_json(data), ensure_ascii=False, allow_nan=False).encode("utf-8")
                self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", body, no_store=True)
                return

            if req_path.startswith("/live/"):
                fname = req_path[len("/live/") :]
                if "/" in fname or "\\" in fname or fname not in ("front.jpg", "zoom_face.jpg", "underside.jpg", "errmap.jpg"):
                    self._send_bytes(HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"Not found")
                    return
                jpg_path = live_root / fname
                if jpg_path.is_file():
                    try:
                        raw = jpg_path.read_bytes()
                        self._send_bytes(HTTPStatus.OK, "image/jpeg", raw, no_store=True)
                        return
                    except PermissionError:
                        pass
                self._send_bytes(HTTPStatus.OK, "image/jpeg", _get_placeholder_jpg_bytes(), no_store=True)
                return

            if req_path.startswith("/viewers/"):
                rel = req_path[len("/viewers/") :].lstrip("/\\")
                if not rel or ".." in Path(rel).parts:
                    self._send_bytes(HTTPStatus.FORBIDDEN, "text/plain; charset=utf-8", b"Forbidden")
                    return
                target = (work_root / rel).resolve()
                try:
                    is_inside = target.is_relative_to(work_root)
                except AttributeError:
                    is_inside = str(target).startswith(str(work_root))
                if not is_inside or not target.is_file():
                    self._send_bytes(HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"Viewer not found yet")
                    return
                ext = target.suffix.lower()
                mime_map = {
                    ".html": "text/html; charset=utf-8",
                    ".htm": "text/html; charset=utf-8",
                    ".png": "image/png",
                    ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg",
                    ".json": "application/json; charset=utf-8",
                    ".splat": "application/octet-stream",
                }
                ctype = mime_map.get(ext, "application/octet-stream")
                self._send_bytes(HTTPStatus.OK, ctype, target.read_bytes(), no_store=False)
                return

            self._send_bytes(HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"Not found")

    return ReusableThreadingHTTPServer((host, int(port)), LiveDashboardHandler)


def start_embedded_live_server(
    work_dir: Path = WORK_DIR,
    host: str = "127.0.0.1",
    port: int = 8767,
) -> ThreadingHTTPServer | None:
    """Start daemon HTTP server on `http://{host}:{port}/` unless already bound externally."""
    if _is_port_listening(host, port):
        print(
            f"[LIVE WEB] Reusing external HTTP server already listening on http://{host}:{port}/",
            flush=True,
        )
        return None
    try:
        server = _create_http_server(work_dir=work_dir, host=host, port=port)
    except OSError as exc:
        print(
            f"[LIVE WEB Warn] Could not bind http://{host}:{port}/ ({exc}); continuing with live_state/ disk writes.",
            flush=True,
        )
        return None

    th = threading.Thread(target=server.serve_forever, name="live-http-daemon", daemon=True)
    th.start()
    print(f"[LIVE WEB] Dashboard ready (no popup) -> http://{host}:{port}/", flush=True)
    return server


def serve_live_http(work_dir: Path = WORK_DIR, host: str = "127.0.0.1", port: int = 8767) -> int:
    """Run blocking local HTTP Live Training Dashboard server (`--serve-only`)."""
    server = _create_http_server(work_dir=work_dir, host=host, port=port)
    print(f"[LIVE WEB --serve-only] Serving {work_dir} at http://{host}:{port}/ (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[LIVE WEB] Shutting down HTTP server.", flush=True)
    finally:
        server.shutdown()
        server.server_close()
    return 0


# ---------------------------------------------------------------------------
# Fair Stage 2b Phase Config
# ---------------------------------------------------------------------------
def build_v3_phases(
    smoke_test: bool = False,
    max_updates: int = 48,
    eps: float = 1.6e-2,
    lam_min: float = 1.85,
    min_psnr_db: float | None = None,
) -> list[dict[str, Any]]:
    """Build the Stage 2b optimization phase `P1_QP2_Full36_1024`."""
    return [
        {
            "name": "P1_QP2_Full36_1024",
            "train_res": 1024,
            "use_1536": False,
            "mb": 3,
            "mb_grad": 4,
            "mb_fwd": 6,
            "min_updates": 6 if smoke_test else 12,
            "max_updates": 6 if smoke_test else int(max_updates),
            "eps": float(eps),
            "patience": 1,
            "min_psnr_db": float(min_psnr_db) if min_psnr_db is not None else None,
            "c": [0.00024, 0.0095, 0.0085, 0.085, 0.030],
            "c_sh": 0.018,
            "use_sh": True,
            "rho": 0.25,
            "max_log_scale": -2.60,
            "lam_min": float(lam_min),
            "lam_init": 2.25,
            "densify_every": 0,
            "max_densifies": 0,
            "target_splats": 0,
            "split_thresh": 0.0028,
        },
    ]


def _select_vres_entry(
    gpu_views: dict[str, Any],
    train_res: int | None = None,
    use_1536: bool | None = None,
) -> tuple[dict[str, Any], int]:
    """Resolve view dict and integer resolution key cleanly across `1024`, `1536`, and `768`."""
    candidates: list[str] = []
    if train_res is not None:
        candidates.append(str(int(train_res)))
    if use_1536 is True:
        candidates.extend(["1536", "1024", "768"])
    elif use_1536 is False:
        candidates.extend(["1024", "768", "1536"])
    else:
        candidates.extend(["1024", "1536", "768"])
    for key in candidates:
        if key in gpu_views and isinstance(gpu_views[key], dict):
            return gpu_views[key], int(gpu_views[key].get("W", int(key)))
    raise KeyError(f"None of requested view resolutions {candidates} exist in gpu_views ({list(gpu_views.keys())}).")


# ---------------------------------------------------------------------------
# Engine / Accelerator / Stopper Integration Helpers
# ---------------------------------------------------------------------------
def _resolve_live_ids(scene: dict[str, Any], monitor_ids: list[int]) -> tuple[int, int]:
    live_ids = scene.get("live_view_ids")
    if isinstance(live_ids, (list, tuple)) and len(live_ids) >= 2:
        return int(live_ids[0]), int(live_ids[1])
    groups = scene.get("groups") or scene.get("tiers") or []
    front_id = next(
        (i for i in monitor_ids if i < len(groups) and groups[i] in ("tier2_mid", "full_mid", "close_face")),
        monitor_ids[0],
    )
    bot_id = next(
        (i for i in monitor_ids if i < len(groups) and groups[i] in ("tier4_bot", "close_table", "full_low")),
        monitor_ids[-1],
    )
    return int(front_id), int(bot_id)


def _compute_diag13_from_bpair(
    torch_mod: Any,
    B_pair: Any,
    pair_i: Any,
    pair_j: Any,
    n_splats: int,
) -> Any:
    diag_pair = torch_mod.clamp(torch_mod.diagonal(B_pair, dim1=1, dim2=2), min=1e-8)
    diag13 = torch_mod.empty((n_splats, 13), dtype=torch_mod.float32, device=B_pair.device)
    diag13[pair_i.long()] = diag_pair[:, 0:13]
    valid_j = pair_j >= 0
    if torch_mod.any(valid_j):
        diag13[pair_j[valid_j].long()] = diag_pair[valid_j, 13:26]
    return diag13


def _slice_gt_pair_compat(
    eng: Any,
    torch_mod: Any,
    vres: dict[str, Any],
    sub_ids: list[int],
    H_v: int,
    W_v: int,
    dev: Any,
) -> tuple[Any, Any]:
    """
    Extract `(gt_premult_f16, gt_alpha_f16)` on GPU for monitor evaluation, supporting
    both `gt_rgb_u8 + gt_alpha_u8` (`eng.slice_gt_pair`) and legacy `gt_premult + gt_alpha`.
    Never crashes if `"gt_premult"` key is absent.
    """
    has_u8 = ("gt_rgb_u8" in vres and vres["gt_rgb_u8"] is not None) and (
        "gt_alpha_u8" in vres and vres["gt_alpha_u8"] is not None
    )
    if has_u8:
        if hasattr(eng, "slice_gt_pair"):
            return eng.slice_gt_pair(vres, sub_ids, 0, H_v, 0, W_v)
        rgb_u8 = vres["gt_rgb_u8"][sub_ids, 0:H_v, 0:W_v]
        a_u8 = vres["gt_alpha_u8"][sub_ids, 0:H_v, 0:W_v]
        if not isinstance(rgb_u8, torch_mod.Tensor):
            rgb_u8 = torch_mod.from_numpy(np.ascontiguousarray(rgb_u8))
        if not isinstance(a_u8, torch_mod.Tensor):
            a_u8 = torch_mod.from_numpy(np.ascontiguousarray(a_u8))
        gt_a = a_u8.to(device=dev, dtype=torch_mod.float16) * (1.0 / 255.0)
        gt_pre = (rgb_u8.to(device=dev, dtype=torch_mod.float16) * (1.0 / 255.0)) * gt_a.unsqueeze(-1)
        return gt_pre, gt_a

    has_legacy = ("gt_premult" in vres and vres["gt_premult"] is not None) and (
        "gt_alpha" in vres and vres["gt_alpha"] is not None
    )
    if has_legacy:
        gt_pre = vres["gt_premult"][sub_ids, 0:H_v, 0:W_v]
        gt_a = vres["gt_alpha"][sub_ids, 0:H_v, 0:W_v]
        if not isinstance(gt_pre, torch_mod.Tensor):
            gt_pre = torch_mod.from_numpy(np.ascontiguousarray(gt_pre))
        if not isinstance(gt_a, torch_mod.Tensor):
            gt_a = torch_mod.from_numpy(np.ascontiguousarray(gt_a))
        return gt_pre.to(device=dev, dtype=torch_mod.float16), gt_a.to(device=dev, dtype=torch_mod.float16)

    if hasattr(eng, "slice_gt_pair"):
        return eng.slice_gt_pair(vres, sub_ids, 0, H_v, 0, W_v)

    raise KeyError("gpu_views resolution dict must provide (`gt_rgb_u8` + `gt_alpha_u8`) or (`gt_premult` + `gt_alpha`).")


def _run_batched_monitor(
    eng: Any,
    torch_mod: Any,
    params: Any,
    sh_rest: Any,
    gpu_views: dict[str, Any],
    monitor_ids: list[int],
    front_id: int,
    bot_id: int,
    use_1536: bool = False,
    use_sh: bool = True,
    train_res: int | None = None,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate all monitor views in batched forward calls on bg=0.12 (supports uint8 & legacy views)."""
    bg_rgb = (0.12, 0.12, 0.12)
    vres, res_int = _select_vres_entry(gpu_views, train_res=train_res, use_1536=use_1536)
    if "W" in vres and "H" in vres:
        W_v, H_v = int(vres["W"]), int(vres["H"])
    elif "gt_rgb_u8" in vres and vres["gt_rgb_u8"] is not None:
        H_v, W_v = int(vres["gt_rgb_u8"].shape[1]), int(vres["gt_rgb_u8"].shape[2])
    else:
        H_v, W_v = int(vres["gt_premult"].shape[1]), int(vres["gt_premult"].shape[2])
    area_sc = float(vres.get("area_scale", 1.0))
    micro_mon = 6 if res_int <= 1024 else 4
    n_mon = len(monitor_ids)

    dev = params.device
    R_all = vres["R"]
    C_all = vres["C"]
    K_all = vres["K"]

    total_loss = 0.0
    psnr_list: list[Any] = []
    pos_map = {int(vid): idx for idx, vid in enumerate(monitor_ids)}
    f_pos = pos_map.get(int(front_id), 0)
    b_pos = pos_map.get(int(bot_id), max(0, n_mon - 1))

    pred_front_u8: np.ndarray | None = None
    gt_front_u8: np.ndarray | None = None
    pred_bot_u8: np.ndarray | None = None

    with torch_mod.no_grad():
        for s in range(0, n_mon, micro_mon):
            sub_ids = monitor_ids[s : s + micro_mon]
            w_sc = float(len(sub_ids)) / float(max(1, n_mon))
            cR = R_all[sub_ids]
            cC = C_all[sub_ids]
            cK = K_all[sub_ids]
            if not isinstance(cR, torch_mod.Tensor):
                cR = torch_mod.from_numpy(np.ascontiguousarray(cR, dtype=np.float32)).to(dev)
            else:
                cR = cR.to(device=dev, dtype=torch_mod.float32)
            if not isinstance(cC, torch_mod.Tensor):
                cC = torch_mod.from_numpy(np.ascontiguousarray(cC, dtype=np.float32)).to(dev)
            else:
                cC = cC.to(device=dev, dtype=torch_mod.float32)
            if not isinstance(cK, torch_mod.Tensor):
                cK = torch_mod.from_numpy(np.ascontiguousarray(cK, dtype=np.float32)).to(dev)
            else:
                cK = cK.to(device=dev, dtype=torch_mod.float32)

            gt_pre_sub, gt_a_sub = _slice_gt_pair_compat(eng, torch_mod, vres, sub_ids, H_v, W_v, dev)

            out_img, out_T = eng.render_views(
                params=params,
                sh_rest=sh_rest,
                cam_R=cR,
                cam_C=cC,
                cam_K=cK,
                W=W_v,
                H=H_v,
                bg_rgb=bg_rgb,
                use_sh=use_sh,
            )
            loss_sub, _, _, _, _ = eng.compute_fast_l1_ssim_alpha_grad(
                out_img,
                out_T,
                gt_pre_sub,
                gt_a_sub,
                bg_rgb=bg_rgb,
                alpha_weight=0.25,
                area_scale=area_sc,
                weight_scale=w_sc,
                need_grad=False,
                need_wbar=False,
            )
            total_loss += float(loss_sub)

            pred_c = torch_mod.clamp(out_img, 0.0, 1.0)
            gt_a_f = gt_a_sub.float().unsqueeze(-1)
            gt_comp = torch_mod.clamp(gt_pre_sub.float() + (1.0 - gt_a_f) * 0.12, 0.0, 1.0)
            mse_v = torch_mod.mean((pred_c - gt_comp) ** 2, dim=(1, 2, 3)) * area_sc
            psnr_v = -10.0 * torch_mod.log10(torch_mod.clamp(mse_v, min=1e-10))
            psnr_list.append(psnr_v)

            if s <= f_pos < s + len(sub_ids):
                loc = f_pos - s
                pred_front_u8 = torch_mod.clamp(torch_mod.round(pred_c[loc] * 255.0), 0, 255).to(torch_mod.uint8).cpu().numpy()
                gt_front_u8 = torch_mod.clamp(torch_mod.round(gt_comp[loc] * 255.0), 0, 255).to(torch_mod.uint8).cpu().numpy()
            if s <= b_pos < s + len(sub_ids):
                loc = b_pos - s
                pred_bot_u8 = torch_mod.clamp(torch_mod.round(pred_c[loc] * 255.0), 0, 255).to(torch_mod.uint8).cpu().numpy()

            del out_img, out_T, pred_c, gt_comp, gt_a_f, gt_pre_sub, gt_a_sub

        mean_psnr = float(torch_mod.cat(psnr_list, dim=0).mean().item()) if psnr_list else 0.0

    assert pred_front_u8 is not None and gt_front_u8 is not None and pred_bot_u8 is not None
    return float(total_loss), mean_psnr, pred_front_u8, gt_front_u8, pred_bot_u8


def _get_eval_groups_dict(eval_res_dict: dict[str, Any]) -> dict[str, Any]:
    """Return per-group breakdown dict supporting `per_group` or `per_tier`."""
    pg = eval_res_dict.get("per_group")
    if isinstance(pg, dict) and pg:
        return pg
    pt = eval_res_dict.get("per_tier")
    if isinstance(pt, dict) and pt:
        return pt
    return {}


def _extract_accel_metrics(extrap: Any, damp: Any) -> dict[str, Any]:
    """Read `lam`, `G_sh`, `theta_sh`, `abpg_sh_restarts`, `geom_rs_restarts` safely."""
    stats: dict[str, Any] = {}
    if hasattr(extrap, "get_state_stats"):
        try:
            raw = extrap.get_state_stats()
            if isinstance(raw, dict):
                stats.update(raw)
        except Exception:
            pass
    if hasattr(damp, "get_stats"):
        try:
            raw_d = damp.get_stats()
            if isinstance(raw_d, dict):
                stats.update(raw_d)
        except Exception:
            pass
    elif hasattr(damp, "get_state_stats"):
        try:
            raw_d = damp.get_state_stats()
            if isinstance(raw_d, dict):
                stats.update(raw_d)
        except Exception:
            pass

    def _pick_float(keys: tuple[str, ...], default: float) -> float:
        for k in keys:
            v = stats.get(k)
            if v is None:
                v = getattr(extrap, k, None)
            if v is None:
                v = getattr(damp, k, None)
            if v is not None:
                return float(v)
        return float(default)

    def _pick_int(keys: tuple[str, ...], default: int) -> int:
        for k in keys:
            v = stats.get(k)
            if v is None:
                v = getattr(extrap, k, None)
            if v is None:
                v = getattr(damp, k, None)
            if v is not None:
                return int(v)
        return int(default)

    lam_val = float(getattr(damp, "lam", _pick_float(("lam", "lam_end"), 2.45)))
    g_sh = _pick_float(("G_sh", "G_sh_end", "g_sh"), 1.0)
    theta_sh = _pick_float(("theta_sh", "theta_sh_end"), 0.0)
    sh_restarts = _pick_int(("abpg_sh_restarts", "sh_restarts"), 0)
    geom_restarts = _pick_int(("geom_rs_restarts", "geom_restarts"), 0)
    return {
        "lam": round(lam_val, 5),
        "G_sh": round(g_sh, 5),
        "theta_sh": round(theta_sh, 5),
        "abpg_sh_restarts": sh_restarts,
        "geom_rs_restarts": geom_restarts,
    }


def _compute_subset_psnrs(
    eval_res_dict: dict[str, Any],
    scene: dict[str, Any] | None = None,
) -> dict[str, float | None]:
    """Compute/extract `fullbody_20_psnr_db`, `closeup_16_psnr_db`, and `back_views_psnr_db`."""
    ov = eval_res_dict.get("overall") or {}
    per_view = eval_res_dict.get("per_view") or []

    def _find_scalar(key: str) -> float | None:
        for src in (eval_res_dict, ov):
            if src.get(key) is not None:
                return float(src[key])
        return None

    full_p = _find_scalar("fullbody_20_psnr_db")
    close_p = _find_scalar("closeup_16_psnr_db")
    back_p = _find_scalar("back_views_psnr_db")

    if full_p is None and per_view:
        full_rows = [
            r
            for r in per_view
            if str(r.get("group") or r.get("tier") or "").startswith(("full_", "tier"))
            or "full_" in str(r.get("name", "")).lower()
        ]
        if full_rows:
            full_p = round(float(np.mean([float(r["psnr_db"]) for r in full_rows])), 3)

    if close_p is None and per_view:
        close_rows = [
            r
            for r in per_view
            if str(r.get("group") or r.get("tier") or "").startswith("close_")
            or "close_" in str(r.get("name", "")).lower()
        ]
        if close_rows:
            close_p = round(float(np.mean([float(r["psnr_db"]) for r in close_rows])), 3)

    if back_p is None and per_view:
        back_rows = [r for r in per_view if r.get("is_back") is True]
        if not back_rows and scene is not None and "C" in scene:
            live_ids = scene.get("live_view_ids") or []
            front_idx = int(live_ids[0]) if live_ids else 0
            C_arr = np.asarray(scene["C"], dtype=np.float64)
            if 0 <= front_idx < len(C_arr):
                v_front = C_arr[front_idx]
                nf = float(np.linalg.norm(v_front))
                if nf > 1e-8:
                    u_front = v_front / nf
                    for r in per_view:
                        vi = int(r.get("view_idx", -1))
                        if 0 <= vi < len(C_arr):
                            nv = float(np.linalg.norm(C_arr[vi]))
                            if nv > 1e-8 and float(np.dot(C_arr[vi] / nv, u_front)) <= -0.35:
                                back_rows.append(r)
        if back_rows:
            back_p = round(float(np.mean([float(r["psnr_db"]) for r in back_rows])), 3)

    return {
        "fullbody_20_psnr_db": full_p,
        "closeup_16_psnr_db": close_p,
        "back_views_psnr_db": back_p,
    }


def _build_geometry_summary(
    eval_res_dict: dict[str, Any],
    geom_stats: dict[str, Any] | None,
    scene: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble standardized `geometry_stats` payload for summaries & metrics JSON."""
    ov = eval_res_dict.get("overall") or eval_res_dict
    gs = dict(geom_stats or {})
    sub_psnrs = _compute_subset_psnrs(eval_res_dict, scene=scene)
    op_med = gs.get("op_med")
    if op_med is None:
        op_med = gs.get("opacity_median")
    rg_p50 = gs.get("rg_p50_mm")
    if rg_p50 is None:
        rg_p50 = gs.get("radius_p50_mm")
    return {
        **gs,
        "op_med": round(float(op_med), 5) if op_med is not None else None,
        "rg_p50_mm": round(float(rg_p50), 4) if rg_p50 is not None else None,
        "tenengrad_ratio_vs_gt": round(float(ov.get("tenengrad_ratio_vs_gt", 0.0)), 4),
        "fullbody_20_psnr_db": sub_psnrs["fullbody_20_psnr_db"],
        "closeup_16_psnr_db": sub_psnrs["closeup_16_psnr_db"],
        "back_views_psnr_db": sub_psnrs["back_views_psnr_db"],
    }


def _select_rep_views_per_group(
    eval_res_dict: dict[str, Any],
    group_order: tuple[str, ...],
) -> dict[str, str]:
    """Pick median-PSNR representative view name per group in `group_order`."""
    per_view = eval_res_dict.get("per_view") or []
    per_group = _get_eval_groups_dict(eval_res_dict)
    reps: dict[str, str] = {}
    for grp in group_order:
        rows = [
            r
            for r in per_view
            if (r.get("group") == grp or r.get("tier") == grp or f"_{grp}_" in str(r.get("name", "")))
        ]
        if not rows:
            continue
        med = float(np.median([float(r["psnr_db"]) for r in rows]))
        best = min(
            rows,
            key=lambda r: (
                abs(float(r["psnr_db"]) - med),
                abs(((float(r.get("azimuth_deg", 0.0)) - 295.0 + 180.0) % 360.0) - 180.0),
                str(r["name"]),
            ),
        )
        rep_nm = str(best["name"])
        reps[grp] = rep_nm
        if isinstance(per_group.get(grp), dict):
            per_group[grp]["representative_view"] = rep_nm
    return reps


def _render_poster_views_from_params(
    eng: Any,
    torch_mod: Any,
    params: Any,
    sh_rest: Any,
    scene: dict[str, Any],
    group_order: tuple[str, ...],
    group_labels: dict[str, str],
    eval_res_dict: dict[str, Any],
) -> dict[str, Any]:
    """Render 36 views at 1536->1024 on bg=0.12 for `ab_v3_gt_compare_poster.png`."""
    reps = _select_rep_views_per_group(eval_res_dict, group_order)
    names = list(scene["names"])
    W_full, H_full = int(scene["W"]), int(scene["H"])
    images_dir = Path(scene["images_dir"])
    dev = params.device

    preds_chunks: list[np.ndarray] = []
    with torch_mod.no_grad():
        for s in range(0, len(names), 4):
            sub_idx = list(range(s, min(len(names), s + 4)))
            cR = torch_mod.from_numpy(np.ascontiguousarray(scene["R"][sub_idx], dtype=np.float32)).to(dev)
            cC = torch_mod.from_numpy(np.ascontiguousarray(scene["C"][sub_idx], dtype=np.float32)).to(dev)
            cK = torch_mod.from_numpy(np.ascontiguousarray(scene["K_1536"][sub_idx], dtype=np.float32)).to(dev)
            out_img, _ = eng.render_views(
                params=params,
                sh_rest=sh_rest,
                cam_R=cR,
                cam_C=cC,
                cam_K=cK,
                W=W_full,
                H=H_full,
                bg_rgb=(0.12, 0.12, 0.12),
                use_sh=True,
            )
            preds_chunks.append(out_img.clamp(0.0, 1.0).cpu().numpy())
            del out_img, cR, cC, cK
    preds_np = np.concatenate(preds_chunks, axis=0)

    per_view_by_name = {
        r["name"]: r for r in (eval_res_dict.get("per_view") or []) if isinstance(r, dict) and "name" in r
    }
    per_group = _get_eval_groups_dict(eval_res_dict)
    rep_set = {nm: grp for grp, nm in reps.items() if nm}
    rep_by_group: dict[str, dict[str, Any]] = {}
    all_views_u8: dict[str, tuple[np.ndarray | None, np.ndarray]] = {}

    for k, rep_nm in enumerate(names):
        pr_1024 = cv2.resize(preds_np[k], (1024, 1024), interpolation=cv2.INTER_AREA)
        pr_u8 = np.clip(np.rint(pr_1024 * 255.0), 0, 255).astype(np.uint8)
        if rep_nm not in rep_set:
            all_views_u8[rep_nm] = (None, pr_u8)
            continue

        grp = rep_set[rep_nm]
        bgra = cv2.imread(str(images_dir / rep_nm), cv2.IMREAD_UNCHANGED)
        if bgra is None:
            raise FileNotFoundError(f"Missing GT PNG for poster: {images_dir / rep_nm}")
        if bgra.ndim == 3 and bgra.shape[2] == 4:
            a_f = bgra[:, :, 3].astype(np.float32) * (1.0 / 255.0)
            rgb_f = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        else:
            rgb_f = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
            a_f = np.ones(rgb_f.shape[:2], dtype=np.float32)

        pre_1024 = cv2.resize(rgb_f * a_f[:, :, None], (1024, 1024), interpolation=cv2.INTER_AREA)
        a_1024 = np.clip(cv2.resize(a_f, (1024, 1024), interpolation=cv2.INTER_AREA), 0.0, 1.0)
        gt_comp = np.clip(pre_1024 + (1.0 - a_1024[:, :, None]) * 0.12, 0.0, 1.0)
        gt_u8 = np.clip(np.rint(gt_comp * 255.0), 0, 255).astype(np.uint8)

        row_info = per_view_by_name.get(rep_nm, {})
        all_views_u8[rep_nm] = (gt_u8, pr_u8)
        rep_by_group[grp] = {
            "group": grp,
            "group_label": group_labels.get(grp, grp),
            "name": rep_nm,
            "psnr_db": row_info.get("psnr_db", per_group.get(grp, {}).get("mean_psnr_db", 0.0)),
            "bbox_psnr_db": row_info.get("bbox_psnr_db", per_group.get(grp, {}).get("mean_bbox_psnr_db", 0.0)),
            "alpha_iou": row_info.get("alpha_iou", per_group.get(grp, {}).get("mean_alpha_iou", 0.0)),
            "tenengrad_ratio_vs_gt": row_info.get(
                "tenengrad_ratio_vs_gt", per_group.get(grp, {}).get("tenengrad_ratio_vs_gt", 0.0)
            ),
            "gt_rgb": gt_u8,
            "pred_rgb": pr_u8,
        }

    return {
        "rep_by_group": rep_by_group,
        "all_views_u8": all_views_u8,
        "per_view_by_name": per_view_by_name,
    }


def _reset_stopper_on_densify(stopper: Any) -> None:
    """Clear stopper checkpoint & EMA baseline after mid-phase densification."""
    if hasattr(stopper, "on_densify"):
        stopper.on_densify()
    stopper.best_loss = float("inf")
    stopper.best_psnr = float("-inf")
    stopper.best_step = -1
    stopper.prev_loss = None
    stopper.prev_ema_loss = None
    stopper.best_ema_loss = float("inf")
    stopper.consec_eps = 0
    stopper.best_params_cpu = None
    stopper.best_sh_cpu = None


def _load_and_prune_seed_tensors(
    seed_ply_path: Path | None,
    scene: dict[str, Any],
    torch_mod: Any,
    dev: Any,
    min_seed_op: float = 0.020,
) -> tuple[Any, Any, int]:
    """Load Stage 2a seed PLY and apply identical ghost-splat pruning (`op >= 0.020`, guarded `< 50000`)."""
    if seed_ply_path is not None and Path(seed_ply_path).is_file():
        params, sh_rest = _load_ply_to_norm_tensors(Path(seed_ply_path), scene, torch_mod, dev)
        n_raw_seed = int(params.shape[0])
        if n_raw_seed > 50000:
            alive_seed = torch_mod.sigmoid(params[:, 9]) >= float(min_seed_op)
            if int(alive_seed.sum().item()) >= 50000:
                params = params[alive_seed].contiguous()
                sh_rest = sh_rest[alive_seed].contiguous()
                print(
                    f"[Stage 2b Seed] Pruned ghost splats (op < {min_seed_op:.3f}): "
                    f"{n_raw_seed:,} -> {int(params.shape[0]):,}",
                    flush=True,
                )
        return params, sh_rest, n_raw_seed

    p0 = scene["params0"]
    params = p0.to(dev).clone() if isinstance(p0, torch_mod.Tensor) else torch_mod.from_numpy(p0).to(dev).clone()
    params[:, 10:13] = torch_mod.sigmoid(params[:, 10:13])
    n_raw_seed = int(params.shape[0])
    s0 = scene.get("sh_rest0")
    if s0 is not None:
        sh_rest = s0.to(dev).clone() if isinstance(s0, torch_mod.Tensor) else torch_mod.from_numpy(s0).to(dev).clone()
    else:
        sh_rest = torch_mod.zeros((n_raw_seed, 8, 3), dtype=torch_mod.float32, device=dev)
    return params, sh_rest, n_raw_seed


def _create_accelerator(
    accel_cls: Any,
    params: Any,
    sh_rest: Any,
    bound_lo: Any,
    bound_hi: Any,
    bound_sh: float,
    enable_geom_v5: bool,
    enable_sh_abpg: bool,
    enable_adaptive_restart: bool,
    is_hybrid: bool,
) -> Any:
    """Instantiate `DecoupledV5AbpgHybridAccelerator` matching exact branch ablation flags."""
    return _call_with_supported_kwargs(
        accel_cls,
        params,
        sh_rest,
        bound_lo,
        bound_hi,
        bound_sh=bound_sh,
        enable_geom_v5=enable_geom_v5,
        enable_sh_abpg=enable_sh_abpg,
        enable_adaptive_restart=enable_adaptive_restart,
        enable=is_hybrid,
    )


def _create_damping_controller(
    damp_cls: Any,
    is_hybrid: bool,
    lam_min: float,
    lam_init: float | None = None,
) -> Any:
    """Instantiate `AbpgNonMonotoneDampingController` identically to the A/B protocol."""
    if is_hybrid:
        li = 2.25 if lam_init is None else float(lam_init)
        return damp_cls(enable_abpg=True, lam_init=li, lam_min=float(lam_min))
    return damp_cls(enable_abpg=False, lam_init=2.45, lam_min=1.95)


# ---------------------------------------------------------------------------
# Stage 2b Optimization Loop (Shared by A/B Branches & --probe-only)
# ---------------------------------------------------------------------------
def _optimize_phases(
    *,
    branch_id: str,
    branch_label: str,
    is_hybrid: bool,
    params: Any,
    sh_rest: Any,
    scene: dict[str, Any],
    gpu_views: dict[str, Any],
    eng: Any,
    deps: dict[str, Any],
    phases: list[dict[str, Any]],
    writer: LiveWebStateWriter | None,
    shared_state: dict[str, Any],
    smoke_test: bool,
    force_full_batch: bool,
    stage2a_wall_s: float,
) -> dict[str, Any]:
    """Execute Stage 2b optimization phases and return `(params, sh_rest, stats)`."""
    torch_mod = deps["torch"]
    build_morton_pairs_fast_gpu = deps["build_morton_pairs_fast_gpu"]
    densify_and_prune_v2 = deps["densify_and_prune_v2"]
    DecoupledV5AbpgHybridAccelerator = deps["DecoupledV5AbpgHybridAccelerator"]
    AbpgNonMonotoneDampingController = deps["AbpgNonMonotoneDampingController"]
    AdaptiveEmaConvergenceStopper = deps["AdaptiveEmaConvergenceStopper"]

    dev = params.device
    dataset_name = str(scene.get("dataset", "multiscale36"))
    V = len(scene["names"])
    monitor_ids = [int(i) for i in scene["monitor_ids"]]
    front_id, bot_id = _resolve_live_ids(scene, monitor_ids)
    for req_id in (front_id, bot_id):
        if req_id not in monitor_ids:
            monitor_ids.append(req_id)

    bregman_op = is_hybrid
    enable_geom_v5 = is_hybrid
    enable_sh_abpg = is_hybrid
    enable_adaptive_restart = is_hybrid

    N0 = int(params.shape[0])
    max_sh_init = float(sh_rest.abs().max().item()) if sh_rest.numel() > 0 else 0.0
    bound_sh = max(0.85, max_sh_init + 0.15)
    max_s_init = float(params[:, 3:6].max().item()) if N0 > 0 else -4.0
    init_max_ls = max(float(phases[0]["max_log_scale"]), max_s_init + 0.05)

    bound_lo = torch_mod.tensor(
        [-1e30] * 3 + [-13.0] * 3 + [-1e30] * 3 + [-11.0] + [-2.5] * 3,
        dtype=torch_mod.float32,
        device=dev,
    )
    bound_hi = torch_mod.tensor(
        [+1e30] * 3 + [init_max_ls] * 3 + [+1e30] * 3 + [11.0] + [3.5] * 3,
        dtype=torch_mod.float32,
        device=dev,
    )

    extrap = _create_accelerator(
        DecoupledV5AbpgHybridAccelerator,
        params,
        sh_rest,
        bound_lo,
        bound_hi,
        bound_sh=bound_sh,
        enable_geom_v5=enable_geom_v5,
        enable_sh_abpg=enable_sh_abpg,
        enable_adaptive_restart=enable_adaptive_restart,
        is_hybrid=is_hybrid,
    )

    rng = np.random.default_rng(88)
    batch_size = V if force_full_batch else (min(8, V) if smoke_test else V)
    hold = 6
    group_m = 3
    monitor_every = 6

    torch_mod.cuda.synchronize()
    t_train_start = time.perf_counter()

    total_attempted = 0
    total_accepted_groups = 0
    total_rejected_groups = 0
    max_kkt_observed = 0.0
    macro_idx = 0

    global_hit_times: dict[Any, dict[str, Any]] = {}
    branch_history: list[dict[str, Any]] = []
    phase_summaries: list[dict[str, Any]] = []

    hist_key = "hybrid_history" if is_hybrid else "baseline_history"
    shared_state[hist_key] = branch_history

    last_mon_loss: float | None = None
    last_mon_psnr: float | None = None
    last_ema_loss: float | None = None
    last_rel_delta_ema: float | None = None
    last_stop_info = "Khởi động"
    last_accel_stats: dict[str, Any] = {
        "lam": float(phases[0].get("lam_init", 2.45)),
        "G_sh": 1.0,
        "theta_sh": 0.0,
        "abpg_sh_restarts": 0,
        "geom_rs_restarts": 0,
    }
    damp: Any = None

    print(
        f"\n================ [{branch_label}] Start (N0={N0:,}, dataset={dataset_name}, smoke={smoke_test}) ================",
        flush=True,
    )

    for ph in phases:
        use_1536 = bool(ph.get("use_1536", False))
        req_res = int(ph.get("train_res", 1536 if use_1536 else 1024))
        vres, active_res = _select_vres_entry(gpu_views, train_res=req_res, use_1536=use_1536)
        cur_max_s = float(params[:, 3:6].max().item()) if int(params.shape[0]) > 0 else -4.0
        max_log_scale = max(float(ph["max_log_scale"]), cur_max_s + 0.05)
        bound_hi = torch_mod.tensor(
            [+1e30] * 3 + [max_log_scale] * 3 + [+1e30] * 3 + [11.0] + [3.5] * 3,
            dtype=torch_mod.float32,
            device=dev,
        )
        params[:, 3:6] = torch_mod.clamp(params[:, 3:6], -13.0, max_log_scale)

        cp, cs, cr, co, cl = ph["c"]
        trust_c = torch_mod.tensor(
            [cp] * 3 + [cs] * 3 + [cr] * 3 + [co] + [cl] * 3,
            dtype=torch_mod.float32,
            device=dev,
        )
        c_sh = float(ph["c_sh"])
        use_sh = bool(ph["use_sh"])
        reg_sh = 0.0
        rho = float(ph["rho"])

        pair_i, pair_j, partner_of = build_morton_pairs_fast_gpu(params)
        N = int(params.shape[0])
        pos_grad_acc = torch_mod.zeros((N,), dtype=torch_mod.float32, device=dev)
        pos_grad_cnt = torch_mod.zeros((N,), dtype=torch_mod.int32, device=dev)

        damp = _create_damping_controller(
            AbpgNonMonotoneDampingController,
            is_hybrid=is_hybrid,
            lam_min=float(ph["lam_min"]),
            lam_init=float(ph.get("lam_init", 2.25)),
        )
        curv_valid = False
        B_pair_cached: Any = None
        diag13_cached: Any = None
        curv_sh_cached: Any = None
        ema_diag13 = torch_mod.full((N, 13), 1e-5, dtype=torch_mod.float32, device=dev)
        ema_curv_sh = torch_mod.full_like(sh_rest, 1e-5)

        y_curr, y_sh = extrap.reset(params, sh_rest, max_log_scale)
        perm = rng.permutation(V)
        max_groups = max(1, int(ph["max_updates"]) // group_m)

        mb_eff = 1 if (active_res > 1100 and N > 360000) else int(ph["mb"])
        mb_grad = 1 if (active_res > 1100 and N > 300000) else int(ph.get("mb_grad", mb_eff))
        mb_fwd = int(ph.get("mb_fwd", 6 if active_res <= 1024 else 4))

        # Step 0 anchor & dynamic min_psnr_db = m0_psnr + 0.30 unless explicitly overridden
        m0_loss, m0_psnr, pf0_u8, gf0_u8, pb0_u8 = _run_batched_monitor(
            eng=eng,
            torch_mod=torch_mod,
            params=params,
            sh_rest=sh_rest,
            gpu_views=gpu_views,
            monitor_ids=monitor_ids,
            front_id=front_id,
            bot_id=bot_id,
            use_1536=use_1536,
            use_sh=use_sh,
            train_res=active_res,
        )
        raw_min_psnr = ph.get("min_psnr_db")
        resolved_min_psnr_db = float(raw_min_psnr) if raw_min_psnr is not None else (float(m0_psnr) + 0.30)
        print(
            f"  [Phase Init | {ph['name']}] m0_psnr={m0_psnr:.3f} dB -> min_psnr_db={resolved_min_psnr_db:.3f} dB "
            f"(bregman_op={bregman_op}, geom_v5={enable_geom_v5}, sh_abpg={enable_sh_abpg}, restart={enable_adaptive_restart})",
            flush=True,
        )

        stopper = AdaptiveEmaConvergenceStopper(
            phase_name=ph["name"],
            min_updates=int(ph["min_updates"]),
            max_updates=int(ph["max_updates"]),
            eps=float(ph["eps"]),
            patience=int(ph["patience"]),
            ema_alpha=0.88 if batch_size >= V else 0.40,
            min_psnr_db=resolved_min_psnr_db,
            global_hit_times=global_hit_times,
        )

        w0_now = float(stage2a_wall_s) + (time.perf_counter() - t_train_start)
        stopper.record_and_check(
            phase_step=0,
            global_step=total_attempted,
            wall_s=w0_now,
            monitor_loss=m0_loss,
            monitor_psnr=m0_psnr,
            params=params,
            sh_rest=sh_rest,
            n_splats=N,
            acc_groups=total_accepted_groups,
            rej_groups=total_rejected_groups,
        )
        last_accel_stats = _extract_accel_metrics(extrap, damp)
        branch_history.append(
            {
                "step": total_attempted,
                "global_step": total_attempted,
                "phase_name": ph["name"],
                "phase_step": 0,
                "wall_s": round(w0_now, 3),
                "monitor_loss": round(m0_loss, 6),
                "ema_loss": round(m0_loss, 6),
                "monitor_psnr": round(m0_psnr, 4),
                "n_splats": N,
                "acc_groups": total_accepted_groups,
                "rej_groups": total_rejected_groups,
                "rel_delta_ema": None,
                "rel_delta": None,
                "eps": float(ph["eps"]),
                "consec_eps": 0,
                "patience": int(ph["patience"]),
                "is_best": True,
                "best_loss": round(m0_loss, 6),
                "best_psnr": round(m0_psnr, 4),
                "should_stop": False,
                "stop_reason": None,
                "epsilon_converged": False,
                **last_accel_stats,
            }
        )
        if writer is not None:
            writer.publish(
                {
                    "dataset": dataset_name,
                    "run_state": "training",
                    "active_branch": branch_id,
                    "active_branch_label": branch_label,
                    "phase_name": ph["name"],
                    "global_step": total_attempted,
                    "phase_step": 0,
                    "max_phase_updates": int(ph["max_updates"]),
                    "wall_s": round(w0_now, 2),
                    "step_per_s": 0.0,
                    "n_splats": N,
                    "vram_mb": round(torch_mod.cuda.max_memory_allocated(dev) / 1e6, 1),
                    "max_kkt": max_kkt_observed,
                    "acc_groups": total_accepted_groups,
                    "rej_groups": total_rejected_groups,
                    "monitor_psnr": round(m0_psnr, 3),
                    "monitor_loss": round(m0_loss, 6),
                    "ema_loss": round(m0_loss, 6),
                    "rel_delta_ema": None,
                    "eps": float(ph["eps"]),
                    "consec_eps": 0,
                    "patience": int(ph["patience"]),
                    "stop_info": "Bắt đầu pha tinh chỉnh bậc hai v3",
                    **last_accel_stats,
                    "baseline_history": shared_state["baseline_history"],
                    "hybrid_history": shared_state["hybrid_history"],
                    "phase_stop_rows": shared_state["phase_stop_rows"],
                    "final_summary": None,
                },
                pred_front_rgb_u8=pf0_u8,
                gt_front_rgb_u8=gf0_u8,
                pred_bot_rgb_u8=pb0_u8,
            )

        phase_updates = 0
        phase_acc = 0
        phase_rej = 0
        densify_count = 0
        next_monitor = monitor_every
        last_monitored_phase_step = 0
        stop_reason: str | None = None
        last_same_batch_f_end: float | None = None
        is_full_batch = batch_size >= V
        bg_val = BG_CYCLE[0]
        bg_rgb = (bg_val, bg_val, bg_val)
        batch_ids = list(range(V)) if is_full_batch else [int(perm[u % V]) for u in range(batch_size)]

        for grp_idx in range(max_groups):
            k_step0 = grp_idx * group_m
            if k_step0 % hold == 0:
                if is_full_batch:
                    batch_ids = list(range(V))
                    curv_valid = False
                    if grp_idx == 0:
                        y_curr, y_sh = extrap.on_new_batch(
                            params,
                            sh_rest,
                            trust_c,
                            c_sh,
                            max_log_scale,
                            allow_carry=False,
                        )
                else:
                    macro_t = k_step0 // hold
                    start_j = (macro_t * batch_size) % V
                    if start_j < batch_size and grp_idx > 0:
                        perm = rng.permutation(V)
                    batch_ids = [int(perm[(start_j + u) % V]) for u in range(batch_size)]

                    bg_val = BG_CYCLE[macro_idx % len(BG_CYCLE)]
                    bg_rgb = (bg_val, bg_val, bg_val)
                    macro_idx += 1

                    curv_valid = False
                    last_same_batch_f_end = None
                    y_curr, y_sh = extrap.on_new_batch(
                        params,
                        sh_rest,
                        trust_c,
                        c_sh,
                        max_log_scale,
                        allow_carry=False,
                    )

            x_save = params.clone()
            sh_save = sh_rest.clone()
            f_save: float | None = last_same_batch_f_end

            y_diff_exists = (
                float((y_curr - x_save).abs().max().item()) > 1e-7
                or (sh_save.numel() > 0 and float((y_sh - sh_save).abs().max().item()) > 1e-7)
            )
            if f_save is None and is_hybrid and y_diff_exists:
                f_save = float(
                    eng.batch_step(
                        x_save,
                        sh_save,
                        vres,
                        batch_ids,
                        bg_rgb=bg_rgb,
                        alpha_weight=0.25,
                        use_sh=use_sh,
                        reg_sh=reg_sh,
                        need_grad=False,
                        need_curv=False,
                        micro_size=mb_fwd,
                    )["loss"]
                )

            qp_ok = True
            had_restart = False
            x_end = x_save
            sh_end = sh_save

            for sub in range(group_m):
                need_curv = not curv_valid
                y_eval = y_curr
                y_sh_eval = y_sh
                res_bw = eng.batch_step(
                    y_eval,
                    y_sh_eval,
                    vres,
                    batch_ids,
                    bg_rgb=bg_rgb,
                    alpha_weight=0.25,
                    use_sh=use_sh,
                    reg_sh=reg_sh,
                    need_grad=True,
                    need_curv=need_curv,
                    pair_i=pair_i,
                    pair_j=pair_j,
                    partner_of=partner_of,
                    rho_cross=rho,
                    micro_size=(mb_eff if need_curv else mb_grad),
                )
                if sub == 0 and f_save is None:
                    f_save = float(res_bw["loss"])
                if need_curv:
                    B_pair_cached = res_bw["B_pair"]
                    raw_d13 = _compute_diag13_from_bpair(torch_mod, B_pair_cached, pair_i, pair_j, N)
                    ema_diag13 = torch_mod.maximum(0.88 * ema_diag13, raw_d13 + 1e-6)
                    idx_r = torch_mod.arange(13, device=dev)
                    B_pair_cached[:, idx_r, idx_r] = torch_mod.maximum(
                        B_pair_cached[:, idx_r, idx_r], 0.60 * ema_diag13[pair_i.long()]
                    )
                    valid_j = pair_j >= 0
                    if torch_mod.any(valid_j):
                        vj_idx = torch_mod.nonzero(valid_j, as_tuple=False).squeeze(-1)
                        B_pair_cached[vj_idx[:, None], idx_r[None, :] + 13, idx_r[None, :] + 13] = torch_mod.maximum(
                            B_pair_cached[vj_idx[:, None], idx_r[None, :] + 13, idx_r[None, :] + 13],
                            0.60 * ema_diag13[pair_j[vj_idx].long()],
                        )
                    diag13_cached = _compute_diag13_from_bpair(torch_mod, B_pair_cached, pair_i, pair_j, N)
                    if res_bw["curv_sh"] is not None:
                        ema_curv_sh = torch_mod.maximum(0.88 * ema_curv_sh, res_bw["curv_sh"] + 1e-5)
                        curv_sh_cached = torch_mod.maximum(res_bw["curv_sh"], 0.60 * ema_curv_sh)
                    else:
                        curv_sh_cached = None
                    curv_valid = True

                pos_grad_acc += res_bw["pos2d_grad"]
                pos_grad_cnt += res_bw["vis_cnt"]

                step13, _, kkt_val, fail_flag = eng.solve_step(
                    B_pair=B_pair_cached,
                    params=y_eval,
                    grad13=res_bw["grad13"],
                    sh_rest=y_sh_eval,
                    grad_sh=res_bw["grad_sh"],
                    curv_sh=curv_sh_cached,
                    pair_i=pair_i,
                    pair_j=pair_j,
                    trust_c13=trust_c,
                    bound_lo13=bound_lo,
                    bound_hi13=bound_hi,
                    lam=float(damp.lam),
                    trust_c_sh=c_sh,
                    bound_sh=bound_sh,
                    use_sh=False,
                    bregman_op=bregman_op,
                )
                sh_next, step_sh = extrap.compute_sh_next(
                    y_sh_eval,
                    res_bw["grad_sh"],
                    curv_sh_cached,
                    lam=float(damp.lam),
                    trust_c_sh=c_sh,
                    use_sh=use_sh,
                )

                total_attempted += 1
                phase_updates += 1
                max_kkt_observed = max(max_kkt_observed, float(kkt_val))
                if int(fail_flag) != 0:
                    qp_ok = False
                    break

                x_next = y_eval + step13
                x_next[:, 3:6] = torch_mod.clamp(x_next[:, 3:6], -13.0, max_log_scale)
                x_next[:, 9] = torch_mod.clamp(x_next[:, 9], -11.0, 11.0)
                x_next[:, 10:13] = torch_mod.clamp(x_next[:, 10:13], -2.5, 3.5)

                if use_sh and c_sh > 0.0:
                    sh_next = torch_mod.clamp(sh_next, -bound_sh, bound_sh)
                else:
                    sh_next = y_sh_eval

                same_batch_next = is_full_batch or ((sub + 1) < group_m) or ((k_step0 + group_m) % hold != 0)
                y_curr, y_sh = extrap.update_after_qp_step(
                    x_next=x_next,
                    sh_next=sh_next,
                    y_eval=y_eval,
                    y_sh_eval=y_sh_eval,
                    grad_y=res_bw["grad13"],
                    grad_sh=res_bw["grad_sh"],
                    diag_floor13=diag13_cached,
                    curv_sh=curv_sh_cached,
                    lam=float(damp.lam),
                    trust_c13=trust_c,
                    trust_c_sh=c_sh,
                    step13=step13,
                    step_sh=step_sh,
                    same_batch_next=same_batch_next,
                    max_log_scale=max_log_scale,
                    use_sh=use_sh,
                )
                had_restart = had_restart or bool(getattr(extrap, "last_restart_triggered", False))
                x_end = x_next
                sh_end = sh_next

            if qp_ok:
                f_end = float(
                    eng.batch_step(
                        x_end,
                        sh_end,
                        vres,
                        batch_ids,
                        bg_rgb=bg_rgb,
                        alpha_weight=0.25,
                        use_sh=use_sh,
                        reg_sh=reg_sh,
                        need_grad=False,
                        need_curv=False,
                        micro_size=mb_fwd,
                    )["loss"]
                )
            else:
                f_end = float("inf")

            assert f_save is not None
            accepted = bool(math.isfinite(f_end) and f_end < f_save)
            if accepted:
                params = x_end
                sh_rest = sh_end
                last_same_batch_f_end = float(f_end) if (is_full_batch or ((k_step0 + group_m) % hold != 0)) else None
                total_accepted_groups += 1
                phase_acc += 1
            else:
                params = x_save
                sh_rest = sh_save
                last_same_batch_f_end = float(f_save) if (is_full_batch or ((k_step0 + group_m) % hold != 0)) else None
                curv_valid = False
                total_rejected_groups += 1
                phase_rej += 1

            damp.on_group_outcome(
                accepted=bool(accepted),
                end_of_hold=((k_step0 + group_m) % hold == 0),
                had_restart=had_restart,
            )
            y_curr, y_sh = extrap.on_group_outcome(accepted, params, sh_rest)

            if phase_updates >= next_monitor:
                while phase_updates >= next_monitor:
                    next_monitor += monitor_every

                torch_mod.cuda.synchronize()
                wall_now = float(stage2a_wall_s) + (time.perf_counter() - t_train_start)
                mon_loss, mon_psnr, pred_front_u8, gt_front_u8, pred_bot_u8 = _run_batched_monitor(
                    eng=eng,
                    torch_mod=torch_mod,
                    params=params,
                    sh_rest=sh_rest,
                    gpu_views=gpu_views,
                    monitor_ids=monitor_ids,
                    front_id=front_id,
                    bot_id=bot_id,
                    use_1536=use_1536,
                    use_sh=use_sh,
                    train_res=active_res,
                )
                stop_res = stopper.record_and_check(
                    phase_step=phase_updates,
                    global_step=total_attempted,
                    wall_s=wall_now,
                    monitor_loss=mon_loss,
                    monitor_psnr=mon_psnr,
                    params=params,
                    sh_rest=sh_rest,
                    n_splats=int(params.shape[0]),
                    acc_groups=total_accepted_groups,
                    rej_groups=total_rejected_groups,
                )

                should_stop = bool(stop_res["should_stop"])
                sr = stop_res.get("stop_reason")

                last_monitored_phase_step = phase_updates
                last_mon_loss = mon_loss
                last_mon_psnr = mon_psnr
                last_ema_loss = float(stop_res["ema_loss"])
                rd = float(stop_res["rel_delta_ema"])
                last_rel_delta_ema = None if not math.isfinite(rd) else rd
                consec_val = int(stop_res["consecutive_eps"])
                last_stop_info = (
                    f"{str(sr).upper()} ({consec_val}/{ph['patience']})"
                    if should_stop
                    else f"PATIENCE {consec_val}/{ph['patience']}"
                )
                last_accel_stats = _extract_accel_metrics(extrap, damp)

                hist_row = {
                    "step": total_attempted,
                    "global_step": total_attempted,
                    "phase_name": ph["name"],
                    "phase_step": phase_updates,
                    "wall_s": round(wall_now, 3),
                    "monitor_loss": round(mon_loss, 6),
                    "ema_loss": round(last_ema_loss, 6),
                    "monitor_psnr": round(mon_psnr, 4),
                    "n_splats": int(params.shape[0]),
                    "acc_groups": total_accepted_groups,
                    "rej_groups": total_rejected_groups,
                    "rel_delta_ema": last_rel_delta_ema,
                    "rel_delta": last_rel_delta_ema,
                    "eps": float(ph["eps"]),
                    "consec_eps": consec_val,
                    "patience": int(ph["patience"]),
                    "is_best": bool(stop_res["is_best"]),
                    "best_loss": float(stop_res["best_loss"]),
                    "best_psnr": float(stop_res["best_psnr"]),
                    "should_stop": should_stop,
                    "stop_reason": sr,
                    "epsilon_converged": bool(sr == "epsilon_converged"),
                    **last_accel_stats,
                }
                branch_history.append(hist_row)

                vram_now_mb = round(torch_mod.cuda.max_memory_allocated(dev) / 1e6, 1)
                if writer is not None:
                    writer.publish(
                        {
                            "dataset": dataset_name,
                            "run_state": "training",
                            "active_branch": branch_id,
                            "active_branch_label": branch_label,
                            "phase_name": ph["name"],
                            "global_step": total_attempted,
                            "phase_step": phase_updates,
                            "max_phase_updates": int(ph["max_updates"]),
                            "wall_s": round(wall_now, 2),
                            "step_per_s": round(total_attempted / max(wall_now, 1e-6), 2),
                            "n_splats": int(params.shape[0]),
                            "vram_mb": vram_now_mb,
                            "max_kkt": max_kkt_observed,
                            "acc_groups": total_accepted_groups,
                            "rej_groups": total_rejected_groups,
                            "monitor_psnr": round(mon_psnr, 3),
                            "monitor_loss": round(mon_loss, 6),
                            "ema_loss": round(last_ema_loss, 6),
                            "rel_delta_ema": last_rel_delta_ema,
                            "eps": float(ph["eps"]),
                            "consec_eps": consec_val,
                            "patience": int(ph["patience"]),
                            "stop_info": last_stop_info,
                            **last_accel_stats,
                            "baseline_history": shared_state["baseline_history"],
                            "hybrid_history": shared_state["hybrid_history"],
                            "phase_stop_rows": shared_state["phase_stop_rows"],
                            "final_summary": None,
                        },
                        pred_front_rgb_u8=pred_front_u8,
                        gt_front_rgb_u8=gt_front_u8,
                        pred_bot_rgb_u8=pred_bot_u8,
                    )

                rd_str = f"{last_rel_delta_ema:.5f}" if last_rel_delta_ema is not None else "inf"
                print(
                    f"  [{branch_id} | {ph['name']}] upd={total_attempted:4d} (ph={phase_updates:3d}) "
                    f"t={wall_now:6.2f}s | splats={int(params.shape[0]):,} | loss={mon_loss:.5f} (ema={last_ema_loss:.5f}) | "
                    f"psnr={mon_psnr:.3f} dB | lam={last_accel_stats['lam']:.3f} G_sh={last_accel_stats['G_sh']:.3f} "
                    f"rst=({last_accel_stats['abpg_sh_restarts']},{last_accel_stats['geom_rs_restarts']}) | "
                    f"rel_d={rd_str} (eps={ph['eps']:.1e}, pat={consec_val}/{ph['patience']})",
                    flush=True,
                )

                if should_stop:
                    stop_reason = str(sr or "epsilon_converged")
                    break

            d_every = int(ph.get("densify_every", 0))
            max_dens = int(ph.get("max_densifies", 0))
            if (
                d_every > 0
                and densify_count < max_dens
                and phase_updates > 0
                and phase_updates % d_every == 0
                and phase_updates < int(ph["max_updates"])
                and int(ph.get("target_splats", 0)) > 0
            ):
                n_before_d = int(params.shape[0])
                params, sh_rest, _dstats = densify_and_prune_v2(
                    params,
                    sh_rest,
                    pos_grad_acc,
                    pos_grad_cnt,
                    target_max_splats=int(ph["target_splats"]),
                    split_scale_thresh=float(ph.get("split_thresh", 0.004)),
                    max_log_scale=max_log_scale,
                )

                N = int(params.shape[0])
                pair_i, pair_j, partner_of = build_morton_pairs_fast_gpu(params)
                pos_grad_acc = torch_mod.zeros((N,), dtype=torch_mod.float32, device=dev)
                pos_grad_cnt = torch_mod.zeros((N,), dtype=torch_mod.int32, device=dev)
                curv_valid = False
                B_pair_cached = None
                diag13_cached = None
                curv_sh_cached = None
                last_same_batch_f_end = None

                y_curr, y_sh = extrap.reset(params, sh_rest, max_log_scale)
                _reset_stopper_on_densify(stopper)
                densify_count += 1
                print(
                    f"  [Densify {branch_id} | {ph['name']} @ ph={phase_updates}] "
                    f"splats {n_before_d:,} -> {N:,} (max_log_scale={max_log_scale:.2f})",
                    flush=True,
                )

        if phase_updates > last_monitored_phase_step:
            torch_mod.cuda.synchronize()
            wall_now = float(stage2a_wall_s) + (time.perf_counter() - t_train_start)
            mon_loss, mon_psnr, pred_front_u8, gt_front_u8, pred_bot_u8 = _run_batched_monitor(
                eng=eng,
                torch_mod=torch_mod,
                params=params,
                sh_rest=sh_rest,
                gpu_views=gpu_views,
                monitor_ids=monitor_ids,
                front_id=front_id,
                bot_id=bot_id,
                use_1536=use_1536,
                use_sh=use_sh,
                train_res=active_res,
            )
            stop_res = stopper.record_and_check(
                phase_step=phase_updates,
                global_step=total_attempted,
                wall_s=wall_now,
                monitor_loss=mon_loss,
                monitor_psnr=mon_psnr,
                params=params,
                sh_rest=sh_rest,
                n_splats=int(params.shape[0]),
                acc_groups=total_accepted_groups,
                rej_groups=total_rejected_groups,
            )
            stop_reason = stop_reason or stop_res.get("stop_reason") or "max_updates_cap"
            last_ema_loss = float(stop_res["ema_loss"])
            rd = float(stop_res["rel_delta_ema"])
            last_rel_delta_ema = None if not math.isfinite(rd) else rd
            consec_val = int(stop_res["consecutive_eps"])
            last_mon_loss = mon_loss
            last_mon_psnr = mon_psnr
            last_accel_stats = _extract_accel_metrics(extrap, damp)
            branch_history.append(
                {
                    "step": total_attempted,
                    "global_step": total_attempted,
                    "phase_name": ph["name"],
                    "phase_step": phase_updates,
                    "wall_s": round(wall_now, 3),
                    "monitor_loss": round(mon_loss, 6),
                    "ema_loss": round(last_ema_loss, 6),
                    "monitor_psnr": round(mon_psnr, 4),
                    "n_splats": int(params.shape[0]),
                    "acc_groups": total_accepted_groups,
                    "rej_groups": total_rejected_groups,
                    "rel_delta_ema": last_rel_delta_ema,
                    "rel_delta": last_rel_delta_ema,
                    "eps": float(ph["eps"]),
                    "consec_eps": consec_val,
                    "patience": int(ph["patience"]),
                    "is_best": bool(stop_res["is_best"]),
                    "best_loss": float(stop_res["best_loss"]),
                    "best_psnr": float(stop_res["best_psnr"]),
                    "should_stop": True,
                    "stop_reason": stop_reason,
                    "epsilon_converged": bool(stop_reason == "epsilon_converged"),
                    **last_accel_stats,
                }
            )
        elif stop_reason is None:
            stop_reason = "max_updates_cap"

        best_p, best_s = stopper.get_best_state_on(dev, params, sh_rest)
        if int(best_p.shape[0]) == int(params.shape[0]):
            params = best_p
            if int(best_s.shape[0]) == int(sh_rest.shape[0]):
                sh_rest = best_s

        final_accel_stats = _extract_accel_metrics(extrap, damp)
        final_extrap_stats = (
            extrap.get_state_stats() if hasattr(extrap, "get_state_stats") else dict(final_accel_stats)
        )
        extrap.reset(params, sh_rest, max_log_scale)
        torch_mod.cuda.synchronize()
        phase_wall_s = time.perf_counter() - t_train_start

        ps_row = {
            "branch_id": branch_id,
            "branch_label": branch_label,
            "phase_name": ph["name"],
            "res": int(active_res),
            "phase_updates": int(phase_updates),
            "max_updates": int(ph["max_updates"]),
            "eps": float(ph["eps"]),
            "patience": int(ph["patience"]),
            "min_psnr_db": round(resolved_min_psnr_db, 4),
            "stop_reason": str(stop_reason),
            "best_phase_step": int(stopper.best_step),
            "best_monitor_loss": round(float(stopper.best_loss if math.isfinite(stopper.best_loss) else (last_mon_loss or 0.0)), 6),
            "best_monitor_psnr": round(float(stopper.best_psnr if math.isfinite(stopper.best_psnr) else (last_mon_psnr or 0.0)), 4),
            "acc_groups": int(phase_acc),
            "rej_groups": int(phase_rej),
            "n_gaussians_after_grow": int(params.shape[0]),
            "n_splats": int(params.shape[0]),
            "elapsed_s": round(phase_wall_s, 3),
            **final_accel_stats,
        }
        phase_summaries.append(ps_row)
        shared_state["phase_stop_rows"].append(ps_row)

        del pair_i, pair_j, partner_of, pos_grad_acc, pos_grad_cnt, B_pair_cached, diag13_cached, curv_sh_cached
        torch_mod.cuda.empty_cache()

        print(
            f"  [Phase Done: {ph['name']}] reason={stop_reason} at {phase_updates}/{ph['max_updates']} upd | "
            f"best_psnr={ps_row['best_monitor_psnr']:.3f} dB | splats={int(params.shape[0]):,} | t={phase_wall_s:.2f}s",
            flush=True,
        )

    torch_mod.cuda.synchronize()
    stage2b_train_s = time.perf_counter() - t_train_start
    if hasattr(damp, "get_stats"):
        damp_stats = damp.get_stats()
    elif hasattr(damp, "get_state_stats"):
        damp_stats = damp.get_state_stats()
    else:
        damp_stats = {"lam": float(damp.lam)}

    return {
        "params": params,
        "sh_rest": sh_rest,
        "stage2b_train_s": stage2b_train_s,
        "total_attempted": total_attempted,
        "total_accepted_groups": total_accepted_groups,
        "total_rejected_groups": total_rejected_groups,
        "max_kkt_observed": max_kkt_observed,
        "global_hit_times": global_hit_times,
        "branch_history": branch_history,
        "phase_summaries": phase_summaries,
        "last_ema_loss": last_ema_loss,
        "last_rel_delta_ema": last_rel_delta_ema,
        "extrap_stats": final_extrap_stats,
        "damp_stats": damp_stats,
        "accel_end": final_accel_stats,
    }


def run_branch(
    branch_id: str,
    scene: dict[str, Any],
    gpu_views: dict[str, Any],
    eng: Any,
    deps: dict[str, Any],
    phases: list[dict[str, Any]],
    writer: LiveWebStateWriter | None,
    shared_state: dict[str, Any],
    smoke_test: bool = False,
    seed_ply_path: Path | None = None,
    stage2a_wall_s: float = 0.0,
) -> dict[str, Any]:
    """Run one Stage 2b optimization branch (`baseline` or `v3_hybrid`) with identical pruned seed."""
    if branch_id not in ("baseline", "v3_hybrid"):
        raise ValueError(f"Unsupported branch_id: {branch_id}")

    torch_mod = deps["torch"]
    export_world_ply_sh2 = deps["export_world_ply_sh2"]
    evaluate_ply_36views_1024 = deps["evaluate_ply_36views_1024"]
    compute_ply_geometry_stats = deps["compute_ply_geometry_stats"]
    dataset_name = str(scene["dataset"])
    group_order = tuple(scene["group_order"])
    group_labels = dict(scene["group_labels"])

    dev = torch_mod.device("cuda")
    torch_mod.cuda.reset_peak_memory_stats(dev)

    is_hybrid = branch_id == "v3_hybrid"
    branch_label = "v3 Bregman + ABPG-g + V5" if is_hybrid else "v3 Baseline"

    params, sh_rest, n_raw_seed = _load_and_prune_seed_tensors(
        seed_ply_path=seed_ply_path,
        scene=scene,
        torch_mod=torch_mod,
        dev=dev,
        min_seed_op=0.020,
    )

    opt = _optimize_phases(
        branch_id=branch_id,
        branch_label=branch_label,
        is_hybrid=is_hybrid,
        params=params,
        sh_rest=sh_rest,
        scene=scene,
        gpu_views=gpu_views,
        eng=eng,
        deps=deps,
        phases=phases,
        writer=writer,
        shared_state=shared_state,
        smoke_test=smoke_test,
        force_full_batch=False,
        stage2a_wall_s=stage2a_wall_s,
    )
    params = opt["params"]
    sh_rest = opt["sh_rest"]
    stage2b_train_s = float(opt["stage2b_train_s"])
    total_train_s = float(stage2a_wall_s) + stage2b_train_s

    alive_final = torch_mod.sigmoid(params[:, 9]) >= 0.005
    if int(alive_final.sum().item()) >= 10000:
        params_final = params[alive_final].contiguous()
        sh_final = sh_rest[alive_final].contiguous()
    else:
        params_final = params.contiguous()
        sh_final = sh_rest.contiguous()
    del params, sh_rest
    torch_mod.cuda.empty_cache()

    if branch_id == "baseline":
        out_dir = WORK_DIR / "out_v3_baseline"
        ply_name = "eastern_v3_baseline.ply"
        metrics_name = "metrics_baseline.json"
    else:
        out_dir = WORK_DIR / "out_v3_hybrid"
        ply_name = "eastern_v3_hybrid.ply"
        metrics_name = "metrics_v3_hybrid.json"

    out_dir.mkdir(parents=True, exist_ok=True)
    ply_path = out_dir / ply_name
    export_world_ply_sh2(
        params_final,
        sh_final,
        scene["scene_center"],
        scene["cam_extent"],
        ply_path,
    )

    peak_vram_mb = round(torch_mod.cuda.max_memory_allocated(dev) / 1e6, 1)
    total_attempted = int(opt["total_attempted"])
    total_accepted_groups = int(opt["total_accepted_groups"])
    total_rejected_groups = int(opt["total_rejected_groups"])
    max_kkt_observed = float(opt["max_kkt_observed"])
    branch_history = opt["branch_history"]
    phase_summaries = opt["phase_summaries"]
    last_ema_loss = opt["last_ema_loss"]
    last_rel_delta_ema = opt["last_rel_delta_ema"]
    accel_end = opt["accel_end"]

    if writer is not None:
        monitor_ids = [int(i) for i in scene["monitor_ids"]]
        front_id, bot_id = _resolve_live_ids(scene, monitor_ids)
        for req_id in (front_id, bot_id):
            if req_id not in monitor_ids:
                monitor_ids.append(req_id)
        final_use_1536 = bool(phases[-1].get("use_1536", False))
        final_train_res = int(phases[-1].get("train_res", 1536 if final_use_1536 else 1024))
        m_loss, m_psnr, pf_u8, gf_u8, pb_u8 = _run_batched_monitor(
            eng=eng,
            torch_mod=torch_mod,
            params=params_final,
            sh_rest=sh_final,
            gpu_views=gpu_views,
            monitor_ids=monitor_ids,
            front_id=front_id,
            bot_id=bot_id,
            use_1536=final_use_1536,
            use_sh=bool(phases[-1]["use_sh"]),
            train_res=final_train_res,
        )
        writer.publish(
            {
                "dataset": dataset_name,
                "run_state": "evaluating",
                "active_branch": branch_id,
                "active_branch_label": branch_label,
                "phase_name": phases[-1]["name"],
                "global_step": total_attempted,
                "phase_step": phase_summaries[-1]["phase_updates"],
                "max_phase_updates": int(phases[-1]["max_updates"]),
                "wall_s": round(total_train_s, 2),
                "step_per_s": round(total_attempted / max(total_train_s, 1e-6), 2),
                "n_splats": int(params_final.shape[0]),
                "vram_mb": peak_vram_mb,
                "max_kkt": max_kkt_observed,
                "acc_groups": total_accepted_groups,
                "rej_groups": total_rejected_groups,
                "monitor_psnr": round(m_psnr, 3),
                "monitor_loss": round(m_loss, 6),
                "ema_loss": last_ema_loss if last_ema_loss is not None else round(m_loss, 6),
                "rel_delta_ema": last_rel_delta_ema,
                "eps": float(phases[-1]["eps"]),
                "consec_eps": int(branch_history[-1]["consec_eps"]) if branch_history else 0,
                "patience": int(phases[-1]["patience"]),
                "stop_info": f"CHẤM @1024px ({phase_summaries[-1]['stop_reason']})",
                **accel_end,
                "baseline_history": shared_state["baseline_history"],
                "hybrid_history": shared_state["hybrid_history"],
                "phase_stop_rows": shared_state["phase_stop_rows"],
                "final_summary": None,
            },
            pred_front_rgb_u8=pf_u8,
            gt_front_rgb_u8=gf_u8,
            pred_bot_rgb_u8=pb_u8,
            blocking=True,
        )

    eval_res_dict = _call_with_supported_kwargs(
        evaluate_ply_36views_1024,
        ply_path,
        scene["sparse_txt_dir"],
        scene["images_dir"],
        eval_res=1024,
        bg=0.12,
        dataset=dataset_name,
    )
    geom_raw = _call_with_supported_kwargs(
        compute_ply_geometry_stats,
        ply_path,
        cam_extent=scene["cam_extent"],
        scene_center=scene["scene_center"],
    )
    geometry_stats = _build_geometry_summary(eval_res_dict, geom_raw, scene=scene)

    poster_views = _render_poster_views_from_params(
        eng=eng,
        torch_mod=torch_mod,
        params=params_final,
        sh_rest=sh_final,
        scene=scene,
        group_order=group_order,
        group_labels=group_labels,
        eval_res_dict=eval_res_dict,
    )

    serialized_hits = {
        str(k): {
            "wall_s": round(float(v["wall_s"]), 3),
            "global_step": int(v["global_step"]),
            "phase_name": str(v["phase_name"]),
            "phase_step": int(v["phase_step"]),
            "psnr": round(float(v["psnr"]), 4),
        }
        for k, v in sorted(opt["global_hit_times"].items(), key=lambda kv: float(kv[0]))
    }

    overall_stop_reason = (
        "epsilon_converged"
        if any(ps["stop_reason"] == "epsilon_converged" for ps in phase_summaries)
        else phase_summaries[-1]["stop_reason"]
    )
    per_group_eval = _get_eval_groups_dict(eval_res_dict)

    branch_metrics: dict[str, Any] = {
        "dataset": dataset_name,
        "branch_id": branch_id,
        "branch_label": branch_label,
        "bregman_op": bool(is_hybrid),
        "enable_geom_v5": bool(is_hybrid),
        "enable_sh_abpg": bool(is_hybrid),
        "enable_adaptive_restart": bool(is_hybrid),
        "smoke_test": bool(smoke_test),
        "seed_raw_splats": int(n_raw_seed),
        "stage2a_seed_seconds": round(float(stage2a_wall_s), 3),
        "stage2b_qp_seconds": round(stage2b_train_s, 3),
        "wall_seconds": round(total_train_s, 3),
        "wall_minutes": round(total_train_s / 60.0, 3),
        "total_attempted_updates": total_attempted,
        "accepted_groups": total_accepted_groups,
        "rejected_groups": total_rejected_groups,
        "rollback_rate_pct": round(
            100.0 * total_rejected_groups / max(1, total_accepted_groups + total_rejected_groups), 2
        ),
        "max_kkt_residual": float(max_kkt_observed),
        "peak_vram_mb": peak_vram_mb,
        "final_active_splats": int(params_final.shape[0]),
        "ply_path": str(ply_path),
        "ply_mb": round(ply_path.stat().st_size / 1e6, 2),
        "stop_reason": overall_stop_reason,
        "accel_end": accel_end,
        "extrapolator_stats": opt["extrap_stats"],
        "damping_stats": opt["damp_stats"],
        "milestone_hit_times": serialized_hits,
        "phase_summaries": phase_summaries,
        "history": branch_history,
        "geometry_stats": geometry_stats,
        "eval_1024": eval_res_dict,
        "overall": eval_res_dict["overall"],
        "per_group": per_group_eval,
        "per_tier": per_group_eval,
    }

    metrics_path = out_dir / metrics_name
    metrics_path.write_text(
        json.dumps(_sanitize_json(branch_metrics), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    branch_metrics["_poster_views"] = poster_views

    del params_final, sh_final
    gc.collect()
    torch_mod.cuda.empty_cache()

    ov = eval_res_dict["overall"]
    print(
        f"[{branch_label} DONE] wall={total_train_s:.2f}s | upd={total_attempted} | "
        f"splats={branch_metrics['final_active_splats']:,} | VRAM={peak_vram_mb} MB | "
        f"@1024px PSNR={ov.get('mean_psnr_db', 0.0):.3f} dB | SSIM={ov.get('mean_ssim', 0.0):.4f} | "
        f"Alpha-IoU={ov.get('mean_alpha_iou', 0.0):.5f} | Ten={ov.get('tenengrad_ratio_vs_gt', 0.0):.4f} | "
        f"op_med={geometry_stats.get('op_med')} | rg_p50_mm={geometry_stats.get('rg_p50_mm')}",
        flush=True,
    )
    return branch_metrics


# ---------------------------------------------------------------------------
# --probe-only Diagnostic Mode
# ---------------------------------------------------------------------------
def run_probe_mode(
    args: argparse.Namespace,
    deps: dict[str, Any],
    scene: dict[str, Any],
    seed_ply_path: Path,
    stage2a_wall_s: float,
    writer: LiveWebStateWriter | None,
    shared_state: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate pruned Stage 2a seed PLY at 36 views @1024px + geometry stats, run 1 cycle
    (6 updates = 2 groups of 3 steps) of `v3_hybrid`, re-evaluate, and save `probe_v3_result.json`.
    """
    torch_mod = deps["torch"]
    export_world_ply_sh2 = deps["export_world_ply_sh2"]
    evaluate_ply_36views_1024 = deps["evaluate_ply_36views_1024"]
    compute_ply_geometry_stats = deps["compute_ply_geometry_stats"]

    print(f"[Probe] Packing GPU VRAM 1024px views for `{scene['dataset']}`...", flush=True)
    dev = torch_mod.device("cuda")
    gpu_views = _call_with_supported_kwargs(
        deps["build_gpu_vram_views_v3"],
        scene,
        device=dev,
        include_1024=True,
        include_1536=False,
    )
    eng = deps["FastGpuQP2BregmanSh2Engine"]()

    torch_mod.cuda.reset_peak_memory_stats(dev)
    params, sh_rest, n_raw_seed = _load_and_prune_seed_tensors(
        seed_ply_path=seed_ply_path,
        scene=scene,
        torch_mod=torch_mod,
        dev=dev,
        min_seed_op=0.020,
    )
    n_pruned_seed = int(params.shape[0])

    probe_dir = WORK_DIR / "probe_tmp"
    if probe_dir.exists():
        shutil.rmtree(probe_dir, ignore_errors=True)
    probe_dir.mkdir(parents=True, exist_ok=True)
    probe_seed_ply = probe_dir / "probe_seed_pruned.ply"
    probe_after_ply = probe_dir / "probe_after_6upd.ply"

    export_world_ply_sh2(params, sh_rest, scene["scene_center"], scene["cam_extent"], probe_seed_ply)

    def _measure_close_parity_1024(ply_for_parity: Path, p_ten: Any, sh_ten: Any) -> float | None:
        try:
            import importlib as _imp
            _nvrtc_dir = r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_turbo_sloyd_1280"
            _s3a_dir = r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_multiscale36_dca"
            for _p in (_nvrtc_dir, _s3a_dir):
                if _p not in sys.path:
                    sys.path.insert(0, _p)
            _mn = _imp.import_module("mod_nvrtc_fast_depth_rgb")
            _ms3 = _imp.import_module("02_stage3a_dca_surface_splats")
            _, _poses_ref = _ms3.load_colmap_poses(Path(scene["sparse_txt_dir"]))
            _arr_p, _props_p, _ = _ms3.load_ply_structured(ply_for_parity)
            _spl_p = _ms3.build_splats_dict_for_nvrtc(_arr_p, _props_p, dev)
            _par_ids = [i for i in (22, 27, 28, 32) if i < len(scene["names"])] or [0, min(len(scene["names"]) - 1, 1)]
            _par_psnrs: list[float] = []
            _vres10, _res10 = _select_vres_entry(gpu_views, train_res=1024, use_1536=False)
            _scale_k = float(_res10) / float(scene["W"])
            for _vi in _par_ids:
                _, _a_r, _rgb_r = _mn.render_36_views_median_depth_cuda(
                    _spl_p, [_poses_ref[_vi]], H=_res10, W=_res10
                )
                _ref_c = (_rgb_r[0] + (1.0 - _a_r[0].unsqueeze(-1)) * 0.12).clamp(0.0, 1.0)
                _cR = _vres10["R"][[_vi]]
                _cC = _vres10["C"][[_vi]]
                _cK = torch_mod.from_numpy(
                    np.ascontiguousarray(scene["K_1536"][[_vi]] * _scale_k, dtype=np.float32)
                ).to(dev)
                _eng_c, _ = eng.render_views(
                    p_ten, sh_ten, _cR, _cC, _cK, _res10, _res10, bg_rgb=(0.12, 0.12, 0.12), use_sh=True
                )
                _mse = float(torch_mod.mean((_eng_c[0].clamp(0.0, 1.0) - _ref_c) ** 2).item())
                _par_psnrs.append(-10.0 * math.log10(max(_mse, 1e-10)))
                del _a_r, _rgb_r, _ref_c, _eng_c, _cR, _cC, _cK
            del _spl_p, _arr_p, _props_p
            torch_mod.cuda.empty_cache()
            return round(float(min(_par_psnrs)), 3)
        except Exception as _exc:
            print(f"[Probe Warn] Could not measure close-up renderer parity: {_exc}", flush=True)
            return None

    renderer_parity_close_psnr_db = _measure_close_parity_1024(probe_seed_ply, params, sh_rest)
    if renderer_parity_close_psnr_db is not None:
        print(
            f"[Probe] Renderer parity @1024px seed close-ups (22,27,28,32): min PSNR = {renderer_parity_close_psnr_db:.2f} dB",
            flush=True,
        )

    print("[Probe] Evaluating pruned Stage 2a seed @1024px (36 views)...", flush=True)
    seed_eval = _call_with_supported_kwargs(
        evaluate_ply_36views_1024,
        probe_seed_ply,
        scene["sparse_txt_dir"],
        scene["images_dir"],
        eval_res=1024,
        bg=0.12,
        dataset=scene["dataset"],
    )
    seed_geom_raw = _call_with_supported_kwargs(
        compute_ply_geometry_stats,
        probe_seed_ply,
        cam_extent=scene["cam_extent"],
        scene_center=scene["scene_center"],
    )
    seed_geom = _build_geometry_summary(seed_eval, seed_geom_raw, scene=scene)

    probe_phases = build_v3_phases(
        smoke_test=False,
        max_updates=6,
        eps=float(args.eps),
        lam_min=float(args.lam_min),
        min_psnr_db=args.min_psnr_db,
    )
    probe_phases[0]["min_updates"] = 6
    probe_phases[0]["max_updates"] = 6

    opt = _optimize_phases(
        branch_id="v3_hybrid",
        branch_label="v3 Probe (6 Updates = 2x3 Groups)",
        is_hybrid=True,
        params=params,
        sh_rest=sh_rest,
        scene=scene,
        gpu_views=gpu_views,
        eng=eng,
        deps=deps,
        phases=probe_phases,
        writer=writer,
        shared_state=shared_state,
        smoke_test=False,
        force_full_batch=True,
        stage2a_wall_s=stage2a_wall_s,
    )

    params_after = opt["params"]
    sh_after = opt["sh_rest"]
    export_world_ply_sh2(params_after, sh_after, scene["scene_center"], scene["cam_extent"], probe_after_ply)
    peak_vram_mb = round(torch_mod.cuda.max_memory_allocated(dev) / 1e6, 1)
    renderer_parity_after_psnr_db = _measure_close_parity_1024(probe_after_ply, params_after, sh_after)
    if renderer_parity_after_psnr_db is not None:
        print(
            f"[Probe] Renderer parity @1024px post-6upd close-ups (22,27,28,32): min PSNR = {renderer_parity_after_psnr_db:.2f} dB",
            flush=True,
        )

    del params_after, sh_after
    gc.collect()
    torch_mod.cuda.empty_cache()

    print("[Probe] Evaluating post-6-step v3_hybrid @1024px (36 views)...", flush=True)
    probe_eval = _call_with_supported_kwargs(
        evaluate_ply_36views_1024,
        probe_after_ply,
        scene["sparse_txt_dir"],
        scene["images_dir"],
        eval_res=1024,
        bg=0.12,
        dataset=scene["dataset"],
    )
    probe_geom_raw = _call_with_supported_kwargs(
        compute_ply_geometry_stats,
        probe_after_ply,
        cam_extent=scene["cam_extent"],
        scene_center=scene["scene_center"],
    )
    probe_geom = _build_geometry_summary(probe_eval, probe_geom_raw, scene=scene)

    seed_ov = seed_eval["overall"]
    probe_ov = probe_eval["overall"]
    seed_psnr = float(seed_ov.get("mean_psnr_db", 0.0))
    probe_psnr = float(probe_ov.get("mean_psnr_db", 0.0))
    seed_ten = float(seed_ov.get("tenengrad_ratio_vs_gt", 0.0))
    probe_ten = float(probe_ov.get("tenengrad_ratio_vs_gt", 0.0))
    accel_end = opt["accel_end"]

    probe_result: dict[str, Any] = {
        "dataset": scene["dataset"],
        "seed_ply": str(seed_ply_path),
        "renderer_parity_close_psnr_db": renderer_parity_close_psnr_db,
        "renderer_parity_after_psnr_db": renderer_parity_after_psnr_db,
        "n_raw_seed": int(n_raw_seed),
        "n_pruned_seed": int(n_pruned_seed),
        "seed_psnr": round(seed_psnr, 4),
        "probe_psnr": round(probe_psnr, 4),
        "delta_psnr": round(probe_psnr - seed_psnr, 4),
        "seed_tenengrad": round(seed_ten, 4),
        "probe_tenengrad": round(probe_ten, 4),
        "delta_tenengrad": round(probe_ten - seed_ten, 4),
        "seed_back_views_psnr_db": seed_geom.get("back_views_psnr_db"),
        "probe_back_views_psnr_db": probe_geom.get("back_views_psnr_db"),
        "op_med_before": seed_geom.get("op_med"),
        "op_med_after": probe_geom.get("op_med"),
        "rg_p50_before_mm": seed_geom.get("rg_p50_mm"),
        "rg_p50_after_mm": probe_geom.get("rg_p50_mm"),
        "acc_groups": int(opt["total_accepted_groups"]),
        "rej_groups": int(opt["total_rejected_groups"]),
        "lam_end": float(accel_end["lam"]),
        "G_sh_end": float(accel_end["G_sh"]),
        "theta_sh_end": float(accel_end["theta_sh"]),
        "abpg_sh_restarts": int(accel_end["abpg_sh_restarts"]),
        "geom_rs_restarts": int(accel_end["geom_rs_restarts"]),
        "peak_vram_mb": peak_vram_mb,
        "stage2a_wall_s": round(float(stage2a_wall_s), 3),
        "probe_cycle_wall_s": round(float(opt["stage2b_train_s"]), 3),
        "seed_geometry_stats": seed_geom,
        "probe_geometry_stats": probe_geom,
        "seed_eval": seed_eval,
        "probe_eval": probe_eval,
    }

    out_json = WORK_DIR / "probe_v3_result.json"
    out_json.write_text(json.dumps(_sanitize_json(probe_result), indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 78, flush=True)
    print(
        f"[PROBE v3 DONE] dataset={scene['dataset']} | splats={n_pruned_seed:,} (raw {n_raw_seed:,}) | "
        f"PSNR: {seed_psnr:.3f} -> {probe_psnr:.3f} dB (delta={probe_result['delta_psnr']:+.4f} dB)",
        flush=True,
    )
    print(
        f"  Tenengrad: {seed_ten:.4f} -> {probe_ten:.4f} | op_med: {probe_result['op_med_before']} -> {probe_result['op_med_after']} | "
        f"rg_p50_mm: {probe_result['rg_p50_before_mm']} -> {probe_result['rg_p50_after_mm']}",
        flush=True,
    )
    print(
        f"  back_psnr: {probe_result['seed_back_views_psnr_db']} -> {probe_result['probe_back_views_psnr_db']} | "
        f"acc/rej={probe_result['acc_groups']}/{probe_result['rej_groups']} | lam={probe_result['lam_end']:.3f} | "
        f"G_sh={probe_result['G_sh_end']:.3f} | theta_sh={probe_result['theta_sh_end']:.3f} | "
        f"restarts(sh={probe_result['abpg_sh_restarts']}, geom={probe_result['geom_rs_restarts']}) | "
        f"VRAM={peak_vram_mb} MB | seed_s={probe_result['stage2a_wall_s']}s | cycle_s={probe_result['probe_cycle_wall_s']}s",
        flush=True,
    )
    print(f"  Saved: {out_json}", flush=True)
    print("=" * 78, flush=True)
    return probe_result


# ---------------------------------------------------------------------------
# External Benchmark Loader & Consolidated Summary Builder
# ---------------------------------------------------------------------------
def _load_external_references() -> dict[str, Any]:
    """Load Old 36-View, Multiscale36 Brush, v2 Hybrid, v1 Hybrid, and Brush 4-Tier refs."""
    refs: dict[str, Any] = {
        "old_hardcoded_36": {
            "wall_seconds": BENCHMARKS["old_36_time_s"],
            "mean_psnr_db": BENCHMARKS["old_36_psnr_db"],
            "fullbody_20_psnr_db": BENCHMARKS["old_36_fullbody_20_psnr_db"],
            "closeup_16_psnr_db": BENCHMARKS["old_36_closeup_16_psnr_db"],
            "mean_bbox_psnr_db": BENCHMARKS["old_36_bbox_psnr_db"],
            "mean_alpha_iou": BENCHMARKS["old_36_alpha_iou"],
            "tenengrad_ratio_vs_gt": BENCHMARKS["old_36_tenengrad_ratio"],
            "n_splats": BENCHMARKS["old_36_splats"],
            "per_group": {},
        },
        "multiscale36_brush": {
            "wall_seconds": BENCHMARKS["multiscale36_brush_time_s"],
            "mean_psnr_db": BENCHMARKS["multiscale36_brush_psnr_db"],
            "fullbody_20_psnr_db": BENCHMARKS["multiscale36_brush_fullbody_20_psnr_db"],
            "closeup_16_psnr_db": BENCHMARKS["multiscale36_brush_closeup_16_psnr_db"],
            "tenengrad_ratio_vs_gt": BENCHMARKS["multiscale36_brush_tenengrad_ratio"],
            "n_splats": 280000,
            "per_group": {},
        },
        "v2_hybrid": {
            "wall_seconds": BENCHMARKS["v2_hybrid_time_s"],
            "stage2b_qp_seconds": BENCHMARKS["v2_hybrid_stage2b_s"],
            "total_attempted_updates": BENCHMARKS["v2_hybrid_updates"],
            "mean_psnr_db": BENCHMARKS["v2_hybrid_psnr_db"],
            "tenengrad_ratio_vs_gt": BENCHMARKS["v2_hybrid_tenengrad_ratio"],
            "n_splats": BENCHMARKS["v2_hybrid_splats"],
            "per_group": {},
        },
        "v1_hybrid": {
            "wall_seconds": BENCHMARKS["v1_hybrid_time_s"],
            "mean_psnr_db": BENCHMARKS["v1_hybrid_psnr_db"],
            "n_splats": BENCHMARKS["v1_hybrid_splats"],
            "per_group": {},
        },
        "brush_4tier": {
            "wall_seconds": BENCHMARKS["brush_4tier_time_s"],
            "mean_psnr_db": BENCHMARKS["brush_4tier_psnr_db"],
            "n_splats": BENCHMARKS["brush_4tier_splats"],
            "per_group": {},
        },
    }

    if OLD_STAGE2_AUDIT_JSON.is_file():
        try:
            d = json.loads(OLD_STAGE2_AUDIT_JSON.read_text(encoding="utf-8"))
            st2 = d.get("stage12_summary", {}).get("stage2", {})
            ev = d.get("eval_1024px_36views_s3_dca_stage2", {})
            if st2.get("stage2_brush_s") is not None:
                refs["old_hardcoded_36"]["wall_seconds"] = float(st2["stage2_brush_s"])
            if ev.get("mean_psnr_db") is not None:
                refs["old_hardcoded_36"]["mean_psnr_db"] = float(ev["mean_psnr_db"])
                refs["old_hardcoded_36"]["fullbody_20_psnr_db"] = float(ev.get("fullbody_20_psnr_db", 35.393))
                refs["old_hardcoded_36"]["closeup_16_psnr_db"] = float(ev.get("closeup_16_psnr_db", 35.759))
                refs["old_hardcoded_36"]["mean_bbox_psnr_db"] = float(ev.get("mean_bbox_psnr_db", 33.037))
                refs["old_hardcoded_36"]["mean_alpha_iou"] = float(ev.get("mean_alpha_iou", 0.98855))
                refs["old_hardcoded_36"]["tenengrad_ratio_vs_gt"] = float(ev.get("tenengrad_ratio_vs_gt", 0.9409))
                refs["old_hardcoded_36"]["n_splats"] = int(ev.get("n_splats", 280000))
            b_st2 = d.get("stage12_summary", {}).get("baseline_comparison", {}).get("stage2", {})
            b_ev = d.get("eval_1024px_36views_baseline_stage2", {})
            if b_st2.get("stage2_brush_s") is not None:
                refs["multiscale36_brush"]["wall_seconds"] = float(b_st2["stage2_brush_s"])
            if b_ev.get("mean_psnr_db") is not None:
                refs["multiscale36_brush"]["mean_psnr_db"] = float(b_ev["mean_psnr_db"])
                refs["multiscale36_brush"]["fullbody_20_psnr_db"] = float(b_ev.get("fullbody_20_psnr_db", 35.433))
                refs["multiscale36_brush"]["closeup_16_psnr_db"] = float(b_ev.get("closeup_16_psnr_db", 36.084))
                refs["multiscale36_brush"]["tenengrad_ratio_vs_gt"] = float(b_ev.get("tenengrad_ratio_vs_gt", 0.9579))
        except Exception:
            pass

    if V2_SUMMARY_JSON.is_file():
        try:
            d = json.loads(V2_SUMMARY_JSON.read_text(encoding="utf-8"))
            v2h = d.get("v5_hybrid") or {}
            if v2h:
                refs["v2_hybrid"]["wall_seconds"] = float(v2h.get("wall_seconds", BENCHMARKS["v2_hybrid_time_s"]))
                refs["v2_hybrid"]["stage2b_qp_seconds"] = float(
                    v2h.get("stage2b_qp_seconds", BENCHMARKS["v2_hybrid_stage2b_s"])
                )
                refs["v2_hybrid"]["total_attempted_updates"] = int(
                    v2h.get("total_attempted_updates", BENCHMARKS["v2_hybrid_updates"])
                )
                refs["v2_hybrid"]["n_splats"] = int(v2h.get("final_active_splats", BENCHMARKS["v2_hybrid_splats"]))
                ov = v2h.get("overall") or {}
                if ov.get("mean_psnr_db") is not None:
                    refs["v2_hybrid"]["mean_psnr_db"] = float(ov["mean_psnr_db"])
                    refs["v2_hybrid"]["tenengrad_ratio_vs_gt"] = float(
                        ov.get("tenengrad_ratio_vs_gt", BENCHMARKS["v2_hybrid_tenengrad_ratio"])
                    )
                    refs["v2_hybrid"]["mean_bbox_psnr_db"] = ov.get("mean_bbox_psnr_db")
                    refs["v2_hybrid"]["mean_alpha_iou"] = ov.get("mean_alpha_iou")
                if v2h.get("per_tier"):
                    refs["v2_hybrid"]["per_group"] = v2h["per_tier"]
        except Exception:
            pass

    if OLD_HARDCODED_SUMMARY_JSON.is_file():
        try:
            d = json.loads(OLD_HARDCODED_SUMMARY_JSON.read_text(encoding="utf-8"))
            t_old = d.get("timings_comparison", {}).get("old_hardcoded_36", {})
            s2_old = d.get("stage2_overall_comparison", {}).get("old_hardcoded_36", {})
            if t_old.get("stage2_brush_s") is not None:
                refs["old_hardcoded_36"]["wall_seconds"] = float(t_old["stage2_brush_s"])
            if s2_old.get("mean_psnr_db") is not None:
                refs["old_hardcoded_36"]["mean_psnr_db"] = float(s2_old["mean_psnr_db"])
        except Exception:
            pass

    if V1_SUMMARY_JSON.is_file():
        try:
            d = json.loads(V1_SUMMARY_JSON.read_text(encoding="utf-8"))
            vh = d.get("v5_hybrid") or {}
            if vh:
                refs["v1_hybrid"]["wall_seconds"] = float(vh.get("wall_seconds", BENCHMARKS["v1_hybrid_time_s"]))
                refs["v1_hybrid"]["n_splats"] = int(vh.get("final_active_splats", BENCHMARKS["v1_hybrid_splats"]))
                ov = vh.get("overall") or {}
                if ov.get("mean_psnr_db") is not None:
                    refs["v1_hybrid"]["mean_psnr_db"] = float(ov["mean_psnr_db"])
                if vh.get("per_tier"):
                    refs["v1_hybrid"]["per_group"] = vh["per_tier"]
        except Exception:
            pass

    if BRUSH_METRICS_JSON.is_file():
        try:
            d = json.loads(BRUSH_METRICS_JSON.read_text(encoding="utf-8"))
            refs["brush_4tier"]["wall_seconds"] = float(d.get("stage2_brush_s", BENCHMARKS["brush_4tier_time_s"]))
            refs["brush_4tier"]["mean_psnr_db"] = float(d.get("mean_psnr_db", BENCHMARKS["brush_4tier_psnr_db"]))
            refs["brush_4tier"]["n_splats"] = int(d.get("ply_splats", BENCHMARKS["brush_4tier_splats"]))
            refs["brush_4tier"]["overall"] = d.get("overall") or {}
            refs["brush_4tier"]["per_group"] = d.get("per_tier") or {}
        except Exception:
            pass

    return refs


def build_ab_v3_comparison_summary(
    baseline_metrics: dict[str, Any] | None,
    hybrid_metrics: dict[str, Any] | None,
    refs: dict[str, Any],
    dataset: str,
    group_order: tuple[str, ...],
    group_labels: dict[str, str],
    smoke_test: bool,
) -> dict[str, Any]:
    """Build consolidated `ab_v3_comparison_summary.json` comparing v3 Hybrid vs v3 Baseline vs Old 36 & v2."""
    old_ref = refs["old_hardcoded_36"]
    v2_ref = refs["v2_hybrid"]
    ms_brush_ref = refs["multiscale36_brush"]

    old_psnr = float(old_ref["mean_psnr_db"])
    old_time = float(old_ref["wall_seconds"])
    v2_psnr = float(v2_ref["mean_psnr_db"])
    v2_time = float(v2_ref["wall_seconds"])

    def _beat_check(m: dict[str, Any] | None) -> dict[str, Any] | None:
        if m is None:
            return None
        ov = m.get("overall", {})
        p = float(ov.get("mean_psnr_db", 0.0))
        t = float(m.get("wall_seconds", 1e9))
        return {
            "beat_old_36_views": bool(p > old_psnr and t < old_time),
            "psnr_gain_vs_old36_db": round(p - old_psnr, 3),
            "speedup_vs_old36": round(old_time / max(t, 1e-6), 3),
            "time_saved_vs_old36_s": round(old_time - t, 2),
            "psnr_diff_vs_v2_hybrid_db": round(p - v2_psnr, 3),
            "speedup_vs_v2_hybrid": round(v2_time / max(t, 1e-6), 3),
            "psnr_diff_vs_ms36_brush_db": round(p - float(ms_brush_ref["mean_psnr_db"]), 3),
            "speedup_vs_ms36_brush": round(float(ms_brush_ref["wall_seconds"]) / max(t, 1e-6), 3),
        }

    primary = hybrid_metrics if hybrid_metrics is not None else baseline_metrics
    primary_chk = _beat_check(primary)
    beat_old_36_views = bool(primary_chk["beat_old_36_views"]) if primary_chk is not None else False

    v3_vs_baseline: dict[str, Any] = {}
    per_phase_comparison: list[dict[str, Any]] = []
    if baseline_metrics is not None and hybrid_metrics is not None:
        bw = max(float(baseline_metrics["wall_seconds"]), 1e-6)
        hw = max(float(hybrid_metrics["wall_seconds"]), 1e-6)
        bs2b = max(float(baseline_metrics.get("stage2b_qp_seconds", bw)), 1e-6)
        hs2b = max(float(hybrid_metrics.get("stage2b_qp_seconds", hw)), 1e-6)
        bs = int(baseline_metrics["total_attempted_updates"])
        hs = int(hybrid_metrics["total_attempted_updates"])
        bo = baseline_metrics["overall"]
        ho = hybrid_metrics["overall"]
        bg = baseline_metrics.get("geometry_stats") or {}
        hg = hybrid_metrics.get("geometry_stats") or {}
        v3_vs_baseline = {
            "wall_time_speedup": round(bw / hw, 3),
            "wall_time_saved_s": round(bw - hw, 3),
            "wall_time_saved_pct": round(100.0 * (bw - hw) / bw, 2),
            "stage2b_speedup": round(bs2b / hs2b, 3),
            "stage2b_saved_s": round(bs2b - hs2b, 3),
            "stage2b_saved_pct": round(100.0 * (bs2b - hs2b) / bs2b, 2),
            "baseline_total_updates": bs,
            "hybrid_total_updates": hs,
            "step_savings": bs - hs,
            "step_reduction_pct": round(100.0 * (bs - hs) / max(bs, 1), 2),
            "psnr_diff_db": round(float(ho.get("mean_psnr_db", 0.0)) - float(bo.get("mean_psnr_db", 0.0)), 3),
            "bbox_psnr_diff_db": round(float(ho.get("mean_bbox_psnr_db", 0.0)) - float(bo.get("mean_bbox_psnr_db", 0.0)), 3),
            "ssim_diff": round(float(ho.get("mean_ssim", 0.0) or 0.0) - float(bo.get("mean_ssim", 0.0) or 0.0), 5),
            "alpha_iou_diff": round(float(ho.get("mean_alpha_iou", 0.0)) - float(bo.get("mean_alpha_iou", 0.0)), 5),
            "tenengrad_ratio_diff": round(
                float(ho.get("tenengrad_ratio_vs_gt", 0.0)) - float(bo.get("tenengrad_ratio_vs_gt", 0.0)), 4
            ),
            "fullbody_20_psnr_diff_db": (
                round(float(hg["fullbody_20_psnr_db"]) - float(bg["fullbody_20_psnr_db"]), 3)
                if hg.get("fullbody_20_psnr_db") is not None and bg.get("fullbody_20_psnr_db") is not None
                else None
            ),
            "closeup_16_psnr_diff_db": (
                round(float(hg["closeup_16_psnr_db"]) - float(bg["closeup_16_psnr_db"]), 3)
                if hg.get("closeup_16_psnr_db") is not None and bg.get("closeup_16_psnr_db") is not None
                else None
            ),
            "back_views_psnr_diff_db": (
                round(float(hg["back_views_psnr_db"]) - float(bg["back_views_psnr_db"]), 3)
                if hg.get("back_views_psnr_db") is not None and bg.get("back_views_psnr_db") is not None
                else None
            ),
        }
        for bp, hp in zip(baseline_metrics.get("phase_summaries", []), hybrid_metrics.get("phase_summaries", [])):
            per_phase_comparison.append(
                {
                    "phase_name": bp["phase_name"],
                    "res": bp["res"],
                    "baseline_updates": bp["phase_updates"],
                    "baseline_stop_reason": bp["stop_reason"],
                    "baseline_best_psnr": bp["best_monitor_psnr"],
                    "hybrid_updates": hp["phase_updates"],
                    "hybrid_stop_reason": hp["stop_reason"],
                    "hybrid_best_psnr": hp["best_monitor_psnr"],
                    "step_savings": bp["phase_updates"] - hp["phase_updates"],
                }
            )

    def _compact(m: dict[str, Any] | None) -> dict[str, Any] | None:
        if m is None:
            return None
        return {k: v for k, v in m.items() if not k.startswith("_") and k != "history"}

    return {
        "experiment": "Eastern Swordsman Stage 2 v3 A/B: v3 Baseline vs v3 Bregman + ABPG-g + V5",
        "dataset": dataset,
        "group_order": list(group_order),
        "group_labels": dict(group_labels),
        "smoke_test": bool(smoke_test),
        "beat_old_36_views": beat_old_36_views,
        "baseline_vs_old36": _beat_check(baseline_metrics),
        "hybrid_vs_old36": _beat_check(hybrid_metrics),
        "v3_vs_baseline": v3_vs_baseline,
        "speedups_and_savings": v3_vs_baseline,
        "geometry_stats": {
            "baseline": (baseline_metrics or {}).get("geometry_stats"),
            "v3_hybrid": (hybrid_metrics or {}).get("geometry_stats"),
        },
        "per_phase_stop_reasons": per_phase_comparison,
        "baseline": _compact(baseline_metrics),
        "v3_hybrid": _compact(hybrid_metrics),
        "references": refs,
        "benchmarks": dict(BENCHMARKS),
    }


# ---------------------------------------------------------------------------
# Publication Plots (`convergence_curves_v3.png`) & GT Poster (`ab_v3_gt_compare_poster.png`)
# ---------------------------------------------------------------------------
def _extract_group_psnrs(metrics: dict[str, Any] | None, group_order: tuple[str, ...]) -> list[float]:
    if not metrics:
        return [0.0] * (len(group_order) + 1)
    pg = metrics.get("per_group") or metrics.get("per_tier") or {}
    if not pg and isinstance(metrics.get("eval_1024"), dict):
        pg = _get_eval_groups_dict(metrics["eval_1024"])
    vals: list[float] = []
    for g in group_order:
        v = pg.get(g, {})
        vals.append(float(v.get("mean_psnr_db", 0.0)) if isinstance(v, dict) else 0.0)
    ov = metrics.get("overall") if isinstance(metrics.get("overall"), dict) else metrics
    vals.append(float(ov.get("mean_psnr_db", 0.0)))
    return vals


def save_convergence_plots_v3(
    baseline_metrics: dict[str, Any] | None,
    hybrid_metrics: dict[str, Any] | None,
    refs: dict[str, Any],
    group_order: tuple[str, ...],
    group_labels: dict[str, str],
    out_png: Path,
) -> Path:
    """Save 2x2 200 DPI Matplotlib plot: PSNR vs time, EMA loss/eps, Damping lam & ABPG G_sh/Restarts, per-group PSNR."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(15.8, 10.6), dpi=200, facecolor="#FFFFFF")
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    ax_psnr, ax_ema = axes[0, 0], axes[0, 1]
    ax_ctrl, ax_groups = axes[1, 0], axes[1, 1]

    c_base = "#0891B2"   # Cyan
    c_hyb = "#059669"    # Emerald
    c_gold = "#D97706"   # Gold
    c_v2 = "#7C3AED"     # Violet
    c_red = "#DC2626"    # Red
    c_org = "#EA580C"    # Orange

    for ax in (ax_psnr, ax_ema, ax_ctrl, ax_groups):
        ax.set_facecolor("#F8FAFC")
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.55, color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    h_base = (baseline_metrics or {}).get("history") or []
    h_hyb = (hybrid_metrics or {}).get("history") or []

    # 1. Top-Left: PSNR vs Wall Time (s) with Old 36 & v2 Hybrid lines
    if h_base:
        ax_psnr.plot(
            [r["wall_s"] for r in h_base],
            [r["monitor_psnr"] for r in h_base],
            color=c_base,
            lw=2.0,
            ls="--",
            label="v3 Baseline",
        )
    if h_hyb:
        ax_psnr.plot(
            [r["wall_s"] for r in h_hyb],
            [r["monitor_psnr"] for r in h_hyb],
            color=c_hyb,
            lw=2.4,
            label="v3 Bregman + ABPG-g + V5",
        )
    old_p = float(refs["old_hardcoded_36"]["mean_psnr_db"])
    old_t = float(refs["old_hardcoded_36"]["wall_seconds"])
    v2_p = float(refs["v2_hybrid"]["mean_psnr_db"])
    ax_psnr.axhline(old_p, color=c_gold, lw=1.8, ls="--", label=f"Old 36 ({old_p:.2f} dB / {old_t:.1f}s)")
    ax_psnr.axhline(v2_p, color=c_v2, lw=1.4, ls=":", label=f"v2 Hybrid ({v2_p:.2f} dB)")
    for hist, col in ((h_base, c_base), (h_hyb, c_hyb)):
        for r in hist:
            if r.get("epsilon_converged"):
                ax_psnr.scatter(
                    [r["wall_s"]],
                    [r["monitor_psnr"]],
                    marker="*",
                    s=130,
                    color=col,
                    edgecolors="#0F172A",
                    zorder=6,
                )
    ax_psnr.set_title("Monitor PSNR (dB) vs Wall Time (s)", fontsize=12, fontweight="bold", color="#0F172A")
    ax_psnr.set_xlabel("Wall Time (s)")
    ax_psnr.set_ylabel("PSNR (dB)")
    ax_psnr.legend(loc="lower right", fontsize=8.3, framealpha=0.92)

    # 2. Top-Right: EMA Loss & rel_delta_ema vs eps
    ax_ema_r = ax_ema.twinx()
    ax_ema_r.spines["top"].set_visible(False)
    for hist, col, ls, lbl in (
        (h_base, c_base, "--", "v3 Baseline EMA Loss"),
        (h_hyb, c_hyb, "-", "v3 Hybrid EMA Loss"),
    ):
        if hist:
            ax_ema.plot(
                [r["wall_s"] for r in hist],
                [r.get("ema_loss", r["monitor_loss"]) for r in hist],
                color=col,
                lw=2.0,
                ls=ls,
                label=lbl,
            )
    src_del = h_hyb if h_hyb else h_base
    pts_d = [
        (r["wall_s"], r["rel_delta_ema"], r["eps"])
        for r in src_del
        if r.get("rel_delta_ema") is not None and r["rel_delta_ema"] > 0
    ]
    if pts_d:
        ax_ema_r.plot([p[0] for p in pts_d], [p[1] for p in pts_d], color="#F59E0B", lw=1.5, ls="-.", label="rel_delta_ema")
        ax_ema_r.step([p[0] for p in pts_d], [p[2] for p in pts_d], where="post", color=c_red, lw=1.4, ls="--", label="eps threshold")
        ax_ema_r.set_yscale("log")
        ax_ema_r.set_ylabel("rel_delta_ema / eps (log)", color="#991B1B")
    ax_ema.set_title("EMA Loss & Convergence Threshold (Δ_EMA <= ε)", fontsize=12, fontweight="bold", color="#0F172A")
    ax_ema.set_xlabel("Wall Time (s)")
    ax_ema.set_ylabel("EMA Loss")
    lines1, labels1 = ax_ema.get_legend_handles_labels()
    lines2, labels2 = ax_ema_r.get_legend_handles_labels()
    ax_ema.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.0, framealpha=0.92)

    # 3. Bottom-Left: Damping lam & ABPG G_sh / Restarts over steps
    ax_ctrl_r = ax_ctrl.twinx()
    ax_ctrl_r.spines["top"].set_visible(False)
    if h_base:
        ax_ctrl.step(
            [r["global_step"] for r in h_base],
            [float(r.get("lam", 2.45)) for r in h_base],
            where="post",
            color=c_base,
            lw=2.0,
            ls="--",
            label="Baseline λ",
        )
    if h_hyb:
        steps_h = [r["global_step"] for r in h_hyb]
        lams_h = [float(r.get("lam", 2.45)) for r in h_hyb]
        gsh_h = [float(r.get("G_sh", 1.0)) for r in h_hyb]
        sh_rst = [int(r.get("abpg_sh_restarts", 0)) for r in h_hyb]
        gm_rst = [int(r.get("geom_rs_restarts", 0)) for r in h_hyb]

        ax_ctrl.step(steps_h, lams_h, where="post", color=c_hyb, lw=2.3, label="v3 Hybrid λ")
        ax_ctrl_r.plot(steps_h, gsh_h, color=c_org, lw=2.0, marker="o", ms=3.5, label="ABPG G_sh")

        sh_pts_x, sh_pts_y = [], []
        gm_pts_x, gm_pts_y = [], []
        for idx in range(1, len(h_hyb)):
            if sh_rst[idx] > sh_rst[idx - 1]:
                sh_pts_x.append(steps_h[idx])
                sh_pts_y.append(gsh_h[idx])
            if gm_rst[idx] > gm_rst[idx - 1]:
                gm_pts_x.append(steps_h[idx])
                gm_pts_y.append(lams_h[idx])
        if sh_pts_x:
            ax_ctrl_r.scatter(
                sh_pts_x, sh_pts_y, marker="^", s=70, color=c_red, zorder=6,
                label=f"SH Restarts ({sh_rst[-1]})",
            )
        if gm_pts_x:
            ax_ctrl.scatter(
                gm_pts_x, gm_pts_y, marker="v", s=70, color=c_v2, zorder=6,
                label=f"Geom Restarts ({gm_rst[-1]})",
            )
    ax_ctrl.set_title("Damping λ, ABPG G_sh & Adaptive Restarts", fontsize=12, fontweight="bold", color="#0F172A")
    ax_ctrl.set_xlabel("Update Step")
    ax_ctrl.set_ylabel("Damping λ", color=c_hyb)
    ax_ctrl_r.set_ylabel("ABPG G_sh", color=c_org)
    c1_l, c1_t = ax_ctrl.get_legend_handles_labels()
    c2_l, c2_t = ax_ctrl_r.get_legend_handles_labels()
    if c1_l or c2_l:
        ax_ctrl.legend(c1_l + c2_l, c1_t + c2_t, loc="upper right", fontsize=8.0, framealpha=0.92)

    # 4. Bottom-Right: Per-Group @1024px PSNR bars (dynamic group_order labels)
    x_labels = [group_labels.get(g, g).replace(" (", "\n(") for g in group_order] + ["Overall\n@1024px"]
    x_idx = np.arange(len(x_labels), dtype=np.float64)
    base_vals = _extract_group_psnrs(baseline_metrics, group_order)
    hyb_vals = _extract_group_psnrs(hybrid_metrics, group_order)

    series: list[tuple[str, list[float], str]] = []
    old_pg = refs["old_hardcoded_36"].get("per_group") or {}
    if all(g in old_pg for g in group_order):
        series.append(("Old 36", _extract_group_psnrs(refs["old_hardcoded_36"], group_order), c_gold))
    if baseline_metrics is not None:
        series.append(("v3 Baseline", base_vals, c_base))
    if hybrid_metrics is not None:
        series.append(("v3 Bregman + ABPG-g + V5", hyb_vals, c_hyb))

    n_s = max(1, len(series))
    bw = 0.78 / n_s
    all_vals: list[float] = [old_p]
    for si, (lbl, vals, col) in enumerate(series):
        off = (si - (n_s - 1) / 2.0) * bw
        bars = ax_groups.bar(x_idx + off, vals, width=bw, color=col, edgecolor="#1E293B", linewidth=0.6, label=lbl)
        all_vals.extend(v for v in vals if v > 0)
        for bar, val in zip(bars, vals):
            if val > 0:
                ax_groups.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.14,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold",
                )
    if not all(g in old_pg for g in group_order):
        ax_groups.axhline(old_p, color=c_gold, lw=1.6, ls="--", label=f"Old 36 Overall ({old_p:.2f} dB)")
    if all_vals:
        ax_groups.set_ylim(max(0.0, math.floor(min(all_vals) - 2.0)), math.ceil(max(all_vals) + 2.5))
    ax_groups.set_xticks(x_idx)
    ax_groups.set_xticklabels(x_labels, fontsize=8.0)
    ax_groups.set_title("Per-Group @1024px PSNR: v3 Baseline vs v3 Hybrid", fontsize=11.5, fontweight="bold", color="#0F172A")
    ax_groups.set_ylabel("PSNR (dB)")
    ax_groups.legend(loc="upper center", ncol=2, fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        "Eastern Swordsman Stage 2 v3 (Bregman + ABPG-g + V5) — Convergence & @1024px Comparison",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.982,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    canvas.draw()
    fig.savefig(out_png, dpi=200)
    return out_png


def _select_poster_groups(group_order: tuple[str, ...], max_rows: int = 4) -> tuple[str, ...]:
    """Select 4 representative groups from `group_order` so poster stays compact and balanced."""
    if len(group_order) <= max_rows:
        return tuple(group_order)
    preferred = ("full_mid", "close_face", "close_plum", "close_table")
    picked = [g for g in preferred if g in group_order]
    for g in group_order:
        if len(picked) >= max_rows:
            break
        if g not in picked:
            picked.append(g)
    order_pos = {g: i for i, g in enumerate(group_order)}
    picked.sort(key=lambda g: order_pos.get(g, 999))
    return tuple(picked[:max_rows])


def save_ab_v3_gt_compare_poster(
    baseline_metrics: dict[str, Any] | None,
    hybrid_metrics: dict[str, Any] | None,
    refs: dict[str, Any],
    group_order: tuple[str, ...],
    group_labels: dict[str, str],
    out_poster: Path,
) -> Path:
    """Save 4-row poster: GT | v3 Baseline | v3 Hybrid | 2.5x Zoom Crops (GT / Base / Hyb)."""
    ref_branch = hybrid_metrics if hybrid_metrics is not None else baseline_metrics
    if ref_branch is None:
        raise ValueError("At least one branch is required to build ab_v3_gt_compare_poster.png")

    ref_pv = ref_branch["_poster_views"]
    base_pv = baseline_metrics["_poster_views"] if baseline_metrics is not None else None
    hyb_pv = hybrid_metrics["_poster_views"] if hybrid_metrics is not None else None
    rep_map = ref_pv.get("rep_by_group") or ref_pv.get("rep_by_tier") or {}
    poster_groups = _select_poster_groups(group_order, max_rows=4)

    rows: list[dict[str, Any]] = []
    for grp in poster_groups:
        rep = rep_map.get(grp)
        if rep is None:
            continue
        vname = rep["name"]
        gt_rgb = rep["gt_rgb"]
        base_rgb = (
            base_pv["all_views_u8"][vname][1]
            if (base_pv and vname in base_pv.get("all_views_u8", {}))
            else np.zeros_like(gt_rgb)
        )
        base_row = base_pv["per_view_by_name"].get(vname) if base_pv else None
        hyb_rgb = (
            hyb_pv["all_views_u8"][vname][1]
            if (hyb_pv and vname in hyb_pv.get("all_views_u8", {}))
            else np.zeros_like(gt_rgb)
        )
        hyb_row = hyb_pv["per_view_by_name"].get(vname) if hyb_pv else None

        rx0, ry0, rx1, ry1 = _compute_face_hairpin_roi(gt_rgb, bg_level_u8=31)
        z_gt = cv2.resize(gt_rgb[ry0:ry1, rx0:rx1], (340, 340), interpolation=cv2.INTER_LINEAR)
        z_ba = cv2.resize(base_rgb[ry0:ry1, rx0:rx1], (340, 340), interpolation=cv2.INTER_LINEAR)
        z_hy = cv2.resize(hyb_rgb[ry0:ry1, rx0:rx1], (340, 340), interpolation=cv2.INTER_LINEAR)
        div = np.full((340, 4, 3), 18, dtype=np.uint8)
        zoom_strip = np.concatenate([z_gt, div, z_ba, div, z_hy], axis=1)

        rows.append(
            {
                "group_label": group_labels.get(grp, grp),
                "name": vname,
                "gt_rgb": gt_rgb,
                "base_rgb": base_rgb,
                "base_row": base_row,
                "hyb_rgb": hyb_rgb,
                "hyb_row": hyb_row,
                "zoom_strip": zoom_strip,
            }
        )

    fig = Figure(figsize=(19.2, 4.15 * max(1, len(rows))), dpi=170, facecolor="#0b0f17")
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(max(1, len(rows)), 4, gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.65]})
    if len(rows) == 1:
        axes = np.expand_dims(axes, axis=0)

    for idx, rd in enumerate(rows):
        ax0, ax1, ax2, ax3 = axes[idx]
        ax0.imshow(rd["gt_rgb"])
        ax0.set_title(f"GT [{rd['group_label']}]\n{rd['name']}", color="#e2e8f0", fontsize=8.8, fontweight="bold")

        ax1.imshow(rd["base_rgb"])
        if rd["base_row"] is not None:
            br = rd["base_row"]
            ax1.set_title(
                f"v3 Baseline\nPSNR {br.get('psnr_db', 0):.2f} dB | IoU {br.get('alpha_iou', 0):.4f}",
                color="#22d3ee",
                fontsize=9.0,
                fontweight="bold",
            )
        else:
            ax1.set_title("v3 Baseline (N/A)", color="#94a3b8", fontsize=9.0)

        ax2.imshow(rd["hyb_rgb"])
        if rd["hyb_row"] is not None:
            hr = rd["hyb_row"]
            ax2.set_title(
                f"v3 Bregman + ABPG-g + V5\nPSNR {hr.get('psnr_db', 0):.2f} dB | IoU {hr.get('alpha_iou', 0):.4f}",
                color="#34d399",
                fontsize=9.0,
                fontweight="bold",
            )
        else:
            ax2.set_title("v3 Bregman + ABPG-g + V5 (N/A)", color="#94a3b8", fontsize=9.0)

        ax3.imshow(rd["zoom_strip"])
        ax3.set_title("2.5x Zoom Crops: GT  |  v3 Baseline  |  v3 Hybrid", color="#fbbf24", fontsize=9.0, fontweight="bold")

        for ax in (ax0, ax1, ax2, ax3):
            ax.axis("off")

    subtitle_parts = [
        f"Old 36 Ref: {refs['old_hardcoded_36']['wall_seconds']:.1f}s | PSNR {refs['old_hardcoded_36']['mean_psnr_db']:.3f} dB"
    ]
    if baseline_metrics is not None:
        bo = baseline_metrics["overall"]
        subtitle_parts.append(
            f"v3 Baseline: {baseline_metrics['wall_seconds']:.1f}s | {baseline_metrics['final_active_splats']:,} splats | PSNR {bo['mean_psnr_db']:.3f} dB"
        )
    if hybrid_metrics is not None:
        ho = hybrid_metrics["overall"]
        subtitle_parts.append(
            f"v3 Hybrid: {hybrid_metrics['wall_seconds']:.1f}s | {hybrid_metrics['final_active_splats']:,} splats | PSNR {ho['mean_psnr_db']:.3f} dB"
        )

    fig.suptitle(
        "Eastern Swordsman Stage 2 v3 (@1024px) — GT vs v3 Baseline vs v3 Bregman + ABPG-g + V5",
        color="#fff6d6",
        fontsize=13.5,
        fontweight="bold",
        y=0.988,
    )
    fig.text(0.5, 0.952, "   ||   ".join(subtitle_parts), color="#cbd5e1", fontsize=9.4, ha="center", va="top")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.925))
    out_poster.parent.mkdir(parents=True, exist_ok=True)
    canvas.draw()
    fig.savefig(out_poster, facecolor="#0b0f17", dpi=170)
    return out_poster


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 2 v3 (Bregman + ABPG-g + V5) Live Dashboard, Probe & Fair A/B Runner."
    )
    ap.add_argument("--dataset", choices=["multiscale36", "uniform36"], default="multiscale36", help="Target 36-view dataset.")
    ap.add_argument("--probe-only", action="store_true", help="Run 6-step diagnostic probe comparing pruned seed vs 1 cycle of v3_hybrid.")
    ap.add_argument("--branch", choices=["both", "baseline", "v3_hybrid"], default="both", help="Which branch(es) to run.")
    ap.add_argument("--port", type=int, default=8767, help="HTTP server port (default: 8767).")
    ap.add_argument("--host", type=str, default="127.0.0.1", help="HTTP bind host (default: 127.0.0.1).")
    ap.add_argument("--serve-only", action="store_true", help="Serve only the local HTTP live dashboard (torch-free).")
    ap.add_argument("--live", action=argparse.BooleanOptionalAction, default=True, help="Enable live web state & HTTP server (default: True).")
    ap.add_argument("--smoke-test", action="store_true", help="Run fast ~10s smoke test + full 36-view @1024px eval & plots.")
    ap.add_argument("--eval-only", action="store_true", help="Skip training and re-evaluate exported PLYs + regenerate summary/plots.")
    ap.add_argument("--force-rebuild", action="store_true", help="Rebuild Stage 2a seed / scene cache.")
    ap.add_argument("--seed-steps", type=int, default=3000, help="Stage 2a warm-start Brush steps (default: 3000).")
    ap.add_argument("--growth-stop-iter", type=int, default=2000, help="Stage 2a growth stop iteration (default: 2000).")
    ap.add_argument("--max-splats", type=int, default=275000, help="Stage 2a/2b active splat cap (default: 275000).")
    ap.add_argument("--lr-scale-end", type=float, default=2.2e-3, help="Stage 2a Brush --lr-scale-end (default: 2.2e-3).")
    ap.add_argument("--min-psnr-db", type=float, default=None, help="Optional override for Stage 2b stopper min_psnr_db (default: m0_psnr + 0.30).")
    ap.add_argument("--lam-min", type=float, default=1.85, help="ABPG non-monotone damping floor lam_min (default: 1.85).")
    ap.add_argument("--eps", type=float, default=1.6e-2, help="EMA relative stopping threshold eps (default: 1.6e-2).")
    ap.add_argument("--max-updates", type=int, default=48, help="Max updates per branch in Stage 2b (default: 48).")
    return ap.parse_args()


def _resolve_stage2a_seed(
    ensure_fn: Any,
    scene: dict[str, Any],
    args: argparse.Namespace,
    writer: LiveWebStateWriter | None,
) -> tuple[Path, float]:
    """Call `ensure_stage2a_v3_seed` cleanly and normalize return `(Path, float)`."""
    res = _call_with_supported_kwargs(
        ensure_fn,
        scene=scene,
        dataset=args.dataset,
        work_dir=WORK_DIR,
        out_dir=WORK_DIR,
        writer=writer,
        force_rebuild=args.force_rebuild,
        smoke_test=args.smoke_test,
        seed_steps=args.seed_steps,
        growth_stop_iter=args.growth_stop_iter,
        max_splats=args.max_splats,
        lr_scale_end=args.lr_scale_end,
    )
    if isinstance(res, tuple):
        return Path(res[0]), float(res[1])
    if isinstance(res, dict):
        ply_v = res.get("seed_ply") or res.get("ply_path") or res.get("path")
        t_v = res.get("stage2a_wall_s") or res.get("wall_s") or 0.0
        assert ply_v is not None, f"Missing seed PLY path in dict returned by ensure_stage2a_v3_seed: {res}"
        return Path(ply_v), float(t_v)
    return Path(res), 0.0


def main() -> int:
    args = parse_args()
    if args.serve_only:
        return serve_live_http(work_dir=WORK_DIR, host=args.host, port=args.port)

    t_all0 = time.perf_counter()
    deps = _load_training_deps()
    torch_mod = deps["torch"]

    writer: LiveWebStateWriter | None = LiveWebStateWriter(LIVE_DIR, WORK_DIR) if args.live else None
    http_server = start_embedded_live_server(WORK_DIR, args.host, args.port) if args.live else None

    shared_state: dict[str, Any] = {
        "baseline_history": [],
        "hybrid_history": [],
        "phase_stop_rows": [],
    }
    if writer is not None:
        writer.publish(
            {
                "dataset": args.dataset,
                "run_state": "initializing",
                "active_branch": "idle",
                "active_branch_label": "Đang nạp cảnh & Stage 2a Seed",
                "phase_name": "Init",
                "global_step": 0,
                "phase_step": 0,
                "max_phase_updates": 0,
                "wall_s": 0.0,
                "step_per_s": 0.0,
                "n_splats": 0,
                "vram_mb": 0.0,
                "max_kkt": 0.0,
                "acc_groups": 0,
                "rej_groups": 0,
                "monitor_psnr": None,
                "monitor_loss": None,
                "ema_loss": None,
                "rel_delta_ema": None,
                "eps": float(args.eps),
                "consec_eps": 0,
                "patience": 1,
                "lam": 2.45,
                "G_sh": 1.0,
                "theta_sh": 0.0,
                "abpg_sh_restarts": 0,
                "geom_rs_restarts": 0,
                "stop_info": f"Đang nạp dữ liệu Stage 1 ({args.dataset})...",
                "baseline_history": [],
                "hybrid_history": [],
                "phase_stop_rows": [],
                "final_summary": None,
            }
        )

    refs = _load_external_references()
    baseline_metrics: dict[str, Any] | None = None
    hybrid_metrics: dict[str, Any] | None = None

    try:
        print(f"[Init] Loading lightweight COLMAP scene metadata (`{args.dataset}`)...", flush=True)
        scene = _call_with_supported_kwargs(
            deps["load_v3_scene"],
            dataset=args.dataset,
            force_rebuild=args.force_rebuild if args.eval_only else False,
        )
        if "dataset" not in scene:
            scene["dataset"] = args.dataset
        if "group_order" not in scene:
            scene["group_order"] = tuple(_call_dataset_meta_fn(deps["get_group_order"], scene["dataset"]))
        if "group_labels" not in scene:
            scene["group_labels"] = dict(_call_dataset_meta_fn(deps["get_group_labels"], scene["dataset"]))

        seed_ply_path: Path | None = None
        stage2a_wall_s = 0.0
        if not args.eval_only:
            seed_ply_path, stage2a_wall_s = _resolve_stage2a_seed(deps["ensure_stage2a_v3_seed"], scene, args, writer)

        if args.probe_only:
            assert seed_ply_path is not None
            run_probe_mode(
                args=args,
                deps=deps,
                scene=scene,
                seed_ply_path=seed_ply_path,
                stage2a_wall_s=stage2a_wall_s,
                writer=writer,
                shared_state=shared_state,
            )
            return 0

        print(f"[Init] Packing GPU VRAM 1024px views for `{scene['dataset']}`...", flush=True)
        group_order = tuple(scene["group_order"])
        group_labels = dict(scene["group_labels"])
        gpu_views = _call_with_supported_kwargs(
            deps["build_gpu_vram_views_v3"],
            scene,
            device=torch_mod.device("cuda"),
            include_1024=True,
            include_1536=False,
        )
        eng = deps["FastGpuQP2BregmanSh2Engine"]()
        phases = build_v3_phases(
            smoke_test=args.smoke_test,
            max_updates=args.max_updates,
            eps=args.eps,
            lam_min=args.lam_min,
            min_psnr_db=args.min_psnr_db,
        )

        if args.eval_only:
            eval_dev = torch_mod.device("cuda")
            for bid, out_sub, ply_nm, m_nm, blbl in (
                ("baseline", "out_v3_baseline", "eastern_v3_baseline.ply", "metrics_baseline.json", "v3 Baseline"),
                ("v3_hybrid", "out_v3_hybrid", "eastern_v3_hybrid.ply", "metrics_v3_hybrid.json", "v3 Bregman + ABPG-g + V5"),
            ):
                if args.branch not in ("both", bid):
                    continue
                ply_p = WORK_DIR / out_sub / ply_nm
                m_p = WORK_DIR / out_sub / m_nm
                if ply_p.is_file():
                    ev_dict = _call_with_supported_kwargs(
                        deps["evaluate_ply_36views_1024"],
                        ply_p,
                        scene["sparse_txt_dir"],
                        scene["images_dir"],
                        eval_res=1024,
                        bg=0.12,
                        dataset=scene["dataset"],
                    )
                    geom_raw = _call_with_supported_kwargs(
                        deps["compute_ply_geometry_stats"],
                        ply_p,
                        cam_extent=scene["cam_extent"],
                        scene_center=scene["scene_center"],
                    )
                    geometry_stats = _build_geometry_summary(ev_dict, geom_raw, scene=scene)
                    p_tmp, sh_tmp = _load_ply_to_norm_tensors(ply_p, scene, torch_mod, eval_dev)
                    pv = _render_poster_views_from_params(
                        eng=eng,
                        torch_mod=torch_mod,
                        params=p_tmp,
                        sh_rest=sh_tmp,
                        scene=scene,
                        group_order=group_order,
                        group_labels=group_labels,
                        eval_res_dict=ev_dict,
                    )
                    del p_tmp, sh_tmp
                    gc.collect()
                    torch_mod.cuda.empty_cache()

                    prev = json.loads(m_p.read_text(encoding="utf-8")) if m_p.is_file() else {}
                    per_group_eval = _get_eval_groups_dict(ev_dict)
                    prev.update(
                        {
                            "dataset": scene["dataset"],
                            "branch_id": bid,
                            "branch_label": blbl,
                            "ply_path": str(ply_p),
                            "ply_mb": round(ply_p.stat().st_size / 1e6, 2),
                            "geometry_stats": geometry_stats,
                            "eval_1024": ev_dict,
                            "overall": ev_dict["overall"],
                            "per_group": per_group_eval,
                            "per_tier": per_group_eval,
                        }
                    )
                    m_p.write_text(
                        json.dumps(_sanitize_json(prev), indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    prev["_poster_views"] = pv
                    if bid == "baseline":
                        baseline_metrics = prev
                    else:
                        hybrid_metrics = prev
        else:
            if args.branch in ("both", "baseline"):
                baseline_metrics = run_branch(
                    branch_id="baseline",
                    scene=scene,
                    gpu_views=gpu_views,
                    eng=eng,
                    deps=deps,
                    phases=phases,
                    writer=writer,
                    shared_state=shared_state,
                    smoke_test=args.smoke_test,
                    seed_ply_path=seed_ply_path,
                    stage2a_wall_s=stage2a_wall_s,
                )
                gc.collect()
                torch_mod.cuda.empty_cache()

            if args.branch in ("both", "v3_hybrid"):
                hybrid_metrics = run_branch(
                    branch_id="v3_hybrid",
                    scene=scene,
                    gpu_views=gpu_views,
                    eng=eng,
                    deps=deps,
                    phases=phases,
                    writer=writer,
                    shared_state=shared_state,
                    smoke_test=args.smoke_test,
                    seed_ply_path=seed_ply_path,
                    stage2a_wall_s=stage2a_wall_s,
                )
                gc.collect()
                torch_mod.cuda.empty_cache()

        summary = build_ab_v3_comparison_summary(
            baseline_metrics=baseline_metrics,
            hybrid_metrics=hybrid_metrics,
            refs=refs,
            dataset=scene["dataset"],
            group_order=group_order,
            group_labels=group_labels,
            smoke_test=args.smoke_test,
        )
        summary["total_script_s"] = round(time.perf_counter() - t_all0, 2)

        summary_path = WORK_DIR / "ab_v3_comparison_summary.json"
        summary_path.write_text(
            json.dumps(_sanitize_json(summary), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        curves_path = save_convergence_plots_v3(
            baseline_metrics=baseline_metrics,
            hybrid_metrics=hybrid_metrics,
            refs=refs,
            group_order=group_order,
            group_labels=group_labels,
            out_png=WORK_DIR / "convergence_curves_v3.png",
        )
        poster_path = save_ab_v3_gt_compare_poster(
            baseline_metrics=baseline_metrics,
            hybrid_metrics=hybrid_metrics,
            refs=refs,
            group_order=group_order,
            group_labels=group_labels,
            out_poster=WORK_DIR / "ab_v3_gt_compare_poster.png",
        )

        if writer is not None:
            final_ref = hybrid_metrics if hybrid_metrics is not None else baseline_metrics
            ov_f = (final_ref or {}).get("overall", {})
            acc_end = (final_ref or {}).get("accel_end") or {}
            writer.publish(
                {
                    "dataset": scene["dataset"],
                    "run_state": "completed",
                    "active_branch": (final_ref or {}).get("branch_id", "completed"),
                    "active_branch_label": (final_ref or {}).get("branch_label", "Hoàn tất"),
                    "phase_name": "Completed",
                    "global_step": int((final_ref or {}).get("total_attempted_updates", 0)),
                    "phase_step": int(((final_ref or {}).get("phase_summaries") or [{}])[-1].get("phase_updates", 0)),
                    "max_phase_updates": int(((final_ref or {}).get("phase_summaries") or [{}])[-1].get("max_updates", 0)),
                    "wall_s": float((final_ref or {}).get("wall_seconds", 0.0)),
                    "step_per_s": round(
                        float((final_ref or {}).get("total_attempted_updates", 0))
                        / max(float((final_ref or {}).get("wall_seconds", 1.0)), 1e-6),
                        2,
                    ),
                    "n_splats": int((final_ref or {}).get("final_active_splats", 0)),
                    "vram_mb": float((final_ref or {}).get("peak_vram_mb", 0.0)),
                    "max_kkt": float((final_ref or {}).get("max_kkt_residual", 0.0)),
                    "acc_groups": int((final_ref or {}).get("accepted_groups", 0)),
                    "rej_groups": int((final_ref or {}).get("rejected_groups", 0)),
                    "monitor_psnr": ov_f.get("mean_psnr_db"),
                    "monitor_loss": None,
                    "ema_loss": None,
                    "rel_delta_ema": None,
                    "eps": 0.0,
                    "consec_eps": 0,
                    "patience": 1,
                    "lam": acc_end.get("lam", 2.45),
                    "G_sh": acc_end.get("G_sh", 1.0),
                    "theta_sh": acc_end.get("theta_sh", 0.0),
                    "abpg_sh_restarts": acc_end.get("abpg_sh_restarts", 0),
                    "geom_rs_restarts": acc_end.get("geom_rs_restarts", 0),
                    "stop_info": f"HOÀN TẤT ({(final_ref or {}).get('stop_reason', 'done')})",
                    "baseline_history": shared_state["baseline_history"],
                    "hybrid_history": shared_state["hybrid_history"],
                    "phase_stop_rows": shared_state["phase_stop_rows"],
                    "final_summary": summary,
                },
                blocking=True,
            )

        print("=" * 78, flush=True)
        print(
            f"[STAGE 2 v3 A/B COMPLETE] dataset={scene['dataset']} | total_script_s={summary['total_script_s']:.2f}s | "
            f"beat_old_36_views={summary['beat_old_36_views']}",
            flush=True,
        )
        print(f"  Summary JSON : {summary_path}", flush=True)
        print(f"  Curves PNG   : {curves_path}", flush=True)
        print(f"  Poster PNG   : {poster_path}", flush=True)
        if args.live:
            print(f"  Live Web UI  : http://{args.host}:{args.port}/", flush=True)
        print("=" * 78, flush=True)
    finally:
        if writer is not None:
            writer.close(wait=True)
        if http_server is not None:
            http_server.shutdown()
            http_server.server_close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
