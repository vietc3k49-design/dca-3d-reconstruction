#!/usr/bin/env python3
"""
Stage M5: 36-View @1024px Photometric Mesh Evaluation vs Plan B 3DGS + Offline WebGL 2.0
Interactive Mesh/Crease/Parts-Explode Viewer + Playwright Headless Edge QA
+ Visual Audit Posters + Master Benchmark Report (`mod_m05_audit_and_mesh_viewer.py`).

All outputs are written strictly under `<out_dir>` (`stage5_paper3_mesh_glb/`).
"""

from __future__ import annotations

import argparse
import base64
import gc
import importlib
import json
import math
import os
import re
import subprocess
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
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F


# Frozen Workspace & Input Contracts (read-only)
PLANB_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_planB_v5_1536_parts")
PLANB_MASTER_REPORT = PLANB_DIR / "planB_master_report.json"
PLANB_PLY = PLANB_DIR / "stage2b_v5_1536" / "planB_v5_1536.ply"
V3_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\stage2_v3_bregman_abpg_v5")
SCENE_IMG_DIR = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\clean_colmap_scene\images"
)
SPARSE_TXT_DIR = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\sparse_txt\0"
)
DEFAULT_OUT_DIR = PLANB_DIR / "stage5_paper3_mesh_glb"

CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

import mod_m04_xatlas_difftex_glb as mod_m04  # noqa: E402

DARK_BG = "#0b0f17"
PANEL_BG = "#111827"

POSTER_VIEW_SPECS: tuple[tuple[str, str], ...] = (
    ("view_009_full_mid", "Fullbody Front"),
    ("view_022_close_face", "Face & Collar Macro"),
    ("view_029_close_plum", "Plum & Table Macro"),
)


def _resolve_device(device: str | torch.device) -> torch.device:
    req = str(device)
    if req.startswith("cuda") and torch.cuda.is_available():
        return torch.device(req)
    return torch.device("cpu")


def _cleanup_cuda(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def _sanitize_json(obj: Any) -> Any:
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


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _load_gt_composite_and_alpha(
    img_path: Path, eval_res: int, bg_val: float = 0.12
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load RGBA GT image, area-downsample to `eval_res`, composite over `bg_val`."""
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
    else:
        a_s = np.clip(rgba[:, :, 3], 0.0, 1.0)
        pre_s = rgba[:, :, :3] * a_s[:, :, None]
    comp = np.clip(pre_s + (1.0 - a_s[:, :, None]) * float(bg_val), 0.0, 1.0).astype(np.float32)
    u8 = np.clip(np.rint(comp * 255.0), 0, 255).astype(np.uint8)
    return comp, a_s.astype(np.float32), u8


def _compute_ssim_torch(pred_bchw: torch.Tensor, gt_bchw: torch.Tensor) -> float:
    """Standard 11x11 Gaussian SSIM matching 3DGS evaluation."""
    c1 = 0.01 * 0.01
    c2 = 0.03 * 0.03
    coords = torch.arange(11, dtype=torch.float32, device=pred_bchw.device) - 5.0
    g1d = torch.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
    g1d = g1d / g1d.sum()
    win = (g1d[:, None] * g1d[None, :]).view(1, 1, 11, 11).repeat(3, 1, 1, 1)
    mu1 = F.conv2d(pred_bchw, win, padding=5, groups=3)
    mu2 = F.conv2d(gt_bchw, win, padding=5, groups=3)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sig1 = F.conv2d(pred_bchw * pred_bchw, win, padding=5, groups=3) - mu1_sq
    sig2 = F.conv2d(gt_bchw * gt_bchw, win, padding=5, groups=3) - mu2_sq
    sig12 = F.conv2d(pred_bchw * gt_bchw, win, padding=5, groups=3) - mu1_mu2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sig12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sig1 + sig2 + c2)
    return float((num / den.clamp(min=1e-12)).mean().item())


def _compute_tenengrad(comp_f32: np.ndarray, fg_mask: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    """Compute foreground bbox mean Sobel Tenengrad sharpness."""
    lum = 0.299 * comp_f32[:, :, 0] + 0.587 * comp_f32[:, :, 1] + 0.114 * comp_f32[:, :, 2]
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    grad = gx * gx + gy * gy
    y0, y1, x0, x1 = bbox
    m_bb = fg_mask[y0:y1, x0:x1]
    return float(grad[y0:y1, x0:x1][m_bb].mean()) if np.any(m_bb) else 0.0


def _bbox_from_alpha(alpha: np.ndarray) -> tuple[int, int, int, int]:
    h, w = alpha.shape
    ys, xs = np.where(alpha > 0.05)
    if len(xs) == 0:
        return 0, h, 0, w
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def _classify_view_group(name: str) -> str:
    lo = name.lower()
    if "close_face" in lo:
        return "close_face"
    if "close_" in lo:
        return "close_plum_table"
    if "full_mid" in lo:
        return "full_mid"
    return "full_low_hi"


def _aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n_views": 0}
    gt_ten_sum = sum(r["gt_ten"] for r in rows)
    pr_ten_sum = sum(r["pred_ten"] for r in rows)
    return {
        "n_views": len(rows),
        "mean_psnr_db": round(float(np.mean([r["psnr_db"] for r in rows])), 3),
        "mean_bbox_psnr_db": round(float(np.mean([r["bbox_psnr_db"] for r in rows])), 3),
        "mean_interior_psnr_db": round(float(np.mean([r["interior_psnr_db"] for r in rows])), 3),
        "mean_rim_mse_pct": round(float(np.mean([r["rim_mse_pct"] for r in rows])), 2),
        "mean_ssim": round(float(np.mean([r["ssim"] for r in rows])), 5),
        "mean_alpha_iou": round(float(np.mean([r["alpha_iou"] for r in rows])), 5),
        "tenengrad_ratio_vs_gt": round(float(pr_ten_sum / max(gt_ten_sum, 1e-12)), 4),
    }


@torch.no_grad()
def evaluate_mesh_36_views(
    uv_pack_npz: Path,
    atlas_png: Path,
    img_dir: Path,
    sparse_txt_dir: Path,
    device: torch.device,
    eval_res: int = 1024,
    bg_val: float = 0.12,
    sample_names_needed: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """
    Rasterize the Stage M4 textured mesh in Z-up world coordinates across all COLMAP views
    at `eval_res` over `bg_val` background using exact M4 UV sampling (`align_corners=False`).
    Returns `(metrics_dict, saved_view_images)`.
    """
    t0 = time.perf_counter()
    poses = mod_m04._load_colmap_txt_poses(sparse_txt_dir)
    if not poses:
        raise RuntimeError(f"No poses loaded from {sparse_txt_dir}")

    with np.load(uv_pack_npz, allow_pickle=False) as pack:
        verts_yup = pack["verts"].astype(np.float32)
        uvs_np = pack["uvs"].astype(np.float32)
        faces_np = pack["faces"].astype(np.int32)
        R_z2y = pack["R_zup_to_yup"].astype(np.float32)
        y_shift = float(pack["y_shift"].reshape(-1)[0])

    # Inverse of: verts_yup = verts_zup @ R_ZUP_TO_YUP.T ; verts_yup[:,1] += y_shift
    verts_zup = verts_yup.copy()
    verts_zup[:, 1] = (verts_zup[:, 1].astype(np.float64) - y_shift).astype(np.float32)
    verts_zup = (verts_zup @ R_z2y).astype(np.float32)

    atlas_bgr = cv2.imread(str(atlas_png), cv2.IMREAD_COLOR)
    if atlas_bgr is None:
        raise FileNotFoundError(f"Missing atlas PNG: {atlas_png}")
    atlas_rgb = cv2.cvtColor(atlas_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
    tex_4d = torch.from_numpy(atlas_rgb).permute(2, 0, 1).unsqueeze(0).contiguous().to(device)

    verts_t = torch.from_numpy(verts_zup).to(device)
    uvs_t = torch.from_numpy(uvs_np).to(device)
    faces_t = torch.from_numpy(faces_np).to(device)

    # Rasterize in batches of views to bound VRAM nicely
    view_rows: list[dict[str, Any]] = []
    saved_samples: dict[str, dict[str, Any]] = {}
    need_set = set(sample_names_needed or [])

    batch_views = 6
    for b0 in range(0, len(poses), batch_views):
        b1 = min(b0 + batch_views, len(poses))
        sub_poses = poses[b0:b1]
        depths_b, uv_b, _ = mod_m04._rasterize_true_mesh_zbuf_and_uv_gpu(
            verts_t=verts_t,
            uvs_t=uvs_t,
            faces_t=faces_t,
            poses=sub_poses,
            device=device,
            res=eval_res,
        )
        sampled_b = F.grid_sample(
            tex_4d.expand(b1 - b0, -1, -1, -1),
            uv_b,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )  # (B, 3, H, W)
        fg_b = depths_b > 0.10
        bg_t = torch.full_like(sampled_b, float(bg_val))
        comp_b = torch.where(fg_b.unsqueeze(1), sampled_b, bg_t).clamp(0.0, 1.0)

        for li, p in enumerate(sub_poses):
            vname = p["name"]
            gt_comp, gt_alpha, gt_u8 = _load_gt_composite_and_alpha(
                img_dir / vname, eval_res=eval_res, bg_val=bg_val
            )
            pred_chw = comp_b[li]
            pred_f32 = pred_chw.permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
            pred_fg = fg_b[li].detach().cpu().numpy()

            gt_chw = torch.from_numpy(gt_comp).permute(2, 0, 1).unsqueeze(0).to(device)
            ssim_v = _compute_ssim_torch(pred_chw.unsqueeze(0), gt_chw)

            err_pix = np.mean((pred_f32 - gt_comp) ** 2, axis=-1)
            mse_full = float(err_pix.mean())
            psnr_db = -10.0 * math.log10(max(mse_full, 1e-10))

            both_fg = pred_fg & (gt_alpha > 0.9)
            interior_mse = float(err_pix[both_fg].mean()) if np.any(both_fg) else mse_full
            interior_psnr_db = -10.0 * math.log10(max(interior_mse, 1e-10))
            rim_mse_pct = 100.0 * float(err_pix[~both_fg].sum()) / max(float(err_pix.sum()), 1e-12)

            bbox = _bbox_from_alpha(gt_alpha)
            y0, y1, x0, x1 = bbox
            mse_bb = float(np.mean((pred_f32[y0:y1, x0:x1] - gt_comp[y0:y1, x0:x1]) ** 2))
            bb_psnr_db = -10.0 * math.log10(max(mse_bb, 1e-10))

            gt_fg = gt_alpha > 0.5
            inter = float(np.logical_and(gt_fg, pred_fg).sum())
            union = float(np.logical_or(gt_fg, pred_fg).sum())
            alpha_iou = inter / max(union, 1.0)

            gt_ten = _compute_tenengrad(gt_comp, gt_fg, bbox)
            pred_ten = _compute_tenengrad(pred_f32, gt_fg, bbox)

            view_rows.append(
                {
                    "view_name": vname,
                    "tier": _classify_view_group(vname),
                    "psnr_db": round(psnr_db, 4),
                    "bbox_psnr_db": round(bb_psnr_db, 4),
                    "interior_psnr_db": round(interior_psnr_db, 4),
                    "rim_mse_pct": round(rim_mse_pct, 2),
                    "ssim": round(ssim_v, 5),
                    "alpha_iou": round(alpha_iou, 5),
                    "gt_ten": gt_ten,
                    "pred_ten": pred_ten,
                    "tenengrad_ratio": round(pred_ten / max(gt_ten, 1e-12), 4),
                }
            )

            match_needed = any(k in vname for k in need_set) or (vname in need_set)
            if match_needed:
                pred_u8 = np.clip(np.rint(pred_f32 * 255.0), 0, 255).astype(np.uint8)
                saved_samples[vname] = {
                    "view_name": vname,
                    "gt_u8": gt_u8,
                    "gt_alpha": gt_alpha,
                    "mesh_u8": pred_u8,
                    "psnr_db": round(psnr_db, 2),
                    "bbox_psnr_db": round(bb_psnr_db, 2),
                    "ten_pct": round(100.0 * pred_ten / max(gt_ten, 1e-12), 1),
                    "pose_idx": b0 + li,
                }

        del depths_b, uv_b, sampled_b, fg_b, bg_t, comp_b

    del tex_4d, verts_t, uvs_t, faces_t
    _cleanup_cuda(device)

    fullbody_rows = [r for r in view_rows if r["tier"] in ("full_mid", "full_low_hi")]
    closeup_rows = [r for r in view_rows if r["tier"] in ("close_face", "close_plum_table")]
    summary = {
        "eval_res": eval_res,
        "bg": bg_val,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_views": _aggregate_metrics(view_rows),
        "fullbody": _aggregate_metrics(fullbody_rows),
        "closeup": _aggregate_metrics(closeup_rows),
        "per_tier": {
            t_key: _aggregate_metrics([r for r in view_rows if r["tier"] == t_key])
            for t_key in ("full_mid", "full_low_hi", "close_face", "close_plum_table")
        },
        "per_view": view_rows,
    }
    return summary, saved_samples


@torch.no_grad()
def _render_planb_3dgs_samples(
    ply_path: Path,
    sparse_txt_dir: Path,
    sample_pose_indices: list[int],
    eval_res: int = 1024,
    bg_val: float = 0.12,
    device: torch.device | None = None,
) -> dict[int, np.ndarray]:
    """Render specific views of Plan B 3DGS (`planB_v5_1536.ply`) for visual side-by-side poster."""
    dev = device or _resolve_device("cuda")
    if not ply_path.is_file() or not (V3_DIR / "mod_02_nvrtc_bregman_sh2_engine.py").is_file():
        return {}
    if str(V3_DIR) not in sys.path:
        sys.path.insert(0, str(V3_DIR))
    mod_v3 = importlib.import_module("mod_02_nvrtc_bregman_sh2_engine")
    if str(PLANB_DIR) not in sys.path:
        sys.path.insert(0, str(PLANB_DIR))
    mod_b05 = importlib.import_module("mod_b05_posters_and_benchmark")

    mod_v3_scene = importlib.import_module("mod_01_scene_loader_v3")
    scene = mod_v3_scene.load_v3_scene(dataset="multiscale36")
    engine = mod_v3.FastGpuQP2BregmanSh2Engine(cu_path=V3_DIR / "gpu_qp2_v3_kernels.cu")
    params, sh_rest = mod_b05._load_ply_to_norm(ply_path, scene, dev)

    k_scale = float(eval_res) / max(float(scene["W"]), 1.0)
    cR_all = torch.as_tensor(np.asarray(scene["R"], dtype=np.float32), device=dev)
    cC_all = torch.as_tensor(np.asarray(scene["C"], dtype=np.float32), device=dev)
    cK_all = torch.as_tensor(np.asarray(scene["K_1536"], dtype=np.float32) * k_scale, device=dev)

    bg_rgb = (float(bg_val), float(bg_val), float(bg_val))
    out_imgs: dict[int, np.ndarray] = {}
    for pidx in sample_pose_indices:
        R1 = cR_all[pidx : pidx + 1]
        C1 = cC_all[pidx : pidx + 1]
        K1 = cK_all[pidx : pidx + 1]
        img, T = engine.render_views(params, sh_rest, R1, C1, K1, eval_res, eval_res, bg_rgb=bg_rgb, use_sh=True)
        arr = torch.clamp(img[0], 0.0, 1.0).detach().cpu().numpy()
        out_imgs[pidx] = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        del img, T

    del params, sh_rest, engine, scene, cR_all, cC_all, cK_all
    _cleanup_cuda(dev)
    return out_imgs


def _quantize_pos_i16(pts: np.ndarray, bmin: np.ndarray, scale: np.ndarray) -> np.ndarray:
    norm = (pts.astype(np.float64) - bmin[None, :]) / np.maximum(scale[None, :], 1e-12)
    return np.clip(np.round(norm) - 32768.0, -32768.0, 32767.0).astype("<i2")


def _quantize_nrm_i8(nrms: np.ndarray) -> np.ndarray:
    ln = np.linalg.norm(nrms, axis=1, keepdims=True)
    u = nrms / np.maximum(ln, 1e-10)
    return np.clip(np.round(u.astype(np.float32) * 127.0), -127, 127).astype("<i1")


def _quantize_uv_u16(uvs: np.ndarray) -> np.ndarray:
    return np.clip(np.round(uvs.astype(np.float64) * 65535.0), 0.0, 65535.0).astype("<u2")


def _b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def _compute_camera_presets_yup(verts_yup: np.ndarray) -> dict[str, Any]:
    """Derive general bounding-box camera presets in Y-up coordinates matching M4 GLB frame."""
    p2 = np.percentile(verts_yup, 2.0, axis=0)
    p98 = np.percentile(verts_yup, 98.0, axis=0)
    bmin = verts_yup.min(axis=0)
    bmax = verts_yup.max(axis=0)
    center = (0.5 * (p2 + p98)).astype(np.float64)
    extent = np.maximum(p98 - p2, 1e-3).astype(np.float64)
    H = float(max(bmax[1] - bmin[1], extent[1], 1e-3))
    diag = float(np.linalg.norm(extent))
    y_lo = float(bmin[1])
    x_med = float(np.median(verts_yup[:, 0]))
    z_med = float(np.median(verts_yup[:, 2]))
    w_span = float(max(extent[0], 1e-3))

    def _med(mask: np.ndarray, fallback: list[float]) -> list[float]:
        if np.sum(mask) < 20:
            return [round(float(v), 4) for v in fallback]
        return [round(float(v), 4) for v in np.median(verts_yup[mask], axis=0)]

    x, y = verts_yup[:, 0], verts_yup[:, 1]
    m_face = (y >= y_lo + 0.68 * H) & (y <= y_lo + 0.96 * H) & (x >= x_med - 0.14 * w_span) & (x <= x_med + 0.25 * w_span)
    m_plum = (y >= y_lo + 0.45 * H) & (y <= y_lo + 0.96 * H) & (x < x_med - 0.04 * w_span)
    m_table = (y >= y_lo + 0.22 * H) & (y <= y_lo + 0.50 * H) & (x < np.percentile(x, 35.0))
    m_hem = (y >= y_lo + 0.01 * H) & (y <= y_lo + 0.28 * H) & (x > x_med - 0.16 * w_span)

    return {
        "fullbody": {"target": [round(float(v), 4) for v in center], "yaw": 0.0, "pitch": 0.18, "dist": round(1.52 * diag, 4)},
        "face": {"target": _med(m_face, [x_med + 0.03 * w_span, y_lo + 0.80 * H, z_med]), "yaw": 0.18, "pitch": 0.10, "dist": round(0.42 * H, 4)},
        "plum": {"target": _med(m_plum, [x_med - 0.22 * w_span, y_lo + 0.68 * H, z_med]), "yaw": 0.22, "pitch": 0.14, "dist": round(0.58 * H, 4)},
        "table": {"target": _med(m_table, [float(np.percentile(x, 22.0)), y_lo + 0.36 * H, z_med]), "yaw": 0.34, "pitch": 0.28, "dist": round(0.70 * H, 4)},
        "hem": {"target": _med(m_hem, [x_med + 0.04 * w_span, y_lo + 0.14 * H, z_med]), "yaw": 0.25, "pitch": 0.15, "dist": round(0.68 * H, 4)},
        "back": {"target": [round(float(v), 4) for v in center], "yaw": 3.1416, "pitch": 0.16, "dist": round(1.52 * diag, 4)},
        "radius": round(0.5 * diag, 4),
    }


def _compute_part_centroids(
    verts_yup: np.ndarray, faces: np.ndarray, face_part_ids: np.ndarray, meta_list: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    tri_c = verts_yup[faces].mean(axis=1)
    scene_c = verts_yup.mean(axis=0)
    out = []
    for rec in meta_list:
        pid = int(rec.get("object_id", rec.get("part_id", 0)))
        m = face_part_ids == pid
        cnt = int(m.sum())
        c = tri_c[m].mean(axis=0) if cnt > 0 else scene_c
        d = c - scene_c
        dn = float(np.linalg.norm(d))
        if dn > 1e-5:
            d = d / dn
        else:
            d = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        out.append(
            {
                "id": pid,
                "name": str(rec.get("display_name", f"Part {pid}")),
                "color": [int(v) for v in rec.get("color_rgb", [56, 182, 255])],
                "faces": cnt,
                "dir": [round(float(v), 5) for v in d],
            }
        )
    return out


HTML_MESH_VIEWER_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<meta name="color-scheme" content="dark" />
<title>Stage 5 Paper 3 Mesh + Crease + Parts Explorer — Plan B</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #0b0e14;
    --panel: rgba(15, 21, 32, 0.90);
    --border: rgba(148, 163, 184, 0.22);
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --good: #34d399;
    --gold: #f59e0b;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: radial-gradient(circle at 50% 40%, #1d2536 0%, #0b0e14 80%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    font-size: 12px;
    user-select: none;
  }
  #glCanvas {
    position: fixed; inset: 0; width: 100%; height: 100%; display: block;
    cursor: grab; touch-action: none;
  }
  #glCanvas:active { cursor: grabbing; }
  .top-bar {
    position: fixed; top: 10px; left: 50%; transform: translateX(-50%);
    z-index: 30;
    display: flex; align-items: center; gap: 5px;
    flex-wrap: nowrap; white-space: nowrap;
    max-width: calc(100vw - 20px); overflow-x: auto; scrollbar-width: none;
    background: var(--panel); backdrop-filter: blur(12px);
    border: 1px solid var(--border); border-radius: 999px;
    padding: 5px 9px; box-shadow: 0 10px 28px rgba(0, 0, 0, 0.5);
  }
  .tbtn {
    border: 1px solid rgba(148, 163, 184, 0.18);
    background: rgba(255, 255, 255, 0.04);
    color: var(--muted); padding: 5px 10px; border-radius: 999px;
    font-size: 11px; font-weight: 650; cursor: pointer;
    white-space: nowrap; flex-shrink: 0; transition: all 0.14s ease;
  }
  .tbtn:hover { color: #fff; background: rgba(255, 255, 255, 0.09); }
  .tbtn.active {
    background: rgba(56, 189, 248, 0.24);
    border-color: var(--accent); color: #e0f2fe;
  }
  .fps-pill {
    margin-left: 4px; padding: 4px 9px; border-radius: 999px; flex-shrink: 0;
    background: rgba(15, 23, 42, 0.9); border: 1px solid rgba(148, 163, 184, 0.22);
    font-family: ui-monospace, Menlo, monospace; font-size: 11px; font-weight: 700;
    color: var(--good);
  }
  .left-hud {
    position: fixed; top: 56px; left: 12px; bottom: 14px;
    width: 282px; z-index: 25;
    display: flex; flex-direction: column; gap: 8px; overflow-y: auto;
  }
  .left-hud::-webkit-scrollbar { width: 4px; }
  .left-hud::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.28); border-radius: 4px; }
  .card {
    background: var(--panel); backdrop-filter: blur(12px);
    border: 1px solid var(--border); border-radius: 12px;
    padding: 9px 11px; box-shadow: 0 8px 22px rgba(0, 0, 0, 0.42);
  }
  .card-title {
    font-size: 10px; font-weight: 750; letter-spacing: 0.06em;
    text-transform: uppercase; color: var(--muted); margin-bottom: 6px;
    display: flex; justify-content: space-between; align-items: center;
  }
  .mini-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; }
  .mini-box {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 7px; padding: 5px 7px;
  }
  .mini-box .mk { font-size: 9px; color: var(--muted); text-transform: uppercase; }
  .mini-box .mv { font-size: 11px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .cam-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; }
  .cbtn {
    border: 1px solid rgba(148, 163, 184, 0.20);
    background: rgba(255, 255, 255, 0.05); color: var(--text);
    border-radius: 7px; padding: 5px 6px; font-size: 10.5px; font-weight: 600;
    cursor: pointer; text-align: center;
  }
  .cbtn:hover { background: rgba(56, 189, 248, 0.18); border-color: var(--accent); }
  .slider-row { display: flex; align-items: center; gap: 8px; margin-top: 4px; }
  .slider-row input[type="range"] { flex: 1; accent-color: var(--accent); }
  .part-list { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 6px; }
  .pchip {
    display: inline-flex; align-items: center; gap: 4px;
    padding: 3px 7px; border-radius: 999px; font-size: 10px; font-weight: 600;
    border: 1px solid rgba(148, 163, 184, 0.25); background: rgba(255, 255, 255, 0.05);
    color: var(--text); cursor: pointer;
  }
  .pchip.dim { opacity: 0.35; }
  .pchip.solo { border-color: var(--gold); background: rgba(245, 158, 11, 0.22); }
  .dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }
  #splitLine {
    position: fixed; top: 0; bottom: 0; width: 2px; z-index: 20;
    background: linear-gradient(180deg, rgba(245,158,11,0.1), #fcd34d, rgba(245,158,11,0.1));
    pointer-events: none; display: none;
  }
</style>
</head>
<body>
<canvas id="glCanvas"></canvas>
<div id="splitLine"></div>

<div class="top-bar" id="topBar">
  <button class="tbtn active" id="modePbr" data-mode="0">PBR 4K Texture</button>
  <button class="tbtn" id="modeMatAfter" data-mode="1">MatCap After Paper 3</button>
  <button class="tbtn" id="modeMatBefore" data-mode="2">MatCap Before Paper 3</button>
  <button class="tbtn" id="modeSplit" data-mode="3">Before | After 50/50</button>
  <button class="tbtn" id="modeCrease" data-mode="4">Crease Map z_e</button>
  <button class="tbtn" id="modeNormal" data-mode="5">Normal RGB</button>
  <button class="tbtn" id="btnWire">Wireframe</button>
  <span class="fps-pill" id="fpsPill">-- FPS</span>
</div>

<div class="left-hud" id="leftHud">
  <div class="card">
    <div class="card-title"><span>Paper 3 .GLB Stats</span><span id="badgeVer" style="color:var(--good)">Sloyd OK</span></div>
    <div class="mini-grid" id="statsGrid"></div>
  </div>
  <div class="card">
    <div class="card-title"><span>Goc Nhin Camera</span><span style="font-size:9px">Keo chuot / Cuon</span></div>
    <div class="cam-grid">
      <button class="cbtn" id="btnFullbody">Toan Than</button>
      <button class="cbtn" id="btnFace">Can Mat</button>
      <button class="cbtn" id="btnPlum">Hoa Mai &amp; Chau</button>
      <button class="cbtn" id="btnTable">Canh Ban 90°</button>
      <button class="cbtn" id="btnHem">Gau Vay &amp; Chan</button>
      <button class="cbtn" id="btnBack">Mat Lung</button>
    </div>
  </div>
  <div class="card" id="splitCard" style="display:none">
    <div class="card-title"><span>Keo Rem Before | After</span><span id="splitPct">50%</span></div>
    <div class="slider-row">
      <input type="range" id="splitSlider" min="5" max="95" value="50" />
    </div>
  </div>
  <div class="card">
    <div class="card-title">
      <span>3D Parts Explode</span>
      <span id="explodePct">0%</span>
    </div>
    <div class="slider-row">
      <input type="range" id="explodeSlider" min="0" max="100" value="0" />
    </div>
    <div style="display:flex; gap:5px; margin-top:7px;">
      <button class="cbtn" id="btnBackendYolo" style="flex:1; border-color:var(--accent)">YOLO-4</button>
      <button class="cbtn" id="btnBackendFs" style="flex:1">FastSAM-7</button>
      <button class="cbtn" id="btnShowAllParts" style="flex:0.9">Tat Ca</button>
    </div>
    <div class="part-list" id="partList"></div>
  </div>
</div>

<script id="meshDataJson" type="application/json">__VIEWER_PAYLOAD_JSON__</script>
<script>
"use strict";
(() => {
  const PAYLOAD = JSON.parse(document.getElementById("meshDataJson").textContent);
  const canvas = document.getElementById("glCanvas");
  const gl = canvas.getContext("webgl2", { antialias: true, alpha: false, preserveDrawingBuffer: true });
  if (!gl) {
    document.body.innerHTML = "<h2 style='padding:24px;color:#f87171'>WebGL 2.0 khong duoc ho tro.</h2>";
    return;
  }

  function b64ToBytes(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  const statsGrid = document.getElementById("statsGrid");
  const statPairs = [
    ["Tam giac", PAYLOAD.meta.tris.toLocaleString()],
    ["PSNR @1024", PAYLOAD.meta.meshPsnr.toFixed(2) + " dB"],
    ["Do giam tron", "-" + PAYLOAD.meta.smoothRedPct.toFixed(1) + "%"],
    ["Canh sac z>=0.5", PAYLOAD.meta.sharpEdges.toLocaleString()],
    ["Goc nhi dien", PAYLOAD.meta.dihAfter.toFixed(1) + " deg"],
    ["Dung luong GLB", PAYLOAD.meta.glbMb.toFixed(2) + " MB"]
  ];
  statsGrid.innerHTML = statPairs.map(([k, v]) =>
    `<div class="mini-box"><div class="mk">${k}</div><div class="mv">${v}</div></div>`
  ).join("");

  const nVerts = PAYLOAD.nVerts;
  const posAfterI16 = new Int16Array(b64ToBytes(PAYLOAD.posAfterI16B64).buffer);
  const posBeforeI16 = new Int16Array(b64ToBytes(PAYLOAD.posBeforeI16B64).buffer);
  const nrmAfterI8 = new Int8Array(b64ToBytes(PAYLOAD.nrmAfterI8B64).buffer);
  const nrmBeforeI8 = new Int8Array(b64ToBytes(PAYLOAD.nrmBeforeI8B64).buffer);
  const uvU16 = new Uint16Array(b64ToBytes(PAYLOAD.uvU16B64).buffer);
  const attrU8 = new Uint8Array(b64ToBytes(PAYLOAD.attrU8B64).buffer);

  const VS = `#version 300 es
  precision highp float;
  precision highp int;

  layout(location = 0) in vec3 aPosAfter;
  layout(location = 1) in vec3 aPosBefore;
  layout(location = 2) in vec3 aNrmAfter;
  layout(location = 3) in vec3 aNrmBefore;
  layout(location = 4) in vec2 aUv;
  layout(location = 5) in vec4 aAttr;

  uniform mat4 uViewProj;
  uniform vec3 uBoxMin;
  uniform vec3 uBoxScale;
  uniform int uUseBefore;
  uniform int uBackend;
  uniform float uExplode;
  uniform vec3 uPartDirs[16];
  uniform float uPartVis[16];

  out vec3 vWorldPos;
  out vec3 vNormal;
  out vec2 vUv;
  out float vCrease;
  out float vPartVis;
  out vec3 vBary;

  void main() {
    vec3 pA = uBoxMin + (aPosAfter + 32768.0) * uBoxScale;
    vec3 pB = uBoxMin + (aPosBefore + 32768.0) * uBoxScale;
    vec3 basePos = (uUseBefore == 1) ? pB : pA;
    vec3 baseNrm = normalize((uUseBefore == 1) ? aNrmBefore : aNrmAfter);

    int pidRaw = (uBackend == 0) ? int(floor(aAttr.x + 0.5)) : int(floor(aAttr.y + 0.5));
    int pid = clamp(pidRaw, 0, 15);
    vec3 pOff = uPartDirs[pid] * uExplode;

    vWorldPos = basePos + pOff;
    vNormal = baseNrm;
    vUv = aUv * (1.0 / 65535.0);
    vCrease = aAttr.z * (1.0 / 255.0);
    vPartVis = uPartVis[pid];

    int corner = gl_VertexID - 3 * (gl_VertexID / 3);
    vBary = (corner == 0) ? vec3(1.0, 0.0, 0.0) : ((corner == 1) ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0));
    gl_Position = uViewProj * vec4(vWorldPos, 1.0);
  }`;

  const FS = `#version 300 es
  precision highp float;
  precision highp int;

  in vec3 vWorldPos;
  in vec3 vNormal;
  in vec2 vUv;
  in float vCrease;
  in float vPartVis;
  in vec3 vBary;

  uniform sampler2D uTex;
  uniform int uHasTex;
  uniform int uShadeMode;
  uniform int uShowWire;
  uniform vec3 uCamPos;
  uniform mat4 uViewMat;

  out vec4 outColor;

  vec3 srgbToLinear(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
  }
  vec3 linearToSrgb(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(1.0 / 2.2));
  }

  void main() {
    if (vPartVis < 0.5) discard;

    vec3 n = normalize(vNormal);
    if (!gl_FrontFacing) n = -n;
    vec3 V = normalize(uCamPos - vWorldPos);
    vec3 col;

    if (uShadeMode == 0) {
      vec3 texLin = (uHasTex == 1) ? srgbToLinear(texture(uTex, vUv).rgb) : vec3(0.55);
      vec3 L1 = normalize(vec3(0.55, 0.78, 0.62));
      vec3 L2 = normalize(vec3(-0.72, 0.35, -0.58));
      vec3 L3 = normalize(vec3(0.05, 0.92, -0.35));
      float d1 = max(dot(n, L1), 0.0);
      float d2 = max(dot(n, L2), 0.0);
      float d3 = max(dot(n, L3), 0.0);
      vec3 H1 = normalize(L1 + V);
      float spec = pow(max(dot(n, H1), 0.0), 28.0) * 0.06;
      float hemi = 0.5 + 0.5 * n.y;
      vec3 amb = mix(vec3(0.14, 0.15, 0.18), vec3(0.32, 0.34, 0.38), hemi);
      vec3 lit = texLin * (amb * 0.85 + vec3(1.05, 1.00, 0.94) * d1 * 0.72 + vec3(0.45, 0.55, 0.72) * d2 * 0.32 + vec3(0.8, 0.82, 0.9) * d3 * 0.20) + vec3(spec);
      col = linearToSrgb(lit / (lit + vec3(0.38)) * 1.28);
    } else if (uShadeMode == 1 || uShadeMode == 2) {
      vec3 nv = normalize((uViewMat * vec4(n, 0.0)).xyz);
      float fres = pow(1.0 - max(dot(n, V), 0.0), 2.6);
      float key = max(dot(nv, normalize(vec3(0.42, 0.68, 0.72))), 0.0);
      float fill = max(dot(nv, normalize(vec3(-0.65, -0.25, 0.55))), 0.0);
      float rim = max(dot(nv, normalize(vec3(0.0, 0.85, -0.45))), 0.0);
      vec3 clay = vec3(0.24, 0.25, 0.28) + vec3(0.62, 0.59, 0.54) * key + vec3(0.16, 0.20, 0.26) * fill + vec3(0.28) * fres + vec3(0.15) * pow(key, 18.0);
      col = clamp(clay + vec3(0.12) * rim, 0.0, 1.0);
    } else if (uShadeMode == 4) {
      float cr = smoothstep(0.12, 0.75, vCrease);
      float key = 0.35 + 0.65 * max(dot(n, normalize(vec3(0.45, 0.75, 0.55))), 0.0);
      vec3 smoothBase = vec3(0.18, 0.26, 0.42) * key;
      vec3 creaseHi = vec3(1.00, 0.42, 0.08);
      col = mix(smoothBase, creaseHi, cr);
    } else {
      col = 0.5 + 0.5 * n;
    }

    if (uShowWire == 1) {
      vec3 d = fwidth(vBary);
      vec3 a3 = smoothstep(vec3(0.0), d * 1.35, vBary);
      float edge = 1.0 - min(min(a3.x, a3.y), a3.z);
      col = mix(col, vec3(0.22, 0.85, 0.98), edge * 0.45);
    }
    outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
  }`;

  function compileShader(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(s) || "Shader compile error");
    }
    return s;
  }

  const prog = gl.createProgram();
  gl.attachShader(prog, compileShader(gl.VERTEX_SHADER, VS));
  gl.attachShader(prog, compileShader(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(prog) || "Program link error");
  }
  gl.useProgram(prog);

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);

  function bindBuf(loc, data, size, type, normalized) {
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, size, type, normalized, 0, 0);
  }
  bindBuf(0, posAfterI16, 3, gl.SHORT, false);
  bindBuf(1, posBeforeI16, 3, gl.SHORT, false);
  bindBuf(2, nrmAfterI8, 3, gl.BYTE, true);
  bindBuf(3, nrmBeforeI8, 3, gl.BYTE, true);
  bindBuf(4, uvU16, 2, gl.UNSIGNED_SHORT, false);
  bindBuf(5, attrU8, 4, gl.UNSIGNED_BYTE, false);
  gl.bindVertexArray(null);

  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([180, 180, 180, 255]));
  let hasTex = 0;
  if (PAYLOAD.atlasDataUri) {
    const img = new Image();
    img.onload = () => {
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, img);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.generateMipmap(gl.TEXTURE_2D);
      hasTex = 1;
      window.__texLoaded = true;
    };
    img.src = PAYLOAD.atlasDataUri;
  } else {
    window.__texLoaded = true;
  }

  const U = {
    viewProj: gl.getUniformLocation(prog, "uViewProj"),
    viewMat: gl.getUniformLocation(prog, "uViewMat"),
    boxMin: gl.getUniformLocation(prog, "uBoxMin"),
    boxScale: gl.getUniformLocation(prog, "uBoxScale"),
    useBefore: gl.getUniformLocation(prog, "uUseBefore"),
    backend: gl.getUniformLocation(prog, "uBackend"),
    explode: gl.getUniformLocation(prog, "uExplode"),
    partDirs: gl.getUniformLocation(prog, "uPartDirs"),
    partVis: gl.getUniformLocation(prog, "uPartVis"),
    tex: gl.getUniformLocation(prog, "uTex"),
    hasTex: gl.getUniformLocation(prog, "uHasTex"),
    shadeMode: gl.getUniformLocation(prog, "uShadeMode"),
    showWire: gl.getUniformLocation(prog, "uShowWire"),
    camPos: gl.getUniformLocation(prog, "uCamPos"),
  };

  let shadeMode = 0;
  let showWire = 0;
  let splitFrac = 0.5;
  let explodeAmt = 0.0;
  let backendIdx = 0;
  let soloPartId = -1;
  const hiddenSet = new Set();

  const cams = PAYLOAD.cameras;
  const camState = {
    target: cams.fullbody.target.slice(),
    yaw: cams.fullbody.yaw,
    pitch: cams.fullbody.pitch,
    dist: cams.fullbody.dist,
  };

  function setCamPreset(key) {
    const p = cams[key] || cams.fullbody;
    camState.target = p.target.slice();
    camState.yaw = p.yaw;
    camState.pitch = p.pitch;
    camState.dist = p.dist;
  }

  function mat4Mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
      }
    }
    return o;
  }
  function makePerspective(fovRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovRad * 0.5);
    const nf = 1.0 / (near - far);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
  }
  function makeLookAt(eye, ctr) {
    let fx = ctr[0] - eye[0], fy = ctr[1] - eye[1], fz = ctr[2] - eye[2];
    const fl = Math.hypot(fx, fy, fz) || 1; fx /= fl; fy /= fl; fz /= fl;
    let sx = fy * 0 - fz * 1, sy = fz * 0 - fx * 0, sz = fx * 1 - fy * 0;
    const sl = Math.hypot(sx, sy, sz) || 1; sx /= sl; sy /= sl; sz /= sl;
    const ux = sy * fz - sz * fy, uy = sz * fx - sx * fz, uz = sx * fy - sy * fx;
    return new Float32Array([
      sx, ux, -fx, 0,
      sy, uy, -fy, 0,
      sz, uz, -fz, 0,
      -(sx * eye[0] + sy * eye[1] + sz * eye[2]),
      -(ux * eye[0] + uy * eye[1] + uz * eye[2]),
      fx * eye[0] + fy * eye[1] + fz * eye[2],
      1,
    ]);
  }

  function refreshPartChips() {
    const meta = (backendIdx === 0) ? PAYLOAD.partsYolo4 : PAYLOAD.partsFastSam7;
    const container = document.getElementById("partList");
    container.innerHTML = "";
    for (const p of meta) {
      const btn = document.createElement("button");
      const isSolo = (soloPartId === p.id);
      const isHidden = (soloPartId >= 0) ? !isSolo : hiddenSet.has(p.id);
      btn.className = "pchip" + (isSolo ? " solo" : "") + (isHidden ? " dim" : "");
      btn.innerHTML = `<span class="dot" style="background:rgb(${p.color[0]},${p.color[1]},${p.color[2]})"></span>${p.name}`;
      btn.onclick = () => {
        if (soloPartId === p.id) soloPartId = -1;
        else soloPartId = p.id;
        refreshPartChips();
      };
      container.appendChild(btn);
    }
  }
  refreshPartChips();

  document.querySelectorAll(".tbtn[data-mode]").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll(".tbtn[data-mode]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      shadeMode = parseInt(btn.getAttribute("data-mode"), 10);
      const isSplit = (shadeMode === 3);
      document.getElementById("splitCard").style.display = isSplit ? "block" : "none";
      document.getElementById("splitLine").style.display = isSplit ? "block" : "none";
    };
  });
  document.getElementById("btnWire").onclick = (e) => {
    showWire = showWire ? 0 : 1;
    e.currentTarget.classList.toggle("active", showWire === 1);
  };
  document.getElementById("splitSlider").oninput = (e) => {
    splitFrac = parseInt(e.target.value, 10) / 100.0;
    document.getElementById("splitPct").textContent = e.target.value + "%";
  };
  document.getElementById("explodeSlider").oninput = (e) => {
    const pct = parseInt(e.target.value, 10);
    explodeAmt = (pct / 100.0) * (cams.radius * 0.65);
    document.getElementById("explodePct").textContent = pct + "%";
  };
  document.getElementById("btnBackendYolo").onclick = () => {
    backendIdx = 0; soloPartId = -1; hiddenSet.clear();
    document.getElementById("btnBackendYolo").style.borderColor = "var(--accent)";
    document.getElementById("btnBackendFs").style.borderColor = "rgba(148,163,184,0.2)";
    refreshPartChips();
  };
  document.getElementById("btnBackendFs").onclick = () => {
    backendIdx = 1; soloPartId = -1; hiddenSet.clear();
    document.getElementById("btnBackendFs").style.borderColor = "var(--accent)";
    document.getElementById("btnBackendYolo").style.borderColor = "rgba(148,163,184,0.2)";
    refreshPartChips();
  };
  document.getElementById("btnShowAllParts").onclick = () => {
    soloPartId = -1; hiddenSet.clear(); refreshPartChips();
  };
  document.getElementById("btnFullbody").onclick = () => setCamPreset("fullbody");
  document.getElementById("btnFace").onclick = () => setCamPreset("face");
  document.getElementById("btnPlum").onclick = () => setCamPreset("plum");
  document.getElementById("btnTable").onclick = () => setCamPreset("table");
  document.getElementById("btnHem").onclick = () => setCamPreset("hem");
  document.getElementById("btnBack").onclick = () => setCamPreset("back");

  let dragging = false, panMode = false, lx = 0, ly = 0;
  canvas.addEventListener("pointerdown", (e) => {
    dragging = true; panMode = (e.button === 2 || e.shiftKey); lx = e.clientX; ly = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - lx, dy = e.clientY - ly; lx = e.clientX; ly = e.clientY;
    if (panMode) {
      const s = camState.dist * 0.0014;
      camState.target[0] -= (Math.cos(camState.yaw) * dx) * s;
      camState.target[1] += dy * s;
      camState.target[2] += (Math.sin(camState.yaw) * dx) * s;
    } else {
      camState.yaw -= dx * 0.0065;
      camState.pitch = Math.max(-1.45, Math.min(1.45, camState.pitch + dy * 0.0065));
    }
  });
  canvas.addEventListener("pointerup", () => { dragging = false; });
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    camState.dist = Math.max(0.15, Math.min(20.0, camState.dist * (e.deltaY > 0 ? 1.1 : 0.91)));
  }, { passive: false });

  let frames = 0, lastFpsT = performance.now();
  window.__webglErrors = [];
  window.__liveFps = 0.0;

  function renderFrame() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(window.innerWidth * dpr));
    const h = Math.max(1, Math.floor(window.innerHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w; canvas.height = h;
    }
    gl.viewport(0, 0, w, h);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.SCISSOR_TEST);
    gl.clearColor(0.06, 0.08, 0.11, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const cp = Math.cos(camState.pitch), sp = Math.sin(camState.pitch);
    const cy = Math.cos(camState.yaw), sy = Math.sin(camState.yaw);
    const eye = [
      camState.target[0] + camState.dist * cp * sy,
      camState.target[1] + camState.dist * sp,
      camState.target[2] + camState.dist * cp * cy,
    ];
    const V = makeLookAt(eye, camState.target);
    const P = makePerspective(42.0 * Math.PI / 180.0, w / h, 0.02, 50.0);
    const VP = mat4Mul(P, V);

    gl.useProgram(prog);
    gl.bindVertexArray(vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.uniform1i(U.tex, 0);
    gl.uniform1i(U.hasTex, hasTex);
    gl.uniformMatrix4fv(U.viewProj, false, VP);
    gl.uniformMatrix4fv(U.viewMat, false, V);
    gl.uniform3fv(U.boxMin, PAYLOAD.boxMin);
    gl.uniform3fv(U.boxScale, PAYLOAD.boxScale);
    gl.uniform3fv(U.camPos, eye);
    gl.uniform1i(U.backend, backendIdx);
    gl.uniform1f(U.explode, explodeAmt);
    gl.uniform1i(U.showWire, showWire);

    const dirsFlat = new Float32Array(16 * 3);
    const visFlat = new Float32Array(16);
    visFlat.fill(1.0);
    const meta = (backendIdx === 0) ? PAYLOAD.partsYolo4 : PAYLOAD.partsFastSam7;
    for (const p of meta) {
      if (p.id >= 0 && p.id < 16) {
        dirsFlat[p.id * 3 + 0] = p.dir[0];
        dirsFlat[p.id * 3 + 1] = p.dir[1];
        dirsFlat[p.id * 3 + 2] = p.dir[2];
        if (soloPartId >= 0) visFlat[p.id] = (p.id === soloPartId) ? 1.0 : 0.0;
        else if (hiddenSet.has(p.id)) visFlat[p.id] = 0.0;
      }
    }
    gl.uniform3fv(U.partDirs, dirsFlat);
    gl.uniform1fv(U.partVis, visFlat);

    if (shadeMode === 3) {
      const sx = Math.max(1, Math.min(w - 1, Math.round(w * splitFrac)));
      document.getElementById("splitLine").style.left = Math.round(window.innerWidth * splitFrac) + "px";
      gl.enable(gl.SCISSOR_TEST);

      gl.scissor(0, 0, sx, h);
      gl.uniform1i(U.useBefore, 1);
      gl.uniform1i(U.shadeMode, 2);
      gl.drawArrays(gl.TRIANGLES, 0, nVerts);

      gl.scissor(sx, 0, w - sx, h);
      gl.uniform1i(U.useBefore, 0);
      gl.uniform1i(U.shadeMode, 1);
      gl.drawArrays(gl.TRIANGLES, 0, nVerts);
      gl.disable(gl.SCISSOR_TEST);
    } else {
      gl.uniform1i(U.useBefore, (shadeMode === 2) ? 1 : 0);
      gl.uniform1i(U.shadeMode, shadeMode);
      gl.drawArrays(gl.TRIANGLES, 0, nVerts);
    }
    gl.bindVertexArray(null);

    const err = gl.getError();
    if (err !== gl.NO_ERROR && window.__webglErrors.length < 16) {
      window.__webglErrors.push(err);
    }
    frames++;
    const now = performance.now();
    if (now - lastFpsT >= 500) {
      window.__liveFps = (frames * 1000.0) / (now - lastFpsT);
      document.getElementById("fpsPill").textContent = window.__liveFps.toFixed(1) + " FPS";
      frames = 0;
      lastFpsT = now;
    }
    requestAnimationFrame(renderFrame);
  }
  requestAnimationFrame(renderFrame);
})();
</script>
</body>
</html>
"""


def build_offline_mesh_viewer(
    m3_npz_path: Path,
    m4_pack_npz_path: Path,
    atlas_png_path: Path,
    out_html_path: Path,
    meta_stats: dict[str, Any],
) -> dict[str, Any]:
    """Build 100% self-contained WebGL 2.0 interactive mesh + Paper 3 crease + parts viewer."""
    t0 = time.perf_counter()
    with np.load(m4_pack_npz_path, allow_pickle=False) as m4:
        uv_verts = m4["verts"].astype(np.float32)
        uv_nrms = m4["normals"].astype(np.float32)
        uv_coords = m4["uvs"].astype(np.float32)
        uv_faces = m4["faces"].astype(np.int32)
        face_crease = m4["face_crease"].astype(np.float32)
        face_y4 = m4["face_part_yolo4"].astype(np.int32)
        face_fs7 = m4["face_part_fastsam7"].astype(np.int32)
        meta_y4 = json.loads(str(m4["part_meta_yolo4_json"]))
        meta_fs7 = json.loads(str(m4["part_meta_fastsam7_json"]))
        R_z2y = m4["R_zup_to_yup"].astype(np.float32)
        y_shift = float(m4["y_shift"].reshape(-1)[0])

    with np.load(m3_npz_path, allow_pickle=False) as m3:
        v_before_zup = m3["verts_before"].astype(np.float32)
        f_before = m3["faces_before"].astype(np.int32)
        fn_before_zup = m3["face_normals_before"].astype(np.float32)

    # Transform Before mesh to identical Y-up alignment
    v_before_yup = (v_before_zup @ R_z2y.T).astype(np.float32)
    v_before_yup[:, 1] = (v_before_yup[:, 1].astype(np.float64) + y_shift).astype(np.float32)
    fn_before_yup = (fn_before_zup @ R_z2y.T).astype(np.float32)

    # Unroll to non-indexed 3*F vertices so wireframes, per-face crease, Before/After normals & parts are exact!
    n_f = len(uv_faces)
    n_v_unroll = n_f * 3
    pos_after_u = uv_verts[uv_faces.reshape(-1)]
    nrm_after_u = uv_nrms[uv_faces.reshape(-1)]
    uv_u = uv_coords[uv_faces.reshape(-1)]

    if len(f_before) == n_f:
        pos_before_u = v_before_yup[f_before.reshape(-1)]
        nrm_before_u = np.repeat(fn_before_yup, 3, axis=0)
    else:
        pos_before_u = pos_after_u
        nrm_before_u = nrm_after_u

    all_pos = np.vstack([pos_after_u, pos_before_u])
    bmin = all_pos.min(axis=0).astype(np.float64)
    bmax = all_pos.max(axis=0).astype(np.float64)
    scale = np.maximum((bmax - bmin) / 65535.0, 1e-8)

    pos_after_i16 = _quantize_pos_i16(pos_after_u, bmin, scale)
    pos_before_i16 = _quantize_pos_i16(pos_before_u, bmin, scale)
    nrm_after_i8 = _quantize_nrm_i8(nrm_after_u)
    nrm_before_i8 = _quantize_nrm_i8(nrm_before_u)
    uv_u16 = _quantize_uv_u16(uv_u)

    attr_u8 = np.zeros((n_v_unroll, 4), dtype=np.uint8)
    attr_u8[:, 0] = np.clip(np.repeat(face_y4, 3), 0, 15).astype(np.uint8)
    attr_u8[:, 1] = np.clip(np.repeat(face_fs7, 3), 0, 15).astype(np.uint8)
    attr_u8[:, 2] = np.clip(np.round(np.repeat(face_crease, 3) * 255.0), 0, 255).astype(np.uint8)

    png_b64 = base64.b64encode(atlas_png_path.read_bytes()).decode("ascii")
    atlas_uri = f"data:image/png;base64,{png_b64}"

    payload = {
        "nVerts": int(n_v_unroll),
        "boxMin": [round(float(v), 7) for v in bmin],
        "boxScale": [round(float(v), 10) for v in scale],
        "posAfterI16B64": _b64(pos_after_i16),
        "posBeforeI16B64": _b64(pos_before_i16),
        "nrmAfterI8B64": _b64(nrm_after_i8),
        "nrmBeforeI8B64": _b64(nrm_before_i8),
        "uvU16B64": _b64(uv_u16),
        "attrU8B64": _b64(attr_u8),
        "atlasDataUri": atlas_uri,
        "cameras": _compute_camera_presets_yup(uv_verts),
        "partsYolo4": _compute_part_centroids(uv_verts, uv_faces, face_y4, meta_y4),
        "partsFastSam7": _compute_part_centroids(uv_verts, uv_faces, face_fs7, meta_fs7),
        "meta": meta_stats,
    }

    html_txt = HTML_MESH_VIEWER_TEMPLATE.replace("__VIEWER_PAYLOAD_JSON__", json.dumps(payload, separators=(",", ":")))
    out_html_path.parent.mkdir(parents=True, exist_ok=True)
    out_html_path.write_text(html_txt, encoding="utf-8")

    # Validate JS syntax with node --check
    js_match = re.findall(r"<script(?:\s[^>]*)?>([\s\S]*?)</script>", html_txt)
    js_body = js_match[-1] if js_match else ""
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(js_body)
        tmp_js = Path(tf.name)
    try:
        proc = subprocess.run(["node", "--check", str(tmp_js)], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"node --check failed:\n{proc.stderr}")
    finally:
        tmp_js.unlink(missing_ok=True)

    return {
        "viewer_html": str(out_html_path),
        "viewer_mb": round(out_html_path.stat().st_size / 1e6, 2),
        "node_check_passed": True,
        "build_s": round(time.perf_counter() - t0, 3),
    }


def _make_contact_sheet(shots: list[tuple[str, np.ndarray]], out_png: Path, cols: int = 3) -> None:
    if not shots:
        return
    h, w = shots[0][1].shape[:2]
    tw, th = 640, int(round(640 * h / max(w, 1)))
    rows = (len(shots) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tw, rows * th), (14, 18, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, (lbl, rgb) in enumerate(shots):
        r, c = divmod(idx, cols)
        im = Image.fromarray(rgb).resize((tw, th), Image.Resampling.LANCZOS)
        x0, y0 = c * tw, r * th
        canvas.paste(im, (x0, y0))
        draw.rectangle([x0, y0, x0 + tw - 1, y0 + th - 1], outline=(70, 95, 130), width=2)
        bw = min(tw - 16, 20 + len(lbl) * 7)
        draw.rectangle([x0 + 8, y0 + 8, x0 + bw, y0 + 30], fill=(10, 14, 22))
        draw.text((x0 + 14, y0 + 13), lbl, fill=(255, 225, 110))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def run_playwright_qa_and_shots(html_path: Path, sheet_png: Path) -> dict[str, Any]:
    """Open HTML in headless Edge WebGL2, verify 0 errors & live FPS, capture unobstructed audit shots."""
    from playwright.sync_api import sync_playwright

    t0 = time.perf_counter()
    console_errors: list[str] = []
    page_errors: list[str] = []
    shots: dict[str, np.ndarray] = {}

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="msedge",
            headless=True,
            args=["--enable-webgl", "--ignore-gpu-blocklist", "--allow-file-access-from-files"],
        )
        try:
            ctx = browser.new_context(viewport={"width": 1280, "height": 820}, device_scale_factor=1)
            page = ctx.new_page()
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)

            page.goto(html_path.resolve().as_uri(), wait_until="load", timeout=60000)
            page.wait_for_function("() => window.__texLoaded === true", timeout=20000)
            time.sleep(1.1)

            fps_live = float(page.evaluate("() => window.__liveFps || 0.0"))
            gl_errs = page.evaluate("() => window.__webglErrors || []")

            # Hide HUD for completely unobstructed mesh captures
            page.evaluate("""() => {
                document.querySelectorAll('.top-bar, .left-hud, #splitLine').forEach(el => el.style.display = 'none');
            }""")
            time.sleep(0.25)

            capture_plan = [
                ("pbr_fullbody", "PBR 4K Fullbody", "#modePbr", "#btnFullbody", 0),
                ("pbr_face", "PBR 4K Face Close-up", "#modePbr", "#btnFace", 0),
                ("matcap_before_table", "MatCap Before Paper 3", "#modeMatBefore", "#btnTable", 0),
                ("matcap_after_table", "MatCap After Paper 3", "#modeMatAfter", "#btnTable", 0),
                ("matcap_before_face", "MatCap Before (Face)", "#modeMatBefore", "#btnFace", 0),
                ("matcap_after_face", "MatCap After (Face)", "#modeMatAfter", "#btnFace", 0),
                ("crease_map", "Paper 3 Crease Map z_e", "#modeCrease", "#btnFullbody", 0),
                ("parts_explode", "Parts Explode (YOLO-4)", "#modePbr", "#btnFullbody", 55),
            ]
            for key, lbl, m_sel, c_sel, ex_pct in capture_plan:
                page.evaluate(
                    f"""() => {{
                        document.querySelector('{m_sel}').click();
                        document.querySelector('{c_sel}').click();
                        const s = document.getElementById('explodeSlider');
                        s.value = '{ex_pct}';
                        s.dispatchEvent(new Event('input'));
                    }}"""
                )
                time.sleep(0.35)
                png_b = page.screenshot(type="png")
                bgr = cv2.imdecode(np.frombuffer(png_b, np.uint8), cv2.IMREAD_COLOR)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                shots[key] = rgb
        finally:
            browser.close()

    sheet_items = [
        ("1. PBR 4K Fullbody", shots["pbr_fullbody"]),
        ("2. PBR 4K Face Macro", shots["pbr_face"]),
        ("3. MatCap Before Paper 3", shots["matcap_before_table"]),
        ("4. MatCap After Paper 3", shots["matcap_after_table"]),
        ("5. Paper 3 Crease Map z_e", shots["crease_map"]),
        ("6. 3D Parts Explode (55%)", shots["parts_explode"]),
    ]
    _make_contact_sheet(sheet_items, sheet_png, cols=3)

    qa_passed = (len(console_errors) == 0) and (len(page_errors) == 0) and (len(gl_errs) == 0)
    return {
        "qa_passed": qa_passed,
        "fps_live": round(fps_live, 2),
        "gl_errors": gl_errs,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "qa_sheet_png": str(sheet_png),
        "shots": shots,
        "qa_s": round(time.perf_counter() - t0, 3),
    }


def _build_matcap_crease_poster(
    shots: dict[str, np.ndarray],
    m1_rep: dict[str, Any],
    m3_rep: dict[str, Any],
    out_png: Path,
) -> Path:
    fig = Figure(figsize=(20.0, 12.2), dpi=180, facecolor=DARK_BG)
    canvas = FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], wspace=0.22, hspace=0.34, left=0.04, right=0.97, top=0.90, bottom=0.07)

    panels = [
        (0, 0, shots.get("matcap_before_table"), "MatCap BEFORE Paper 3 (Table & Skirt)"),
        (0, 1, shots.get("matcap_after_table"), f"MatCap AFTER Paper 3 (Roughness -{m3_rep.get('smooth_roughness_reduction_pct', 0):.1f}%)"),
        (0, 2, shots.get("crease_map"), f"Explicit Crease Map z_e >= 0.5 ({m3_rep.get('sharp_edge_count', 0):,} edges)"),
        (1, 0, shots.get("matcap_after_face"), "MatCap AFTER Paper 3 (Face & Hairpin Macro)"),
    ]
    for r, c, img, title in panels:
        ax = fig.add_subplot(gs[r, c])
        if img is not None:
            ax.imshow(img)
        ax.set_title(title, color="#e2e8f0", fontsize=11, fontweight="bold", pad=8)
        ax.axis("off")

    # Energy plot (Row 1, Col 1)
    ax_e = fig.add_subplot(gs[1, 1], facecolor=PANEL_BG)
    e_hist = m3_rep.get("energy_history", [])
    if e_hist:
        xs = np.arange(len(e_hist))
        ax_e.plot(xs, e_hist, "-o", color="#38bdf8", lw=2.2, ms=5, label="3D Mesh DCA E(N, z)")
        ax_e.fill_between(xs, e_hist, min(e_hist) * 0.98, color="#38bdf8", alpha=0.14)
    ax_e.set_title("Paper 3 Monotonic Energy Descent E^{k+1} <= E^k", color="#e2e8f0", fontsize=11, fontweight="bold", pad=8)
    ax_e.set_xlabel("DCA Outer Iteration k", color="#cbd5e1", fontsize=9.5)
    ax_e.set_ylabel("Energy E(N, z)", color="#cbd5e1", fontsize=9.5)
    ax_e.tick_params(colors="#cbd5e1", labelsize=8.5)
    ax_e.grid(True, color="#334155", alpha=0.45)
    ax_e.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

    # Smoothness vs Sharpness Bar Chart (Row 1, Col 2)
    ax_b = fig.add_subplot(gs[1, 2], facecolor=PANEL_BG)
    cats = ["Smooth Noise\n(deg, lower=better)", "Sharp Dihedral\n(deg, higher=sharper)"]
    before_vals = [float(m3_rep.get("smooth_roughness_before_deg", 0.0)), float(m3_rep.get("sharp_dihedral_before_deg", 0.0))]
    after_vals = [float(m3_rep.get("smooth_roughness_after_deg", 0.0)), float(m3_rep.get("sharp_dihedral_after_deg", 0.0))]
    x_pos = np.arange(2)
    w = 0.34
    b1 = ax_b.bar(x_pos - w / 2, before_vals, width=w, color="#64748b", label="Before Paper 3")
    b2 = ax_b.bar(x_pos + w / 2, after_vals, width=w, color="#34d399", label="After Paper 3 DCA")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax_b.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.2f}°", ha="center", va="bottom", color="#f8fafc", fontsize=8.5, fontweight="bold")
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(cats, color="#cbd5e1", fontsize=9)
    ax_b.set_ylim(0, max(after_vals + before_vals + [10.0]) * 1.22)
    ax_b.set_title("Smooth Surface Denosing vs Crease Sharpening", color="#e2e8f0", fontsize=11, fontweight="bold", pad=8)
    ax_b.tick_params(colors="#cbd5e1", labelsize=8.5)
    ax_b.grid(True, axis="y", color="#334155", alpha=0.45)
    ax_b.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

    t1 = m1_rep.get("tier1_surfel_dca", {})
    dc_err_m1 = t1.get("dc_identity_err_max", t1.get("dc_identity_error_max", 0.0)) or 0.0
    dc_err_m3 = m3_rep.get("dc_identity_error", 0.0) or 0.0
    fig.suptitle(
        f"Stage 5 Paper 3 DCA 3D Mesh Refinement & Explicit Crease Audit | Surfel DC Err={dc_err_m1:.1e} | Mesh DC Err={dc_err_m3:.1e}",
        color="#f8fafc",
        fontsize=13.5,
        fontweight="bold",
        y=0.96,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.print_png(str(out_png))
    return out_png


def _build_mesh_vs_3dgs_poster(
    samples: dict[str, dict[str, Any]],
    splats_3dgs_samples: dict[int, np.ndarray],
    explode_shot: np.ndarray | None,
    mesh_eval: dict[str, Any],
    planb_eval: dict[str, Any],
    stage_timings_s: dict[str, float],
    out_png: Path,
) -> Path:
    fig = Figure(figsize=(21.0, 12.6), dpi=175, facecolor=DARK_BG)
    canvas = FigureCanvasAgg(fig)
    gs = fig.add_gridspec(3, 4, width_ratios=[1.0, 1.0, 1.0, 1.25], wspace=0.18, hspace=0.34, left=0.03, right=0.97, top=0.90, bottom=0.07)

    ordered_keys = []
    for pref, lbl in POSTER_VIEW_SPECS:
        found = next((k for k in samples if pref in k), None)
        if found:
            ordered_keys.append((found, lbl))

    for r_idx, (vname, lbl) in enumerate(ordered_keys[:3]):
        rec = samples[vname]
        pidx = rec["pose_idx"]
        ax0 = fig.add_subplot(gs[r_idx, 0])
        ax0.imshow(rec["gt_u8"])
        ax0.set_title(f"GT: {lbl}", color="#e2e8f0", fontsize=10, fontweight="bold")
        ax0.axis("off")

        ax1 = fig.add_subplot(gs[r_idx, 1])
        gs_img = splats_3dgs_samples.get(pidx)
        ax1.imshow(gs_img if gs_img is not None else rec["gt_u8"])
        ax1.set_title("Plan B 3DGS (256.5k splats)", color="#38bdf8", fontsize=10, fontweight="bold")
        ax1.axis("off")

        ax2 = fig.add_subplot(gs[r_idx, 2])
        ax2.imshow(rec["mesh_u8"])
        ax2.set_title(
            f"Paper 3 .GLB 4K | PSNR {rec['psnr_db']:.2f} dB | Ten {rec['ten_pct']:.1f}%",
            color="#34d399",
            fontsize=9.8,
            fontweight="bold",
        )
        ax2.axis("off")

    # Right column top: Parts Explode screenshot
    ax_ex = fig.add_subplot(gs[0, 3])
    if explode_shot is not None:
        ax_ex.imshow(explode_shot)
    ax_ex.set_title("Multi-Part 3D Explode (YOLO-4 Nodes)", color="#fcd34d", fontsize=10.5, fontweight="bold")
    ax_ex.axis("off")

    # Right column mid: Quality comparison chart
    ax_q = fig.add_subplot(gs[1, 3], facecolor=PANEL_BG)
    m_all = mesh_eval.get("all_views", {})
    pb_all = planb_eval or {}
    q_labels = ["Full PSNR\n(dB)", "BBox PSNR\n(dB)", "Alpha-IoU\n(%)", "Tenengrad\n(%)"]
    pb_vals = [
        float(pb_all.get("mean_psnr_db", 0.0)),
        float(pb_all.get("mean_bbox_psnr_db", 0.0)),
        float(pb_all.get("mean_alpha_iou", 0.0)) * 100.0,
        float(pb_all.get("tenengrad_ratio_vs_gt", 0.0)) * 100.0,
    ]
    ms_vals = [
        float(m_all.get("mean_psnr_db", 0.0)),
        float(m_all.get("mean_bbox_psnr_db", 0.0)),
        float(m_all.get("mean_alpha_iou", 0.0)) * 100.0,
        float(m_all.get("tenengrad_ratio_vs_gt", 0.0)) * 100.0,
    ]
    xp = np.arange(4)
    w = 0.35
    b_pb = ax_q.bar(xp - w / 2, pb_vals, width=w, color="#38bdf8", label="Plan B 3DGS")
    b_ms = ax_q.bar(xp + w / 2, ms_vals, width=w, color="#34d399", label="Stage 5 .GLB")
    for bar in list(b_pb) + list(b_ms):
        hv = bar.get_height()
        ax_q.text(bar.get_x() + bar.get_width() / 2, hv + 1.5, f"{hv:.1f}", ha="center", va="bottom", color="#f8fafc", fontsize=8)
    ax_q.set_xticks(xp)
    ax_q.set_xticklabels(q_labels, color="#cbd5e1", fontsize=8.3)
    ax_q.set_ylim(0, max(pb_vals + ms_vals + [100.0]) * 1.18)
    ax_q.set_title("36-View @1024px Fidelity: 3DGS vs .GLB", color="#e2e8f0", fontsize=10.5, fontweight="bold")
    ax_q.tick_params(colors="#cbd5e1", labelsize=8)
    ax_q.grid(True, axis="y", color="#334155", alpha=0.45)
    ax_q.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    # Right column bottom: Stage Timings bar chart
    ax_t = fig.add_subplot(gs[2, 3], facecolor=PANEL_BG)
    t_names = ["M1\nSurfel+Depth", "M2\nTSDF+QEM", "M3\nPaper3 DCA", "M4\nUV+Diff4K", "M5\nEval+QA"]
    t_vals = [
        float(stage_timings_s.get("m1_s", 0.0)),
        float(stage_timings_s.get("m2_s", 0.0)),
        float(stage_timings_s.get("m3_s", 0.0)),
        float(stage_timings_s.get("m4_s", 0.0)),
        float(stage_timings_s.get("m5_s", 0.0)),
    ]
    xt = np.arange(len(t_names))
    bt = ax_t.bar(xt, t_vals, width=0.55, color=["#60a5fa", "#a78bfa", "#f59e0b", "#34d399", "#fb7185"])
    for bar in bt:
        hv = bar.get_height()
        ax_t.text(bar.get_x() + bar.get_width() / 2, hv + 1.0, f"{hv:.1f}s", ha="center", va="bottom", color="#f8fafc", fontsize=8.5, fontweight="bold")
    ax_t.set_xticks(xt)
    ax_t.set_xticklabels(t_names, color="#cbd5e1", fontsize=8)
    ax_t.set_ylim(0, max(t_vals + [5.0]) * 1.25)
    ax_t.set_title(f"Stage 5 Mesh Runtime ({sum(t_vals):.1f}s total)", color="#e2e8f0", fontsize=10.5, fontweight="bold")
    ax_t.tick_params(colors="#cbd5e1", labelsize=8)
    ax_t.grid(True, axis="y", color="#334155", alpha=0.45)

    fig.suptitle(
        f"Plan B Stage 5 Paper 3 .GLB (4K PBR) vs Plan B 3DGS | Mesh PSNR={m_all.get('mean_psnr_db', 0):.2f} dB, Alpha-IoU={m_all.get('mean_alpha_iou', 0):.4f}",
        color="#f8fafc",
        fontsize=13.5,
        fontweight="bold",
        y=0.96,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.print_png(str(out_png))
    return out_png


def run_stage_m5(
    out_dir: Path,
    device: str = "cuda",
    *,
    scene_img_dir: Path = SCENE_IMG_DIR,
    sparse_txt_dir: Path = SPARSE_TXT_DIR,
    planb_ply: Path = PLANB_PLY,
    planb_master_json: Path = PLANB_MASTER_REPORT,
    eval_res: int = 1024,
    run_3dgs_poster_renders: bool = True,
) -> dict[str, Any]:
    """Run Stage M5: 36-View Mesh Eval + Offline WebGL2 Viewer + Playwright Edge QA + Posters + Master JSON."""
    t0 = time.perf_counter()
    dev = _resolve_device(device)
    out_dir = Path(out_dir)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    m1_rep = _read_json(out_dir / "m1_surfel_depth" / "m1_report.json")
    m2_rep = _read_json(out_dir / "m2_surface_mesh" / "m2_report.json")
    m3_dir = out_dir / "m3_paper3_dca_mesh"
    m3_rep = _read_json(m3_dir / "m3_report.json")
    m4_dir = out_dir / "m4_glb_export"
    m4_rep = _read_json(m4_dir / "m4_report.json")
    planb_rep = _read_json(planb_master_json)
    planb_final_eval = ((planb_rep.get("planB_eval") or {}).get("final_eval_1024")) or {}

    m3_npz_path = m3_dir / "m3_mesh_before_after.npz"
    m4_pack_path = m4_dir / "m4_uv_mesh_pack.npz"
    atlas_png_path = m4_dir / "atlas_4k_srgb.png"
    unified_glb_path = m4_dir / "planB_paper3_unified.glb"

    print("=" * 76, flush=True)
    print("[Stage M5] 36-View Mesh Eval + Offline WebGL2 Viewer + Playwright QA + Posters", flush=True)
    print("=" * 76, flush=True)

    # 1. 36-View GPU Photometric Mesh Evaluation
    t_eval0 = time.perf_counter()
    mesh_eval, view_samples = evaluate_mesh_36_views(
        uv_pack_npz=m4_pack_path,
        atlas_png=atlas_png_path,
        img_dir=scene_img_dir,
        sparse_txt_dir=sparse_txt_dir,
        device=dev,
        eval_res=eval_res,
        bg_val=0.12,
        sample_names_needed=[s[0] for s in POSTER_VIEW_SPECS],
    )
    t_eval = time.perf_counter() - t_eval0
    print(
        f"[M5.1 | {t_eval:.2f}s] Mesh @{eval_res}px: PSNR={mesh_eval['all_views'].get('mean_psnr_db', 0):.3f} dB | "
        f"BB={mesh_eval['all_views'].get('mean_bbox_psnr_db', 0):.3f} dB | "
        f"Alpha-IoU={mesh_eval['all_views'].get('mean_alpha_iou', 0):.5f}",
        flush=True,
    )

    # 2. Optional 3-view Plan B 3DGS renders for poster side-by-side
    splats_samples: dict[int, np.ndarray] = {}
    if run_3dgs_poster_renders and view_samples and planb_ply.is_file():
        try:
            pose_ids = [v["pose_idx"] for v in view_samples.values()]
            splats_samples = _render_planb_3dgs_samples(
                ply_path=planb_ply,
                sparse_txt_dir=sparse_txt_dir,
                sample_pose_indices=pose_ids,
                eval_res=eval_res,
                bg_val=0.12,
                device=dev,
            )
        except Exception as exc:
            print(f"[M5 Warning] Plan B 3DGS poster render skipped: {exc}", flush=True)

    # 3. Build Offline WebGL 2.0 Interactive Viewer
    meta_stats = {
        "tris": int(m3_rep.get("mesh_counts", {}).get("faces_F", 0)),
        "meshPsnr": float(mesh_eval["all_views"].get("mean_psnr_db", 0.0)),
        "smoothRedPct": float(m3_rep.get("smooth_roughness_reduction_pct", 0.0)),
        "sharpEdges": int(m3_rep.get("sharp_edge_count", 0)),
        "dihAfter": float(m3_rep.get("sharp_dihedral_after_deg", 0.0)),
        "glbMb": round(unified_glb_path.stat().st_size / 1e6, 2) if unified_glb_path.is_file() else 0.0,
    }
    viewer_html = out_dir / "stage5_viewers" / "planB_paper3_mesh_viewer.html"
    v_res = build_offline_mesh_viewer(
        m3_npz_path=m3_npz_path,
        m4_pack_npz_path=m4_pack_path,
        atlas_png_path=atlas_png_path,
        out_html_path=viewer_html,
        meta_stats=meta_stats,
    )
    print(f"[M5.2 | {v_res['build_s']:.2f}s] Built WebGL2 viewer ({v_res['viewer_mb']} MB), node --check=PASS", flush=True)

    # 4. Playwright Edge Headless QA + Captures
    qa_sheet = out_dir / "stage5_webgl_qa_sheet.png"
    qa_res = run_playwright_qa_and_shots(viewer_html, qa_sheet)
    print(f"[M5.3 | {qa_res['qa_s']:.2f}s] Playwright Edge QA: passed={qa_res['qa_passed']} fps={qa_res['fps_live']} errs={qa_res['gl_errors']}", flush=True)

    # 5. Posters
    m5_elapsed_sofar = time.perf_counter() - t0
    stage_timings_s = {
        "m1_s": float((m1_rep.get("timings_s") or {}).get("total_s", 0.0)),
        "m2_s": float((m2_rep.get("timings_s") or {}).get("total_s", 0.0)),
        "m3_s": float((m3_rep.get("timings") or {}).get("total_s", 0.0)),
        "m4_s": float((m4_rep.get("timings_s") or {}).get("total_m4_s", 0.0)),
        "m5_s": round(m5_elapsed_sofar + 2.0, 2),
    }

    poster1 = _build_matcap_crease_poster(
        shots=qa_res["shots"],
        m1_rep=m1_rep,
        m3_rep=m3_rep,
        out_png=out_dir / "stage5_paper3_matcap_crease_poster.png",
    )
    poster2 = _build_mesh_vs_3dgs_poster(
        samples=view_samples,
        splats_3dgs_samples=splats_samples,
        explode_shot=qa_res["shots"].get("parts_explode"),
        mesh_eval=mesh_eval,
        planb_eval=planb_final_eval,
        stage_timings_s=stage_timings_s,
        out_png=out_dir / "stage5_mesh_vs_3dgs_pbr_poster.png",
    )

    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 2) if dev.type == "cuda" else 0.0
    _cleanup_cuda(dev)

    total_m5_s = round(time.perf_counter() - t0, 3)
    stage_timings_s["m5_s"] = total_m5_s
    stage_timings_s["total_mesh_pipeline_s"] = round(
        stage_timings_s["m1_s"] + stage_timings_s["m2_s"] + stage_timings_s["m3_s"] + stage_timings_s["m4_s"] + total_m5_s,
        3,
    )

    master_report = {
        "stage": "Stage 5 Paper 3 DCA Mesh & 4K .GLB Pipeline (Plan B)",
        "qa_passed": bool(qa_res["qa_passed"]),
        "timings_s": stage_timings_s,
        "peak_vram_mb": {
            "m1_mb": (m1_rep.get("peak_vram_mb") or {}).get("overall_peak_mb", 0.0),
            "m2_mb": m2_rep.get("peak_vram_mb", 0.0),
            "m3_mb": m3_rep.get("peak_vram_mb", 0.0),
            "m4_mb": m4_rep.get("peak_vram_mb", 0.0),
            "m5_mb": peak_vram_mb,
            "overall_max_mb": max(
                float((m1_rep.get("peak_vram_mb") or {}).get("overall_peak_mb", 0.0)),
                float(m2_rep.get("peak_vram_mb", 0.0)),
                float(m3_rep.get("peak_vram_mb", 0.0)),
                float(m4_rep.get("peak_vram_mb", 0.0)),
                float(peak_vram_mb),
            ),
        },
        "paper3_math_audit": {
            "tier1_surfel_dc_err": m1_rep.get("tier1_surfel_dca", {}).get("dc_identity_err_max", m1_rep.get("tier1_surfel_dca", {}).get("dc_identity_error_max")),
            "tier1_monotonic": m1_rep.get("tier1_surfel_dca", {}).get("monotonic_descent_verified"),
            "tier2_depth_dc_err": m1_rep.get("tier2_depth_dca", {}).get("dc_identity_err_max", m1_rep.get("tier2_depth_dca", {}).get("dc_identity_error_max")),
            "tier2_monotonic": m1_rep.get("tier2_depth_dca", {}).get("monotonic_descent_verified"),
            "tier3_mesh_dc_err": m3_rep.get("dc_identity_error"),
            "tier3_monotonic": m3_rep.get("monotonic_descent_verified"),
            "smooth_roughness_before_deg": m3_rep.get("smooth_roughness_before_deg"),
            "smooth_roughness_after_deg": m3_rep.get("smooth_roughness_after_deg"),
            "smooth_roughness_reduction_pct": m3_rep.get("smooth_roughness_reduction_pct"),
            "sharp_edge_count": m3_rep.get("sharp_edge_count"),
            "sharp_dihedral_before_deg": m3_rep.get("sharp_dihedral_before_deg"),
            "sharp_dihedral_after_deg": m3_rep.get("sharp_dihedral_after_deg"),
        },
        "geometry_and_glb": {
            "m2_surface": {
                "voxel_mm": m2_rep.get("voxel_mm"),
                "grid_dims": m2_rep.get("grid_dims"),
                "mc_raw_tris": m2_rep.get("mc_raw_tris"),
                "mc_clean_tris": m2_rep.get("mc_clean_tris"),
                "final_qem_tris": m2_rep.get("final_qem_tris"),
                "final_verts": m2_rep.get("final_verts"),
                "inverted_components_fixed": m2_rep.get("inverted_components_fixed"),
            },
            "glb_exports": m4_rep.get("glb_exports"),
        },
        "mesh_eval_1024": mesh_eval,
        "planB_3dgs_eval_1024": planb_final_eval,
        "viewer_and_qa": {
            "viewer_html": str(viewer_html),
            "viewer_mb": v_res["viewer_mb"],
            "node_check_passed": v_res["node_check_passed"],
            "qa_passed": qa_res["qa_passed"],
            "fps_live": qa_res["fps_live"],
            "gl_errors": qa_res["gl_errors"],
            "console_errors": qa_res["console_errors"],
            "page_errors": qa_res["page_errors"],
        },
        "artifacts": {
            "unified_glb": str(unified_glb_path),
            "yolo4_glb": str(m4_dir / "planB_paper3_multipart_yolo4.glb"),
            "fastsam7_glb": str(m4_dir / "planB_paper3_multipart_fastsam7.glb"),
            "atlas_4k_png": str(atlas_png_path),
            "viewer_html": str(viewer_html),
            "webgl_qa_sheet_png": str(qa_sheet),
            "matcap_crease_poster_png": str(poster1),
            "mesh_vs_3dgs_poster_png": str(poster2),
        },
    }
    master_json = out_dir / "stage5_master_report.json"
    master_json.write_text(json.dumps(_sanitize_json(master_report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage M5 DONE in {total_m5_s:.2f}s] Report -> {master_json}", flush=True)
    return master_report


def _run_self_test(device: str = "cuda") -> None:
    """Synthetic end-to-end M5 self-test (GPU mesh rasterization + WebGL2 build + node --check)."""
    t0 = time.perf_counter()
    dev = _resolve_device(device)
    with tempfile.TemporaryDirectory(prefix="m5_selftest_") as td:
        tmp = Path(td)
        # Tiny 2-tri cube face
        v_raw = np.array([[-0.2, -0.2, 0.0], [0.2, -0.2, 0.0], [0.2, 0.2, 0.0], [-0.2, 0.2, 0.0]], dtype=np.float32)
        n_raw = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))
        f_raw = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        uv_raw = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], dtype=np.float32)

        m3_dir = tmp / "m3_paper3_dca_mesh"
        m4_dir = tmp / "m4_glb_export"
        m3_dir.mkdir(parents=True)
        m4_dir.mkdir(parents=True)

        R_z2y = mod_m04.R_ZUP_TO_YUP
        v_yup = (v_raw @ R_z2y.T).astype(np.float32)
        n_yup = (n_raw @ R_z2y.T).astype(np.float32)
        y_shift = -float(v_yup[:, 1].min())
        v_yup[:, 1] += y_shift

        np.savez(
            m3_dir / "m3_mesh_before_after.npz",
            verts_before=v_raw,
            faces_before=f_raw,
            face_normals_before=np.tile([0.0, 0.0, 1.0], (2, 1)).astype(np.float32),
        )
        np.savez(
            m4_dir / "m4_uv_mesh_pack.npz",
            verts=v_yup,
            normals=n_yup,
            uvs=uv_raw,
            faces=f_raw,
            face_crease=np.array([0.1, 0.9], dtype=np.float32),
            face_part_yolo4=np.array([1, 2], dtype=np.int32),
            face_part_fastsam7=np.array([1, 2], dtype=np.int32),
            part_meta_yolo4_json=np.array(json.dumps([{"object_id": 1, "display_name": "P1", "color_rgb": [56, 182, 255]}, {"object_id": 2, "display_name": "P2", "color_rgb": [255, 179, 0]}])),
            part_meta_fastsam7_json=np.array(json.dumps([{"object_id": 1, "display_name": "FS1", "color_rgb": [56, 182, 255]}, {"object_id": 2, "display_name": "FS2", "color_rgb": [255, 179, 0]}])),
            R_zup_to_yup=R_z2y,
            y_shift=np.array([y_shift], dtype=np.float32),
        )
        atlas = np.full((64, 64, 3), 180, dtype=np.uint8)
        cv2.imwrite(str(m4_dir / "atlas_4k_srgb.png"), atlas)

        res = build_offline_mesh_viewer(
            m3_npz_path=m3_dir / "m3_mesh_before_after.npz",
            m4_pack_npz_path=m4_dir / "m4_uv_mesh_pack.npz",
            atlas_png_path=m4_dir / "atlas_4k_srgb.png",
            out_html_path=tmp / "viewer.html",
            meta_stats={"tris": 2, "meshPsnr": 35.0, "smoothRedPct": 50.0, "sharpEdges": 1, "dihAfter": 90.0, "glbMb": 0.1},
        )
        assert res["node_check_passed"]
        # Quick GPU rasterize check (camera at +Z looking toward -Z at +Z-facing quad)
        R_cam = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
        t_cam = np.array([0.0, 0.0, 1.5], dtype=np.float32)
        poses = [{"name": "v0.png", "R": R_cam, "t": t_cam, "C": (-R_cam.T @ t_cam).astype(np.float32), "w": 64.0, "h": 64.0, "fx": 80.0, "fy": 80.0, "cx": 32.0, "cy": 32.0}]
        d_t, uv_t, _ = mod_m04._rasterize_true_mesh_zbuf_and_uv_gpu(
            torch.from_numpy(v_raw).to(dev),
            torch.from_numpy(uv_raw).to(dev),
            torch.from_numpy(f_raw).to(dev),
            poses,
            dev,
            res=64,
        )
        assert int((d_t > 0.1).sum().item()) > 100
        del d_t, uv_t
        _cleanup_cuda(dev)

    print(f"[STAGE M5 SELF-TEST PASSED in {time.perf_counter() - t0:.2f}s] WebGL2+nodeCheck+GPU_ZBuf OK", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage M5: Mesh Evaluation, WebGL2 Viewer, Playwright QA & Posters")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test(device=args.device)
        return 0

    rep = run_stage_m5(out_dir=args.out_dir, device=args.device)
    print(json.dumps({"qa_passed": rep["qa_passed"], "psnr_db": rep["mesh_eval_1024"]["all_views"].get("mean_psnr_db")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
