#!/usr/bin/env python3
"""
Build a 100% offline, self-contained HTML inspector (`simple_japanese_tree_stage3_inputs.html`)
showing ONLY the REAL inputs of the Stage 3 mesh creation step (`s3_02` MT -> `s3_03` DCA)
for Simple Japanese Tree (0% 2D RGB images, 0% splat `rgb_sh0`, 18 training views only):
  1. Interactive WebGL 2.0 3D Geometry-Only Splat + Camera Frustum + z_base Plane Inspector (#glcanvas)
  2. 18-View Geometry Input Gallery (GT Alpha, Pred Alpha, CoMe Depth, Split) (#viewGallery + #viewLightbox)
  3. Camera Coverage Polar Plot & CoMe-Lite/MT Geometry Analytics (#polarPlot)
  4. Stage 3 Input-Usage Matrix & File Manifest (#inputMatrix)

Requires Python 3.11 + PyTorch CUDA + OpenCV + NumPy.
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import base64
import html as html_lib
import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Constants & Read-Only Input Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
STAGE3_DIR = Path(
    r"c:/doan/colmap_sift/stage1_ryzen5_output/simple_japanese_tree_stage12/stage3_come_mt_dca"
)
REFINE_DIR = Path(
    r"c:/doan/colmap_sift/stage1_ryzen5_output/simple_japanese_tree_stage12/refine_closeups"
)

RAW_PLY_PATH = REFINE_DIR / "polished_denoised.ply"
COME_NPZ_PATH = STAGE3_DIR / "s3_01_come_splats.npz"
COME_PLY_PATH = STAGE3_DIR / "s3_01_come_splats.ply"
TRAIN_META_PATH = REFINE_DIR / "clean_colmap_scene" / "cameras_meta.json"
HOLDOUT_META_PATH = REFINE_DIR / "closeups" / "cameras_meta.json"
S3_01_SUMMARY_PATH = STAGE3_DIR / "s3_01_come_summary.json"
S3_02_SUMMARY_PATH = STAGE3_DIR / "s3_02_extract_summary.json"
S3_02_MODULE_PATH = STAGE3_DIR / "s3_02_extract_mt_vs_tsdf.py"

DEFAULT_OUT_HTML = SCRIPT_DIR / "simple_japanese_tree_stage3_inputs.html"

SH_C0 = 0.28209479177387814

# Z-up world -> Y-up viewer space: [x, z, -y]
M_ZUP_TO_YUP = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float32,
)

_PLY_TYPE_MAP: dict[str, str] = {
    "char": "<i1",
    "int8": "<i1",
    "uchar": "<u1",
    "uint8": "<u1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}


# ---------------------------------------------------------------------------
# Dynamic Import & Splat / View Loaders
# ---------------------------------------------------------------------------


def import_s3_02_module(mod_path: Path) -> Any:
    """Dynamically import s3_02_extract_mt_vs_tsdf.py for splat loaders & GPU depth renderer."""
    p = Path(mod_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing s3_02 module: {p}")
    spec = importlib.util.spec_from_file_location("s3_02_extract_mt_vs_tsdf", str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_ply_rgb_sh0(ply_path: Path) -> np.ndarray:
    """Read f_dc_0..2 from a binary_little_endian 3DGS PLY and convert to RGB in [0, 1]."""
    p = Path(ply_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing PLY file: {p}")
    n_verts = 0
    props: list[tuple[str, str]] = []
    in_vertex = False
    is_binary_le = False
    with p.open("rb") as f:
        while True:
            raw_line = f.readline()
            if not raw_line:
                raise ValueError(f"Malformed PLY header (no end_header): {p}")
            line = raw_line.decode("ascii", errors="replace").strip()
            if line == "end_header":
                break
            if line.startswith("format "):
                is_binary_le = "binary_little_endian" in line
            elif line.startswith("element "):
                toks = line.split()
                in_vertex = len(toks) >= 3 and toks[1] == "vertex"
                if in_vertex:
                    n_verts = int(toks[2])
            elif in_vertex and line.startswith("property "):
                toks = line.split()
                if len(toks) == 3 and toks[1] in _PLY_TYPE_MAP:
                    props.append((toks[2], _PLY_TYPE_MAP[toks[1]]))
                else:
                    raise ValueError(f"Unsupported PLY property line: {line}")
        if not is_binary_le:
            raise ValueError(f"Expected binary_little_endian PLY: {p}")
        arr = np.fromfile(f, dtype=np.dtype(props), count=n_verts)

    if len(arr) != n_verts:
        raise RuntimeError(f"Truncated PLY {p}: read {len(arr)} / {n_verts} vertices")

    f_dc = np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).astype(np.float32)
    rgb = np.clip(0.5 + SH_C0 * f_dc, 0.0, 1.0).astype(np.float32)
    return rgb


def load_18_train_views(
    train_meta_path: Path,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Load ONLY the 18 training views (12 whole 512x512 + 6 closeup 768x768, skipping holdouts)
    used by `s3_02_extract_mt_vs_tsdf.py` & `s3_03_paper3_dca_clay.py`.
    Extracts ONLY GT Alpha masks (`im[:, :, 3]`) and COLMAP camera poses/intrinsics;
    2D RGB channels (`im[:, :, :3]`) are intentionally discarded.
    """
    if not train_meta_path.is_file():
        raise FileNotFoundError(f"Missing train cameras_meta.json: {train_meta_path}")

    train_meta = json.loads(train_meta_path.read_text(encoding="utf-8"))

    sources: list[tuple[dict[str, Any], Path]] = []
    for fr in train_meta.get("frames", []):
        if not bool(fr.get("is_holdout", False)):
            sources.append((fr, train_meta_path.parent))

    if len(sources) == 0:
        raise RuntimeError("No training views found in clean_colmap_scene/cameras_meta.json.")

    R_list: list[np.ndarray] = []
    t_list: list[np.ndarray] = []
    C_list: list[np.ndarray] = []
    K_list: list[list[float]] = []
    WH_list: list[tuple[int, int]] = []
    is_closeup_list: list[bool] = []
    names: list[str] = []
    alphas_raw_gpu: list[torch.Tensor] = []
    view_records: list[dict[str, Any]] = []

    for idx, (fr, base_dir) in enumerate(sources):
        rel_path = str(fr["file_path"])
        img_path = base_dir / rel_path
        im = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise FileNotFoundError(f"Missing view image: {img_path}")

        W = int(fr["width"])
        H = int(fr["height"])
        if im.ndim == 3 and im.shape[2] == 4:
            alpha_np = im[:, :, 3].astype(np.float32) * (1.0 / 255.0)
        else:
            alpha_np = np.ones(im.shape[:2], dtype=np.float32)
        if alpha_np.shape != (H, W):
            alpha_np = cv2.resize(alpha_np, (W, H), interpolation=cv2.INTER_AREA)
        alpha_np = np.clip(alpha_np, 0.0, 1.0)
        # Immediately release RGB image data; mesh creation only consumes alpha_np
        del im

        a_t = torch.from_numpy(np.ascontiguousarray(alpha_np)).to(device=device, dtype=torch.float32)
        a_dil_t = torch.nn.functional.max_pool2d(
            a_t[None, None, :, :], kernel_size=3, stride=1, padding=1
        )[0, 0]
        alpha_dil_np = a_dil_t.detach().cpu().numpy().astype(np.float32)

        R = np.asarray(fr["w2c_colmap_R"], dtype=np.float64)
        t = np.asarray(fr["w2c_colmap_t"], dtype=np.float64).reshape(3)
        C = -(R.T @ t)
        res = float(np.max(np.abs(R @ C + t)))
        if res > 1e-4:
            raise AssertionError(f"Camera extrinsics mismatch for {rel_path}: max|R@C+t|={res:.3e}")

        fname = Path(rel_path).name
        zoom = fr.get("zoom_scale")
        is_close = (
            bool(fr.get("roi"))
            or ("close" in fname.lower())
            or (zoom is not None and float(zoom) > 1.05)
        )
        group = "closeup_train" if is_close else "whole"
        alpha_carve_thresh = 0.05 if is_close else 0.04

        # Transform camera geometry Z-up -> Y-up
        M64 = M_ZUP_TO_YUP.astype(np.float64)
        C_yup = M64 @ C
        right_yup = M64 @ R[0]
        down_yup = M64 @ R[1]
        fwd_yup = M64 @ R[2]
        if "target" in fr and fr["target"] is not None:
            target_yup = M64 @ np.asarray(fr["target"], dtype=np.float64).reshape(3)
        else:
            target_yup = C_yup + fwd_yup * 3.0

        az_raw = float(fr.get("azimuth_deg", 0.0))
        az_norm = float(az_raw % 360.0)
        el_deg = float(fr.get("elevation_deg", 0.0))

        R_list.append(R.astype(np.float32))
        t_list.append(t.astype(np.float32))
        C_list.append(C.astype(np.float32))
        K_list.append([float(fr["fl_x"]), float(fr["fl_y"]), float(fr["cx"]), float(fr["cy"])])
        WH_list.append((W, H))
        is_closeup_list.append(bool(is_close))
        names.append(fname)
        alphas_raw_gpu.append(a_t)

        view_records.append(
            {
                "index": idx,
                "name": fname,
                "rel_path": rel_path,
                "abs_path": str(img_path),
                "group": group,
                "is_closeup": bool(is_close),
                "is_holdout": False,
                "alpha_carve_thresh": alpha_carve_thresh,
                "roi": str(fr.get("roi") or ("whole" if not is_close else "closeup")),
                "width": W,
                "height": H,
                "azimuth_deg": round(az_norm, 2),
                "elevation_deg": round(el_deg, 2),
                "fovy_deg": round(float(fr.get("fovy_deg", 45.0)), 2),
                "fl_x": round(float(fr["fl_x"]), 3),
                "fl_y": round(float(fr["fl_y"]), 3),
                "cx": round(float(fr["cx"]), 2),
                "cy": round(float(fr["cy"]), 2),
                "C_yup": [round(float(v), 5) for v in C_yup],
                "right_yup": [round(float(v), 5) for v in right_yup],
                "down_yup": [round(float(v), 5) for v in down_yup],
                "fwd_yup": [round(float(v), 5) for v in fwd_yup],
                "target_yup": [round(float(v), 5) for v in target_yup],
                "alpha_np": alpha_np,
                "alpha_dil_np": alpha_dil_np,
            }
        )

    views_18: dict[str, Any] = {
        "n_views": len(names),
        "names": names,
        "R": np.stack(R_list, axis=0),
        "R_flat": np.stack([r.reshape(9) for r in R_list], axis=0),
        "t": np.stack(t_list, axis=0),
        "C": np.stack(C_list, axis=0),
        "K": np.asarray(K_list, dtype=np.float32),
        "WH": WH_list,
        "is_closeup": np.asarray(is_closeup_list, dtype=bool),
        "alphas_raw": alphas_raw_gpu,
    }
    return views_18, view_records


# ---------------------------------------------------------------------------
# Thumbnail & Colormap Utilities
# ---------------------------------------------------------------------------


def encode_bgr_data_uri(bgr: np.ndarray, webp_quality: int = 88) -> str:
    """Encode BGR uint8 image as compact base64 WebP (with PNG fallback)."""
    ok, buf = cv2.imencode(".webp", bgr, [int(cv2.IMWRITE_WEBP_QUALITY), int(webp_quality)])
    if ok:
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:image/webp;base64,{b64}"
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode thumbnail image.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def make_dark_checker(h: int, w: int, tile: int = 16) -> np.ndarray:
    """Subtle dark slate checkerboard centered near RGB (18, 22, 30) in BGR order."""
    yy, xx = np.indices((h, w))
    mask = ((yy // tile) + (xx // tile)) % 2 == 0
    bg = np.empty((h, w, 3), dtype=np.float32)
    # BGR for RGB(18,22,30) and RGB(23,28,38)
    bg[mask] = np.array([30.0, 22.0, 18.0], dtype=np.float32)
    bg[~mask] = np.array([38.0, 28.0, 23.0], dtype=np.float32)
    return bg


def make_view_thumbnails(
    alpha_np: np.ndarray,
    alpha_dil_np: np.ndarray,
    pred_alpha_np: np.ndarray,
    depth_np: np.ndarray,
    carve_thresh: float,
    thumb_size: int = 256,
) -> dict[str, str]:
    """Generate 4 geometry-only base64 thumbnails (alpha, pred_alpha, depth, split) for one view."""
    H, W = alpha_np.shape[:2]

    # 1. GT Alpha Mask (white silhouette) + 1-px green outline showing 3x3 dilated Alpha-Hull carve boundary
    alpha_u8 = np.clip(np.round(alpha_np * 255.0), 0, 255).astype(np.uint8)
    alpha_bgr = cv2.cvtColor(alpha_u8, cv2.COLOR_GRAY2BGR)
    hull_rim = (alpha_dil_np >= carve_thresh) & (alpha_np < carve_thresh)
    alpha_bgr[hull_rim] = (90, 235, 34)  # crisp green BGR rim for 3x3 Alpha-Hull dilation
    alpha_256 = cv2.resize(alpha_bgr, (thumb_size, thumb_size), interpolation=cv2.INTER_AREA)

    # 2. Predicted Alpha rendered by DepthZBufEngine from CoMe-Lite 3DGS
    pred_u8 = np.clip(np.round(np.clip(pred_alpha_np, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    pred_bgr = cv2.cvtColor(pred_u8, cv2.COLOR_GRAY2BGR)
    pred_alpha_256 = cv2.resize(pred_bgr, (thumb_size, thumb_size), interpolation=cv2.INTER_AREA)

    # 3. CoMe-Lite Depth Map colorized with Turbo colormap (invalid/bg dark slate)
    valid = np.isfinite(depth_np) & (depth_np > 1e-4)
    depth_vis = np.full((H, W, 3), (30, 22, 18), dtype=np.uint8)  # BGR for RGB(18,22,30)
    if np.any(valid):
        dv = depth_np[valid]
        lo = float(np.percentile(dv, 1.0))
        hi = float(np.percentile(dv, 99.0))
        if hi <= lo + 1e-5:
            lo = float(dv.min())
            hi = float(dv.max()) + 1e-4
        norm = np.clip((depth_np - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
        gray = np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)
        colored = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
        depth_vis[valid] = colored[valid]
    depth_256 = cv2.resize(depth_vis, (thumb_size, thumb_size), interpolation=cv2.INTER_AREA)

    # 4. Split 768x256 composite strip: GT ALPHA (HULL) | PRED ALPHA (3DGS) | COME DEPTH (Z-BUF)
    split = np.concatenate([alpha_256, pred_alpha_256, depth_256], axis=1).copy()
    split[:, thumb_size - 1 : thumb_size + 1] = (55, 45, 35)
    split[:, 2 * thumb_size - 1 : 2 * thumb_size + 1] = (55, 45, 35)

    labels = [
        (0, "GT ALPHA (HULL)"),
        (thumb_size, "PRED ALPHA (3DGS)"),
        (2 * thumb_size, "COME DEPTH (Z-BUF)"),
    ]
    for x0, text in labels:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        pad_x, pad_y = 6, 5
        rx0, ry0 = x0 + 6, 6
        rx1, ry1 = rx0 + tw + 2 * pad_x, ry0 + th + 2 * pad_y
        overlay = split[ry0:ry1, rx0:rx1].copy()
        cv2.rectangle(split, (rx0, ry0), (rx1, ry1), (18, 14, 10), -1)
        split[ry0:ry1, rx0:rx1] = cv2.addWeighted(
            split[ry0:ry1, rx0:rx1], 0.78, overlay, 0.22, 0.0
        )
        cv2.rectangle(split, (rx0, ry0), (rx1, ry1), (110, 95, 78), 1)
        cv2.putText(
            split,
            text,
            (rx0 + pad_x, ry1 - pad_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (242, 238, 232),
            1,
            cv2.LINE_AA,
        )

    return {
        "alpha": encode_bgr_data_uri(alpha_256),
        "pred_alpha": encode_bgr_data_uri(pred_alpha_256),
        "depth": encode_bgr_data_uri(depth_256),
        "split": encode_bgr_data_uri(split),
    }


def scalar_to_colormap_rgb_u8(values: np.ndarray, cmap_id: int, vmin: float, vmax: float) -> np.ndarray:
    """Map 1D float array to [N, 3] RGB uint8 using OpenCV colormap."""
    span = max(float(vmax - vmin), 1e-6)
    norm = np.clip((values - vmin) / span, 0.0, 1.0)
    u8 = np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8).reshape(-1, 1)
    bgr = cv2.applyColorMap(u8, cmap_id).reshape(-1, 3)
    return bgr[:, ::-1].copy()  # BGR -> RGB


# ---------------------------------------------------------------------------
# Splat Packing (Z-up -> Y-up)
# ---------------------------------------------------------------------------


def b64_array(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def pack_splat_cloud_yup(
    xyz_zup: np.ndarray,
    scales: np.ndarray,
    quats_wxyz: np.ndarray,
    rgb: np.ndarray,
    opac: np.ndarray,
    quat_to_rot_fn: Any,
) -> dict[str, Any]:
    """
    Transform splat positions and 3D covariances from Z-up world space to Y-up viewer space:
      pos_yup = M @ pos_zup
      R_yup   = M @ R_zup
      Sigma_yup = M @ (R_zup @ diag(s^2) @ R_zup.T) @ M.T = (R_yup * s) @ (R_yup * s).T
    Pack into compact base64 buffers (float32 pos/covA/covB, uint8 rgb/opac).
    """
    pos_yup = (xyz_zup.astype(np.float32) @ M_ZUP_TO_YUP.T).astype(np.float32)
    R_zup = quat_to_rot_fn(quats_wxyz).astype(np.float32)
    R_yup = np.einsum("ab,nbc->nac", M_ZUP_TO_YUP, R_zup).astype(np.float32)
    RS = R_yup * scales.astype(np.float32)[:, None, :]
    Sigma = np.einsum("nik,njk->nij", RS, RS).astype(np.float32)

    covA = np.stack([Sigma[:, 0, 0], Sigma[:, 0, 1], Sigma[:, 0, 2]], axis=1).astype(np.float32)
    covB = np.stack([Sigma[:, 1, 1], Sigma[:, 1, 2], Sigma[:, 2, 2]], axis=1).astype(np.float32)

    rgb_u8 = np.clip(np.round(np.clip(rgb, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    opac_u8 = np.clip(np.round(np.clip(opac, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)

    return {
        "count": int(len(pos_yup)),
        "pos_b64": b64_array(pos_yup),
        "covA_b64": b64_array(covA),
        "covB_b64": b64_array(covB),
        "rgb_b64": b64_array(rgb_u8),
        "opac_b64": b64_array(opac_u8),
    }


# ---------------------------------------------------------------------------
# Analytics SVG Builders (Polar Plot + Opacity Histogram)
# ---------------------------------------------------------------------------


def build_polar_plot_svg(views_info: list[dict[str, Any]]) -> str:
    """
    Build inline SVG Camera Coverage Polar Plot:
      - Angle = Azimuth (0..360 deg, 0 deg at top, clockwise)
      - Radius = Elevation (+90 deg zenith at center -> -90 deg nadir at outer ring)
      - Highlights Zenith Blind Spot (> +38 deg), Nadir/Under-Canopy Blind Spot (< -5 deg),
        and sparse -5 deg / +38 deg capture rings.
    """
    size = 420
    cx = size / 2.0
    cy = size / 2.0
    max_r = 168.0

    def el_to_r(el_deg: float) -> float:
        # +90 -> 0, 0 -> max_r/2, -90 -> max_r
        return max_r * (90.0 - el_deg) / 180.0

    def polar_xy(az_deg: float, el_deg: float) -> tuple[float, float]:
        r = el_to_r(el_deg)
        rad = math.radians(az_deg - 90.0)
        return cx + r * math.cos(rad), cy + r * math.sin(rad)

    r_zenith_blind = el_to_r(38.0)   # inside this circle: el > +38 deg
    r_eq = el_to_r(0.0)
    r_m5 = el_to_r(-5.0)             # outside this circle: el < -5 deg
    r_nadir = el_to_r(-90.0)

    parts: list[str] = []
    parts.append(
        f'<svg viewBox="0 0 {size} {size}" width="100%" height="100%" '
        f'role="img" aria-label="Camera Coverage Polar Plot (Azimuth vs Elevation)">'
    )
    parts.append(
        """<defs>
          <radialGradient id="zenithBlindGrad" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stop-color="#ef4444" stop-opacity="0.34"/>
            <stop offset="100%" stop-color="#f97316" stop-opacity="0.16"/>
          </radialGradient>
        </defs>"""
    )

    # Outer disc & Nadir blind zone (< -5 deg)
    parts.append(
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_nadir:.1f}" '
        f'fill="#1f1629" stroke="#334155" stroke-width="1.2"/>'
    )
    # Active elevation band (-5 to +38)
    parts.append(
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_m5:.1f}" '
        f'fill="#0f172a" stroke="#3b82f6" stroke-width="1.2" stroke-dasharray="4 3"/>'
    )
    # Zenith blind zone (> +38 deg)
    parts.append(
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_zenith_blind:.1f}" '
        f'fill="url(#zenithBlindGrad)" stroke="#ef4444" stroke-width="1.3" stroke-dasharray="4 3"/>'
    )

    # Concentric elevation rings
    for el, label, col in [
        (60, "+60°", "#64748b"),
        (38, "+38° (4 views)", "#f87171"),
        (0, "0°", "#475569"),
        (-5, "-5° (8 views)", "#60a5fa"),
        (-45, "-45°", "#475569"),
        (-90, "-90°", "#64748b"),
    ]:
        r = el_to_r(el)
        if el not in (38, -5, -90):
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" '
                f'fill="none" stroke="#1e293b" stroke-width="1"/>'
            )
        lx, ly = cx + 4.0, cy - r + 11.0
        parts.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" fill="{col}" font-size="9.5" '
            f'font-family="ui-monospace,Consolas,monospace">{html_lib.escape(label)}</text>'
        )

    # Azimuth spokes every 45 deg
    for az in range(0, 360, 45):
        x2, y2 = polar_xy(az, -90.0)
        parts.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#1e293b" stroke-width="1"/>'
        )
        tx, ty = polar_xy(az, -104.0)
        parts.append(
            f'<text x="{tx:.1f}" y="{ty + 3.5:.1f}" text-anchor="middle" fill="#94a3b8" '
            f'font-size="10.5" font-family="ui-monospace,Consolas,monospace">{az}°</text>'
        )

    # Blind-spot annotations
    parts.append(
        f'<text x="{cx:.1f}" y="{cy - 4:.1f}" text-anchor="middle" fill="#fca5a5" '
        f'font-size="9.5" font-weight="600">BLIND SPOT</text>'
    )
    parts.append(
        f'<text x="{cx:.1f}" y="{cy + 9:.1f}" text-anchor="middle" fill="#fda4af" '
        f'font-size="8.5">el &gt; +38° (Zenith)</text>'
    )
    parts.append(
        f'<text x="{cx:.1f}" y="{cy + r_m5 + 22:.1f}" text-anchor="middle" fill="#c084fc" '
        f'font-size="9">Nadir / Base Blind Zone (el &lt; -5°)</text>'
    )

    # Plot 18 train cameras only
    color_map = {
        "whole": "#3b82f6",
        "closeup_train": "#22c55e",
    }
    for v in views_info:
        x, y = polar_xy(v["azimuth_deg"], v["elevation_deg"])
        col = color_map.get(v["group"], "#e2e8f0")
        r_dot = 5.6 if v["is_closeup"] else 5.2
        stroke = "#0f172a"
        tip = (
            f"#{v['index']} {v['name']} | {v['group']} | "
            f"az={v['azimuth_deg']}° el={v['elevation_deg']}° | "
            f"alpha IoU={v['alpha_iou']:.4f}"
        )
        parts.append(
            f'<g class="polar-cam" data-view-index="{v["index"]}" style="cursor:pointer" '
            f'onclick="window.__INPUT_INSPECTOR__ && window.__INPUT_INSPECTOR__.focusView({v["index"]})">'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r_dot:.1f}" fill="{col}" '
            f'stroke="{stroke}" stroke-width="1.4"/>'
            f'<title>{html_lib.escape(tip)}</title></g>'
        )

    parts.append("</svg>")
    return "".join(parts)


def build_opacity_histogram_svg(come_opac: np.ndarray, min_opac: float = 0.08) -> str:
    """Build single-series SVG histogram of `s3_01_come_splats.npz` opacity with `min_opac=0.08` gate."""
    bins = np.linspace(0.0, 1.0, 21)
    h_come, _ = np.histogram(np.clip(come_opac, 0.0, 1.0), bins=bins)
    f_come = h_come.astype(np.float64) / max(len(come_opac), 1)
    ymax = max(float(f_come.max()), 0.1)
    ymax_ceil = math.ceil(ymax * 10.0) / 10.0

    W, H = 480, 210
    ml, mr, mt, mb = 44, 14, 18, 34
    pw, ph = W - ml - mr, H - mt - mb
    nb = len(h_come)
    step = pw / nb

    parts = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" height="100%" '
        f'role="img" aria-label="CoMe-Lite Opacity Distribution with s3_02 min_opac=0.08 threshold">'
    ]

    # Grid lines
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yv = ymax_ceil * frac
        py = mt + ph * (1.0 - frac)
        parts.append(
            f'<line x1="{ml}" y1="{py:.1f}" x2="{W - mr}" y2="{py:.1f}" '
            f'stroke="#1e293b" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{ml - 6}" y="{py + 3.5:.1f}" text-anchor="end" fill="#64748b" '
            f'font-size="9.5" font-family="ui-monospace,Consolas,monospace">{yv * 100:.0f}%</text>'
        )

    # Bars (culled < min_opac in red/slate, active >= min_opac in green)
    bw = step * 0.78
    for i in range(nb):
        x0 = ml + i * step + step * 0.11
        h2 = (f_come[i] / ymax_ceil) * ph
        y2 = mt + ph - h2
        b0, b1 = bins[i], bins[i + 1]
        is_culled = b1 <= min_opac + 1e-6
        fill_col = "#ef4444" if is_culled else "#22c55e"
        tag = "CULLED (< 0.08)" if is_culled else "ACTIVE (>= 0.08)"
        parts.append(
            f'<rect x="{x0:.1f}" y="{y2:.1f}" width="{bw:.1f}" height="{max(h2, 1.0):.1f}" '
            f'fill="{fill_col}" opacity="0.90" rx="1.5">'
            f'<title>CoMe-Lite [{b0:.2f}, {b1:.2f}] {tag}: {h_come[i]:,} ({f_come[i]*100:.2f}%)</title></rect>'
        )

    # Vertical dashed line at min_opac = 0.08
    x_thr = ml + min_opac * pw
    parts.append(
        f'<line x1="{x_thr:.1f}" y1="{mt}" x2="{x_thr:.1f}" y2="{mt + ph}" '
        f'stroke="#facc15" stroke-width="1.5" stroke-dasharray="4 3"/>'
    )
    parts.append(
        f'<text x="{x_thr + 4:.1f}" y="{mt + 12}" fill="#facc15" '
        f'font-size="9.5" font-family="ui-monospace,Consolas,monospace">min_opac={min_opac:.2f}</text>'
    )

    # X axis ticks
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        px = ml + tick * pw
        parts.append(
            f'<text x="{px:.1f}" y="{H - 12}" text-anchor="middle" fill="#94a3b8" '
            f'font-size="9.5" font-family="ui-monospace,Consolas,monospace">{tick:.1f}</text>'
        )
    parts.append(
        f'<text x="{ml + pw / 2:.1f}" y="{H - 1}" text-anchor="middle" fill="#64748b" '
        f'font-size="9.5">s3_01_come_splats Opacity (0.0 &rarr; 1.0)</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Manifest & Matrix Helpers
# ---------------------------------------------------------------------------


def fmt_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024.0:.1f} KB"
    return f"{n / (1024.0 * 1024.0):.2f} MB"


def build_manifest_rows(
    n_come_splats: int,
    n_active_splats: int,
    n_train: int,
    base_clip_z: float,
) -> list[dict[str, str]]:
    files = [
        (
            "CoMe-Lite 3DGS NPZ (DÙNG TRỰC TIẾP)",
            COME_NPZ_PATH,
            f"{n_come_splats:,} splats ({n_active_splats:,} active >= 0.08): xyz, scales, quats, opac, normals, conf_tilde",
            "Primary geometry input to s3_02 (MT) & s3_03 (DCA) — rgb_sh0 ignored",
        ),
        (
            "Train 18-View Metadata + GT Alpha (DÙNG TRỰC TIẾP)",
            TRAIN_META_PATH,
            f"{n_train} views (12 whole 512² + 6 closeup 768²): w2c_colmap_R/t, K, alpha channel only",
            "Alpha-Hull Carving (s3_02) + Depth rendering poses + Silhouette audit (s3_03)",
        ),
        (
            "s3_02 Extraction Summary JSON (DÙNG TRỰC TIẾP)",
            S3_02_SUMMARY_PATH,
            f"base_clip_z={base_clip_z:.5f}, 134,020 Delaunay verts, 890,949 tets, 45,237 carved",
            "Stage 3.1 Solid CoMe-Depth MT parameters & topology stats",
        ),
        (
            "2D RGB Channels (BỊ BỎ QUA ở s3_02/s3_03)",
            TRAIN_META_PATH.parent / "images",
            "3 RGB color channels across 18 PNGs",
            "IGNORED by s3_02 MT & s3_03/v4_02 geometry (only baked later in s3_04)",
        ),
        (
            "Holdout 2 Views (BỊ BỎ QUA ở s3_02/s3_03)",
            HOLDOUT_META_PATH,
            "2 holdout views (close_03, close_07, 768²)",
            "Eval-only holdout benchmark — NOT fed into mesh generation",
        ),
        (
            "Raw Stage 2 3DGS PLY (BỊ BỎ QUA ở s3_02/s3_03)",
            RAW_PLY_PATH,
            "28,486 splats prior to CoMe-Lite compaction",
            "Already superseded by s3_01_come_splats.npz before mesh extraction",
        ),
    ]
    rows: list[dict[str, str]] = []
    for label, path, count_desc, role in files:
        size_b = path.stat().st_size if path.is_file() else 0
        rows.append(
            {
                "label": label,
                "path": str(path).replace("\\", "/"),
                "size_hr": fmt_bytes(size_b) if size_b > 0 else "dir",
                "size_bytes": f"{size_b:,}" if size_b > 0 else "N/A",
                "counts": count_desc,
                "role": role,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# HTML Template Assembly
# ---------------------------------------------------------------------------


def build_html_document(
    payload: dict[str, Any],
    polar_svg: str,
    opac_hist_svg: str,
    s3_01_summary: dict[str, Any],
    s3_02_summary: dict[str, Any],
    manifest_rows: list[dict[str, str]],
) -> str:
    """Assemble the complete, 100% offline self-contained HTML inspector."""
    payload_json = json.dumps(payload, separators=(",", ":"))

    aft_sp = s3_01_summary["after"]["splats"]
    mt_s = s3_02_summary["mt"]
    mt_samp = mt_s["sampling_stats"]
    mt_carve = mt_s["carve_stats"]
    base_clip_z = float(s3_02_summary.get("base_clip_z", 0.03324))

    metrics_rows_html = f"""
      <tr><td>CoMe-Lite Splats (Total / Active &ge; {mt_s['min_opac']:.2f})</td><td>{aft_sp['n_splats']:,}</td><td>{mt_samp['n_active_splats']:,}</td><td class="pos">-{aft_sp['n_splats'] - mt_samp['n_active_splats']:,} culled</td></tr>
      <tr><td>Median Opacity (s3_01_come_splats)</td><td>{aft_sp['op_med']:.4f}</td><td>&ge; {mt_s['min_opac']:.2f}</td><td class="pos">{aft_sp['frac_op_ge_08']*100:.1f}% &ge; 0.8</td></tr>
      <tr><td>Adaptive Delaunay Vertices / Tets</td><td>{mt_samp['total_delaunay_vertices']:,} V</td><td>{mt_s['n_tetrahedra']:,} T</td><td class="pos">cell={mt_samp['spatial_hash_cell']:.5f}</td></tr>
      <tr><td>Alpha-Hull Carved Verts (18 Train Views)</td><td>{mt_carve['delaunay_verts_evaluated']:,} eval</td><td>{mt_carve['delaunay_verts_carved']:,} carved</td><td class="warn">whole={mt_carve['delaunay_verts_carved_by_whole']:,} / close={mt_carve['delaunay_verts_carved_by_closeup']:,}</td></tr>
      <tr><td>Empty-Space Scaffold Grid</td><td>{mt_samp['scaffold_grid_shape'][0]}&times;{mt_samp['scaffold_grid_shape'][1]}&times;{mt_samp['scaffold_grid_shape'][2]}</td><td>{mt_samp['scaffold_grid_carved']:,} carved</td><td class="pos">{mt_samp['base_steiner_pts']:,} base Steiner pts</td></tr>
      <tr><td>Base Clip Plane (z_base)</td><td>Z-up z = {base_clip_z:.5f}</td><td>Y-up y = {base_clip_z:.5f}</td><td class="pos">Flat trunk cap</td></tr>
      <tr><td>Raw MT Mesh Output (s3_02)</td><td>{mt_s['V']:,} V</td><td>{mt_s['F']:,} F</td><td class="warn">open={mt_s['open_edges']} / genus={mt_s['genus_est']:.0f}</td></tr>
      <tr><td>2D RGB / rgb_sh0 Used in Mesh Geometry</td><td>0 / 18 views</td><td>0 / {aft_sp['n_splats']:,} splats</td><td class="warn">0% RGB (Alpha + Depth only)</td></tr>
    """

    manifest_rows_html = "\n".join(
        f"""<tr>
          <td><strong>{html_lib.escape(r['label'])}</strong></td>
          <td class="mono path-cell">{html_lib.escape(r['path'])}</td>
          <td class="mono">{html_lib.escape(r['size_hr'])} <span class="muted">({html_lib.escape(r['size_bytes'])})</span></td>
          <td>{html_lib.escape(r['counts'])}</td>
          <td>{html_lib.escape(r['role'])}</td>
        </tr>"""
        for r in manifest_rows
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Đầu vào THẬT bước tạo Mesh (s3_02 / s3_03) — Simple Japanese Tree</title>
<style>
  :root {{
    --bg: #0b0f17;
    --panel: #121826;
    --panel2: #172033;
    --border: #243047;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --blue: #3b82f6;
    --green: #22c55e;
    --orange: #f97316;
    --red: #ef4444;
    --yellow: #facc15;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    line-height: 1.45;
  }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", monospace; }}
  .muted {{ color: var(--muted); }}
  .pos {{ color: #4ade80; font-weight: 600; }}
  .warn {{ color: #fb923c; font-weight: 600; }}

  header {{
    position: sticky; top: 0; z-index: 40;
    background: rgba(11, 15, 23, 0.92);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 12px 20px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
  }}
  .title-block h1 {{ margin: 0; font-size: 1.08rem; font-weight: 700; letter-spacing: 0.01em; }}
  .title-block .sub {{ font-size: 0.78rem; color: var(--muted); }}
  .nav-links {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .nav-links a {{
    color: var(--text); text-decoration: none; font-size: 0.78rem;
    padding: 5px 10px; border-radius: 6px;
    background: var(--panel); border: 1px solid var(--border);
  }}
  .nav-links a:hover {{ border-color: var(--accent); color: var(--accent); }}

  main {{ max-width: 1480px; margin: 0 auto; padding: 16px 20px 48px; display: flex; flex-direction: column; gap: 22px; }}

  .kpi-strip {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px;
  }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 14px;
  }}
  .kpi .k-label {{ font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .k-val {{ font-size: 1.15rem; font-weight: 700; margin-top: 2px; }}
  .kpi .k-sub {{ font-size: 0.73rem; color: var(--muted); }}

  section.card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    overflow: hidden;
  }}
  .sec-head {{
    padding: 12px 16px; border-bottom: 1px solid var(--border);
    background: var(--panel2);
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
  }}
  .sec-head h2 {{ margin: 0; font-size: 0.96rem; font-weight: 700; }}
  .sec-head .sec-sub {{ font-size: 0.78rem; color: var(--muted); }}
  .sec-body {{ padding: 14px 16px; }}

  /* Section 1: 3D Viewer */
  .viewer-toolbar {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    margin-bottom: 10px;
  }}
  .btn-group {{ display: inline-flex; flex-wrap: wrap; gap: 4px; background: #0c1220; padding: 4px; border-radius: 8px; border: 1px solid var(--border); }}
  button.btn {{
    background: transparent; color: var(--muted); border: 1px solid transparent;
    border-radius: 6px; padding: 5px 10px; font-size: 0.78rem; font-weight: 600;
    cursor: pointer; transition: all 0.12s ease;
  }}
  button.btn:hover {{ color: var(--text); background: #1e293b; }}
  button.btn.active {{ background: #1d4ed8; color: #ffffff; border-color: #3b82f6; }}
  button.btn.toggle.active {{ background: #0f766e; border-color: #14b8a6; color: #f0fdfa; }}
  select.ctrl-select {{
    background: #0c1220; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 8px; font-size: 0.78rem;
  }}

  .canvas-wrap {{
    position: relative; width: 100%; height: 560px;
    background: #080c14; border: 1px solid var(--border); border-radius: 10px; overflow: hidden;
  }}
  #glcanvas {{ width: 100%; height: 100%; display: block; cursor: grab; }}
  #glcanvas:active {{ cursor: grabbing; }}
  .hud-overlay {{
    position: absolute; top: 10px; left: 10px; pointer-events: none;
    background: rgba(11, 15, 23, 0.80); border: 1px solid rgba(51, 65, 85, 0.85);
    border-radius: 8px; padding: 8px 10px; font-size: 0.74rem; color: #cbd5e1;
    display: flex; flex-direction: column; gap: 2px;
  }}
  .hud-legend {{
    position: absolute; bottom: 10px; left: 10px; pointer-events: none;
    background: rgba(11, 15, 23, 0.80); border: 1px solid rgba(51, 65, 85, 0.85);
    border-radius: 8px; padding: 6px 10px; font-size: 0.72rem;
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center;
  }}
  .swatch {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }}
  .hud-help {{
    position: absolute; bottom: 10px; right: 10px; pointer-events: none;
    background: rgba(11, 15, 23, 0.75); border: 1px solid rgba(51, 65, 85, 0.7);
    border-radius: 6px; padding: 4px 8px; font-size: 0.70rem; color: var(--muted);
  }}

  /* Section 2: Gallery */
  .gallery-controls {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    margin-bottom: 12px;
  }}
  #viewGallery {{
    display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 12px;
  }}
  #viewGallery.channel-split {{
    grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
  }}
  .v-card {{
    background: #0e1422; border: 1px solid var(--border); border-radius: 10px;
    overflow: hidden; display: flex; flex-direction: column; transition: border-color 0.14s ease;
  }}
  .v-card:hover {{ border-color: var(--accent); }}
  .v-card.active-view {{ border-color: var(--yellow); box-shadow: 0 0 0 1px var(--yellow); }}
  .v-thumb-wrap {{ position: relative; background: #080c14; cursor: pointer; }}
  .v-thumb-wrap img {{ width: 100%; height: auto; display: block; }}
  .v-badge {{
    position: absolute; top: 6px; left: 6px; padding: 2px 6px; border-radius: 4px;
    font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em;
  }}
  .v-badge.whole {{ background: rgba(59, 130, 246, 0.9); color: #fff; }}
  .v-badge.closeup_train {{ background: rgba(34, 197, 94, 0.9); color: #052e16; }}
  .v-badge.holdout {{ background: rgba(249, 115, 22, 0.92); color: #fff; }}
  .v-res {{
    position: absolute; top: 6px; right: 6px; padding: 2px 6px; border-radius: 4px;
    font-size: 0.68rem; background: rgba(11, 15, 23, 0.82); color: #cbd5e1;
  }}
  .v-meta {{ padding: 8px 10px; display: flex; flex-direction: column; gap: 4px; font-size: 0.74rem; }}
  .v-name {{ font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .v-stats {{ display: flex; flex-wrap: wrap; gap: 6px; color: var(--muted); font-size: 0.71rem; }}
  .v-actions {{ display: flex; gap: 6px; margin-top: 4px; }}
  .v-actions button {{
    flex: 1; padding: 4px 6px; font-size: 0.72rem; border-radius: 5px;
    border: 1px solid var(--border); background: var(--panel2); color: var(--text); cursor: pointer;
  }}
  .v-actions button:hover {{ border-color: var(--accent); color: var(--accent); }}

  /* Section 3: Polar Plot & Metrics */
  .analytics-grid {{
    display: grid; grid-template-columns: minmax(320px, 440px) 1fr; gap: 18px; align-items: start;
  }}
  @media (max-width: 960px) {{
    .analytics-grid {{ grid-template-columns: 1fr; }}
  }}
  #polarPlot {{
    background: #0c1220; border: 1px solid var(--border); border-radius: 10px; padding: 10px;
  }}
  .chart-box {{
    background: #0c1220; border: 1px solid var(--border); border-radius: 10px; padding: 12px;
    margin-bottom: 14px;
  }}
  .chart-title {{ font-size: 0.82rem; font-weight: 700; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }}

  /* Tables */
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.78rem; }}
  th, td {{ padding: 7px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: middle; }}
  th {{ background: #0e1525; color: #cbd5e1; font-weight: 700; font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.03em; }}
  tr:hover td {{ background: rgba(30, 41, 59, 0.35); }}
  .path-cell {{ max-width: 420px; word-break: break-all; font-size: 0.72rem; color: #93c5fd; }}
  .pill {{
    display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 0.70rem; font-weight: 700;
  }}
  .pill.used {{ background: rgba(34, 197, 94, 0.16); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.4); }}
  .pill.unused {{ background: rgba(239, 68, 68, 0.14); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.42); }}
  .pill.eval {{ background: rgba(249, 115, 22, 0.16); color: #fdba74; border: 1px solid rgba(249, 115, 22, 0.4); }}
  .callout-banner {{
    background: rgba(239, 68, 68, 0.10); border: 1px solid rgba(239, 68, 68, 0.38);
    border-radius: 8px; padding: 10px 14px; margin-bottom: 12px; font-size: 0.80rem;
  }}

  /* Lightbox */
  #viewLightbox {{
    position: fixed; inset: 0; z-index: 100;
    background: rgba(5, 8, 15, 0.86); backdrop-filter: blur(6px);
    display: none; align-items: center; justify-content: center; padding: 18px;
  }}
  #viewLightbox.open {{ display: flex; }}
  .lb-dialog {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    max-width: 1040px; width: 100%; max-height: 92vh; overflow-y: auto;
    display: flex; flex-direction: column;
  }}
  .lb-head {{
    padding: 12px 16px; border-bottom: 1px solid var(--border); background: var(--panel2);
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
  }}
  .lb-body {{ padding: 14px 16px; display: flex; flex-direction: column; gap: 12px; }}
  .lb-img-wrap {{
    background: #080c14; border: 1px solid var(--border); border-radius: 8px;
    padding: 8px; text-align: center;
  }}
  .lb-img-wrap img {{ max-width: 100%; max-height: 56vh; border-radius: 4px; }}
  .lb-meta-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 8px;
  }}
  .lb-kv {{
    background: #0c1220; border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px;
    font-size: 0.74rem;
  }}
  .lb-kv .k {{ color: var(--muted); font-size: 0.68rem; text-transform: uppercase; }}
  .lb-kv .v {{ font-weight: 600; margin-top: 2px; }}
</style>
</head>
<body>
<header>
  <div class="title-block">
    <h1>Đầu vào THẬT của bước tạo Mesh (<code>s3_02</code> MT + <code>s3_03</code> DCA) &mdash; Simple Japanese Tree</h1>
    <div class="sub">0% ảnh 2D RGB &bull; 0% màu splat (<code>rgb_sh0</code>) &bull; Chỉ 18 góc train (GT Alpha + CoMe Depth + Geometry/Normal/Conf 3DGS)</div>
  </div>
  <nav class="nav-links">
    <a href="#sec-3d">1. 3D Geometry Splats &amp; 18 Cameras</a>
    <a href="#sec-gallery">2. 18-View Alpha &amp; Depth Gallery</a>
    <a href="#sec-analytics">3. Polar Plot &amp; MT Stats</a>
    <a href="#sec-matrix">4. Input Matrix &amp; Manifest</a>
  </nav>
</header>

<main>
  <div class="callout-banner" style="margin-bottom:0;">
    <strong>Đầu vào THẬT của bước tạo Mesh (<code>s3_02</code> MT + <code>s3_03</code> DCA) &mdash; 0% ảnh 2D RGB, 0% màu splat (<code>rgb_sh0</code>), 18 góc train:</strong>
    Trang này hiển thị chính xác những gì thuật toán đúc lưới <code>s3_02</code> và làm phẳng <code>s3_03</code> thực sự nhìn thấy:
    chỉ có <strong>18.970 / 19.211 đốm CoMe-Lite</strong> (tọa độ, hiệp phương sai, opacity, normal, confidence),
    <strong>18 mặt nạ đen trắng GT Alpha</strong> (+ viền nở 3&times;3 để cắt Alpha-Hull) và <strong>18 bản đồ độ sâu CoMe Depth + Pred Alpha</strong>.
    Hoàn toàn <strong>không có ảnh màu 2D RGB</strong> hay <strong>màu đốm</strong> tham gia tạo hình học.
  </div>

  <div class="kpi-strip">
    <div class="kpi"><div class="k-label">Active Splats (s3_02 &ge; 0.08)</div><div class="k-val mono">{mt_samp['n_active_splats']:,} / {aft_sp['n_splats']:,}</div><div class="k-sub">op_med={aft_sp['op_med']:.4f} &bull; culled {aft_sp['n_splats']-mt_samp['n_active_splats']:,}</div></div>
    <div class="kpi"><div class="k-label">Train Views (No Holdout)</div><div class="k-val mono">18 Train Views</div><div class="k-sub">12 whole 512&sup2; + 6 closeup 768&sup2;</div></div>
    <div class="kpi"><div class="k-label">2D Color Used in Mesh</div><div class="k-val mono warn">0% RGB</div><div class="k-sub">GT Alpha (Hull) + CoMe Depth only</div></div>
    <div class="kpi"><div class="k-label">Delaunay / Alpha-Hull</div><div class="k-val mono">{mt_s['n_tetrahedra']:,} Tets</div><div class="k-sub">{mt_carve['delaunay_verts_carved']:,} / {mt_carve['delaunay_verts_evaluated']:,} verts carved</div></div>
    <div class="kpi"><div class="k-label">Base Clip Plane (z_base)</div><div class="k-val mono">y = {base_clip_z:.5f}</div><div class="k-sub">{mt_samp['base_steiner_pts']:,} base Steiner pts</div></div>
    <div class="kpi"><div class="k-label">Raw MT Topology</div><div class="k-val mono warn">Genus {mt_s['genus_est']:.0f}</div><div class="k-sub">{mt_s['F']:,} tris &bull; open={mt_s['open_edges']}</div></div>
  </div>

  <!-- SECTION 1: 3D WEBGL 2.0 INSPECTOR -->
  <section id="sec-3d" class="card">
    <div class="sec-head">
      <div>
        <h2>1. Interactive 3D Geometry-Only Splat, 18-Camera Frustum &amp; z_base Inspector</h2>
        <div class="sec-sub">WebGL 2.0 Instanced 2D EWA Gaussian Splatting &bull; Clay / Opacity / Normals / Conf ONLY (0% rgb_sh0) &bull; Z-up &rarr; Y-up [x, z, -y]</div>
      </div>
    </div>
    <div class="sec-body">
      <div class="viewer-toolbar">
        <div class="btn-group" id="modeButtons">
          <button class="btn active" data-mode="come_clay">CoMe Clay ({mt_samp['n_active_splats']:,})</button>
          <button class="btn" data-mode="come_opacity">CoMe Opacity ({aft_sp['n_splats']:,})</button>
          <button class="btn" data-mode="come_normal">CoMe Normals ({aft_sp['n_splats']:,})</button>
          <button class="btn" data-mode="come_conf">CoMe Conf ({aft_sp['n_splats']:,})</button>
        </div>
        <div class="btn-group">
          <button class="btn toggle active" id="btnToggleCameras">Cameras: ON</button>
          <button class="btn toggle active" id="btnToggleBasePlane">z_base Plane: ON</button>
          <button class="btn" id="btnResetCam">Reset Orbit</button>
        </div>
        <select id="viewSelect" class="ctrl-select" title="Snap camera to view"></select>
      </div>

      <div class="canvas-wrap">
        <canvas id="glcanvas"></canvas>
        <div class="hud-overlay mono" id="hudStats">
          <div id="hudMode">Mode: come_clay | Splats: {mt_samp['n_active_splats']:,}</div>
          <div id="hudFps">FPS: -- | GL Err: 0</div>
          <div id="hudActiveView">View: Free Orbit</div>
        </div>
        <div class="hud-legend">
          <span><i class="swatch" style="background:#3b82f6"></i>Whole Train (12)</span>
          <span><i class="swatch" style="background:#22c55e"></i>Closeup Train (6)</span>
          <span><i class="swatch" style="background:#14b8a6"></i>z_base = {base_clip_z:.5f}</span>
          <span><i class="swatch" style="background:#facc15"></i>Focused View</span>
        </div>
        <div class="hud-help">Left-drag: Orbit &bull; Right/Shift-drag: Pan &bull; Wheel: Zoom &bull; Dbl-click: Reset</div>
      </div>
    </div>
  </section>

  <!-- SECTION 2: 18-VIEW GEOMETRY INPUT GALLERY -->
  <section id="sec-gallery" class="card">
    <div class="sec-head">
      <div>
        <h2>2. 18-View Real Geometry Input Gallery (GT Alpha, Pred Alpha, CoMe Depth, Split)</h2>
        <div class="sec-sub">ZERO 2D RGB pixels &bull; Green rim on GT Alpha = 3&times;3 dilated Alpha-Hull carve border &bull; Click any card for Lightbox or &ldquo;Focus 3D&rdquo;</div>
      </div>
    </div>
    <div class="sec-body">
      <div class="gallery-controls">
        <div class="btn-group" id="channelButtons">
          <button class="btn active" data-channel="split">Split (GT Alpha | Pred Alpha | Depth)</button>
          <button class="btn" data-channel="alpha">GT Alpha (Hull)</button>
          <button class="btn" data-channel="pred_alpha">Pred Alpha (3DGS)</button>
          <button class="btn" data-channel="depth">CoMe Depth (Turbo)</button>
        </div>
        <div class="btn-group" id="filterButtons">
          <button class="btn active" data-filter="all">All (18)</button>
          <button class="btn" data-filter="whole">Whole Train (12)</button>
          <button class="btn" data-filter="closeup_train">Closeup Train (6)</button>
        </div>
      </div>
      <div id="viewGallery"></div>
    </div>
  </section>

  <!-- SECTION 3: POLAR PLOT & MT GEOMETRY METRICS -->
  <section id="sec-analytics" class="card">
    <div class="sec-head">
      <div>
        <h2>3. 18-Train Camera Coverage Polar Plot &amp; Opacity / MT Extraction Stats</h2>
        <div class="sec-sub">Angular coverage across the 18 train views (zenith &gt; +38&deg; &amp; nadir &lt; -5&deg; blind spots) + s3_02 min_opac=0.08 gate</div>
      </div>
    </div>
    <div class="sec-body">
      <div class="analytics-grid">
        <div>
          <div id="polarPlot">{polar_svg}</div>
          <div style="display:flex;flex-wrap:wrap;gap:12px;margin-top:8px;font-size:0.75rem;color:var(--muted);">
            <span><i class="swatch" style="background:#3b82f6"></i>Whole Train (12)</span>
            <span><i class="swatch" style="background:#22c55e"></i>Closeup Train (6)</span>
            <span>Click any dot to focus 3D</span>
          </div>
        </div>
        <div>
          <div class="chart-box">
            <div class="chart-title">
              <span>s3_01_come_splats Opacity vs s3_02 Gate (min_opac = {mt_s['min_opac']:.2f})</span>
              <span style="font-size:0.72rem;font-weight:500;">
                <i class="swatch" style="background:#22c55e"></i>Active ({mt_samp['n_active_splats']:,})
                &nbsp;&nbsp;<i class="swatch" style="background:#ef4444"></i>Culled ({aft_sp['n_splats'] - mt_samp['n_active_splats']:,})
              </span>
            </div>
            {opac_hist_svg}
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr><th>s3_02 Extraction Parameter / Stat</th><th>Input / Source</th><th>Observed Value</th><th>Notes</th></tr>
              </thead>
              <tbody>
                {metrics_rows_html}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- SECTION 4: INPUT-USAGE MATRIX & MANIFEST -->
  <section id="sec-matrix" class="card">
    <div class="sec-head">
      <div>
        <h2>4. Stage 3 Input-Usage Matrix &amp; File Manifest (Dùng trực tiếp vs Bị bỏ qua)</h2>
        <div class="sec-sub">Exact provenance showing what s3_02 / s3_03 actually read vs what is ignored during mesh geometry creation</div>
      </div>
    </div>
    <div class="sec-body" id="inputMatrix">
      <div class="callout-banner">
        <strong>Giải thích nguyên nhân trực tiếp:</strong> Bước <code>s3_02</code> (Solid CoMe-Depth MT), <code>s3_03</code> (Paper-3 DCA Clay)
        và <code>v4_02</code> (Planar Upgrade) <strong>KHÔNG đọc 3 kênh màu 2D RGB</strong> và cũng <strong>KHÔNG dùng màu đốm <code>rgb_sh0</code></strong>.
        Hình học mesh được đúc hoàn toàn từ trường 3DGS hình học (<code>18.970</code> đốm active) + <code>18</code> mặt nạ trắng/đen <strong>GT Alpha</strong> + <code>18</code> bản đồ <strong>CoMe Depth</strong>.
        2 góc holdout (<code>close_03</code>, <code>close_07</code>) và <code>polished_denoised.ply</code> cũng không đưa vào <code>s3_02</code>.
      </div>

      <h3 style="margin:6px 0 8px;font-size:0.86rem;">Phân tách Đầu vào: Dùng trực tiếp ở s3_02 / s3_03 vs Bị bỏ qua</h3>
      <div class="table-wrap" style="margin-bottom:18px;">
        <table>
          <thead>
            <tr>
              <th>Stage 3 Step</th>
              <th>3DGS Geometry / Normal</th>
              <th>CoMe Depth + Pred Alpha</th>
              <th>2D GT Alpha (18 Train)</th>
              <th>2D RGB / rgb_sh0</th>
              <th>Holdout 2 Views</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>s3_02 Solid CoMe-Depth MT</strong><br/><span class="muted">Đúc lưới tứ diện thích nghi + Alpha-Hull</span></td>
              <td><span class="pill used">DÙNG TRỰC TIẾP (18.970 active)</span></td>
              <td><span class="pill used">DÙNG TRỰC TIẾP (18 depth)</span></td>
              <td><span class="pill used">DÙNG TRỰC TIẾP (Alpha-Hull)</span></td>
              <td><span class="pill unused">BỊ BỎ QUA (0% RGB)</span></td>
              <td><span class="pill unused">BỊ BỎ QUA</span></td>
            </tr>
            <tr>
              <td><strong>s3_03 Paper-3 DCA Clay</strong><br/><span class="muted">Làm phẳng giữ cạnh sắc theo pháp tuyến</span></td>
              <td><span class="pill used">DÙNG TRỰC TIẾP (normals/conf)</span></td>
              <td><span class="pill used">DÙNG TRỰC TIẾP (Depth anchor)</span></td>
              <td><span class="pill used">DÙNG TRỰC TIẾP (Silhouette)</span></td>
              <td><span class="pill unused">BỊ BỎ QUA (0% RGB)</span></td>
              <td><span class="pill eval">CHỈ ĐỂ ĐO (Eval)</span></td>
            </tr>
            <tr>
              <td><strong>v4_02 Planar Upgrade</strong><br/><span class="muted">VSA / QEF / QEM làm phẳng toàn cục</span></td>
              <td><span class="pill used">DÙNG TRỰC TIẾP (normals/conf)</span></td>
              <td><span class="pill used">DÙNG TRỰC TIẾP (Depth gate)</span></td>
              <td><span class="pill used">DÙNG TRỰC TIẾP (Silhouette)</span></td>
              <td><span class="pill unused">BỊ BỎ QUA (0% RGB)</span></td>
              <td><span class="pill eval">CHỈ ĐỂ ĐO (Eval)</span></td>
            </tr>
            <tr>
              <td><strong>s3_01 CoMe-Lite</strong> <span class="muted">(Bước trước)</span><br/><span class="muted">Nén đốm 28.486 &rarr; 19.211</span></td>
              <td><span class="pill used">TẠO ĐẦU VÀO CHO s3_02</span></td>
              <td><span class="pill used">DÙNG (Dn/Dist loss)</span></td>
              <td><span class="pill used">DÙNG (18 train)</span></td>
              <td><span class="pill used">DÙNG (tối ưu 3DGS)</span></td>
              <td><span class="pill eval">CHỈ ĐỂ ĐO (Eval)</span></td>
            </tr>
            <tr>
              <td><strong>s3_04 Anti-Bleed 2K Bake</strong> <span class="muted">(Bước sau)</span><br/><span class="muted">Tô màu texture lên mesh đã cố định</span></td>
              <td><span class="pill unused">BỊ BỎ QUA (Không đọc splat RGB)</span></td>
              <td><span class="pill used">DÙNG (Z-test che khuất)</span></td>
              <td><span class="pill used">DÙNG (18 train mask)</span></td>
              <td><span class="pill used">DÙNG (chỉ để tô màu)</span></td>
              <td><span class="pill eval">CHỈ ĐỂ ĐO (Eval)</span></td>
            </tr>
          </tbody>
        </table>
      </div>

      <h3 style="margin:6px 0 8px;font-size:0.86rem;">File Manifest (Dùng trực tiếp vs Bị bỏ qua ở bước tạo Mesh)</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>Artifact</th><th>Exact Path</th><th>Size</th><th>Counts / Metadata</th><th>Pipeline Role</th></tr>
          </thead>
          <tbody>
            {manifest_rows_html}
          </tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<!-- LIGHTBOX MODAL -->
<div id="viewLightbox" role="dialog" aria-modal="true" aria-hidden="true">
  <div class="lb-dialog">
    <div class="lb-head">
      <div>
        <strong id="lbTitle" class="mono">View</strong>
        <span id="lbSub" class="muted" style="font-size:0.76rem;margin-left:8px;"></span>
      </div>
      <div style="display:flex;gap:6px;align-items:center;">
        <button class="btn" id="lbPrev">&larr; Prev</button>
        <button class="btn" id="lbNext">Next &rarr;</button>
        <button class="btn active" id="lbFocus3d">Focus in 3D</button>
        <button class="btn" id="lbClose">Close &times;</button>
      </div>
    </div>
    <div class="lb-body">
      <div class="btn-group" id="lbChannelTabs" style="align-self:flex-start;">
        <button class="btn active" data-lb-ch="split">Split (GT Alpha | Pred Alpha | Depth)</button>
        <button class="btn" data-lb-ch="alpha">GT Alpha (Hull)</button>
        <button class="btn" data-lb-ch="pred_alpha">Pred Alpha (3DGS)</button>
        <button class="btn" data-lb-ch="depth">CoMe Depth</button>
      </div>
      <div class="lb-img-wrap"><img id="lbImg" alt="View Preview"/></div>
      <div class="lb-meta-grid" id="lbMetaGrid"></div>
    </div>
  </div>
</div>

<script id="inspector-data" type="application/json">{payload_json}</script>
<script>
(() => {{
  "use strict";

  const DATA = JSON.parse(document.getElementById("inspector-data").textContent);

  // -------------------------------------------------------------------------
  // Base64 -> TypedArray decoders
  // -------------------------------------------------------------------------
  function b64ToBytes(b64) {{
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }}
  function b64ToFloat32(b64) {{
    const bytes = b64ToBytes(b64);
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 2);
  }}
  function u8RgbToFloat32(u8) {{
    const out = new Float32Array(u8.length);
    const inv = 1.0 / 255.0;
    for (let i = 0; i < u8.length; i++) out[i] = u8[i] * inv;
    return out;
  }}
  function u8OpacToFloat32(u8, floorVal) {{
    const out = new Float32Array(u8.length);
    const inv = 1.0 / 255.0;
    for (let i = 0; i < u8.length; i++) {{
      const v = u8[i] * inv;
      out[i] = floorVal > 0 ? Math.max(v, floorVal) : v;
    }}
    return out;
  }}

  // Decode geometry-only splat clouds once into Float32Arrays for WebGL 2.0 float32 attributes (ZERO rgb_sh0)
  const comeCloud = {{
    count: DATA.come.count,
    pos: b64ToFloat32(DATA.come.pos_b64),
    covA: b64ToFloat32(DATA.come.covA_b64),
    covB: b64ToFloat32(DATA.come.covB_b64),
    opac: u8OpacToFloat32(b64ToBytes(DATA.come.opac_b64), 0.0),
    opacVis: u8OpacToFloat32(b64ToBytes(DATA.come.opac_b64), 0.25),
    normal: u8RgbToFloat32(b64ToBytes(DATA.come.normal_b64)),
    opacColor: u8RgbToFloat32(b64ToBytes(DATA.come.opac_color_b64)),
    confColor: u8RgbToFloat32(b64ToBytes(DATA.come.conf_color_b64)),
  }};
  const comeActiveCloud = {{
    count: DATA.come_active.count,
    pos: b64ToFloat32(DATA.come_active.pos_b64),
    covA: b64ToFloat32(DATA.come_active.covA_b64),
    covB: b64ToFloat32(DATA.come_active.covB_b64),
    clayColor: u8RgbToFloat32(b64ToBytes(DATA.come_active.clay_color_b64)),
    opac: u8OpacToFloat32(b64ToBytes(DATA.come_active.opac_b64), 0.0),
  }};

  const VIEWS = DATA.views;
  const TRAIN_COUNT = VIEWS.length;
  const HOLDOUT_COUNT = 0;
  const MAX_SPLATS = Math.max(comeCloud.count, comeActiveCloud.count);

  // -------------------------------------------------------------------------
  // State
  // -------------------------------------------------------------------------
  const state = {{
    mode: "come_clay",
    showCameras: true,
    showBasePlane: true,
    activeViewIndex: -1,
    galleryChannel: "split",
    galleryFilter: "all",
    lightboxIndex: -1,
    lightboxChannel: "split",
    glError: 0,
    fps: 0,
    canvasNonBlank: false,
    needsSort: true,
    needsRedraw: true,
  }};

  // -------------------------------------------------------------------------
  // Minimal 3D Math (Column-major 4x4 matrices)
  // -------------------------------------------------------------------------
  function sub3(a, b) {{ return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]; }}
  function add3(a, b) {{ return [a[0]+b[0], a[1]+b[1], a[2]+b[2]]; }}
  function scale3(a, s) {{ return [a[0]*s, a[1]*s, a[2]*s]; }}
  function dot3(a, b) {{ return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }}
  function cross3(a, b) {{
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  }}
  function norm3(a) {{
    const l = Math.hypot(a[0], a[1], a[2]) || 1e-8;
    return [a[0]/l, a[1]/l, a[2]/l];
  }}

  function mat4Perspective(fovyRad, aspect, near, far) {{
    const f = 1.0 / Math.tan(fovyRad * 0.5);
    const nf = 1.0 / (near - far);
    const out = new Float32Array(16);
    out[0] = f / aspect;
    out[5] = f;
    out[10] = (far + near) * nf;
    out[11] = -1.0;
    out[14] = (2.0 * far * near) * nf;
    return out;
  }}

  function mat4LookAt(eye, target, up) {{
    const z = norm3(sub3(eye, target));
    let x = cross3(up, z);
    if (Math.hypot(x[0], x[1], x[2]) < 1e-6) x = cross3([0, 0, 1], z);
    x = norm3(x);
    const y = cross3(z, x);
    const out = new Float32Array(16);
    out[0] = x[0]; out[1] = y[0]; out[2] = z[0]; out[3] = 0;
    out[4] = x[1]; out[5] = y[1]; out[6] = z[1]; out[7] = 0;
    out[8] = x[2]; out[9] = y[2]; out[10] = z[2]; out[11] = 0;
    out[12] = -dot3(x, eye);
    out[13] = -dot3(y, eye);
    out[14] = -dot3(z, eye);
    out[15] = 1;
    return out;
  }}

  // -------------------------------------------------------------------------
  // Orbit Camera
  // -------------------------------------------------------------------------
  const defaultTarget = DATA.scene.center_yup.slice();
  const defaultRadius = Math.max(DATA.scene.extent * 1.02, 4.5);
  const cam = {{
    target: defaultTarget.slice(),
    yaw: 0.65,
    pitch: 0.28,
    radius: defaultRadius,
    fovyDeg: 45.0,
    lastSortDir: [0, 0, 0],
    lastSortEye: [0, 0, 0],
  }};

  function getCameraEye() {{
    const cp = Math.cos(cam.pitch);
    return [
      cam.target[0] + cam.radius * cp * Math.sin(cam.yaw),
      cam.target[1] + cam.radius * Math.sin(cam.pitch),
      cam.target[2] + cam.radius * cp * Math.cos(cam.yaw),
    ];
  }}

  function resetOrbit() {{
    cam.target = defaultTarget.slice();
    cam.yaw = 0.65;
    cam.pitch = 0.28;
    cam.radius = defaultRadius;
    cam.fovyDeg = 45.0;
    state.activeViewIndex = -1;
    state.needsSort = true;
    state.needsRedraw = true;
    syncViewHighlight();
  }}

  // -------------------------------------------------------------------------
  // WebGL 2.0 Setup (#version 300 es, Edge D3D11 safe: highp float & highp int)
  // -------------------------------------------------------------------------
  const canvas = document.getElementById("glcanvas");
  const gl = canvas.getContext("webgl2", {{
    antialias: true,
    alpha: false,
    depth: true,
    preserveDrawingBuffer: true,
    powerPreference: "high-performance",
  }});

  if (!gl) {{
    document.getElementById("hudMode").textContent = "WebGL 2.0 unavailable in this browser.";
    return;
  }}

  function compileShader(type, src) {{
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {{
      console.error("Shader error:", gl.getShaderInfoLog(sh));
      gl.deleteShader(sh);
      return null;
    }}
    return sh;
  }}

  function createProgram(vsSrc, fsSrc) {{
    const vs = compileShader(gl.VERTEX_SHADER, vsSrc);
    const fs = compileShader(gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {{
      console.error("Program link error:", gl.getProgramInfoLog(prog));
      return null;
    }}
    return prog;
  }}

  const SPLAT_VS = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec2 a_quad;
layout(location = 1) in vec3 a_pos;
layout(location = 2) in vec3 a_covA;
layout(location = 3) in vec3 a_covB;
layout(location = 4) in vec3 a_color;
layout(location = 5) in float a_opacity;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec2 u_viewport;
uniform vec2 u_focal;
uniform vec2 u_tanFov;

out vec2 v_pos;
out vec3 v_color;
out float v_opacity;

void main() {{
  vec4 t = u_view * vec4(a_pos, 1.0);
  if (t.z >= -0.05 || a_opacity < 0.004) {{
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    v_pos = vec2(10.0);
    v_color = vec3(0.0);
    v_opacity = 0.0;
    return;
  }}

  float d = -t.z;
  float limx = 1.3 * u_tanFov.x;
  float limy = 1.3 * u_tanFov.y;
  float tx = clamp(t.x / d, -limx, limx) * d;
  float ty = clamp(t.y / d, -limy, limy) * d;

  float invZ = 1.0 / d;
  float invZ2 = invZ * invZ;

  // Column-major Jacobian J of perspective projection (x, y, z<0) -> pixel (u, v)
  mat3 J = mat3(
    u_focal.x * invZ, 0.0, 0.0,
    0.0, u_focal.y * invZ, 0.0,
    u_focal.x * tx * invZ2, u_focal.y * ty * invZ2, 0.0
  );

  mat3 W = mat3(u_view);
  mat3 T = J * W;
  mat3 Vrk = mat3(
    a_covA.x, a_covA.y, a_covA.z,
    a_covA.y, a_covB.x, a_covB.y,
    a_covA.z, a_covB.y, a_covB.z
  );
  mat3 cov2d = T * Vrk * transpose(T);

  float a = cov2d[0][0] + 0.3;
  float b = cov2d[0][1];
  float c = cov2d[1][1] + 0.3;

  float mid = 0.5 * (a + c);
  float disc = sqrt(max(0.01, 0.25 * (a - c) * (a - c) + b * b));
  float lambda1 = max(0.1, mid + disc);
  float lambda2 = max(0.1, mid - disc);

  vec2 eig1 = (abs(b) > 1e-6)
    ? normalize(vec2(b, lambda1 - a))
    : ((a >= c) ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
  vec2 eig2 = vec2(-eig1.y, eig1.x);

  float s1 = min(sqrt(lambda1), 360.0);
  float s2 = min(sqrt(lambda2), 360.0);

  vec2 q = a_quad * 3.0;
  vec2 pxOffset = eig1 * (q.x * s1) + eig2 * (q.y * s2);
  vec2 ndcOffset = pxOffset * (2.0 / u_viewport);

  vec4 clip = u_proj * t;
  vec3 ndc = clip.xyz / clip.w;
  gl_Position = vec4(ndc.xy + ndcOffset, ndc.z, 1.0);

  v_pos = q;
  v_color = a_color;
  v_opacity = a_opacity;
}}
`;

  const SPLAT_FS = `#version 300 es
precision highp float;
precision highp int;

in vec2 v_pos;
in vec3 v_color;
in float v_opacity;

out vec4 fragColor;

void main() {{
  float r2 = dot(v_pos, v_pos);
  if (r2 > 9.0) discard;
  float alpha = min(0.99, v_opacity * exp(-0.5 * r2));
  if (alpha < 0.004) discard;
  fragColor = vec4(v_color, alpha);
}}
`;

  const LINE_VS = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec4 a_col;

uniform mat4 u_view;
uniform mat4 u_proj;

out vec4 v_col;

void main() {{
  gl_Position = u_proj * u_view * vec4(a_pos, 1.0);
  v_col = a_col;
}}
`;

  const LINE_FS = `#version 300 es
precision highp float;
precision highp int;

in vec4 v_col;
out vec4 fragColor;

void main() {{
  fragColor = v_col;
}}
`;

  const splatProg = createProgram(SPLAT_VS, SPLAT_FS);
  const lineProg = createProgram(LINE_VS, LINE_FS);

  const splatLoc = {{
    u_view: gl.getUniformLocation(splatProg, "u_view"),
    u_proj: gl.getUniformLocation(splatProg, "u_proj"),
    u_viewport: gl.getUniformLocation(splatProg, "u_viewport"),
    u_focal: gl.getUniformLocation(splatProg, "u_focal"),
    u_tanFov: gl.getUniformLocation(splatProg, "u_tanFov"),
  }};
  const lineLoc = {{
    u_view: gl.getUniformLocation(lineProg, "u_view"),
    u_proj: gl.getUniformLocation(lineProg, "u_proj"),
  }};

  // Instanced splat VAO & dynamic float32 buffers
  const splatVao = gl.createVertexArray();
  gl.bindVertexArray(splatVao);

  const quadBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

  function makeInstancedBuf(loc, comps, maxCount) {{
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, maxCount * comps * 4, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, comps, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(loc, 1);
    return buf;
  }}

  const bufPos = makeInstancedBuf(1, 3, MAX_SPLATS);
  const bufCovA = makeInstancedBuf(2, 3, MAX_SPLATS);
  const bufCovB = makeInstancedBuf(3, 3, MAX_SPLATS);
  const bufColor = makeInstancedBuf(4, 3, MAX_SPLATS);
  const bufOpac = makeInstancedBuf(5, 1, MAX_SPLATS);
  gl.bindVertexArray(null);

  // Reusable staging buffers for fast depth-sorted upload
  const stgPos = new Float32Array(MAX_SPLATS * 3);
  const stgCovA = new Float32Array(MAX_SPLATS * 3);
  const stgCovB = new Float32Array(MAX_SPLATS * 3);
  const stgColor = new Float32Array(MAX_SPLATS * 3);
  const stgOpac = new Float32Array(MAX_SPLATS);
  const depthKeys = new Float32Array(MAX_SPLATS);
  const orderIdx = new Uint32Array(MAX_SPLATS);
  const BUCKETS = 65536;
  const counts = new Uint32Array(BUCKETS);
  const offsets = new Uint32Array(BUCKETS);
  const keyU16 = new Uint16Array(MAX_SPLATS);

  function getActiveCloudAndStyle() {{
    if (state.mode === "come_normal") {{
      return {{ cloud: comeCloud, color: comeCloud.normal, opac: comeCloud.opac }};
    }}
    if (state.mode === "come_opacity") {{
      return {{ cloud: comeCloud, color: comeCloud.opacColor, opac: comeCloud.opacVis }};
    }}
    if (state.mode === "come_conf") {{
      return {{ cloud: comeCloud, color: comeCloud.confColor, opac: comeCloud.opacVis }};
    }}
    return {{ cloud: comeActiveCloud, color: comeActiveCloud.clayColor, opac: comeActiveCloud.opac }};
  }}

  let currentUploadedCount = 0;

  function sortAndUploadSplats(viewMat) {{
    const {{ cloud, color, opac }} = getActiveCloudAndStyle();
    const N = cloud.count;
    const pos = cloud.pos;
    const covA = cloud.covA;
    const covB = cloud.covB;

    // View-space Z (camera looks down -Z, so smaller z is farther away -> back-to-front ascending z)
    const m2 = viewMat[2], m6 = viewMat[6], m10 = viewMat[10], m14 = viewMat[14];
    let minZ = 1e30, maxZ = -1e30;
    for (let i = 0; i < N; i++) {{
      const i3 = i * 3;
      const z = m2 * pos[i3] + m6 * pos[i3 + 1] + m10 * pos[i3 + 2] + m14;
      depthKeys[i] = z;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }}

    counts.fill(0);
    const invSpan = (BUCKETS - 1) / Math.max(maxZ - minZ, 1e-6);
    for (let i = 0; i < N; i++) {{
      const b = Math.min(BUCKETS - 1, Math.max(0, ((depthKeys[i] - minZ) * invSpan) | 0));
      keyU16[i] = b;
      counts[b]++;
    }}

    let sum = 0;
    for (let b = 0; b < BUCKETS; b++) {{
      offsets[b] = sum;
      sum += counts[b];
    }}
    for (let i = 0; i < N; i++) {{
      const b = keyU16[i];
      orderIdx[offsets[b]++] = i;
    }}

    for (let k = 0; k < N; k++) {{
      const src = orderIdx[k];
      const s3 = src * 3;
      const d3 = k * 3;
      stgPos[d3] = pos[s3]; stgPos[d3 + 1] = pos[s3 + 1]; stgPos[d3 + 2] = pos[s3 + 2];
      stgCovA[d3] = covA[s3]; stgCovA[d3 + 1] = covA[s3 + 1]; stgCovA[d3 + 2] = covA[s3 + 2];
      stgCovB[d3] = covB[s3]; stgCovB[d3 + 1] = covB[s3 + 1]; stgCovB[d3 + 2] = covB[s3 + 2];
      stgColor[d3] = color[s3]; stgColor[d3 + 1] = color[s3 + 1]; stgColor[d3 + 2] = color[s3 + 2];
      stgOpac[k] = opac[src];
    }}

    gl.bindBuffer(gl.ARRAY_BUFFER, bufPos);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, stgPos.subarray(0, N * 3));
    gl.bindBuffer(gl.ARRAY_BUFFER, bufCovA);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, stgCovA.subarray(0, N * 3));
    gl.bindBuffer(gl.ARRAY_BUFFER, bufCovB);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, stgCovB.subarray(0, N * 3));
    gl.bindBuffer(gl.ARRAY_BUFFER, bufColor);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, stgColor.subarray(0, N * 3));
    gl.bindBuffer(gl.ARRAY_BUFFER, bufOpac);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, stgOpac.subarray(0, N));

    currentUploadedCount = N;
  }}

  // -------------------------------------------------------------------------
  // Overlay Buffers (Scene BBox, z_base Plane, Camera Frustums)
  // -------------------------------------------------------------------------
  function makeColoredMesh(vertsFlat, colsFlat) {{
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(vertsFlat), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    const cb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, cb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(colsFlat), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    return {{ vao, vb, cb, count: vertsFlat.length / 3 }};
  }}

  function pushLine(vp, cp, a, b, rgba) {{
    vp.push(a[0], a[1], a[2], b[0], b[1], b[2]);
    cp.push(rgba[0], rgba[1], rgba[2], rgba[3], rgba[0], rgba[1], rgba[2], rgba[3]);
  }}

  // Scene BBox + World Axes
  const bboxLo = DATA.scene.bbox_yup_lo;
  const bboxHi = DATA.scene.bbox_yup_hi;
  const bboxV = [], bboxC = [];
  {{
    const [x0, y0, z0] = bboxLo;
    const [x1, y1, z1] = bboxHi;
    const corners = [
      [x0,y0,z0],[x1,y0,z0],[x1,y0,z1],[x0,y0,z1],
      [x0,y1,z0],[x1,y1,z0],[x1,y1,z1],[x0,y1,z1],
    ];
    const edges = [
      [0,1],[1,2],[2,3],[3,0],
      [4,5],[5,6],[6,7],[7,4],
      [0,4],[1,5],[2,6],[3,7],
    ];
    const col = [0.38, 0.48, 0.62, 0.45];
    for (const [i, j] of edges) pushLine(bboxV, bboxC, corners[i], corners[j], col);
  }}
  const bboxMesh = makeColoredMesh(bboxV, bboxC);

  // z_base Clip Plane (y_yup = base_clip_z)
  const yBase = DATA.scene.base_clip_y_yup;
  const baseQuadV = [], baseQuadC = [], baseGridV = [], baseGridC = [];
  {{
    const pad = 0.25;
    const x0 = bboxLo[0] - pad, x1 = bboxHi[0] + pad;
    const z0 = bboxLo[2] - pad, z1 = bboxHi[2] + pad;
    const qCol = [0.08, 0.72, 0.65, 0.16];
    const tris = [
      [x0, yBase, z0], [x1, yBase, z0], [x1, yBase, z1],
      [x0, yBase, z0], [x1, yBase, z1], [x0, yBase, z1],
    ];
    for (const p of tris) {{
      baseQuadV.push(p[0], p[1], p[2]);
      baseQuadC.push(qCol[0], qCol[1], qCol[2], qCol[3]);
    }}
    const gCol = [0.12, 0.85, 0.76, 0.55];
    const steps = 10;
    for (let i = 0; i <= steps; i++) {{
      const u = i / steps;
      const x = x0 + (x1 - x0) * u;
      const z = z0 + (z1 - z0) * u;
      pushLine(baseGridV, baseGridC, [x, yBase, z0], [x, yBase, z1], gCol);
      pushLine(baseGridV, baseGridC, [x0, yBase, z], [x1, yBase, z], gCol);
    }}
  }}
  const baseQuadMesh = makeColoredMesh(baseQuadV, baseQuadC);
  const baseGridMesh = makeColoredMesh(baseGridV, baseGridC);

  // Camera Frustums (rebuilt when activeViewIndex changes to highlight focused view)
  let frustumMesh = null;
  function rebuildFrustumMesh() {{
    const fv = [], fc = [];
    for (const v of VIEWS) {{
      const isAct = (v.index === state.activeViewIndex);
      let col;
      if (isAct) col = [0.98, 0.80, 0.08, 1.0];
      else if (v.group === "holdout") col = [0.976, 0.451, 0.086, 0.92];
      else if (v.group === "closeup_train") col = [0.133, 0.773, 0.369, 0.88];
      else col = [0.231, 0.510, 0.965, 0.85];

      const C = v.C_yup;
      const r = v.right_yup;
      const d = v.down_yup;
      const f = v.fwd_yup;
      const depth = isAct ? 0.42 : (v.is_closeup ? 0.28 : 0.32);
      const halfW = depth * (v.width * 0.5) / Math.max(v.fl_x, 1.0);
      const halfH = depth * (v.height * 0.5) / Math.max(v.fl_y, 1.0);

      const center = add3(C, scale3(f, depth));
      const tl = add3(add3(center, scale3(r, -halfW)), scale3(d, -halfH));
      const tr = add3(add3(center, scale3(r,  halfW)), scale3(d, -halfH));
      const br = add3(add3(center, scale3(r,  halfW)), scale3(d,  halfH));
      const bl = add3(add3(center, scale3(r, -halfW)), scale3(d,  halfH));

      // Pyramid rays
      pushLine(fv, fc, C, tl, col);
      pushLine(fv, fc, C, tr, col);
      pushLine(fv, fc, C, br, col);
      pushLine(fv, fc, C, bl, col);
      // Near rect
      pushLine(fv, fc, tl, tr, col);
      pushLine(fv, fc, tr, br, col);
      pushLine(fv, fc, br, bl, col);
      pushLine(fv, fc, bl, tl, col);
      // Up indicator triangle on top edge
      const topMid = add3(center, scale3(d, -halfH * 1.32));
      pushLine(fv, fc, tl, topMid, col);
      pushLine(fv, fc, tr, topMid, col);
    }}
    if (frustumMesh) {{
      gl.deleteBuffer(frustumMesh.vb);
      gl.deleteBuffer(frustumMesh.cb);
      gl.deleteVertexArray(frustumMesh.vao);
    }}
    frustumMesh = makeColoredMesh(fv, fc);
  }}
  rebuildFrustumMesh();

  // -------------------------------------------------------------------------
  // Canvas Non-Blank Check (safe, throttled)
  // -------------------------------------------------------------------------
  const samplePatch = new Uint8Array(32 * 32 * 4);
  function updateCanvasNonBlank() {{
    const w = canvas.width, h = canvas.height;
    if (w < 32 || h < 32) {{ state.canvasNonBlank = false; return; }}
    const x0 = Math.max(0, (w >> 1) - 16);
    const y0 = Math.max(0, (h >> 1) - 16);
    gl.readPixels(x0, y0, 32, 32, gl.RGBA, gl.UNSIGNED_BYTE, samplePatch);
    // Clear color is roughly RGB(10, 14, 22)
    let diffCount = 0;
    for (let i = 0; i < samplePatch.length; i += 4) {{
      const dr = Math.abs(samplePatch[i] - 10);
      const dg = Math.abs(samplePatch[i + 1] - 14);
      const db = Math.abs(samplePatch[i + 2] - 22);
      if (dr + dg + db > 18) {{
        diffCount++;
        if (diffCount >= 12) {{ state.canvasNonBlank = true; return; }}
      }}
    }}
    state.canvasNonBlank = false;
  }}

  // -------------------------------------------------------------------------
  // Render Loop
  // -------------------------------------------------------------------------
  function resizeCanvas() {{
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {{
      canvas.width = w;
      canvas.height = h;
      state.needsRedraw = true;
    }}
  }}
  window.addEventListener("resize", resizeCanvas);
  resizeCanvas();

  let frameCounter = 0;
  let lastFpsTime = performance.now();
  let checkNonBlankCountdown = 0;

  function drawFrame() {{
    resizeCanvas();
    const w = canvas.width, h = canvas.height;
    gl.viewport(0, 0, w, h);
    gl.clearColor(10/255, 14/255, 22/255, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const eye = getCameraEye();
    const viewMat = mat4LookAt(eye, cam.target, [0, 1, 0]);
    const fovyRad = cam.fovyDeg * Math.PI / 180.0;
    const aspect = w / Math.max(h, 1);
    const projMat = mat4Perspective(fovyRad, aspect, 0.05, 80.0);

    const tanY = Math.tan(fovyRad * 0.5);
    const tanX = tanY * aspect;
    const fy = (h * 0.5) / tanY;
    const fx = fy;

    const dir = norm3(sub3(cam.target, eye));
    const dirDelta = Math.hypot(
      dir[0] - cam.lastSortDir[0],
      dir[1] - cam.lastSortDir[1],
      dir[2] - cam.lastSortDir[2]
    );
    const eyeDelta = Math.hypot(
      eye[0] - cam.lastSortEye[0],
      eye[1] - cam.lastSortEye[1],
      eye[2] - cam.lastSortEye[2]
    );
    if (state.needsSort || dirDelta > 0.015 || eyeDelta > 0.08) {{
      sortAndUploadSplats(viewMat);
      cam.lastSortDir = dir;
      cam.lastSortEye = eye;
      state.needsSort = false;
    }}

    // 1. Background overlays (BBox + z_base plane)
    gl.useProgram(lineProg);
    gl.uniformMatrix4fv(lineLoc.u_view, false, viewMat);
    gl.uniformMatrix4fv(lineLoc.u_proj, false, projMat);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(false);

    gl.bindVertexArray(bboxMesh.vao);
    gl.drawArrays(gl.LINES, 0, bboxMesh.count);

    if (state.showBasePlane) {{
      gl.bindVertexArray(baseQuadMesh.vao);
      gl.drawArrays(gl.TRIANGLES, 0, baseQuadMesh.count);
      gl.bindVertexArray(baseGridMesh.vao);
      gl.drawArrays(gl.LINES, 0, baseGridMesh.count);
    }}

    // 2. Instanced 2D Gaussian Splats (back-to-front sorted)
    gl.useProgram(splatProg);
    gl.uniformMatrix4fv(splatLoc.u_view, false, viewMat);
    gl.uniformMatrix4fv(splatLoc.u_proj, false, projMat);
    gl.uniform2f(splatLoc.u_viewport, w, h);
    gl.uniform2f(splatLoc.u_focal, fx, fy);
    gl.uniform2f(splatLoc.u_tanFov, tanX, tanY);

    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    gl.bindVertexArray(splatVao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, currentUploadedCount);
    gl.bindVertexArray(null);

    // 3. Camera Frustums on top for clear spatial inspection
    if (state.showCameras && frustumMesh) {{
      gl.useProgram(lineProg);
      gl.uniformMatrix4fv(lineLoc.u_view, false, viewMat);
      gl.uniformMatrix4fv(lineLoc.u_proj, false, projMat);
      gl.bindVertexArray(frustumMesh.vao);
      gl.drawArrays(gl.LINES, 0, frustumMesh.count);
      gl.bindVertexArray(null);
    }}

    const err = gl.getError();
    if (err !== 0) state.glError = err;

    if (checkNonBlankCountdown <= 0) {{
      updateCanvasNonBlank();
      checkNonBlankCountdown = 25;
    }} else {{
      checkNonBlankCountdown--;
    }}

    frameCounter++;
    const now = performance.now();
    if (now - lastFpsTime >= 500) {{
      state.fps = Math.round((frameCounter * 1000) / (now - lastFpsTime));
      frameCounter = 0;
      lastFpsTime = now;
      updateHud();
    }}
  }}

  function animate() {{
    drawFrame();
    requestAnimationFrame(animate);
  }}

  function updateHud() {{
    const activeCount = (state.mode === "come_clay") ? comeActiveCloud.count : comeCloud.count;
    document.getElementById("hudMode").textContent =
      `Mode: ${{state.mode}} | Splats: ${{activeCount.toLocaleString()}}`;
    document.getElementById("hudFps").textContent =
      `FPS: ${{state.fps}} | GL Err: ${{state.glError}}`;
    const av = state.activeViewIndex >= 0 ? VIEWS[state.activeViewIndex] : null;
    document.getElementById("hudActiveView").textContent = av
      ? `View #${{av.index}}: ${{av.name}} (${{av.group}})`
      : "View: Free Orbit";
  }}

  // -------------------------------------------------------------------------
  // Mouse / Wheel Orbit Controls
  // -------------------------------------------------------------------------
  let dragging = false;
  let dragButton = 0;
  let lastX = 0, lastY = 0;

  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener("mousedown", e => {{
    dragging = true;
    dragButton = e.button;
    lastX = e.clientX;
    lastY = e.clientY;
  }});
  window.addEventListener("mouseup", () => {{ dragging = false; }});
  window.addEventListener("mousemove", e => {{
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;

    if (dragButton === 2 || e.shiftKey) {{
      // Pan
      const eye = getCameraEye();
      const fwd = norm3(sub3(cam.target, eye));
      const right = norm3(cross3(fwd, [0, 1, 0]));
      const up = cross3(right, fwd);
      const panSpeed = cam.radius * 0.0014;
      cam.target = add3(cam.target, scale3(right, -dx * panSpeed));
      cam.target = add3(cam.target, scale3(up, dy * panSpeed));
    }} else {{
      // Orbit
      cam.yaw -= dx * 0.0065;
      cam.pitch = Math.max(-1.48, Math.min(1.48, cam.pitch + dy * 0.0065));
    }}
    state.needsRedraw = true;
  }});
  canvas.addEventListener("wheel", e => {{
    e.preventDefault();
    const factor = Math.exp(e.deltaY * 0.0011);
    cam.radius = Math.max(0.4, Math.min(24.0, cam.radius * factor));
    state.needsRedraw = true;
  }}, {{ passive: false }});
  canvas.addEventListener("dblclick", resetOrbit);

  // -------------------------------------------------------------------------
  // Public API Actions & UI Synchronization
  // -------------------------------------------------------------------------
  function setMode(mode) {{
    const valid = ["come_clay", "come_opacity", "come_normal", "come_conf"];
    if (!valid.includes(mode)) return;
    state.mode = mode;
    state.needsSort = true;
    state.needsRedraw = true;
    checkNonBlankCountdown = 0;
    document.querySelectorAll("#modeButtons .btn").forEach(b => {{
      b.classList.toggle("active", b.dataset.mode === mode);
    }});
    drawFrame();
    updateHud();
  }}

  function setShowCameras(flag) {{
    state.showCameras = !!flag;
    const btn = document.getElementById("btnToggleCameras");
    btn.classList.toggle("active", state.showCameras);
    btn.textContent = `Cameras: ${{state.showCameras ? "ON" : "OFF"}}`;
    drawFrame();
  }}

  function setShowBasePlane(flag) {{
    state.showBasePlane = !!flag;
    const btn = document.getElementById("btnToggleBasePlane");
    btn.classList.toggle("active", state.showBasePlane);
    btn.textContent = `z_base Plane: ${{state.showBasePlane ? "ON" : "OFF"}}`;
    drawFrame();
  }}

  function focusView(index) {{
    const idx = Number(index);
    if (!Number.isInteger(idx) || idx < 0 || idx >= VIEWS.length) return;
    const v = VIEWS[idx];
    const eye = v.C_yup;
    const tgt = v.target_yup;
    const offset = sub3(eye, tgt);
    const r = Math.max(Math.hypot(offset[0], offset[1], offset[2]), 0.25);
    cam.target = tgt.slice();
    cam.radius = r;
    cam.pitch = Math.max(-1.48, Math.min(1.48, Math.asin(Math.max(-1, Math.min(1, offset[1] / r)))));
    cam.yaw = Math.atan2(offset[0], offset[2]);
    cam.fovyDeg = v.fovy_deg || 45.0;
    state.activeViewIndex = idx;
    state.needsSort = true;
    checkNonBlankCountdown = 0;
    rebuildFrustumMesh();
    syncViewHighlight();
    drawFrame();
    updateHud();
  }}

  function syncViewHighlight() {{
    const sel = document.getElementById("viewSelect");
    if (sel) sel.value = String(state.activeViewIndex);
    document.querySelectorAll("#viewGallery .v-card").forEach(card => {{
      card.classList.toggle("active-view", Number(card.dataset.viewIndex) === state.activeViewIndex);
    }});
  }}

  // -------------------------------------------------------------------------
  // Section 2: Gallery & Lightbox
  // -------------------------------------------------------------------------
  function renderGallery() {{
    const grid = document.getElementById("viewGallery");
    grid.classList.toggle("channel-split", state.galleryChannel === "split");
    const filtered = VIEWS.filter(v => {{
      if (state.galleryFilter === "all") return true;
      return v.group === state.galleryFilter;
    }});

    grid.innerHTML = filtered.map(v => {{
      const src = v.thumbs[state.galleryChannel] || v.thumbs.split;
      const badgeLabel = v.group === "closeup_train" ? "Closeup" : "Whole";
      const activeCls = (v.index === state.activeViewIndex) ? " active-view" : "";
      return `
        <div class="v-card${{activeCls}}" data-view-index="${{v.index}}">
          <div class="v-thumb-wrap" data-open-lb="${{v.index}}">
            <img src="${{src}}" alt="${{v.name}}" loading="lazy"/>
            <span class="v-badge ${{v.group}}">${{badgeLabel}}</span>
            <span class="v-res mono">${{v.width}}&times;${{v.height}}</span>
          </div>
          <div class="v-meta">
            <div class="v-name mono" title="${{v.name}}">#${{v.index}} ${{v.name}}</div>
            <div class="v-stats mono">
              <span>az ${{v.azimuth_deg}}&deg;</span>
              <span>el ${{v.elevation_deg}}&deg;</span>
              <span>&alpha;-IoU ${{v.alpha_iou.toFixed(4)}}</span>
            </div>
            <div class="v-stats mono">
              <span>depth [${{v.depth_min.toFixed(2)}}, ${{v.depth_max.toFixed(2)}}]</span>
              <span>carve &lt;${{v.alpha_carve_thresh.toFixed(2)}}</span>
            </div>
            <div class="v-actions">
              <button type="button" data-focus-idx="${{v.index}}">Focus 3D</button>
              <button type="button" data-open-lb="${{v.index}}">Inspect</button>
            </div>
          </div>
        </div>
      `;
    }}).join("");

    grid.querySelectorAll("[data-focus-idx]").forEach(btn => {{
      btn.addEventListener("click", () => {{
        focusView(Number(btn.dataset.focusIdx));
        document.getElementById("sec-3d").scrollIntoView({{ behavior: "smooth", block: "start" }});
      }});
    }});
    grid.querySelectorAll("[data-open-lb]").forEach(el => {{
      el.addEventListener("click", () => openLightbox(Number(el.dataset.openLb)));
    }});
  }}

  function setGalleryChannel(channel) {{
    const valid = ["split", "alpha", "pred_alpha", "depth"];
    if (!valid.includes(channel)) return;
    state.galleryChannel = channel;
    document.querySelectorAll("#channelButtons .btn").forEach(b => {{
      b.classList.toggle("active", b.dataset.channel === channel);
    }});
    renderGallery();
  }}

  function setGalleryFilter(filter) {{
    const valid = ["all", "whole", "closeup_train"];
    if (!valid.includes(filter)) return;
    state.galleryFilter = filter;
    document.querySelectorAll("#filterButtons .btn").forEach(b => {{
      b.classList.toggle("active", b.dataset.filter === filter);
    }});
    renderGallery();
  }}

  function renderLightbox() {{
    const lb = document.getElementById("viewLightbox");
    if (state.lightboxIndex < 0 || state.lightboxIndex >= VIEWS.length) {{
      lb.classList.remove("open");
      lb.setAttribute("aria-hidden", "true");
      return;
    }}
    const v = VIEWS[state.lightboxIndex];
    lb.classList.add("open");
    lb.setAttribute("aria-hidden", "false");
    document.getElementById("lbTitle").textContent = `#${{v.index}} ${{v.name}}`;
    document.getElementById("lbSub").textContent = `${{v.group}} | ${{v.width}}x${{v.height}} | FOVy=${{v.fovy_deg}}°`;
    document.getElementById("lbImg").src = v.thumbs[state.lightboxChannel] || v.thumbs.split;
    document.querySelectorAll("#lbChannelTabs .btn").forEach(b => {{
      b.classList.toggle("active", b.dataset.lbCh === state.lightboxChannel);
    }});

    const kvs = [
      ["Group", v.is_closeup ? "Closeup Train" : "Whole Train"],
      ["Resolution", `${{v.width}} × ${{v.height}}`],
      ["Azimuth / Elevation", `${{v.azimuth_deg}}° / ${{v.elevation_deg}}°`],
      ["Focal Length (fx, fy)", `${{v.fl_x}}, ${{v.fl_y}}`],
      ["Principal Point (cx, cy)", `${{v.cx}}, ${{v.cy}}`],
      ["Camera Center (Y-up)", `[${{v.C_yup.map(x => x.toFixed(3)).join(", ")}}]`],
      ["CoMe Depth [min, max]", `[${{v.depth_min.toFixed(4)}}, ${{v.depth_max.toFixed(4)}}]`],
      ["Alpha-Hull Carve Thresh", `${{v.alpha_carve_thresh.toFixed(2)}} (3×3 dilate) | α-IoU ${{v.alpha_iou.toFixed(5)}}`],
    ];
    document.getElementById("lbMetaGrid").innerHTML = kvs.map(([k, val]) => `
      <div class="lb-kv"><div class="k">${{k}}</div><div class="v mono">${{val}}</div></div>
    `).join("");
  }}

  function openLightbox(index) {{
    const idx = Number(index);
    if (!Number.isInteger(idx) || idx < 0 || idx >= VIEWS.length) return;
    state.lightboxIndex = idx;
    state.lightboxChannel = "split";
    renderLightbox();
  }}

  function closeLightbox() {{
    state.lightboxIndex = -1;
    renderLightbox();
  }}

  // -------------------------------------------------------------------------
  // Wire UI Events
  // -------------------------------------------------------------------------
  const viewSelect = document.getElementById("viewSelect");
  viewSelect.innerHTML = `<option value="-1">Free Orbit (Scene Center)</option>` +
    VIEWS.map(v => `<option value="${{v.index}}">#${{v.index}} ${{v.name}} (${{v.group}})</option>`).join("");
  viewSelect.addEventListener("change", () => {{
    const val = Number(viewSelect.value);
    if (val < 0) resetOrbit();
    else focusView(val);
  }});

  document.querySelectorAll("#modeButtons .btn").forEach(b => {{
    b.addEventListener("click", () => setMode(b.dataset.mode));
  }});
  document.getElementById("btnToggleCameras").addEventListener("click", () => setShowCameras(!state.showCameras));
  document.getElementById("btnToggleBasePlane").addEventListener("click", () => setShowBasePlane(!state.showBasePlane));
  document.getElementById("btnResetCam").addEventListener("click", resetOrbit);

  document.querySelectorAll("#channelButtons .btn").forEach(b => {{
    b.addEventListener("click", () => setGalleryChannel(b.dataset.channel));
  }});
  document.querySelectorAll("#filterButtons .btn").forEach(b => {{
    b.addEventListener("click", () => setGalleryFilter(b.dataset.filter));
  }});

  document.getElementById("lbClose").addEventListener("click", closeLightbox);
  document.getElementById("lbPrev").addEventListener("click", () => {{
    if (state.lightboxIndex >= 0) openLightbox((state.lightboxIndex + VIEWS.length - 1) % VIEWS.length);
  }});
  document.getElementById("lbNext").addEventListener("click", () => {{
    if (state.lightboxIndex >= 0) openLightbox((state.lightboxIndex + 1) % VIEWS.length);
  }});
  document.getElementById("lbFocus3d").addEventListener("click", () => {{
    const idx = state.lightboxIndex;
    closeLightbox();
    if (idx >= 0) {{
      focusView(idx);
      document.getElementById("sec-3d").scrollIntoView({{ behavior: "smooth", block: "start" }});
    }}
  }});
  document.querySelectorAll("#lbChannelTabs .btn").forEach(b => {{
    b.addEventListener("click", () => {{
      state.lightboxChannel = b.dataset.lbCh;
      renderLightbox();
    }});
  }});
  document.getElementById("viewLightbox").addEventListener("click", e => {{
    if (e.target.id === "viewLightbox") closeLightbox();
  }});
  window.addEventListener("keydown", e => {{
    if (e.key === "Escape" && state.lightboxIndex >= 0) closeLightbox();
  }});

  // -------------------------------------------------------------------------
  // Expose window.__INPUT_INSPECTOR__
  // -------------------------------------------------------------------------
  window.__INPUT_INSPECTOR__ = {{
    getStats() {{
      const activeCount = (state.mode === "come_clay") ? comeActiveCloud.count : comeCloud.count;
      return {{
        glError: state.glError,
        fps: state.fps,
        mode: state.mode,
        splatCount: activeCount,
        viewCount: VIEWS.length,
        trainCount: TRAIN_COUNT,
        holdoutCount: HOLDOUT_COUNT,
        showCameras: state.showCameras,
        showBasePlane: state.showBasePlane,
        activeViewIndex: state.activeViewIndex,
        galleryChannel: state.galleryChannel,
        galleryFilter: state.galleryFilter,
        canvasNonBlank: state.canvasNonBlank,
      }};
    }},
    setMode,
    setShowCameras,
    setShowBasePlane,
    focusView,
    setGalleryChannel,
    setGalleryFilter,
    openLightbox,
    closeLightbox,
  }};

  // Initial render
  renderGallery();
  drawFrame();
  updateHud();
  requestAnimationFrame(animate);
}})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build offline self-contained Stage 3 input inspector HTML for Simple Japanese Tree."
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_HTML, help="Output HTML path")
    parser.add_argument("--thumb-size", type=int, default=256, help="Thumbnail square resolution")
    parser.add_argument("--batch-size", type=int, default=2, help="GPU depth render batch size")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for render_multiview_depths_mixed_res.")
    device = torch.device("cuda")

    print("[1/6] Importing s3_02_extract_mt_vs_tsdf helpers...")
    s3_02 = import_s3_02_module(S3_02_MODULE_PATH)

    print("[2/6] Loading summaries & CoMe-Lite geometry splats (s3_01_come_splats.npz, NO rgb_sh0)...")
    s3_01_summary = json.loads(S3_01_SUMMARY_PATH.read_text(encoding="utf-8"))
    s3_02_summary = json.loads(S3_02_SUMMARY_PATH.read_text(encoding="utf-8"))
    base_clip_z = float(s3_02_summary.get("base_clip_z", 0.03324))
    min_opac = float(s3_02_summary.get("mt", {}).get("min_opac", 0.08))

    come_splats = s3_02.load_come_splats(COME_NPZ_PATH)
    n_come = len(come_splats["xyz"])
    active_mask = come_splats["opac"] >= min_opac
    n_active = int(np.sum(active_mask))
    print(f"      CoMe-Lite: {n_come:,} total | {n_active:,} active (>= {min_opac:.2f})")

    print("[3/6] Loading 18 train views (alpha only, NO 2D RGB) & rendering CoMe-Lite depths on CUDA...")
    views_18, view_records = load_18_train_views(TRAIN_META_PATH, device)
    depths_18, pred_alphas_18 = s3_02.render_multiview_depths_mixed_res(
        come_splats, views_18, device, batch_size=args.batch_size
    )

    print("[4/6] Computing per-view depth/alpha metrics & encoding 256x256 geometry thumbnails...")
    views_payload: list[dict[str, Any]] = []
    for i, rec in enumerate(view_records):
        depth_np = depths_18[i].detach().cpu().numpy().astype(np.float32)
        pred_a_np = pred_alphas_18[i].detach().cpu().numpy().astype(np.float32)
        gt_a_np = rec["alpha_np"]

        valid = np.isfinite(depth_np) & (depth_np > 1e-4)
        d_min = float(depth_np[valid].min()) if np.any(valid) else 0.0
        d_max = float(depth_np[valid].max()) if np.any(valid) else 0.0

        gt_fg = gt_a_np >= 0.5
        pred_fg = pred_a_np >= 0.5
        inter = int(np.sum(gt_fg & pred_fg))
        union = int(np.sum(gt_fg | pred_fg))
        alpha_iou = float(inter / max(union, 1))

        thumbs = make_view_thumbnails(
            gt_a_np,
            rec["alpha_dil_np"],
            pred_a_np,
            depth_np,
            carve_thresh=rec["alpha_carve_thresh"],
            thumb_size=int(args.thumb_size),
        )

        views_payload.append(
            {
                "index": rec["index"],
                "name": rec["name"],
                "group": rec["group"],
                "is_closeup": rec["is_closeup"],
                "is_holdout": False,
                "alpha_carve_thresh": rec["alpha_carve_thresh"],
                "roi": rec["roi"],
                "width": rec["width"],
                "height": rec["height"],
                "azimuth_deg": rec["azimuth_deg"],
                "elevation_deg": rec["elevation_deg"],
                "fovy_deg": rec["fovy_deg"],
                "fl_x": rec["fl_x"],
                "fl_y": rec["fl_y"],
                "cx": rec["cx"],
                "cy": rec["cy"],
                "C_yup": rec["C_yup"],
                "right_yup": rec["right_yup"],
                "down_yup": rec["down_yup"],
                "fwd_yup": rec["fwd_yup"],
                "target_yup": rec["target_yup"],
                "depth_min": round(d_min, 4),
                "depth_max": round(d_max, 4),
                "alpha_iou": round(alpha_iou, 5),
                "thumbs": thumbs,
            }
        )

    del depths_18, pred_alphas_18
    torch.cuda.empty_cache()

    print("[5/6] Packing geometry-only Y-up splat buffers (clay, opacity, normals, conf) & SVG charts...")
    normals_zup = come_splats["normals"].astype(np.float32)
    normals_yup = normals_zup @ M_ZUP_TO_YUP.T
    n_norm = np.linalg.norm(normals_yup, axis=1, keepdims=True)
    normals_yup = normals_yup / np.maximum(n_norm, 1e-8)

    # Neutral matte clay shading using normals ONLY (zero rgb_sh0)
    light_dir = np.array([0.48, 0.76, 0.44], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    n_dot_l = np.clip(normals_yup @ light_dir, 0.0, 1.0)
    hemi = 0.5 + 0.5 * normals_yup[:, 1]
    clay_shade = 0.28 + 0.54 * n_dot_l + 0.18 * hemi
    clay_rgb_all = np.clip(
        clay_shade[:, None] * np.array([[0.82, 0.80, 0.77]], dtype=np.float32),
        0.0,
        1.0,
    )

    dummy_rgb = np.zeros((n_come, 3), dtype=np.float32)
    come_packed = pack_splat_cloud_yup(
        come_splats["xyz"],
        come_splats["scales"],
        come_splats["quats_wxyz"],
        dummy_rgb,
        come_splats["opac"],
        s3_02.quat_wxyz_to_rotmat_np,
    )
    come_packed.pop("rgb_b64", None)

    # CoMe-Lite normals in Y-up -> [0, 1] RGB
    normal_rgb_u8 = np.clip(np.round((normals_yup * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    come_packed["normal_b64"] = b64_array(normal_rgb_u8)

    # CoMe-Lite opacity colormap (Turbo)
    opac_col_u8 = scalar_to_colormap_rgb_u8(come_splats["opac"], cv2.COLORMAP_TURBO, 0.0, 1.0)
    come_packed["opac_color_b64"] = b64_array(opac_col_u8)

    # CoMe-Lite conf_tilde colormap (Plasma)
    conf_vals = come_splats["conf_tilde"].astype(np.float32)
    c_lo = float(np.percentile(conf_vals, 2.0))
    c_hi = float(np.percentile(conf_vals, 98.0))
    if c_hi <= c_lo + 1e-5:
        c_lo, c_hi = float(conf_vals.min()), float(conf_vals.max()) + 1e-4
    conf_col_u8 = scalar_to_colormap_rgb_u8(conf_vals, cv2.COLORMAP_PLASMA, c_lo, c_hi)
    come_packed["conf_color_b64"] = b64_array(conf_col_u8)

    # Active-only subset (opac >= 0.08) in neutral clay shading
    come_active_packed = pack_splat_cloud_yup(
        come_splats["xyz"][active_mask],
        come_splats["scales"][active_mask],
        come_splats["quats_wxyz"][active_mask],
        clay_rgb_all[active_mask],
        come_splats["opac"][active_mask],
        s3_02.quat_wxyz_to_rotmat_np,
    )
    come_active_packed["clay_color_b64"] = come_active_packed.pop("rgb_b64")

    # Scene bbox & center in Y-up
    samp = s3_02_summary.get("mt", {}).get("sampling_stats", {})
    if "bbox_lo" in samp and "bbox_hi" in samp:
        lo_z = np.asarray(samp["bbox_lo"], dtype=np.float32)
        hi_z = np.asarray(samp["bbox_hi"], dtype=np.float32)
    else:
        lo_z = come_splats["xyz"].min(axis=0).astype(np.float32)
        hi_z = come_splats["xyz"].max(axis=0).astype(np.float32)

    # Transform all 8 bbox corners via M_ZUP_TO_YUP to get exact Y-up AABB
    corners_z = np.array(
        [[x, y, z] for x in (lo_z[0], hi_z[0]) for y in (lo_z[1], hi_z[1]) for z in (lo_z[2], hi_z[2])],
        dtype=np.float32,
    )
    corners_y = corners_z @ M_ZUP_TO_YUP.T
    bbox_yup_lo = corners_y.min(axis=0)
    bbox_yup_hi = corners_y.max(axis=0)
    center_yup = 0.5 * (bbox_yup_lo + bbox_yup_hi)
    extent = float(np.linalg.norm(bbox_yup_hi - bbox_yup_lo))

    polar_svg = build_polar_plot_svg(views_payload)
    opac_hist_svg = build_opacity_histogram_svg(come_splats["opac"], min_opac=min_opac)
    manifest_rows = build_manifest_rows(
        n_come_splats=n_come,
        n_active_splats=n_active,
        n_train=len(views_payload),
        base_clip_z=base_clip_z,
    )

    payload = {
        "scene": {
            "name": "simple_japanese_tree",
            "center_yup": [round(float(x), 5) for x in center_yup],
            "extent": round(extent, 5),
            "bbox_yup_lo": [round(float(x), 5) for x in bbox_yup_lo],
            "bbox_yup_hi": [round(float(x), 5) for x in bbox_yup_hi],
            "base_clip_y_yup": round(base_clip_z, 5),
        },
        "come": come_packed,
        "come_active": come_active_packed,
        "views": views_payload,
    }

    print("[6/6] Writing self-contained HTML...")
    html_str = build_html_document(
        payload=payload,
        polar_svg=polar_svg,
        opac_hist_svg=opac_hist_svg,
        s3_01_summary=s3_01_summary,
        s3_02_summary=s3_02_summary,
        manifest_rows=manifest_rows,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_str, encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.2f}s -> {out_path} ({fmt_bytes(out_path.stat().st_size)})")


if __name__ == "__main__":
    main()
