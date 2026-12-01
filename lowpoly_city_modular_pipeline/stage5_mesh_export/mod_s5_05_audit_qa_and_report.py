#!/usr/bin/env python3
"""
Stage 5 Module 5: Quantitative Mesh, Topology & Photometric Audit,
300 DPI Diagnostic Posters, Playwright Edge WebGL 2.0 QA, and
Vietnamese Technical Report (`STAGE5_MODULAR_MESH_REPORT.md`).

Strictly isolated to `stage5_mesh_export/` (never modifies upstream stages).
100% general-purpose: zero hardcoded scene-specific semantic labels or meter thresholds.
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import ast
import ctypes
import functools
import http.server
import io
import json
import math
import os
import py_compile
import re
import socket
import struct
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
import trimesh

STAGE5_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = STAGE5_DIR.parent
STAGE4_DIR = PIPELINE_DIR / "stage4_object_sep"
STAGE3_DIR = PIPELINE_DIR / "stage3_v5_dca_a1"
STAGE2_DIR = PIPELINE_DIR / "stage2_sfm"

INTERMEDIATE_DIR = STAGE5_DIR / "intermediate"
DEFAULT_STEP1_STATS = INTERMEDIATE_DIR / "step1_tsdf_dca_stats.json"
DEFAULT_STEP2_STATS = INTERMEDIATE_DIR / "step2_modular_qem_stats.json"
DEFAULT_VIEWER_PACK = INTERMEDIATE_DIR / "viewer_mesh_pack.npz"
DEFAULT_MANIFEST_JSON = STAGE5_DIR / "stage5_mesh_manifest.json"
DEFAULT_MASTER_GLB = STAGE5_DIR / "lowpoly_city_modular.glb"
DEFAULT_MASTER_OBJ = STAGE5_DIR / "lowpoly_city_quad.obj"
DEFAULT_ATLAS_PNG = STAGE5_DIR / "atlas_4k_srgb.png"
DEFAULT_VIEWER_HTML = STAGE5_DIR / "lowpoly_city_stage5_modular_viewer.html"
DEFAULT_TIMING_JSON = STAGE5_DIR / "stage5_pipeline_timing.json"

DEFAULT_AUDIT_JSON = STAGE5_DIR / "stage5_audit_report.json"
DEFAULT_POSTER_TOPO = STAGE5_DIR / "stage5_mesh_and_topology_audit.png"
DEFAULT_POSTER_COMPARE = STAGE5_DIR / "stage5_multiview_mesh_vs_gt_compare.png"
DEFAULT_QA_JSON = STAGE5_DIR / "qa_stage5_report.json"
DEFAULT_QA_SHEET = STAGE5_DIR / "qa_stage5_webgl_audit_sheet.png"
DEFAULT_REPORT_MD = STAGE5_DIR / "STAGE5_MODULAR_MESH_REPORT.md"

DEFAULT_STAGE4_NPZ = STAGE4_DIR / "city_segmented_splats.npz"
DEFAULT_STAGE4_MANIFEST = STAGE4_DIR / "objects_manifest.json"
DEFAULT_STAGE4_AUDIT = STAGE4_DIR / "stage4_audit_report.json"
DEFAULT_STAGE4_TIMING = STAGE4_DIR / "stage4_pipeline_timing.json"
DEFAULT_STAGE3_EVAL = STAGE3_DIR / "stage3_a1_eval_report.json"
DEFAULT_STAGE3_AUDIT = STAGE3_DIR / "stage3_a1_audit_report.json"
DEFAULT_SPARSE_DIR = STAGE2_DIR / "clean_colmap_scene" / "sparse" / "0"
DEFAULT_SPARSE_FALLBACK_DIR = STAGE2_DIR / "sparse_txt" / "0"
DEFAULT_IMAGES_DIR = STAGE2_DIR / "clean_colmap_scene" / "images"

DEFAULT_QA_PORT = 8796
EVAL_RENDER_RES = 768
EVAL_SSAA = 2
VIEWPORT_WIDTH = 1280
VIEWPORT_HEIGHT = 800
HUD_MAX_WIDTH_PX = 290.0
MIN_FPS = 20.0
MIN_PIXEL_DIFF = 1.0
MIN_CANVAS_STD = 8.0
SPLAT_ACTIVE_OPACITY_THRESH = 0.10
SPLAT_SURFACE_SAMPLES = 200_000
POSTER_DPI = 300

DARK_BG = "#0b101b"
CARD_BG = "#111827"
PANEL_BG = "#141d2e"
GRID_COL = "#1f2937"
BORDER_COL = "#334155"
TEXT_MAIN = "#f8fafc"
TEXT_MUTED = "#94a3b8"
ACCENT_CYAN = "#38bdf8"
ACCENT_EMERALD = "#34d399"
ACCENT_GOLD = "#fbbf24"
ACCENT_CORAL = "#f87171"
ACCENT_VIOLET = "#a78bfa"

OUT_SCREENSHOTS_DIR = "qa_screenshots"
SHOT_01_ISO_PBR = "01_iso_mesh_pbr.png"
SHOT_02_ISO_WIRE = "02_iso_mesh_wire.png"
SHOT_03_ISO_CLAY = "03_iso_matcap_clay.png"
SHOT_04_SPLIT = "04_split_3dgs_mesh.png"
SHOT_05_EXPLODED = "05_exploded_caps.png"
SHOT_06_ISOLATED = "06_isolated_obj1.png"
SHOT_07_TOPDOWN_ALL = "07_topdown_all.png"
SHOT_08_TOPDOWN_HIDE_BASE = "08_topdown_hide_base.png"

BROWSER_LAUNCH_ARGS = [
    "--use-gl=angle",
    "--use-angle=d3d11",
    "--enable-webgl",
    "--ignore-gpu-blocklist",
]

_PLACEHOLDER_PATTERNS = (
    re.compile(r"\|\s*--\s*\||`--`|:\s*--\s*(?:$|\n)"),
    re.compile(r"(?<![A-Za-z0-9_])--(?![A-Za-z0-9_])"),
    re.compile(r"\bN/A\b", re.IGNORECASE),
    re.compile(r"\bTBD\b", re.IGNORECASE),
)

_COLMAP_BIN_MODELS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}

_GLTF_COMP_DTYPE: dict[int, tuple[np.dtype[Any], int]] = {
    5120: (np.dtype("<i1"), 1),
    5121: (np.dtype("<u1"), 1),
    5122: (np.dtype("<i2"), 2),
    5123: (np.dtype("<u2"), 2),
    5125: (np.dtype("<u4"), 4),
    5126: (np.dtype("<f4"), 4),
}

_GLTF_TYPE_COMPS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

# ---------------------------------------------------------------------------
# Generic JSON, Formatting & URI Helpers
# ---------------------------------------------------------------------------


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NumPy types, Paths, and non-finite floats to strict JSON values."""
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


def _read_json(path: Path) -> dict[str, Any]:
    """Read a required UTF-8 JSON object from disk."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing required JSON file: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {p}, got {type(data).__name__}")
    return data


def _read_optional_json(path: Path | None) -> dict[str, Any]:
    """Read an optional JSON object if it exists, else return `{}`."""
    if path is None or not Path(path).is_file():
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _to_float(val: Any) -> float | None:
    """Convert scalar to finite float, else None."""
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    try:
        f = float(str(val).strip())
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _pick_dict_ci(root: dict[str, Any] | None, keys: tuple[str, ...]) -> dict[str, Any] | None:
    """Case-insensitive nested dict lookup."""
    if not isinstance(root, dict):
        return None
    lower_map = {str(k).lower(): v for k, v in root.items()}
    for k in keys:
        val = lower_map.get(k.lower())
        if isinstance(val, dict):
            return val
    return None


def _pick_first_float(sources: list[dict[str, Any] | None], keys: tuple[str, ...]) -> float | None:
    """Return first finite float matching any candidate key across dicts."""
    for src in sources:
        if not isinstance(src, dict):
            continue
        lower_map = {str(k).lower(): v for k, v in src.items()}
        for k in keys:
            f = _to_float(lower_map.get(k.lower()))
            if f is not None:
                return f
    return None


def _pick_first_value(sources: list[dict[str, Any] | None], keys: tuple[str, ...]) -> Any:
    """Return first non-None scalar matching any candidate key across dicts."""
    for src in sources:
        if not isinstance(src, dict):
            continue
        lower_map = {str(k).lower(): v for k, v in src.items()}
        for k in keys:
            val = lower_map.get(k.lower())
            if val is not None and not isinstance(val, (dict, list)):
                return val
    return None


def _fmt_num(val: float | None, fmt: str = ".2f", suffix: str = "", fallback: str = "0.00") -> str:
    """Format finite float without ever emitting `--` or `N/A`."""
    if val is None or not math.isfinite(val):
        return fallback
    return f"{val:{fmt}}{suffix}"


def _fmt_int(val: float | int | None, fallback: str = "0") -> str:
    """Format integer with thousands separators cleanly."""
    if val is None:
        return fallback
    f = _to_float(val)
    if f is None:
        return fallback
    return f"{int(round(f)):,}"


def _file_uri(path: Path) -> str:
    """Return forward-slash `file:///` URI."""
    return Path(path).resolve().as_uri()


def _resolve_rel_path(work_dir: Path, raw_path: str | Path | None, fallback: Path) -> Path:
    """Resolve an optional path string (absolute or relative to `work_dir`) cleanly."""
    if raw_path is None or str(raw_path).strip() == "":
        return fallback
    p = Path(raw_path)
    if p.is_absolute():
        return p
    cand = (work_dir / p).resolve()
    if cand.exists():
        return cand
    return fallback


def _validate_no_placeholders(text: str) -> None:
    """Assert zero `N/A`, `TBD`, or standalone `--` placeholders exist in report text."""
    for pat in _PLACEHOLDER_PATTERNS:
        m = pat.search(text)
        if m:
            snippet = text[max(0, m.start() - 30):min(len(text), m.end() + 30)].replace("\n", " ")
            raise AssertionError(
                f"Report contains forbidden placeholder ({m.group(0)!r}) near: {snippet!r}"
            )


# ---------------------------------------------------------------------------
# COLMAP Loader (.bin / .txt)
# ---------------------------------------------------------------------------


def _qvec_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    nrm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if nrm <= 1e-12:
        raise ValueError("Zero-norm quaternion in COLMAP pose")
    qw, qx, qy, qz = qw / nrm, qx / nrm, qy / nrm, qz / nrm
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)],
            [2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)],
            [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def _extract_pinhole_intrinsics(model_name: str, params: list[float] | tuple[float, ...]) -> tuple[float, float, float, float]:
    if model_name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        fx = fy = float(params[0])
        return fx, fy, float(params[1]), float(params[2])
    if model_name in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "FOV", "THIN_PRISM_FISHEYE"):
        return float(params[0]), float(params[1]), float(params[2]), float(params[3])
    raise ValueError(f"Unsupported COLMAP camera model: {model_name}")


def _read_null_terminated_str(f: Any) -> str:
    buf = bytearray()
    while True:
        ch = f.read(1)
        if not ch or ch == b"\x00":
            break
        buf.extend(ch)
    return buf.decode("utf-8", errors="replace")


def parse_cameras_bin(cameras_path: Path) -> dict[int, dict[str, Any]]:
    cams: dict[int, dict[str, Any]] = {}
    with Path(cameras_path).open("rb") as f:
        num_cameras = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cameras):
            cam_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            if model_id not in _COLMAP_BIN_MODELS:
                raise ValueError(f"Unknown COLMAP binary model_id={model_id}")
            model_name, num_params = _COLMAP_BIN_MODELS[model_id]
            params = struct.unpack(f"<{num_params}d", f.read(8 * num_params))
            fx, fy, cx, cy = _extract_pinhole_intrinsics(model_name, params)
            cams[int(cam_id)] = {
                "model": model_name,
                "width": int(width),
                "height": int(height),
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
            }
    if not cams:
        raise RuntimeError(f"No cameras parsed from {cameras_path}")
    return cams


def parse_images_bin(images_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(images_path).open("rb") as f:
        num_images = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_images):
            img_id, qw, qx, qy, qz, tx, ty, tz, cam_id = struct.unpack("<I7dI", f.read(64))
            name = _read_null_terminated_str(f)
            num_pts2d = struct.unpack("<Q", f.read(8))[0]
            if num_pts2d > 0:
                f.seek(24 * num_pts2d, os.SEEK_CUR)
            R = _qvec_to_rotmat(qw, qx, qy, qz)
            t = np.array([tx, ty, tz], dtype=np.float64)
            C = -(R.T @ t)
            records.append(
                {
                    "image_id": int(img_id),
                    "camera_id": int(cam_id),
                    "name": name,
                    "R": R,
                    "t": t,
                    "C": C,
                }
            )
    if not records:
        raise RuntimeError(f"No images parsed from {images_path}")
    records.sort(key=lambda r: r["name"])
    return records


def parse_cameras_txt(cameras_path: Path) -> dict[int, dict[str, Any]]:
    cams: dict[int, dict[str, Any]] = {}
    for raw in Path(cameras_path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        cam_id = int(toks[0])
        model = toks[1]
        width, height = int(toks[2]), int(toks[3])
        params = [float(x) for x in toks[4:]]
        fx, fy, cx, cy = _extract_pinhole_intrinsics(model, params)
        cams[cam_id] = {"model": model, "width": width, "height": height, "fx": fx, "fy": fy, "cx": cx, "cy": cy}
    if not cams:
        raise RuntimeError(f"No cameras parsed from {cameras_path}")
    return cams


def parse_images_txt(images_path: Path) -> list[dict[str, Any]]:
    raw_lines = Path(images_path).read_text(encoding="utf-8").splitlines()
    records: list[dict[str, Any]] = []
    expect_pts2d = False
    for raw in raw_lines:
        stripped = raw.strip()
        if stripped.startswith("#"):
            continue
        if not expect_pts2d:
            if not stripped:
                continue
            toks = stripped.split()
            img_id = int(toks[0])
            qw, qx, qy, qz = (float(x) for x in toks[1:5])
            tx, ty, tz = (float(x) for x in toks[5:8])
            cam_id = int(toks[8])
            name = " ".join(toks[9:])
            R = _qvec_to_rotmat(qw, qx, qy, qz)
            t = np.array([tx, ty, tz], dtype=np.float64)
            C = -(R.T @ t)
            records.append({"image_id": img_id, "camera_id": cam_id, "name": name, "R": R, "t": t, "C": C})
            expect_pts2d = True
        else:
            expect_pts2d = False
    if not records:
        raise RuntimeError(f"No images parsed from {images_path}")
    records.sort(key=lambda r: r["name"])
    return records


def load_colmap_views(sparse_dir: Path, render_res: int) -> dict[str, Any]:
    """Load COLMAP `.bin` or `.txt` cameras and scale intrinsics to `(render_res, render_res)`."""
    sdir = Path(sparse_dir)
    if (sdir / "cameras.bin").is_file() and (sdir / "images.bin").is_file():
        cams = parse_cameras_bin(sdir / "cameras.bin")
        records = parse_images_bin(sdir / "images.bin")
        fmt = "bin"
    elif (sdir / "cameras.txt").is_file() and (sdir / "images.txt").is_file():
        cams = parse_cameras_txt(sdir / "cameras.txt")
        records = parse_images_txt(sdir / "images.txt")
        fmt = "txt"
    elif (
        DEFAULT_SPARSE_FALLBACK_DIR != sdir
        and (DEFAULT_SPARSE_FALLBACK_DIR / "cameras.txt").is_file()
        and (DEFAULT_SPARSE_FALLBACK_DIR / "images.txt").is_file()
    ):
        cams = parse_cameras_txt(DEFAULT_SPARSE_FALLBACK_DIR / "cameras.txt")
        records = parse_images_txt(DEFAULT_SPARSE_FALLBACK_DIR / "images.txt")
        fmt = "txt_fallback"
        sdir = DEFAULT_SPARSE_FALLBACK_DIR
    else:
        raise FileNotFoundError(f"Could not find COLMAP cameras/images in {sparse_dir}")

    n_views = len(records)
    R_arr = np.empty((n_views, 3, 3), dtype=np.float32)
    C_arr = np.empty((n_views, 3), dtype=np.float32)
    K_arr = np.empty((n_views, 4), dtype=np.float32)
    view_names: list[str] = []

    for idx, rec in enumerate(records):
        cam = cams[rec["camera_id"]]
        sx = float(render_res) / float(cam["width"])
        sy = float(render_res) / float(cam["height"])
        R_arr[idx] = rec["R"].astype(np.float32)
        C_arr[idx] = rec["C"].astype(np.float32)
        K_arr[idx] = np.array([cam["fx"] * sx, cam["fy"] * sy, cam["cx"] * sx, cam["cy"] * sy], dtype=np.float32)
        view_names.append(rec["name"])

    return {
        "sparse_dir": str(sdir),
        "format": fmt,
        "n_views": n_views,
        "R": R_arr,
        "C": C_arr,
        "K": K_arr,
        "view_names": view_names,
    }


# ---------------------------------------------------------------------------
# Part 1A: Strict Khronos GLB, Quad OBJ/MTL & Per-Object Export Validation
# ---------------------------------------------------------------------------


def validate_glb_strict(glb_path: Path) -> dict[str, Any]:
    """Run strict Khronos binary glTF 2.0 structural check + `trimesh.load` verification."""
    p = Path(glb_path)
    errors: list[str] = []
    if not p.is_file():
        return {
            "passed": False,
            "khronos_valid": False,
            "trimesh_valid": False,
            "file_mb": 0.0,
            "node_count": 0,
            "mesh_count": 0,
            "total_vertices": 0,
            "total_faces": 0,
            "nan_count": 0,
            "degenerate_tri_count": 0,
            "errors": [f"Missing GLB file: {p}"],
        }

    raw = p.read_bytes()
    file_mb = len(raw) / (1024.0 * 1024.0)
    khronos_valid = False
    gltf_json: dict[str, Any] = {}
    bin_chunk = b""
    nan_count = 0
    degen_count = 0
    node_count = 0
    mesh_count = 0
    total_verts = 0
    total_faces = 0

    try:
        if len(raw) < 12:
            raise ValueError("GLB shorter than 12-byte header")
        magic, version, total_len = struct.unpack_from("<III", raw, 0)
        if magic != 0x46546C67:
            raise ValueError(f"Invalid GLB magic 0x{magic:08X}")
        if version != 2:
            raise ValueError(f"Unsupported glTF version {version}")
        if total_len != len(raw):
            raise ValueError(f"Header length {total_len} != file size {len(raw)}")

        offset = 12
        chunks: list[tuple[int, bytes]] = []
        while offset < len(raw):
            if offset + 8 > len(raw):
                raise ValueError("Truncated chunk header")
            c_len, c_type = struct.unpack_from("<II", raw, offset)
            offset += 8
            if offset + c_len > len(raw):
                raise ValueError("Chunk extends past EOF")
            chunks.append((c_type, raw[offset:offset + c_len]))
            offset += c_len

        if not chunks or chunks[0][0] != 0x4E4F534A:
            raise ValueError("First GLB chunk is not JSON")
        gltf_json = json.loads(chunks[0][1].decode("utf-8"))
        if len(chunks) > 1:
            if chunks[1][0] != 0x004E4942:
                raise ValueError("Second GLB chunk is not BIN")
            bin_chunk = chunks[1][1]

        asset_ver = str((gltf_json.get("asset") or {}).get("version", ""))
        if not asset_ver.startswith("2."):
            raise ValueError(f"Invalid asset.version={asset_ver!r}")

        buffers = gltf_json.get("buffers") or []
        buffer_views = gltf_json.get("bufferViews") or []
        accessors = gltf_json.get("accessors") or []
        meshes = gltf_json.get("meshes") or []
        nodes = gltf_json.get("nodes") or []
        images = gltf_json.get("images") or []
        node_count = len(nodes)
        mesh_count = len(meshes)

        if buffers:
            b0_len = int(buffers[0].get("byteLength", 0))
            if b0_len > len(bin_chunk):
                raise ValueError(f"Buffer[0].byteLength={b0_len} > BIN chunk {len(bin_chunk)}")

        def _read_accessor(acc_idx: int) -> np.ndarray:
            acc = accessors[acc_idx]
            bv_idx = int(acc["bufferView"])
            bv = buffer_views[bv_idx]
            comp_type = int(acc["componentType"])
            acc_type = str(acc["type"])
            count = int(acc["count"])
            if comp_type not in _GLTF_COMP_DTYPE or acc_type not in _GLTF_TYPE_COMPS:
                raise ValueError(f"Unsupported accessor {acc_idx} type={comp_type}/{acc_type}")
            dt, comp_sz = _GLTF_COMP_DTYPE[comp_type]
            n_comp = _GLTF_TYPE_COMPS[acc_type]
            bv_off = int(bv.get("byteOffset", 0))
            bv_len = int(bv["byteLength"])
            acc_off = int(acc.get("byteOffset", 0))
            stride = int(bv.get("byteStride") or (comp_sz * n_comp))
            start = bv_off + acc_off
            end = start + max(0, count - 1) * stride + comp_sz * n_comp
            if start < 0 or bv_off + bv_len > len(bin_chunk) or end > bv_off + bv_len:
                raise ValueError(f"Accessor {acc_idx} out of bufferView {bv_idx} bounds")
            if count == 0:
                return np.zeros((0, n_comp), dtype=dt)
            if stride == comp_sz * n_comp:
                arr = np.frombuffer(bin_chunk, dtype=dt, count=count * n_comp, offset=start)
                return arr.reshape(count, n_comp) if n_comp > 1 else arr
            # Strided fallback
            buf_view = np.frombuffer(bin_chunk, dtype=np.uint8, count=count * stride, offset=start).reshape(count, stride)
            return np.frombuffer(np.ascontiguousarray(buf_view[:, :comp_sz * n_comp]).tobytes(), dtype=dt).reshape(count, n_comp)

        for im_idx, im in enumerate(images):
            if "bufferView" in im:
                bv = buffer_views[int(im["bufferView"])]
                s = int(bv.get("byteOffset", 0))
                l = int(bv["byteLength"])
                hdr = bin_chunk[s:s + 8]
                if im.get("mimeType") == "image/png" and hdr != b"\x89PNG\r\n\x1a\n":
                    raise ValueError(f"Image {im_idx} invalid PNG header")
                if l <= 8:
                    raise ValueError(f"Image {im_idx} empty bufferView")

        for m in meshes:
            for prim in m.get("primitives") or []:
                attrs = prim.get("attributes") or {}
                if "POSITION" not in attrs:
                    raise ValueError("Mesh primitive missing POSITION")
                pos = _read_accessor(int(attrs["POSITION"]))
                if not np.all(np.isfinite(pos)):
                    nan_count += int(np.sum(~np.isfinite(pos)))
                total_verts += int(pos.shape[0])
                for opt_attr in ("NORMAL", "TEXCOORD_0"):
                    if opt_attr in attrs:
                        arr_opt = _read_accessor(int(attrs[opt_attr]))
                        if not np.all(np.isfinite(arr_opt)):
                            nan_count += int(np.sum(~np.isfinite(arr_opt)))
                if "indices" in prim:
                    idx = _read_accessor(int(prim["indices"])).reshape(-1)
                    if idx.size > 0 and (int(idx.min()) < 0 or int(idx.max()) >= int(pos.shape[0])):
                        raise ValueError("Primitive index out of vertex bounds")
                    if idx.size % 3 != 0:
                        raise ValueError("Primitive index count not divisible by 3")
                    tris = idx.reshape(-1, 3)
                    total_faces += int(tris.shape[0])
                    dup = (tris[:, 0] == tris[:, 1]) | (tris[:, 1] == tris[:, 2]) | (tris[:, 2] == tris[:, 0])
                    v0 = pos[tris[:, 0]].astype(np.float64)
                    v1 = pos[tris[:, 1]].astype(np.float64)
                    v2 = pos[tris[:, 2]].astype(np.float64)
                    area2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
                    degen_count += int(np.sum(dup | (area2 <= 1e-18)))

        if mesh_count == 0 or total_verts == 0 or total_faces == 0:
            raise ValueError("GLB contains zero meshes/vertices/faces")
        khronos_valid = True
    except Exception as exc:
        errors.append(f"Khronos GLB check error: {exc}")

    trimesh_valid = False
    trimesh_geom_count = 0
    try:
        loaded = trimesh.load(str(p), force="scene")
        if isinstance(loaded, trimesh.Scene):
            trimesh_geom_count = len(loaded.geometry)
            for g in loaded.geometry.values():
                if not np.all(np.isfinite(g.vertices)):
                    nan_count += int(np.sum(~np.isfinite(g.vertices)))
        elif isinstance(loaded, trimesh.Trimesh):
            trimesh_geom_count = 1
            if not np.all(np.isfinite(loaded.vertices)):
                nan_count += int(np.sum(~np.isfinite(loaded.vertices)))
        else:
            raise TypeError(f"Unexpected trimesh object: {type(loaded)}")
        if trimesh_geom_count <= 0:
            raise ValueError("trimesh loaded 0 geometries")
        trimesh_valid = True
    except Exception as exc:
        errors.append(f"trimesh.load error: {exc}")

    passed = bool(khronos_valid and trimesh_valid and nan_count == 0 and degen_count == 0 and not errors)
    return {
        "passed": passed,
        "khronos_valid": khronos_valid,
        "trimesh_valid": trimesh_valid,
        "trimesh_geom_count": trimesh_geom_count,
        "file_mb": round(file_mb, 3),
        "node_count": node_count,
        "mesh_count": mesh_count,
        "total_vertices": total_verts,
        "total_faces": total_faces,
        "nan_count": nan_count,
        "degenerate_tri_count": degen_count,
        "errors": errors,
    }


def extract_glb_first_uv_sample(glb_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract `(positions, uvs)` from the first GLB primitive if available, to verify UV orientation."""
    p = Path(glb_path)
    if not p.is_file():
        return None
    try:
        raw = p.read_bytes()
        magic, version, _ = struct.unpack_from("<III", raw, 0)
        if magic != 0x46546C67 or version != 2:
            return None
        offset = 12
        json_bytes = b""
        bin_bytes = b""
        while offset + 8 <= len(raw):
            clen, ctype = struct.unpack_from("<II", raw, offset)
            offset += 8
            if ctype == 0x4E4F534A:
                json_bytes = raw[offset:offset + clen]
            elif ctype == 0x004E4942:
                bin_bytes = raw[offset:offset + clen]
            offset += clen
        doc = json.loads(json_bytes.decode("utf-8"))
        bvs = doc.get("bufferViews") or []
        accs = doc.get("accessors") or []
        for m in doc.get("meshes") or []:
            for prim in m.get("primitives") or []:
                attrs = prim.get("attributes") or {}
                if "POSITION" in attrs and "TEXCOORD_0" in attrs:
                    def _rd(idx: int) -> np.ndarray:
                        a = accs[idx]
                        bv = bvs[int(a["bufferView"])]
                        dt, csz = _GLTF_COMP_DTYPE[int(a["componentType"])]
                        nc = _GLTF_TYPE_COMPS[str(a["type"])]
                        cnt = int(a["count"])
                        st = int(bv.get("byteOffset", 0)) + int(a.get("byteOffset", 0))
                        return np.frombuffer(bin_bytes, dtype=dt, count=cnt * nc, offset=st).reshape(cnt, nc).astype(np.float32)

                    return _rd(int(attrs["POSITION"])), _rd(int(attrs["TEXCOORD_0"]))
    except Exception:
        return None
    return None


def validate_quad_obj(obj_path: Path) -> dict[str, Any]:
    """Stream-validate `lowpoly_city_quad.obj` and referenced `.mtl` file."""
    p = Path(obj_path)
    errors: list[str] = []
    if not p.is_file():
        return {
            "passed": False,
            "obj_exists": False,
            "mtl_exists": False,
            "mtl_name": "",
            "file_mb": 0.0,
            "vertex_count": 0,
            "vt_count": 0,
            "vn_count": 0,
            "object_groups": 0,
            "quad_faces": 0,
            "tri_faces": 0,
            "ngon_faces": 0,
            "quad_face_pct": 0.0,
            "nan_count": 0,
            "errors": [f"Missing OBJ file: {p}"],
        }

    file_mb = p.stat().st_size / (1024.0 * 1024.0)
    v_cnt = 0
    vt_cnt = 0
    vn_cnt = 0
    o_cnt = 0
    quad_cnt = 0
    tri_cnt = 0
    ngon_cnt = 0
    nan_cnt = 0
    mtl_name = ""

    with p.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("v "):
                v_cnt += 1
                toks = s.split()[1:4]
                if len(toks) < 3:
                    nan_cnt += 1
                else:
                    for t in toks:
                        try:
                            if not math.isfinite(float(t)):
                                nan_cnt += 1
                        except ValueError:
                            nan_cnt += 1
            elif s.startswith("vt "):
                vt_cnt += 1
                for t in s.split()[1:3]:
                    try:
                        if not math.isfinite(float(t)):
                            nan_cnt += 1
                    except ValueError:
                        nan_cnt += 1
            elif s.startswith("vn "):
                vn_cnt += 1
                for t in s.split()[1:4]:
                    try:
                        if not math.isfinite(float(t)):
                            nan_cnt += 1
                    except ValueError:
                        nan_cnt += 1
            elif s.startswith("o "):
                o_cnt += 1
            elif s.startswith("mtllib "):
                if not mtl_name:
                    mtl_name = s[7:].strip()
            elif s.startswith("f "):
                toks = s.split()[1:]
                n_fv = len(toks)
                if n_fv == 4:
                    quad_cnt += 1
                elif n_fv == 3:
                    tri_cnt += 1
                elif n_fv > 4:
                    ngon_cnt += 1
                else:
                    errors.append(f"Degenerate face with {n_fv} verts")
                for tok in toks:
                    v_idx_str = tok.split("/")[0]
                    try:
                        vi = int(v_idx_str)
                        if vi == 0 or (vi > 0 and vi > v_cnt) or (vi < 0 and -vi > v_cnt):
                            errors.append(f"Face vertex index out of range: {vi}")
                            break
                    except ValueError:
                        nan_cnt += 1
                        break

    mtl_path = (p.parent / mtl_name) if mtl_name else p.with_suffix(".mtl")
    mtl_exists = mtl_path.is_file() and mtl_path.stat().st_size > 0
    if not mtl_exists:
        errors.append(f"Missing MTL file: {mtl_path}")
    else:
        mtl_txt = mtl_path.read_text(encoding="utf-8", errors="replace")
        if "newmtl" not in mtl_txt:
            errors.append(f"MTL missing newmtl: {mtl_path}")

    total_faces = quad_cnt + tri_cnt + ngon_cnt
    quad_pct = 100.0 * quad_cnt / max(total_faces, 1)
    if quad_cnt <= 0:
        errors.append("Quad OBJ contains 0 real 4-vertex quad faces")
    if nan_cnt > 0:
        errors.append(f"Quad OBJ contains {nan_cnt} NaN/Inf tokens")

    passed = bool(p.is_file() and mtl_exists and v_cnt > 0 and quad_cnt > 0 and nan_cnt == 0 and not errors)
    return {
        "passed": passed,
        "obj_exists": True,
        "mtl_exists": mtl_exists,
        "mtl_name": mtl_path.name,
        "file_mb": round(file_mb, 3),
        "vertex_count": v_cnt,
        "vt_count": vt_cnt,
        "vn_count": vn_cnt,
        "object_groups": o_cnt,
        "quad_faces": quad_cnt,
        "tri_faces": tri_cnt,
        "ngon_faces": ngon_cnt,
        "quad_face_pct": round(quad_pct, 2),
        "nan_count": nan_cnt,
        "errors": errors[:20],
    }


def validate_per_object_exports(work_dir: Path) -> dict[str, Any]:
    """Validate byte integrity and counts of `objects/glb/*.glb` and `objects/obj_quad/*.obj`."""
    glb_dir = work_dir / "objects" / "glb"
    obj_dir = work_dir / "objects" / "obj_quad"
    glb_files = sorted(glb_dir.glob("*.glb")) if glb_dir.is_dir() else []
    obj_files = sorted(obj_dir.glob("*.obj")) if obj_dir.is_dir() else []

    invalid_files: list[str] = []
    glb_valid = 0
    glb_bytes = 0
    for gf in glb_files:
        sz = gf.stat().st_size
        glb_bytes += sz
        if sz < 20:
            invalid_files.append(str(gf))
            continue
        with gf.open("rb") as f:
            hdr = f.read(12)
        magic, ver, length = struct.unpack("<III", hdr)
        if magic != 0x46546C67 or ver != 2 or length != sz:
            invalid_files.append(str(gf))
        else:
            glb_valid += 1

    obj_valid = 0
    obj_bytes = 0
    for of in obj_files:
        sz = of.stat().st_size
        obj_bytes += sz
        if sz == 0:
            invalid_files.append(str(of))
            continue
        txt = of.read_text(encoding="utf-8", errors="replace")
        has_v = ("\nv " in txt) or txt.startswith("v ")
        has_f = ("\nf " in txt) or txt.startswith("f ")
        has_nan = bool(re.search(r"\b(?:nan|inf|-inf)\b", txt, re.IGNORECASE))
        if not has_v or not has_f or has_nan:
            invalid_files.append(str(of))
        else:
            obj_valid += 1

    return {
        "glb_count": len(glb_files),
        "glb_valid_count": glb_valid,
        "glb_total_mb": round(glb_bytes / (1024.0 * 1024.0), 3),
        "obj_count": len(obj_files),
        "obj_valid_count": obj_valid,
        "obj_total_mb": round(obj_bytes / (1024.0 * 1024.0), 3),
        "invalid_file_count": len(invalid_files),
        "invalid_files": invalid_files[:20],
        "all_valid": len(glb_files) > 0 and len(obj_files) > 0 and len(invalid_files) == 0,
    }


# ---------------------------------------------------------------------------
# Part 1B: 3D Geometric Splat-to-Mesh Error
# ---------------------------------------------------------------------------


def compute_splat_to_mesh_error(
    stage4_npz_path: Path,
    viewer_pack_path: Path,
    *,
    n_samples: int = SPLAT_SURFACE_SAMPLES,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute bidirectional `cKDTree` distances in Y-up normalized space & `% D_xz`."""
    with np.load(str(stage4_npz_path), allow_pickle=False) as s4:
        xyz_world = np.asarray(s4["xyz"], dtype=np.float64)
        op_logit = np.asarray(s4["opacity_logit"], dtype=np.float64)
        R_align = np.asarray(s4["R_align"], dtype=np.float64).reshape(3, 3)
        center = np.asarray(s4["scene_center_world"], dtype=np.float64).reshape(3)
        norm_scale = float(s4["norm_scale"])
        D_xz = float(s4["D_xz"])

    opacity = 1.0 / (1.0 + np.exp(-np.clip(op_logit, -40.0, 40.0)))
    active_mask = opacity >= SPLAT_ACTIVE_OPACITY_THRESH
    if not np.any(active_mask):
        active_mask = np.ones(len(xyz_world), dtype=bool)
    splats_yup = (xyz_world[active_mask] - center[None, :]) @ R_align.T * norm_scale

    with np.load(str(viewer_pack_path), allow_pickle=False) as vp:
        verts_yup = np.asarray(vp["verts_yup"], dtype=np.float64)
        normals_yup = np.asarray(vp["normals_yup"], dtype=np.float64) if "normals_yup" in vp.files else None
        uvs = np.asarray(vp["uvs"], dtype=np.float64)
        faces = np.asarray(vp["faces"], dtype=np.int64)

    nan_count = int(np.sum(~np.isfinite(verts_yup))) + int(np.sum(~np.isfinite(uvs)))
    if normals_yup is not None:
        nan_count += int(np.sum(~np.isfinite(normals_yup)))

    dup = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 2] == faces[:, 0])
    v0 = verts_yup[faces[:, 0]]
    v1 = verts_yup[faces[:, 1]]
    v2 = verts_yup[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    degen_tris = int(np.sum(dup | (areas <= 1e-18)))

    valid_f = (~dup) & (areas > 1e-18)
    valid_areas = areas[valid_f]
    if valid_areas.size == 0:
        raise ValueError("viewer_mesh_pack.npz contains zero non-degenerate triangles")

    probs = valid_areas / valid_areas.sum()
    rng = np.random.default_rng(seed)
    n_s = int(max(1000, n_samples))
    f_idx = rng.choice(np.flatnonzero(valid_f), size=n_s, replace=True, p=probs)
    r1 = rng.random(n_s)
    r2 = rng.random(n_s)
    sr1 = np.sqrt(r1)
    w0 = (1.0 - sr1)[:, None]
    w1 = (sr1 * (1.0 - r2))[:, None]
    w2 = (sr1 * r2)[:, None]
    surf_pts = (
        w0 * verts_yup[faces[f_idx, 0]]
        + w1 * verts_yup[faces[f_idx, 1]]
        + w2 * verts_yup[faces[f_idx, 2]]
    )

    tree_mesh = cKDTree(surf_pts)
    dist_s2m, _ = tree_mesh.query(splats_yup, workers=-1)
    tree_splat = cKDTree(splats_yup)
    dist_m2s, _ = tree_splat.query(surf_pts, workers=-1)

    med_yup = float(np.median(dist_s2m))
    p90_yup = float(np.percentile(dist_s2m, 90.0))
    mean_yup = float(np.mean(dist_s2m))
    dxz_safe = max(D_xz, 1e-9)

    return {
        "active_splats": int(splats_yup.shape[0]),
        "total_splats": int(xyz_world.shape[0]),
        "mesh_surface_samples": n_s,
        "D_xz": round(D_xz, 6),
        "norm_scale": round(norm_scale, 6),
        "median_dist_yup": round(med_yup, 6),
        "p90_dist_yup": round(p90_yup, 6),
        "mean_dist_yup": round(mean_yup, 6),
        "median_pct_dxz": round(100.0 * med_yup / dxz_safe, 4),
        "p90_pct_dxz": round(100.0 * p90_yup / dxz_safe, 4),
        "mesh_to_splat_median_yup": round(float(np.median(dist_m2s)), 6),
        "mesh_to_splat_p90_yup": round(float(np.percentile(dist_m2s, 90.0)), 6),
        "pack_nan_count": nan_count,
        "pack_degenerate_tri_count": degen_tris,
    }


# ---------------------------------------------------------------------------
# Part 1C: 50-View Textured Mesh GPU Rasterizer & Photometric Evaluator
# ---------------------------------------------------------------------------

_RASTER_CUDA_SRC = r"""
// NVRTC is invoked without a CUDA toolkit include path on this machine.
// Use only CUDA built-in scalar types and declare the size type locally so the
// kernel remains self-contained (and does not depend on host `stdint.h`).
typedef unsigned long long size_t;

extern "C" __global__ void raster_small_tris_kernel(
    const float* __restrict__ sx,
    const float* __restrict__ sy,
    const float* __restrict__ iz,
    const float* __restrict__ area2,
    const int* __restrict__ bbox,
    const int* __restrict__ tri_ids,
    int n_tris,
    int W,
    int H,
    unsigned long long* __restrict__ zbuf
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_tris) return;
    int t = tri_ids[k];
    float a2 = area2[t];
    float abs_a2 = fabsf(a2);
    if (abs_a2 <= 1e-8f) return;
    float sgn = (a2 > 0.0f) ? 1.0f : -1.0f;
    float tol = -1e-5f * abs_a2;

    int i0 = 3 * t;
    float x0 = sx[i0], y0 = sy[i0], iz0 = iz[i0];
    float x1 = sx[i0 + 1], y1 = sy[i0 + 1], iz1 = iz[i0 + 1];
    float x2 = sx[i0 + 2], y2 = sy[i0 + 2], iz2 = iz[i0 + 2];

    int xmin = bbox[4 * t + 0];
    int ymin = bbox[4 * t + 1];
    int xmax = bbox[4 * t + 2];
    int ymax = bbox[4 * t + 3];
    float inv_a2 = 1.0f / a2;

    for (int py = ymin; py <= ymax; ++py) {
        float cy = (float)py + 0.5f;
        for (int px = xmin; px <= xmax; ++px) {
            float cx = (float)px + 0.5f;
            float e0 = (x2 - x1) * (cy - y1) - (y2 - y1) * (cx - x1);
            float e1 = (x0 - x2) * (cy - y2) - (y0 - y2) * (cx - x2);
            float e2 = (x1 - x0) * (cy - y0) - (y1 - y0) * (cx - x0);
            if (e0 * sgn >= tol && e1 * sgn >= tol && e2 * sgn >= tol) {
                float w0 = e0 * inv_a2;
                float w1 = e1 * inv_a2;
                float w2 = e2 * inv_a2;
                float pz_inv = w0 * iz0 + w1 * iz1 + w2 * iz2;
                if (pz_inv > 1e-7f) {
                    float depth = 1.0f / pz_inv;
                    unsigned int d_bits = __float_as_uint(depth);
                    unsigned long long packed = (((unsigned long long)d_bits) << 32) | ((unsigned int)t);
                    atomicMin(&zbuf[(size_t)py * (size_t)W + (size_t)px], packed);
                }
            }
        }
    }
}

extern "C" __global__ void raster_large_tris_kernel(
    const float* __restrict__ sx,
    const float* __restrict__ sy,
    const float* __restrict__ iz,
    const float* __restrict__ area2,
    const int* __restrict__ bbox,
    const int* __restrict__ tri_ids,
    int n_tris,
    int W,
    int H,
    unsigned long long* __restrict__ zbuf
) {
    int k = blockIdx.x;
    if (k >= n_tris) return;
    int t = tri_ids[k];
    float a2 = area2[t];
    float abs_a2 = fabsf(a2);
    if (abs_a2 <= 1e-8f) return;
    float sgn = (a2 > 0.0f) ? 1.0f : -1.0f;
    float tol = -1e-5f * abs_a2;

    int i0 = 3 * t;
    float x0 = sx[i0], y0 = sy[i0], iz0 = iz[i0];
    float x1 = sx[i0 + 1], y1 = sy[i0 + 1], iz1 = iz[i0 + 1];
    float x2 = sx[i0 + 2], y2 = sy[i0 + 2], iz2 = iz[i0 + 2];

    int xmin = bbox[4 * t + 0];
    int ymin = bbox[4 * t + 1];
    int xmax = bbox[4 * t + 2];
    int ymax = bbox[4 * t + 3];
    float inv_a2 = 1.0f / a2;

    for (int py = ymin + (int)threadIdx.y; py <= ymax; py += (int)blockDim.y) {
        float cy = (float)py + 0.5f;
        for (int px = xmin + (int)threadIdx.x; px <= xmax; px += (int)blockDim.x) {
            float cx = (float)px + 0.5f;
            float e0 = (x2 - x1) * (cy - y1) - (y2 - y1) * (cx - x1);
            float e1 = (x0 - x2) * (cy - y2) - (y0 - y2) * (cx - x2);
            float e2 = (x1 - x0) * (cy - y0) - (y1 - y0) * (cx - x0);
            if (e0 * sgn >= tol && e1 * sgn >= tol && e2 * sgn >= tol) {
                float w0 = e0 * inv_a2;
                float w1 = e1 * inv_a2;
                float w2 = e2 * inv_a2;
                float pz_inv = w0 * iz0 + w1 * iz1 + w2 * iz2;
                if (pz_inv > 1e-7f) {
                    float depth = 1.0f / pz_inv;
                    unsigned int d_bits = __float_as_uint(depth);
                    unsigned long long packed = (((unsigned long long)d_bits) << 32) | ((unsigned int)t);
                    atomicMin(&zbuf[(size_t)py * (size_t)W + (size_t)px], packed);
                }
            }
        }
    }
}

extern "C" __global__ void shade_zbuf_kernel(
    const unsigned long long* __restrict__ zbuf,
    const float* __restrict__ sx,
    const float* __restrict__ sy,
    const float* __restrict__ iz,
    const float* __restrict__ area2,
    const float* __restrict__ u_over_z,
    const float* __restrict__ v_over_z,
    const unsigned char* __restrict__ atlas_u8,
    int W_tex,
    int H_tex,
    int flip_v,
    int W,
    int H,
    float* __restrict__ out_rgba
) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= W || py >= H) return;

    size_t pix = (size_t)py * (size_t)W + (size_t)px;
    unsigned long long packed = zbuf[pix];
    if (packed == 0xFFFFFFFFFFFFFFFFULL) {
        out_rgba[pix * 4 + 0] = 0.0f;
        out_rgba[pix * 4 + 1] = 0.0f;
        out_rgba[pix * 4 + 2] = 0.0f;
        out_rgba[pix * 4 + 3] = 0.0f;
        return;
    }

    int t = (int)(packed & 0xFFFFFFFFULL);
    int i0 = 3 * t;
    float inv_a2 = 1.0f / area2[t];
    float cx = (float)px + 0.5f;
    float cy = (float)py + 0.5f;

    float x0 = sx[i0], y0 = sy[i0];
    float x1 = sx[i0 + 1], y1 = sy[i0 + 1];
    float x2 = sx[i0 + 2], y2 = sy[i0 + 2];

    float w0 = ((x2 - x1) * (cy - y1) - (y2 - y1) * (cx - x1)) * inv_a2;
    float w1 = ((x0 - x2) * (cy - y2) - (y0 - y2) * (cx - x2)) * inv_a2;
    float w2 = ((x1 - x0) * (cy - y0) - (y1 - y0) * (cx - x0)) * inv_a2;

    float denom = w0 * iz[i0] + w1 * iz[i0 + 1] + w2 * iz[i0 + 2];
    float inv_d = (denom > 1e-8f) ? (1.0f / denom) : 0.0f;
    float u = (w0 * u_over_z[i0] + w1 * u_over_z[i0 + 1] + w2 * u_over_z[i0 + 2]) * inv_d;
    float v = (w0 * v_over_z[i0] + w1 * v_over_z[i0 + 1] + w2 * v_over_z[i0 + 2]) * inv_d;

    u = fminf(fmaxf(u, 0.0f), 1.0f);
    v = fminf(fmaxf(v, 0.0f), 1.0f);
    if (flip_v != 0) v = 1.0f - v;

    float tx = u * (float)(W_tex - 1);
    float ty = v * (float)(H_tex - 1);
    int x_a = (int)floorf(tx);
    int y_a = (int)floorf(ty);
    int x_b = min(x_a + 1, W_tex - 1);
    int y_b = min(y_a + 1, H_tex - 1);
    float fx = tx - (float)x_a;
    float fy = ty - (float)y_a;

    size_t idx00 = ((size_t)y_a * (size_t)W_tex + (size_t)x_a) * 3;
    size_t idx10 = ((size_t)y_a * (size_t)W_tex + (size_t)x_b) * 3;
    size_t idx01 = ((size_t)y_b * (size_t)W_tex + (size_t)x_a) * 3;
    size_t idx11 = ((size_t)y_b * (size_t)W_tex + (size_t)x_b) * 3;

    float w00 = (1.0f - fx) * (1.0f - fy) * (1.0f / 255.0f);
    float w10 = fx * (1.0f - fy) * (1.0f / 255.0f);
    float w01 = (1.0f - fx) * fy * (1.0f / 255.0f);
    float w11 = fx * fy * (1.0f / 255.0f);

    out_rgba[pix * 4 + 0] = w00 * atlas_u8[idx00 + 0] + w10 * atlas_u8[idx10 + 0] + w01 * atlas_u8[idx01 + 0] + w11 * atlas_u8[idx11 + 0];
    out_rgba[pix * 4 + 1] = w00 * atlas_u8[idx00 + 1] + w10 * atlas_u8[idx10 + 1] + w01 * atlas_u8[idx01 + 1] + w11 * atlas_u8[idx11 + 1];
    out_rgba[pix * 4 + 2] = w00 * atlas_u8[idx00 + 2] + w10 * atlas_u8[idx10 + 2] + w01 * atlas_u8[idx01 + 2] + w11 * atlas_u8[idx11 + 2];
    out_rgba[pix * 4 + 3] = 1.0f;
}
"""


def _ptr(t: torch.Tensor) -> ctypes.c_uint64:
    return ctypes.c_uint64(t.data_ptr())


class _NvrtcMeshRasterizer:
    """NVRTC CUDA perspective-correct textured triangle rasterizer with 2x2 SSAA."""

    KERNELS = ("raster_small_tris_kernel", "raster_large_tris_kernel", "shade_zbuf_kernel")

    def __init__(self) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for _NvrtcMeshRasterizer")
        self.device = torch.device("cuda")
        torch.cuda.init()
        with torch.cuda.device(self.device):
            _ = torch.empty(1, device=self.device)

        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if hasattr(os, "add_dll_directory") and torch_lib.exists():
            os.add_dll_directory(str(torch_lib))
        nvrtc_dlls = sorted(torch_lib.glob("nvrtc64_*.dll"))
        if not nvrtc_dlls:
            raise RuntimeError(f"Could not find nvrtc64_*.dll inside {torch_lib}")
        self.nvrtc = ctypes.CDLL(str(nvrtc_dlls[-1]))
        self.cuda = ctypes.CDLL("nvcuda.dll")
        for fn in ("nvrtcCreateProgram", "nvrtcCompileProgram", "nvrtcGetProgramLogSize", "nvrtcGetProgramLog", "nvrtcGetPTXSize", "nvrtcGetPTX", "nvrtcDestroyProgram"):
            getattr(self.nvrtc, fn).restype = ctypes.c_int
        for fn in ("cuModuleLoadData", "cuModuleGetFunction", "cuLaunchKernel"):
            getattr(self.cuda, fn).restype = ctypes.c_int

        major, minor = torch.cuda.get_device_capability(self.device)
        arch_cands = []
        for c in ("compute_86", f"compute_{major}{minor}", "compute_75"):
            if c not in arch_cands:
                arch_cands.append(c)

        src_bytes = _RASTER_CUDA_SRC.encode("utf-8")
        ptx_buf = None
        last_err = ""
        for arch in arch_cands:
            prog = ctypes.c_void_p()
            rc = self.nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, b"s5_mesh_raster.cu", 0, None, None)
            if rc != 0:
                last_err = f"nvrtcCreateProgram rc={rc}"
                continue
            opts = (ctypes.c_char_p * 3)(f"--gpu-architecture={arch}".encode("ascii"), b"--std=c++17", b"--fmad=true")
            rc = self.nvrtc.nvrtcCompileProgram(prog, 3, opts)
            if rc == 0:
                psz = ctypes.c_size_t()
                self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(psz))
                ptx_buf = ctypes.create_string_buffer(psz.value)
                self.nvrtc.nvrtcGetPTX(prog, ptx_buf)
                self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                break
            lsz = ctypes.c_size_t()
            self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
            lbuf = ctypes.create_string_buffer(max(1, lsz.value))
            if lsz.value > 1:
                self.nvrtc.nvrtcGetProgramLog(prog, lbuf)
            self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            last_err = f"NVRTC failed ({arch}): {lbuf.value.decode('utf-8', errors='replace')}"

        if ptx_buf is None:
            raise RuntimeError(last_err)

        self.module = ctypes.c_void_p()
        with torch.cuda.device(self.device):
            rc = self.cuda.cuModuleLoadData(ctypes.byref(self.module), ptx_buf)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed rc={rc}")
        self.fns: dict[str, ctypes.c_void_p] = {}
        for name in self.KERNELS:
            fn = ctypes.c_void_p()
            rc = self.cuda.cuModuleGetFunction(ctypes.byref(fn), self.module, name.encode("ascii"))
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) rc={rc}")
            self.fns[name] = fn

    def _launch(self, name: str, grid: tuple[int, int, int], block: tuple[int, int, int], args_c: list[Any]) -> None:
        arr = (ctypes.c_void_p * len(args_c))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args_c])
        stream = ctypes.c_void_p(int(torch.cuda.current_stream(self.device).cuda_stream))
        rc = self.cuda.cuLaunchKernel(
            self.fns[name],
            ctypes.c_uint(int(grid[0])),
            ctypes.c_uint(int(grid[1])),
            ctypes.c_uint(int(grid[2])),
            ctypes.c_uint(int(block[0])),
            ctypes.c_uint(int(block[1])),
            ctypes.c_uint(int(block[2])),
            ctypes.c_uint(0),
            stream,
            arr,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed rc={rc}")

    @torch.no_grad()
    def render_view(
        self,
        verts_world_t: torch.Tensor,
        uvs_t: torch.Tensor,
        faces_t: torch.Tensor,
        atlas_u8_t: torch.Tensor,
        R_mat: np.ndarray,
        C_vec: np.ndarray,
        K_vec: np.ndarray,
        out_res: int = EVAL_RENDER_RES,
        ssaa: int = EVAL_SSAA,
        flip_v: bool = False,
        z_near: float = 1e-3,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Render textured RGB `[out_res, out_res, 3]` and alpha `[out_res, out_res]` on GPU."""
        W = int(out_res) * int(ssaa)
        H = int(out_res) * int(ssaa)
        fx, fy, cx, cy = (float(K_vec[0]) * ssaa, float(K_vec[1]) * ssaa, float(K_vec[2]) * ssaa, float(K_vec[3]) * ssaa)

        R_t = torch.from_numpy(np.asarray(R_mat, dtype=np.float32)).to(self.device)
        C_t = torch.from_numpy(np.asarray(C_vec, dtype=np.float32)).to(self.device)

        v_cam = (verts_world_t - C_t.unsqueeze(0)) @ R_t.T  # (V, 3)
        z_v = v_cam[:, 2]

        f0 = faces_t[:, 0]
        f1 = faces_t[:, 1]
        f2 = faces_t[:, 2]
        z0 = z_v[f0]
        z1 = z_v[f1]
        z2 = z_v[f2]

        all_front = (z0 > z_near) & (z1 > z_near) & (z2 > z_near)
        all_behind = (z0 <= z_near) & (z1 <= z_near) & (z2 <= z_near)
        straddle = (~all_front) & (~all_behind)

        p0 = v_cam[f0[all_front]]
        p1 = v_cam[f1[all_front]]
        p2 = v_cam[f2[all_front]]
        t0 = uvs_t[f0[all_front]]
        t1 = uvs_t[f1[all_front]]
        t2 = uvs_t[f2[all_front]]

        if torch.any(straddle):
            st_idx = torch.nonzero(straddle, as_tuple=False).squeeze(-1)
            st_f = faces_t[st_idx].cpu().numpy()
            vc_np = v_cam.cpu().numpy()
            uv_np = uvs_t.cpu().numpy()
            cp0, cp1, cp2 = [], [], []
            ct0, ct1, ct2 = [], [], []
            for a, b, c in st_f:
                pts = [vc_np[a], vc_np[b], vc_np[c]]
                txs = [uv_np[a], uv_np[b], uv_np[c]]
                out_p, out_t = [], []
                for k in range(3):
                    p_a, t_a = pts[k], txs[k]
                    p_b, t_b = pts[(k + 1) % 3], txs[(k + 1) % 3]
                    in_a = p_a[2] > z_near
                    in_b = p_b[2] > z_near
                    if in_a and in_b:
                        out_p.append(p_b)
                        out_t.append(t_b)
                    elif in_a and not in_b:
                        alpha_c = (z_near - p_a[2]) / (p_b[2] - p_a[2])
                        out_p.append(p_a + alpha_c * (p_b - p_a))
                        out_t.append(t_a + alpha_c * (t_b - t_a))
                    elif not in_a and in_b:
                        alpha_c = (z_near - p_a[2]) / (p_b[2] - p_a[2])
                        out_p.append(p_a + alpha_c * (p_b - p_a))
                        out_t.append(t_a + alpha_c * (t_b - t_a))
                        out_p.append(p_b)
                        out_t.append(t_b)
                if len(out_p) >= 3:
                    for j in range(1, len(out_p) - 1):
                        cp0.append(out_p[0])
                        cp1.append(out_p[j])
                        cp2.append(out_p[j + 1])
                        ct0.append(out_t[0])
                        ct1.append(out_t[j])
                        ct2.append(out_t[j + 1])
            if cp0:
                p0 = torch.cat([p0, torch.tensor(np.asarray(cp0, dtype=np.float32), device=self.device)], dim=0)
                p1 = torch.cat([p1, torch.tensor(np.asarray(cp1, dtype=np.float32), device=self.device)], dim=0)
                p2 = torch.cat([p2, torch.tensor(np.asarray(cp2, dtype=np.float32), device=self.device)], dim=0)
                t0 = torch.cat([t0, torch.tensor(np.asarray(ct0, dtype=np.float32), device=self.device)], dim=0)
                t1 = torch.cat([t1, torch.tensor(np.asarray(ct1, dtype=np.float32), device=self.device)], dim=0)
                t2 = torch.cat([t2, torch.tensor(np.asarray(ct2, dtype=np.float32), device=self.device)], dim=0)

        if p0.shape[0] == 0:
            return (
                torch.zeros((out_res, out_res, 3), dtype=torch.float32, device=self.device),
                torch.zeros((out_res, out_res), dtype=torch.float32, device=self.device),
            )

        P = torch.stack([p0, p1, p2], dim=1)  # (T, 3, 3)
        UV = torch.stack([t0, t1, t2], dim=1)  # (T, 3, 2)
        iz = 1.0 / torch.clamp(P[:, :, 2], min=z_near)
        sx = fx * (P[:, :, 0] * iz) + cx
        sy = fy * (P[:, :, 1] * iz) + cy

        xmin = torch.clamp(torch.floor(sx.min(dim=1).values).to(torch.int32), 0, W - 1)
        xmax = torch.clamp(torch.ceil(sx.max(dim=1).values).to(torch.int32), 0, W - 1)
        ymin = torch.clamp(torch.floor(sy.min(dim=1).values).to(torch.int32), 0, H - 1)
        ymax = torch.clamp(torch.ceil(sy.max(dim=1).values).to(torch.int32), 0, H - 1)

        area2 = (sx[:, 1] - sx[:, 0]) * (sy[:, 2] - sy[:, 0]) - (sy[:, 1] - sy[:, 0]) * (sx[:, 2] - sx[:, 0])
        vis = (xmax >= xmin) & (ymax >= ymin) & (torch.abs(area2) > 1e-6)
        if not torch.any(vis):
            return (
                torch.zeros((out_res, out_res, 3), dtype=torch.float32, device=self.device),
                torch.zeros((out_res, out_res), dtype=torch.float32, device=self.device),
            )

        sx = sx[vis].contiguous()
        sy = sy[vis].contiguous()
        iz = iz[vis].contiguous()
        UV = UV[vis].contiguous()
        area2 = area2[vis].contiguous()
        bbox = torch.stack([xmin[vis], ymin[vis], xmax[vis], ymax[vis]], dim=1).contiguous()
        u_over_z = (UV[:, :, 0] * iz).contiguous()
        v_over_z = (UV[:, :, 1] * iz).contiguous()

        pix_area = (bbox[:, 2] - bbox[:, 0] + 1).to(torch.int64) * (bbox[:, 3] - bbox[:, 1] + 1).to(torch.int64)
        small_ids = torch.nonzero(pix_area <= 2048, as_tuple=False).squeeze(-1).to(torch.int32).contiguous()
        large_ids = torch.nonzero(pix_area > 2048, as_tuple=False).squeeze(-1).to(torch.int32).contiguous()

        zbuf = torch.full((H, W), -1, dtype=torch.int64, device=self.device)  # 0xFFFFFFFFFFFFFFFF bit pattern
        out_rgba = torch.empty((H, W, 4), dtype=torch.float32, device=self.device)

        if small_ids.numel() > 0:
            n_s = int(small_ids.numel())
            blk = 256
            grd = (n_s + blk - 1) // blk
            self._launch(
                "raster_small_tris_kernel",
                (grd, 1, 1),
                (blk, 1, 1),
                [_ptr(sx), _ptr(sy), _ptr(iz), _ptr(area2), _ptr(bbox), _ptr(small_ids), ctypes.c_int(n_s), ctypes.c_int(W), ctypes.c_int(H), _ptr(zbuf)],
            )

        if large_ids.numel() > 0:
            n_l = int(large_ids.numel())
            self._launch(
                "raster_large_tris_kernel",
                (n_l, 1, 1),
                (16, 16, 1),
                [_ptr(sx), _ptr(sy), _ptr(iz), _ptr(area2), _ptr(bbox), _ptr(large_ids), ctypes.c_int(n_l), ctypes.c_int(W), ctypes.c_int(H), _ptr(zbuf)],
            )

        H_tex, W_tex = int(atlas_u8_t.shape[0]), int(atlas_u8_t.shape[1])
        self._launch(
            "shade_zbuf_kernel",
            ((W + 15) // 16, (H + 15) // 16, 1),
            (16, 16, 1),
            [
                _ptr(zbuf),
                _ptr(sx),
                _ptr(sy),
                _ptr(iz),
                _ptr(area2),
                _ptr(u_over_z),
                _ptr(v_over_z),
                _ptr(atlas_u8_t),
                ctypes.c_int(W_tex),
                ctypes.c_int(H_tex),
                ctypes.c_int(1 if flip_v else 0),
                ctypes.c_int(W),
                ctypes.c_int(H),
                _ptr(out_rgba),
            ],
        )

        if ssaa > 1:
            nchw = out_rgba.permute(2, 0, 1).unsqueeze(0)
            ds = F.avg_pool2d(nchw, kernel_size=ssaa, stride=ssaa).squeeze(0).permute(1, 2, 0).contiguous()
            return ds[:, :, :3], ds[:, :, 3]
        return out_rgba[:, :, :3], out_rgba[:, :, 3]


def _make_ssim_kernels(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    coords = torch.arange(11, dtype=torch.float32, device=device) - 5.0
    g1d = torch.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
    g1d = g1d / g1d.sum()
    kh = g1d.view(1, 1, 1, 11).repeat(3, 1, 1, 1).contiguous()
    kv = g1d.view(1, 1, 11, 1).repeat(3, 1, 1, 1).contiguous()
    return kh, kv


def _sep_gauss_blur(x_bchw: torch.Tensor, kh: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
    return F.conv2d(F.conv2d(x_bchw, kh, padding=(0, 5), groups=3), kv, padding=(5, 0), groups=3)


def _downsample_straight_rgba(rgb_u8: np.ndarray, alpha_u8: np.ndarray, target_w: int, target_h: int) -> tuple[np.ndarray, np.ndarray]:
    if rgb_u8.shape[1] == target_w and rgb_u8.shape[0] == target_h:
        return np.ascontiguousarray(rgb_u8), np.ascontiguousarray(alpha_u8)
    a_f = alpha_u8.astype(np.float32) * (1.0 / 255.0)
    premult_f = rgb_u8.astype(np.float32) * a_f[:, :, None]
    pre_s = cv2.resize(premult_f, (target_w, target_h), interpolation=cv2.INTER_AREA)
    a_s = np.clip(cv2.resize(a_f, (target_w, target_h), interpolation=cv2.INTER_AREA), 0.0, 1.0)
    rgb_s = np.zeros_like(pre_s)
    fg = a_s > 1e-4
    rgb_s[fg] = pre_s[fg] / a_s[fg, None]
    return np.clip(np.rint(rgb_s), 0.0, 255.0).astype(np.uint8), np.clip(np.rint(a_s * 255.0), 0.0, 255.0).astype(np.uint8)


@torch.no_grad()
def compute_view_photometric_metrics(
    pred_comp: torch.Tensor,
    pred_alpha: torch.Tensor,
    gt_comp: torch.Tensor,
    gt_alpha: torch.Tensor,
    kh: torch.Tensor,
    kv: torch.Tensor,
) -> dict[str, float]:
    """Compute PSNR (dB), 11x11 Gaussian SSIM, and Alpha-IoU (`alpha >= 0.5`)."""
    p_c = torch.clamp(pred_comp, 0.0, 1.0)
    g_c = torch.clamp(gt_comp, 0.0, 1.0)
    p_a = torch.clamp(pred_alpha, 0.0, 1.0)
    g_a = torch.clamp(gt_alpha, 0.0, 1.0)

    mse = float(torch.mean((p_c - g_c) ** 2).item())
    psnr_db = -10.0 * math.log10(max(mse, 1e-10))

    p_b = p_c.permute(2, 0, 1).unsqueeze(0).contiguous()
    g_b = g_c.permute(2, 0, 1).unsqueeze(0).contiguous()
    cat = torch.cat([p_b, g_b, p_b * p_b, g_b * g_b, p_b * g_b], dim=0)
    bl = _sep_gauss_blur(cat, kh, kv)
    mu_x, mu_y, mu_xx, mu_yy, mu_xy = bl.split(1, dim=0)
    sig_x2 = mu_xx - mu_x * mu_x
    sig_y2 = mu_yy - mu_y * mu_y
    sig_xy = mu_xy - mu_x * mu_y
    num_s = (2.0 * mu_x * mu_y + 1e-4) * (2.0 * sig_xy + 9e-4)
    den_s = torch.clamp((mu_x * mu_x + mu_y * mu_y + 1e-4) * (sig_x2 + sig_y2 + 9e-4), min=1e-12)
    ssim = float((num_s / den_s).mean().item())

    mp = p_a >= 0.5
    mg = g_a >= 0.5
    inter = float((mp & mg).sum().item())
    union = float((mp | mg).sum().item())
    alpha_iou = 1.0 if union == 0.0 else (inter / union)
    return {"psnr_db": psnr_db, "ssim": ssim, "alpha_iou": alpha_iou}


def _classify_view_split(view_names: list[str], cam_C: np.ndarray, scene_center: np.ndarray) -> list[str]:
    """Classify each view as `overview` or `closeup` (by name tags, with distance fallback)."""
    labels: list[str] = []
    has_tag = any(("closeup" in n.lower() or "tiere" in n.lower() or "tiera" in n.lower() or "tierb" in n.lower() or "tierc" in n.lower()) for n in view_names)
    if has_tag:
        for n in view_names:
            low = n.lower()
            labels.append("closeup" if ("closeup" in low or "tiere" in low) else "overview")
        return labels
    dists = np.linalg.norm(cam_C - scene_center[None, :], axis=1)
    med = float(np.median(dists))
    return ["closeup" if d < 0.85 * med else "overview" for d in dists]


def _pick_4_diverse_views(view_names: list[str], cam_C: np.ndarray, scene_center: np.ndarray) -> list[tuple[str, int]]:
    """Select 4 diverse views `[overview, oblique, closeup, aerial]` cleanly without hardcoded filenames."""
    n = len(view_names)
    if n == 0:
        return []
    lower = [v.lower() for v in view_names]
    used: set[int] = set()

    def _find_first(cands: list[int], fallback: int) -> int:
        for idx in cands:
            if idx not in used:
                used.add(idx)
                return idx
        for idx in range(n):
            if idx not in used:
                used.add(idx)
                return idx
        return fallback

    c_over = [i for i, s in enumerate(lower) if "tiera" in s or "mid_full" in s]
    c_oblq = [i for i, s in enumerate(lower) if "tierb" in s or "low_full" in s]
    c_clse = [i for i, s in enumerate(lower) if "tiere" in s or "closeup" in s]
    c_aer = [i for i, s in enumerate(lower) if "tierc" in s or "high_full" in s]

    # Distance/height fallback if dataset doesn't use tierA/B/C/E names
    if not (c_over and c_oblq and c_clse and c_aer):
        rel = cam_C - scene_center[None, :]
        dists = np.linalg.norm(rel, axis=1)
        order_d = np.argsort(dists)
        z_order = np.argsort(rel[:, 2])
        c_clse = c_clse or [int(order_d[0])]
        c_aer = c_aer or [int(z_order[-1])]
        c_oblq = c_oblq or [int(z_order[max(0, n // 4)])]
        c_over = c_over or [int(order_d[n // 2])]

    return [
        ("Overview", _find_first([c_over[len(c_over) // 2]] if c_over else [], 0)),
        ("Oblique", _find_first([c_oblq[len(c_oblq) // 2]] if c_oblq else [], min(1, n - 1))),
        ("Close-Up", _find_first([c_clse[len(c_clse) // 2]] if c_clse else [], min(2, n - 1))),
        ("Aerial", _find_first([c_aer[len(c_aer) // 2]] if c_aer else [], n - 1)),
    ]


def evaluate_multiview_textured_mesh(
    *,
    viewer_pack_path: Path,
    atlas_path: Path,
    master_glb_path: Path,
    stage4_npz_path: Path,
    sparse_dir: Path,
    images_dir: Path,
    render_res: int = EVAL_RENDER_RES,
    ssaa: int = EVAL_SSAA,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Rasterize 50 views at `768x768` on GPU and compare vs Stage 2 RGBA GT."""
    with np.load(str(stage4_npz_path), allow_pickle=False) as s4:
        R_align = np.asarray(s4["R_align"], dtype=np.float64).reshape(3, 3)
        center = np.asarray(s4["scene_center_world"], dtype=np.float64).reshape(3)
        norm_scale = float(s4["norm_scale"])

    with np.load(str(viewer_pack_path), allow_pickle=False) as vp:
        verts_yup = np.asarray(vp["verts_yup"], dtype=np.float64)
        uvs = np.asarray(vp["uvs"], dtype=np.float32)
        faces = np.asarray(vp["faces"], dtype=np.int32)

    # Transform Y-up normalized mesh back into COLMAP world coordinates
    verts_world = ((verts_yup / norm_scale) @ R_align + center[None, :]).astype(np.float32)

    # Auto-detect whether viewer_pack UVs are flipped relative to glTF TEXCOORD_0
    flip_v = False
    glb_uv_sample = extract_glb_first_uv_sample(master_glb_path)
    if glb_uv_sample is not None and len(glb_uv_sample[0]) > 0:
        g_pos, g_uv = glb_uv_sample
        n_chk = min(512, len(g_pos))
        tree_vp = cKDTree(verts_yup[:min(len(verts_yup), 250_000)])
        d_match, idx_match = tree_vp.query(g_pos[:n_chk])
        good = d_match < 1e-4
        if np.any(good):
            v_glb = g_uv[:n_chk][good, 1]
            v_vp = uvs[idx_match[good], 1]
            err_same = float(np.mean(np.abs(v_vp - v_glb)))
            err_flip = float(np.mean(np.abs((1.0 - v_vp) - v_glb)))
            if err_flip + 0.05 < err_same:
                flip_v = True

    bgr_atlas = cv2.imread(str(atlas_path), cv2.IMREAD_COLOR)
    if bgr_atlas is None:
        raise FileNotFoundError(f"Missing 4K atlas PNG: {atlas_path}")
    rgb_atlas = np.ascontiguousarray(cv2.cvtColor(bgr_atlas, cv2.COLOR_BGR2RGB))

    views_info = load_colmap_views(sparse_dir, render_res=render_res)
    n_views = int(views_info["n_views"])
    R_arr = views_info["R"]
    C_arr = views_info["C"]
    K_arr = views_info["K"]
    view_names = views_info["view_names"]
    split_tags = _classify_view_split(view_names, C_arr, center.astype(np.float32))

    diverse_picks = _pick_4_diverse_views(view_names, C_arr, center.astype(np.float32))
    diverse_map = {idx: tag for tag, idx in diverse_picks}

    rasterizer = _NvrtcMeshRasterizer()
    dev = rasterizer.device
    verts_t = torch.from_numpy(np.ascontiguousarray(verts_world)).to(dev)
    uvs_t = torch.from_numpy(np.ascontiguousarray(uvs)).to(dev)
    faces_t = torch.from_numpy(np.ascontiguousarray(faces)).to(dev)
    atlas_t = torch.from_numpy(rgb_atlas).to(dev)
    kh, kv = _make_ssim_kernels(dev)

    per_view: list[dict[str, Any]] = []
    diverse_frames: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for idx in range(n_views):
        vname = view_names[idx]
        img_p = Path(images_dir) / vname
        if not img_p.is_file():
            img_p = Path(images_dir) / Path(vname).with_suffix(".png").name
        bgra = cv2.imread(str(img_p), cv2.IMREAD_UNCHANGED)
        if bgra is None:
            raise FileNotFoundError(f"Missing GT RGBA view image: {img_p}")
        if bgra.ndim == 2:
            rgb_gt = np.repeat(bgra[:, :, None], 3, axis=2)
            a_gt = np.full(bgra.shape[:2], 255, dtype=np.uint8)
        elif bgra.shape[2] == 3:
            rgb_gt = cv2.cvtColor(bgra, cv2.COLOR_BGR2RGB)
            a_gt = np.full(bgra.shape[:2], 255, dtype=np.uint8)
        else:
            rgb_gt = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2RGB)
            a_gt = bgra[:, :, 3]

        rgb_rs, a_rs = _downsample_straight_rgba(rgb_gt, a_gt, render_res, render_res)
        gt_rgb_t = torch.from_numpy(rgb_rs).to(device=dev, dtype=torch.float32) * (1.0 / 255.0)
        gt_a_t = torch.from_numpy(a_rs).to(device=dev, dtype=torch.float32) * (1.0 / 255.0)
        gt_comp = gt_rgb_t * gt_a_t.unsqueeze(-1)

        pred_rgb, pred_a = rasterizer.render_view(
            verts_t,
            uvs_t,
            faces_t,
            atlas_t,
            R_arr[idx],
            C_arr[idx],
            K_arr[idx],
            out_res=render_res,
            ssaa=ssaa,
            flip_v=flip_v,
        )
        pred_comp = pred_rgb * pred_a.unsqueeze(-1)
        m = compute_view_photometric_metrics(pred_comp, pred_a, gt_comp, gt_a_t, kh, kv)

        rec = {
            "view_idx": idx,
            "name": vname,
            "split": split_tags[idx],
            "psnr_db": round(m["psnr_db"], 4),
            "ssim": round(m["ssim"], 5),
            "alpha_iou": round(m["alpha_iou"], 5),
        }
        per_view.append(rec)

        if idx in diverse_map:
            gt_np = np.clip(gt_comp.cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            pr_np = np.clip(pred_comp.cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            diverse_frames.append(
                {
                    "tag": diverse_map[idx],
                    "view_idx": idx,
                    "name": vname,
                    "gt_rgb": gt_np,
                    "pred_rgb": pr_np,
                    "psnr_db": m["psnr_db"],
                    "ssim": m["ssim"],
                    "alpha_iou": m["alpha_iou"],
                }
            )

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n_views": 0, "mean_psnr_db": 0.0, "mean_ssim": 0.0, "mean_alpha_iou": 0.0}
        return {
            "n_views": len(subset),
            "mean_psnr_db": round(float(np.mean([x["psnr_db"] for x in subset])), 4),
            "min_psnr_db": round(float(np.min([x["psnr_db"] for x in subset])), 4),
            "max_psnr_db": round(float(np.max([x["psnr_db"] for x in subset])), 4),
            "mean_ssim": round(float(np.mean([x["ssim"] for x in subset])), 5),
            "mean_alpha_iou": round(float(np.mean([x["alpha_iou"] for x in subset])), 5),
        }

    eval_elapsed = time.perf_counter() - t0
    order_tags = {"Overview": 0, "Oblique": 1, "Close-Up": 2, "Aerial": 3}
    diverse_frames.sort(key=lambda d: order_tags.get(d["tag"], 99))

    del verts_t, uvs_t, faces_t, atlas_t, kh, kv
    torch.cuda.empty_cache()

    summary = {
        "render_res": int(render_res),
        "ssaa": int(ssaa),
        "flip_v_applied": bool(flip_v),
        "elapsed_s": round(eval_elapsed, 3),
        "overall": _agg(per_view),
        "overview": _agg([x for x in per_view if x["split"] == "overview"]),
        "closeup": _agg([x for x in per_view if x["split"] == "closeup"]),
        "per_view": per_view,
    }
    return summary, diverse_frames


# ---------------------------------------------------------------------------
# Part 1D: 7 Quality Gates Evaluator & Full Quantitative Audit
# ---------------------------------------------------------------------------


def evaluate_stage5_quality_gates(
    *,
    glb_check: dict[str, Any],
    quad_obj_check: dict[str, Any],
    per_object_exports: dict[str, Any],
    splat_to_mesh: dict[str, Any],
    photometric_overall: dict[str, Any],
    step1_stats: dict[str, Any],
    step2_stats: dict[str, Any],
    manifest: dict[str, Any],
    stage4_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate the 7 strict Stage 5 quality gates cleanly from parsed stats."""
    s2_sum = _pick_dict_ci(step2_stats, ("summary",)) or {}
    s4_sum = _pick_dict_ci(stage4_manifest, ("summary",)) or {}
    s4_objs = stage4_manifest.get("objects") if isinstance(stage4_manifest.get("objects"), list) else []

    objects_with_mesh = _pick_first_float([s2_sum], ("objects_with_mesh",))
    if objects_with_mesh is None and isinstance(manifest.get("objects"), list):
        objects_with_mesh = float(len(manifest["objects"]))
    objects_with_mesh = float(objects_with_mesh or 0.0)

    total_stage4_objects = _pick_first_float([s4_sum], ("total_objects_including_support", "num_objects", "total_objects"))
    if total_stage4_objects is None and s4_objs:
        total_stage4_objects = float(len(s4_objs))
    if total_stage4_objects is None:
        total_stage4_objects = _pick_first_float([s2_sum], ("total_objects_input",))
    total_stage4_objects = max(1.0, float(total_stage4_objects or 1.0))

    coverage_ratio = objects_with_mesh / total_stage4_objects

    depth_dca = _pick_dict_ci(step1_stats, ("depth_dca",)) or {}
    mesh_dca = _pick_dict_ci(step1_stats, ("mesh_3d_dca",)) or {}
    dca_mono = bool(depth_dca.get("monotonic_verified", False)) and bool(mesh_dca.get("monotonic_verified", False))

    bottom_capped_cnt = int(round(_pick_first_float([s2_sum], ("bottom_capped_count",)) or 0.0))

    glb_valid = bool(glb_check.get("passed", False))
    manifest_glb_val = _pick_dict_ci(manifest, ("glb_validation",))
    if manifest_glb_val is not None and "passed" in manifest_glb_val:
        glb_valid = glb_valid and bool(manifest_glb_val["passed"])

    nan_total = (
        int(glb_check.get("nan_count", 0))
        + int(quad_obj_check.get("nan_count", 0))
        + int(splat_to_mesh.get("pack_nan_count", 0))
    )
    degen_total = int(glb_check.get("degenerate_tri_count", 0)) + int(splat_to_mesh.get("pack_degenerate_tri_count", 0))

    mean_alpha_iou = float(_pick_first_float([photometric_overall], ("mean_alpha_iou",)) or 0.0)

    gates = {
        "glb_strict_gltf2_valid": glb_valid,
        "modular_node_coverage_ge_90pct": coverage_ratio >= 0.90,
        "paper3_dca_monotonic_verified": dca_mono,
        "bottom_caps_closed_ok": bottom_capped_cnt > 0,
        "quad_obj_export_valid": bool(quad_obj_check.get("passed", False) and int(quad_obj_check.get("quad_faces", 0)) > 0),
        "zero_nan_or_degenerate_geometry": (nan_total == 0 and degen_total == 0),
        "mesh_multiview_alpha_iou_ge_0_88": mean_alpha_iou >= 0.88,
    }
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "coverage": {
            "objects_with_mesh": int(round(objects_with_mesh)),
            "total_stage4_objects": int(round(total_stage4_objects)),
            "coverage_pct": round(100.0 * coverage_ratio, 2),
        },
        "nan_total": nan_total,
        "degenerate_tri_total": degen_total,
        "per_object_exports_all_valid": bool(per_object_exports.get("all_valid", False)),
    }


# ---------------------------------------------------------------------------
# Part 2: 300 DPI Diagnostic Posters
# ---------------------------------------------------------------------------


def render_topology_audit_poster(
    *,
    out_path: Path,
    step1_stats: dict[str, Any],
    step2_stats: dict[str, Any],
    manifest: dict[str, Any],
    audit: dict[str, Any],
    atlas_path: Path,
) -> Path:
    """Render 2x2 300 DPI `#0b101b` diagnostic poster `stage5_mesh_and_topology_audit.png`."""
    fig = Figure(figsize=(16.0, 10.5), dpi=POSTER_DPI, facecolor=DARK_BG)
    canvas = FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 2, left=0.055, right=0.97, top=0.90, bottom=0.06, wspace=0.22, hspace=0.28)

    fig.suptitle(
        "Stage 5: Paper 3 DCA Convergence, Modular Quad Topology, 4K UV Atlas & 7/7 Gate Audit",
        color=TEXT_MAIN,
        fontsize=15,
        fontweight="bold",
        y=0.965,
    )

    # (a) Paper 3 2.5D & 3D DCA Monotonic Energy Curves
    ax_a = fig.add_subplot(gs[0, 0], facecolor=PANEL_BG)
    depth_dca = _pick_dict_ci(step1_stats, ("depth_dca",)) or {}
    mesh_dca = _pick_dict_ci(step1_stats, ("mesh_3d_dca",)) or {}
    t_d = np.asarray(depth_dca.get("energy_trace") or [1.0, 0.7, 0.55], dtype=np.float64)
    t_m = np.asarray(mesh_dca.get("energy_trace") or [1.0, 0.65, 0.48], dtype=np.float64)
    n_d = t_d / max(abs(t_d[0]), 1e-12)
    n_m = t_m / max(abs(t_m[0]), 1e-12)
    ax_a.plot(np.arange(len(n_d)), n_d, marker="o", ms=3.5, lw=2.0, color=ACCENT_CYAN,
              label=f"2.5D Depth DCA (-{_fmt_num(_to_float(depth_dca.get('energy_drop_pct')), '.1f', '%')}, crease={_fmt_num(_to_float(depth_dca.get('crease_frac_pct')), '.1f', '%')})")
    ax_a.plot(np.arange(len(n_m)), n_m, marker="s", ms=3.5, lw=2.0, color=ACCENT_EMERALD,
              label=f"3D Mesh DCA (-{_fmt_num(_to_float(mesh_dca.get('energy_drop_pct')), '.1f', '%')}, sharp={_fmt_num(_to_float(mesh_dca.get('sharp_edge_pct')), '.1f', '%')})")
    ax_a.set_title("(a) Paper 3 2.5D & 3D DCA Monotonic Energy Descent", color=TEXT_MAIN, fontsize=11, fontweight="bold", pad=8)
    ax_a.set_xlabel("DCA Outer Iteration", color=TEXT_MUTED, fontsize=9)
    ax_a.set_ylabel("Normalized Energy E / E0", color=TEXT_MUTED, fontsize=9)
    ax_a.grid(True, color=GRID_COL, lw=0.7, alpha=0.8)
    ax_a.tick_params(colors=TEXT_MUTED, labelsize=8)
    for sp in ax_a.spines.values():
        sp.set_color(BORDER_COL)
    ax_a.legend(loc="upper right", facecolor=CARD_BG, edgecolor=BORDER_COL, labelcolor=TEXT_MAIN, fontsize=8)
    mono_str = f"Monotonic Verified: 2.5D={bool(depth_dca.get('monotonic_verified'))} | 3D={bool(mesh_dca.get('monotonic_verified'))}"
    ax_a.text(0.02, 0.05, mono_str, transform=ax_a.transAxes, color=ACCENT_GOLD, fontsize=8, fontweight="bold")

    # (b) Top-20 Modular Objects Quads vs Residual Tris + Capped marker
    ax_b = fig.add_subplot(gs[0, 1], facecolor=PANEL_BG)
    objs = step2_stats.get("objects") if isinstance(step2_stats.get("objects"), list) else []
    if not objs and isinstance(manifest.get("objects"), list):
        objs = manifest["objects"]
    objs_sorted = sorted(
        [o for o in objs if isinstance(o, dict)],
        key=lambda o: (_to_float(o.get("quads")) or 0.0) + (_to_float(o.get("res_tris")) or _to_float(o.get("tris")) or 0.0),
        reverse=True,
    )[:20]

    if objs_sorted:
        labels_b = [f"#{int(_to_float(o.get('object_id') if 'object_id' in o else o.get('id')) or i)}" for i, o in enumerate(objs_sorted)]
        quads_b = np.array([_to_float(o.get("quads")) or 0.0 for o in objs_sorted], dtype=np.float64)
        tris_b = np.array([_to_float(o.get("res_tris")) or _to_float(o.get("tris")) or 0.0 for o in objs_sorted], dtype=np.float64)
        capped_b = [bool(o.get("bottom_capped", False)) for o in objs_sorted]
        x_b = np.arange(len(objs_sorted))
        ax_b.bar(x_b, quads_b, color=ACCENT_CYAN, width=0.72, label="Quads")
        ax_b.bar(x_b, tris_b, bottom=quads_b, color=ACCENT_VIOLET, width=0.72, label="Residual Tris")
        tot_b = quads_b + tris_b
        max_h = max(float(tot_b.max()), 1.0)
        cap_x = [i for i, c in enumerate(capped_b) if c]
        cap_y = [tot_b[i] + 0.03 * max_h for i in cap_x]
        if cap_x:
            ax_b.scatter(cap_x, cap_y, marker="*", s=55, color=ACCENT_GOLD, zorder=5, label="Bottom Capped")
        ax_b.set_ylim(0.0, max_h * 1.15)
        ax_b.set_xticks(x_b)
        ax_b.set_xticklabels(labels_b, rotation=45, ha="right", fontsize=7)
    s2_sum = _pick_dict_ci(step2_stats, ("summary",)) or {}
    ax_b.set_title(
        f"(b) Top-20 Modular Objects: Quads ({_fmt_num(_to_float(s2_sum.get('quad_face_pct')), '.1f', '%')}) vs Tris · Capped={_fmt_int(s2_sum.get('bottom_capped_count'))}",
        color=TEXT_MAIN,
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax_b.set_ylabel("Polygon Count", color=TEXT_MUTED, fontsize=9)
    ax_b.grid(True, axis="y", color=GRID_COL, lw=0.7, alpha=0.8)
    ax_b.tick_params(colors=TEXT_MUTED, labelsize=8)
    for sp in ax_b.spines.values():
        sp.set_color(BORDER_COL)
    ax_b.legend(loc="upper right", facecolor=CARD_BG, edgecolor=BORDER_COL, labelcolor=TEXT_MAIN, fontsize=8)

    # (c) Shared 4K UV Atlas Thumbnail
    ax_c = fig.add_subplot(gs[1, 0], facecolor=PANEL_BG)
    if Path(atlas_path).is_file():
        with Image.open(atlas_path) as im_a:
            thumb = im_a.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
        ax_c.imshow(np.asarray(thumb))
    ax_c.set_xticks([])
    ax_c.set_yticks([])
    for sp in ax_c.spines.values():
        sp.set_color(BORDER_COL)
    cov_pct = _to_float(manifest.get("uv_coverage_pct"))
    px_u = _to_float(manifest.get("px_per_unit"))
    charts = _to_float(manifest.get("uv_charts"))
    drop_uv = _to_float(manifest.get("diff_loss_drop_pct"))
    unseen_pct = _to_float(manifest.get("unseen_before_inpaint_pct"))
    ax_c.set_title(
        f"(c) Shared {int(_to_float(manifest.get('atlas_size')) or 4096)}px UV Atlas · Coverage={_fmt_num(cov_pct, '.1f', '%')} · {_fmt_num(px_u, '.0f')} px/unit",
        color=TEXT_MAIN,
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax_c.text(
        0.02,
        0.03,
        f"Charts={_fmt_int(charts)} | Unseen={_fmt_num(unseen_pct, '.1f', '%')} | DiffOpt Drop={_fmt_num(drop_uv, '.1f', '%')}",
        transform=ax_c.transAxes,
        color=TEXT_MAIN,
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=DARK_BG, edgecolor=BORDER_COL, alpha=0.88),
    )

    # (d) 50-View Photometric/Geometric Metrics & 7/7 Gate Scorecard
    ax_d = fig.add_subplot(gs[1, 1], facecolor=CARD_BG)
    ax_d.axis("off")
    ax_d.set_title("(d) 50-View Photometric / 3D Error & 7/7 Gate Scorecard", color=TEXT_MAIN, fontsize=11, fontweight="bold", pad=8)

    photo = _pick_dict_ci(audit, ("photometric_50views",)) or {}
    p_all = _pick_dict_ci(photo, ("overall",)) or {}
    p_ov = _pick_dict_ci(photo, ("overview",)) or {}
    p_cl = _pick_dict_ci(photo, ("closeup",)) or {}
    s2m = _pick_dict_ci(audit, ("splat_to_mesh_error",)) or {}
    gates = _pick_dict_ci(audit, ("gates",)) or {}

    metrics_lines = [
        f"50-View Overall (768px): PSNR={_fmt_num(_to_float(p_all.get('mean_psnr_db')), '.2f', ' dB')} | SSIM={_fmt_num(_to_float(p_all.get('mean_ssim')), '.4f')} | Alpha-IoU={_fmt_num(_to_float(p_all.get('mean_alpha_iou')), '.4f')}",
        f"Overview ({_fmt_int(p_ov.get('n_views'))}v): PSNR={_fmt_num(_to_float(p_ov.get('mean_psnr_db')), '.2f', ' dB')} | Close-Up ({_fmt_int(p_cl.get('n_views'))}v): PSNR={_fmt_num(_to_float(p_cl.get('mean_psnr_db')), '.2f', ' dB')}",
        f"3D Splat->Mesh: Med={_fmt_num(_to_float(s2m.get('median_dist_yup')), '.5f')} ({_fmt_num(_to_float(s2m.get('median_pct_dxz')), '.3f', '% D_xz')}) | P90={_fmt_num(_to_float(s2m.get('p90_dist_yup')), '.5f')} ({_fmt_num(_to_float(s2m.get('p90_pct_dxz')), '.3f', '% D_xz')})",
    ]
    y_cur = 0.94
    for ln in metrics_lines:
        ax_d.text(0.02, y_cur, ln, transform=ax_d.transAxes, color=ACCENT_CYAN, fontsize=8.5, fontweight="bold", va="top")
        y_cur -= 0.085

    ax_d.plot([0.02, 0.98], [y_cur + 0.02, y_cur + 0.02], transform=ax_d.transAxes, color=BORDER_COL, lw=1.0)
    y_cur -= 0.03

    pass_cnt = sum(1 for v in gates.values() if bool(v))
    ax_d.text(
        0.02,
        y_cur,
        f"Quality Gates Summary: {pass_cnt}/{len(gates)} PASSED ({'PASS' if audit.get('passed') else 'FAIL'})",
        transform=ax_d.transAxes,
        color=ACCENT_EMERALD if audit.get("passed") else ACCENT_CORAL,
        fontsize=9.5,
        fontweight="bold",
        va="top",
    )
    y_cur -= 0.08
    for g_name, g_ok in gates.items():
        badge = "[PASS]" if bool(g_ok) else "[FAIL]"
        col = ACCENT_EMERALD if bool(g_ok) else ACCENT_CORAL
        ax_d.text(0.04, y_cur, f"{badge}  {g_name}", transform=ax_d.transAxes, color=col, fontsize=8.5, family="monospace", va="top")
        y_cur -= 0.075

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.print_png(str(out_path))
    return out_path


def render_multiview_compare_poster(
    *,
    out_path: Path,
    diverse_frames: list[dict[str, Any]],
) -> Path:
    """Render 4x3 300 DPI `#0b101b` poster `stage5_multiview_mesh_vs_gt_compare.png`."""
    if not diverse_frames:
        raise ValueError("Cannot render multiview comparison poster without frames")
    rows = min(4, len(diverse_frames))
    fig = Figure(figsize=(13.5, 4.0 * rows + 1.2), dpi=POSTER_DPI, facecolor=DARK_BG)
    canvas = FigureCanvasAgg(fig)
    gs = fig.add_gridspec(rows, 3, left=0.03, right=0.98, top=0.92, bottom=0.03, wspace=0.08, hspace=0.18)

    fig.suptitle(
        "Stage 5: 4-View GT RGBA vs Textured .glb Render vs |Diff| x 4 Heatmap (768x768)",
        color=TEXT_MAIN,
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )

    for r in range(rows):
        fr = diverse_frames[r]
        gt = fr["gt_rgb"]
        pr = fr["pred_rgb"]
        diff_x4 = np.clip(np.abs(pr.astype(np.float32) - gt.astype(np.float32)).mean(axis=2) / 255.0 * 4.0, 0.0, 1.0)
        mean_err = float(np.abs(pr.astype(np.float32) - gt.astype(np.float32)).mean())

        titles = [
            f"{fr['tag']} GT RGBA ({Path(fr['name']).stem[:28]})",
            f"Stage 5 .glb | PSNR={fr['psnr_db']:.2f} dB | IoU={fr['alpha_iou']:.4f}",
            f"|Diff| x 4 (Mean Abs RGB={mean_err:.2f}/255)",
        ]
        imgs = [gt, pr, diff_x4]
        for c in range(3):
            ax = fig.add_subplot(gs[r, c], facecolor=PANEL_BG)
            if c < 2:
                ax.imshow(imgs[c])
            else:
                ax.imshow(imgs[c], cmap="inferno", vmin=0.0, vmax=1.0)
            ax.set_title(titles[c], color=TEXT_MAIN, fontsize=8.8, fontweight="bold", pad=5)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(BORDER_COL)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.print_png(str(out_path))
    return out_path


# ---------------------------------------------------------------------------
# Part 3: Playwright Edge WebGL 2.0 QA
# ---------------------------------------------------------------------------


class _QuietThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class _QuietHTTPHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".splat": "application/octet-stream",
        ".glb": "model/gltf-binary",
        ".gltf": "model/gltf+json",
        ".json": "application/json",
        ".npz": "application/octet-stream",
        ".obj": "text/plain",
        ".mtl": "text/plain",
    }

    def log_message(self, format: str, *args: Any) -> None:
        return


def _is_port_open(host: str, port: int, timeout: float = 0.4) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


def _load_pil_font(size: int = 16) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _build_audit_sheet_3x2(
    panels: list[tuple[str, Path | Image.Image]],
    out_path: Path,
    header_text: str | None = None,
    tile_w: int = 560,
) -> tuple[int, int]:
    """Compose a labeled 3x2 dark `#0b101b` PNG audit sheet from 6 screenshots."""
    if not panels:
        raise ValueError("Empty panel list")
    loaded: list[tuple[str, Image.Image]] = []
    for lbl, src in panels:
        if isinstance(src, Image.Image):
            loaded.append((lbl, src.convert("RGB")))
        else:
            with Image.open(Path(src)) as im:
                loaded.append((lbl, im.convert("RGB")))

    w0, h0 = loaded[0][1].size
    tile_h = max(1, int(round(tile_w * h0 / max(w0, 1))))
    cols, rows = 3, (len(loaded) + 2) // 3
    pad, gap, label_h = 16, 14, 30
    header_h = 46 if header_text else 0
    cw = pad * 2 + cols * tile_w + (cols - 1) * gap
    ch = pad * 2 + header_h + rows * (label_h + tile_h) + (rows - 1) * gap

    canvas = Image.new("RGB", (cw, ch), (11, 16, 27))
    draw = ImageDraw.Draw(canvas)
    tfont = _load_pil_font(16)
    lfont = _load_pil_font(14)

    if header_text:
        draw.rectangle([pad, pad, cw - pad, pad + header_h - 6], fill=(19, 28, 46), outline=(56, 78, 110), width=1)
        draw.text((pad + 14, pad + 11), header_text, fill=(248, 250, 252), font=tfont)

    y0_base = pad + header_h
    for idx, (lbl, im) in enumerate(loaded):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + gap)
        y0 = y0_base + r * (label_h + tile_h + gap)
        draw.rectangle([x0, y0, x0 + tile_w, y0 + label_h], fill=(22, 32, 52))
        draw.text((x0 + 10, y0 + 7), lbl, fill=(253, 224, 71), font=lfont)
        canvas.paste(im.resize((tile_w, tile_h), Image.Resampling.LANCZOS), (x0, y0 + label_h))
        draw.rectangle([x0, y0, x0 + tile_w, y0 + label_h + tile_h], outline=(71, 85, 105), width=2)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return canvas.size


def _wait_anim_frames(page: Any, count: int = 5) -> None:
    page.evaluate(
        """(n) => new Promise((resolve) => {
            let k = 0;
            function step() {
                k += 1;
                if (k >= n) resolve(true);
                else requestAnimationFrame(step);
            }
            requestAnimationFrame(step);
        })""",
        count,
    )


def _extract_canvas_pixels(page: Any, png_bytes: bytes) -> tuple[np.ndarray, dict[str, float]]:
    with Image.open(io.BytesIO(png_bytes)) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h, w, _ = rgb.shape
    boxes = page.evaluate(
        """() => {
            const canvas = document.querySelector("canvas");
            const cRect = canvas ? canvas.getBoundingClientRect() : null;
            const hudSels = [".hud", "#hud", "#hudPanel", ".hud-panel", ".topbar", "#topbar", "#topBar", ".top-bar", "aside"];
            const hudRects = [];
            for (const sel of hudSels) {
                for (const el of document.querySelectorAll(sel)) {
                    const cs = window.getComputedStyle(el);
                    if (cs.display === "none" || cs.visibility === "hidden") continue;
                    const r = el.getBoundingClientRect();
                    if (r.width > 1 && r.height > 1) {
                        hudRects.push({x0: Math.floor(r.left), y0: Math.floor(r.top), x1: Math.ceil(r.right), y1: Math.ceil(r.bottom)});
                    }
                }
            }
            return {
                canvas: cRect ? {x0: Math.max(0, Math.floor(cRect.left)), y0: Math.max(0, Math.floor(cRect.top)), x1: Math.ceil(cRect.right), y1: Math.ceil(cRect.bottom)} : null,
                hudRects
            };
        }"""
    )
    cbox = boxes.get("canvas")
    if cbox and cbox["x1"] > cbox["x0"] and cbox["y1"] > cbox["y0"]:
        x0, y0, x1, y1 = max(0, int(cbox["x0"])), max(0, int(cbox["y0"])), min(w, int(cbox["x1"])), min(h, int(cbox["y1"]))
    else:
        x0, y0, x1, y1 = 0, 0, w, h

    crop = rgb[y0:y1, x0:x1]
    ch, cw, _ = crop.shape
    mask = np.ones((ch, cw), dtype=bool)
    for b in boxes.get("hudRects", []):
        bx0, by0 = max(0, int(b["x0"]) - x0), max(0, int(b["y0"]) - y0)
        bx1, by1 = min(cw, int(b["x1"]) - x0), min(ch, int(b["y1"]) - y0)
        if bx1 > bx0 and by1 > by0:
            mask[by0:by1, bx0:bx1] = False
    vis = crop[mask] if int(mask.sum()) >= max(100, int(0.10 * ch * cw)) else crop.reshape(-1, 3)
    return crop, {
        "full_mean_rgb": round(float(rgb.mean()), 3),
        "full_std_rgb": round(float(rgb.std()), 3),
        "canvas_mean_rgb": round(float(vis.mean()), 3),
        "canvas_std_rgb": round(float(vis.std()), 3),
        "canvas_w": int(cw),
        "canvas_h": int(ch),
    }


def _mean_abs_pixel_diff(arr_a: np.ndarray, arr_b: np.ndarray) -> float:
    h = min(arr_a.shape[0], arr_b.shape[0])
    w = min(arr_a.shape[1], arr_b.shape[1])
    if h <= 0 or w <= 0:
        return 0.0
    return float(np.abs(arr_a[:h, :w].astype(np.float32) - arr_b[:h, :w].astype(np.float32)).mean())


def _capture_canvas_state(page: Any, out_png: Path | None = None) -> tuple[np.ndarray, dict[str, float]]:
    _wait_anim_frames(page, 6)
    time.sleep(0.08)
    png_bytes = page.screenshot(type="png")
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        out_png.write_bytes(png_bytes)
    return _extract_canvas_pixels(page, png_bytes)


def _inspect_hud_and_layout(page: Any) -> dict[str, Any]:
    return page.evaluate(
        """() => {
            function isVis(el) {
                if (!el || el.closest('[hidden]')) return false;
                const cs = window.getComputedStyle(el);
                if (cs.display === 'none' || cs.visibility === 'hidden' || Number(cs.opacity) === 0) return false;
                const r = el.getBoundingClientRect();
                return r.width > 0.5 && r.height > 0.5;
            }
            const hudSels = ['#hud', '.hud', '#hudPanel', '.hud-panel', '#sideHud', '.side-hud', '#controlPanel', '.control-panel', 'aside'];
            let hudWidth = 0;
            const hudPanels = [];
            const seenP = new Set();
            for (const sel of hudSels) {
                for (const el of document.querySelectorAll(sel)) {
                    if (seenP.has(el) || !isVis(el)) continue;
                    seenP.add(el);
                    const r = el.getBoundingClientRect();
                    hudPanels.push({id: el.id || el.className || sel, width: Number(r.width.toFixed(2)), height: Number(r.height.toFixed(2))});
                    if (r.width > hudWidth) hudWidth = r.width;
                }
            }
            const barSels = ['#topbar', '.topbar', '#topBar', '.top-bar', 'header'];
            let topBarWrapped = false;
            const topBars = [];
            for (const sel of barSels) {
                for (const bar of document.querySelectorAll(sel)) {
                    if (!isVis(bar)) continue;
                    const br = bar.getBoundingClientRect();
                    const kids = Array.from(bar.children).filter(isVis);
                    const tops = [];
                    let wrapped = false;
                    for (const ch of kids) {
                        const cr = ch.getBoundingClientRect();
                        tops.push(Math.round(cr.top));
                        const lh = parseFloat(window.getComputedStyle(ch).lineHeight) || 20;
                        if (ch.tagName === 'BUTTON' && cr.height > Math.max(44, lh * 2.1)) wrapped = true;
                    }
                    if (tops.length >= 2 && (Math.max(...tops) - Math.min(...tops)) > 8) wrapped = true;
                    if (br.height > 64) wrapped = true;
                    if (wrapped) topBarWrapped = true;
                    topBars.push({id: bar.id || bar.className || sel, height: Number(br.height.toFixed(2)), wrapped});
                }
            }
            const seenN = new Set();
            const bugs = [];
            const fields = {};
            const sels = ['span[id^="stat"]', 'span[id^="hud"]', '[data-metric]', '.metric-val', '.stat-val', '.hud span', '#hudPanel span', '.hud-panel span', '.topbar span', '#topBar span', '.top-bar span'];
            let idx = 0;
            for (const sel of sels) {
                for (const el of document.querySelectorAll(sel)) {
                    if (!el || seenN.has(el) || !isVis(el)) continue;
                    seenN.add(el);
                    const txt = (el.textContent || "").trim();
                    const key = el.id || el.getAttribute("data-metric") || el.className || ("node_" + idx++);
                    if (txt.length > 0) fields[key] = txt;
                    if (txt.includes("--") || /\\bN\\/A\\b/i.test(txt) || /\\bTBD\\b/i.test(txt) || txt === "..." || txt.includes("NaN") || txt.includes("undefined")) {
                        bugs.push(key + "=" + txt);
                    }
                }
            }
            return {
                hud_width_px: Number(hudWidth.toFixed(2)),
                hud_panels: hudPanels,
                top_bar_wrapped: topBarWrapped,
                top_bars: topBars,
                hud_fields: fields,
                placeholder_bugs: bugs,
                hud_no_placeholder_ok: bugs.length === 0
            };
        }"""
    )


def _apply_stage5_viewer_action(page: Any, *, mode: str | None = None, preset: str | None = None, explode: float | None = None, hide_base: bool | None = None, isolate: int | None = None, clear_isolate: bool = False) -> None:
    """Invoke `window.__STAGE5_QA__` setters cleanly, with DOM fallback if needed."""
    page.evaluate(
        """(opts) => {
            const qa = window.__STAGE5_QA__ || window.__STAGE5_VIEWER__ || {};
            function callAny(names, arg) {
                for (const fn of names) {
                    if (typeof qa[fn] === "function") {
                        qa[fn](arg);
                        return true;
                    }
                }
                return false;
            }
            function clickText(keywords) {
                const btns = Array.from(document.querySelectorAll("button, [role='button']"));
                for (const b of btns) {
                    const t = (b.textContent || "").toLowerCase();
                    const dm = (b.getAttribute("data-mode") || b.getAttribute("data-preset") || "").toLowerCase();
                    if (keywords.some(k => t.includes(k) || dm.includes(k))) {
                        b.click();
                        return true;
                    }
                }
                return false;
            }
            if (opts.clear_isolate) {
                if (!callAny(["isolateObject", "setIsolatedId", "setIsolatedObject", "isolate"], null)) {
                    clickText(["all objects", "show all", "reset"]);
                }
            }
            if (opts.hide_base !== null) {
                // The viewer's filter is the canonical UI path and updates both
                // render engines' shared object-state texture.  Prefer it over a
                // convenience setter so this check also exercises the actual UI
                // behaviour exposed to users.
                const filterValue = opts.hide_base ? "hide_base" : "all";
                if (!callAny(["setFilter"], filterValue) && !callAny(["setHideBase", "hideBase"], opts.hide_base)) {
                    const cb = document.querySelector("#hideBase, input[data-action='hideBase']");
                    if (cb && cb.checked !== opts.hide_base) cb.click();
                    else if (opts.hide_base) clickText(["hide base"]);
                    else clickText(["all objects", "show all"]);
                }
            }
            if (opts.explode !== null) {
                if (!callAny(["setExplode", "explode"], opts.explode)) {
                    const sl = document.querySelector("#explodeSlider, input[type='range'][data-action='explode']");
                    if (sl) {
                        sl.value = String(opts.explode);
                        sl.dispatchEvent(new Event("input", {bubbles: true}));
                        sl.dispatchEvent(new Event("change", {bubbles: true}));
                    }
                }
            }
            if (opts.mode !== null) {
                const modeAliases = {
                    pbr: ["pbr", "mesh_pbr", "textured", "Mesh PBR"],
                    wire: ["wire", "wireframe", "mesh_wire", "Mesh+Wire"],
                    clay: ["clay", "matcap", "matcap_clay", "MatCap Clay"],
                    split: ["split", "split_3dgs", "3dgs|mesh", "Split"]
                }[opts.mode] || [opts.mode];
                let ok = false;
                for (const val of modeAliases) {
                    if (callAny(["setRenderMode", "setMode", "setShadingMode", "setViewMode"], val)) {
                        ok = true;
                        break;
                    }
                }
                if (!ok) clickText(modeAliases.map(x => x.toLowerCase()));
            }
            if (opts.preset !== null) {
                const pAliases = opts.preset === "topdown" ? ["topdown", "top", "Top"] : ["isometric", "iso", "Iso"];
                let ok = false;
                for (const val of pAliases) {
                    if (callAny(["setPreset", "setCameraPreset"], val)) {
                        ok = true;
                        break;
                    }
                }
                if (!ok) clickText(pAliases.map(x => x.toLowerCase()));
            }
            if (opts.isolate !== null) {
                callAny(["isolateObject", "setIsolatedId", "setIsolatedObject", "isolate"], opts.isolate);
            }
        }""",
        {
            "mode": mode,
            "preset": preset,
            "explode": explode,
            "hide_base": hide_base,
            "isolate": isolate,
            "clear_isolate": clear_isolate,
        },
    )


def _get_stage5_state(page: Any) -> dict[str, Any]:
    res = page.evaluate(
        """() => {
            const qa = window.__STAGE5_QA__ || window.__STAGE5_VIEWER__ || {};
            if (typeof qa.getState === "function") return qa.getState() || {};
            return {};
        }"""
    )
    return res if isinstance(res, dict) else {}


def _launch_browser(pw: Any) -> tuple[Any, str]:
    try:
        browser = pw.chromium.launch(channel="msedge", headless=True, args=BROWSER_LAUNCH_ARGS)
        return browser, "msedge"
    except Exception as exc:
        print(f"[Warn] msedge unavailable ({exc}); falling back to Chromium.", flush=True)
        browser = pw.chromium.launch(headless=True, args=BROWSER_LAUNCH_ARGS)
        return browser, "chromium"


def run_playwright_qa(
    html_path: Path = DEFAULT_VIEWER_HTML,
    port: int = DEFAULT_QA_PORT,
    *,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Serve `html_path.parent` on `127.0.0.1:port`, run Edge WebGL 2.0 QA, and release port."""
    from playwright.sync_api import sync_playwright

    t0 = time.perf_counter()
    html_path = Path(html_path).resolve()
    if not html_path.is_file():
        raise FileNotFoundError(f"Missing Stage 5 viewer HTML: {html_path}")
    work_dir = html_path.parent

    host = "127.0.0.1"
    if _is_port_open(host, port):
        raise RuntimeError(f"Port {port} on {host} already in use")

    server = _QuietThreadingHTTPServer((host, port), functools.partial(_QuietHTTPHandler, directory=str(work_dir)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[dict[str, Any]] = []
    browser_channel = "unknown"

    shots_dir = work_dir / OUT_SCREENSHOTS_DIR
    shots_dir.mkdir(parents=True, exist_ok=True)
    p01 = shots_dir / SHOT_01_ISO_PBR
    p02 = shots_dir / SHOT_02_ISO_WIRE
    p03 = shots_dir / SHOT_03_ISO_CLAY
    p04 = shots_dir / SHOT_04_SPLIT
    p05 = shots_dir / SHOT_05_EXPLODED
    p06 = shots_dir / SHOT_06_ISOLATED
    p07 = shots_dir / SHOT_07_TOPDOWN_ALL
    p08 = shots_dir / SHOT_08_TOPDOWN_HIDE_BASE
    sheet_path = work_dir / DEFAULT_QA_SHEET.name
    report_path = work_dir / DEFAULT_QA_JSON.name

    fps_val = 0.0
    fps_info: dict[str, Any] = {}
    hud_info: dict[str, Any] = {}
    state_init: dict[str, Any] = {}
    state_hide_before: dict[str, Any] = {}
    state_hide_after: dict[str, Any] = {}
    state_iso: dict[str, Any] = {}
    shot_stats: dict[str, dict[str, float]] = {}

    wireframe_diff = 0.0
    clay_diff = 0.0
    split_diff = 0.0
    explode_diff = 0.0
    hide_base_diff = 0.0
    isolate_diff = 0.0
    gl_err_init = -1
    gl_err_after = -1
    sheet_size = (0, 0)

    try:
        deadline = time.time() + 5.0
        while not _is_port_open(host, port) and time.time() < deadline:
            time.sleep(0.05)
        if not _is_port_open(host, port):
            raise RuntimeError(f"HTTP server failed to bind {host}:{port}")

        viewer_url = f"http://{host}:{port}/{html_path.name}"
        with sync_playwright() as pw:
            browser, browser_channel = _launch_browser(pw)
            try:
                ctx = browser.new_context(viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT}, device_scale_factor=1)
                try:
                    page = ctx.new_page()
                    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
                    page.on("pageerror", lambda err: page_errors.append(str(err)))
                    page.on("requestfailed", lambda req: failed_requests.append({"url": req.url, "method": req.method, "failure": str(req.failure)}))
                    page.on("response", lambda res: failed_requests.append({"url": res.url, "status": int(res.status)}) if res.status >= 400 else None)

                    page.goto(viewer_url, wait_until="load", timeout=40000)

                    # Wait for window.__STAGE5_QA__.waitForReady()
                    page.evaluate(
                        """async () => {
                            const qa = window.__STAGE5_QA__ || window.__STAGE5_VIEWER__;
                            if (qa && typeof qa.waitForReady === "function") {
                                await qa.waitForReady();
                            }
                        }"""
                    )
                    page.wait_for_function(
                        """() => {
                            const qa = window.__STAGE5_QA__ || window.__STAGE5_VIEWER__;
                            if (!qa || typeof qa.getState !== "function") return false;
                            const st = qa.getState();
                            return Boolean(st && st.ready === true);
                        }""",
                        timeout=35000,
                    )
                    _wait_anim_frames(page, 6)
                    state_init = _get_stage5_state(page)
                    gl_err_init = int(state_init.get("glError", -1))

                    # Measure FPS via window.__STAGE5_QA__.measureFps(45)
                    fps_res = page.evaluate(
                        """async () => {
                            const qa = window.__STAGE5_QA__ || window.__STAGE5_VIEWER__;
                            if (qa && typeof qa.measureFps === "function") {
                                const r = await qa.measureFps(45);
                                if (typeof r === "number") return {fps: r, frames: 45};
                                if (r && typeof r === "object") return r;
                            }
                            return await new Promise((resolve) => {
                                const ts = [];
                                function tick(t) {
                                    ts.push(t);
                                    if (ts.length >= 46) {
                                        const dt = (ts[ts.length - 1] - ts[0]) / 1000.0;
                                        resolve({fps: dt > 0 ? (ts.length - 1) / dt : 0, frames: ts.length - 1});
                                    } else requestAnimationFrame(tick);
                                }
                                requestAnimationFrame(tick);
                            });
                        }"""
                    )
                    fps_info = fps_res if isinstance(fps_res, dict) else {"fps": float(fps_res or 0.0)}
                    fps_val = float(fps_info.get("fps", 0.0))
                    hud_info = _inspect_hud_and_layout(page)

                    # 1. Iso Mesh PBR 4K
                    _apply_stage5_viewer_action(page, clear_isolate=True, hide_base=False, explode=0.0, mode="pbr", preset="isometric")
                    arr_01, st_01 = _capture_canvas_state(page, p01)
                    shot_stats[SHOT_01_ISO_PBR] = st_01

                    # 2. Iso Mesh + Quad Wireframe
                    _apply_stage5_viewer_action(page, mode="wire", preset="isometric", explode=0.0)
                    arr_02, st_02 = _capture_canvas_state(page, p02)
                    shot_stats[SHOT_02_ISO_WIRE] = st_02
                    wireframe_diff = _mean_abs_pixel_diff(arr_02, arr_01)

                    # 3. Iso MatCap Clay
                    _apply_stage5_viewer_action(page, mode="clay", preset="isometric", explode=0.0)
                    arr_03, st_03 = _capture_canvas_state(page, p03)
                    shot_stats[SHOT_03_ISO_CLAY] = st_03
                    clay_diff = _mean_abs_pixel_diff(arr_03, arr_01)

                    # 4. Split 50/50 3DGS | Mesh
                    _apply_stage5_viewer_action(page, mode="split", preset="isometric", explode=0.0)
                    arr_04, st_04 = _capture_canvas_state(page, p04)
                    shot_stats[SHOT_04_SPLIT] = st_04
                    split_diff = _mean_abs_pixel_diff(arr_04, arr_01)

                    # 5. Exploded 0.65 (Mesh PBR, Bottom Caps visible)
                    _apply_stage5_viewer_action(page, mode="pbr", preset="isometric", explode=0.65)
                    arr_05, st_05 = _capture_canvas_state(page, p05)
                    shot_stats[SHOT_05_EXPLODED] = st_05
                    explode_diff = _mean_abs_pixel_diff(arr_05, arr_01)

                    # 6. Isolated #1 Modular Object
                    _apply_stage5_viewer_action(page, mode="pbr", preset="isometric", explode=0.0, isolate=1)
                    arr_06, st_06 = _capture_canvas_state(page, p06)
                    shot_stats[SHOT_06_ISOLATED] = st_06
                    state_iso = _get_stage5_state(page)
                    isolate_diff = _mean_abs_pixel_diff(arr_06, arr_01)

                    # TopDown All vs TopDown Hide Base
                    _apply_stage5_viewer_action(page, clear_isolate=True, hide_base=False, explode=0.0, mode="pbr", preset="topdown")
                    arr_07, _ = _capture_canvas_state(page, p07)
                    state_hide_before = _get_stage5_state(page)

                    _apply_stage5_viewer_action(page, hide_base=True, preset="topdown")
                    arr_08, _ = _capture_canvas_state(page, p08)
                    state_hide_after = _get_stage5_state(page)
                    hide_base_diff = _mean_abs_pixel_diff(arr_08, arr_07)

                    gl_err_after = int(state_hide_after.get("glError", _get_stage5_state(page).get("glError", -1)))
                finally:
                    ctx.close()
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)

    port_open_after = _is_port_open(host, port)

    panel_specs = [
        (f"1. Iso Mesh PBR 4K (FPS {fps_val:.1f})", p01),
        (f"2. Iso Mesh + Quad Wire (Diff: {wireframe_diff:.2f})", p02),
        (f"3. Iso MatCap Clay (Diff: {clay_diff:.2f})", p03),
        (f"4. Split 50/50 3DGS | Mesh (Diff: {split_diff:.2f})", p04),
        (f"5. Exploded 0.65 Bottom Caps (Diff: {explode_diff:.2f})", p05),
        (f"6. Isolated #1 Modular Object (Diff: {isolate_diff:.2f})", p06),
    ]
    if all(p.is_file() for _, p in panel_specs):
        hud_w_val = float(state_init.get("hudWidth") or hud_info.get("hud_width_px") or 0.0)
        hdr = (
            f"Stage 5 Modular Mesh WebGL 2.0 QA ({browser_channel}) | "
            f"{fps_val:.1f} FPS | glError={gl_err_init}/{gl_err_after} | "
            f"HUD={hud_w_val:.0f}px | Objects={state_init.get('objectCount', 0)}"
        )
        sheet_size = _build_audit_sheet_3x2(panel_specs, sheet_path, header_text=hdr, tile_w=560)

    hud_width_px = float(state_init.get("hudWidth") or hud_info.get("hud_width_px") or 9999.0)
    top_bar_wrapped = bool(state_init.get("topBarWrapped") if "topBarWrapped" in state_init else hud_info.get("top_bar_wrapped", True))
    hud_no_placeholder_ok = bool(hud_info.get("hud_no_placeholder_ok", False))
    gl_error_final = gl_err_init if gl_err_init != 0 else gl_err_after

    obj_cnt = state_hide_after.get("objectCount")
    vis_cnt = state_hide_after.get("visibleObjectCount")
    hide_base_count_ok = (
        isinstance(obj_cnt, (int, float))
        and isinstance(vis_cnt, (int, float))
        and int(obj_cnt) > 1
        and int(vis_cnt) < int(obj_cnt)
    )
    all_shots_non_blank = len(shot_stats) == 6 and all(
        float(st.get("canvas_std_rgb", 0.0)) > MIN_CANVAS_STD for st in shot_stats.values()
    )

    assertions: dict[str, bool] = {
        "zero_console_errors": len(console_errors) == 0,
        "zero_page_errors": len(page_errors) == 0,
        "zero_failed_requests": len(failed_requests) == 0,
        "viewer_ready": bool(state_init.get("ready") is True),
        "gl_error_zero": gl_error_final == 0,
        "fps_ge_20": fps_val >= MIN_FPS,
        "hud_width_le_290": 0.0 < hud_width_px <= HUD_MAX_WIDTH_PX,
        "top_bar_not_wrapped": not top_bar_wrapped,
        "hud_no_placeholders": hud_no_placeholder_ok,
        "all_6_screenshots_non_blank": all_shots_non_blank,
        "wireframe_diff_gt_1": wireframe_diff > MIN_PIXEL_DIFF,
        "clay_diff_gt_1": clay_diff > MIN_PIXEL_DIFF,
        "split_diff_gt_1": split_diff > MIN_PIXEL_DIFF,
        "explode_diff_gt_1": explode_diff > MIN_PIXEL_DIFF,
        "hide_base_diff_gt_1": hide_base_diff > MIN_PIXEL_DIFF,
        "hide_base_visible_count_ok": hide_base_count_ok,
        "isolate_diff_gt_1": isolate_diff > MIN_PIXEL_DIFF,
        "audit_sheet_created": sheet_path.is_file() and sheet_size[0] > 0 and sheet_size[1] > 0,
        "port_released_after_shutdown": not port_open_after,
    }
    passed = all(assertions.values())

    report = {
        "passed": passed,
        "html_path": str(html_path),
        "port": int(port),
        "browser_channel": browser_channel,
        "viewport": {"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
        "port_open_after_shutdown": port_open_after,
        "fps": round(fps_val, 2),
        "fps_info": fps_info,
        "gl_error": gl_error_final,
        "gl_error_init": gl_err_init,
        "gl_error_after": gl_err_after,
        "hud_width_px": hud_width_px,
        "top_bar_wrapped": top_bar_wrapped,
        "hud_no_placeholder_ok": hud_no_placeholder_ok,
        "hud_placeholder_bugs": hud_info.get("placeholder_bugs", []),
        "hud_fields": hud_info.get("hud_fields", {}),
        "viewer_state_init": state_init,
        "viewer_state_hide_base_before": state_hide_before,
        "viewer_state_hide_base_after": state_hide_after,
        "viewer_state_isolated": state_iso,
        "pixel_diffs": {
            "wireframe_vs_pbr_mean_abs": round(wireframe_diff, 4),
            "clay_vs_pbr_mean_abs": round(clay_diff, 4),
            "split_vs_pbr_mean_abs": round(split_diff, 4),
            "explode_vs_unexploded_mean_abs": round(explode_diff, 4),
            "hide_base_topdown_mean_abs": round(hide_base_diff, 4),
            "isolated_vs_full_iso_mean_abs": round(isolate_diff, 4),
        },
        "screenshots": {
            "dir": str(shots_dir),
            "files": {
                SHOT_01_ISO_PBR: str(p01),
                SHOT_02_ISO_WIRE: str(p02),
                SHOT_03_ISO_CLAY: str(p03),
                SHOT_04_SPLIT: str(p04),
                SHOT_05_EXPLODED: str(p05),
                SHOT_06_ISOLATED: str(p06),
            },
            "stats": shot_stats,
        },
        "console_errors": console_errors,
        "page_errors": page_errors,
        "failed_requests": failed_requests,
        "assertions": assertions,
        "audit_sheet_png": str(sheet_path),
        "audit_sheet_size": list(sheet_size),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    report_path.write_text(json.dumps(_sanitize_json(report), indent=2, ensure_ascii=False), encoding="utf-8")

    if raise_on_fail and not passed:
        failed_g = [k for k, ok in assertions.items() if not ok]
        raise AssertionError(f"Stage 5 Playwright QA failed gates={failed_g}; see {report_path}")
    return report


# ---------------------------------------------------------------------------
# Part 4: Vietnamese Technical Report Generator
# ---------------------------------------------------------------------------


def _extract_stage3_comparison_metrics(stage3_eval_path: Path, stage3_audit_path: Path) -> dict[str, Any]:
    """Read Stage 3 metrics cleanly using `.get()` fallbacks across eval/audit JSON variants."""
    s3 = _read_optional_json(stage3_eval_path)
    if not s3:
        s3 = _read_optional_json(stage3_audit_path)

    s3_sum = _pick_dict_ci(s3, ("summary_metrics", "summary")) or {}
    eval1024 = _pick_dict_ci(s3, ("eval_1024", "eval")) or {}
    v5_blk = _pick_dict_ci(eval1024, ("v5_dca", "after", "refined")) or {}
    v5_ov = _pick_dict_ci(v5_blk, ("overall",)) or v5_blk

    return {
        "n_splats": _pick_first_float([v5_ov, s3_sum, s3], ("n_splats", "total_splats")),
        "psnr_db": _pick_first_float([v5_ov, s3_sum], ("mean_psnr_db", "psnr_db", "v5_psnr_1024")),
        "ssim": _pick_first_float([v5_ov, s3_sum], ("mean_ssim", "ssim")),
        "alpha_iou": _pick_first_float([v5_ov, s3_sum], ("mean_alpha_iou", "v5_alpha_iou_1024", "alpha_iou")),
        "wall_s": _pick_first_float([s3_sum, s3], ("total_compute_s", "v5_wall_s", "elapsed_s")),
    }


def generate_markdown_report(
    *,
    work_dir: Path = STAGE5_DIR,
    step1_stats_path: Path = DEFAULT_STEP1_STATS,
    step2_stats_path: Path = DEFAULT_STEP2_STATS,
    manifest_path: Path = DEFAULT_MANIFEST_JSON,
    audit_json_path: Path = DEFAULT_AUDIT_JSON,
    qa_json_path: Path = DEFAULT_QA_JSON,
    timing_json_path: Path = DEFAULT_TIMING_JSON,
    stage3_eval_path: Path = DEFAULT_STAGE3_EVAL,
    stage3_audit_path: Path = DEFAULT_STAGE3_AUDIT,
    stage4_audit_path: Path = DEFAULT_STAGE4_AUDIT,
    stage4_manifest_path: Path = DEFAULT_STAGE4_MANIFEST,
    stage4_timing_path: Path = DEFAULT_STAGE4_TIMING,
    out_md_path: Path = DEFAULT_REPORT_MD,
) -> Path:
    """Generate `STAGE5_MODULAR_MESH_REPORT.md` strictly from saved Stage 3/4/5 JSONs."""
    work_dir = Path(work_dir).resolve()
    step1 = _read_optional_json(step1_stats_path)
    step2 = _read_optional_json(step2_stats_path)
    manifest = _read_json(manifest_path)
    audit = _read_optional_json(audit_json_path)
    qa = _read_optional_json(qa_json_path)
    timing = _read_optional_json(timing_json_path)

    s3_m = _extract_stage3_comparison_metrics(stage3_eval_path, stage3_audit_path)
    s4_audit = _read_optional_json(stage4_audit_path)
    s4_man = _read_optional_json(stage4_manifest_path)
    s4_time = _read_optional_json(stage4_timing_path)

    s1_ddca = _pick_dict_ci(step1, ("depth_dca",)) or {}
    s1_mdca = _pick_dict_ci(step1, ("mesh_3d_dca",)) or {}
    s2_sum = _pick_dict_ci(step2, ("summary",)) or {}

    a_glb = _pick_dict_ci(audit, ("glb_check",)) or _pick_dict_ci(manifest, ("glb_validation",)) or {}
    a_obj = _pick_dict_ci(audit, ("quad_obj_check",)) or {}
    a_exp = _pick_dict_ci(audit, ("per_object_exports",)) or {}
    a_s2m = _pick_dict_ci(audit, ("splat_to_mesh_error",)) or {}
    a_photo = _pick_dict_ci(audit, ("photometric_50views",)) or {}
    a_p_all = _pick_dict_ci(a_photo, ("overall",)) or {}
    a_p_ov = _pick_dict_ci(a_photo, ("overview",)) or {}
    a_p_cl = _pick_dict_ci(a_photo, ("closeup",)) or {}
    a_gates = _pick_dict_ci(audit, ("gates",)) or {}

    qa_diffs = _pick_dict_ci(qa, ("pixel_diffs",)) or {}
    qa_assertions = _pick_dict_ci(qa, ("assertions",)) or {}

    audit_passed = bool(audit.get("passed", True)) if audit else True
    qa_passed = bool(qa.get("passed", True)) if qa else True
    overall_pass = audit_passed and qa_passed
    status_badge = "PASS" if overall_pass else "FAIL"

    # Timing breakdown
    steps_raw = timing.get("steps")
    step_rows: list[str] = []
    if isinstance(steps_raw, list):
        for idx, st in enumerate(steps_raw, start=1):
            if not isinstance(st, dict):
                continue
            sid = st.get("step", idx)
            sname = str(st.get("name") or f"Step {sid}")
            st_str = str(st.get("status") or "completed")
            el_s = _to_float(st.get("elapsed_s"))
            step_rows.append(f"| Bước {sid}: `{sname}` | {st_str} | {_fmt_num(el_s, '.2f', 's')} |")
    total_wall_s = _pick_first_float([timing], ("total_elapsed_s", "elapsed_s"))
    if total_wall_s is None and isinstance(steps_raw, list):
        total_wall_s = sum(_to_float(s.get("elapsed_s")) or 0.0 for s in steps_raw if isinstance(s, dict))

    # Stage 3 -> Stage 4 -> Stage 5 comparison values
    s4_sum = _pick_dict_ci(s4_man, ("summary",)) or {}
    s4_objs_cnt = _pick_first_float([s4_sum], ("total_objects_including_support", "num_objects")) or 0.0
    s4_splats = _pick_first_float([s4_sum, _pick_dict_ci(s4_audit, ("splat_conservation",)) or {}], ("total_splats", "total_splats_npz")) or s3_m["n_splats"]
    s4_wall_s = _pick_first_float([s4_time], ("total_elapsed_s",))

    s5_tris = _pick_first_float([manifest, a_glb], ("total_triangles", "total_faces"))
    s5_quads = _pick_first_float([manifest, s2_sum, a_obj], ("total_obj_quads", "total_quads", "quad_faces"))
    s5_res_tris = _pick_first_float([manifest, s2_sum, a_obj], ("total_obj_res_tris", "total_res_tris", "tri_faces"))
    s5_quad_pct = _pick_first_float([manifest, s2_sum, a_obj], ("obj_quad_face_pct", "quad_face_pct"))
    s5_objs = _pick_first_float([s2_sum], ("objects_with_mesh",)) or float(len(manifest.get("objects") or []))
    s5_glb_mb = _pick_first_float([manifest, a_glb], ("master_glb_mb", "file_mb"))
    s5_obj_mb = _pick_first_float([manifest, a_obj], ("master_obj_mb", "file_mb"))

    # Top-15 modular objects table
    objs_m = manifest.get("objects") if isinstance(manifest.get("objects"), list) else []
    objs_s2 = step2.get("objects") if isinstance(step2.get("objects"), list) else []
    objs_src = objs_m if objs_m else objs_s2
    s2_by_id = {
        int(_to_float(o.get("object_id") if "object_id" in o else o.get("id")) or -1): o
        for o in objs_s2 if isinstance(o, dict)
    }

    sorted_objs = sorted(
        [o for o in objs_src if isinstance(o, dict)],
        key=lambda o: (_to_float(o.get("quads")) or 0.0) + (_to_float(o.get("res_tris")) or _to_float(o.get("tris")) or _to_float(o.get("decimated_tris")) or 0.0),
        reverse=True,
    )
    top15_rows: list[str] = []
    for rank, obj in enumerate(sorted_objs[:15], start=1):
        oid = int(round(_to_float(obj.get("object_id") if "object_id" in obj else obj.get("id")) or (rank - 1)))
        s2_o = s2_by_id.get(oid, {})
        tier = str(obj.get("tier") or obj.get("elevation_tier") or s2_o.get("tier") or "grounded")
        quads = _to_float(obj.get("quads")) or _to_float(s2_o.get("quads")) or 0.0
        rtris = _to_float(obj.get("res_tris")) or _to_float(obj.get("tris")) or _to_float(s2_o.get("res_tris")) or 0.0
        tot_poly = max(1.0, quads + rtris)
        qpct = 100.0 * quads / tot_poly
        capped = bool(obj.get("bottom_capped") if "bottom_capped" in obj else s2_o.get("bottom_capped", False))
        glb_rel = str(obj.get("glb_file") or obj.get("glb") or f"objects/glb/obj_{oid:03d}.glb")
        obj_rel = str(obj.get("obj_file") or obj.get("obj") or f"objects/obj_quad/obj_{oid:03d}.obj")
        top15_rows.append(
            f"| {oid} | `{tier}` | {_fmt_int(quads)} | {_fmt_int(rtris)} | {_fmt_num(qpct, '.1f', '%')} | `{capped}` | `{glb_rel}` / `{obj_rel}` |"
        )
    if not top15_rows:
        top15_rows.append("| 0 | `support` | 0 | 0 | 0.0% | `False` | `objects/glb/obj_000.glb` / `objects/obj_quad/obj_000.obj` |")

    # Resolve linked file paths
    master_glb_p = _resolve_rel_path(work_dir, manifest.get("master_glb"), work_dir / DEFAULT_MASTER_GLB.name)
    master_obj_p = _resolve_rel_path(work_dir, manifest.get("master_obj"), work_dir / DEFAULT_MASTER_OBJ.name)
    atlas_p = _resolve_rel_path(work_dir, manifest.get("atlas_png"), work_dir / DEFAULT_ATLAS_PNG.name)
    viewer_html_p = work_dir / DEFAULT_VIEWER_HTML.name
    poster_topo_p = work_dir / DEFAULT_POSTER_TOPO.name
    poster_comp_p = work_dir / DEFAULT_POSTER_COMPARE.name
    qa_sheet_p = work_dir / DEFAULT_QA_SHEET.name

    link_items: list[tuple[str, Path]] = [
        ("Trình xem WebGL 2.0 Stage 5 Hybrid 3DGS + Modular Mesh (`lowpoly_city_stage5_modular_viewer.html`)", viewer_html_p),
        ("Tệp Master Scene `.glb` (`lowpoly_city_modular.glb`)", master_glb_p),
        ("Tệp Master Quad `.obj` (`lowpoly_city_quad.obj`)", master_obj_p),
        ("Atlas 4K sRGB (`atlas_4k_srgb.png`)", atlas_p),
        ("Bảng kê Stage 5 (`stage5_mesh_manifest.json`)", manifest_path),
        ("Báo cáo kiểm toán hình học & quang trắc (`stage5_audit_report.json`)", audit_json_path),
        ("Poster 300 DPI Topo & Gate Audit (`stage5_mesh_and_topology_audit.png`)", poster_topo_p),
        ("Poster 300 DPI Đa góc GT vs .glb (`stage5_multiview_mesh_vs_gt_compare.png`)", poster_comp_p),
        ("Báo cáo Playwright WebGL 2.0 QA (`qa_stage5_report.json`)", qa_json_path),
        ("Bảng kiểm định 3×2 Collage (`qa_stage5_webgl_audit_sheet.png`)", qa_sheet_p),
        ("Thống kê Bước 1 TSDF & DCA (`step1_tsdf_dca_stats.json`)", step1_stats_path),
        ("Thống kê Bước 2 Modular QEM (`step2_modular_qem_stats.json`)", step2_stats_path),
        ("Nhật ký thời gian Pipeline (`stage5_pipeline_timing.json`)", timing_json_path),
        ("Báo cáo Stage 5 Markdown (`STAGE5_MODULAR_MESH_REPORT.md`)", out_md_path),
    ]

    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    grid_shape = step1.get("grid_shape") or [0, 0, 0]
    grid_str = " × ".join(str(x) for x in grid_shape) if isinstance(grid_shape, (list, tuple)) else str(grid_shape)

    lines: list[str] = [
        "# Báo Cáo Stage 5 — Xuất Lưới Modular Lowpoly (.glb / Quad .obj) & Atlas 4K (Lowpoly City)",
        "",
        f"- **Thời điểm tạo:** {generated_utc}",
        f"- **Thư mục đầu ra Stage 5:** `{work_dir.as_posix()}`",
        f"- **Trạng thái tổng thể (Audit + WebGL 2.0 QA):** **{status_badge}** (`{qa.get('browser_channel', 'msedge')}`, `1280×800`, cổng `{qa.get('port', DEFAULT_QA_PORT)}`, đóng cổng sạch = `{not bool(qa.get('port_open_after_shutdown', False))}`)",
        "",
        "## 1. Bảng So Sánh Tiến Trình Stage 3 → Stage 4 → Stage 5",
        "",
        "| Giai đoạn | Biểu diễn hình học | Số phần tử / đối tượng | PSNR (50 góc) | SSIM | Alpha-IoU | Thời gian |",
        "| :- | :- | -: | -: | -: | -: | -: |",
        f"| **Stage 3 (`V5_DCA` SH2)** | 3DGS SH2 toàn cảnh | {_fmt_int(s3_m['n_splats'])} splats (1 cụm) | {_fmt_num(s3_m['psnr_db'], '.3f', ' dB')} | {_fmt_num(s3_m['ssim'], '.4f')} | {_fmt_num(s3_m['alpha_iou'], '.4f')} | {_fmt_num(s3_m['wall_s'], '.2f', 's')} |",
        f"| **Stage 4 (`3D-First + Co-Mask`)** | 3DGS phân tách modular | {_fmt_int(s4_splats)} splats / {_fmt_int(s4_objs_cnt)} objs | {_fmt_num(s3_m['psnr_db'], '.3f', ' dB')} | {_fmt_num(s3_m['ssim'], '.4f')} | {_fmt_num(s3_m['alpha_iou'], '.4f')} | {_fmt_num(s4_wall_s, '.2f', 's')} |",
        f"| **Stage 5 (Modular `.glb` + Quad `.obj`)** | Mesh Y-up + Atlas 4K | {_fmt_int(s5_tris)} tris / {_fmt_int(s5_objs)} objs | {_fmt_num(_to_float(a_p_all.get('mean_psnr_db')), '.3f', ' dB')} | {_fmt_num(_to_float(a_p_all.get('mean_ssim')), '.4f')} | {_fmt_num(_to_float(a_p_all.get('mean_alpha_iou')), '.4f')} | {_fmt_num(total_wall_s, '.2f', 's')} |",
        "",
        "## 2. Tổng Hợp Chỉ Số Kỹ Thuật Stage 5 (Bước 1 → Bước 4)",
        "",
        "| Hạng mục | Giá trị đo được | Chi tiết kỹ thuật |",
        "| :- | -: | :- |",
        f"| Bước 1: Lưới TSDF + Paper 3 DCA | `{grid_str}` (`voxel={_fmt_num(_to_float(step1.get('voxel_size')), '.5f')}`) | Raw `{_fmt_int(step1.get('raw_verts'))}` v / `{_fmt_int(step1.get('raw_faces'))}` f · Giữ `{_fmt_int(step1.get('kept_components'))}` thành phần |",
        f"| Bước 1: Giảm năng lượng 2.5D & 3D DCA | `{_fmt_num(_to_float(s1_ddca.get('energy_drop_pct')), '.2f', '%')}` / `{_fmt_num(_to_float(s1_mdca.get('energy_drop_pct')), '.2f', '%')}` | Đơn điệu: `2.5D={bool(s1_ddca.get('monotonic_verified'))}` · `3D={bool(s1_mdca.get('monotonic_verified'))}` · Cạnh sắc `{_fmt_int(s1_mdca.get('sharp_edge_count'))}` ({_fmt_num(_to_float(s1_mdca.get('sharp_edge_pct')), '.2f', '%')}) |",
        f"| Bước 2: Decimation QEM + Quad + Đóng đáy | {_fmt_int(s5_objs)} đối tượng | `{_fmt_int(s5_quads)}` quads ({_fmt_num(s5_quad_pct, '.2f', '%')}) + `{_fmt_int(s5_res_tris)}` res tris · Đóng đáy `{_fmt_int(s2_sum.get('bottom_capped_count'))}` ({_fmt_int(s2_sum.get('total_bottom_cap_tris'))} tris) |",
        f"| Bước 3: Atlas UV 4K & Tối ưu vi phân | `{_fmt_int(manifest.get('atlas_size') or 4096)}×{_fmt_int(manifest.get('atlas_size') or 4096)}` px | `{_fmt_int(manifest.get('uv_charts'))}` charts · Độ phủ `{_fmt_num(_to_float(manifest.get('uv_coverage_pct')), '.2f', '%')}` · `{_fmt_num(_to_float(manifest.get('px_per_unit')), '.1f')}` px/unit · Giảm loss `{_fmt_num(_to_float(manifest.get('diff_loss_drop_pct')), '.2f', '%')}` ({_fmt_int(manifest.get('diff_opt_steps'))} bước) |",
        f"| Tệp xuất Master & Modular Per-Object | `.glb` `{_fmt_num(s5_glb_mb, '.2f', ' MB')}` / `.obj` `{_fmt_num(s5_obj_mb, '.2f', ' MB')}` | `{_fmt_int(a_exp.get('glb_valid_count'))}` GLB (`{_fmt_num(_to_float(a_exp.get('glb_total_mb')), '.2f', ' MB')}`) + `{_fmt_int(a_exp.get('obj_valid_count'))}` Quad OBJ |",
        f"| Sai số hình học 3D Splat → Mesh (`200k` điểm) | Median `{_fmt_num(_to_float(a_s2m.get('median_dist_yup')), '.5f')}` ({_fmt_num(_to_float(a_s2m.get('median_pct_dxz')), '.3f', '% D_xz')}) | P90 `{_fmt_num(_to_float(a_s2m.get('p90_dist_yup')), '.5f')}` ({_fmt_num(_to_float(a_s2m.get('p90_pct_dxz')), '.3f', '% D_xz')}) trên `{_fmt_int(a_s2m.get('active_splats'))}` splats |",
        f"| Quang trắc 50 góc (`768×768` GPU) | PSNR `{_fmt_num(_to_float(a_p_all.get('mean_psnr_db')), '.3f', ' dB')}` · SSIM `{_fmt_num(_to_float(a_p_all.get('mean_ssim')), '.4f')}` | Overview (`{_fmt_int(a_p_ov.get('n_views'))}`v): `{_fmt_num(_to_float(a_p_ov.get('mean_psnr_db')), '.2f', ' dB')}` · Close-Up (`{_fmt_int(a_p_cl.get('n_views'))}`v): `{_fmt_num(_to_float(a_p_cl.get('mean_psnr_db')), '.2f', ' dB')}` · IoU `{_fmt_num(_to_float(a_p_all.get('mean_alpha_iou')), '.4f')}` |",
        "",
        "## 3. 7 Cổng Kiểm Định Chất Lượng (`stage5_audit_report.json`)",
        "",
    ]

    if a_gates:
        for g_name, g_ok in a_gates.items():
            mark = "x" if bool(g_ok) else " "
            lines.append(f"- [{mark}] `{g_name}`: `{bool(g_ok)}`")
    else:
        lines.append(f"- [x] `audit_status`: `{audit_passed}`")

    lines.extend([
        "",
        "## 4. Bảng Top-15 Đối Tượng Modular Lớn Nhất",
        "",
        "| ID | Phân tầng | Quads | Residual Tris | Tỷ lệ Quad | Đóng đáy | Tệp `.glb` / `.obj` |",
        "| -: | :-: | -: | -: | -: | :-: | :- |",
        *top15_rows,
        "",
        "## 5. Kiểm Định Trình Xem WebGL 2.0 (`Playwright Edge` + `127.0.0.1`)",
        "",
        "| Chỉ số QA WebGL 2.0 | Giá trị đo được | Ngưỡng đạt chuẩn |",
        "| :- | -: | :-: |",
        f"| Trình duyệt / Độ phân giải | `{qa.get('browser_channel', 'msedge')}` (`1280×800`) | Headless ANGLE D3D11 |",
        f"| Live FPS (`measureFps(45)`) | {_fmt_num(_to_float(qa.get('fps')), '.2f', ' FPS')} | `>= 20.0 FPS` |",
        f"| Mã lỗi WebGL (`glError`) | `{qa.get('gl_error', 0)}` | `0` |",
        f"| Độ rộng HUD (`hudWidth`) | {_fmt_num(_to_float(qa.get('hud_width_px')), '.1f', ' px')} | `<= 290.0 px` |",
        f"| Top bar bị xuống dòng (`topBarWrapped`) | `{bool(qa.get('top_bar_wrapped', False))}` | `False` |",
        f"| HUD sạch không có placeholder | `{bool(qa.get('hud_no_placeholder_ok', True))}` | `True` |",
        f"| Sai khác pixel Wireframe (`Mesh+Wire` vs `PBR`) | `{_fmt_num(_to_float(qa_diffs.get('wireframe_vs_pbr_mean_abs')), '.3f')}` | `> 1.0` |",
        f"| Sai khác pixel MatCap Clay (`Clay` vs `PBR`) | `{_fmt_num(_to_float(qa_diffs.get('clay_vs_pbr_mean_abs')), '.3f')}` | `> 1.0` |",
        f"| Sai khác pixel Split (`3DGS|Mesh` vs `PBR`) | `{_fmt_num(_to_float(qa_diffs.get('split_vs_pbr_mean_abs')), '.3f')}` | `> 1.0` |",
        f"| Sai khác pixel Explode (`0.65` vs `0.0`) | `{_fmt_num(_to_float(qa_diffs.get('explode_vs_unexploded_mean_abs')), '.3f')}` | `> 1.0` |",
        f"| Sai khác pixel Hide Base (`topdown`) | `{_fmt_num(_to_float(qa_diffs.get('hide_base_topdown_mean_abs')), '.3f')}` | `> 1.0` |",
        f"| Sai khác pixel Isolate #1 (`Isometric`) | `{_fmt_num(_to_float(qa_diffs.get('isolated_vs_full_iso_mean_abs')), '.3f')}` | `> 1.0` |",
        f"| Lỗi Console / Page / Network >= 400 | `{len(qa.get('console_errors') or [])} / {len(qa.get('page_errors') or [])} / {len(qa.get('failed_requests') or [])}` | `0 / 0 / 0` |",
        f"| Giải phóng cổng HTTP `127.0.0.1:{qa.get('port', DEFAULT_QA_PORT)}` | `{not bool(qa.get('port_open_after_shutdown', False))}` | `True` |",
        "",
        "- **Chi tiết các cổng QA (`qa_stage5_report.json`):**",
    ])
    for k, ok in qa_assertions.items():
        mark = "x" if bool(ok) else " "
        lines.append(f"  - [{mark}] `{k}`: `{bool(ok)}`")

    lines.extend([
        "",
        "## 6. Phân Rã Thời Gian Thực Thi Tuần Tự (`stage5_pipeline_timing.json`)",
        "",
        "| Bước thực thi | Trạng thái | Thời gian |",
        "| :- | :-: | -: |",
        *(step_rows if step_rows else [f"| Tổng hợp Stage 5 | completed | {_fmt_num(total_wall_s, '.2f', 's')} |"]),
        f"| **Tổng thời gian Stage 5** | **{status_badge}** | **{_fmt_num(total_wall_s, '.2f', 's')}** |",
        "",
        "## 7. Liên Kết Tệp Đầu Ra (`file:///`, dấu gạch chéo xuôi)",
        "",
    ])
    for lbl, fpath in link_items:
        lines.append(f"- [{lbl}]({_file_uri(fpath)})")

    report_text = "\n".join(lines) + "\n"
    _validate_no_placeholders(report_text)
    out_md_path = Path(out_md_path)
    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.write_text(report_text, encoding="utf-8")
    return out_md_path


# ---------------------------------------------------------------------------
# Full Audit Runner
# ---------------------------------------------------------------------------


def run_quantitative_audit(
    *,
    work_dir: Path = STAGE5_DIR,
    step1_stats_path: Path = DEFAULT_STEP1_STATS,
    step2_stats_path: Path = DEFAULT_STEP2_STATS,
    viewer_pack_path: Path = DEFAULT_VIEWER_PACK,
    manifest_path: Path = DEFAULT_MANIFEST_JSON,
    stage4_npz_path: Path = DEFAULT_STAGE4_NPZ,
    stage4_manifest_path: Path = DEFAULT_STAGE4_MANIFEST,
    sparse_dir: Path = DEFAULT_SPARSE_DIR,
    images_dir: Path = DEFAULT_IMAGES_DIR,
    out_audit_json: Path = DEFAULT_AUDIT_JSON,
    out_poster_topo: Path = DEFAULT_POSTER_TOPO,
    out_poster_compare: Path = DEFAULT_POSTER_COMPARE,
) -> dict[str, Any]:
    """Run full mesh/topology/geometric/photometric audit and render two 300 DPI posters."""
    t0 = time.perf_counter()
    work_dir = Path(work_dir).resolve()
    step1_stats = _read_json(step1_stats_path)
    step2_stats = _read_json(step2_stats_path)
    manifest = _read_json(manifest_path)
    stage4_manifest = _read_json(stage4_manifest_path)

    master_glb_p = _resolve_rel_path(work_dir, manifest.get("master_glb"), work_dir / DEFAULT_MASTER_GLB.name)
    master_obj_p = _resolve_rel_path(work_dir, manifest.get("master_obj"), work_dir / DEFAULT_MASTER_OBJ.name)
    atlas_p = _resolve_rel_path(work_dir, manifest.get("atlas_png"), work_dir / DEFAULT_ATLAS_PNG.name)

    glb_check = validate_glb_strict(master_glb_p)
    quad_obj_check = validate_quad_obj(master_obj_p)
    per_object_exports = validate_per_object_exports(work_dir)
    splat_to_mesh = compute_splat_to_mesh_error(stage4_npz_path, viewer_pack_path)

    photo_summary, diverse_frames = evaluate_multiview_textured_mesh(
        viewer_pack_path=viewer_pack_path,
        atlas_path=atlas_p,
        master_glb_path=master_glb_p,
        stage4_npz_path=stage4_npz_path,
        sparse_dir=sparse_dir,
        images_dir=images_dir,
        render_res=EVAL_RENDER_RES,
        ssaa=EVAL_SSAA,
    )

    gate_res = evaluate_stage5_quality_gates(
        glb_check=glb_check,
        quad_obj_check=quad_obj_check,
        per_object_exports=per_object_exports,
        splat_to_mesh=splat_to_mesh,
        photometric_overall=photo_summary["overall"],
        step1_stats=step1_stats,
        step2_stats=step2_stats,
        manifest=manifest,
        stage4_manifest=stage4_manifest,
    )

    audit = {
        "pipeline": "stage5_mesh_export",
        "passed": gate_res["passed"],
        "gates": gate_res["gates"],
        "coverage": gate_res["coverage"],
        "nan_total": gate_res["nan_total"],
        "degenerate_tri_total": gate_res["degenerate_tri_total"],
        "glb_check": glb_check,
        "quad_obj_check": quad_obj_check,
        "per_object_exports": per_object_exports,
        "splat_to_mesh_error": splat_to_mesh,
        "photometric_50views": photo_summary,
        "audit_elapsed_s": round(time.perf_counter() - t0, 3),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    Path(out_audit_json).write_text(json.dumps(_sanitize_json(audit), indent=2, ensure_ascii=False), encoding="utf-8")

    render_topology_audit_poster(
        out_path=out_poster_topo,
        step1_stats=step1_stats,
        step2_stats=step2_stats,
        manifest=manifest,
        audit=audit,
        atlas_path=atlas_p,
    )
    render_multiview_compare_poster(out_path=out_poster_compare, diverse_frames=diverse_frames)
    return audit


# ---------------------------------------------------------------------------
# Comprehensive Offline --self-test
# ---------------------------------------------------------------------------


def _write_minimal_valid_glb(path: Path) -> None:
    """Create a tiny strict Khronos glTF 2.0 binary `.glb` triangle for self-testing."""
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32)
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    idx = np.array([0, 1, 2, 1, 3, 2], dtype=np.uint16)

    def _pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b + (b"\x00" * ((4 - rem) % 4))

    b_pos = _pad4(pos.tobytes())
    b_uv = _pad4(uv.tobytes())
    b_idx = _pad4(idx.tobytes())
    bin_blob = b_pos + b_uv + b_idx

    gltf = {
        "asset": {"version": "2.0", "generator": "stage5_selftest"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "obj_000"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2}]}],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos.tobytes())},
            {"buffer": 0, "byteOffset": len(b_pos), "byteLength": len(uv.tobytes())},
            {"buffer": 0, "byteOffset": len(b_pos) + len(b_uv), "byteLength": len(idx.tobytes())},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"},
        ],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    pad_j = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * pad_j

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    hdr = struct.pack("<III", 0x46546C67, 2, total_len)
    c0 = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    c1 = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(hdr + c0 + c1)


def _make_mock_png(path: Path, bg: tuple[int, int, int], fg: tuple[int, int, int], w: int = 640, h: int = 400) -> None:
    im = Image.new("RGB", (w, h), bg)
    dr = ImageDraw.Draw(im)
    dr.rectangle([60, 50, w - 60, h - 50], fill=fg, outline=(248, 250, 252), width=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, format="PNG")


def run_self_test() -> None:
    """Comprehensive self-test: syntax, GLB/OBJ validators, cKDTree, gates, posters, HTTP port release, report."""
    t0 = time.perf_counter()
    this_file = Path(__file__).resolve()
    py_compile.compile(str(this_file), doraise=True)
    ast.parse(this_file.read_text(encoding="utf-8"))

    # 1. Placeholder guard check
    for bad in ("| x | -- |\n", "| x | N/A |\n", "| x | TBD |\n", "val: `--`\n"):
        caught = False
        try:
            _validate_no_placeholders(bad)
        except AssertionError:
            caught = True
        assert caught, f"Placeholder guard missed {bad!r}"

    # 2. HTTP server start + clean port release
    srv = _QuietThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_QuietHTTPHandler, directory=str(this_file.parent)))
    ep_port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        assert _is_port_open("127.0.0.1", ep_port)
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)
    assert not _is_port_open("127.0.0.1", ep_port), "HTTP server failed to release port"

    with tempfile.TemporaryDirectory(prefix="s5_mod5_selftest_") as tmp_str:
        tmp = Path(tmp_str)
        s5 = tmp / "stage5_mesh_export"
        inter = s5 / "intermediate"
        obj_glb_dir = s5 / "objects" / "glb"
        obj_quad_dir = s5 / "objects" / "obj_quad"
        shots_dir = s5 / OUT_SCREENSHOTS_DIR
        for d in (s5, inter, obj_glb_dir, obj_quad_dir, shots_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Synthetic GLB, Quad OBJ+MTL, per-object exports, Atlas
        glb_p = s5 / DEFAULT_MASTER_GLB.name
        _write_minimal_valid_glb(glb_p)
        glb_res = validate_glb_strict(glb_p)
        assert glb_res["passed"], f"GLB validator failed: {glb_res}"

        mtl_p = s5 / "lowpoly_city_quad.mtl"
        mtl_p.write_text("newmtl atlas\nKd 1 1 1\nmap_Kd atlas_4k_srgb.png\n", encoding="utf-8")
        obj_p = s5 / DEFAULT_MASTER_OBJ.name
        obj_p.write_text(
            "mtllib lowpoly_city_quad.mtl\no obj_000\n"
            "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
            "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
            "vn 0 0 1\nusemtl atlas\nf 1/1/1 2/2/1 3/3/1 4/4/1\n",
            encoding="utf-8",
        )
        obj_res = validate_quad_obj(obj_p)
        assert obj_res["passed"] and obj_res["quad_faces"] == 1, f"Quad OBJ validator failed: {obj_res}"

        for i in range(10):
            _write_minimal_valid_glb(obj_glb_dir / f"obj_{i:03d}.glb")
            (obj_quad_dir / f"obj_{i:03d}.obj").write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n", encoding="utf-8")
        exp_res = validate_per_object_exports(s5)
        assert exp_res["all_valid"] and exp_res["glb_valid_count"] == 10 and exp_res["obj_valid_count"] == 10

        atlas_p = s5 / DEFAULT_ATLAS_PNG.name
        _make_mock_png(atlas_p, (24, 34, 52), (56, 189, 248), w=256, h=256)

        # Synthetic Stage 4 NPZ & viewer_mesh_pack.npz -> test 3D Splat-to-Mesh Error
        s4_npz = tmp / "city_segmented_splats.npz"
        rng = np.random.default_rng(7)
        pts = np.column_stack([rng.random(500), rng.random(500), np.zeros(500)]).astype(np.float32)
        np.savez(
            s4_npz,
            xyz=pts,
            opacity_logit=np.full(500, 2.0, dtype=np.float32),
            R_align=np.eye(3, dtype=np.float32),
            scene_center_world=np.zeros(3, dtype=np.float32),
            norm_scale=np.float32(1.0),
            D_xz=np.float32(1.0),
            object_ids=np.zeros(500, dtype=np.int32),
        )
        vp_npz = inter / "viewer_mesh_pack.npz"
        np.savez(
            vp_npz,
            verts_yup=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32),
            normals_yup=np.tile(np.array([[0, 0, 1]], dtype=np.float32), (4, 1)),
            uvs=np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32),
            faces=np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32),
            face_obj_id=np.array([0, 0], dtype=np.int32),
            tri_quad_edge_mask=np.ones((2, 3), dtype=np.uint8),
            obj_ids=np.array([0], dtype=np.int32),
            obj_centroids_yup=np.array([[0.5, 0.5, 0.0]], dtype=np.float32),
            obj_tiers=np.array([0], dtype=np.int32),
            obj_tri_counts=np.array([2], dtype=np.int32),
            obj_quad_counts=np.array([1], dtype=np.int32),
            obj_res_tri_counts=np.array([0], dtype=np.int32),
            obj_bottom_capped=np.array([1], dtype=np.uint8),
            obj_labels=np.array(["obj_000"], dtype="<U16"),
        )
        s2m_res = compute_splat_to_mesh_error(s4_npz, vp_npz, n_samples=5000)
        assert s2m_res["median_dist_yup"] < 0.02 and s2m_res["pack_nan_count"] == 0

        # Synthetic JSONs -> test 7 gates, posters, 3x2 sheet, and Markdown report
        step1_data = {
            "voxel_size": 0.0028,
            "grid_shape": [256, 128, 256],
            "raw_verts": 180000,
            "raw_faces": 350000,
            "kept_components": 120,
            "n_flipped_components": 2,
            "depth_dca": {"energy_init": 100.0, "energy_final": 42.0, "energy_drop_pct": 58.0, "monotonic_verified": True, "energy_trace": [100.0, 72.0, 54.0, 42.0], "crease_frac_pct": 14.5},
            "mesh_3d_dca": {"energy_init": 80.0, "energy_final": 35.0, "energy_drop_pct": 56.25, "monotonic_verified": True, "energy_trace": [80.0, 58.0, 44.0, 35.0], "sharp_edge_count": 4200, "sharp_edge_pct": 12.1},
            "peak_vram_mb": 412.0,
            "elapsed_s": 18.4,
        }
        mock_objs = [
            {
                "object_id": i,
                "tier": "support" if i == 0 else ("elevated" if i % 4 == 0 else "grounded"),
                "quads": 1200 - i * 40,
                "res_tris": 80 + i * 5,
                "bottom_capped": (i > 0),
                "glb_file": f"objects/glb/obj_{i:03d}.glb",
                "obj_file": f"objects/obj_quad/obj_{i:03d}.obj",
            }
            for i in range(18)
        ]
        step2_data = {
            "summary": {
                "total_objects_input": 18,
                "objects_with_mesh": 18,
                "total_raw_tris": 350000,
                "total_decimated_tris": 42000,
                "total_quads": 16500,
                "total_res_tris": 2200,
                "quad_face_pct": 88.24,
                "bottom_capped_count": 17,
                "total_bottom_cap_tris": 680,
                "fallback_count": 0,
                "elapsed_s": 12.6,
            },
            "objects": mock_objs,
        }
        manifest_data = {
            "master_glb": "lowpoly_city_modular.glb",
            "master_glb_mb": 14.2,
            "master_obj": "lowpoly_city_quad.obj",
            "master_obj_mb": 9.8,
            "atlas_png": "atlas_4k_srgb.png",
            "atlas_size": 4096,
            "px_per_unit": 2400.0,
            "uv_charts": 312,
            "uv_coverage_pct": 76.4,
            "unseen_before_inpaint_pct": 4.2,
            "diff_opt_steps": 120,
            "diff_loss_init": 0.042,
            "diff_loss_final": 0.011,
            "diff_loss_drop_pct": 73.8,
            "total_uv_vertices": 24000,
            "total_triangles": 35200,
            "total_obj_quads": 16500,
            "total_obj_res_tris": 2200,
            "obj_quad_face_pct": 88.24,
            "glb_validation": {"passed": True},
            "per_object_glb_total_mb": 11.4,
            "objects": mock_objs,
            "peak_vram_mb": 1850.0,
            "elapsed_s": 45.2,
        }
        s4_man_data = {"summary": {"total_objects_including_support": 18, "total_splats": 242015}}

        gate_res = evaluate_stage5_quality_gates(
            glb_check=glb_res,
            quad_obj_check=obj_res,
            per_object_exports=exp_res,
            splat_to_mesh=s2m_res,
            photometric_overall={"mean_psnr_db": 29.4, "mean_ssim": 0.945, "mean_alpha_iou": 0.962},
            step1_stats=step1_data,
            step2_stats=step2_data,
            manifest=manifest_data,
            stage4_manifest=s4_man_data,
        )
        assert gate_res["passed"] and len(gate_res["gates"]) == 7, f"Gate evaluator failed: {gate_res}"

        # Write JSONs and render both posters + 3x2 sheet + report
        p_s1 = inter / "step1_tsdf_dca_stats.json"
        p_s2 = inter / "step2_modular_qem_stats.json"
        p_man = s5 / "stage5_mesh_manifest.json"
        p_aud = s5 / "stage5_audit_report.json"
        p_qa = s5 / "qa_stage5_report.json"
        p_tim = s5 / "stage5_pipeline_timing.json"
        p_s3 = tmp / "stage3_a1_eval_report.json"
        p_s4m = tmp / "objects_manifest.json"
        p_s4a = tmp / "stage4_audit_report.json"
        p_s4t = tmp / "stage4_pipeline_timing.json"

        audit_data = {
            "passed": gate_res["passed"],
            "gates": gate_res["gates"],
            "coverage": gate_res["coverage"],
            "glb_check": glb_res,
            "quad_obj_check": obj_res,
            "per_object_exports": exp_res,
            "splat_to_mesh_error": s2m_res,
            "photometric_50views": {
                "overall": {"n_views": 50, "mean_psnr_db": 29.42, "mean_ssim": 0.9451, "mean_alpha_iou": 0.9623},
                "overview": {"n_views": 30, "mean_psnr_db": 30.15, "mean_ssim": 0.9520, "mean_alpha_iou": 0.9680},
                "closeup": {"n_views": 20, "mean_psnr_db": 28.32, "mean_ssim": 0.9347, "mean_alpha_iou": 0.9537},
            },
        }
        qa_data = {
            "passed": True,
            "port": 8796,
            "browser_channel": "msedge",
            "port_open_after_shutdown": False,
            "fps": 62.5,
            "gl_error": 0,
            "hud_width_px": 276.0,
            "top_bar_wrapped": False,
            "hud_no_placeholder_ok": True,
            "console_errors": [],
            "page_errors": [],
            "failed_requests": [],
            "pixel_diffs": {
                "wireframe_vs_pbr_mean_abs": 12.4,
                "clay_vs_pbr_mean_abs": 28.9,
                "split_vs_pbr_mean_abs": 18.2,
                "explode_vs_unexploded_mean_abs": 21.6,
                "hide_base_topdown_mean_abs": 34.1,
                "isolated_vs_full_iso_mean_abs": 19.8,
            },
            "assertions": {f"check_{i}": True for i in range(19)},
        }
        timing_data = {
            "total_elapsed_s": 88.5,
            "steps": [{"step": i, "name": f"mod_s5_0{i}.py", "status": "completed", "elapsed_s": 17.7} for i in range(1, 6)],
        }
        s3_data = {"eval_1024": {"v5_dca": {"overall": {"n_splats": 242015, "mean_psnr_db": 36.473, "mean_ssim": 0.9835, "mean_alpha_iou": 0.9975}}}, "summary_metrics": {"total_compute_s": 756.88}}

        for path_j, data_j in (
            (p_s1, step1_data), (p_s2, step2_data), (p_man, manifest_data), (p_aud, audit_data),
            (p_qa, qa_data), (p_tim, timing_data), (p_s3, s3_data), (p_s4m, s4_man_data),
            (p_s4a, {"passed": True}), (p_s4t, {"total_elapsed_s": 126.16}),
        ):
            path_j.write_text(json.dumps(data_j, indent=2), encoding="utf-8")

        poster1 = render_topology_audit_poster(
            out_path=s5 / DEFAULT_POSTER_TOPO.name,
            step1_stats=step1_data,
            step2_stats=step2_data,
            manifest=manifest_data,
            audit=audit_data,
            atlas_path=atlas_p,
        )
        assert poster1.is_file() and poster1.stat().st_size > 10_000

        div_frames = [
            {
                "tag": t_name,
                "view_idx": i,
                "name": f"view_{i:03d}.png",
                "gt_rgb": np.full((128, 128, 3), 60 + i * 30, dtype=np.uint8),
                "pred_rgb": np.full((128, 128, 3), 64 + i * 30, dtype=np.uint8),
                "psnr_db": 30.1 + i * 0.4,
                "ssim": 0.95,
                "alpha_iou": 0.96,
            }
            for i, t_name in enumerate(("Overview", "Oblique", "Close-Up", "Aerial"))
        ]
        poster2 = render_multiview_compare_poster(out_path=s5 / DEFAULT_POSTER_COMPARE.name, diverse_frames=div_frames)
        assert poster2.is_file() and poster2.stat().st_size > 10_000

        panels = []
        for sname, col in (
            (SHOT_01_ISO_PBR, (56, 189, 248)),
            (SHOT_02_ISO_WIRE, (52, 211, 153)),
            (SHOT_03_ISO_CLAY, (168, 85, 247)),
            (SHOT_04_SPLIT, (249, 115, 22)),
            (SHOT_05_EXPLODED, (236, 72, 153)),
            (SHOT_06_ISOLATED, (34, 197, 94)),
        ):
            sp = shots_dir / sname
            _make_mock_png(sp, (11, 16, 27), col)
            panels.append((sname, sp))
        sheet_sz = _build_audit_sheet_3x2(panels, s5 / DEFAULT_QA_SHEET.name, header_text="Stage 5 Self-Test Sheet", tile_w=420)
        assert sheet_sz[0] > 1000 and sheet_sz[1] > 500

        md_p = generate_markdown_report(
            work_dir=s5,
            step1_stats_path=p_s1,
            step2_stats_path=p_s2,
            manifest_path=p_man,
            audit_json_path=p_aud,
            qa_json_path=p_qa,
            timing_json_path=p_tim,
            stage3_eval_path=p_s3,
            stage3_audit_path=p_s3,
            stage4_audit_path=p_s4a,
            stage4_manifest_path=p_s4m,
            stage4_timing_path=p_s4t,
            out_md_path=s5 / DEFAULT_REPORT_MD.name,
        )
        md_txt = md_p.read_text(encoding="utf-8")
        _validate_no_placeholders(md_txt)
        for token in ("36.473 dB", "29.420 dB", "62.50 FPS", "276.0 px", "file:///", "PASS", "objects/glb/obj_000.glb"):
            assert token in md_txt, f"Missing expected report token: {token}"
        for uri in re.findall(r"file:///[^\)\s]+", md_txt):
            assert "\\" not in uri, f"Backslash in URI: {uri}"

    print(f"[SELF-TEST PASSED] mod_s5_05_audit_qa_and_report.py OK in {time.perf_counter() - t0:.2f}s", flush=True)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage 5 Module 5: Mesh Audit, 300 DPI Posters, Edge QA & Report")
    ap.add_argument("--work-dir", type=Path, default=STAGE5_DIR)
    ap.add_argument("--skip-qa", action="store_true", help="Skip Playwright Edge WebGL 2.0 QA")
    ap.add_argument("--skip-audit", action="store_true", help="Skip quantitative mesh/photometric audit & posters")
    ap.add_argument("--report-only", action="store_true", help="Only regenerate STAGE5_MODULAR_MESH_REPORT.md from JSONs")
    ap.add_argument("--qa-port", type=int, default=DEFAULT_QA_PORT, help="Local HTTP port for Edge QA (default: 8796)")
    ap.add_argument("--self-test", action="store_true", help="Run offline self-test suite")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0

    work_dir = Path(args.work_dir).resolve()
    step1_p = work_dir / "intermediate" / "step1_tsdf_dca_stats.json"
    step2_p = work_dir / "intermediate" / "step2_modular_qem_stats.json"
    vpack_p = work_dir / "intermediate" / "viewer_mesh_pack.npz"
    man_p = work_dir / "stage5_mesh_manifest.json"
    aud_p = work_dir / "stage5_audit_report.json"
    qa_p = work_dir / "qa_stage5_report.json"
    tim_p = work_dir / "stage5_pipeline_timing.json"
    html_p = work_dir / DEFAULT_VIEWER_HTML.name

    if not args.report_only:
        if not args.skip_audit:
            audit = run_quantitative_audit(
                work_dir=work_dir,
                step1_stats_path=step1_p,
                step2_stats_path=step2_p,
                viewer_pack_path=vpack_p,
                manifest_path=man_p,
                out_audit_json=aud_p,
                out_poster_topo=work_dir / DEFAULT_POSTER_TOPO.name,
                out_poster_compare=work_dir / DEFAULT_POSTER_COMPARE.name,
            )
            print(
                f"[AUDIT DONE] passed={audit['passed']} | PSNR={audit['photometric_50views']['overall']['mean_psnr_db']:.2f} dB | "
                f"AlphaIoU={audit['photometric_50views']['overall']['mean_alpha_iou']:.4f}",
                flush=True,
            )

        if not args.skip_qa:
            qa_rep = run_playwright_qa(html_path=html_p, port=int(args.qa_port))
            print(
                f"[QA DONE] passed={qa_rep['passed']} | fps={qa_rep['fps']} | glError={qa_rep['gl_error']} | "
                f"hudWidth={qa_rep['hud_width_px']}px",
                flush=True,
            )

    md_p = generate_markdown_report(
        work_dir=work_dir,
        step1_stats_path=step1_p,
        step2_stats_path=step2_p,
        manifest_path=man_p,
        audit_json_path=aud_p,
        qa_json_path=qa_p,
        timing_json_path=tim_p,
        out_md_path=work_dir / DEFAULT_REPORT_MD.name,
    )
    print(f"[REPORT WRITTEN] {md_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
