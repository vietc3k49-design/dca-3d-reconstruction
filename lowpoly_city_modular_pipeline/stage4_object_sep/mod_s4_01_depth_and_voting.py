#!/usr/bin/env python3
"""
Stage 4 Module 1 (`3D-First` Object Separation):
NVRTC CUDA Median Depth, Z-Buffer Visibility, and Multi-View FastSAM 3D->2D Voting.

Strictly isolated to `stage4_object_sep/` (never modifies prior stage directories).
General-purpose: zero hardcoded scene-specific class names or metric constants.
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import ctypes
import json
import math
import os
import re
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


STAGE4_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = STAGE4_DIR.parent
DEFAULT_CU_PATH = STAGE4_DIR / "stage4_depth_zbuf_kernels.cu"
DEFAULT_REFINED_NPZ = PIPELINE_DIR / "stage3_v5_dca_a1" / "city_v5_dca_a1_refined.npz"
DEFAULT_SPARSE_DIR = PIPELINE_DIR / "stage2_sfm" / "clean_colmap_scene" / "sparse" / "0"
DEFAULT_SPARSE_FALLBACK_DIR = PIPELINE_DIR / "stage2_sfm" / "sparse_txt" / "0"
DEFAULT_MASKS_DIR = PIPELINE_DIR / "stage1_detect_v2_fastsam" / "masks_2d"
DEFAULT_OUT_NPZ = STAGE4_DIR / "depth_zbuf" / "depth_summary.npz"

# COLMAP camera model registry: model_id -> (name, num_params)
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


def ptr(t: torch.Tensor | None) -> ctypes.c_uint64:
    """Return raw CUDA device pointer as `ctypes.c_uint64` (0 when None)."""
    return ctypes.c_uint64(0 if t is None else t.data_ptr())


def _qvec_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """Convert unit quaternion `(qw, qx, qy, qz)` to 3x3 world-to-camera matrix `R`."""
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
    """Extract `(fx, fy, cx, cy)` from standard COLMAP camera models."""
    if model_name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        fx = fy = float(params[0])
        cx, cy = float(params[1]), float(params[2])
        return fx, fy, cx, cy
    if model_name in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "FOV", "THIN_PRISM_FISHEYE"):
        return float(params[0]), float(params[1]), float(params[2]), float(params[3])
    raise ValueError(f"Unsupported COLMAP camera model '{model_name}'")


def _read_null_terminated_str(f: Any) -> str:
    """Read a null-terminated UTF-8 string from an open binary file."""
    buf = bytearray()
    while True:
        ch = f.read(1)
        if not ch or ch == b"\x00":
            break
        buf.extend(ch)
    return buf.decode("utf-8", errors="replace")


def parse_cameras_bin(cameras_path: Path) -> dict[int, dict[str, Any]]:
    """Parse COLMAP `cameras.bin` into `{camera_id: {model, width, height, fx, fy, cx, cy}}`."""
    cams: dict[int, dict[str, Any]] = {}
    with Path(cameras_path).open("rb") as f:
        num_cameras = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cameras):
            cam_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            if model_id not in _COLMAP_BIN_MODELS:
                raise ValueError(f"Unknown COLMAP binary camera model_id={model_id} in {cameras_path}")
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
    """Parse COLMAP `images.bin` into filename-sorted view records with `R`, `t`, `C = -R.T @ t`."""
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
            res = float(np.max(np.abs(R @ C + t)))
            if res > 1e-6:
                raise AssertionError(f"Extrinsics check failed for {name}: max(|R@C+t|)={res:.3e}")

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
    """Parse COLMAP `cameras.txt` into `{camera_id: {model, width, height, fx, fy, cx, cy}}`."""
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
        cams[cam_id] = {
            "model": model,
            "width": width,
            "height": height,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
        }
    if not cams:
        raise RuntimeError(f"No cameras parsed from {cameras_path}")
    return cams


def parse_images_txt(images_path: Path) -> list[dict[str, Any]]:
    """Parse COLMAP `images.txt` into filename-sorted view records with `R`, `t`, `C = -R.T @ t`."""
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
            if len(toks) < 10:
                raise ValueError(f"Malformed pose line in {images_path}: {stripped}")
            img_id = int(toks[0])
            qw, qx, qy, qz = (float(x) for x in toks[1:5])
            tx, ty, tz = (float(x) for x in toks[5:8])
            cam_id = int(toks[8])
            name = " ".join(toks[9:])

            R = _qvec_to_rotmat(qw, qx, qy, qz)
            t = np.array([tx, ty, tz], dtype=np.float64)
            C = -(R.T @ t)
            res = float(np.max(np.abs(R @ C + t)))
            if res > 1e-6:
                raise AssertionError(f"Extrinsics check failed for {name}: max(|R@C+t|)={res:.3e}")

            records.append(
                {
                    "image_id": img_id,
                    "camera_id": cam_id,
                    "name": name,
                    "R": R,
                    "t": t,
                    "C": C,
                }
            )
            expect_pts2d = True
        else:
            expect_pts2d = False

    if not records:
        raise RuntimeError(f"No images parsed from {images_path}")
    records.sort(key=lambda r: r["name"])
    return records


def load_colmap_views(sparse_dir: Path, render_res: int) -> dict[str, Any]:
    """
    Load COLMAP cameras & images (`.bin` preferred, `.txt` fallback) and scale intrinsics to `render_res`.
    """
    sdir = Path(sparse_dir)
    if (sdir / "cameras.bin").is_file() and (sdir / "images.bin").is_file():
        cams = parse_cameras_bin(sdir / "cameras.bin")
        records = parse_images_bin(sdir / "images.bin")
        source_fmt = "bin"
    elif (sdir / "cameras.txt").is_file() and (sdir / "images.txt").is_file():
        cams = parse_cameras_txt(sdir / "cameras.txt")
        records = parse_images_txt(sdir / "images.txt")
        source_fmt = "txt"
    elif (
        DEFAULT_SPARSE_FALLBACK_DIR != sdir
        and (DEFAULT_SPARSE_FALLBACK_DIR / "cameras.txt").is_file()
        and (DEFAULT_SPARSE_FALLBACK_DIR / "images.txt").is_file()
    ):
        cams = parse_cameras_txt(DEFAULT_SPARSE_FALLBACK_DIR / "cameras.txt")
        records = parse_images_txt(DEFAULT_SPARSE_FALLBACK_DIR / "images.txt")
        source_fmt = "txt_fallback"
        sdir = DEFAULT_SPARSE_FALLBACK_DIR
    else:
        raise FileNotFoundError(f"Could not find COLMAP cameras/images (.bin or .txt) in {sparse_dir}")

    n_views = len(records)
    R_arr = np.empty((n_views, 9), dtype=np.float32)
    C_arr = np.empty((n_views, 3), dtype=np.float32)
    K_arr = np.empty((n_views, 4), dtype=np.float32)
    view_names: list[str] = []
    view_ids: list[str] = []

    W_render = int(render_res)
    H_render = int(render_res)

    for idx, rec in enumerate(records):
        cam = cams[rec["camera_id"]]
        sx = float(W_render) / float(cam["width"])
        sy = float(H_render) / float(cam["height"])
        R_arr[idx] = rec["R"].reshape(9).astype(np.float32)
        C_arr[idx] = rec["C"].astype(np.float32)
        K_arr[idx] = np.array(
            [cam["fx"] * sx, cam["fy"] * sy, cam["cx"] * sx, cam["cy"] * sy],
            dtype=np.float32,
        )
        name = rec["name"]
        view_names.append(name)
        m_vid = re.match(r"^(view_\d{3})", Path(name).stem)
        view_ids.append(m_vid.group(1) if m_vid is not None else Path(name).stem)

    return {
        "sparse_dir": str(sdir),
        "format": source_fmt,
        "n_views": n_views,
        "R": R_arr,
        "C": C_arr,
        "K": K_arr,
        "view_names": view_names,
        "view_ids": view_ids,
    }


def select_preview_indices(view_names: list[str]) -> np.ndarray:
    """
    Select 6 preview view indices: 2 `tierA`, 2 `tierC`, 2 `tierE` if available,
    otherwise 6 evenly spaced indices across the registered views.
    """
    n_views = len(view_names)
    if n_views == 0:
        raise ValueError("Cannot select preview indices from 0 views")

    tier_a = [i for i, n in enumerate(view_names) if "_tiera_" in n.lower() or n.lower().startswith("tiera_")]
    tier_c = [i for i, n in enumerate(view_names) if "_tierc_" in n.lower() or n.lower().startswith("tierc_")]
    tier_e = [
        i
        for i, n in enumerate(view_names)
        if "_tiere_" in n.lower() or n.lower().startswith("tiere_") or "closeup" in n.lower()
    ]

    if len(tier_a) >= 2 and len(tier_c) >= 2 and len(tier_e) >= 2:
        picked = [
            tier_a[0],
            tier_a[len(tier_a) // 2],
            tier_c[0],
            tier_c[len(tier_c) // 2],
            tier_e[0],
            tier_e[len(tier_e) // 2],
        ]
        return np.asarray(picked, dtype=np.int32)

    return np.linspace(0, n_views - 1, 6, dtype=np.int32)


def load_mask_id_map(mask_npz_path: Path, render_res: int) -> tuple[np.ndarray, int, int]:
    """
    Streaming-unpack a FastSAM `masks_2d/{view_id}.npz` file one row at a time using
    `np.unpackbits(..., bitorder="big")`, downsample to `render_res`, filter giant
    (`area_frac > 0.50`) and speck (`area_px < 16`) masks, sort descending by `area_frac`,
    and paint largest-to-smallest into `mask_id_map[H, W]` (`int32`, 0 = unlabeled).

    Returns `(mask_id_map, valid_mask_count, rejected_giant_count)`.
    """
    H_tgt = int(render_res)
    W_tgt = int(render_res)
    mask_id_map = np.zeros((H_tgt, W_tgt), dtype=np.int32)

    with np.load(str(mask_npz_path), allow_pickle=False) as d:
        H_mask = int(d["height"])
        W_mask = int(d["width"])
        inst_packed = d["inst_masks_packed"]
        area_px = d["area_px"]
        area_frac = d["area_frac"]

        n_masks = int(inst_packed.shape[0])
        if n_masks == 0:
            return mask_id_map, 0, 0

        rejected_giant = 0
        valid_indices: list[int] = []
        for k in range(n_masks):
            af = float(area_frac[k])
            ap = int(area_px[k])
            if af > 0.50:
                rejected_giant += 1
                continue
            if ap < 16:
                continue
            valid_indices.append(k)

        if not valid_indices:
            return mask_id_map, 0, rejected_giant

        # Largest-to-smallest painter order so nested/smaller instances sit on top
        valid_indices.sort(key=lambda k: (-float(area_frac[k]), k))
        if len(valid_indices) > 32767:
            raise OverflowError(f"Valid mask count {len(valid_indices)} exceeds int16 limit in {mask_npz_path}")

        hw = H_mask * W_mask
        exact_res = (H_mask == H_tgt and W_mask == W_tgt)
        int_stride = (H_mask % H_tgt == 0 and W_mask % W_tgt == 0)
        sy = H_mask // H_tgt if int_stride else 1
        sx = W_mask // W_tgt if int_stride else 1

        for inst_id, k in enumerate(valid_indices, start=1):
            bits = np.unpackbits(inst_packed[k], bitorder="big")[:hw]
            mask_full = bits.reshape(H_mask, W_mask)
            if exact_res:
                mask_ds = mask_full.astype(bool)
            elif int_stride:
                mask_ds = mask_full[::sy, ::sx].astype(bool)
            else:
                mask_ds = cv2.resize(
                    mask_full.astype(np.uint8),
                    (W_tgt, H_tgt),
                    interpolation=cv2.INTER_NEAREST,
                ) > 0
            mask_id_map[mask_ds] = inst_id

        return mask_id_map, len(valid_indices), rejected_giant


class DepthZBufEngine:
    """Native NVRTC (`compute_86`, C++17) Median Depth & Top-Splat Z-Buffer Renderer."""

    KERNEL_NAMES = (
        "project_gaussians_geom_kernel",
        "emit_tile_keys_kernel",
        "find_tile_ranges_kernel",
        "render_median_depth_zbuf_kernel",
    )

    def __init__(
        self,
        cu_path: Path | str = DEFAULT_CU_PATH,
        alpha_thresh: float = 1.0 / 255.0,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("DepthZBufEngine requires a CUDA GPU.")
        self.device = torch.device("cuda")
        torch.cuda.init()
        with torch.cuda.device(self.device):
            _ = torch.empty(1, device=self.device)

        self.cu_path = Path(cu_path)
        self.alpha_thresh = float(alpha_thresh)

        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if hasattr(os, "add_dll_directory") and torch_lib.exists():
            os.add_dll_directory(str(torch_lib))
        nvrtc_dlls = sorted(torch_lib.glob("nvrtc64_*.dll"))
        if not nvrtc_dlls:
            raise RuntimeError(f"Could not find nvrtc64_*.dll inside {torch_lib}")
        self.nvrtc = ctypes.CDLL(str(nvrtc_dlls[-1]))
        self.cuda = ctypes.CDLL("nvcuda.dll")
        self._configure_ctypes()

        src_bytes = self.cu_path.read_bytes()
        major, minor = torch.cuda.get_device_capability(self.device)
        arch_candidates: list[str] = []
        for cand in ("compute_86", f"compute_{major}{minor}", "compute_75"):
            if cand not in arch_candidates:
                arch_candidates.append(cand)

        ptx_buf = None
        last_err = ""
        for arch in arch_candidates:
            prog = ctypes.c_void_p()
            rc = self.nvrtc.nvrtcCreateProgram(
                ctypes.byref(prog), src_bytes, self.cu_path.name.encode("ascii"), 0, None, None
            )
            if rc != 0:
                last_err = f"nvrtcCreateProgram failed: rc={rc}"
                continue
            opts = (ctypes.c_char_p * 3)(
                f"--gpu-architecture={arch}".encode("ascii"),
                b"--std=c++17",
                b"--fmad=true",
            )
            rc = self.nvrtc.nvrtcCompileProgram(prog, 3, opts)
            log_sz = ctypes.c_size_t()
            self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            compile_log = ""
            if log_sz.value > 1:
                log_buf = ctypes.create_string_buffer(log_sz.value)
                self.nvrtc.nvrtcGetProgramLog(prog, log_buf)
                compile_log = log_buf.value.decode("utf-8", errors="replace")

            if rc == 0:
                ptx_sz = ctypes.c_size_t()
                self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
                ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
                self.nvrtc.nvrtcGetPTX(prog, ptx_buf)
                self.ptx_bytes = int(ptx_sz.value)
                self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                break

            self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            last_err = f"NVRTC compilation failed ({arch}, rc={rc}):\n{compile_log}"

        if ptx_buf is None:
            raise RuntimeError(last_err or "NVRTC compilation failed")

        self.module = ctypes.c_void_p()
        with torch.cuda.device(self.device):
            rc = self.cuda.cuModuleLoadData(ctypes.byref(self.module), ptx_buf)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed: rc={rc}")

        self.fns: dict[str, ctypes.c_void_p] = {}
        for name in self.KERNEL_NAMES:
            fn = ctypes.c_void_p()
            rc = self.cuda.cuModuleGetFunction(ctypes.byref(fn), self.module, name.encode("ascii"))
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed: rc={rc}")
            self.fns[name] = fn

    def _configure_ctypes(self) -> None:
        for fn_name in (
            "nvrtcCreateProgram",
            "nvrtcCompileProgram",
            "nvrtcGetProgramLogSize",
            "nvrtcGetProgramLog",
            "nvrtcGetPTXSize",
            "nvrtcGetPTX",
            "nvrtcDestroyProgram",
        ):
            getattr(self.nvrtc, fn_name).restype = ctypes.c_int

        for fn_name in ("cuModuleLoadData", "cuModuleGetFunction", "cuLaunchKernel"):
            getattr(self.cuda, fn_name).restype = ctypes.c_int

    def launch(self, name: str, grid: tuple[int, int, int], block: tuple[int, int, int], args_c: list[Any]) -> None:
        n_args = len(args_c)
        void_arr = (ctypes.c_void_p * n_args)(
            *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args_c]
        )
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
            void_arr,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed with CUDA Driver error {rc}")

    @torch.no_grad()
    def render_depth_zbuf_batch(
        self,
        xyz_t: torch.Tensor,
        scales_t: torch.Tensor,
        quats_t: torch.Tensor,
        opacity_logit_t: torch.Tensor,
        cam_R_t: torch.Tensor,
        cam_C_t: torch.Tensor,
        cam_K_t: torch.Tensor,
        W: int,
        H: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Render `[B, H, W]` `median_depth` (`float32`), `alpha_map` (`float32`),
        and `top_splat_id` (`int32`, global splat index in `0..N-1` or `-1`).
        """
        B = int(cam_R_t.shape[0])
        N = int(xyz_t.shape[0])
        BN = B * N
        tiles_x = (W + 15) // 16
        tiles_y = (H + 15) // 16

        proj_data = torch.empty((BN, 7), dtype=torch.float32, device=self.device)
        tile_bbox = torch.empty((BN, 4), dtype=torch.int32, device=self.device)
        depths = torch.empty((BN,), dtype=torch.float32, device=self.device)
        tiles_touched = torch.zeros((BN,), dtype=torch.int32, device=self.device)

        blk = 256
        grd = (BN + blk - 1) // blk
        if BN > 0:
            self.launch(
                "project_gaussians_geom_kernel",
                (grd, 1, 1),
                (blk, 1, 1),
                [
                    ptr(xyz_t),
                    ptr(scales_t),
                    ptr(quats_t),
                    ptr(opacity_logit_t),
                    ptr(cam_R_t),
                    ptr(cam_C_t),
                    ptr(cam_K_t),
                    ctypes.c_int(B),
                    ctypes.c_int(N),
                    ctypes.c_int(W),
                    ctypes.c_int(H),
                    ctypes.c_int(tiles_x),
                    ctypes.c_int(tiles_y),
                    ctypes.c_float(self.alpha_thresh),
                    ptr(proj_data),
                    ptr(tile_bbox),
                    ptr(depths),
                    ptr(tiles_touched),
                ],
            )

        tt_i64 = tiles_touched.to(torch.int64)
        cum = torch.cumsum(tt_i64, dim=0)
        total_inter = int(cum[-1].item()) if BN > 0 else 0

        median_depth = torch.empty((B, H, W), dtype=torch.float32, device=self.device)
        alpha_map = torch.empty((B, H, W), dtype=torch.float32, device=self.device)
        top_splat_id = torch.empty((B, H, W), dtype=torch.int32, device=self.device)
        tile_ranges = torch.zeros((B * tiles_x * tiles_y, 2), dtype=torch.int32, device=self.device)

        if total_inter > 0:
            offsets = cum - tt_i64
            keys = torch.empty((total_inter,), dtype=torch.int64, device=self.device)
            vals = torch.empty((total_inter,), dtype=torch.int32, device=self.device)
            self.launch(
                "emit_tile_keys_kernel",
                (grd, 1, 1),
                (blk, 1, 1),
                [
                    ptr(tile_bbox),
                    ptr(depths),
                    ptr(tiles_touched),
                    ptr(offsets),
                    ctypes.c_int(B),
                    ctypes.c_int(N),
                    ctypes.c_int(tiles_x),
                    ctypes.c_int(tiles_y),
                    ptr(keys),
                    ptr(vals),
                ],
            )
            sorted_keys, s_idx = torch.sort(keys)
            sorted_vals = vals[s_idx].contiguous()
            del keys, vals, s_idx, offsets

            self.launch(
                "find_tile_ranges_kernel",
                ((total_inter + 255) // 256, 1, 1),
                (256, 1, 1),
                [ptr(sorted_keys), ctypes.c_longlong(total_inter), ptr(tile_ranges)],
            )
            del sorted_keys
        else:
            sorted_vals = torch.empty((1,), dtype=torch.int32, device=self.device)

        del tt_i64, cum, tile_bbox, depths, tiles_touched

        self.launch(
            "render_median_depth_zbuf_kernel",
            (tiles_x, tiles_y, B),
            (16, 16, 1),
            [
                ptr(tile_ranges),
                ptr(sorted_vals),
                ptr(proj_data),
                ctypes.c_int(B),
                ctypes.c_int(N),
                ctypes.c_int(W),
                ctypes.c_int(H),
                ctypes.c_int(tiles_x),
                ctypes.c_int(tiles_y),
                ctypes.c_float(self.alpha_thresh),
                ptr(median_depth),
                ptr(alpha_map),
                ptr(top_splat_id),
            ],
        )
        del tile_ranges, sorted_vals, proj_data
        return median_depth, alpha_map, top_splat_id


@torch.no_grad()
def run_depth_and_voting(
    refined_npz: Path,
    sparse_dir: Path,
    masks_dir: Path,
    out_npz: Path,
    render_res: int = 768,
    batch_size: int = 1,
    cu_path: Path = DEFAULT_CU_PATH,
) -> dict[str, Any]:
    """
    Execute Stage 4 median-depth Z-buffer rendering and multi-view FastSAM 3D->2D voting.
    """
    t0 = time.perf_counter()
    H = int(render_res)
    W = int(render_res)
    batch_size = max(1, int(batch_size))

    with np.load(str(refined_npz), allow_pickle=False) as g:
        xyz_np = np.asarray(g["xyz"], dtype=np.float32)
        scales_np = np.asarray(g["scales"], dtype=np.float32)
        quats_np = np.asarray(g["quats_wxyz"], dtype=np.float32)
        op_logit_np = np.asarray(g["opacity_logit"], dtype=np.float32)

    n_splats = int(xyz_np.shape[0])
    if n_splats == 0:
        raise RuntimeError(f"Empty splat array in {refined_npz}")

    xyz_min = xyz_np.min(axis=0).astype(np.float64)
    xyz_max = xyz_np.max(axis=0).astype(np.float64)
    scene_diag = max(float(np.linalg.norm(xyz_max - xyz_min)), 1e-6)

    views = load_colmap_views(sparse_dir, render_res=render_res)
    n_views = int(views["n_views"])
    view_names: list[str] = views["view_names"]
    view_ids: list[str] = views["view_ids"]

    preview_indices = select_preview_indices(view_names)
    preview_map: dict[int, list[int]] = {}
    for slot, v_idx in enumerate(preview_indices.tolist()):
        preview_map.setdefault(int(v_idx), []).append(slot)

    engine = DepthZBufEngine(cu_path=cu_path)
    device = engine.device
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    xyz_t = torch.from_numpy(np.ascontiguousarray(xyz_np)).to(device=device, dtype=torch.float32)
    scales_t = torch.from_numpy(np.ascontiguousarray(scales_np)).to(device=device, dtype=torch.float32)
    quats_t = torch.from_numpy(np.ascontiguousarray(quats_np)).to(device=device, dtype=torch.float32)
    op_logit_t = torch.from_numpy(np.ascontiguousarray(op_logit_np)).to(device=device, dtype=torch.float32)

    r_i_t = torch.max(scales_t, dim=1).values
    tol_i_t = torch.maximum(3.0 * r_i_t, torch.full_like(r_i_t, 0.012 * scene_diag))
    splat_arange_t = torch.arange(n_splats, dtype=torch.int64, device=device)

    R_all_t = torch.from_numpy(views["R"]).to(device=device, dtype=torch.float32)
    C_all_t = torch.from_numpy(views["C"]).to(device=device, dtype=torch.float32)
    K_all_t = torch.from_numpy(views["K"]).to(device=device, dtype=torch.float32)

    splat_mask_ids = np.full((n_splats, n_views), -1, dtype=np.int16)
    splat_vis_count_u16 = np.zeros((n_splats,), dtype=np.uint16)
    view_valid_mask_counts = np.zeros((n_views,), dtype=np.int32)
    view_rejected_giant_counts = np.zeros((n_views,), dtype=np.int32)

    n_prev = int(len(preview_indices))
    preview_depths_f16 = np.zeros((n_prev, H, W), dtype=np.float16)
    preview_alphas_u8 = np.zeros((n_prev, H, W), dtype=np.uint8)
    preview_mask_maps_i16 = np.zeros((n_prev, H, W), dtype=np.int16)

    masks_dir_p = Path(masks_dir)
    labeled_votes_total = 0
    vis_votes_total = 0

    for b0 in range(0, n_views, batch_size):
        b1 = min(n_views, b0 + batch_size)
        med_d_b, alpha_b, top_id_b = engine.render_depth_zbuf_batch(
            xyz_t=xyz_t,
            scales_t=scales_t,
            quats_t=quats_t,
            opacity_logit_t=op_logit_t,
            cam_R_t=R_all_t[b0:b1],
            cam_C_t=C_all_t[b0:b1],
            cam_K_t=K_all_t[b0:b1],
            W=W,
            H=H,
        )

        for bv, v_idx in enumerate(range(b0, b1)):
            vid = view_ids[v_idx]
            mask_npz = masks_dir_p / f"{vid}.npz"
            if not mask_npz.is_file():
                raise FileNotFoundError(f"Missing FastSAM mask NPZ for {view_names[v_idx]}: {mask_npz}")

            mask_id_map, n_valid, n_giant = load_mask_id_map(mask_npz, render_res=render_res)
            view_valid_mask_counts[v_idx] = int(n_valid)
            view_rejected_giant_counts[v_idx] = int(n_giant)

            mask_map_t = torch.from_numpy(mask_id_map).to(device=device, dtype=torch.int32)

            R_v = R_all_t[v_idx].view(3, 3)
            C_v = C_all_t[v_idx]
            fx, fy, cx, cy = K_all_t[v_idx].tolist()

            cam_pos = (xyz_t - C_v[None, :]) @ R_v.T
            depth_v = cam_pos[:, 2]
            inv_z = 1.0 / torch.clamp(depth_v, min=1e-6)
            ux = fx * cam_pos[:, 0] * inv_z + cx
            uy = fy * cam_pos[:, 1] * inv_z + cy
            ix = torch.floor(ux).to(torch.int64)
            iy = torch.floor(uy).to(torch.int64)

            in_bounds = (depth_v > 0.05) & (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            ix_c = torch.clamp(ix, 0, W - 1)
            iy_c = torch.clamp(iy, 0, H - 1)

            alpha_px = alpha_b[bv, iy_c, ix_c]
            med_d_px = med_d_b[bv, iy_c, ix_c]
            top_id_px = top_id_b[bv, iy_c, ix_c].to(torch.int64)
            mask_px = mask_map_t[iy_c, ix_c]

            vis_mask = (
                in_bounds
                & (alpha_px >= 0.25)
                & ((top_id_px == splat_arange_t) | (torch.abs(depth_v - med_d_px) <= tol_i_t))
            )

            votes_v = torch.full((n_splats,), -1, dtype=torch.int16, device=device)
            votes_v[vis_mask] = mask_px[vis_mask].to(torch.int16)

            votes_cpu = votes_v.cpu().numpy()
            vis_cpu = vis_mask.cpu().numpy()
            splat_mask_ids[:, v_idx] = votes_cpu
            splat_vis_count_u16 += vis_cpu.astype(np.uint16)

            n_vis_v = int(vis_cpu.sum())
            n_lbl_v = int((votes_cpu > 0).sum())
            vis_votes_total += n_vis_v
            labeled_votes_total += n_lbl_v

            if v_idx in preview_map:
                d_cpu = med_d_b[bv].cpu().numpy().astype(np.float16)
                a_cpu = np.clip(np.round(alpha_b[bv].cpu().numpy() * 255.0), 0.0, 255.0).astype(np.uint8)
                m_cpu = mask_id_map.astype(np.int16)
                for slot in preview_map[v_idx]:
                    preview_depths_f16[slot] = d_cpu
                    preview_alphas_u8[slot] = a_cpu
                    preview_mask_maps_i16[slot] = m_cpu

            del mask_map_t, cam_pos, depth_v, inv_z, ux, uy, ix, iy, in_bounds, ix_c, iy_c
            del alpha_px, med_d_px, top_id_px, mask_px, vis_mask, votes_v

        del med_d_b, alpha_b, top_id_b

    torch.cuda.synchronize(device)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    elapsed_s = float(time.perf_counter() - t0)

    splat_vis_count = np.clip(splat_vis_count_u16, 0, 255).astype(np.uint8)

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(out_path),
        splat_mask_ids=splat_mask_ids,
        splat_vis_count=splat_vis_count,
        view_names=np.asarray(view_names),
        view_ids=np.asarray(view_ids),
        view_valid_mask_counts=view_valid_mask_counts,
        view_rejected_giant_counts=view_rejected_giant_counts,
        preview_indices=preview_indices,
        preview_depths_f16=preview_depths_f16,
        preview_alphas_u8=preview_alphas_u8,
        preview_mask_maps_i16=preview_mask_maps_i16,
        render_res=np.int32(render_res),
        elapsed_s=np.float32(elapsed_s),
        peak_vram_mb=np.float32(peak_vram_mb),
    )

    zero_vis = int((splat_vis_count == 0).sum())
    stats: dict[str, Any] = {
        "refined_npz": str(refined_npz),
        "sparse_dir": views["sparse_dir"],
        "sparse_format": views["format"],
        "masks_dir": str(masks_dir),
        "out_npz": str(out_path),
        "n_splats": n_splats,
        "n_views": n_views,
        "render_res": int(render_res),
        "batch_size": int(batch_size),
        "scene_diag": round(scene_diag, 6),
        "elapsed_s": round(elapsed_s, 3),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "vis_count_min": int(splat_vis_count.min()),
        "vis_count_median": float(np.median(splat_vis_count)),
        "vis_count_mean": round(float(splat_vis_count.mean()), 3),
        "vis_count_max": int(splat_vis_count.max()),
        "zero_vis_splats": zero_vis,
        "pct_zero_vis": round(100.0 * zero_vis / max(n_splats, 1), 3),
        "vis_votes_total": int(vis_votes_total),
        "labeled_votes_total": int(labeled_votes_total),
        "labeled_vote_frac": round(float(labeled_votes_total) / max(vis_votes_total, 1), 5),
        "valid_masks_per_view_min": int(view_valid_mask_counts.min()),
        "valid_masks_per_view_median": float(np.median(view_valid_mask_counts)),
        "valid_masks_per_view_max": int(view_valid_mask_counts.max()),
        "valid_masks_total": int(view_valid_mask_counts.sum()),
        "rejected_giant_total": int(view_rejected_giant_counts.sum()),
        "preview_indices": [int(x) for x in preview_indices.tolist()],
        "preview_view_ids": [view_ids[int(x)] for x in preview_indices.tolist()],
    }

    stats_path = out_path.parent / "depth_voting_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def _check_gpu_idle_for_selftest() -> None:
    """Check `nvidia-smi` before running the lightweight NVRTC self-test."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.free,utilization.gpu", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            print(f"[self-test] GPU status: {proc.stdout.strip()}")
    except Exception as exc:
        print(f"[self-test] nvidia-smi check skipped: {exc}")


def _write_synthetic_colmap_bin(sparse_dir: Path, W: int, H: int, fx: float, fy: float, cx: float, cy: float) -> None:
    """Write a minimal valid COLMAP `cameras.bin` + `images.bin` for 2 views looking down +Z."""
    sparse_dir.mkdir(parents=True, exist_ok=True)
    with (sparse_dir / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<iiQQ4d", 1, 1, W, H, fx, fy, cx, cy))

    # View 0: identity R, C = (0, 0, 0) -> t = (0, 0, 0)
    # View 1: identity R, C = (0.15, 0.0, 0.0) -> t = (-0.15, 0, 0)
    views = [
        (1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), "view_000_tierA_mid_full_el+28_az000.png"),
        (2, (1.0, 0.0, 0.0, 0.0), (-0.15, 0.0, 0.0), "view_001_tierE_closeup_center.png"),
    ]
    with (sparse_dir / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(views)))
        for img_id, (qw, qx, qy, qz), (tx, ty, tz), name in views:
            f.write(struct.pack("<I7dI", img_id, qw, qx, qy, qz, tx, ty, tz, 1))
            f.write(name.encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", 0))


def run_self_test() -> None:
    """
    Lightweight (<= 200 splats, 64x64) end-to-end self-test verifying:
      1. `bitorder="big"` streaming unpack & `[::2, ::2]` downsampling
      2. Giant (`>0.50`) and speck (`<16 px`) mask filtering + largest-to-smallest painting
      3. NVRTC `stage4_depth_zbuf_kernels.cu` compilation & execution
      4. Z-buffer occlusion gating (occluded back splats get `-1`, unoccluded front/side get mask IDs)
      5. Exact output NPZ keys/dtypes and stats JSON schema
    """
    t0 = time.perf_counter()
    _check_gpu_idle_for_selftest()
    if not torch.cuda.is_available():
        raise RuntimeError("--self-test requires CUDA to verify NVRTC depth & Z-buffer kernels")

    H_mask, W_mask = 128, 128
    render_res = 64

    with tempfile.TemporaryDirectory(prefix="stage4_selftest_") as tmp_str:
        tmp = Path(tmp_str)
        sparse_dir = tmp / "sparse_0"
        masks_dir = tmp / "masks_2d"
        masks_dir.mkdir(parents=True, exist_ok=True)

        fx = fy = 64.0
        cx = cy = 64.0
        _write_synthetic_colmap_bin(sparse_dir, W=W_mask, H=H_mask, fx=fx, fy=fy, cx=cx, cy=cy)

        # Build synthetic 3D scene (16x16=64 front, 16 occluded back, 16 side = 96 splats <= 200):
        # At render_res=64, scaled intrinsics are fx'=fy'=32.0, cx'=cy'=32.0.
        xyz_list: list[list[float]] = []
        scales_list: list[list[float]] = []

        # 1) Front occluder wall: 8x8 grid covering pixel box [24..40, 24..40] at z = 1.0
        for gy in np.linspace(-0.22, 0.22, 8):
            for gx in np.linspace(-0.22, 0.22, 8):
                xyz_list.append([float(gx), float(gy), 1.0])
                scales_list.append([0.055, 0.055, 0.01])
        n_front = 64

        # 2) Occluded back cluster behind the front wall at z = 3.0 (projects near center (32, 32))
        for gy in np.linspace(-0.15, 0.15, 4):
            for gx in np.linspace(-0.15, 0.15, 4):
                xyz_list.append([float(gx), float(gy), 3.0])
                scales_list.append([0.03, 0.03, 0.01])
        n_back = 16

        # 3) Unoccluded side object projecting around pixel (12, 12) at z = 2.0 -> x = (12.5-32)/32*2 = -1.21875
        for gy in np.linspace(-1.25, -1.15, 4):
            for gx in np.linspace(-1.25, -1.15, 4):
                xyz_list.append([float(gx), float(gy), 2.0])
                scales_list.append([0.04, 0.04, 0.01])
        n_side = 16

        n_total = n_front + n_back + n_side
        assert n_total <= 200
        xyz_np = np.asarray(xyz_list, dtype=np.float32)
        scales_np = np.asarray(scales_list, dtype=np.float32)
        quats_np = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_total, 1))
        op_logit_np = np.full((n_total,), 4.0, dtype=np.float32)  # sigmoid(4) ~= 0.982

        refined_npz = tmp / "refined.npz"
        np.savez(
            str(refined_npz),
            xyz=xyz_np,
            scales=scales_np,
            quats_wxyz=quats_np,
            opacity_logit=op_logit_np,
        )

        # Synthetic masks at 128x128 (downsamples via [::2, ::2] to 64x64):
        # Mask 0: giant background (> 0.50 area_frac) -> MUST be rejected
        m_giant = np.zeros((H_mask, W_mask), dtype=np.uint8)
        m_giant[:, :96] = 1  # 128 * 96 / 16384 = 0.75
        # Mask 1: valid front object mask around center [40:88, 40:88] (area_px=2304, frac=0.1406)
        m_front = np.zeros((H_mask, W_mask), dtype=np.uint8)
        m_front[40:88, 40:88] = 1
        # Mask 2: valid side object mask around [14:36, 14:36] (area_px=484, frac=0.0295)
        m_side = np.zeros((H_mask, W_mask), dtype=np.uint8)
        m_side[14:36, 14:36] = 1
        # Mask 3: tiny speck (< 16 px) -> MUST be skipped
        m_speck = np.zeros((H_mask, W_mask), dtype=np.uint8)
        m_speck[2:4, 2:4] = 1  # area_px = 4

        masks_raw = [m_giant, m_side, m_front, m_speck]  # intentionally unsorted to test descending sort
        packed = np.stack([np.packbits(m.reshape(-1), bitorder="big") for m in masks_raw], axis=0)
        area_px = np.array([int(m.sum()) for m in masks_raw], dtype=np.int32)
        area_frac = (area_px.astype(np.float32) / float(H_mask * W_mask)).astype(np.float32)

        for vid in ("view_000", "view_001"):
            np.savez(
                str(masks_dir / f"{vid}.npz"),
                height=np.int32(H_mask),
                width=np.int32(W_mask),
                inst_masks_packed=packed,
                area_px=area_px,
                area_frac=area_frac,
            )

        # Verify direct bitorder="big" unpack & filtering before pipeline call
        id_map, n_valid, n_giant = load_mask_id_map(masks_dir / "view_000.npz", render_res=render_res)
        assert n_giant == 1, f"Expected 1 giant mask rejected, got {n_giant}"
        assert n_valid == 2, f"Expected 2 valid masks, got {n_valid}"
        # Largest valid mask (m_front, frac=0.1406) -> ID 1; smaller (m_side, frac=0.0295) -> ID 2
        assert np.array_equal(id_map == 1, m_front[::2, ::2].astype(bool)), "bitorder='big' mismatch for front mask"
        assert np.array_equal(id_map == 2, m_side[::2, ::2].astype(bool)), "bitorder='big' mismatch for side mask"
        assert int(id_map[1, 1]) == 0, "Speck mask (<16 px) should have been skipped"

        out_npz = tmp / "depth_zbuf" / "depth_summary.npz"
        stats = run_depth_and_voting(
            refined_npz=refined_npz,
            sparse_dir=sparse_dir,
            masks_dir=masks_dir,
            out_npz=out_npz,
            render_res=render_res,
            batch_size=2,
            cu_path=DEFAULT_CU_PATH,
        )

        stats_json = out_npz.parent / "depth_voting_stats.json"
        assert stats_json.is_file(), "Missing depth_voting_stats.json"
        loaded_stats = json.loads(stats_json.read_text(encoding="utf-8"))
        assert loaded_stats["rejected_giant_total"] == 2

        with np.load(str(out_npz), allow_pickle=False) as out:
            expected_keys = {
                "splat_mask_ids",
                "splat_vis_count",
                "view_names",
                "view_ids",
                "view_valid_mask_counts",
                "view_rejected_giant_counts",
                "preview_indices",
                "preview_depths_f16",
                "preview_alphas_u8",
                "preview_mask_maps_i16",
                "render_res",
                "elapsed_s",
                "peak_vram_mb",
            }
            missing = expected_keys - set(out.files)
            assert not missing, f"Missing keys in depth_summary.npz: {missing}"
            assert out["splat_mask_ids"].shape == (n_total, 2) and out["splat_mask_ids"].dtype == np.int16
            assert out["splat_vis_count"].shape == (n_total,) and out["splat_vis_count"].dtype == np.uint8
            assert out["preview_indices"].shape == (6,) and out["preview_indices"].dtype == np.int32
            assert out["preview_depths_f16"].shape == (6, render_res, render_res)
            assert out["preview_alphas_u8"].shape == (6, render_res, render_res)
            assert out["preview_mask_maps_i16"].shape == (6, render_res, render_res)
            assert int(out["render_res"]) == render_res

            v0_votes = out["splat_mask_ids"][:, 0]
            front_votes = v0_votes[:n_front]
            back_votes = v0_votes[n_front : n_front + n_back]
            side_votes = v0_votes[n_front + n_back :]

            assert np.all(front_votes == 1), f"Front occluder should vote mask ID 1, got {front_votes}"
            assert np.all(back_votes == -1), f"Occluded back splats must be gated (-1), got {back_votes}"
            assert np.all(side_votes == 2), f"Unoccluded side splats should vote mask ID 2, got {side_votes}"

    elapsed = time.perf_counter() - t0
    print(
        f"[self-test] PASS in {elapsed:.2f}s | N={n_total} (front={n_front}, occluded_back={n_back}, side={n_side}) "
        f"| peak_vram={stats['peak_vram_mb']:.2f} MB | rejected_giant={stats['rejected_giant_total']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 4 NVRTC Median Depth, Z-Buffer Visibility, and Multi-View FastSAM Voting."
    )
    parser.add_argument("--refined-npz", type=Path, default=DEFAULT_REFINED_NPZ)
    parser.add_argument("--sparse-dir", type=Path, default=DEFAULT_SPARSE_DIR)
    parser.add_argument("--masks-dir", type=Path, default=DEFAULT_MASKS_DIR)
    parser.add_argument("--out-npz", type=Path, default=DEFAULT_OUT_NPZ)
    parser.add_argument("--render-res", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    stats = run_depth_and_voting(
        refined_npz=args.refined_npz,
        sparse_dir=args.sparse_dir,
        masks_dir=args.masks_dir,
        out_npz=args.out_npz,
        render_res=args.render_res,
        batch_size=args.batch_size,
        cu_path=DEFAULT_CU_PATH,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
