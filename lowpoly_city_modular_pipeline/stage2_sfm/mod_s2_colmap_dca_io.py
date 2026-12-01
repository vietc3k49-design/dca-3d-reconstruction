#!/usr/bin/env python3
"""
Self-contained Stage 2 I/O, Sim(3) Geometry, SDCABIN1/SDCAOUT1, PLY & RGB Backfill Utilities.

All imports are standard library, installed third-party packages, or local to stage2_sfm.
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import json
import math
import struct
import tempfile
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

__all__ = [
    "CAMERA_MODEL_IDS",
    "CAMERA_MODEL_NAMES",
    "_qvec_to_rotmat",
    "_rotmat_to_qvec",
    "_rotmats_to_colmap_qvecs",
    "read_colmap_bin",
    "write_colmap_bin",
    "write_colmap_bin_model",
    "write_colmap_sparse_txt",
    "read_colmap_sparse_txt",
    "write_sdcabin1",
    "read_sdcabin1",
    "read_sdca_state",
    "write_sdca_state",
    "similarity",
    "transform_sim3",
    "project",
    "cauchy_cost",
    "eval_vs_gt",
    "load_sketchfab_gt_for_names",
    "write_ply_xyzrgb",
    "backfill_true_rgb_from_images",
]

CAMERA_MODEL_IDS: dict[int, tuple[str, int]] = {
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
CAMERA_MODEL_NAMES: dict[str, tuple[int, int]] = {
    name: (mid, n_params) for mid, (name, n_params) in CAMERA_MODEL_IDS.items()
}

_UNPACK_U64 = struct.Struct("<Q").unpack_from
_PACK_U64 = struct.Struct("<Q").pack
_UNPACK_CAM_HDR = struct.Struct("<IiQQ").unpack_from
_PACK_CAM_HDR = struct.Struct("<IiQQ").pack
_UNPACK_IMG_POSE = struct.Struct("<I4d3dI").unpack_from
_PACK_IMG_POSE = struct.Struct("<I4d3dI").pack

_P2D_DTYPE = np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<i8")], align=False)
_PT3D_HDR_DTYPE = np.dtype(
    [
        ("pid", "<u8"),
        ("xyz", "<f8", (3,)),
        ("rgb", "u1", (3,)),
        ("err", "<f8"),
        ("tlen", "<u8"),
    ],
    align=False,
)
_TRACK_UNPACK_CACHE: dict[int, struct.Struct] = {}


def _qvec_to_rotmat(
    qw_or_qvec: float | Sequence[float] | np.ndarray,
    qx: float | None = None,
    qy: float | None = None,
    qz: float | None = None,
) -> np.ndarray:
    """Convert Hamilton quaternion (qw, qx, qy, qz) to 3x3 world-to-camera rotation matrix."""
    if qx is None:
        q = np.asarray(qw_or_qvec, dtype=np.float64).ravel()
        if q.size != 4:
            raise ValueError(f"Expected 4 quaternion elements, got {q.size}")
        qw, qx_v, qy_v, qz_v = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    else:
        assert qy is not None and qz is not None
        qw, qx_v, qy_v, qz_v = float(qw_or_qvec), float(qx), float(qy), float(qz)

    n = math.sqrt(qw * qw + qx_v * qx_v + qy_v * qy_v + qz_v * qz_v)
    if n > 0.0:
        inv = 1.0 / n
        qw *= inv
        qx_v *= inv
        qy_v *= inv
        qz_v *= inv
    xx, yy, zz = qx_v * qx_v, qy_v * qy_v, qz_v * qz_v
    xy, xz, yz = qx_v * qy_v, qx_v * qz_v, qy_v * qz_v
    wx, wy, wz = qw * qx_v, qw * qy_v, qw * qz_v
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _rotmats_to_colmap_qvecs(R: np.ndarray) -> np.ndarray:
    """Vectorized Shepperd conversion of (N, 3, 3) rotation matrices to canonical (qw, qx, qy, qz)."""
    R_arr = np.asarray(R, dtype=np.float64)
    n = len(R_arr)
    q = np.empty((n, 4), dtype=np.float64)
    if n == 0:
        return q

    r00, r01, r02 = R_arr[:, 0, 0], R_arr[:, 0, 1], R_arr[:, 0, 2]
    r10, r11, r12 = R_arr[:, 1, 0], R_arr[:, 1, 1], R_arr[:, 1, 2]
    r20, r21, r22 = R_arr[:, 2, 0], R_arr[:, 2, 1], R_arr[:, 2, 2]

    k0 = 1.0 + r00 + r11 + r22
    k1 = 1.0 + r00 - r11 - r22
    k2 = 1.0 - r00 + r11 - r22
    k3 = 1.0 - r00 - r11 + r22
    choice = np.argmax(np.column_stack((k0, k1, k2, k3)), axis=1)

    m0 = choice == 0
    if np.any(m0):
        s = 2.0 * np.sqrt(np.maximum(k0[m0], 1e-30))
        q[m0, 0] = 0.25 * s
        q[m0, 1] = (r21[m0] - r12[m0]) / s
        q[m0, 2] = (r02[m0] - r20[m0]) / s
        q[m0, 3] = (r10[m0] - r01[m0]) / s

    m1 = choice == 1
    if np.any(m1):
        s = 2.0 * np.sqrt(np.maximum(k1[m1], 1e-30))
        q[m1, 0] = (r21[m1] - r12[m1]) / s
        q[m1, 1] = 0.25 * s
        q[m1, 2] = (r01[m1] + r10[m1]) / s
        q[m1, 3] = (r02[m1] + r20[m1]) / s

    m2 = choice == 2
    if np.any(m2):
        s = 2.0 * np.sqrt(np.maximum(k2[m2], 1e-30))
        q[m2, 0] = (r02[m2] - r20[m2]) / s
        q[m2, 1] = (r01[m2] + r10[m2]) / s
        q[m2, 2] = 0.25 * s
        q[m2, 3] = (r12[m2] + r21[m2]) / s

    m3 = choice == 3
    if np.any(m3):
        s = 2.0 * np.sqrt(np.maximum(k3[m3], 1e-30))
        q[m3, 0] = (r10[m3] - r01[m3]) / s
        q[m3, 1] = (r02[m3] + r20[m3]) / s
        q[m3, 2] = (r12[m3] + r21[m3]) / s
        q[m3, 3] = 0.25 * s

    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-30)
    neg = q[:, 0] < 0.0
    if np.any(neg):
        q[neg] *= -1.0
    return q


def _rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """Convert single 3x3 rotation matrix to canonical (qw, qx, qy, qz) Hamilton quaternion."""
    R_arr = np.asarray(R, dtype=np.float64)
    if R_arr.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) matrix, got {R_arr.shape}")
    return _rotmats_to_colmap_qvecs(R_arr[None])[0]


def read_colmap_bin(sparse_dir: Path | str) -> tuple[dict[int, dict], dict[int, dict], dict[int, dict]]:
    """Parse COLMAP binary files (cameras.bin, images.bin, points3D.bin)."""
    sparse_dir = Path(sparse_dir)

    cam_buf = (sparse_dir / "cameras.bin").read_bytes()
    n_cams = _UNPACK_U64(cam_buf, 0)[0]
    cameras: dict[int, dict] = {}
    off = 8
    for _ in range(n_cams):
        cam_id, model_id, width, height = _UNPACK_CAM_HDR(cam_buf, off)
        off += 24
        if model_id not in CAMERA_MODEL_IDS:
            raise ValueError(f"Unsupported COLMAP camera model_id={model_id}")
        model_name, n_params = CAMERA_MODEL_IDS[model_id]
        params = np.frombuffer(cam_buf, dtype="<f8", count=n_params, offset=off).astype(np.float64, copy=True)
        off += 8 * n_params
        cameras[int(cam_id)] = {
            "model": model_name,
            "width": int(width),
            "height": int(height),
            "params": params,
        }

    img_buf = (sparse_dir / "images.bin").read_bytes()
    n_imgs = _UNPACK_U64(img_buf, 0)[0]
    images: dict[int, dict] = {}
    off = 8
    find_nul = img_buf.index
    for _ in range(n_imgs):
        img_id, qw, qx, qy, qz, tx, ty, tz, cam_id = _UNPACK_IMG_POSE(img_buf, off)
        off += 64
        nul_pos = find_nul(0, off)
        name = img_buf[off:nul_pos].decode("utf-8")
        off = nul_pos + 1

        n_p2d = _UNPACK_U64(img_buf, off)[0]
        off += 8
        p2d = np.frombuffer(img_buf, dtype=_P2D_DTYPE, count=n_p2d, offset=off).copy()
        off += 24 * n_p2d

        uv_arr = np.column_stack((p2d["x"], p2d["y"])).astype(np.float64) if n_p2d > 0 else np.empty((0, 2), dtype=np.float64)
        Rk = _qvec_to_rotmat(qw, qx, qy, qz)
        tvec = np.array([tx, ty, tz], dtype=np.float64)
        Ck = -Rk.T @ tvec
        images[int(img_id)] = {
            "R": Rk,
            "C": Ck,
            "camera_id": int(cam_id),
            "name": name,
            "points2D": p2d,
            "uv_array": uv_arr,
        }

    pt_buf = (sparse_dir / "points3D.bin").read_bytes()
    n_pts = _UNPACK_U64(pt_buf, 0)[0]
    points3D: dict[int, dict] = {}
    if n_pts > 0:
        offsets = [0] * n_pts
        off = 8
        for i in range(n_pts):
            offsets[i] = off
            tlen = _UNPACK_U64(pt_buf, off + 43)[0]
            off += 51 + (tlen << 3)

        pt_mv = memoryview(pt_buf)
        hdr_bytes = b"".join(pt_mv[o : o + 51] for o in offsets)
        hdr_rec = np.frombuffer(hdr_bytes, dtype=_PT3D_HDR_DTYPE, count=n_pts)
        all_xyz = np.array(hdr_rec["xyz"], dtype=np.float64, copy=True)
        all_rgb = np.array(hdr_rec["rgb"], dtype=np.uint8, copy=True)
        pids_py = hdr_rec["pid"].tolist()
        errs_py = hdr_rec["err"].tolist()
        tlens_py = hdr_rec["tlen"].tolist()

        for i in range(n_pts):
            tlen = tlens_py[i]
            toff = offsets[i] + 51
            if tlen > 0:
                st = _TRACK_UNPACK_CACHE.get(tlen)
                if st is None:
                    st = struct.Struct(f"<{2 * tlen}I")
                    _TRACK_UNPACK_CACHE[tlen] = st
                flat = st.unpack_from(pt_buf, toff)
                track = [(int(flat[2 * m]), int(flat[2 * m + 1])) for m in range(tlen)]
            else:
                track = []
            points3D[int(pids_py[i])] = {
                "xyz": all_xyz[i],
                "color": all_rgb[i],
                "error": float(errs_py[i]),
                "track": track,
            }

    return cameras, images, points3D


def write_colmap_bin_model(
    out_dir: Path | str,
    cameras: dict[int, dict],
    images: dict[int, dict],
    points3D: dict[int, dict],
) -> None:
    """Write general COLMAP model dictionaries (any supported camera model) to binary files."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cam_ids = sorted(cameras.keys())
    cam_chunks: list[bytes] = [_PACK_U64(len(cam_ids))]
    for cid in cam_ids:
        cam = cameras[cid]
        model_name = str(cam["model"])
        if model_name not in CAMERA_MODEL_NAMES:
            raise ValueError(f"Unsupported camera model {model_name!r}")
        model_id, n_params = CAMERA_MODEL_NAMES[model_name]
        params = np.asarray(cam["params"], dtype="<f8").ravel()
        if params.size != n_params:
            raise ValueError(f"Camera {cid} model {model_name} expects {n_params} params, got {params.size}")
        cam_chunks.append(struct.pack("<IiQQ", int(cid), int(model_id), int(cam["width"]), int(cam["height"])))
        cam_chunks.append(params.tobytes())
    (out_dir / "cameras.bin").write_bytes(b"".join(cam_chunks))

    img_ids = sorted(images.keys())
    img_chunks: list[bytes | memoryview] = [_PACK_U64(len(img_ids))]
    for img_id in img_ids:
        im = images[img_id]
        Rk = np.asarray(im["R"], dtype=np.float64)
        Ck = np.asarray(im["C"], dtype=np.float64)
        qvec = _rotmat_to_qvec(Rk)
        tvec = -Rk @ Ck
        img_chunks.append(
            _PACK_IMG_POSE(
                int(img_id),
                float(qvec[0]),
                float(qvec[1]),
                float(qvec[2]),
                float(qvec[3]),
                float(tvec[0]),
                float(tvec[1]),
                float(tvec[2]),
                int(im["camera_id"]),
            )
        )
        img_chunks.append(str(im["name"]).encode("utf-8") + b"\x00")
        p2d = im["points2D"]
        if isinstance(p2d, np.ndarray) and p2d.dtype == _P2D_DTYPE:
            p2d_arr = p2d
        else:
            p2d_arr = np.empty(len(p2d), dtype=_P2D_DTYPE)
            for idx_p, (u, v, pid) in enumerate(p2d):
                p2d_arr[idx_p] = (float(u), float(v), int(pid))
        img_chunks.append(_PACK_U64(len(p2d_arr)))
        if len(p2d_arr) > 0:
            img_chunks.append(np.ascontiguousarray(p2d_arr, dtype=_P2D_DTYPE).tobytes())
    (out_dir / "images.bin").write_bytes(b"".join(img_chunks))

    pids = sorted(points3D.keys())
    pt_chunks: list[bytes] = [_PACK_U64(len(pids))]
    for pid in pids:
        pt = points3D[pid]
        xyz = np.asarray(pt["xyz"], dtype="<f8")
        rgb = np.asarray(pt["color"], dtype=np.uint8)
        track = pt["track"]
        pt_chunks.append(
            struct.pack(
                "<Q3d3BdQ",
                int(pid),
                float(xyz[0]),
                float(xyz[1]),
                float(xyz[2]),
                int(rgb[0]),
                int(rgb[1]),
                int(rgb[2]),
                float(pt["error"]),
                len(track),
            )
        )
        if track:
            tr_arr = np.asarray(track, dtype="<u4").reshape(-1, 2)
            pt_chunks.append(tr_arr.tobytes())
    (out_dir / "points3D.bin").write_bytes(b"".join(pt_chunks))


def _extract_pinhole_params(K: np.ndarray, nc: int) -> tuple[np.ndarray, bool]:
    K_arr = np.asarray(K, dtype=np.float64)
    if K_arr.ndim == 1:
        k_rows = np.repeat(K_arr[None, :4], nc, axis=0)
    elif K_arr.shape == (3, 3):
        row = np.array([K_arr[0, 0], K_arr[1, 1], K_arr[0, 2], K_arr[1, 2]], dtype=np.float64)
        k_rows = np.repeat(row[None, :], nc, axis=0)
    else:
        k_rows = K_arr[:, :4]
    shared = nc == 0 or bool(np.allclose(k_rows, k_rows[0:1], atol=1e-12, rtol=0.0))
    return k_rows, shared


def write_colmap_bin(
    out_dir: Path | str,
    R: np.ndarray,
    C: np.ndarray,
    X: np.ndarray,
    K: np.ndarray,
    image_size: tuple[int, int] | np.ndarray,
    names: Sequence[str],
    colors: np.ndarray,
    ci: np.ndarray,
    pi: np.ndarray,
    uv: np.ndarray,
    err_tr_norms_px: np.ndarray,
) -> None:
    """Write single- or per-view PINHOLE COLMAP binary sparse model directly."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    R_arr = np.asarray(R, dtype=np.float64)
    C_arr = np.asarray(C, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    colors_arr = np.asarray(colors, dtype=np.uint8)
    ci_arr = np.asarray(ci, dtype=np.int64)
    pi_arr = np.asarray(pi, dtype=np.int64)
    uv_arr = np.asarray(uv, dtype=np.float64)
    err_arr = np.asarray(err_tr_norms_px, dtype=np.float64)

    nc, npnt, nobs = len(R_arr), len(X_arr), len(ci_arr)
    w, h = int(image_size[0]), int(image_size[1])
    k_rows, shared_cam = _extract_pinhole_params(K, nc)

    if shared_cam:
        fx, fy, cx, cy = [float(v) for v in k_rows[0]]
        (out_dir / "cameras.bin").write_bytes(
            _PACK_U64(1) + _PACK_CAM_HDR(1, 1, w, h) + struct.pack("<4d", fx, fy, cx, cy)
        )
    else:
        cam_chunks = [_PACK_U64(nc)]
        for k in range(nc):
            fx, fy, cx, cy = [float(v) for v in k_rows[k]]
            cam_chunks.append(_PACK_CAM_HDR(k + 1, 1, w, h) + struct.pack("<4d", fx, fy, cx, cy))
        (out_dir / "cameras.bin").write_bytes(b"".join(cam_chunks))

    order_c = np.argsort(ci_arr, kind="stable") if nobs > 0 else np.empty(0, dtype=np.int64)
    ci_sorted = ci_arr[order_c]
    pi_sorted = pi_arr[order_c]
    uv_sorted = uv_arr[order_c]
    counts_c = np.bincount(ci_sorted, minlength=nc) if nobs > 0 else np.zeros(nc, dtype=np.int64)
    offsets_c = np.zeros(nc + 1, dtype=np.int64)
    np.cumsum(counts_c, out=offsets_c[1:])

    p2d_idx_sorted = (
        np.arange(nobs, dtype=np.uint32) - offsets_c[ci_sorted].astype(np.uint32)
        if nobs > 0
        else np.empty(0, dtype=np.uint32)
    )
    p2d_all = np.empty(nobs, dtype=_P2D_DTYPE)
    if nobs > 0:
        p2d_all["x"] = uv_sorted[:, 0]
        p2d_all["y"] = uv_sorted[:, 1]
        p2d_all["pid"] = pi_sorted + 1
    p2d_mv = memoryview(p2d_all).cast("B")

    qvecs = _rotmats_to_colmap_qvecs(R_arr)
    tvecs = -np.einsum("nij,nj->ni", R_arr, C_arr)
    img_chunks: list[bytes | memoryview] = [_PACK_U64(nc)]
    for k in range(nc):
        qw, qx, qy, qz = qvecs[k].tolist()
        tx, ty, tz = tvecs[k].tolist()
        cam_id = 1 if shared_cam else (k + 1)
        img_chunks.append(_PACK_IMG_POSE(k + 1, qw, qx, qy, qz, tx, ty, tz, cam_id))
        img_chunks.append(str(names[k]).encode("utf-8") + b"\x00")
        cnt = int(counts_c[k])
        img_chunks.append(_PACK_U64(cnt))
        b0, b1 = int(offsets_c[k]) * 24, int(offsets_c[k + 1]) * 24
        if b1 > b0:
            img_chunks.append(p2d_mv[b0:b1])
    (out_dir / "images.bin").write_bytes(b"".join(img_chunks))

    if npnt == 0:
        (out_dir / "points3D.bin").write_bytes(_PACK_U64(0))
        return

    counts_p = np.bincount(pi_arr, minlength=npnt) if nobs > 0 else np.zeros(npnt, dtype=np.int64)
    sum_err_p = np.bincount(pi_arr, weights=err_arr, minlength=npnt) if nobs > 0 else np.zeros(npnt, dtype=np.float64)
    mean_err_p = np.where(counts_p > 0, sum_err_p / np.maximum(counts_p, 1), 0.0)

    pt_hdr = np.empty(npnt, dtype=_PT3D_HDR_DTYPE)
    pt_hdr["pid"] = np.arange(1, npnt + 1, dtype=np.uint64)
    pt_hdr["xyz"] = X_arr
    pt_hdr["rgb"] = colors_arr
    pt_hdr["err"] = mean_err_p
    pt_hdr["tlen"] = counts_p.astype(np.uint64)
    hdr_mv = memoryview(pt_hdr).cast("B")

    order_p = np.argsort(pi_sorted, kind="stable") if nobs > 0 else np.empty(0, dtype=np.int64)
    tr_pairs = np.empty((nobs, 2), dtype="<u4")
    if nobs > 0:
        tr_pairs[:, 0] = (ci_sorted[order_p] + 1).astype(np.uint32)
        tr_pairs[:, 1] = p2d_idx_sorted[order_p]
    tr_mv = memoryview(tr_pairs).cast("B")

    offsets_p = np.zeros(npnt + 1, dtype=np.int64)
    np.cumsum(counts_p, out=offsets_p[1:])
    pt_chunks: list[bytes | memoryview] = [_PACK_U64(npnt)]
    for j in range(npnt):
        pt_chunks.append(hdr_mv[j * 51 : (j + 1) * 51])
        tb0, tb1 = int(offsets_p[j]) * 8, int(offsets_p[j + 1]) * 8
        if tb1 > tb0:
            pt_chunks.append(tr_mv[tb0:tb1])
    (out_dir / "points3D.bin").write_bytes(b"".join(pt_chunks))


def write_colmap_sparse_txt(
    out_dir: Path | str,
    R: np.ndarray,
    C: np.ndarray,
    X: np.ndarray,
    K: np.ndarray,
    image_size: tuple[int, int] | np.ndarray,
    names: Sequence[str],
    colors: np.ndarray,
    ci: np.ndarray,
    pi: np.ndarray,
    uv: np.ndarray,
    err_tr_norms_px: np.ndarray,
) -> dict:
    """Write COLMAP ASCII sparse model (cameras.txt, images.txt, points3D.txt)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    R_arr = np.asarray(R, dtype=np.float64)
    C_arr = np.asarray(C, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    colors_arr = np.asarray(colors, dtype=np.uint8)
    ci_arr = np.asarray(ci, dtype=np.int64)
    pi_arr = np.asarray(pi, dtype=np.int64)
    uv_arr = np.asarray(uv, dtype=np.float64)
    err_arr = np.asarray(err_tr_norms_px, dtype=np.float64)

    nc, npnt, nobs = len(R_arr), len(X_arr), len(ci_arr)
    w, h = int(image_size[0]), int(image_size[1])
    k_rows, shared_cam = _extract_pinhole_params(K, nc)

    with (out_dir / "cameras.txt").open("w", encoding="utf-8", newline="\n") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        n_cams_written = 1 if shared_cam else nc
        f.write(f"# Number of cameras: {n_cams_written}\n")
        for cid in range(n_cams_written):
            fx, fy, cx, cy = [float(v) for v in k_rows[cid]]
            f.write(f"{cid + 1} PINHOLE {w} {h} {fx:.17g} {fy:.17g} {cx:.17g} {cy:.17g}\n")

    tracks: list[list[tuple[int, int]]] = [[] for _ in range(npnt)]
    pt_err_lists: list[list[float]] = [[] for _ in range(npnt)]

    with (out_dir / "images.txt").open("w", encoding="utf-8", newline="\n") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        mean_obs = (nobs / nc) if nc > 0 else 0.0
        f.write(f"# Number of images: {nc}, mean observations per image: {mean_obs:.6f}\n")
        for k in range(nc):
            Rk = R_arr[k]
            qvec = _rotmat_to_qvec(Rk)
            tvec = -Rk @ C_arr[k]
            cam_id = 1 if shared_cam else (k + 1)
            f.write(
                f"{k + 1} {qvec[0]:.17g} {qvec[1]:.17g} {qvec[2]:.17g} {qvec[3]:.17g} "
                f"{tvec[0]:.17g} {tvec[1]:.17g} {tvec[2]:.17g} {cam_id} {names[k]}\n"
            )
            js = np.flatnonzero(ci_arr == k)
            pts_tokens = []
            for p2d_idx, obs_idx in enumerate(js):
                pt_idx = int(pi_arr[obs_idx])
                u, v = float(uv_arr[obs_idx, 0]), float(uv_arr[obs_idx, 1])
                pts_tokens.append(f"{u:.17g} {v:.17g} {pt_idx + 1}")
                tracks[pt_idx].append((k + 1, p2d_idx))
                pt_err_lists[pt_idx].append(float(err_arr[obs_idx]))
            f.write(" ".join(pts_tokens) + "\n")

    mean_track_len = float(np.mean([len(tr) for tr in tracks])) if npnt > 0 else 0.0
    with (out_dir / "points3D.txt").open("w", encoding="utf-8", newline="\n") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write(f"# Number of points: {npnt}, mean track length: {mean_track_len:.6f}\n")
        for j in range(npnt):
            x, y, z = float(X_arr[j, 0]), float(X_arr[j, 1]), float(X_arr[j, 2])
            r, g, b = int(colors_arr[j, 0]), int(colors_arr[j, 1]), int(colors_arr[j, 2])
            pt_err = float(np.mean(pt_err_lists[j])) if pt_err_lists[j] else 0.0
            tr_str = " ".join(f"{img_id} {p2d_idx}" for img_id, p2d_idx in tracks[j])
            f.write(f"{j + 1} {x:.17g} {y:.17g} {z:.17g} {r} {g} {b} {pt_err:.10f} {tr_str}\n")

    return {
        "cameras": 1 if shared_cam else nc,
        "images": nc,
        "points3D": npnt,
        "observations": nobs,
        "mean_track_length": mean_track_len,
    }


def read_colmap_sparse_txt(txt_dir: Path | str) -> tuple[dict[int, dict], dict[int, dict], dict[int, dict]]:
    """Parse COLMAP ASCII sparse files (cameras.txt, images.txt, points3D.txt)."""
    txt_dir = Path(txt_dir)
    cameras: dict[int, dict] = {}
    for ln in (txt_dir / "cameras.txt").read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        toks = s.split()
        cameras[int(toks[0])] = {
            "model": toks[1],
            "width": int(toks[2]),
            "height": int(toks[3]),
            "params": np.array([float(x) for x in toks[4:]], dtype=np.float64),
        }

    raw_lines = [
        ln.rstrip("\r\n")
        for ln in (txt_dir / "images.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    images: dict[int, dict] = {}
    for i in range(0, len(raw_lines), 2):
        toks = raw_lines[i].split()
        img_id = int(toks[0])
        qvec = [float(x) for x in toks[1:5]]
        tvec = np.array([float(x) for x in toks[5:8]], dtype=np.float64)
        cam_id = int(toks[8])
        name = toks[9]
        Rk = _qvec_to_rotmat(qvec)
        Ck = -Rk.T @ tvec
        p2_toks = raw_lines[i + 1].split() if (i + 1 < len(raw_lines)) else []
        n_p2d = len(p2_toks) // 3
        p2d = np.empty(n_p2d, dtype=_P2D_DTYPE)
        for m in range(n_p2d):
            p2d[m] = (float(p2_toks[3 * m]), float(p2_toks[3 * m + 1]), int(p2_toks[3 * m + 2]))
        uv_arr = np.column_stack((p2d["x"], p2d["y"])).astype(np.float64) if n_p2d > 0 else np.empty((0, 2), dtype=np.float64)
        images[img_id] = {
            "R": Rk,
            "C": Ck,
            "camera_id": cam_id,
            "name": name,
            "points2D": p2d,
            "uv_array": uv_arr,
        }

    points3D: dict[int, dict] = {}
    for ln in (txt_dir / "points3D.txt").read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        toks = s.split()
        pid = int(toks[0])
        xyz = np.array([float(toks[1]), float(toks[2]), float(toks[3])], dtype=np.float64)
        rgb = np.array([int(toks[4]), int(toks[5]), int(toks[6])], dtype=np.uint8)
        err = float(toks[7])
        tr_toks = toks[8:]
        track = [(int(tr_toks[m]), int(tr_toks[m + 1])) for m in range(0, len(tr_toks), 2)]
        points3D[pid] = {"xyz": xyz, "color": rgb, "error": err, "track": track}

    return cameras, images, points3D


def write_sdcabin1(d: dict, path: Path | str, unit: float = 1.0) -> None:
    """Write problem file in exact SDCABIN1 format expected by stochastic_dca_ryzen5.exe."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(b"SDCABIN1")
        f.write(
            struct.pack(
                "<5I",
                len(d["R"]),
                len(d["X"]),
                len(d["ci"]),
                len(d["ci_test"]),
                len(d["anchor_idx"]),
            )
        )
        for k in ("R", "C", "X", "K"):
            f.write(np.ascontiguousarray(d[k], dtype="<f8").tobytes())
        for k in ("ci", "pi"):
            f.write(np.ascontiguousarray(d[k], dtype="<u4").tobytes())
        f.write(np.ascontiguousarray(d["uv"], dtype="<f8").tobytes())
        for k in ("Rgt", "Cgt"):
            f.write(np.ascontiguousarray(d[k], dtype="<f8").tobytes())
        for k in ("ci_test", "pi_test"):
            f.write(np.ascontiguousarray(d[k], dtype="<u4").tobytes())
        f.write(np.ascontiguousarray(d["uv_test"], dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(d["anchor_idx"], dtype="<u4").tobytes())
        f.write(np.ascontiguousarray(d["anchor_xyz"], dtype="<f8").tobytes())
        f.write(struct.pack("<d", float(unit)))


def read_sdcabin1(path: Path | str) -> dict:
    """Read SDCABIN1 file back into Python arrays (used for exact pack/unpack verification)."""
    buf = Path(path).read_bytes()
    if buf[:8] != b"SDCABIN1":
        raise ValueError(f"Unexpected magic header: {buf[:8]!r}")
    nc, npts, nobs, ntest, nanc = struct.unpack_from("<5I", buf, 8)
    off = 28

    def _take(dtype_str: str, count: int, shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        dt = np.dtype(dtype_str)
        arr = np.frombuffer(buf, dtype=dt, count=count, offset=off).copy().reshape(shape)
        off += count * dt.itemsize
        return arr

    R = _take("<f8", nc * 9, (nc, 3, 3))
    C = _take("<f8", nc * 3, (nc, 3))
    X = _take("<f8", npts * 3, (npts, 3))
    K = _take("<f8", nc * 4, (nc, 4))
    ci = _take("<u4", nobs, (nobs,))
    pi = _take("<u4", nobs, (nobs,))
    uv = _take("<f8", nobs * 2, (nobs, 2))
    Rgt = _take("<f8", nc * 9, (nc, 3, 3))
    Cgt = _take("<f8", nc * 3, (nc, 3))
    ci_test = _take("<u4", ntest, (ntest,))
    pi_test = _take("<u4", ntest, (ntest,))
    uv_test = _take("<f8", ntest * 2, (ntest, 2))
    anchor_idx = _take("<u4", nanc, (nanc,))
    anchor_xyz = _take("<f8", nanc * 3, (nanc, 3))
    unit = struct.unpack_from("<d", buf, off)[0]
    off += 8
    if off != len(buf):
        raise ValueError(f"Byte length mismatch: parsed {off}, total {len(buf)}")
    return {
        "R": R,
        "C": C,
        "X": X,
        "K": K,
        "ci": ci,
        "pi": pi,
        "uv": uv,
        "Rgt": Rgt,
        "Cgt": Cgt,
        "ci_test": ci_test,
        "pi_test": pi_test,
        "uv_test": uv_test,
        "anchor_idx": anchor_idx,
        "anchor_xyz": anchor_xyz,
        "unit": float(unit),
    }


def read_sdca_state(path: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read SDCAOUT1 state file produced by stochastic_dca_ryzen5.exe."""
    path = Path(path)
    with path.open("rb") as f:
        magic = f.read(8)
        if magic != b"SDCAOUT1":
            raise ValueError(f"Unexpected magic header in {path}: {magic!r}")
        nc, np_pts = np.fromfile(f, dtype="<u4", count=2)
        nc, np_pts = int(nc), int(np_pts)
        data = np.fromfile(f, dtype="<f8")
    expected = nc * 12 + np_pts * 3
    if data.size != expected:
        raise ValueError(f"SDCAOUT1 size mismatch in {path}: got {data.size} doubles, expected {expected}")
    R = data[: nc * 9].reshape(nc, 3, 3)
    C = data[nc * 9 : nc * 12].reshape(nc, 3)
    X = data[nc * 12 :].reshape(np_pts, 3)
    return R, C, X


def write_sdca_state(path: Path | str, R: np.ndarray, C: np.ndarray, X: np.ndarray) -> None:
    """Write SDCAOUT1 state file (helper for testing and synthetic state roundtrips)."""
    path = Path(path)
    R_arr = np.ascontiguousarray(R, dtype="<f8")
    C_arr = np.ascontiguousarray(C, dtype="<f8")
    X_arr = np.ascontiguousarray(X, dtype="<f8")
    with path.open("wb") as f:
        f.write(b"SDCAOUT1")
        f.write(struct.pack("<2I", len(R_arr), len(X_arr)))
        f.write(R_arr.tobytes())
        f.write(C_arr.tobytes())
        f.write(X_arr.tobytes())


def similarity(a: np.ndarray, b: np.ndarray, scale: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    """Umeyama Sim(3) alignment mapping point set `a` onto `b`: b ~ s * (a @ Q.T) + t."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.shape != b_arr.shape or a_arr.ndim != 2 or a_arr.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) arrays, got {a_arr.shape} and {b_arr.shape}")
    if len(a_arr) < 3:
        raise ValueError("Sim(3) alignment requires at least 3 corresponding points")
    a_mean = a_arr.mean(0)
    b_mean = b_arr.mean(0)
    ac = a_arr - a_mean
    bc = b_arr - b_mean
    U, S, Vt = np.linalg.svd((bc.T @ ac) / len(a_arr))
    D = np.ones(3, dtype=np.float64)
    D[-1] = np.linalg.det(U @ Vt)
    Q = U @ np.diag(D) @ Vt
    var_a = float(np.mean(np.sum(ac * ac, axis=1)))
    s = float((S * D).sum() / max(var_a, 1e-30)) if scale else 1.0
    t = b_mean - s * (Q @ a_mean)
    return s, Q, t


def transform_sim3(
    R: np.ndarray,
    C: np.ndarray,
    X: np.ndarray,
    s: float,
    Q: np.ndarray,
    t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply Sim(3) transform (s, Q, t) to camera rotations R (w2c), centers C, and 3D points X."""
    R_arr = np.asarray(R, dtype=np.float64)
    C_arr = np.asarray(C, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    Q_arr = np.asarray(Q, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)
    return R_arr @ Q_arr.T, float(s) * (C_arr @ Q_arr.T) + t_arr, float(s) * (X_arr @ Q_arr.T) + t_arr


def project(
    R: np.ndarray,
    C: np.ndarray,
    X: np.ndarray,
    ci: np.ndarray,
    pi: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points X[pi] into cameras (R[ci], C[ci], K[ci]) returning (uv_px, p_cam)."""
    R_arr = np.asarray(R, dtype=np.float64)
    C_arr = np.asarray(C, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    ci_arr = np.asarray(ci, dtype=np.int64)
    pi_arr = np.asarray(pi, dtype=np.int64)
    K_arr = np.asarray(K, dtype=np.float64)
    q = np.einsum("nij,nj->ni", R_arr[ci_arr], X_arr[pi_arr] - C_arr[ci_arr])
    kk = K_arr[None, :4] if K_arr.ndim == 1 else K_arr[ci_arr, :4]
    uv = q[:, :2] / q[:, 2:3] * kk[:, :2] + kk[:, 2:4]
    return uv, q


def cauchy_cost(
    R: np.ndarray,
    C: np.ndarray,
    X: np.ndarray,
    ci: np.ndarray,
    pi: np.ndarray,
    uv: np.ndarray,
    K: np.ndarray,
    scale: float = 2.0,
) -> float:
    """Compute robust Cauchy reprojection objective sum_i 0.5 * s^2 * log(1 + ||r_i||^2 / s^2)."""
    pred, _ = project(R, C, X, ci, pi, K)
    sq = np.sum((pred - uv) ** 2, axis=1)
    return float(0.5 * scale * scale * np.log1p(sq / (scale * scale)).sum())


def eval_vs_gt(R: np.ndarray, C: np.ndarray, Rgt: np.ndarray, Cgt: np.ndarray) -> dict:
    """Evaluate camera poses (R, C) against ground-truth (Rgt, Cgt) after optimal Sim(3) alignment."""
    R_arr = np.asarray(R, dtype=np.float64)
    C_arr = np.asarray(C, dtype=np.float64)
    Rgt_arr = np.asarray(Rgt, dtype=np.float64)
    Cgt_arr = np.asarray(Cgt, dtype=np.float64)

    s, Q, t = similarity(C_arr, Cgt_arr, scale=True)
    R_al = R_arr @ Q.T
    C_al = s * (C_arr @ Q.T) + t
    c_err = np.linalg.norm(C_al - Cgt_arr, axis=1)

    rot_errs = np.empty(len(R_arr), dtype=np.float64)
    for k in range(len(R_arr)):
        tr = float(np.trace(Rgt_arr[k] @ R_al[k].T))
        rot_errs[k] = math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5))))

    return {
        "sim3_scale": float(s),
        "center_rmse_world": float(np.sqrt(np.mean(c_err ** 2))),
        "center_max_world": float(c_err.max()),
        "rot_mean_deg": float(rot_errs.mean()),
        "rot_median_deg": float(np.median(rot_errs)),
        "rot_max_deg": float(rot_errs.max()),
        "per_view_rot_deg": [float(v) for v in rot_errs],
        "per_view_center_err_world": [float(v) for v in c_err],
    }


def load_sketchfab_gt_for_names(meta_path: Path | str, names: Sequence[str]) -> tuple[np.ndarray, np.ndarray, float]:
    """Load GT w2c_colmap_R, eye (camera center), and fl_x from cameras_meta.json matching filenames."""
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    by_name: dict[str, dict] = {}
    for fr in meta["frames"]:
        if "file" in fr:
            by_name[str(fr["file"])] = fr
            by_name[Path(str(fr["file"])).name] = fr
        if "file_path" in fr:
            by_name[str(fr["file_path"])] = fr
            by_name[Path(str(fr["file_path"])).name] = fr

    Rgt_list: list[np.ndarray] = []
    Cgt_list: list[np.ndarray] = []
    fx_gt = float(meta.get("fl_x", meta["frames"][0]["fl_x"]))
    for nm in names:
        key = nm if nm in by_name else Path(nm).name
        if key not in by_name:
            raise KeyError(f"Frame {nm!r} not found in {meta_path}")
        fr = by_name[key]
        Rgt_list.append(np.asarray(fr["w2c_colmap_R"], dtype=np.float64))
        Cgt_list.append(np.asarray(fr["eye"], dtype=np.float64))
    return np.asarray(Rgt_list, dtype=np.float64), np.asarray(Cgt_list, dtype=np.float64), fx_gt


def write_ply_xyzrgb(
    path: Path | str,
    xyz: np.ndarray,
    rgb: np.ndarray,
    normals: np.ndarray | None = None,
) -> None:
    """Write binary little-endian PLY point cloud with XYZ, optional normals, and uint8 RGB."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz_arr = np.asarray(xyz, dtype="<f4")
    rgb_arr = np.clip(np.asarray(rgb), 0, 255).astype(np.uint8)
    n = len(xyz_arr)
    if xyz_arr.shape != (n, 3) or rgb_arr.shape != (n, 3):
        raise ValueError(f"Expected (N, 3) xyz and rgb, got {xyz_arr.shape} and {rgb_arr.shape}")

    lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        "property float x",
        "property float y",
        "property float z",
    ]
    fields: list[tuple[str, str]] = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if normals is not None:
        nrm_arr = np.asarray(normals, dtype="<f4")
        if nrm_arr.shape != (n, 3):
            raise ValueError(f"Expected (N, 3) normals, got {nrm_arr.shape}")
        lines.extend(["property float nx", "property float ny", "property float nz"])
        fields.extend([("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")])
    lines.extend(["property uchar red", "property uchar green", "property uchar blue", "end_header"])
    fields.extend([("red", "u1"), ("green", "u1"), ("blue", "u1")])

    rec = np.empty(n, dtype=np.dtype(fields, align=False))
    rec["x"], rec["y"], rec["z"] = xyz_arr[:, 0], xyz_arr[:, 1], xyz_arr[:, 2]
    if normals is not None:
        rec["nx"], rec["ny"], rec["nz"] = nrm_arr[:, 0], nrm_arr[:, 1], nrm_arr[:, 2]
    rec["red"], rec["green"], rec["blue"] = rgb_arr[:, 0], rgb_arr[:, 1], rgb_arr[:, 2]

    with path.open("wb") as f:
        f.write(("\n".join(lines) + "\n").encode("ascii"))
        f.write(rec.tobytes())


def backfill_true_rgb_from_images(
    X: np.ndarray,
    R: np.ndarray,
    C: np.ndarray,
    K: np.ndarray,
    names: Sequence[str],
    src_img_dir: Path | str,
    alpha_threshold: int = 16,
    fallback_colors: np.ndarray | None = None,
) -> np.ndarray:
    """Project 3D points X into RGBA PNGs and take median RGB across foreground (alpha > threshold) hits."""
    src_dir = Path(src_img_dir)
    X_arr = np.asarray(X, dtype=np.float64)
    R_arr = np.asarray(R, dtype=np.float64)
    C_arr = np.asarray(C, dtype=np.float64)
    K_arr = np.asarray(K, dtype=np.float64)
    n_pts = len(X_arr)
    n_views = len(names)

    if n_pts == 0:
        return np.empty((0, 3), dtype=np.uint8)

    samples = np.empty((n_pts, n_views, 3), dtype=np.uint8)
    valid_mask = np.zeros((n_pts, n_views), dtype=bool)

    for vi, nm in enumerate(names):
        img_path = src_dir / nm
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Failed to read image {img_path}")
        if img.ndim == 2:
            rgba = cv2.cvtColor(img, cv2.COLOR_GRAY2RGBA)
        elif img.shape[2] == 3:
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            rgba = np.dstack((rgb_img, np.full(img.shape[:2], 255, dtype=np.uint8)))
        else:
            rgba = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)

        H, W = rgba.shape[:2]
        fx, fy, cx, cy = (K_arr[:4] if K_arr.ndim == 1 else K_arr[vi, :4]).tolist()

        p_cam = (R_arr[vi] @ (X_arr - C_arr[vi]).T).T
        z = p_cam[:, 2]
        pos_z = z > 1e-4
        if not np.any(pos_z):
            continue

        z_safe = np.where(pos_z, z, 1.0)
        ui = np.round(p_cam[:, 0] / z_safe * fx + cx).astype(np.int64)
        vi_px = np.round(p_cam[:, 1] / z_safe * fy + cy).astype(np.int64)
        in_bounds = pos_z & (ui >= 0) & (ui < W) & (vi_px >= 0) & (vi_px < H)
        idxs = np.flatnonzero(in_bounds)
        if idxs.size == 0:
            continue

        sampled = rgba[vi_px[idxs], ui[idxs]]
        fg = sampled[:, 3] > alpha_threshold
        if np.any(fg):
            fg_idxs = idxs[fg]
            samples[fg_idxs, vi] = sampled[fg, :3]
            valid_mask[fg_idxs, vi] = True

    if fallback_colors is not None:
        out_rgb = np.clip(np.asarray(fallback_colors), 0, 255).astype(np.uint8).copy()
    else:
        out_rgb = np.full((n_pts, 3), 128, dtype=np.uint8)

    hit_counts = valid_mask.sum(axis=1)
    has_hits = np.flatnonzero(hit_counts > 0)
    for j in has_hits:
        med = np.median(samples[j, valid_mask[j]], axis=0)
        out_rgb[j] = np.clip(np.round(med), 0, 255).astype(np.uint8)

    return out_rgb


def _run_self_test() -> None:
    """CPU-only verification of all I/O, Sim(3), SDCABIN1/SDCAOUT1, PLY, and RGB backfill helpers."""
    rng = np.random.default_rng(12345)

    def _rand_rot() -> np.ndarray:
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        return _qvec_to_rotmat(q)

    # 1. Quaternion <-> rotation matrix roundtrip
    R_batch = np.stack([_rand_rot() for _ in range(12)], axis=0)
    q_batch = _rotmats_to_colmap_qvecs(R_batch)
    for k in range(len(R_batch)):
        q1 = _rotmat_to_qvec(R_batch[k])
        assert np.allclose(q1, q_batch[k], atol=1e-13)
        R_rec = _qvec_to_rotmat(q1)
        assert np.allclose(R_rec, R_batch[k], atol=1e-12)
        assert np.allclose(_qvec_to_rotmat(q1[0], q1[1], q1[2], q1[3]), R_batch[k], atol=1e-12)

    # 2. Sim(3) recovery < 1e-12 & eval_vs_gt
    nc, npts = 8, 40
    C_true = rng.normal(size=(nc, 3)) * 5.0
    R_true = np.stack([_rand_rot() for _ in range(nc)], axis=0)
    X_true = rng.normal(size=(npts, 3)) * 2.0 + np.array([1.0, -2.0, 0.5])
    K = np.tile(np.array([1850.0, 1850.0, 768.0, 768.0]), (nc, 1))

    s_gt = 2.75
    Q_gt = _rand_rot()
    t_gt = np.array([11.0, -4.5, 3.2])
    R_warped, C_warped, X_warped = transform_sim3(R_true, C_true, X_true, s_gt, Q_gt, t_gt)

    s_rec, Q_rec, t_rec = similarity(C_warped, C_true, scale=True)
    R_rec, C_rec, X_rec = transform_sim3(R_warped, C_warped, X_warped, s_rec, Q_rec, t_rec)
    sim3_err = max(
        float(np.max(np.abs(R_rec - R_true))),
        float(np.max(np.abs(C_rec - C_true))),
        float(np.max(np.abs(X_rec - X_true))),
    )
    assert sim3_err < 1e-12, f"Sim(3) recovery error too large: {sim3_err}"

    ev = eval_vs_gt(R_warped, C_warped, R_true, C_true)
    assert ev["rot_max_deg"] < 1e-10 and ev["center_max_world"] < 1e-11

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # 3. COLMAP PINHOLE binary + TXT roundtrip
        C_cam = np.array([[0.0, 0.0, -5.0], [3.0, 0.0, -4.0], [-3.0, 1.0, -4.0]], dtype=np.float64)
        R_cam = np.stack([np.eye(3), _rand_rot(), _rand_rot()], axis=0)
        # Ensure all X lie in front of all cameras
        X_pts = np.array([[0.1, -0.2, 0.3], [-0.3, 0.4, 0.1], [0.2, 0.1, -0.2], [0.0, 0.0, 0.5]], dtype=np.float64)
        # Place points far along camera z for positive depth
        C_cam = np.array([[0.0, 0.0, -10.0], [0.5, 0.0, -10.0], [-0.5, 0.2, -10.0]], dtype=np.float64)
        R_cam = np.tile(np.eye(3), (3, 1, 1))
        K_3 = np.tile(np.array([1500.0, 1500.0, 768.0, 768.0]), (3, 1))
        ci = np.repeat(np.arange(3, dtype=np.int64), 4)
        pi = np.tile(np.arange(4, dtype=np.int64), 3)
        uv, q_proj = project(R_cam, C_cam, X_pts, ci, pi, K_3)
        assert np.all(q_proj[:, 2] > 0.0)
        names = [f"view_{k:03d}.png" for k in range(3)]
        colors = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90], [100, 110, 120]], dtype=np.uint8)
        errs = np.full(len(ci), 0.25, dtype=np.float64)

        bin_dir = tmp_dir / "colmap_bin"
        txt_dir = tmp_dir / "colmap_txt"
        write_colmap_bin(bin_dir, R_cam, C_cam, X_pts, K_3, (1536, 1536), names, colors, ci, pi, uv, errs)
        write_colmap_sparse_txt(txt_dir, R_cam, C_cam, X_pts, K_3, (1536, 1536), names, colors, ci, pi, uv, errs)

        cams_b, imgs_b, pts_b = read_colmap_bin(bin_dir)
        cams_t, imgs_t, pts_t = read_colmap_sparse_txt(txt_dir)
        assert cams_b[1]["model"] == "PINHOLE" and cams_t[1]["model"] == "PINHOLE"
        assert np.allclose(cams_b[1]["params"], K_3[0], atol=1e-12)
        assert np.allclose(cams_t[1]["params"], K_3[0], atol=1e-12)
        for img_id in range(1, 4):
            assert imgs_b[img_id]["name"] == imgs_t[img_id]["name"] == names[img_id - 1]
            assert np.allclose(imgs_b[img_id]["C"], C_cam[img_id - 1], atol=1e-12)
            assert np.allclose(imgs_t[img_id]["C"], C_cam[img_id - 1], atol=1e-12)
            assert np.allclose(imgs_b[img_id]["uv_array"], imgs_t[img_id]["uv_array"], atol=1e-11)
        for pid in range(1, 5):
            assert np.allclose(pts_b[pid]["xyz"], X_pts[pid - 1], atol=1e-12)
            assert np.allclose(pts_t[pid]["xyz"], X_pts[pid - 1], atol=1e-12)
            assert np.array_equal(pts_b[pid]["color"], colors[pid - 1])
            assert pts_b[pid]["track"] == pts_t[pid]["track"]

        # 4. General camera models (SIMPLE_PINHOLE, PINHOLE, OPENCV) binary roundtrip
        gen_cams = {
            1: {"model": "SIMPLE_PINHOLE", "width": 1000, "height": 800, "params": np.array([900.0, 500.0, 400.0])},
            2: {"model": "OPENCV", "width": 1536, "height": 1536, "params": np.array([1800.0, 1805.0, 768.0, 768.0, 0.01, -0.02, 1e-4, -2e-4])},
        }
        gen_imgs = {
            1: {"R": R_true[0], "C": C_true[0], "camera_id": 1, "name": "a.png", "points2D": [(12.5, 34.5, 1)]},
            2: {"R": R_true[1], "C": C_true[1], "camera_id": 2, "name": "b.png", "points2D": [(56.5, 78.5, 1)]},
        }
        gen_pts = {1: {"xyz": X_true[0], "color": np.array([255, 128, 0], dtype=np.uint8), "error": 0.42, "track": [(1, 0), (2, 0)]}}
        gen_dir = tmp_dir / "colmap_gen"
        write_colmap_bin_model(gen_dir, gen_cams, gen_imgs, gen_pts)
        gc_out, gi_out, gp_out = read_colmap_bin(gen_dir)
        assert gc_out[1]["model"] == "SIMPLE_PINHOLE" and np.allclose(gc_out[1]["params"], gen_cams[1]["params"])
        assert gc_out[2]["model"] == "OPENCV" and np.allclose(gc_out[2]["params"], gen_cams[2]["params"])
        assert np.allclose(gi_out[2]["R"], gen_imgs[2]["R"], atol=1e-12)
        assert gp_out[1]["track"] == [(1, 0), (2, 0)]

        # 5. SDCABIN1 & SDCAOUT1 exact byte size + pack/unpack roundtrip
        n_c, n_p, n_tr, n_te, n_an = 4, 10, 18, 3, 2
        prob = {
            "R": np.stack([_rand_rot() for _ in range(n_c)], axis=0),
            "C": rng.normal(size=(n_c, 3)),
            "X": rng.normal(size=(n_p, 3)),
            "K": np.tile(np.array([1854.0, 1854.0, 768.0, 768.0]), (n_c, 1)),
            "ci": rng.integers(0, n_c, size=n_tr, dtype=np.uint32),
            "pi": rng.integers(0, n_p, size=n_tr, dtype=np.uint32),
            "uv": rng.uniform(0, 1536, size=(n_tr, 2)),
            "Rgt": np.stack([_rand_rot() for _ in range(n_c)], axis=0),
            "Cgt": rng.normal(size=(n_c, 3)),
            "ci_test": rng.integers(0, n_c, size=n_te, dtype=np.uint32),
            "pi_test": rng.integers(0, n_p, size=n_te, dtype=np.uint32),
            "uv_test": rng.uniform(0, 1536, size=(n_te, 2)),
            "anchor_idx": np.array([0, 2], dtype=np.uint32),
            "anchor_xyz": rng.normal(size=(n_an, 3)),
        }
        sdca_in_path = tmp_dir / "prob.bin"
        write_sdcabin1(prob, sdca_in_path, unit=1.25)
        expected_bytes = 36 + 224 * n_c + 24 * n_p + 24 * n_tr + 24 * n_te + 28 * n_an
        assert sdca_in_path.stat().st_size == expected_bytes
        prob_rec = read_sdcabin1(sdca_in_path)
        for k, val in prob.items():
            assert np.allclose(prob_rec[k], val, atol=0.0)
        assert prob_rec["unit"] == 1.25

        sdca_out_path = tmp_dir / "state.bin"
        write_sdca_state(sdca_out_path, prob["R"], prob["C"], prob["X"])
        Ro, Co, Xo = read_sdca_state(sdca_out_path)
        assert np.array_equal(Ro, prob["R"]) and np.array_equal(Co, prob["C"]) and np.array_equal(Xo, prob["X"])

        # 6. load_sketchfab_gt_for_names (both file_path and file matching)
        meta_file = tmp_dir / "cameras_meta.json"
        meta_file.write_text(
            json.dumps(
                {
                    "fl_x": 1854.116,
                    "frames": [
                        {"file_path": "images/view_000.png", "w2c_colmap_R": R_cam[0].tolist(), "eye": C_cam[0].tolist(), "fl_x": 1854.116},
                        {"file": "view_001.png", "w2c_colmap_R": R_cam[1].tolist(), "eye": C_cam[1].tolist(), "fl_x": 1854.116},
                    ],
                }
            ),
            encoding="utf-8",
        )
        Rgt_l, Cgt_l, fx_l = load_sketchfab_gt_for_names(meta_file, ["view_000.png", "view_001.png"])
        assert np.allclose(Rgt_l[0], R_cam[0]) and np.allclose(Cgt_l[1], C_cam[1]) and abs(fx_l - 1854.116) < 1e-9

        # 7. PLY binary little-endian write & verify
        ply_path = tmp_dir / "test.ply"
        nrm = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (4, 1))
        write_ply_xyzrgb(ply_path, X_pts, colors, normals=nrm)
        raw_ply = ply_path.read_bytes()
        hdr_end = raw_ply.index(b"end_header\n") + len(b"end_header\n")
        assert len(raw_ply) - hdr_end == 4 * (6 * 4 + 3)

        # 8. backfill_true_rgb_from_images (median across alpha > 16 hits)
        img_dir = tmp_dir / "imgs"
        img_dir.mkdir()
        K_bf = np.tile(np.array([100.0, 100.0, 32.0, 32.0]), (3, 1))
        C_bf = np.tile(np.array([[0.0, 0.0, -10.0]]), (3, 1))
        R_bf = np.tile(np.eye(3), (3, 1, 1))
        X_bf = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        # Pixel coords: pt0 -> (32, 32), pt1 -> (42, 32)
        bgra_colors = [
            (30, 20, 10, 255),   # RGB = (10, 20, 30)
            (90, 80, 70, 255),   # RGB = (70, 80, 90)
            (150, 140, 130, 255),# RGB = (130, 140, 150)
        ]
        bf_names = ["v0.png", "v1.png", "v2.png"]
        for vi, nm in enumerate(bf_names):
            canvas = np.zeros((64, 64, 4), dtype=np.uint8)
            canvas[32, 32] = bgra_colors[vi]
            # For pt1: v0 has alpha=10 (ignored!), v1=(20,40,60,255), v2=(40,80,120,255) -> median=(30,60,90)
            canvas[32, 42] = (200, 200, 200, 10) if vi == 0 else ((60, 40, 20, 255) if vi == 1 else (120, 80, 40, 255))
            cv2.imwrite(str(img_dir / nm), canvas)
        rgb_bf = backfill_true_rgb_from_images(X_bf, R_bf, C_bf, K_bf, bf_names, img_dir)
        assert np.array_equal(rgb_bf[0], np.array([70, 80, 90], dtype=np.uint8)), f"got {rgb_bf[0]}"
        assert np.array_equal(rgb_bf[1], np.array([30, 60, 90], dtype=np.uint8)), f"got {rgb_bf[1]}"

    print("[SELF-TEST] mod_s2_colmap_dca_io.py: ALL CHECKS PASSED (Sim3 err = %.3e)" % sim3_err)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 COLMAP + DCA-BA I/O & Geometry Module")
    parser.add_argument("--self-test", action="store_true", help="Run CPU-only unit verification")
    args = parser.parse_args()
    if args.self_test:
        _run_self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
