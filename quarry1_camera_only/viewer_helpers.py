"""Offline WebGL 2.0 helpers extracted from the Quarry1 online viewer."""
from __future__ import annotations

import base64
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

C0 = 0.28209479177387814

S_DISP = np.diag([1.0, -1.0, -1.0]).astype(np.float64)

def _fmt_num(val: float | None, decimals: int = 2, suffix: str = "", default: float = 0.0) -> str:
    v = default if (val is None or not math.isfinite(val)) else val
    return f"{v:.{decimals}f}{suffix}"

def load_3dgs_ply(path: Path) -> tuple[np.ndarray, list[str]]:
    """Read binary little-endian 3DGS PLY respecting exact header property order."""
    if not path.exists():
        raise FileNotFoundError(f"Missing 3DGS PLY: {path}")
    with path.open("rb") as f:
        props: list[str] = []
        n_verts = 0
        fmt = ""
        while True:
            raw_ln = f.readline()
            if not raw_ln:
                raise ValueError(f"Unexpected EOF in PLY header: {path}")
            ln = raw_ln.decode("ascii", errors="replace").strip()
            if ln.startswith("format "):
                fmt = ln.split()[1]
            elif ln.startswith("element vertex "):
                n_verts = int(ln.split()[2])
            elif ln.startswith("property "):
                parts = ln.split()
                if len(parts) >= 3 and parts[1] in ("float", "float32"):
                    props.append(parts[2])
            elif ln == "end_header":
                break
        if fmt != "binary_little_endian":
            raise ValueError(f"Unsupported PLY format '{fmt}' in {path}")
        dtype = np.dtype([(p, "<f4") for p in props])
        arr = np.fromfile(f, dtype=dtype, count=n_verts)
    return arr, props

def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert (N, 4) wxyz quaternions to (N, 3, 3) rotation matrices."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    norm = np.maximum(np.sqrt(w * w + x * x + y * y + z * z), 1e-12)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    R = np.empty((len(q), 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - w * z)
    R[:, 0, 2] = 2.0 * (x * z + w * y)
    R[:, 1, 0] = 2.0 * (x * y + w * z)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - w * x)
    R[:, 2, 0] = 2.0 * (x * z - w * y)
    R[:, 2, 1] = 2.0 * (y * z + w * x)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R

def verify_display_transform() -> np.ndarray:
    """Verify S_DISP = diag(1, -1, -1) is a proper SO(3) rotation (det == +1, S^T == S, S^2 == I)."""
    det_s = float(np.linalg.det(S_DISP))
    if abs(det_s - 1.0) > 1e-12:
        raise RuntimeError(f"Expected det(S_DISP) == +1, got {det_s}")
    if not np.allclose(S_DISP.T, S_DISP) or not np.allclose(S_DISP @ S_DISP, np.eye(3)):
        raise RuntimeError("S_DISP failed involutory orthogonal check")
    return S_DISP

def pack_online_splats_zup(
    ply_path: Path,
    poses: list[dict[str, Any]],
    min_opacity: float = 0.01,
    max_splats_cap: int = 450_000,
    display_rotation: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Load Online Streaming 3DGS PLY, transform from `camera_init` -> right-handed Z-up `(x, -y, -z)` via `S_DISP`,
    filter finite splats with `opacity > min_opacity`, and pack FP16 covariances with:
      `cov_scale = min(1048576.0, 32000.0 / max_abs_cov)`.
    Includes 5 camera presets: Overview, Side-Flat (~0.08*radius grazing elevation), Start, Mid, End.
    """
    S = verify_display_transform() if display_rotation is None else np.asarray(display_rotation, dtype=np.float64)
    if S.shape != (3, 3) or not np.allclose(S @ S.T, np.eye(3)) or not np.isclose(np.linalg.det(S), 1.0):
        raise ValueError("Display rotation must be a right-handed orthonormal matrix")
    arr, props = load_3dgs_ply(ply_path)
    total_ply_splats = int(len(arr))

    xyz_cam = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
    log_scale = np.column_stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]]).astype(np.float64)
    rot_q = np.column_stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]]).astype(np.float64)
    f_dc = np.column_stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]]).astype(np.float32)
    op_logit = np.clip(arr["opacity"].astype(np.float64), -30.0, 30.0)
    opacity_all = (1.0 / (1.0 + np.exp(-op_logit))).astype(np.float32)

    finite_mask = (
        np.all(np.isfinite(xyz_cam), axis=1)
        & np.all(np.isfinite(log_scale), axis=1)
        & np.all(np.isfinite(rot_q), axis=1)
        & np.all(np.isfinite(f_dc), axis=1)
        & np.isfinite(opacity_all)
        & (np.linalg.norm(rot_q, axis=1) > 1e-8)
    )
    keep = finite_mask & (opacity_all > float(min_opacity))

    arr = arr[keep]
    xyz_cam = xyz_cam[keep]
    scale = np.exp(np.clip(log_scale[keep], -14.0, 6.0))
    rot_q = rot_q[keep]
    f_dc = f_dc[keep]
    opacity = opacity_all[keep]
    active_splats = int(len(arr))

    if active_splats == 0:
        raise RuntimeError(f"No finite visible splats (opac > {min_opacity}) in {ply_path}")

    if active_splats > max_splats_cap:
        area_proxy = (
            scale[:, 0] * scale[:, 1] + scale[:, 1] * scale[:, 2] + scale[:, 2] * scale[:, 0]
        ).astype(np.float64)
        importance = opacity.astype(np.float64) * np.power(np.maximum(area_proxy, 1e-12), 0.35)
        top_idx = np.argpartition(-importance, max_splats_cap - 1)[:max_splats_cap]
        top_idx.sort()
        arr = arr[top_idx]
        xyz_cam = xyz_cam[top_idx]
        scale = scale[top_idx]
        rot_q = rot_q[top_idx]
        f_dc = f_dc[top_idx]
        opacity = opacity[top_idx]

    n_packed = int(len(arr))

    xyz_disp = xyz_cam @ S.T
    R_cam = quat_wxyz_to_rotmat(rot_q)
    RS_cam = R_cam * scale[:, None, :]
    cov_cam = np.einsum("nij,nkj->nik", RS_cam, RS_cam)
    cov_disp = np.einsum("ij,njk,lk->nil", S, cov_cam, S).astype(np.float32)

    hi_op = opacity > 0.25
    pts_core = xyz_disp[hi_op] if np.any(hi_op) else xyz_disp
    world_center_disp = np.median(pts_core, axis=0).astype(np.float64)
    xyz_rel = (xyz_disp - world_center_disp[None, :]).astype(np.float32)

    c6 = np.column_stack(
        [
            cov_disp[:, 0, 0],
            cov_disp[:, 0, 1],
            cov_disp[:, 0, 2],
            cov_disp[:, 1, 1],
            cov_disp[:, 1, 2],
            cov_disp[:, 2, 2],
        ]
    ).astype(np.float32)
    max_abs_cov = float(np.max(np.abs(c6))) if len(c6) else 1.0
    cov_scale = float(min(1048576.0, 32000.0 / max(max_abs_cov, 1e-12)))
    c6_fp16 = np.clip(c6 * cov_scale, -65000.0, 65000.0).astype("<f2")

    rgb_dc = np.clip(0.5 + C0 * f_dc, 0.0, 1.0)
    rgba_u8 = np.empty((n_packed, 4), dtype=np.uint8)
    rgba_u8[:, :3] = np.round(rgb_dc * 255.0).astype(np.uint8)
    rgba_u8[:, 3] = np.clip(np.round(opacity * 255.0), 0, 255).astype(np.uint8)

    n_rest_props = sum(1 for p in props if p.startswith("f_rest_"))
    sh_deg = 0
    sh1_scale = 0.0
    sh2_scale = 0.0
    b64_sh1 = ""
    b64_sh2 = ""
    if n_rest_props >= 9:
        n_coeffs = n_rest_props // 3
        sh1_cols = [arr[f"f_rest_{ch * n_coeffs + k}"] for k in range(3) for ch in range(3)]
        sh1 = np.nan_to_num(np.column_stack(sh1_cols).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        sh1_scale = float(np.percentile(np.abs(sh1), 99.95)) if len(sh1) else 0.0
        if sh1_scale > 1e-6:
            sh1_i8 = np.clip(np.round(sh1 / sh1_scale * 127.0), -127, 127).astype(np.int8)
            b64_sh1 = base64.b64encode(sh1_i8.tobytes()).decode("ascii")
            sh_deg = 1
            if n_coeffs >= 8:
                sh2_cols = [arr[f"f_rest_{ch * n_coeffs + k}"] for k in range(3, 8) for ch in range(3)]
                sh2 = np.nan_to_num(np.column_stack(sh2_cols).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                sh2_scale = float(np.percentile(np.abs(sh2), 99.95)) if len(sh2) else 0.0
                if sh2_scale > 1e-6:
                    sh2_i8 = np.clip(np.round(sh2 / sh2_scale * 127.0), -127, 127).astype(np.int8)
                    b64_sh2 = base64.b64encode(sh2_i8.tobytes()).decode("ascii")
                    sh_deg = 2

    traj_rel_list: list[list[float]] = []
    traj_meta: list[dict[str, Any]] = []
    for p in poses:
        c_disp = (S @ p["C_cam_init"]) - world_center_disp
        fwd_disp = (S @ p["fwd_cam_init"]) if p["fwd_cam_init"] is not None else None
        traj_rel_list.append([float(c_disp[0]), float(c_disp[1]), float(c_disp[2])])
        traj_meta.append(
            {
                "name": p["name"],
                "pos": [round(float(c_disp[0]), 4), round(float(c_disp[1]), 4), round(float(c_disp[2]), 4)],
                "fwd": [round(float(fwd_disp[0]), 5), round(float(fwd_disp[1]), 5), round(float(fwd_disp[2]), 5)]
                if fwd_disp is not None
                else None,
                "isHoldout": bool(p["is_holdout"]),
            }
        )
    traj_rel = np.array(traj_rel_list, dtype=np.float32) if traj_rel_list else np.zeros((0, 3), dtype=np.float32)

    core_rel = xyz_rel[hi_op] if np.any(hi_op) else xyz_rel
    radius = float(np.percentile(np.linalg.norm(core_rel, axis=1), 95.0)) if len(core_rel) else 40.0
    radius = max(radius, 8.0)

    def _orbit_from_eye_target(eye: np.ndarray, target: np.ndarray, fov_y: float = 48.0) -> dict[str, Any]:
        diff = eye - target
        dist = max(float(np.linalg.norm(diff)), 1.0)
        yaw = float(math.atan2(diff[1], diff[0]))
        horiz = math.hypot(diff[0], diff[1])
        pitch = float(max(-1.48, min(1.48, math.atan2(diff[2], max(horiz, 1e-6)))))
        return {
            "target": [round(float(target[0]), 3), round(float(target[1]), 3), round(float(target[2]), 3)],
            "yaw": round(yaw, 4),
            "pitch": round(pitch, 4),
            "dist": round(dist, 3),
            "fovY": round(fov_y, 1),
        }

    overview_preset = {
        "target": [0.0, 0.0, 0.0],
        "yaw": -0.88,
        "pitch": 0.56,
        "dist": round(radius * 1.95, 3),
        "fovY": 46.0,
    }

    # Horizontal grazing view looking across terrain center at ~0.08 * radius elevation to inspect flatness
    side_flat_yaw = -0.62
    side_flat_horiz = radius * 1.45
    side_flat_eye = np.array(
        [
            side_flat_horiz * math.cos(side_flat_yaw),
            side_flat_horiz * math.sin(side_flat_yaw),
            radius * 0.08,
        ],
        dtype=np.float64,
    )
    side_flat_preset = _orbit_from_eye_target(side_flat_eye, np.array([0.0, 0.0, 0.0], dtype=np.float64), fov_y=44.0)

    def _preset_for_cam_idx(idx: int, fallback_yaw: float) -> dict[str, Any]:
        if len(traj_meta) == 0:
            return {
                "target": [0.0, 0.0, 0.0],
                "yaw": fallback_yaw,
                "pitch": 0.42,
                "dist": round(radius * 1.35, 3),
                "fovY": 50.0,
            }
        idx = max(0, min(len(traj_meta) - 1, idx))
        cam_p = np.array(traj_meta[idx]["pos"], dtype=np.float64)
        fwd = traj_meta[idx]["fwd"]
        look_dist = max(12.0, min(45.0, radius * 0.55))
        if fwd is not None:
            fvec = np.array(fwd, dtype=np.float64)
            target = cam_p + fvec * look_dist
        else:
            to_c = -cam_p
            nrm = float(np.linalg.norm(to_c))
            target = cam_p + (to_c / max(nrm, 1e-6)) * look_dist
        back_dir = cam_p - target
        back_nrm = max(float(np.linalg.norm(back_dir)), 1e-6)
        eye = cam_p + (back_dir / back_nrm) * max(4.0, radius * 0.14) + np.array([0.0, 0.0, max(2.5, radius * 0.08)])
        return _orbit_from_eye_target(eye, target, fov_y=52.0)

    n_cams = len(traj_meta)
    presets = {
        "overview": overview_preset,
        "sideFlat": side_flat_preset,
        "start": _preset_for_cam_idx(0, -1.25),
        "mid": _preset_for_cam_idx(n_cams // 2 if n_cams else 0, -0.55),
        "end": _preset_for_cam_idx(n_cams - 1 if n_cams else 0, 0.35),
    }

    mean_scale_m = scale.mean(axis=1)
    sigma_n_m = scale.min(axis=1)
    median_scale_cm = float(np.median(mean_scale_m) * 100.0)
    p90_scale_cm = float(np.percentile(mean_scale_m, 90.0) * 100.0)
    sigma_n_med_cm = float(np.median(sigma_n_m) * 100.0)
    sigma_n_p90_cm = float(np.percentile(sigma_n_m, 90.0) * 100.0)

    return {
        "meta": {
            "plyName": ply_path.name,
            "totalPlySplats": total_ply_splats,
            "activeSplats": active_splats,
            "packedSplats": n_packed,
            "minOpacity": min_opacity,
            "covScale": round(cov_scale, 4),
            "maxAbsCov": round(max_abs_cov, 6),
            "shDegree": sh_deg,
            "sh1Scale": round(sh1_scale, 6),
            "sh2Scale": round(sh2_scale, 6),
            "shRotColMajor": S.T.ravel(order="F").tolist(),
            "worldCenterDisp": [round(float(v), 4) for v in world_center_disp],
            "sceneRadius": round(radius, 3),
            "medianScaleCm": round(median_scale_cm, 2),
            "p90ScaleCm": round(p90_scale_cm, 2),
            "sigmaNMedCm": round(sigma_n_med_cm, 3),
            "sigmaNP90Cm": round(sigma_n_p90_cm, 3),
            "numCameras": n_cams,
            "detS": 1.0,
        },
        "presets": presets,
        "trajMeta": traj_meta,
        "b64Pos": base64.b64encode(xyz_rel.astype("<f4").tobytes()).decode("ascii"),
        "b64Cov": base64.b64encode(c6_fp16.tobytes()).decode("ascii"),
        "b64Rgba": base64.b64encode(rgba_u8.tobytes()).decode("ascii"),
        "b64Sh1": b64_sh1,
        "b64Sh2": b64_sh2,
        "b64Traj": base64.b64encode(traj_rel.astype("<f4").tobytes()).decode("ascii"),
    }

VIEWER_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<meta name="color-scheme" content="dark" />
<title>Quarry1 Online Streaming (__DURATION_TXT__) — Real-Time 3DGS WebGL 2.0 Viewer</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: #0c1018;
    color: #e6edf3;
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }
  #glcanvas {
    position: fixed;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
    touch-action: none;
  }
  #glcanvas:active { cursor: grabbing; }

  #hud {
    position: fixed;
    top: 12px;
    left: 12px;
    width: 280px;
    background: rgba(13, 18, 28, 0.88);
    border: 1px solid rgba(115, 148, 198, 0.32);
    border-radius: 10px;
    padding: 11px 12px;
    backdrop-filter: blur(10px);
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.52);
    font-size: 11.5px;
    line-height: 1.38;
    user-select: none;
    z-index: 20;
  }
  .hud-title {
    font-size: 12.6px;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 2px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .hud-sub {
    font-size: 10px;
    color: #8b9bb4;
    margin-bottom: 8px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .hud-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: nowrap;
    gap: 6px;
    margin-bottom: 5px;
  }
  .hud-label { color: #8b9bb4; white-space: nowrap; flex-shrink: 0; }
  .hud-val {
    color: #e6edf3;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .hud-val.accent { color: #38bdf8; }
  .hud-val.good { color: #34d399; }
  .hud-val.gold { color: #fbbf24; }

  .sec-lbl {
    font-size: 9.5px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #7f91ac;
    margin: 7px 0 4px 0;
    white-space: nowrap;
  }
  .btn-group {
    display: flex;
    flex-wrap: nowrap;
    gap: 4px;
    margin-bottom: 5px;
  }
  .btn {
    flex: 1 1 0;
    min-width: 0;
    padding: 5px 4px;
    border-radius: 6px;
    border: 1px solid rgba(120, 150, 195, 0.30);
    background: rgba(28, 37, 54, 0.88);
    color: #cbd5e1;
    font-size: 10.6px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
    text-align: center;
    transition: background 0.14s, border-color 0.14s, color 0.14s;
  }
  .btn:hover { background: rgba(46, 62, 88, 0.96); border-color: rgba(148, 184, 232, 0.55); }
  .btn.active { background: #2563eb; border-color: #60a5fa; color: #ffffff; }
  .btn.traj-on { background: rgba(16, 185, 129, 0.24); border-color: #34d399; color: #d1fae5; }

  .slider-row {
    display: flex;
    align-items: center;
    flex-wrap: nowrap;
    gap: 7px;
    margin: 6px 0;
  }
  .slider-row input[type=range] {
    flex: 1 1 auto;
    min-width: 0;
    accent-color: #38bdf8;
    cursor: pointer;
  }
  .hint {
    margin-top: 7px;
    font-size: 9.8px;
    color: #7f91ac;
    line-height: 1.38;
  }
</style>
</head>
<body>
<canvas id="glcanvas"></canvas>

<div id="hud">
  <div class="hud-title">Quarry1 Online (__DURATION_TXT__) — Streaming 3DGS</div>
  <div class="hud-sub">O(1) Active-Window Real-Time Sim &bull; Z-up Metric</div>

  <div class="hud-row"><span class="hud-label">FPS</span><span class="hud-val good" id="fpsVal">--</span></div>
  <div class="hud-row"><span class="hud-label">Splats</span><span class="hud-val accent" id="splatVal">__SPLAT_COUNT_TXT__</span></div>
  <div class="hud-row"><span class="hud-label">Streaming Speed</span><span class="hud-val good" id="rtVal">__RT_SPEED_TXT__</span></div>
  <div class="hud-row"><span class="hud-label">__HOLDOUT_LABEL__ PSNR</span><span class="hud-val gold" id="psnrVal">__HOLDOUT_PSNR_TXT__</span></div>
  <div class="hud-row"><span class="hud-label">LiDAR NN Err</span><span class="hud-val" id="lidarVal">__LIDAR_ERR_TXT__</span></div>

  <div class="sec-lbl">Camera Presets (1-5)</div>
  <div class="btn-group">
    <button type="button" class="btn active" id="preOverview" data-preset="overview">1 Overview</button>
    <button type="button" class="btn" id="preSideFlat" data-preset="sideFlat">2 Side-Flat</button>
  </div>
  <div class="btn-group">
    <button type="button" class="btn" id="preStart" data-preset="start">3 Start</button>
    <button type="button" class="btn" id="preMid" data-preset="mid">4 Mid</button>
    <button type="button" class="btn" id="preEnd" data-preset="end">5 End</button>
  </div>

  <div class="sec-lbl">Overlay &amp; Shading</div>
  <div class="btn-group">
    <button type="button" class="btn traj-on" id="btnTraj">UAV Trajectory</button>
    <button type="button" class="btn active" id="btnSh">SH On</button>
  </div>

  <div class="slider-row">
    <span class="hud-label">Splat Scale</span>
    <input id="scaleSlider" type="range" min="0.25" max="1.40" step="0.05" value="1.00" />
    <span class="hud-val" id="scaleVal">1.00x</span>
  </div>

  <div class="btn-group">
    <button type="button" class="btn active" id="bgDark">Dark BG</button>
    <button type="button" class="btn" id="bgSky">Sky BG</button>
  </div>

  <div class="hint">L-drag: Orbit &bull; R/Shift-drag: Pan &bull; Wheel: Zoom &bull; 1-5: Presets &bull; T: Traj</div>
</div>

<script>
(function() {
  "use strict";

  const META = __META_JSON__;
  const PRESETS = __PRESETS_JSON__;
  const TRAJ_META = __TRAJ_META_JSON__;
  const B64_POS = "__B64_POS__";
  const B64_COV = "__B64_COV__";
  const B64_RGBA = "__B64_RGBA__";
  const B64_SH1 = "__B64_SH1__";
  const B64_SH2 = "__B64_SH2__";
  const B64_TRAJ = "__B64_TRAJ__";

  const canvas = document.getElementById("glcanvas");
  const gl = canvas.getContext("webgl2", {
    antialias: false,
    alpha: false,
    premultipliedAlpha: true,
    powerPreference: "high-performance"
  });
  if (!gl) {
    document.body.innerHTML = "<div style='padding:24px;color:#f88'>WebGL 2.0 is required to view this 3DGS scene.</div>";
    return;
  }

  // IEEE-754 FP16 lookup table (pure bitmask/shift decode)
  const FP16_LUT = new Float32Array(65536);
  for (let i = 0; i < 65536; i++) {
    const s = (i & 0x8000) ? -1 : 1;
    const e = (i >> 10) & 0x1f;
    const m = i & 0x3ff;
    if (e === 0) FP16_LUT[i] = s * (m / 1024) * Math.pow(2, -14);
    else if (e === 31) FP16_LUT[i] = m ? NaN : s * Infinity;
    else FP16_LUT[i] = s * (1 + m / 1024) * Math.pow(2, e - 15);
  }

  function b64ToUint8(b64) {
    if (!b64) return new Uint8Array(0);
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  const SPLAT_VS = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec2 aCorner;
layout(location = 1) in uint aSplatId;

uniform sampler2D uTexPos;
uniform sampler2D uTexCovA;
uniform sampler2D uTexCovB;
uniform sampler2D uTexColor;
uniform sampler2D uTexSh;

uniform mat4 uView;
uniform mat4 uProj;
uniform vec3 uEye;
uniform vec2 uViewport;
uniform vec2 uFocal;
uniform mat3 uShRot;
uniform float uSplatScale;
uniform int uUseSh;
uniform int uShDegree;
uniform int uShShift;
uniform float uSh1Scale;
uniform float uSh2Scale;
uniform float uDpr;

out vec4 vColor;
out vec2 vUvStd;

const float C1 = 0.4886025119029199;
const float C2_0 = 1.0925484305920792;
const float C2_1 = -1.0925484305920792;
const float C2_2 = 0.31539156525252005;
const float C2_3 = -1.0925484305920792;
const float C2_4 = 0.5462742152960396;

vec4 fetchSh4(int id, int k) {
  int idx = (id << uShShift) + k;
  ivec2 stc = ivec2(idx & 2047, idx >> 11);
  return (texelFetch(uTexSh, stc, 0) * 255.0 - 128.0) / 127.0;
}

void main() {
  int id = int(aSplatId);
  ivec2 tc = ivec2(id & 2047, id >> 11);

  vec4 posCov00 = texelFetch(uTexPos, tc, 0);
  vec3 pos = posCov00.xyz;
  vec4 pCamGl = uView * vec4(pos, 1.0);
  float z = -pCamGl.z;
  if (z <= 0.20) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  vec4 baseCol = texelFetch(uTexColor, tc, 0);
  if (baseCol.a < (1.0 / 255.0)) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  vec4 clipCenter = uProj * pCamGl;
  vec2 ndcCenter = clipCenter.xy / clipCenter.w;

  vec2 uvStd = 3.0 * aCorner;
  vUvStd = uvStd;

  vec3 rgb = baseCol.rgb;
  if (uUseSh == 1 && uShDegree >= 1) {
    vec3 dir = uShRot * normalize(pos - uEye);
    vec4 b0 = fetchSh4(id, 0);
    vec4 b1 = fetchSh4(id, 1);
    vec4 b2 = fetchSh4(id, 2);
    vec3 k0 = vec3(b0.x, b0.y, b0.z) * uSh1Scale;
    vec3 k1 = vec3(b0.w, b1.x, b1.y) * uSh1Scale;
    vec3 k2 = vec3(b1.z, b1.w, b2.x) * uSh1Scale;
    rgb += C1 * (-dir.y * k0 + dir.z * k1 - dir.x * k2);

    if (uShDegree >= 2) {
      vec4 b3 = fetchSh4(id, 3);
      vec4 b4 = fetchSh4(id, 4);
      vec4 b5 = fetchSh4(id, 5);
      vec3 c0 = vec3(b2.y, b2.z, b2.w) * uSh2Scale;
      vec3 c1 = vec3(b3.x, b3.y, b3.z) * uSh2Scale;
      vec3 c2 = vec3(b3.w, b4.x, b4.y) * uSh2Scale;
      vec3 c3 = vec3(b4.z, b4.w, b5.x) * uSh2Scale;
      vec3 c4 = vec3(b5.y, b5.z, b5.w) * uSh2Scale;
      float xx = dir.x * dir.x;
      float yy = dir.y * dir.y;
      float zz = dir.z * dir.z;
      rgb += C2_0 * (dir.x * dir.y) * c0
           + C2_1 * (dir.y * dir.z) * c1
           + C2_2 * (2.0 * zz - xx - yy) * c2
           + C2_3 * (dir.x * dir.z) * c3
           + C2_4 * (xx - yy) * c4;
    }
    rgb = max(rgb, vec3(0.0));
  }
  vColor = vec4(rgb, baseCol.a);

  vec4 covA = texelFetch(uTexCovA, tc, 0);
  vec4 covB = texelFetch(uTexCovB, tc, 0);
  float s2 = uSplatScale * uSplatScale;
  mat3 cov3d = mat3(
    posCov00.w, covA.x, covA.y,
    covA.x,     covA.z, covA.w,
    covA.y,     covA.w, covB.x
  ) * s2;

  float invZ = 1.0 / z;
  float invZ2 = invZ * invZ;
  float limX = 1.3 * (0.5 * uViewport.x / uFocal.x);
  float limY = 1.3 * (0.5 * uViewport.y / uFocal.y);
  float tx = clamp(pCamGl.x * invZ, -limX, limX) * z;
  float ty = clamp(pCamGl.y * invZ, -limY, limY) * z;

  mat3 J = mat3(
    uFocal.x * invZ, 0.0, 0.0,
    0.0, uFocal.y * invZ, 0.0,
    uFocal.x * tx * invZ2, uFocal.y * ty * invZ2, 0.0
  );
  mat3 W = mat3(uView);
  mat3 T = J * W;
  mat3 cov2d = T * cov3d * transpose(T);

  float a = cov2d[0][0] + 0.3;
  float b = cov2d[0][1];
  float c = cov2d[1][1] + 0.3;
  float det = a * c - b * b;
  if (det <= 1e-6) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  float mid = 0.5 * (a + c);
  float halfDiff = 0.5 * (a - c);
  float disc = sqrt(max(0.0, halfDiff * halfDiff + b * b));
  float lambda1 = mid + disc;
  float lambda2 = max(0.1, mid - disc);

  vec2 v1;
  if (abs(b) < 1e-7 && abs(a - c) < 1e-7) {
    v1 = vec2(1.0, 0.0);
  } else if (a >= c) {
    v1 = normalize(vec2(lambda1 - c, b));
  } else {
    v1 = normalize(vec2(b, lambda1 - a));
  }
  vec2 v2 = vec2(-v1.y, v1.x);

  float maxSigma = 1024.0 * uDpr / 3.0;
  float sig1 = min(sqrt(lambda1), maxSigma);
  float sig2 = min(sqrt(lambda2), maxSigma);

  vec2 pxOffset = v1 * (uvStd.x * sig1) + v2 * (uvStd.y * sig2);
  vec2 ndcOff = pxOffset * (2.0 / uViewport);

  vec2 maxExtentNdc = (abs(v1) * (3.0 * sig1) + abs(v2) * (3.0 * sig2)) * (2.0 / uViewport);
  if (ndcCenter.x + maxExtentNdc.x < -1.08 || ndcCenter.x - maxExtentNdc.x > 1.08 ||
      ndcCenter.y + maxExtentNdc.y < -1.08 || ndcCenter.y - maxExtentNdc.y > 1.08) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  gl_Position = vec4(ndcCenter + ndcOff, 0.0, 1.0);
}
`;

  const SPLAT_FS = `#version 300 es
precision highp float;
precision highp int;

in vec4 vColor;
in vec2 vUvStd;
out vec4 outColor;

void main() {
  float A = -0.5 * dot(vUvStd, vUvStd);
  if (A < -4.5) discard;
  float alpha = min(0.99, vColor.a * exp(A));
  if (alpha < (1.0 / 255.0)) discard;
  outColor = vec4(vColor.rgb * alpha, alpha);
}
`;

  const TRAJ_VS = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec3 aPos;
uniform mat4 uMVP;
uniform float uPointSize;

void main() {
  gl_Position = uMVP * vec4(aPos, 1.0);
  gl_PointSize = uPointSize;
}
`;

  const TRAJ_FS = `#version 300 es
precision highp float;
precision highp int;

uniform vec4 uColor;
uniform int uCircle;
out vec4 outColor;

void main() {
  if (uCircle == 1) {
    vec2 c = gl_PointCoord - vec2(0.5);
    if (dot(c, c) > 0.25) discard;
  }
  outColor = vec4(uColor.rgb * uColor.a, uColor.a);
}
`;

  function compileShader(type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      throw new Error("Shader compile error: " + gl.getShaderInfoLog(sh));
    }
    return sh;
  }

  function createProgram(vsSrc, fsSrc) {
    const p = gl.createProgram();
    gl.attachShader(p, compileShader(gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(p, compileShader(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      throw new Error("Program link error: " + gl.getProgramInfoLog(p));
    }
    return p;
  }

  const splatProg = createProgram(SPLAT_VS, SPLAT_FS);
  const trajProg = createProgram(TRAJ_VS, TRAJ_FS);

  const uSplat = {
    uTexPos: gl.getUniformLocation(splatProg, "uTexPos"),
    uTexCovA: gl.getUniformLocation(splatProg, "uTexCovA"),
    uTexCovB: gl.getUniformLocation(splatProg, "uTexCovB"),
    uTexColor: gl.getUniformLocation(splatProg, "uTexColor"),
    uTexSh: gl.getUniformLocation(splatProg, "uTexSh"),
    uView: gl.getUniformLocation(splatProg, "uView"),
    uProj: gl.getUniformLocation(splatProg, "uProj"),
    uEye: gl.getUniformLocation(splatProg, "uEye"),
    uViewport: gl.getUniformLocation(splatProg, "uViewport"),
    uFocal: gl.getUniformLocation(splatProg, "uFocal"),
    uShRot: gl.getUniformLocation(splatProg, "uShRot"),
    uSplatScale: gl.getUniformLocation(splatProg, "uSplatScale"),
    uUseSh: gl.getUniformLocation(splatProg, "uUseSh"),
    uShDegree: gl.getUniformLocation(splatProg, "uShDegree"),
    uShShift: gl.getUniformLocation(splatProg, "uShShift"),
    uSh1Scale: gl.getUniformLocation(splatProg, "uSh1Scale"),
    uSh2Scale: gl.getUniformLocation(splatProg, "uSh2Scale"),
    uDpr: gl.getUniformLocation(splatProg, "uDpr")
  };

  const uTraj = {
    uMVP: gl.getUniformLocation(trajProg, "uMVP"),
    uPointSize: gl.getUniformLocation(trajProg, "uPointSize"),
    uColor: gl.getUniformLocation(trajProg, "uColor"),
    uCircle: gl.getUniformLocation(trajProg, "uCircle")
  };

  const TEX_W = 2048;
  function makeTex2D(internalFmt, w, h, fmt, type, data) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, w, h, 0, fmt, type, data);
    return tex;
  }

  const posBytes = b64ToUint8(B64_POS);
  const posF32 = new Float32Array(posBytes.buffer, posBytes.byteOffset, posBytes.byteLength / 4);
  const nSplats = (posF32.length / 3) | 0;

  const covBytes = b64ToUint8(B64_COV);
  const covU16 = new Uint16Array(covBytes.buffer, covBytes.byteOffset, covBytes.byteLength / 2);
  const invCovScale = 1.0 / (META.covScale || 1.0);

  const rgbaU8 = b64ToUint8(B64_RGBA);
  const sh1U8 = b64ToUint8(B64_SH1);
  const sh2U8 = b64ToUint8(B64_SH2);

  const hasSh1 = sh1U8.length >= nSplats * 9;
  const hasSh2 = hasSh1 && sh2U8.length >= nSplats * 15;
  const shDegree = hasSh2 ? 2 : (hasSh1 ? 1 : 0);
  const shShift = shDegree === 2 ? 3 : (shDegree === 1 ? 2 : 0);
  const texelsPerSplat = 1 << shShift;

  const texH = Math.max(1, Math.ceil(nSplats / TEX_W));
  const texelTotal = TEX_W * texH;
  const shTexH = shDegree > 0 ? Math.max(1, Math.ceil((nSplats * texelsPerSplat) / TEX_W)) : 1;

  const tPos = new Float32Array(texelTotal * 4);
  const tCovA = new Float32Array(texelTotal * 4);
  const tCovB = new Float32Array(texelTotal * 4);
  const tCol = new Uint8Array(texelTotal * 4);
  const tSh = new Uint8Array((shDegree > 0 ? TEX_W * shTexH : 4) * 4);
  tSh.fill(128);

  for (let i = 0; i < nSplats; i++) {
    const i3 = i * 3;
    const i4 = i * 4;
    const i6 = i * 6;
    tPos[i4] = posF32[i3];
    tPos[i4 + 1] = posF32[i3 + 1];
    tPos[i4 + 2] = posF32[i3 + 2];
    tPos[i4 + 3] = FP16_LUT[covU16[i6]] * invCovScale;

    tCovA[i4] = FP16_LUT[covU16[i6 + 1]] * invCovScale;
    tCovA[i4 + 1] = FP16_LUT[covU16[i6 + 2]] * invCovScale;
    tCovA[i4 + 2] = FP16_LUT[covU16[i6 + 3]] * invCovScale;
    tCovA[i4 + 3] = FP16_LUT[covU16[i6 + 4]] * invCovScale;
    tCovB[i4] = FP16_LUT[covU16[i6 + 5]] * invCovScale;

    tCol[i4] = rgbaU8[i4];
    tCol[i4 + 1] = rgbaU8[i4 + 1];
    tCol[i4 + 2] = rgbaU8[i4 + 2];
    tCol[i4 + 3] = rgbaU8[i4 + 3];
  }

  if (shDegree >= 1) {
    const sh1I8 = new Int8Array(sh1U8.buffer, sh1U8.byteOffset, sh1U8.byteLength);
    const sh2I8 = hasSh2 ? new Int8Array(sh2U8.buffer, sh2U8.byteOffset, sh2U8.byteLength) : null;
    const byteStride = texelsPerSplat * 4;
    for (let i = 0; i < nSplats; i++) {
      const base = i * byteStride;
      const s1 = i * 9;
      for (let k = 0; k < 9; k++) tSh[base + k] = (sh1I8[s1 + k] + 128) & 0xff;
      if (sh2I8) {
        const s2 = i * 15;
        for (let k = 0; k < 15; k++) tSh[base + 9 + k] = (sh2I8[s2 + k] + 128) & 0xff;
      }
    }
  }

  const cornerBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, cornerBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);

  const splatVao = gl.createVertexArray();
  gl.bindVertexArray(splatVao);
  gl.bindBuffer(gl.ARRAY_BUFFER, cornerBuf);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

  const idBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, idBuf);
  gl.bufferData(gl.ARRAY_BUFFER, Math.max(4, nSplats * 4), gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 0, 0);
  gl.vertexAttribDivisor(1, 1);

  const texPos = makeTex2D(gl.RGBA32F, TEX_W, texH, gl.RGBA, gl.FLOAT, tPos);
  const texCovA = makeTex2D(gl.RGBA32F, TEX_W, texH, gl.RGBA, gl.FLOAT, tCovA);
  const texCovB = makeTex2D(gl.RGBA32F, TEX_W, texH, gl.RGBA, gl.FLOAT, tCovB);
  const texCol = makeTex2D(gl.RGBA8, TEX_W, texH, gl.RGBA, gl.UNSIGNED_BYTE, tCol);
  const texSh = makeTex2D(gl.RGBA8, shDegree > 0 ? TEX_W : 4, shTexH, gl.RGBA, gl.UNSIGNED_BYTE, tSh);
  const shRot = new Float32Array(META.shRotColMajor || [1, 0, 0, 0, -1, 0, 0, 0, -1]);

  const trajBytes = b64ToUint8(B64_TRAJ);
  const nCams = (trajBytes.byteLength / 12) | 0;
  const trajVao = gl.createVertexArray();
  gl.bindVertexArray(trajVao);
  const trajBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, trajBuf);
  gl.bufferData(gl.ARRAY_BUFFER, trajBytes.byteLength > 0 ? trajBytes : new Float32Array(3), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);

  const depthBuf = new ArrayBuffer(Math.max(4, nSplats * 4));
  const sortDepthF32 = new Float32Array(depthBuf);
  const sortDepthU32 = new Uint32Array(depthBuf);
  const sortKeysA = new Uint32Array(nSplats);
  const sortKeysB = new Uint32Array(nSplats);
  const sortIdxA = new Uint32Array(nSplats);
  const sortIdxB = new Uint32Array(nSplats);
  const radixCounts = new Int32Array(65536);

  let activeCount = 0;
  let dirtySort = true;

  function sortBackToFront(viewMat) {
    if (nSplats <= 0) {
      activeCount = 0;
      dirtySort = false;
      return;
    }
    const vx = -viewMat[2];
    const vy = -viewMat[6];
    const vz = -viewMat[10];
    const vw = -viewMat[14];

    let m = 0;
    for (let i = 0; i < nSplats; i++) {
      const i3 = i * 3;
      const d = vx * posF32[i3] + vy * posF32[i3 + 1] + vz * posF32[i3 + 2] + vw;
      if (d > 0.20) {
        sortDepthF32[m] = d;
        sortIdxA[m] = i;
        m++;
      }
    }
    activeCount = m;
    dirtySort = false;
    if (m === 0) return;

    for (let i = 0; i < m; i++) sortKeysA[i] = (~sortDepthU32[i]) >>> 0;

    radixCounts.fill(0);
    for (let i = 0; i < m; i++) radixCounts[sortKeysA[i] & 0xffff]++;
    let sum = 0;
    for (let b = 0; b < 65536; b++) {
      const c = radixCounts[b];
      radixCounts[b] = sum;
      sum += c;
    }
    for (let i = 0; i < m; i++) {
      const k = sortKeysA[i];
      const dst = radixCounts[k & 0xffff]++;
      sortKeysB[dst] = k;
      sortIdxB[dst] = sortIdxA[i];
    }

    radixCounts.fill(0);
    for (let i = 0; i < m; i++) radixCounts[(sortKeysB[i] >>> 16) & 0xffff]++;
    sum = 0;
    for (let b = 0; b < 65536; b++) {
      const c = radixCounts[b];
      radixCounts[b] = sum;
      sum += c;
    }
    for (let i = 0; i < m; i++) {
      const k = sortKeysB[i];
      const dst = radixCounts[(k >>> 16) & 0xffff]++;
      sortIdxA[dst] = sortIdxB[i];
    }

    gl.bindBuffer(gl.ARRAY_BUFFER, idBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, sortIdxA.subarray(0, m));
  }

  function mat4Perspective(fovYRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovYRad * 0.5);
    const nf = 1.0 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0
    ]);
  }

  function mat4LookAt(eye, target, up) {
    let fx = target[0] - eye[0];
    let fy = target[1] - eye[1];
    let fz = target[2] - eye[2];
    const fl = Math.hypot(fx, fy, fz) || 1;
    fx /= fl; fy /= fl; fz /= fl;

    let sx = fy * up[2] - fz * up[1];
    let sy = fz * up[0] - fx * up[2];
    let sz = fx * up[1] - fy * up[0];
    const sl = Math.hypot(sx, sy, sz);
    if (sl < 1e-5) { sx = 1; sy = 0; sz = 0; }
    else { sx /= sl; sy /= sl; sz /= sl; }

    const ux = sy * fz - sz * fy;
    const uy = sz * fx - sx * fz;
    const uz = sx * fy - sy * fx;

    return new Float32Array([
      sx, ux, -fx, 0,
      sy, uy, -fy, 0,
      sz, uz, -fz, 0,
      -(sx * eye[0] + sy * eye[1] + sz * eye[2]),
      -(ux * eye[0] + uy * eye[1] + uz * eye[2]),
      (fx * eye[0] + fy * eye[1] + fz * eye[2]),
      1
    ]);
  }

  function mat4Mul(a, b) {
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        out[c * 4 + r] =
          a[0 * 4 + r] * b[c * 4 + 0] +
          a[1 * 4 + r] * b[c * 4 + 1] +
          a[2 * 4 + r] * b[c * 4 + 2] +
          a[3 * 4 + r] * b[c * 4 + 3];
      }
    }
    return out;
  }

  const cam = {
    target: PRESETS.overview.target.slice(),
    yaw: PRESETS.overview.yaw,
    pitch: PRESETS.overview.pitch,
    dist: PRESETS.overview.dist,
    fovY: PRESETS.overview.fovY
  };
  let camAnim = null;
  let showTraj = true;
  let useSh = shDegree > 0;
  let splatScale = 1.0;
  let bgMode = "dark";
  let dpr = Math.min(window.devicePixelRatio || 1, 2);

  const PRESET_BTNS = [
    ["preOverview", "overview"],
    ["preSideFlat", "sideFlat"],
    ["preStart", "start"],
    ["preMid", "mid"],
    ["preEnd", "end"]
  ];

  const PRESET_ALIASES = {
    "overview": "overview",
    "sideflat": "sideFlat",
    "side-flat": "sideFlat",
    "side_flat": "sideFlat",
    "start": "start",
    "mid": "mid",
    "end": "end"
  };

  function setPreset(name, instant) {
    const rawKey = String(name || "").trim();
    const alias = PRESETS[rawKey] ? rawKey : (PRESET_ALIASES[rawKey.toLowerCase()] || rawKey);
    const p = PRESETS[alias];
    if (!p) return false;
    if (instant) {
      camAnim = null;
      cam.target = p.target.slice();
      cam.yaw = p.yaw;
      cam.pitch = p.pitch;
      cam.dist = p.dist;
      cam.fovY = p.fovY;
    } else {
      let dYaw = p.yaw - cam.yaw;
      while (dYaw > Math.PI) dYaw -= Math.PI * 2;
      while (dYaw < -Math.PI) dYaw += Math.PI * 2;
      camAnim = {
        t0: performance.now(),
        dur: 360,
        fromTarget: cam.target.slice(),
        toTarget: p.target.slice(),
        fromYaw: cam.yaw,
        toYaw: cam.yaw + dYaw,
        fromPitch: cam.pitch,
        toPitch: p.pitch,
        fromDist: cam.dist,
        toDist: p.dist,
        fromFov: cam.fovY,
        toFov: p.fovY
      };
    }
    for (const [id, key] of PRESET_BTNS) {
      const el = document.getElementById(id);
      if (el) {
        if (key === alias) el.classList.add("active");
        else el.classList.remove("active");
      }
    }
    dirtySort = true;
    return true;
  }

  for (const [id, key] of PRESET_BTNS) {
    const el = document.getElementById(id);
    if (el) el.onclick = () => setPreset(key, false);
  }

  const btnTraj = document.getElementById("btnTraj");
  btnTraj.onclick = () => {
    showTraj = !showTraj;
    btnTraj.classList.toggle("traj-on", showTraj);
  };

  const btnSh = document.getElementById("btnSh");
  if (shDegree === 0) {
    btnSh.textContent = "SH0";
    btnSh.classList.remove("active");
  }
  btnSh.onclick = () => {
    if (shDegree === 0) return;
    useSh = !useSh;
    btnSh.classList.toggle("active", useSh);
    btnSh.textContent = useSh ? "SH On" : "SH Off";
  };

  const scaleSlider = document.getElementById("scaleSlider");
  const scaleVal = document.getElementById("scaleVal");
  scaleSlider.oninput = () => {
    splatScale = parseFloat(scaleSlider.value);
    scaleVal.textContent = splatScale.toFixed(2) + "x";
  };

  const bgDark = document.getElementById("bgDark");
  const bgSky = document.getElementById("bgSky");
  bgDark.onclick = () => { bgMode = "dark"; bgDark.classList.add("active"); bgSky.classList.remove("active"); };
  bgSky.onclick = () => { bgMode = "sky"; bgSky.classList.add("active"); bgDark.classList.remove("active"); };

  let dragging = false;
  let panMode = false;
  let lastX = 0, lastY = 0;

  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener("mousedown", e => {
    camAnim = null;
    dragging = true;
    panMode = (e.button === 2) || e.shiftKey;
    lastX = e.clientX;
    lastY = e.clientY;
  });
  window.addEventListener("mouseup", () => { dragging = false; });
  window.addEventListener("mousemove", e => {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    if (!panMode) {
      cam.yaw -= dx * 0.006;
      cam.pitch = Math.max(-1.50, Math.min(1.50, cam.pitch + dy * 0.006));
    } else {
      const scale = cam.dist * 0.0014;
      const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
      const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
      const rx = -sy, ry = cy, rz = 0;
      const ux = -cy * sp, uy = -sy * sp, uz = cp;
      cam.target[0] += (-dx * rx + dy * ux) * scale;
      cam.target[1] += (-dx * ry + dy * uy) * scale;
      cam.target[2] += (-dx * rz + dy * uz) * scale;
    }
    dirtySort = true;
  });
  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    camAnim = null;
    const factor = Math.exp(e.deltaY * 0.0012);
    const maxDist = Math.max(250.0, (META.sceneRadius || 50.0) * 10.0);
    cam.dist = Math.max(1.0, Math.min(maxDist, cam.dist * factor));
    dirtySort = true;
  }, { passive: false });

  window.addEventListener("keydown", e => {
    if (e.key === "1" || e.key === "r" || e.key === "R") setPreset("overview", false);
    else if (e.key === "2") setPreset("sideFlat", false);
    else if (e.key === "3") setPreset("start", false);
    else if (e.key === "4") setPreset("mid", false);
    else if (e.key === "5") setPreset("end", false);
    else if (e.key === "t" || e.key === "T") btnTraj.click();
  });

  // Expose globals for Playwright QA automation
  window.META = META;
  window.PRESETS = PRESETS;
  window.TRAJ_META = TRAJ_META;
  window.setPreset = setPreset;
  window.getCameraState = () => ({
    target: cam.target.slice(),
    yaw: cam.yaw,
    pitch: cam.pitch,
    dist: cam.dist,
    fovY: cam.fovY,
    activeCount: activeCount,
    nSplats: nSplats,
    nCams: nCams
  });

  function resizeCanvas() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(window.innerWidth * dpr));
    const h = Math.max(1, Math.floor(window.innerHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      gl.viewport(0, 0, w, h);
    }
  }
  window.addEventListener("resize", resizeCanvas);
  resizeCanvas();

  const fpsEl = document.getElementById("fpsVal");
  let frames = 0;
  let fpsT0 = performance.now();

  function render(now) {
    resizeCanvas();

    if (camAnim) {
      const t = Math.min(1.0, (now - camAnim.t0) / camAnim.dur);
      const s = t * t * (3.0 - 2.0 * t);
      for (let i = 0; i < 3; i++) {
        cam.target[i] = camAnim.fromTarget[i] + (camAnim.toTarget[i] - camAnim.fromTarget[i]) * s;
      }
      cam.yaw = camAnim.fromYaw + (camAnim.toYaw - camAnim.fromYaw) * s;
      cam.pitch = camAnim.fromPitch + (camAnim.toPitch - camAnim.fromPitch) * s;
      cam.dist = camAnim.fromDist + (camAnim.toDist - camAnim.fromDist) * s;
      cam.fovY = camAnim.fromFov + (camAnim.toFov - camAnim.fromFov) * s;
      dirtySort = true;
      if (t >= 1.0) camAnim = null;
    }

    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const eye = new Float32Array([
      cam.target[0] + cam.dist * cp * cy,
      cam.target[1] + cam.dist * cp * sy,
      cam.target[2] + cam.dist * sp
    ]);

    const aspect = canvas.width / Math.max(1, canvas.height);
    const fovRad = cam.fovY * Math.PI / 180.0;
    const near = Math.max(0.2, cam.dist * 0.002);
    const far = Math.max(2000.0, cam.dist * 14.0);
    const view = mat4LookAt(eye, cam.target, [0, 0, 1]);
    const proj = mat4Perspective(fovRad, aspect, near, far);
    const fy = 0.5 * canvas.height / Math.tan(0.5 * fovRad);
    const fx = fy;

    if (dirtySort) {
      sortBackToFront(view);
    }

    if (bgMode === "sky") gl.clearColor(0.55, 0.72, 0.89, 1.0);
    else gl.clearColor(0.047, 0.063, 0.094, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    if (activeCount > 0) {
      gl.useProgram(splatProg);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, texPos);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, texCovA);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, texCovB);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, texCol);
      gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, texSh);

      gl.uniform1i(uSplat.uTexPos, 0);
      gl.uniform1i(uSplat.uTexCovA, 1);
      gl.uniform1i(uSplat.uTexCovB, 2);
      gl.uniform1i(uSplat.uTexColor, 3);
      gl.uniform1i(uSplat.uTexSh, 4);

      gl.uniformMatrix4fv(uSplat.uView, false, view);
      gl.uniformMatrix4fv(uSplat.uProj, false, proj);
      gl.uniform3fv(uSplat.uEye, eye);
      gl.uniform2f(uSplat.uViewport, canvas.width, canvas.height);
      gl.uniform2f(uSplat.uFocal, fx, fy);
      gl.uniformMatrix3fv(uSplat.uShRot, false, shRot);
      gl.uniform1f(uSplat.uSplatScale, splatScale);
      gl.uniform1i(uSplat.uUseSh, useSh ? 1 : 0);
      gl.uniform1i(uSplat.uShDegree, shDegree);
      gl.uniform1i(uSplat.uShShift, shShift);
      gl.uniform1f(uSplat.uSh1Scale, META.sh1Scale || 0.0);
      gl.uniform1f(uSplat.uSh2Scale, META.sh2Scale || 0.0);
      gl.uniform1f(uSplat.uDpr, dpr);

      gl.bindVertexArray(splatVao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, activeCount);
    }

    if (showTraj && nCams > 0) {
      const mvp = mat4Mul(proj, view);
      gl.useProgram(trajProg);
      gl.uniformMatrix4fv(uTraj.uMVP, false, mvp);
      gl.bindVertexArray(trajVao);

      gl.uniform1i(uTraj.uCircle, 0);
      gl.uniform1f(uTraj.uPointSize, 1.0);
      gl.uniform4f(uTraj.uColor, 1.0, 0.78, 0.20, 0.92);
      gl.drawArrays(gl.LINE_STRIP, 0, nCams);

      gl.uniform1i(uTraj.uCircle, 1);
      gl.uniform1f(uTraj.uPointSize, 6.0 * dpr);
      gl.uniform4f(uTraj.uColor, 0.22, 0.74, 0.97, 0.95);
      gl.drawArrays(gl.POINTS, 0, nCams);

      gl.uniform1f(uTraj.uPointSize, 10.5 * dpr);
      gl.uniform4f(uTraj.uColor, 0.20, 0.88, 0.55, 1.0);
      gl.drawArrays(gl.POINTS, 0, 1);

      if (nCams >= 3) {
        gl.uniform4f(uTraj.uColor, 0.98, 0.80, 0.15, 1.0);
        gl.drawArrays(gl.POINTS, (nCams / 2) | 0, 1);
      }
      if (nCams >= 2) {
        gl.uniform4f(uTraj.uColor, 0.96, 0.30, 0.36, 1.0);
        gl.drawArrays(gl.POINTS, nCams - 1, 1);
      }
    }

    frames++;
    const dt = now - fpsT0;
    if (dt >= 400) {
      fpsEl.textContent = (frames * 1000 / dt).toFixed(1) + " FPS";
      frames = 0;
      fpsT0 = now;
    }
    requestAnimationFrame(render);
  }

  requestAnimationFrame(render);
})();
</script>
</body>
</html>
"""

def verify_html_webgl_and_js(html_text: str) -> None:
    """Enforce strict WebGL 2.0 rules & optional `node --check` JS syntax verification."""
    if "bitfieldExtract" in html_text:
        raise RuntimeError("Forbidden token 'bitfieldExtract' found in generated viewer HTML")
    vs_count = html_text.count("#version 300 es")
    pf_count = html_text.count("precision highp float;")
    pi_count = html_text.count("precision highp int;")
    if vs_count < 4 or pf_count < vs_count or pi_count < vs_count:
        raise RuntimeError(
            f"WebGL 2.0 precision check failed: #version 300 es={vs_count}, highp float={pf_count}, highp int={pi_count}"
        )

    m = re.search(r"<script>([\s\S]*?)</script>", html_text)
    if m and shutil.which("node"):
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
            tf.write(m.group(1))
            tmp_js = Path(tf.name)
        try:
            proc = subprocess.run(["node", "--check", str(tmp_js)], capture_output=True, text=True, timeout=20)
            if proc.returncode != 0:
                raise RuntimeError(f"Embedded JS failed node --check:\n{proc.stderr}")
        finally:
            tmp_js.unlink(missing_ok=True)

def build_offline_viewer(
    out_html: Path,
    pack: dict[str, Any],
    online: dict[str, Any],
) -> dict[str, Any]:
    html = VIEWER_HTML_TEMPLATE
    dur = float(online["flight_duration_s"])
    holdout_n = int(online["n_holdout_kf"])
    rt_factor = float(online["realtime_factor"])
    mean_kf_ms = float(online["mean_kf_ms"])
    replacements = {
        "__DURATION_TXT__": f"{dur:.1f}s",
        "__HOLDOUT_LABEL__": f"Holdout-{holdout_n}",
        "__SPLAT_COUNT_TXT__": f"{pack['meta']['packedSplats']:,}",
        "__RT_SPEED_TXT__": f"{rt_factor:.2f}x ({mean_kf_ms:.0f} ms/KF)",
        "__HOLDOUT_PSNR_TXT__": _fmt_num(online["holdout_psnr_db"], 2, " dB"),
        "__LIDAR_ERR_TXT__": _fmt_num(online["lidar_s2l_med_m"], 3, " m"),
        "__META_JSON__": json.dumps(pack["meta"], separators=(",", ":")),
        "__PRESETS_JSON__": json.dumps(pack["presets"], separators=(",", ":")),
        "__TRAJ_META_JSON__": json.dumps(pack["trajMeta"], separators=(",", ":")),
        "__B64_POS__": pack["b64Pos"],
        "__B64_COV__": pack["b64Cov"],
        "__B64_RGBA__": pack["b64Rgba"],
        "__B64_SH1__": pack["b64Sh1"],
        "__B64_SH2__": pack["b64Sh2"],
        "__B64_TRAJ__": pack["b64Traj"],
    }
    for k, v in replacements.items():
        if k not in html:
            raise ValueError(f"Missing placeholder in viewer template: {k}")
        html = html.replace(k, v)

    verify_html_webgl_and_js(html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    size_mb = out_html.stat().st_size / (1024.0 * 1024.0)
    return {"path": str(out_html), "size_mb": round(size_mb, 2)}
