"""Export a Brush point cloud and a fully offline, camera-calibrated WebGL viewer.

The .splat keeps the original world coordinates, scales and DC color.  The HTML
uses a camera-relative coordinate frame for precision and up to SH degree 2.
"""
from __future__ import annotations

import base64
import json
import struct
from pathlib import Path

import numpy as np


_VIEWER = Path(__file__).resolve().with_name("viewer")
# COLMAP model id -> (number of double parameters, independent fx/fy).
_CAMERA_MODELS = {
    0: (3, False), 1: (4, True), 2: (4, False), 3: (5, False),
    4: (8, True), 5: (8, True), 6: (12, True), 7: (5, True),
    8: (4, False), 9: (5, False), 10: (12, True), 11: (16, True),
}


def _vertices(path: Path) -> np.ndarray:
    """Use property names, since Brush serializes f_rest_10 before f_rest_2."""
    with path.open("rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError("Tệp đầu ra không phải PLY.")
        count, props, binary = 0, [], False
        while True:
            line = f.readline(4096)
            if not line or f.tell() > 65536:
                raise ValueError("Thiếu phần kết thúc tiêu đề PLY.")
            words = line.decode("ascii", errors="replace").split()
            if not words or words[0] in ("comment", "obj_info"):
                continue
            if words[0] == "format":
                binary = words[1:] == ["binary_little_endian", "1.0"]
            elif words[0] == "element":
                if words[1] != "vertex" or count:
                    raise ValueError("Cần PLY Gaussian xuất trực tiếp từ Brush.")
                count = int(words[2])
            elif words[0] == "property":
                if words[1] not in ("float", "float32"):
                    raise ValueError("Thuộc tính Gaussian phải là số thực 32 bit.")
                props.append(words[2])
            elif words == ["end_header"]:
                break
        if not binary or count <= 0 or not props:
            raise ValueError("Cần PLY nhị phân little-endian có dữ liệu Gaussian.")
        dtype = np.dtype([(key, "<f4") for key in props])
        if path.stat().st_size - f.tell() < count * dtype.itemsize:
            raise ValueError("Dữ liệu PLY chưa đầy đủ.")
        vertices = np.fromfile(f, dtype=dtype, count=count)
    required = {"x", "y", "z", "opacity"}
    for prefix, length in (("rot", 4), ("scale", 3), ("f_dc", 3)):
        required.update(f"{prefix}_{i}" for i in range(length))
    if not required.issubset(props):
        raise ValueError("Mô hình thiếu thuộc tính Gaussian.")
    if not np.isfinite(vertices.view("<f4")).all():
        raise ValueError("Mô hình chứa thuộc tính Gaussian không hữu hạn.")
    return vertices


def _rotation(quat):
    """Normalized Hamilton quaternions in Brush and COLMAP wxyz order."""
    norm = np.linalg.norm(quat, axis=1, keepdims=True)
    if (norm < 1e-12).any():
        raise ValueError("Quaternion có độ dài bằng 0.")
    w, x, y, z = (quat / norm).T
    return np.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
        2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
        2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y),
    ), axis=1).reshape(-1, 3, 3)


def _read(f, fmt):
    fmt = "<" + fmt
    size = struct.calcsize(fmt)
    data = f.read(size)
    if len(data) != size:
        raise ValueError("Dữ liệu camera COLMAP bị thiếu.")
    return struct.unpack(fmt, data)


def _poses(folder: Path):
    intrinsics = {}
    with (folder / "cameras.bin").open("rb") as f:
        for _ in range(_read(f, "Q")[0]):
            camera_id, model, w, h = _read(f, "iiQQ")
            if model not in _CAMERA_MODELS:
                raise ValueError(f"Không hỗ trợ camera COLMAP mã {model}.")
            n, dual = _CAMERA_MODELS[model]
            p = _read(f, f"{n}d")
            fx, fy, cx, cy = p[:4] if dual else (p[0], p[0], p[1], p[2])
            if min(w, h, fx, fy) <= 0 or not np.isfinite(p).all():
                raise ValueError("Thông số camera không hợp lệ.")
            intrinsics[camera_id] = [w, h, fx, fy, cx, cy]
    poses = []
    with (folder / "images.bin").open("rb") as f:
        for _ in range(_read(f, "Q")[0]):
            _, *pose, cam_id = _read(f, "i7di")
            name = bytearray()
            while (byte := f.read(1)) != b"\0":
                if not byte or len(name) >= 32768:
                    raise ValueError("Tên ảnh COLMAP không hợp lệ.")
                name += byte
            n = _read(f, "Q")[0]
            f.seek(24 * n, 1)
            R = _rotation(np.array([pose[:4]]))[0]
            eye = -R.T @ pose[4:]
            poses.append((name, R, eye, intrinsics[cam_id], n))
    if not poses:
        raise ValueError("Không tìm thấy góc chụp đã đăng ký.")
    # Do not include source paths or untrusted file names in the exported HTML.
    return sorted(poses, key=lambda item: item[0])


def _cameras(poses, xyz, opacity, subject=False):
    """Estimate each orbit pivot along its optical axis using visible samples."""
    sample = xyz[::max(1, len(xyz) // 12000)]
    mask = opacity[::max(1, len(xyz) // 12000)] > 0.1
    if mask.any():
        sample = sample[mask]
    up = np.mean([-pose[1][1] for pose in poses], axis=0)
    up /= max(np.linalg.norm(up), 1e-9)
    # A camera with broad coverage and little roll gives a natural initial view.
    depths, scores = [], []
    for _, R, eye, lens, n in poses:
        w, h, fx, fy, cx, cy = lens
        x, y, z = ((sample - eye) @ R.T).T
        valid = (z > 0) & (x*fx > -cx*z) & (x*fx < (w-cx)*z)
        valid &= (y*fy > -cy*z) & (y*fy < (h-cy)*z)
        depth = np.median(z[valid]) if valid.any() else np.linalg.norm(np.median(sample, axis=0) - eye)
        depths.append(max(float(depth), 1e-8))
        scores.append(float(valid.mean() - 0.25 * (R[1] @ up) + 0.01 * np.log1p(n)))
    index = int(np.argmax(scores))
    _, R, eye, _, _ = poses[index]
    # Anchor camera defines a right-handed frame with +Y up and +Z toward eye.
    basis = R * np.array([[1.0], [-1.0], [-1.0]])
    origin = eye + depths[index] * R[2]
    if subject:
        # A single pivot for every orbit, robust to a few outlying splats.
        lo, hi = np.quantile(sample, [.01, .99], axis=0)
        origin = (lo + hi) / 2
        # A phone may be tilted differently at each position. Use one
        # vertical for orbit rotation instead of the first shot's roll.
        side = np.cross(up, eye - origin)
        if np.linalg.norm(side) > 1e-7 and np.linalg.norm(up) > .99:
            side /= np.linalg.norm(side)
            basis = np.stack((side, up, np.cross(side, up)))
    unit = 1.0 / depths[index]
    cameras = []
    for (_, rot, center, lens, _), depth in zip(poses, depths):
        target = basis @ (center + depth * rot[2] - origin) * unit
        back = basis @ -rot[2]
        if subject:
            offset = basis @ (center - origin)
            depth = max(float(np.linalg.norm(offset)), 1e-8)
            target = np.zeros(3)
            back = offset / depth
            w, h, fx, fy, _, _ = lens
            lens = [w, h, fx, fy, w/2, h/2]
        yaw = np.arctan2(back[0], back[2])
        pitch = np.arcsin(np.clip(back[1], -1, 1))
        right = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
        up_cam = basis @ -rot[1]
        roll = np.arctan2(up_cam @ right, up_cam @ np.cross(back, right))
        if subject:
            roll = 0.
        cameras.append(dict(target=target.tolist(), yaw=float(yaw), pitch=float(pitch),
                            roll=float(roll), dist=depth*unit, lens=lens))
    return basis, origin, unit, cameras, index


def _splat(path, xyz, scale, quat, rgba, opacity):
    data = np.empty(len(xyz), dtype=[("pos", "<f4", 3), ("scale", "<f4", 3),
                                     ("rgba", "u1", 4), ("rot", "u1", 4)])
    data["pos"] = xyz
    data["scale"] = scale
    data["rgba"] = rgba
    normalized = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    data["rot"] = np.clip(np.rint(128 + 128*normalized), 0, 255).astype(np.uint8)
    importance = opacity * np.prod(scale, axis=1, dtype=np.float64)
    data[np.argsort(-importance, kind="stable")].tofile(path)


def _encode(a):
    return base64.b64encode(a.tobytes()).decode("ascii")


def _harmonics(vertices):
    # Reorder the channel-major Brush coefficients to RGB triples for the GPU.
    count = sum(name.startswith("f_rest_") for name in vertices.dtype.names)
    if count not in (0, 9, 24, 45):
        raise ValueError(f"Số hệ số màu SH không hợp lệ ({count}).")
    degree = 2 if count >= 24 else int(count >= 9)
    stride = count // 3
    bands = []
    for order, (start, end) in enumerate(((0, 3), (3, 8)), 1):
        if order > degree:
            bands.append((0.0, ""))
            continue
        values = np.column_stack([vertices[f"f_rest_{channel * stride + k}"]
                                  for k in range(start, end) for channel in range(3)])
        gain = max(float(np.percentile(np.abs(values), 99.99)), 1e-8)
        quantized = np.clip(np.rint(values * (127/gain)), -127, 127).astype(np.int8)
        bands.append((gain, _encode(quantized)))
    return degree, *bands


def export(root: Path) -> None:
    """Create viewer.html and model.splat from a completed Brush job."""
    root = Path(root)
    poses = _poses(root / "scene/sparse/0")
    verts = _vertices(root / "model.ply")
    xyz = np.column_stack([verts[key] for key in "xyz"])
    scale = np.exp(np.column_stack([verts[f"scale_{i}"] for i in range(3)]))
    if not np.isfinite(scale).all():
        raise ValueError("Kích thước Gaussian không hợp lệ.")
    quat = np.column_stack([verts[f"rot_{i}"] for i in range(4)])
    rotation = _rotation(quat)
    opacity = 1 / (1 + np.exp(-np.clip(verts["opacity"], -80, 80)))
    color = np.column_stack([verts[f"f_dc_{i}"] for i in range(3)])
    rgba = np.rint(np.clip(np.column_stack((0.5 + 0.28209479177387814*color, opacity)), 0, 1)
                   * 255).astype(np.uint8)
    basis, origin, unit, cameras, active = _cameras(poses, xyz, opacity, (root/'masks.jpg').is_file())
    positions = ((xyz - origin) @ basis.T * unit).astype("<f4")
    transform = (basis.astype(np.float32) @ rotation) * (scale[:, None, :] * unit)
    cov = transform @ transform.transpose(0, 2, 1)
    cov6 = cov[:, (0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)]
    gain = min(1048576.0, 32000.0 / max(float(np.max(np.abs(cov6))), 1e-12))
    degree, (s1, sh1), (s2, sh2) = _harmonics(verts)
    # Flattening row-major supplies the transpose to WebGL's column-major uniforms.
    meta = dict(splatCount=len(xyz), covScale=gain, shDegree=degree, sh1Scale=s1,
                sh2Scale=s2, shRotColMajor=basis.ravel().tolist(), cameras=cameras, active=active)
    payload = dict(SCENE_META=meta, B64_POS=_encode(positions), B64_RGBA=_encode(rgba),
                   B64_COV=_encode((cov6*gain).astype("<f2")), B64_SH1=sh1, B64_SH2=sh2)
    data = "\n".join(f"const {name} = {json.dumps(value, allow_nan=False)};"
                     for name, value in payload.items())
    html = (_VIEWER / "viewer.html").read_text(encoding="utf-8")
    js = (_VIEWER / "renderer.js").read_text(encoding="utf-8")
    _splat(root / "model.splat", xyz, scale, quat, rgba, opacity)
    (root / "viewer.html").write_text(html.replace("/*RENDERER*/", js).replace("/*SCENE*/", data),
                                      encoding="utf-8")
