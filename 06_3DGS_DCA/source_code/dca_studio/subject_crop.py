"""Crop masked PINHOLE views by integer translation, preserving COLMAP tracks."""
from math import ceil, floor
from pathlib import Path
from struct import Struct
from tempfile import TemporaryDirectory

from PIL import Image


_COUNT = Struct("<Q")
_CAMERA = Struct("<iiQQ4d")
_VIEW = Struct("<i7di")
_ID = Struct("<i")
_XY = Struct("<dd")


def _square(image, cx, cy):
    bbox = image.getchannel("A").point(lambda a: 255 if a >= 128 else 0).getbbox()
    if not bbox:
        return None
    bounds = []
    side = 0
    for lo, hi, center in zip(bbox[:2], bbox[2:], (cx, cy)):
        pad = ceil((hi - lo) / 5)
        lo, hi = lo - pad, hi + pad
        bounds.append((lo, hi, center))
        # The farthest edge can be at most 3/4 of the side from the principal point.
        distance = max(center - lo, hi - center)
        side = max(side, hi - lo, ceil(distance * 4 / 3))
    while side * side < image.width * image.height:
        origin = []
        for lo, hi, center in bounds:
            lower = max(hi - side, ceil(center - .75 * side))
            upper = min(lo, floor(center - .25 * side))
            if lower > upper:
                break
            origin.append(min(upper, max(lower, round((lo + hi - side) / 2))))
        else:
            x, y = origin
            return x, y, x + side, y + side
        side += 1  # Allow integer crop origins with fractional principal points.
    return None


def _publish(changes):
    """Replace staged files only after all views have validated."""
    backups = []
    try:
        for staged, target in changes:
            backup = staged.with_name(staged.name + ".orig")
            target.replace(backup)
            backups.append((target, backup))
            staged.replace(target)
    except OSError:
        for target, backup in reversed(backups):
            backup.replace(target)
        raise


def crop_scene(scene: Path) -> int:
    """Give each view independent PINHOLE intrinsics if any crop is useful."""
    scene = Path(scene)
    model = scene / "sparse/0"
    raw = (model / "cameras.bin").read_bytes()
    n, = _COUNT.unpack_from(raw)
    if len(raw) != 8 + n * _CAMERA.size:
        raise ValueError("Chỉ hỗ trợ camera PINHOLE sau hiệu chỉnh.")
    cameras = {}
    for cam, kind, w, h, fx, fy, cx, cy in _CAMERA.iter_unpack(raw[8:]):
        if kind != 1 or cam in cameras:
            raise ValueError("Camera PINHOLE không hợp lệ hoặc trùng mã.")
        cameras[cam] = w, h, fx, fy, cx, cy

    views = bytearray((model / "images.bin").read_bytes())
    count, = _COUNT.unpack_from(views)
    pos = 8
    names = set()
    updated = {}
    next_id = max(cameras, default=0) + 1
    with TemporaryDirectory(dir=scene) as tmp:
        stage = Path(tmp)
        changes = []
        for _ in range(count):
            cam = _VIEW.unpack_from(views, pos)[-1]
            w, h, fx, fy, cx, cy = cameras[cam]
            pos += _VIEW.size
            if cam in updated:
                cam = next_id
                next_id += 1
                _ID.pack_into(views, pos - _ID.size, cam)
            end = views.index(0, pos)
            name = views[pos:end].decode("utf8")
            if Path(name).name != name or not name.endswith(".png") or name in names:
                raise ValueError("Tên ảnh PNG trong images.bin không hợp lệ.")
            names.add(name)
            obs, = _COUNT.unpack_from(views, end + 1)
            pos = end + 9
            stop = pos + 24 * obs
            if stop > len(views):
                raise ValueError("Thiếu dữ liệu quan sát trong images.bin.")
            path = scene / "images" / name
            with Image.open(path) as image:
                if image.mode != "RGBA" or image.size != (w, h):
                    raise ValueError(f"Ảnh {name} cần có alpha và đúng kích thước camera.")
                box = _square(image, cx, cy)
                if box:
                    x0, y0, x1, y1 = box
                    # Pillow pads regions outside the original image with transparent black.
                    image.crop(box).save(stage / name, compress_level=3)
                    changes.append((stage / name, path))
                    w, h = x1 - x0, y1 - y0
                    cx, cy = cx - x0, cy - y0
                    for offset in range(pos, stop, 24):
                        x, y = _XY.unpack_from(views, offset)
                        _XY.pack_into(views, offset, x - x0, y - y0)
            updated[cam] = w, h, fx, fy, cx, cy
            pos = stop
        if pos != len(views):
            raise ValueError("Định dạng images.bin không hợp lệ.")
        cropped = len(changes)
        if cropped:
            cameras.update(updated)
            packed = _COUNT.pack(len(cameras)) + b"".join(
                _CAMERA.pack(cam, 1, *params) for cam, params in cameras.items())
            for name, data in (("images.bin", views), ("cameras.bin", packed)):
                (stage / name).write_bytes(data)
                changes.append((stage / name, model / name))
            _publish(changes)
        return cropped
