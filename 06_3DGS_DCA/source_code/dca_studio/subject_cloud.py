"""Filter a COLMAP model using alpha at the registered feature observations."""
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image


_COUNT = struct.Struct("<Q")
_OBS = struct.Struct("<ddq")
_POINT = struct.Struct("<Q3d3BdQ")
_TRACK = struct.Struct("<II")


def _views(scene, raw):
    n, = _COUNT.unpack_from(raw)
    pos = 8
    out = bytearray(raw[:8])
    views = {}
    names = set()
    linked = 0
    for _ in range(n):
        image_id, = struct.unpack_from("<I", raw, pos)
        out.extend(raw[pos:pos+64])
        pos += 64
        end = raw.index(b"\0", pos)
        name = raw[pos:end].decode("utf8")
        if not name or Path(name).name != name or image_id in views:
            raise ValueError("Tên hoặc mã ảnh trong images.bin không hợp lệ.")
        png = Path(name).with_suffix(".png").name
        if png in names:
            raise ValueError("Trùng tên ảnh mặt nạ trong images.bin.")
        names.add(png)
        out.extend(png.encode("utf8") + b"\0")
        pos = end + 1
        count, = _COUNT.unpack_from(raw, pos)
        end = pos + 8 + count * _OBS.size
        if end > len(raw):
            raise ValueError("Thiếu tọa độ quan sát trong images.bin.")
        start = len(out) + 8
        out.extend(raw[pos:end])
        votes = bytearray(count)
        with Image.open(scene / "images" / png) as image:
            if "A" not in image.getbands():
                raise ValueError(f"Ảnh {png} thiếu kênh alpha của chủ thể.")
            alpha = image.getchannel("A").load()
            width, height = image.size
            # COLMAP's first pixel center is (0.5, 0.5).
            for j, (x, y, pid) in enumerate(_OBS.iter_unpack(memoryview(raw)[pos+8:end])):
                if pid == -1:
                    continue
                linked += 1
                if 0 <= x < width and 0 <= y < height:
                    votes[j] = alpha[int(x), int(y)] >= 128
        views[image_id] = start, votes
        pos = end
    if pos != len(raw):
        raise ValueError("Định dạng images.bin không hợp lệ.")
    return out, views, linked


def filter_cloud(scene: Path) -> tuple[int, int]:
    """Keep a strict foreground majority with support from at least two views."""
    folder = Path(scene) / "sparse/0"
    images = folder / "images.bin"
    points = folder / "points3D.bin"
    original = images.read_bytes()
    out, views, linked = _views(Path(scene), original)
    raw = points.read_bytes()
    total, = _COUNT.unpack_from(raw)
    pos = 8
    kept = bytearray(8)
    ids = set()
    survivors = 0
    for _ in range(total):
        pid, *fields, length = _POINT.unpack_from(raw, pos)
        start = pos + _POINT.size
        end = start + length * _TRACK.size
        if end > len(raw) or pid in ids:
            raise ValueError("Dữ liệu điểm 3D bị thiếu hoặc trùng.")
        ids.add(pid)
        linked -= length
        offsets = set()
        observed = set()
        foreground = set()
        for view, j in _TRACK.iter_unpack(memoryview(raw)[start:end]):
            if view not in views:
                raise ValueError("Ảnh trong quỹ đạo điểm 3D không hợp lệ.")
            observed.add(view)
            base, votes = views[view]
            offset = base + j * _OBS.size + 16
            if offset in offsets or j >= len(votes) or struct.unpack_from("<q", out, offset)[0] != pid:
                raise ValueError("Liên kết giữa images.bin và points3D.bin không khớp.")
            offsets.add(offset)
            # COLMAP may link multiple features from one view to this point.
            # Any foreground hit supports it, but each view gets one vote.
            if votes[j]:
                foreground.add(view)
        if len(foreground) >= 2 and len(foreground) * 2 > len(observed):
            survivors += 1
            kept.extend(raw[pos:end])
        else:
            for offset in offsets:
                struct.pack_into("<q", out, offset, -1)
        pos = end
    if pos != len(raw):
        raise ValueError("Định dạng points3D.bin không hợp lệ.")
    if linked:
        raise ValueError("Thiếu liên kết điểm 3D trong points3D.bin.")
    if not survivors:
        raise RuntimeError("Không có điểm 3D nào nằm trên chủ thể ở đủ góc nhìn. "
                           "Hãy kiểm tra mặt nạ và thêm ảnh chụp chồng lấp.")
    _COUNT.pack_into(kept, 0, survivors)
    with TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        (stage / images.name).write_bytes(out)
        (stage / points.name).write_bytes(kept)
        backup = stage / "original.bin"
        backup.write_bytes(original)
        (stage / images.name).replace(images)
        try:
            (stage / points.name).replace(points)
        except OSError:
            backup.replace(images)
            raise
    return survivors, total
