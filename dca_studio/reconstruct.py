"""Build a Brush scene from one job's normalized photos using COLMAP 4.2."""

import math
import os
import re
import shutil
import struct
from pathlib import Path

from PIL import Image


COLMAP = Path(os.environ.get("DCA_COLMAP_EXE", Path(__file__).resolve().parents[1] / "tools/colmap/bin/colmap.exe")).resolve()
_OVERLAP = (
    "Hãy thêm ảnh rõ nét chụp cùng một cảnh từ các vị trí khác nhau, "
    "giữ khoảng 70% vùng chồng lấp giữa hai ảnh liên tiếp."
)


def _count(path):
    with path.open("rb") as f:
        return struct.unpack("<Q", f.read(8))[0]


def _best_model(models):
    """Mapper may produce disjoint components. Never combine their poses."""
    candidates = []
    for path in sorted(models.glob("*/images.bin")):
        folder = path.parent
        if not (folder / "cameras.bin").is_file() or not (folder / "points3D.bin").is_file():
            continue
        views, points = _count(path), _count(folder / "points3D.bin")
        if views >= 2 and points and _count(folder / "cameras.bin"):
            candidates.append((views, points, folder))
    if not candidates:
        raise RuntimeError(f"Không dựng được cặp máy ảnh có điểm 3D chung. {_OVERLAP}")
    return max(candidates)


def _registered(model, allowed):
    """Read only the PINHOLE camera dimensions and registered image names."""
    cameras = {}
    packed = bytearray()
    with (model / "cameras.bin").open("rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cam, kind, width, height = struct.unpack("<iiQQ", f.read(24))
            if kind not in (0, 1) or not width or not height:
                raise ValueError("Camera sau hiệu chỉnh không phải PINHOLE.")
            if kind == 0:
                focal, cx, cy = struct.unpack("<3d", f.read(24))
                intrinsics = (focal, focal, cx, cy)
            else:
                intrinsics = struct.unpack("<4d", f.read(32))
            packed.extend(struct.pack("<iiQQ4d", cam, 1, width, height, *intrinsics))
            if not all(math.isfinite(x) and x > 0 for x in intrinsics):
                raise ValueError("Thông số tiêu cự hoặc tâm ảnh không hợp lệ.")
            cameras[cam] = (width, height)

    images = {}
    with (model / "images.bin").open("rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            _, *pose, cam = struct.unpack("<i7di", f.read(64))
            if cam not in cameras or not all(map(math.isfinite, pose)):
                raise ValueError("Vị trí máy ảnh không hợp lệ.")
            raw = bytearray()
            while (byte := f.read(1)) != b"\x00":
                if not byte or len(raw) >= 255:
                    raise ValueError("Tên tệp trong images.bin không hợp lệ.")
                raw.extend(byte)
            name = raw.decode("utf-8")
            if name not in allowed or name in images:
                raise ValueError("Ảnh đăng ký không khớp với bộ ảnh đầu vào.")
            images[name] = cameras[cam]
            observations = struct.unpack("<Q", f.read(8))[0]
            f.seek(observations * 24, 1)
        if f.tell() != (model / "images.bin").stat().st_size:
            raise ValueError("Tệp images.bin thiếu dữ liệu hoặc sai định dạng.")
    return images, struct.pack("<Q", len(cameras)) + packed


def _prepare(images, masks):
    sizes, transparent = set(), set()
    for path in images:
        with Image.open(path) as photo:
            sizes.add(photo.size)
            if "A" in photo.getbands() and photo.getextrema()[-1][0] < 255:
                transparent.add(path.name)
    if transparent:
        masks.mkdir()
        for path in images:
            with Image.open(path) as photo:
                mask = (photo.getchannel("A").point(lambda x: 255 if x >= 128 else 0)
                        if path.name in transparent else Image.new("L", photo.size, 255))
                mask.save(masks / (path.name + ".png"))
    return len(sizes) == 1, bool(transparent)


def _publish(scene, original, corrected, allowed, expected, pinhole):
    # image_undistorter writes the sparse model directly below sparse/ in 4.2.
    sparse = corrected / "sparse"
    if not (sparse / "images.bin").is_file():
        sparse = sparse / "0"
    registered, packed = _registered(sparse, allowed)
    points = _count(sparse / "points3D.bin")
    if len(registered) != expected or not points:
        raise RuntimeError(f"Dữ liệu 3D sau hiệu chỉnh bị thiếu. {_OVERLAP}")
    (scene / "images").mkdir(parents=True)
    target = scene / "sparse/0"
    target.mkdir(parents=True)
    for name, size in registered.items():
        # No distortion or resizing was requested for pinhole input. Reuse the
        # original bytes here because COLMAP's RGB export can strip PNG alpha.
        source = (original if pinhole else corrected / "images") / name
        with Image.open(source) as image:
            if image.size != size:
                raise ValueError(f"Kích thước ảnh {name} không khớp với camera.")
            image.verify()
        shutil.copyfile(source, scene / "images" / name)
    (target / "cameras.bin").write_bytes(packed)
    for name in ("images.bin", "points3D.bin"):
        shutil.copyfile(sparse / name, target / name)
    return points


def reconstruct(root: Path, run, report) -> int:
    """Create root/scene/{images,sparse/0} and return its registered image count."""
    root = Path(root).resolve()
    source, work, scene = root / "input", root / "sfm", root / "scene"
    if not COLMAP.is_file():
        raise RuntimeError(f"Không tìm thấy COLMAP. Kiểm tra đường dẫn {COLMAP}.")
    if not source.is_dir():
        raise RuntimeError("Thiếu thư mục ảnh đầu vào. Hãy nhập lại bộ ảnh.")
    images = sorted(p for p in source.iterdir()
                    if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    total = len(images)
    if not 2 <= total <= 50:
        raise RuntimeError("Cần từ 2 đến 50 ảnh JPEG hoặc PNG của cùng một cảnh.")
    if work.exists() or (scene.exists() and any(scene.iterdir())):
        raise RuntimeError("Thư mục đã có kết quả dựng. Hãy tạo một lượt dựng mới.")

    most = 0

    def progress(line):
        nonlocal most
        scanned = re.search(r'Processed file \[(\d+)/', line)
        frame = re.search(r'num_reg_frames=(\d+)', line)
        if scanned:
            n = int(scanned[1])
            report(16 + 8 * n // total, f"Đã tìm đặc trưng trên {n}/{total} ảnh")
        elif frame and int(frame[1]) > most:
            most = int(frame[1])
            report(34 + 9 * most // total, f"Đang ghép góc chụp • Nhóm lớn nhất có {most}/{total} ảnh")

    def colmap(task, advice, *args):
        command = [str(COLMAP), task, "--log_target", "stderr", *map(str, args)]
        try:
            run(command, cwd=work, on_line=progress)
        except RuntimeError as exc:
            raise RuntimeError(f"{advice} Chi tiết COLMAP: {exc}") from exc

    try:
        report(12, f"Kiểm tra kích thước và độ trong suốt của {total} ảnh")
        work.mkdir()
        models, corrected, masks = work / "models", work / "corrected", work / "masks"
        models.mkdir()
        same_size, alpha = _prepare(images, masks)
        # Small or mixed sets lack enough observations to estimate a separate
        # distortion coefficient per camera. Alpha cutouts use a pinhole model.
        pinhole = alpha or total < 5 or not same_size
        db = ("--database_path", work / "features.db")
        photos = ("--image_path", source)
        report(16, f"Tìm điểm đặc trưng trên {total} ảnh bằng SIFT")
        colmap("feature_extractor", "Không trích được đặc trưng. Kiểm tra ảnh và trình điều khiển GPU.",
               *db, *photos, "--ImageReader.camera_model", "SIMPLE_PINHOLE" if pinhole else "SIMPLE_RADIAL",
               "--ImageReader.single_camera" if same_size else "--ImageReader.single_camera_per_image", 1,
               "--FeatureExtraction.use_gpu", 1, "--FeatureExtraction.num_threads", 6,
               "--FeatureExtraction.max_image_size", 2048,
               *(("--ImageReader.mask_path", masks) if alpha else ()))

        from pairing import shortlist
        pair_file = work / "pairs.txt"
        pair_count = shortlist(db[1], pair_file)
        report(25, f"Đối chiếu {pair_count}/{total * (total - 1) // 2} cặp ảnh")
        options = (*db, "--FeatureMatching.use_gpu", 1, "--FeatureMatching.num_threads", 6,
                   "--FeatureMatching.guided_matching", 1, "--TwoViewGeometry.max_num_trials", 1000,
                   "--TwoViewGeometry.random_seed", 42)
        advice = "Không ghép được ảnh. Kiểm tra bộ nhớ GPU và ảnh đầu vào."
        if pair_count == total * (total - 1) // 2:
            colmap("exhaustive_matcher", advice, *options)
        else:
            colmap("matches_importer", advice, *options, "--match_type", "pairs",
                   "--match_list_path", pair_file)

        report(34, "Tính vị trí máy ảnh và dựng đám mây điểm")
        tuning = ("--Mapper.ba_local_max_num_iterations", 6,
                  "--Mapper.ba_global_max_num_iterations", 15,
                  "--Mapper.ba_global_frames_ratio", 2,
                  "--Mapper.ba_global_points_ratio", 2,
                  "--Mapper.ba_local_max_refinements", 1,
                  "--Mapper.ba_global_max_refinements", 1,
                  "--Mapper.ba_local_num_images", 3) if total > 7 else (
                  "--Mapper.ba_local_max_num_iterations", 12,
                  "--Mapper.ba_global_max_num_iterations", 35,
                  "--Mapper.ba_global_frames_ratio", 1.35)
        colmap("mapper", f"Không xác định được vị trí máy ảnh. {_OVERLAP}",
               *db, *photos, "--output_path", models,
               "--Mapper.num_threads", 6, "--Mapper.random_seed", 42,
               *tuning,
               "--Mapper.min_model_size", 2, "--Mapper.tri_ignore_two_view_tracks", 0,
               "--Mapper.init_min_num_inliers", 24 if total < 5 else 50,
               "--Mapper.init_min_tri_angle", 2 if total < 5 else 5,
               "--Mapper.abs_pose_min_num_inliers", 18,
               "--Mapper.ba_refine_focal_length", int(total > 2))
        registered, _, model = _best_model(models)
        report(44, f"Đã ghép {registered}/{total} ảnh, đang hiệu chỉnh camera")
        corrected.mkdir()
        colmap("image_undistorter", "Không thể hiệu chỉnh ảnh. Kiểm tra bộ nhớ trống và ảnh đầu vào.",
               *photos, "--input_path", model, "--output_path", corrected,
               "--output_type", "COLMAP", "--num_threads", 4, "--jpeg_quality", 98)
        points = _publish(scene, source, corrected, {p.name for p in images}, registered, pinhole)
        report(50, f"Đã định vị {registered}/{total} ảnh và dựng {points} điểm 3D")
        return registered
    except (OSError, ValueError, struct.error) as exc:
        raise RuntimeError(f"Không thể chuẩn bị cảnh 3D. Kiểm tra ảnh và dung lượng ổ đĩa. {exc}") from exc
