"""Run one headless Brush training job on a registered COLMAP scene."""

from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil
import tempfile


class _GrowthLimit(Exception):
    """DCA Free is still growing beyond this GPU's working budget."""


def _engine():
    built = Path(__file__).resolve().parent / "brush_dca/target/release/brush_diag_experiment.exe"
    custom = Path(os.environ.get(
        "DCA_BRUSH_EXE", built if built.is_file() else "D:/swordsman_free_b/release/brush_diag_experiment.exe"
    ))
    vanilla = Path(os.environ.get("BRUSH_EXE", "C:/doan/tools/brush/brush_app.exe"))
    if custom.is_file():
        return custom.resolve(), True
    if vanilla.is_file():
        return vanilla.resolve(), False
    found = shutil.which("brush_app") or shutil.which("brush")
    if found:
        return Path(found).resolve(), False
    raise RuntimeError("Không tìm thấy Brush. Đặt DCA_BRUSH_EXE hoặc BRUSH_EXE trỏ tới tệp thực thi.")


@contextmanager
def _gpu_slot():
    """Exclude simultaneous jobs, including jobs started by another server instance."""
    path = Path(tempfile.gettempdir()) / "dca-studio-brush.lock"
    with path.open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("GPU đang chạy một tác vụ Brush khác. Vui lòng thử lại sau.") from exc
        yield  # Closing the descriptor releases the OS lock, including on exceptions.


def _scene_size(scene):
    counts = {}
    for name in ("cameras.bin", "images.bin", "points3D.bin"):
        path = scene / "sparse" / "0" / name
        if not path.is_file():
            raise RuntimeError(f"Thiếu tệp COLMAP {name} để huấn luyện.")
        with path.open("rb") as source:
            counts[name] = int.from_bytes(source.read(8), "little")
        if not counts[name] or path.stat().st_size <= 8:
            raise RuntimeError(f"Tệp COLMAP {name} không có dữ liệu.")
    if counts["images.bin"] < 2 or not (scene / "images").is_dir():
        raise RuntimeError("Cần ít nhất hai ảnh đã xác định được vị trí máy ảnh.")
    return counts["points3D.bin"]


def _check_ply(path, degree):
    # Brush can emit an export warning and still return a successful exit code.
    if not path.is_file():
        raise RuntimeError("Brush chưa xuất mô hình PLY. Hãy kiểm tra nhật ký huấn luyện.")
    with path.open("rb") as stream:
        header, marker, _ = stream.read(16384).partition(b"end_header\n")
    vertex = re.search(rb"(?m)^element vertex (\d+)$", header)
    count = int(vertex[1]) if vertex else 0
    fields = re.findall(rb"(?m)^property (?:float|float32) (\w+)$", header)
    required = {b"x", b"y", b"z", b"opacity"}
    for prefix, n in (("f_dc", 3), ("scale", 3), ("rot", 4),
                      ("f_rest", 3 * ((degree + 1) ** 2 - 1))):
        required.update(f"{prefix}_{i}".encode() for i in range(n))
    if (not header.startswith(b"ply\nformat binary_little_endian 1.0\n")
            or not marker or not count or not required.issubset(fields)
            or len(header) + len(marker) + count * 4 * len(fields) != path.stat().st_size):
        raise RuntimeError("Tệp PLY không đầy đủ hoặc thiếu thuộc tính Gaussian.")
    return count


def train(root: Path, quality: str, run, report) -> None:
    if quality not in ("quick", "standard"):
        raise ValueError("Chế độ huấn luyện không hợp lệ.")
    root = root.resolve()
    scene = root / "scene"
    points = _scene_size(scene)
    executable, custom = _engine()
    quick = quality == "quick"
    steps, resolution, degree = (900, 896, 1) if quick else (3000, 1280, 2)
    # Free has no hard splat cap. Limit its growth period and use the capped
    # selector for quick previews. Leave the final iterations for refinement.
    free = custom and not quick
    label = "Brush + DCA Free" if free else "Brush + DCA" if custom else "Brush"
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("BRUSH_")}
    env["RUST_LOG"] = "warn,brush_cli=info"
    if custom:
        env.update(BRUSH_SELECT="free" if free else "dca", BRUSH_DRAW_SEED="42")

    start = percent = 52
    def progress(line):
        nonlocal percent
        match = re.search(r"Refine iter (\d+), (\d+) splats", line)
        if match:
            step, splats = map(int, match.groups())
            if free and step < 1950 and splats > 420000:
                raise _GrowthLimit
            percent = start + (91 - start) * step // steps
            report(percent, f"{label} · Bước {step}/{steps} · {splats} Gaussian")
        elif "Loaded dataset with" in line:
            report(start, f"{label} · Đã nạp ảnh và vị trí máy ảnh")

    with _gpu_slot(), tempfile.TemporaryDirectory(dir=root, prefix="brush-") as work:
        report(51, f"{label} · Chuẩn bị {steps} bước ở độ phân giải tối đa {resolution} px")
        args = [
            str(executable), str(scene),
            "--total-steps", str(steps),
            "--max-resolution", str(resolution),
            "--sh-degree", str(degree),
            "--subsample-points", str((points + 59999) // 60000),
            "--refine-every", "50" if quick else "75",
            "--growth-stop-iter", "725" if quick else "1950",
            "--growth-grad-threshold", "7e-6",
            "--lr-mean", "2.6e-5",
            "--lr-mean-end", "7e-7",
            "--lr-scale-end", "3e-3",
            "--lr-coeffs-dc", "2.8e-3",
            "--match-alpha-weight", "0.25",
            "--seed", "42",
            "--export-every", str(steps),
            "--export-path", work,
            "--export-name", "model.ply",
        ]
        cap = ["--max-splats", "180000" if quick else "320000",
               "--growth-select-fraction", "0.65" if quick else "0.35"]
        try:
            run(args if free else args + cap, cwd=root, on_line=progress, env=env)
        except _GrowthLimit:
            # engine.Job.run reaps the first child before propagating a callback
            # exception. Keep the lock through the single, bounded retry.
            free = False
            start = percent
            label = "Brush + DCA (giới hạn 320.000 Gaussian)"
            report(start, f"Cảnh tăng quá nhanh cho GPU 6 GB. Chạy lại bằng {label}.")
            env["BRUSH_SELECT"] = "dca"
            run(args + cap, cwd=root, on_line=progress, env=env)
        model = Path(work) / "model.ply"
        count = _check_ply(model, degree)
        model.replace(root / "model.ply")
        report(92, f"{label} · Đã xuất mô hình với {count} Gaussian")
