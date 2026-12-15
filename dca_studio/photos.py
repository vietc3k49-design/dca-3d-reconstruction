"""Local photo validation and normalization for DCA Studio."""

from __future__ import annotations

import hashlib
import io
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import BinaryIO

from PIL import Image, ImageOps, UnidentifiedImageError

MIN_PHOTOS = 2
MAX_PHOTOS = 50
MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MiB
MAX_PIXELS = 60_000_000  # 60 MP
MIN_SHORT_SIDE = 128
MAX_LONG_SIDE = 2048
COVER_MAX_SIDE = 360
ALLOWED_FORMATS = frozenset({"JPEG", "PNG", "WEBP"})

ReportCallback = Callable[[int, str], object]


def _has_alpha(img: Image.Image) -> bool:
    if "A" in img.getbands():
        return True
    if img.mode in ("P", "L", "RGB") and "transparency" in img.info:
        return True
    return False


def _resize_long_side(img: Image.Image, max_side: int) -> Image.Image:
    width, height = img.size
    longest = max(width, height)
    if longest <= max_side:
        return img
    scale = max_side / longest
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return img.resize(new_size, Image.Resampling.LANCZOS)


def _to_cover_rgb(img: Image.Image) -> Image.Image:
    cover = _resize_long_side(img, COVER_MAX_SIDE)
    if cover.mode == "RGBA":
        bg = Image.new("RGB", cover.size, (255, 255, 255))
        bg.paste(cover, mask=cover.getchannel("A"))
        return bg
    return cover.convert("RGB") if cover.mode != "RGB" else cover


def prepare(
    files: Sequence[tuple[str, BinaryIO]],
    root: Path,
    report: ReportCallback | None = None,
) -> int:
    """Validate and normalize uploaded photos into ``root/input`` and ``root/cover.jpg``."""
    total = len(files)
    if total < MIN_PHOTOS or total > MAX_PHOTOS:
        raise ValueError(
            f"Số lượng ảnh không hợp lệ ({total}): cần từ {MIN_PHOTOS} đến {MAX_PHOTOS} ảnh."
        )

    root_path = Path(root)
    input_dir = root_path / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes: dict[bytes, int] = {}

    for idx, (_filename, stream) in enumerate(files, start=1):
        raw = stream.read(MAX_FILE_BYTES + 1)
        if not raw:
            raise ValueError(f"Ảnh thứ {idx} bị rỗng hoặc không đọc được dữ liệu.")
        if len(raw) > MAX_FILE_BYTES:
            raise ValueError(
                f"Ảnh thứ {idx} vượt quá dung lượng tối đa 25 MiB."
            )

        digest = hashlib.sha256(raw).digest()
        if digest in seen_hashes:
            first_idx = seen_hashes[digest]
            raise ValueError(
                f"Phát hiện ảnh trùng lặp hoàn toàn (ảnh thứ {idx} giống hệt ảnh thứ {first_idx})."
            )
        seen_hashes[digest] = idx

        try:
            with Image.open(io.BytesIO(raw)) as opened:
                fmt = (opened.format or "").upper()
                if fmt not in ALLOWED_FORMATS:
                    raise ValueError(
                        f"Ảnh thứ {idx} không phải định dạng hỗ trợ (chỉ chấp nhận JPEG, PNG, WebP)."
                    )

                if getattr(opened, "is_animated", False) or getattr(opened, "n_frames", 1) > 1:
                    raise ValueError(
                        f"Ảnh thứ {idx} là ảnh động; chỉ hỗ trợ ảnh tĩnh."
                    )

                width, height = opened.size
                if width * height > MAX_PIXELS:
                    raise ValueError(
                        f"Ảnh thứ {idx} vượt quá độ phân giải tối đa 60 MP ({width}x{height})."
                    )
                if min(width, height) < MIN_SHORT_SIDE:
                    raise ValueError(
                        f"Ảnh thứ {idx} quá nhỏ ({width}x{height}): cạnh ngắn tối thiểu {MIN_SHORT_SIDE}px."
                    )

                opened.load()
                img = ImageOps.exif_transpose(opened)
        except ValueError:
            raise
        except Image.DecompressionBombError as exc:
            raise ValueError(
                f"Ảnh thứ {idx} vượt quá độ phân giải tối đa 60 MP."
            ) from exc
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise ValueError(
                f"Ảnh thứ {idx} không hợp lệ hoặc bị hỏng."
            ) from exc

        has_alpha = _has_alpha(img)
        if has_alpha:
            img = img.convert("RGBA")
        elif img.mode != "RGB":
            img = img.convert("RGB")

        img = _resize_long_side(img, MAX_LONG_SIDE)

        if has_alpha:
            out_path = input_dir / f"{idx:04d}.png"
            img.save(out_path, format="PNG", compress_level=3)
        else:
            out_path = input_dir / f"{idx:04d}.jpg"
            img.save(out_path, format="JPEG", quality=92, optimize=True)

        if idx == 1:
            cover = _to_cover_rgb(img)
            cover.save(root_path / "cover.jpg", format="JPEG", quality=85, optimize=True)

        if report is not None:
            percent = max(1, min(10, (idx * 10) // total))
            report(percent, f"Đã chuẩn bị ảnh {idx}/{total}")

    return total
