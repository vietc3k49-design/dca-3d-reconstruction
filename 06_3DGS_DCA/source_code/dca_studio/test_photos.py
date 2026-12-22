"""Focused unit tests for dca_studio.photos."""

from __future__ import annotations

import io
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from PIL import Image

from dca_studio import photos


def _encode_image(
    mode: str,
    size: tuple[int, int],
    color: tuple[int, ...] | int,
    fmt: str,
    **save_kwargs,
) -> io.BytesIO:
    buf = io.BytesIO()
    img = Image.new(mode, size, color)
    img.save(buf, format=fmt, **save_kwargs)
    buf.seek(0)
    return buf


def _make_animated_webp() -> io.BytesIO:
    buf = io.BytesIO()
    f1 = Image.new("RGB", (160, 160), (255, 0, 0))
    f2 = Image.new("RGB", (160, 160), (0, 0, 255))
    f1.save(buf, format="WEBP", save_all=True, append_images=[f2], duration=100, loop=0)
    buf.seek(0)
    return buf


def _make_animated_png() -> io.BytesIO:
    buf = io.BytesIO()
    f1 = Image.new("RGBA", (160, 160), (255, 0, 0, 255))
    f2 = Image.new("RGBA", (160, 160), (0, 255, 0, 128))
    f1.save(buf, format="PNG", save_all=True, append_images=[f2], duration=100, loop=0)
    buf.seek(0)
    return buf


def _make_png_header_with_size(width: int, height: int) -> io.BytesIO:
    """Build a minimal valid-header PNG declaring arbitrary dimensions without allocating RAM."""
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr_crc = zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF
    ihdr = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + struct.pack(">I", ihdr_crc)
    iend_crc = zlib.crc32(b"IEND") & 0xFFFFFFFF
    iend = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", iend_crc)
    return io.BytesIO(sig + ihdr + iend)


class _UnreadStream:
    def read(self, *_args, **_kwargs) -> bytes:
        raise AssertionError("Stream must not be read when photo count is invalid")


class TestPhotosPrepare(unittest.TestCase):
    def test_prepare_mixed_formats_rgba_normalization_cover_and_report(self) -> None:
        reports: list[tuple[int, str]] = []

        # Photo 1: oversized JPEG (3000x1500) -> 2048x1024 .jpg + 360x180 cover.jpg
        p1 = _encode_image("RGB", (3000, 1500), (10, 120, 200), "JPEG", quality=90)
        # Photo 2: RGBA PNG with semi-transparency -> .png preserving RGBA
        p2 = _encode_image("RGBA", (400, 300), (200, 50, 10, 128), "PNG")
        # Photo 3: opaque WebP -> .jpg RGB
        p3 = _encode_image("RGB", (256, 256), (30, 180, 60), "WEBP")
        # Photo 4: grayscale PNG -> .jpg RGB
        p4 = _encode_image("L", (200, 150), 140, "PNG")

        files = [
            ("../../escape.jpg", p1),
            ("C:/evil/alpha.png", p2),
            ("..\\..\\photo.webp", p3),
            ("gray.png", p4),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "job"
            count = photos.prepare(files, root, lambda pct, msg: reports.append((pct, msg)))

            self.assertEqual(count, 4)
            input_dir = root / "input"
            self.assertTrue(input_dir.is_dir())

            names = sorted(p.name for p in input_dir.iterdir())
            self.assertEqual(names, ["0001.jpg", "0002.png", "0003.jpg", "0004.jpg"])
            self.assertFalse((root / "escape.jpg").exists())

            with Image.open(input_dir / "0001.jpg") as im1:
                self.assertEqual(im1.mode, "RGB")
                self.assertEqual(im1.size, (2048, 1024))

            with Image.open(input_dir / "0002.png") as im2:
                self.assertEqual(im2.mode, "RGBA")
                self.assertEqual(im2.size, (400, 300))
                self.assertEqual(im2.getpixel((0, 0))[3], 128)

            with Image.open(input_dir / "0003.jpg") as im3:
                self.assertEqual(im3.mode, "RGB")
                self.assertEqual(im3.size, (256, 256))

            with Image.open(input_dir / "0004.jpg") as im4:
                self.assertEqual(im4.mode, "RGB")
                self.assertEqual(im4.size, (200, 150))

            cover_path = root / "cover.jpg"
            self.assertTrue(cover_path.is_file())
            with Image.open(cover_path) as cover:
                self.assertEqual(cover.format, "JPEG")
                self.assertEqual(cover.mode, "RGB")
                self.assertEqual(cover.size, (360, 180))

        self.assertEqual(len(reports), 4)
        for pct, msg in reports:
            self.assertIsInstance(pct, int)
            self.assertGreaterEqual(pct, 1)
            self.assertLessEqual(pct, 10)
            self.assertIsInstance(msg, str)
            self.assertTrue(msg.strip())
        self.assertEqual(reports[-1][0], 10)

    def test_first_photo_rgba_creates_rgb_cover(self) -> None:
        p1 = _encode_image("RGBA", (600, 300), (255, 0, 0, 100), "PNG")
        p2 = _encode_image("RGB", (200, 200), (0, 255, 0), "JPEG")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            count = photos.prepare([("a.png", p1), ("b.jpg", p2)], root, lambda *_: None)
            self.assertEqual(count, 2)
            self.assertTrue((root / "input" / "0001.png").is_file())
            with Image.open(root / "cover.jpg") as cover:
                self.assertEqual(cover.format, "JPEG")
                self.assertEqual(cover.mode, "RGB")
                self.assertEqual(cover.size, (360, 180))

    def test_exif_orientation_honored(self) -> None:
        img = Image.new("RGB", (300, 200), (20, 40, 60))
        exif = img.getexif()
        exif[0x0112] = 6  # Rotate 90 CW -> expected output 200x300
        p1 = io.BytesIO()
        img.save(p1, format="JPEG", exif=exif.tobytes())
        p1.seek(0)
        p2 = _encode_image("RGB", (200, 200), (80, 90, 100), "JPEG")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photos.prepare([("rot.jpg", p1), ("b.jpg", p2)], root, lambda *_: None)
            with Image.open(root / "input" / "0001.jpg") as out:
                self.assertEqual(out.size, (200, 300))

    def test_reject_count_outside_bounds_before_reading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                photos.prepare([], root, lambda *_: None)
            with self.assertRaises(ValueError):
                photos.prepare([("only.jpg", _UnreadStream())], root, lambda *_: None)  # type: ignore[list-item]
            too_many = [(f"{i}.jpg", _UnreadStream()) for i in range(51)]
            with self.assertRaises(ValueError):
                photos.prepare(too_many, root, lambda *_: None)  # type: ignore[arg-type]
            self.assertFalse((root / "input").exists())

    def test_reject_file_over_25_mib(self) -> None:
        oversized = io.BytesIO(b"\x00" * (photos.MAX_FILE_BYTES + 1))
        valid = _encode_image("RGB", (200, 200), (1, 2, 3), "JPEG")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                photos.prepare([("big.jpg", oversized), ("ok.jpg", valid)], Path(tmp), lambda *_: None)

    def test_reject_over_60mp(self) -> None:
        huge = _make_png_header_with_size(10000, 6001)  # 60.01 MP
        valid = _encode_image("RGB", (200, 200), (1, 2, 3), "JPEG")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                photos.prepare([("huge.png", huge), ("ok.jpg", valid)], Path(tmp), lambda *_: None)

    def test_reject_short_side_below_128(self) -> None:
        small = _encode_image("RGB", (127, 256), (10, 20, 30), "PNG")
        valid = _encode_image("RGB", (128, 128), (40, 50, 60), "PNG")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                photos.prepare([("small.png", small), ("ok.png", valid)], Path(tmp), lambda *_: None)

    def test_reject_unsupported_formats_and_animations(self) -> None:
        valid = _encode_image("RGB", (200, 200), (10, 20, 30), "JPEG")
        cases = [
            ("gif.gif", _encode_image("RGB", (200, 200), (1, 1, 1), "GIF")),
            ("bmp.bmp", _encode_image("RGB", (200, 200), (2, 2, 2), "BMP")),
            ("anim.webp", _make_animated_webp()),
            ("anim.png", _make_animated_png()),
            ("corrupt.jpg", io.BytesIO(b"not-an-image")),
            ("empty.jpg", io.BytesIO(b"")),
        ]
        for name, bad_stream in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                valid.seek(0)
                with self.assertRaises(ValueError):
                    photos.prepare([(name, bad_stream), ("ok.jpg", valid)], Path(tmp), lambda *_: None)

    def test_reject_byte_identical_duplicates(self) -> None:
        raw = _encode_image("RGB", (200, 200), (99, 88, 77), "JPEG").getvalue()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                photos.prepare(
                    [("a.jpg", io.BytesIO(raw)), ("b.jpg", io.BytesIO(raw))],
                    Path(tmp),
                    lambda *_: None,
                )
            self.assertIn("trùng lặp", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
