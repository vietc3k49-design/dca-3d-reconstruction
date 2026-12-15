"""Check exact crop translations and shared-camera handling with CPU fixtures."""
import struct
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from dca_studio.subject_crop import crop_scene


class CropTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.scene = Path(temp.name)
        self.images = self.scene / "images"
        self.images.mkdir()
        self.model = self.scene / "sparse/0"
        self.model.mkdir(parents=True)
        camera = struct.pack("<QiiQQ4d", 1, 42, 1, 200, 100, 210., 220., 100.25, 50.25)
        (self.model / "cameras.bin").write_bytes(camera)
        views = bytearray(struct.pack("<Q", 3))
        self.boxes = [(90, 40, 110, 60), (0, 44, 10, 54), (0, 0, 200, 100)]
        for i, box in enumerate(self.boxes, 1):
            name = f"{i}.png"
            image = Image.new("RGBA", (200, 100))
            image.paste((99, 87, 67, 255), box)
            image.save(self.images / name)
            views.extend(struct.pack("<i7di", i, 1., 0., 0., 0., .25, .5, i, 42))
            views.extend(name.encode() + b"\0")
            views.extend(struct.pack("<Qddqddq", 2, 92.375, 44.75, 71, 5., 6., -1))
        (self.model / "images.bin").write_bytes(views)
        (self.model / "points3D.bin").write_bytes(b"tracks remain unchanged")

    def snapshot(self):
        return {p: p.read_bytes() for p in self.scene.rglob("*") if p.is_file()}

    def test_shift_and_padding(self):
        self.assertEqual(crop_scene(self.scene), 2)
        raw = (self.model / "cameras.bin").read_bytes()
        self.assertEqual(struct.unpack_from("<Q", raw)[0], 3)
        cams = {cam: params for cam, *params in struct.iter_unpack("<iiQQ4d", raw[8:])}
        self.assertEqual(len(cams), 3)
        self.assertIn(42, cams)
        views = (self.model / "images.bin").read_bytes()
        pos = 8
        used = set()
        for i, box in enumerate(self.boxes, 1):
            cam = struct.unpack_from("<i7di", views, pos)[-1]
            self.assertNotIn(cam, used)
            used.add(cam)
            self.assertEqual(views[pos:pos+60], struct.pack("<i7d", i, 1., 0., 0., 0., .25, .5, i))
            pos += 64
            self.assertEqual(views[pos:pos+6], f"{i}.png\0".encode())
            pos += 6
            model, w, h, fx, fy, cx, cy = cams[cam]
            self.assertEqual((model, fx, fy), (1, 210., 220.))
            dx, dy = 100.25 - cx, 50.25 - cy
            self.assertEqual((dx, dy), (int(dx), int(dy)))
            self.assertEqual(struct.unpack_from("<Qddqddq", views, pos),
                             (2, 92.375-dx, 44.75-dy, 71, 5.-dx, 6.-dy, -1))
            pos += 56
            with Image.open(self.images / f"{i}.png") as image:
                self.assertEqual(image.size, (w, h))
                x, y, r, b = box
                self.assertEqual(image.getchannel("A").getbbox(), (x-dx, y-dy, r-dx, b-dy))
                if i < 3:
                    self.assertEqual(w, h)
                    self.assertTrue(all(.25*w <= v <= .75*w for v in (cx, cy)))
                    self.assertEqual(image.getpixel((0, 0)), (0, 0, 0, 0))
            if i == 1:
                self.assertEqual((w, dx, dy), (28, 86, 36))
            elif i == 2:
                self.assertLessEqual(dx, -2)
            else:
                self.assertEqual((w, h, dx, dy), (200, 100, 0, 0))
        self.assertEqual(pos, len(views))
        self.assertEqual((self.model / "points3D.bin").read_bytes(), b"tracks remain unchanged")
        before = self.snapshot()
        self.assertEqual(crop_scene(self.scene), 0)
        self.assertEqual(before, self.snapshot())

    def test_late_invalid_image_does_not_publish(self):
        Image.new("RGB", (200, 100)).save(self.images / "3.png")
        before = self.snapshot()
        with self.assertRaises(ValueError):
            crop_scene(self.scene)
        self.assertEqual(before, self.snapshot())


if __name__ == "__main__":
    unittest.main()
