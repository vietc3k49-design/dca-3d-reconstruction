"""CPU fixtures for sparse COLMAP foreground filtering."""
import struct
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from dca_studio.subject_cloud import filter_cloud


VIEWS = (3, 8, 17)


def images(filtered=False):
    data = bytearray(struct.pack("<Q", len(VIEWS)))
    for view in VIEWS:
        data.extend(struct.pack("<i7di", view, 1., 0., 0., 0., 0., 0., 0., 42))
        ext = "png" if filtered else "jpg"
        data.extend(f"{view}.{ext}\0".encode())
        data.extend(struct.pack("<Q", 4))
        for j, pid in enumerate((71, 98 if view != 17 else -1, 2 if view == 3 else -1, -1)):
            data.extend(struct.pack("<ddq", j + .9, .5, -1 if filtered and j else pid))
    return data


def point(pid, count, j):
    head = struct.pack("<Q3d3BdQ", pid, 1., 2., 3., 52, 120, 202, .7, count)
    return head + b"".join(struct.pack("<II", view, j) for view in VIEWS[:count])


class SubjectCloudTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.scene = Path(tmp.name)
        self.model = self.scene / "sparse/0"
        self.model.mkdir(parents=True)
        (self.scene / "images").mkdir()
        self.cameras = self.model / "cameras.bin"
        self.images = self.model / "images.bin"
        self.points = self.model / "points3D.bin"
        self.cameras.write_bytes(struct.pack("<QiiQQ4d", 1, 42, 1, 4, 1, 3., 3., 2., .5))
        self.images.write_bytes(images())
        self.points.write_bytes(struct.pack("<Q", 3) + point(98, 2, 1)
                                + point(71, 3, 0) + point(2, 1, 2))
        for view in VIEWS:
            image = Image.new("RGBA", (4, 1))
            # Point 71 gets 2/3 votes, 98 gets a tie, 2 has only one view.
            for j, value in enumerate([128 if view != 17 else 127,
                                       255 if view == 3 else 0, 255, 0]):
                image.putpixel((j, 0), (0, 0, 0, value))
            image.save(self.scene / "images" / f"{view}.png")

    def test_filter_and_repeat(self):
        cameras = self.cameras.read_bytes()
        self.assertEqual(filter_cloud(self.scene), (1, 3))
        self.assertEqual(self.cameras.read_bytes(), cameras)
        self.assertEqual(self.images.read_bytes(), images(filtered=True))
        self.assertEqual(self.points.read_bytes(), struct.pack("<Q", 1) + point(71, 3, 0))
        self.assertEqual(filter_cloud(self.scene), (1, 1))

    def assert_unmodified(self, error):
        before = {f: f.read_bytes() for f in self.model.iterdir()}
        with self.assertRaises(error):
            filter_cloud(self.scene)
        self.assertEqual(before, {f: f.read_bytes() for f in self.model.iterdir()})

    def test_two_hits_in_one_view_cannot_break_a_tie(self):
        # Add a second foreground feature for point 98 in view 3. It still
        # has no foreground support in view 8 so both references must clear.
        raw = self.images.read_bytes()
        data = bytearray(raw)
        start = raw.index(b"3.jpg\0") + 6 + 8
        struct.pack_into("<q", data, start + 3 * 24 + 16, 98)
        self.images.write_bytes(data)
        path = self.scene / "images/3.png"
        with Image.open(path) as source:
            image = source.copy()
        image.putpixel((3, 0), (0, 0, 0, 255))
        image.save(path)
        track = point(98, 2, 1)[:-24] + struct.pack("<Q", 3)
        track += struct.pack("<6I", 3, 1, 8, 1, 3, 3)
        self.points.write_bytes(struct.pack("<Q", 3) + track + point(71, 3, 0) + point(2, 1, 2))
        self.assertEqual(filter_cloud(self.scene), (1, 3))
        self.assertEqual(self.images.read_bytes(), images(filtered=True))

    def test_no_support(self):
        Image.new("RGBA", (4, 1)).save(self.scene / "images/3.png")
        self.assert_unmodified(RuntimeError)

    def test_missing_alpha(self):
        Image.new("RGB", (4, 1)).save(self.scene / "images/8.png")
        self.assert_unmodified(ValueError)

    def test_track_mismatch(self):
        self.points.write_bytes(self.points.read_bytes()[:-4] + struct.pack("<I", 1))
        self.assert_unmodified(ValueError)


if __name__ == "__main__":
    unittest.main()
