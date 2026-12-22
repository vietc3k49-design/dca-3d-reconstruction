"""CPU-only checks. Run python -m unittest dca_studio.viewer.test_export."""
import base64
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dca_studio.export import export


class ExportTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        sparse = self.root / "scene/sparse/0"
        sparse.mkdir(parents=True)
        (sparse / "cameras.bin").write_bytes(
            struct.pack("<QiiQQ4d", 1, 3, 1, 800, 600, 480, 481, 395, 308))
        with (sparse / "images.bin").open("wb") as f:
            f.write(struct.pack("<Q", 2))
            for i in range(2):
                f.write(struct.pack("<i7di", 10 + i, 1, 0, 0, 0, i, 0, 0, 3))
                f.write(f"photo-{i}</script>.png".encode() + b"\0")
                f.write(struct.pack("<Q", 0))

    def cloud(self, degree):
        names = ["x", "y", "z", "opacity"]
        stride = (degree + 1)**2 - 1
        for key, n in (("f_dc", 3), ("f_rest", stride*3), ("scale", 3), ("rot", 4)):
            names.extend(f"{key}_{i}" for i in range(n))
        dtype = np.dtype([(name, "<f4") for name in sorted(names)])
        data = np.zeros(2, dtype=dtype)
        data["z"] = 4
        data["x"] = [0., 1.]
        data["opacity"] = [0., 2.]
        data["rot_0"] = 1
        data["f_rest_0"] = 1
        data[f"f_rest_{stride}"] = -1
        header = "ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
        header += "".join(f"property float {name}\n" for name in dtype.names)
        (self.root / "model.ply").write_bytes((header + "end_header\n").encode() + data.tobytes())

    def test_sh1_and_sh2(self):
        for degree in [1, 2]:
            with self.subTest(degree=degree):
                self.cloud(degree)
                export(self.root)
                raw = (self.root / "model.splat").read_bytes()
                self.assertEqual(len(raw), 64)
                # The more opaque sample comes first, still in world coordinates.
                self.assertEqual(struct.unpack("<3f", raw[:12]), (1., 0., 4.))
                self.assertEqual(raw[24:32], bytes([128, 128, 128, 225, 255, 128, 128, 128]))
                html = (self.root / "viewer.html").read_text(encoding="utf-8")
                self.assertNotIn("photo-0", html)
                self.assertNotIn("/*SCENE*/", html)
                self.assertIn("webgl2", html)

                def value(name):
                    return json.loads(html.split(f"const {name} = ", 1)[1].split(";", 1)[0])
                scene = value("SCENE_META")
                self.assertEqual(scene["shDegree"], degree)
                self.assertEqual(len(scene["cameras"]), 2)
                self.assertEqual(scene["cameras"][0]["dist"], 1)
                self.assertEqual(scene["cameras"][0]["lens"], [800, 600, 480, 481, 395, 308])
                self.assertEqual(base64.b64decode(value("B64_SH1"))[:3], bytes([127, 129, 0]))
                self.assertEqual(len(base64.b64decode(value("B64_SH2"))), 30 if degree == 2 else 0)

    def test_truncated_model(self):
        self.cloud(1)
        path = self.root / "model.ply"
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            export(self.root)
        self.assertFalse((self.root / "viewer.html").exists())
