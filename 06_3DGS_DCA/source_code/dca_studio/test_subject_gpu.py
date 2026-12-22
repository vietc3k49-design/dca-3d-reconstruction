from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import subject_gpu
from subject import isolate


class StudioGPUTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        folder = self.root / "scene/images"
        folder.mkdir(parents=True)
        self.files = [folder / "0001.png", folder / "0002.png", folder / "0003.png"]
        a = np.full((160, 160, 3), 235, "uint8")
        a[48:112, 48:112] = 35
        for path in self.files[:2]:
            Image.fromarray(a).save(path)
        self.alpha = np.dstack((a, (a[:, :, 0] < 50).astype("uint8") * 255))
        Image.fromarray(self.alpha).save(self.files[2])
        self.poses = [
            (
                f.name.encode(),
                np.eye(3),
                np.array([float(i), 0.0, -4.0]),
                [160, 160, 140, 140, 80, 80],
                0,
            )
            for i, f in enumerate(self.files)
        ]
        for key, value in [
            ("subject._poses", self.poses),
            ("subject.filter_cloud", (3, 6)),
            ("subject_crop.crop_scene", 2),
        ]:
            ctx = patch(key, return_value=value)
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_mixed_alpha_and_gpu(self):
        backend = Mock()
        mask = np.zeros((40, 40), "uint8")
        mask[12:28, 12:28] = 255
        backend.predict.return_value = [mask, mask]
        with patch("subject_gpu._initialize", return_value=(backend, None, 3.2)):
            result = isolate(self.root, None, lambda *_: None, gpu=True)
        self.assertEqual(backend.predict.call_args.args[3], 288)
        self.assertEqual(len(backend.predict.call_args.args[1]), 2)
        self.assertTrue(backend.predict.call_args.kwargs["validate"])
        self.assertEqual(result["segmentation"], "gpu288")
        self.assertEqual(result["mask_gpu_count"], 2)
        with Image.open(self.files[2]) as im:
            np.testing.assert_array_equal(np.asarray(im), self.alpha)
        with Image.open(self.files[0]) as im:
            self.assertEqual(im.getpixel((80, 80))[3], 255)
            self.assertEqual(im.getpixel((0, 0)), (0, 0, 0, 0))

    def test_clipped_or_missing_gpu_fallback(self):
        masks = [self.alpha[:, :, 3]] * 3
        with (
            patch("subject_gpu.detect_gpu", side_effect=ValueError("clipped")),
            patch(
                "subject._detect",
                return_value=(masks, masks, [False, False, True], None, None),
            ) as cpu,
        ):
            result = isolate(self.root, None, lambda *_: None, gpu=True)
        cpu.assert_called_once()
        self.assertEqual(result["segmentation"], "grabcut")
        self.assertIn("clipped", result["gpu_fallback"])
        self.assertNotIn("mask_compute_ms", result)

    def test_preserve_existing_alpha(self):
        backend = Mock()
        with patch("subject_gpu._initialize", return_value=(backend, None, 0)):
            masks, originals, stats = subject_gpu.detect_gpu(
                self.poses[-1:], self.files[-1:]
            )
        backend.predict.assert_not_called()
        self.assertEqual(stats["mask_gpu_count"], 0)
        self.assertEqual(originals, [True])
