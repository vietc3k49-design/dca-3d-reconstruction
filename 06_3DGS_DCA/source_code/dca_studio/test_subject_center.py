"""Synthetic pinhole cameras and low-resolution masks, CPU only."""
import unittest

import numpy as np

from subject_center import focus, project


def camera(x, yaw=0.):
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    return b"test", R, np.array([x, 0., 0.]), [1280, 720, 960., 880., 620., 350.], 0


def silhouette(pose, xyz):
    u, v = project(pose, xyz)
    x, y = int(u * 320), int(v * 180)
    mask = np.zeros((180, 320), np.uint8)
    mask[y-4:y+5, x-6:x+7] = 255
    return mask


class CenterTests(unittest.TestCase):
    def test_projection(self):
        pose = camera(1.)
        np.testing.assert_allclose(project(pose, [2., -.5, 4.]), [860 / 1280, 240 / 720])
        self.assertIsNone(project(pose, [1., 0., -1.]))
        self.assertIsNone(project(pose, [2., 0., 0.]))
        self.assertGreater(project(pose, [4., 0., 1.])[0], 1.)

    def test_rotated_cameras_outliers_and_missing_masks(self):
        target = np.array([.35, -.26, 4.])
        poses = [camera(x, x * .2) for x in np.linspace(-2., 2., 10)]
        masks = [silhouette(pose, target) for pose in poses]
        masks[1] = None
        masks[4][:] = 0
        masks[6] = silhouette(poses[6], [-1., .8, 5.])
        masks[8] = silhouette(poses[8], [.8, -.9, 3.])
        np.testing.assert_allclose(focus(poses, masks), target, atol=.025)

    def test_point_prioritizes_selected_first_component(self):
        poses = [camera(x) for x in np.linspace(-1., 1., 8)]
        a, b = [-.5, -.4, 4.], [.5, .4, 4.]
        masks = [silhouette(pose, a if i in (0, 3, 7) else b) for i, pose in enumerate(poses)]
        np.testing.assert_allclose(focus(poses, masks), b, atol=.04)
        u, v = project(poses[0], a)
        np.testing.assert_allclose(focus(poses, masks, [u + .015, v]), a, atol=.04)

    def test_insufficient_or_parallel_rays(self):
        poses = [camera(-1.), camera(1.)]
        mask = silhouette(poses[0], [0., 0., 3.])
        self.assertIsNone(focus(poses, [mask, None]))
        self.assertIsNone(focus(poses, [mask, mask]))
        second = silhouette(poses[1], [0., 0., 3.])
        self.assertIsNone(focus([poses[0], poses[0]], [mask, second]))
        self.assertIsNone(focus(poses, [second, mask]))
        self.assertIsNone(focus([], []))


if __name__ == "__main__":
    unittest.main()
