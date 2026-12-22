import unittest
import numpy as np
import cv2 as cv

from subject import _component, _refine, _grab, _detail, _hist
from export import _cameras


class SubjectTests(unittest.TestCase):
    def test_two_objects(self):
        p = np.zeros((150,200), 'uint8')
        p[30:110,80:120] = 255
        p[30:110,145:185] = 255
        auto = _component(p, (.5,.5))
        clicked = _component(p, (.8,.5), True)
        self.assertEqual((auto[70,100],auto[70,160]),(255,0))
        self.assertEqual((clicked[70,100],clicked[70,160]),(0,255))
        self.assertIsNone(_component(p, (.1,.1), True))
        self.assertIsNone(_component(p*0, (.1,.1)))
        rgb = np.zeros((150,200,3), 'uint8')
        rgb[:,140:] = 200
        self.assertEqual(_hist(rgb, clicked>0).sum(), 1.)

    def test_grabcut_without_model(self):
        a = np.full((160,200,4),240,'uint8')
        cv.circle(a,(100,80),35,(40,80,120,255),-1)
        m = _grab(a[:,:,:3], (.5,.5))
        self.assertIsNotNone(m)
        alpha = _detail(a, m, (.5,.5), None)
        self.assertGreater(alpha[80,100],250)
        self.assertEqual(alpha[10,100],0)
        self.assertTrue((abs(alpha.mean()/255 - np.pi*35**2/(160*200))) < .02)

    def test_full_patch(self):
        self.assertTrue((_refine(np.zeros((50,50,3),'uint8'),
                                  np.full((50,50),255,'uint8')) == 255).all())

    def test_orbit(self):
        lens = [700,600,850,850,363,298]
        poses = [(b'a', np.eye(3), np.array([0.,0.,-4]), lens, 100),
                 (b'b', np.eye(3), np.array([.2,.1,-4]), lens, 99)]
        rng = np.random.default_rng(42)
        xyz = rng.uniform(-.5,.5,(2000,3)) + [.3,.1,1.]
        xyz[-1] = 1e5
        basis, origin, unit, cams, _ = _cameras(poses,xyz,np.ones(len(xyz)),True)
        np.testing.assert_allclose(origin,[.3,.1,1.],atol=.02)
        np.testing.assert_allclose(basis@basis.T,np.eye(3),atol=1e-8)
        for cam, pose in zip(cams,poses):
            self.assertEqual(cam['target'],[0,0,0])
            self.assertEqual(cam['lens'][4:],[350,300])
            self.assertAlmostEqual(cam['dist']/unit,np.linalg.norm(pose[2]-origin))

