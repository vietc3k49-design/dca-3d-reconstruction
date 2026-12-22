"""Regression tests for centered, non-neural segmentation."""
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
from PIL import Image

from subject import isolate
from subject_hull import hull_masks


class HullTests(unittest.TestCase):
    def setUp(self):
        self.poses = [(f'{i:04}.jpg'.encode(), np.eye(3), np.array([0.,0.,-4.]),
                       [160,160,140,140,80,80], 0) for i in range(1,6)]

    def test_reject_single_view_spur(self):
        masks = [cv.circle(np.zeros((160,160),'uint8'), (80,80), 25, 255,-1)
                 for _ in self.poses]
        masks[0][75:85,90:130] = 255
        result = hull_masks(self.poses, masks, np.zeros(3))
        self.assertEqual(result[0][80,122],0)
        self.assertEqual(result[0][80,80],255)
        self.assertIs(hull_masks(self.poses,masks,None),masks)
        short = masks[:3]
        self.assertIs(hull_masks(self.poses[:3],short,np.zeros(3)),short)

    def test_no_model_and_existing_alpha(self):
        with TemporaryDirectory() as temp, patch.dict('sys.modules', {'saliency':None}), \
             patch('subject._poses',return_value=self.poses), \
             patch('subject.filter_cloud',return_value=(12,100)), \
             patch('subject_crop.crop_scene',return_value=0):
            root = Path(temp)
            folder = root/'scene/images'
            folder.mkdir(parents=True)
            image = np.full((160,160,3),235,'uint8')
            cv.circle(image,(80,80),25,(50,65,80),-1)
            for pose in self.poses[:-1]:
                Image.fromarray(image).save(folder/pose[0].decode())
            self.poses[-1] = (b'0005.png',*self.poses[-1][1:])
            rgba = np.dstack((image,(image[:,:,0]<100).astype('uint8')*255))
            Image.fromarray(rgba).save(folder/'0005.png')
            result = isolate(root,None,lambda *_:None,fast=True)
            self.assertEqual(result['masked'],5)
            with Image.open(folder/'0005.png') as im:
                np.testing.assert_array_equal(rgba,np.array(im))
            with Image.open(folder/'0001.png') as im:
                self.assertEqual(im.getpixel((80,80))[3],255)
                self.assertEqual(im.getpixel((0,0)),(0,0,0,0))
