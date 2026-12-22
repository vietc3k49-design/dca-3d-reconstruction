from unittest import TestCase
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from subject_template import detect, _match


class TemplateTests(TestCase):
    def setUp(self):
        self.rgb = np.full((160,160,3),220,'uint8')
        self.mask = cv.circle(np.zeros((160,160),'uint8'),(80,80),25,255,-1)
        self.rgb[self.mask>0] = 30
        self.poses = [(b'x',np.eye(3),np.array([x,0.,-5.]),
                       [160,160,140,140,80,80],0) for x in (-.2,0.,.2)]

    def test_one_seed_and_alpha(self):
        grab = Mock(return_value=self.mask.copy())
        inputs = [(self.rgb,None),(self.rgb,None),(None,self.mask)]
        with patch('subject_template.thumbnail',side_effect=lambda i: inputs[i]), \
             patch('subject_template.focus',return_value=np.zeros(3)):
            masks, originals, stats = detect(self.poses,range(3),grab)
        self.assertEqual(grab.call_count,1)
        self.assertEqual(stats['mask_fallbacks'],0)
        self.assertIsNotNone(stats['mask_next_ms'])
        self.assertEqual(originals,[False,False,True])
        np.testing.assert_array_equal(masks[2],self.mask)
        self.assertEqual(masks[1][80,80],255)
        self.assertEqual(masks[1][0,0],0)

    def test_missing_depth(self):
        grab = Mock(return_value=self.mask.copy())
        with patch('subject_template.thumbnail',return_value=(self.rgb,None)):
            _,_,stats = detect(self.poses,range(3),grab)
        self.assertEqual(stats['mask_fallbacks'],2)
        self.assertEqual(grab.call_count,3)

    def test_invalid_match(self):
        for size in ((0,20),(300,300),(40,50)):
            self.assertIsNone(_match(np.zeros_like(self.rgb),(.5,.5),self.mask,size,90))
