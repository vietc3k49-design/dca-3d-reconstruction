import itertools
import unittest

import cv2
import numpy as np

from pairing import candidate_pairs


class PairSelectionTests(unittest.TestCase):
    def setUp(self):
        self.images = [(99 - i, f"{i:04}.jpg") for i in range(12)]
        self.desc = {i: np.full((8, 128), i, np.float32) for i, _ in self.images}

    def test_small_or_missing_descriptors(self):
        for images, desc in [(self.images[:7], self.desc), (self.images, {})]:
            self.assertEqual(candidate_pairs(images, desc),
                             list(itertools.combinations([b for _, b in images], 2)))

    def test_neighbors_include_wraparound(self):
        for size in (12, 34, 36):
            images = [(size-i, str(i)) for i in range(size)]
            desc = {i: self.desc[99] for i, _ in images}
            pairs = candidate_pairs(images, desc)
            self.assertEqual(len(set(pairs)), size*3)
            self.assertIn(('0', str(size-1)), pairs)
            self.assertNotIn(('0', '5'), pairs)

    def test_visual_match_survives_out_of_order_ids(self):
        a = np.eye(8,128,dtype=np.float32)
        self.desc[99] = self.desc[93] = a
        previous = cv2.getNumThreads()
        self.assertIn(('0000.jpg','0006.jpg'), candidate_pairs(self.images,self.desc))
        self.assertEqual(cv2.getNumThreads(),previous)
