import unittest
import numpy as np
from evaluation.ops import face_coverage
from evaluation.ops import refine_boundaries


class PortableGeometry(unittest.TestCase):

    def test_fractional_bottom_right(self):
        self.assertEqual(
            face_coverage(np.ones((2, 2), bool), (0, 0, 2, 2), [0, 0, 1.1, 1.1]), 1.0
        )
        self.assertAlmostEqual(
            face_coverage(np.ones((2, 2), bool), (0, 0, 2, 2), [0, 0, 2.1, 2.1]), 4 / 9
        )

    def test_outside_crop_is_not_valid_coverage(self):
        self.assertEqual(
            face_coverage(np.ones((2, 2), bool), (2, 2, 4, 4), [0, 0, 4, 4]), 0.25
        )
        self.assertEqual(
            face_coverage(np.ones((2, 2), bool), (2, 2, 4, 4), [0, 0, 1, 1]), 0.0
        )

    def test_empty_face(self):
        self.assertEqual(
            face_coverage(np.ones((2, 2), bool), (0, 0, 2, 2), [1, 1, 1, 1]), 0.0
        )

    def test_packed_mask_population_counts(self):
        from evaluation.detection.initial import POPCOUNT

        self.assertEqual(POPCOUNT.dtype, np.uint8)
        np.testing.assert_array_equal(POPCOUNT, [bin(i).count("1") for i in range(256)])
