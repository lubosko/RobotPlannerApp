# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from rp_driver_kit import align_depth_to_color, reduce_depth_median, reduce_depth_median_float32
from tests.assertions import assert_array_equal


class DepthTests(unittest.TestCase):
    def test_uint16_lower_median_and_missing(self):
        frames = [np.array([[0, 1, 65535], [10, 0, 2]], np.uint16),
                  np.array([[4, 9, 65534], [20, 0, 4]], np.uint16)]
        assert_array_equal(reduce_depth_median(frames, 2), [[0, 1, 65534], [10, 0, 2]])
        self.assertEqual(reduce_depth_median(frames, 1).dtype, np.uint16)
        for values, minimum in (([], 1), (frames, 0), (frames, 3), ([frames[0], np.ones((2, 2))], 1)):
            with self.assertRaises(ValueError):
                reduce_depth_median(values, minimum)

    def test_float32_lower_median_and_nan(self):
        frames = [np.array([[0, 1.5, np.nan, 4]], np.float32),
                  np.array([[5, 2.5, 0, 8]], np.float32)]
        result = reduce_depth_median_float32(frames, 2)
        assert_array_equal(result, [[np.nan, 1.5, np.nan, 4]])
        self.assertEqual(result.dtype, np.float32)
        for value in (-1, np.inf):
            with self.assertRaises(ValueError):
                reduce_depth_median_float32([np.array([[value]], np.float32)], 1)

    def test_plane_box_identity_and_known_shift(self):
        depth = np.full((20, 30), 1000, np.float32)
        depth[5:10, 10:15] = 500
        intrinsic = {"width": 30, "height": 20, "fx": 100, "fy": 100, "cx": 14.5, "cy": 9.5}
        aligned = align_depth_to_color(depth, intrinsic, intrinsic, np.eye(3), [0, 0, 0], (30, 20))
        assert_array_equal(aligned, depth)
        shifted = align_depth_to_color(depth, intrinsic, intrinsic, np.eye(3), [10, 0, 0], (30, 20))
        # 100 * 10 / 500 = 2 pixels for the box, 1 pixel for the plane.
        assert_array_equal(shifted[5:10, 12:17], 500)
        assert_array_equal(np.argwhere(shifted == 500), np.argwhere(depth == 500) + [0, 2])
        self.assertTrue(np.isnan(shifted[:, 0]).all())
        self.assertEqual(shifted[6, 16], 500)  # Box wins the collision with the plane.

    def test_scaled_depth_and_points_behind_camera(self):
        intrinsic = {"width": 2, "height": 1, "fx": 1, "fy": 1, "cx": 0, "cy": 0}
        depth = np.array([[2000, 0]], np.uint16)
        aligned = align_depth_to_color(depth, intrinsic, intrinsic, np.eye(3), [0, 0, 0], (2, 1), scale_mm=0.5)
        assert_array_equal(aligned, [[1000, np.nan]])
        self.assertTrue(np.isnan(align_depth_to_color(depth, intrinsic, intrinsic, np.eye(3), [0, 0, -3000], (2, 1))).all())
        with self.assertRaises(ValueError):
            align_depth_to_color(depth, intrinsic, intrinsic, np.zeros((3, 3)), [0, 0, 0], (2, 1))
