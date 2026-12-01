"""T-115: the box floor is a plane, so a floor tilted in the base frame is not a part.

On the cell on 2026-12-01 the box floor rose 7 mm across the region in the
robot base frame, and the first preview chose an empty spot of the floor.
"""

import math
import shutil
import unittest

import numpy as np

from robot_planner.bin_picking import detect_bin_parts
from tests import test_bin_picking as scenes

# 2 degrees: about 13 mm across the synthetic field of view.
SLOPE = math.tan(math.radians(2.0))


def tilted_floor():
    def surface(xd, yd):
        # z = SLOPE * (x - ORIGIN_X) on the ray x = ORIGIN_X + xd * (CAMERA - z).
        return SLOPE * xd * scenes.CAMERA_MM / (1.0 + SLOPE * xd)

    return surface


class TiltedFloorTests(unittest.TestCase):
    setUp = scenes.SyntheticSceneTests.setUp
    bundle = scenes.SyntheticSceneTests.bundle
    detect = scenes.SyntheticSceneTests.detect

    def test_a_bare_tilted_floor_gives_no_spot(self):
        depth = scenes.render([tilted_floor()])
        for params in (None, {"inner_rise_max_mm": 12}):
            result = self.detect("bare", depth, params=params)
            self.assertEqual(result["candidates"], [], params)

    def test_a_flat_part_on_a_tilted_floor_is_the_only_spot(self):
        centre = (scenes.ORIGIN_X_MM, scenes.ORIGIN_Y_MM)
        depth = scenes.render([tilted_floor(), scenes._disc(centre)])
        result = self.detect("part", depth)
        self.assertEqual(len(result["candidates"]), 1)
        x, y, z = (value * 1000.0 for value in result["candidates"][0]["position_base_m"])
        self.assertLess(math.hypot(x - centre[0], y - centre[1]), 1.5)
        self.assertAlmostEqual(z, scenes.DISC_TOP_MM, delta=0.6)
        # The height above the floor is measured at the part, not from the
        # lowest corner of the region.
        self.assertAlmostEqual(result["candidates"][0]["dimensions_m"][2] * 1000.0, scenes.DISC_TOP_MM, delta=1.0)


if __name__ == "__main__":
    unittest.main()
