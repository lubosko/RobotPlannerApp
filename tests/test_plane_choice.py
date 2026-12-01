"""The support plane comes from the drawn region when it is clearly calmer.

On 2026-10-22, with the camera 19.4 cm above the plate, the plane of the
grown window took in the plate's raised frame, its noise rose to 4.4 mm and
the foreground threshold to 13 mm: the 9 mm disc of each chip vanished and
only its boss was detected.
"""

import json
import shutil
import unittest
from pathlib import Path

import numpy as np

from robot_planner.rgbd import detect_parts, foreground_map
from tests.test_region_by_centre import (
    CALIBRATION,
    HEIGHT,
    PLANE_MM,
    REGION,
    REGION_X0,
    REGION_X1,
    REGION_Y0,
    REGION_Y1,
    ROOT,
    WIDTH,
    write_bundle,
)

SCRATCH = ROOT / "tmp" / "test_plane_choice"
CHIPS = ROOT / "recordings" / "chips_debug" / "1b6d9132ac9e45f68f8ef710fea1c801.rgbd"
CHIPS_REGION = [0.2708, 0.3355, 0.6306, 0.6617]


class PlaneChoiceTests(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)

    def test_a_rough_surrounding_hands_the_plane_to_the_region(self):
        # Flat plate inside the region, a rough frame 0 to 12 mm higher
        # around it: the grown window's plane is noisy, the region's is not.
        rng = np.random.default_rng(3)
        depth = (PLANE_MM - rng.integers(0, 12, (HEIGHT, WIDTH))).astype(np.uint16)
        depth[REGION_Y0:REGION_Y1, REGION_X0:REGION_X1] = PLANE_MM
        write_bundle(SCRATCH, depth)
        mapping = foreground_map(SCRATCH, REGION, margin_mm=60.0)
        self.assertEqual(mapping["plane_region"], "region")
        self.assertTrue(mapping["plane_fallback"])
        self.assertLess(mapping["noise_m"], 0.001)

    def test_a_flat_surrounding_keeps_the_grown_plane(self):
        write_bundle(SCRATCH, np.full((HEIGHT, WIDTH), PLANE_MM, dtype=np.uint16))
        mapping = foreground_map(SCRATCH, REGION, margin_mm=60.0)
        self.assertEqual(mapping["plane_region"], "grown")
        self.assertFalse(mapping["plane_fallback"])

    @unittest.skipUnless(CHIPS.is_dir(), "chips capture not on this PC")
    def test_the_chips_are_measured_whole(self):
        result = detect_parts(CHIPS, CALIBRATION, CHIPS_REGION)
        self.assertEqual(result["plane_region"], "region")
        whole = [
            candidate for candidate in result["candidates"]
            if candidate["footprint_m"][1] > 0.027
        ]
        # Three good chips of 30 mm; the fourth is a different (NG) part.
        self.assertEqual(len(whole), 3)
        for candidate in whole:
            self.assertAlmostEqual(candidate["footprint_m"][0], 0.030, delta=0.0015)
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
