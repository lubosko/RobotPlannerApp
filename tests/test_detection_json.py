"""The detection result is sent as JSON by the teaching detect endpoint.

On 2026-10-20 the trial detection of the region picker (T-046) answered
Internal Server Error, because ``clipped`` of each candidate was a numpy bool.
"""

import json
import shutil
import unittest

import numpy as np

from robot_planner.rgbd import detect_parts
from tests.test_region_by_centre import (
    CALIBRATION,
    HEIGHT,
    PLANE_MM,
    REGION,
    ROOT,
    WIDTH,
    rectangle,
    write_bundle,
)

SCRATCH = ROOT / "tmp" / "test_detection_json"


class DetectionJsonTests(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)

    def test_a_result_with_candidates_is_plain_json(self):
        depth = np.full((HEIGHT, WIDTH), PLANE_MM, dtype=np.uint16)
        rectangle(depth, (320.0, 180.0), 40.0, 40.0, 0.0)
        write_bundle(SCRATCH, depth)
        result = detect_parts(SCRATCH, CALIBRATION, REGION)
        self.assertEqual(len(result["candidates"]), 1)
        self.assertIs(type(result["candidates"][0]["clipped"]), bool)
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
