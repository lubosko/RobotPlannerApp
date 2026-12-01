"""Check the laser line detector on the first real photos of the cell.

The photos are screenshots of the camera page from 2026-11-26, downscaled from
1280 px, so the stripe is thinner than in a real capture.  They live outside
the repository (``tests/data`` is ignored); every test skips with a clear reason
when a file is missing.  The reference positions come from the task card
T-103, measured on the same photos.

Run with::

    .venv\\Scripts\\python.exe -m unittest tests.test_laser_line_real -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT))

from robot_planner import laser_line

FIXTURE_DIRECTORY = REPOSITORY_ROOT / "tests" / "data" / "laser_real"

# Public keys of the T-100 result; T-101 depends on exactly these.
RESULT_KEYS = {
    "found",
    "orientation",
    "points_px",
    "peak",
    "width_px",
    "scanlines",
    "valid",
    "second_line_fraction",
    "error",
}

TAGS = "inspect_a_tags.png"
GRID_SMALL = "inspect_a_grid_small.png"
GRID_WIDE = "inspect_a_grid_wide.png"


def load_image(testcase, name):
    """Read one fixture, or skip the test when it is not on this machine."""

    path = FIXTURE_DIRECTORY / name
    if not path.is_file():
        testcase.skipTest(f"real capture fixture is missing: {path}")
    return np.asarray(Image.open(path).convert("RGB"))


def reference_u(name, rows):
    """Reference image column of the stripe on row ``rows``.

    The card gives the line through two points per photo.  The tags line is
    faint above v = 75 and below v = 510, the grid_small line is measured from
    v = 0 to v = 405, and the grid_wide line from v = 45 to v = 300 with the
    plate below the grid at about u = 349.8.
    """

    rows = np.atleast_1d(np.asarray(rows, dtype=np.float64))
    if name == TAGS:
        return 510.7 + (503.0 - 510.7) * (rows - 80.0) / (500.0 - 80.0)
    if name == GRID_SMALL:
        return 297.2 + (289.7 - 297.2) * rows / 405.0
    slope = (350.1 - 347.2) / (300.0 - 45.0)
    return np.where(
        rows > 300.0,
        349.8,
        np.where(rows < 45.0, 347.2, 347.2 + slope * (rows - 45.0)),
    )


class LaserLineRealImageTests(unittest.TestCase):
    def detect(self, name):
        image = load_image(self, name)
        result = laser_line.detect_line(image)

        # The detector runs in auto mode, so the orientation is its decision:
        # on all three photos the stripe is roughly vertical.
        self.assertEqual(result["orientation"], "vertical")
        self.assertTrue(result["found"])
        self.assertIsNone(result["error"])
        self.assertLess(result["second_line_fraction"], 0.05)
        self.assertEqual(set(result), RESULT_KEYS)
        points = result["points_px"]
        self.assertEqual(points.dtype, np.float64)
        self.assertEqual(points.shape[1], 2)
        self.assertEqual(result["valid"], points.shape[0])
        self.assertEqual(result["peak"].shape[0], points.shape[0])
        self.assertEqual(result["scanlines"], image.shape[0])
        return result

    def assert_agreement(self, name, result, first_row, last_row):
        points = result["points_px"]
        rows = points[:, 1]
        columns = points[:, 0]
        residual = np.abs(columns - reference_u(name, rows))

        inside = (rows >= first_row) & (rows <= last_row)
        self.assertGreater(int(np.count_nonzero(inside)), 150)
        tolerance = 2.0 if name == TAGS else 1.5
        share = float(np.mean(residual[inside] <= tolerance))
        self.assertGreaterEqual(
            share,
            0.85,
            f"only {share:.3f} of the points are within {tolerance} px",
        )
        if name != TAGS:
            # The card requires every point on the grid photos to stay within
            # 4 px of the reference, including the rows outside the measured
            # span (the line runs on to the image border).
            self.assertLessEqual(float(np.max(residual)), 4.0)

    def test_tags_line_is_vertical_and_within_two_pixels(self):
        result = self.detect(TAGS)
        self.assert_agreement(TAGS, result, 80.0, 500.0)

    def test_grid_small_line_is_vertical_and_within_one_and_a_half_pixels(self):
        result = self.detect(GRID_SMALL)
        self.assert_agreement(GRID_SMALL, result, 0.0, 405.0)

    def test_grid_wide_line_is_vertical_and_within_one_and_a_half_pixels(self):
        result = self.detect(GRID_WIDE)
        self.assert_agreement(GRID_WIDE, result, 45.0, 300.0)


if __name__ == "__main__":
    unittest.main()


class ApproachPoseStripeTests(unittest.TestCase):
    """Laser look over Chips_v2 at the approach pose (cell, 2026-11-26).

    Close to the plate the stripe is 10 to 14 px wide; with an 8 px limit the
    detector dropped it and kept faint reflections beside the plate.
    """

    def test_wide_stripe_on_plate_and_part_is_found(self):
        image = load_image(self, "approach_chips_look.png")
        result = laser_line.detect_line(image)
        self.assertTrue(result["found"])
        points = np.asarray(result["points_px"])
        on_plate = points[(points[:, 0] >= 385) & (points[:, 0] <= 815)]
        # The stripe crosses the plate from about u = 385 to the plate edge at 821.
        self.assertGreater(len(on_plate), 350)
        # On the plate the stripe runs from (380, 710) to (760, 440): slope about -0.71.
        u, v = on_plate[:, 0], on_plate[:, 1]
        plate_only = (u < 470) | (u > 560)
        slope, intercept = np.polyfit(u[plate_only], v[plate_only], 1)
        self.assertAlmostEqual(slope, -0.71, delta=0.05)
        residual = v[plate_only] - (slope * u[plate_only] + intercept)
        self.assertLess(np.percentile(np.abs(residual), 95), 2.0)
