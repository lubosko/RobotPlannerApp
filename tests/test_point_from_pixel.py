"""A robot base point from a clicked pixel of an aligned RGB-D bundle (T-024).

The user teaches drop points by clicking into the image taken at the inspection
pose above the destination, so ``point_from_pixel`` has to turn one pixel into a
base point.  The synthetic bundles here fix the projection, the window median,
the depth-hole and out-of-image errors and the edge warning exactly; the tests
over ``recordings/preview_debug`` compare the function with the point the
detector already computed for every candidate and skip themselves when the
captures are absent.
"""

from __future__ import annotations

import json
import math
import shutil
import unittest
from pathlib import Path

import numpy as np

from robot_planner.rgbd import (
    DEFAULT_PIXEL_WINDOW_PX,
    MINIMUM_WINDOW_VALID_FRACTION,
    RgbdError,
    detect_parts,
    point_from_pixel,
)

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ROOT / "recordings" / "preview_debug"
SCRATCH = ROOT / "tmp" / "test_point_from_pixel"

WIDTH, HEIGHT = 640, 360
FX = FY = 690.0
CX, CY = 320.0, 180.0
PLANE_MM = 400
# The camera looks at the plate from above and to the side, so ``camera_to_base``
# carries a real rotation and a translation; the exact expectations below are
# computed by hand from this rotation, not through the module's matrix helpers.
TILT_DEGREES = 30.0
TILT_COS = math.cos(math.radians(TILT_DEGREES))
TILT_SIN = math.sin(math.radians(TILT_DEGREES))
TRANSLATION = [0.3, 0.2, 0.4]


def tilted_camera_to_base():
    return [
        [1.0, 0.0, 0.0, TRANSLATION[0]],
        [0.0, TILT_COS, -TILT_SIN, TRANSLATION[1]],
        [0.0, TILT_SIN, TILT_COS, TRANSLATION[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def expected_base(camera_point):
    """The tilted transform applied explicitly, independent of the module."""

    x, y, z = camera_point
    return [
        x + TRANSLATION[0],
        TILT_COS * y - TILT_SIN * z + TRANSLATION[1],
        TILT_SIN * y + TILT_COS * z + TRANSLATION[2],
    ]


def write_bundle(folder, depth):
    """A minimal aligned bundle: raw depth in millimetres plus its report."""

    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "depth_raw.npy", np.asarray(depth, dtype=np.uint16))
    (folder / "report.json").write_text(
        json.dumps(
            {
                "depth": {"scale_mm": 1.0},
                "projection_intrinsic": {"fx": FX, "fy": FY, "cx": CX, "cy": CY},
            }
        ),
        encoding="utf-8",
    )
    return folder


def plane_depth(value=PLANE_MM):
    return np.full((HEIGHT, WIDTH), value, dtype=np.uint16)


def punch(depth, u, v, size, value=0):
    """A square hole of invalid depth, ``size`` pixels on a side."""

    half = size // 2
    depth[v - half : v + half + 1, u - half : u + half + 1] = value


class SyntheticPixelTests(unittest.TestCase):
    """Exact expectations on bundles written into the scratch folder."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)
        self.calibration = {"camera_to_base": tilted_camera_to_base()}

    def point(self, name, depth, pixel, window_px=DEFAULT_PIXEL_WINDOW_PX):
        bundle = write_bundle(SCRATCH / name, depth)
        return point_from_pixel(bundle, self.calibration, pixel, window_px)

    def test_the_image_centre_returns_the_camera_axis_point(self):
        point = self.point("flat", plane_depth(), [CX, CY])
        self.assertEqual(point["pixel_px"], [320, 180])
        self.assertEqual(point["window_px"], DEFAULT_PIXEL_WINDOW_PX)
        self.assertEqual(point["valid_samples"], 81)
        self.assertEqual(point["depth_m"], 0.4)
        self.assertEqual(point["depth_spread_m"], 0.0)
        # The centre pixel looks straight down the camera axis, so the camera
        # point has no x and no y, and the tilt only moves it in base y and z.
        np.testing.assert_allclose(point["position_camera_m"], [0.0, 0.0, 0.4], atol=1e-6)
        np.testing.assert_allclose(
            point["position_base_m"], expected_base([0.0, 0.0, 0.4]), atol=1e-6
        )
        self.assertAlmostEqual(point["position_base_m"][1], 0.0, delta=1e-6)
        self.assertAlmostEqual(
            point["position_base_m"][2], TRANSLATION[2] + TILT_COS * 0.4, delta=1e-6
        )

    def test_a_pixel_off_the_axis_projects_through_the_intrinsics(self):
        # 120 px right of the centre at 400 mm: 120 * 0.4 / 690 = 0.0696 m.
        camera_x = (440.0 - CX) * 0.4 / FX
        point = self.point("off_axis", plane_depth(), [440, 180])
        self.assertEqual(point["pixel_px"], [440, 180])
        np.testing.assert_allclose(
            point["position_camera_m"], [camera_x, 0.0, 0.4], atol=1e-6
        )
        # A rotation about the camera x axis leaves the base x untouched.
        np.testing.assert_allclose(
            point["position_base_m"], expected_base([camera_x, 0.0, 0.4]), atol=1e-6
        )
        self.assertAlmostEqual(
            point["position_base_m"][0], TRANSLATION[0] + camera_x, delta=1e-6
        )

    def test_a_fractional_pixel_is_read_at_the_nearest_pixel(self):
        depth = plane_depth()
        # Five pixels of a hole in the rightmost column of the window centred on
        # x = 320; a window centred on x = 319 does not reach them, so the
        # sample count shows which pixel the window was actually built around.
        depth[178:183, 324] = 0
        rounded_up = self.point("round_up", depth, [320.4, 180.4])
        self.assertEqual(rounded_up["pixel_px"], [320, 180])
        self.assertEqual(rounded_up["valid_samples"], 81 - 5)
        rounded_down = self.point("round_down", depth, [319.4, 180.4])
        self.assertEqual(rounded_down["pixel_px"], [319, 180])
        self.assertEqual(rounded_down["valid_samples"], 81)

    def test_a_hole_wider_than_the_window_is_refused(self):
        depth = plane_depth()
        punch(depth, 300, 150, 3)
        # The hole is as wide as the window, so the window keeps no sample.
        with self.assertRaises(RgbdError) as caught:
            self.point("hole_3", depth, [300, 150], window_px=3)
        self.assertEqual(caught.exception.code, "DEPTH_NOT_AVAILABLE_AT_PIXEL")

    def test_the_default_window_steps_over_a_small_hole(self):
        depth = plane_depth()
        punch(depth, 300, 150, 3)
        point = self.point("hole_3_wide", depth, [300, 150])
        self.assertEqual(point["valid_samples"], 81 - 9)
        self.assertEqual(point["depth_m"], 0.4)
        # A hole does not look like an edge: every sample that exists is on the
        # one surface.
        self.assertEqual(point["depth_spread_m"], 0.0)

    def test_a_window_that_is_mostly_a_hole_is_refused(self):
        depth = plane_depth()
        punch(depth, 200, 120, 5)
        # Seven of the 5 x 5 window's 25 pixels keep depth; that is exactly the
        # quarter the rule asks for.
        depth[118, 198:203] = PLANE_MM
        depth[119, 198:200] = PLANE_MM
        minimum = int(math.ceil(MINIMUM_WINDOW_VALID_FRACTION * 25))
        self.assertEqual(minimum, 7)
        bundle = write_bundle(SCRATCH / "mostly_hole", depth)
        point = point_from_pixel(bundle, self.calibration, [200, 120], window_px=5)
        self.assertEqual(point["valid_samples"], minimum)
        self.assertEqual(point["depth_m"], 0.4)
        # One sample fewer and the click is refused instead of returning a
        # point from a handful of noisy pixels.
        depth[119, 199] = 0
        np.save(bundle / "depth_raw.npy", depth)
        with self.assertRaises(RgbdError) as caught:
            point_from_pixel(bundle, self.calibration, [200, 120], window_px=5)
        self.assertEqual(caught.exception.code, "DEPTH_NOT_AVAILABLE_AT_PIXEL")

    def test_an_edge_inside_the_window_shows_in_the_spread(self):
        depth = plane_depth()
        # A step down to 500 mm two millimetres right of the plate distance: the
        # window at (200, 120) sits across the rim, so the median is the plate
        # and the spread carries the step.
        depth[:, 204:] = 500
        point = self.point("edge", depth, [200, 120])
        self.assertEqual(point["valid_samples"], 81)
        self.assertEqual(point["depth_m"], 0.4)
        self.assertGreater(point["depth_spread_m"], 0.09)
        flat = self.point("flat_again", plane_depth(), [200, 120])
        self.assertLess(flat["depth_spread_m"], 0.001)
        self.assertGreater(point["depth_spread_m"], flat["depth_spread_m"])

    def test_a_single_noisy_pixel_does_not_look_like_an_edge(self):
        # The median and the spread both have to ignore the one noisy
        # measurement a clear or shiny surface produces, or every click would
        # warn about an edge.
        depth = plane_depth()
        depth[120, 200] = 520
        point = self.point("one_noisy_pixel", depth, [200, 120])
        self.assertEqual(point["depth_m"], 0.4)
        self.assertEqual(point["depth_spread_m"], 0.0)

    def test_a_window_at_the_image_border_is_clipped_not_refused(self):
        point = self.point("corner", plane_depth(), [0, 0])
        self.assertEqual(point["pixel_px"], [0, 0])
        self.assertEqual(point["window_px"], DEFAULT_PIXEL_WINDOW_PX)
        # Only the quarter of the window that exists is read; 25 samples are
        # still more than the 21 the default window asks for.
        self.assertEqual(point["valid_samples"], 25)
        self.assertEqual(point["depth_m"], 0.4)

    def test_a_pixel_outside_the_image_is_refused(self):
        bundle = write_bundle(SCRATCH / "bounds", plane_depth())
        for pixel in (
            [-1, 100],
            [WIDTH, 100],
            [100, HEIGHT],
            [-0.4, 100],
            [WIDTH - 0.4, 100],
            [float("nan"), 10],
            [float("inf"), 10],
            [10],
            "10,20",
            None,
        ):
            with self.assertRaises(RgbdError, msg=repr(pixel)) as caught:
                point_from_pixel(bundle, self.calibration, pixel)
            self.assertEqual(caught.exception.code, "PIXEL_OUT_OF_IMAGE", repr(pixel))
        # The last real pixel is inside the image.
        self.assertEqual(
            point_from_pixel(bundle, self.calibration, [WIDTH - 1, HEIGHT - 1])["pixel_px"],
            [WIDTH - 1, HEIGHT - 1],
        )

    def test_a_window_that_is_not_a_positive_odd_number_is_refused(self):
        bundle = write_bundle(SCRATCH / "window", plane_depth())
        for window_px in (0, -3, 2, 4, 2.5, True, None):
            with self.assertRaises(RgbdError, msg=repr(window_px)) as caught:
                point_from_pixel(bundle, self.calibration, [320, 180], window_px)
            self.assertEqual(caught.exception.code, "RGBD_WINDOW_INVALID", repr(window_px))

    def test_a_bundle_without_depth_is_refused(self):
        bundle = write_bundle(SCRATCH / "empty", np.zeros((HEIGHT, WIDTH), dtype=np.uint16))
        with self.assertRaises(RgbdError) as caught:
            point_from_pixel(bundle, self.calibration, [320, 180])
        self.assertEqual(caught.exception.code, "RGBD_DEPTH_EMPTY")


class RecordedCaptureTests(unittest.TestCase):
    """The two captures of 2026-10-08, skipped when they are absent."""

    NAMES = ("be897deac0d94ffe9c451af989d08deb", "15280a9d5f464174a84f8a518ee6f66b")
    # The detector returns the median depth of the whole component and the mean
    # of its pixels; this function returns the median of a 9 x 9 window at the
    # rounded centroid.  The stored depth is quantised to whole millimetres, so
    # the two depths differ by at most a couple of quanta, and rounding the
    # centroid moves the point by half a pixel (about 0.3 mm at 370 mm).  The
    # measured worst distance over both captures is 1.10 mm, so 3 mm leaves
    # room for one more depth quantum without hiding a real projection error.
    TOLERANCE_M = 0.003

    def capture(self, name):
        folder = RECORDINGS / name
        bundle = folder / f"{name}.rgbd"
        if not bundle.is_dir():
            self.skipTest(f"recorded capture {name} is absent")
        cell = json.loads((folder / "cell_inspect_a.json").read_text(encoding="utf-8"))
        calibration = {"camera_to_base": cell["camera_to_base"]}
        detection = detect_parts(bundle, calibration, cell["detection_region"])
        return bundle, calibration, detection

    def test_every_unclipped_candidate_centroid_returns_its_point(self):
        minimum = int(math.ceil(MINIMUM_WINDOW_VALID_FRACTION * DEFAULT_PIXEL_WINDOW_PX**2))
        for name in self.NAMES:
            bundle, calibration, detection = self.capture(name)
            unclipped = [candidate for candidate in detection["candidates"] if not candidate["clipped"]]
            # The same evidence as tests.test_detection_uncertainty: five
            # candidates, none of them touching the region border.
            self.assertEqual(len(unclipped), 5, name)
            for candidate in unclipped:
                point = point_from_pixel(bundle, calibration, candidate["centroid_px"])
                distance = float(
                    np.linalg.norm(
                        np.asarray(point["position_base_m"])
                        - np.asarray(candidate["position_base_m"])
                    )
                )
                self.assertLess(distance, self.TOLERANCE_M, f"{name} {candidate['candidate_id']}")
                # A part top face is one surface, so the local window must not
                # look like an edge; the worst measured spread is 4.4 mm.  Its
                # worst hole pattern still left 74 of the 81 samples.
                self.assertLess(point["depth_spread_m"], 0.01, candidate["candidate_id"])
                self.assertGreaterEqual(point["valid_samples"], minimum)


if __name__ == "__main__":
    unittest.main()
