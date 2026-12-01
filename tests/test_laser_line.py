"""Synthetic checks of the numpy-only laser line and plane math.

Every image is rendered from a known camera, a known laser plane and surfaces
at known heights, so the line centre and the recovered heights can be compared
with the truth without a camera, the laser or the cell.

Run with::

    .venv\\Scripts\\python.exe -m unittest tests.test_laser_line -v
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT))

from robot_planner import laser_line
from robot_planner.laser_line import LaserError

WIDTH = 1280
HEIGHT = 720
INTRINSIC = {"fx": 900.0, "fy": 900.0, "cx": 640.0, "cy": 360.0}
DISTORTION = np.zeros(5)

# Laser plane tilted 60 degrees from the optical axis, crossing u = 640 at
# 0.5 m.  The normal has no Y part, so the line stands vertical in the image.
NORMAL = np.array([0.5, 0.0, math.sqrt(3.0) / 2.0])
PLANE = np.array([NORMAL[0], NORMAL[1], NORMAL[2], NORMAL[2] * 0.5])
LINE_RGB = (255.0, 60.0, 45.0)
BACKGROUND = (200.0, 200.0, 200.0)


def line_u(plane, height):
    """Image column where ``plane`` meets the horizontal surface at ``height``."""

    values = np.asarray(plane, dtype=float)
    x = (values[3] - values[2] * height) / values[0]
    return INTRINSIC["cx"] + INTRINSIC["fx"] * x / height


def plane_at_u(column, height=0.5):
    """A plane parallel to ``PLANE`` whose line lies on image column ``column``."""

    x = (column - INTRINSIC["cx"]) * height / INTRINSIC["fx"]
    distance = NORMAL[0] * x + NORMAL[2] * height
    return np.array([NORMAL[0], NORMAL[1], NORMAL[2], distance])


def render_laser(
    planes,
    surface,
    background=BACKGROUND,
    line_rgb=LINE_RGB,
    sigma_m=0.0006,
    width=WIDTH,
    height=HEIGHT,
):
    """Render thin laser planes on a height surface, as the camera would see it.

    ``planes`` is a list of ``(plane, strength)`` and ``surface`` is a height in
    metres or a callable of the row indices returning one height per row.  A
    pixel is bright where the ray through it meets the laser plane at the
    surface height, so the rendered line is exactly the plane/surface
    intersection blurred by ``sigma_m`` along the optical axis.
    """

    us = np.arange(width)[None, :]
    vs = np.arange(height)[:, None]
    x = (us - INTRINSIC["cx"]) / INTRINSIC["fx"]
    y = (vs - INTRINSIC["cy"]) / INTRINSIC["fy"]
    ones = np.ones((height, width), dtype=float)
    rays = np.stack(np.broadcast_arrays(x, y, ones), axis=-1)
    heights = surface(vs) if callable(surface) else surface
    heights = np.broadcast_to(np.asarray(heights, dtype=float), (height, width))
    alpha = np.zeros((height, width), dtype=float)
    for plane, strength in planes:
        values = np.asarray(plane, dtype=float)
        normal = values[:3]
        distance = values[3]
        denominator = rays @ normal
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = distance / denominator * rays[..., 2]
        alpha += strength * np.exp(-0.5 * ((depth - heights) / sigma_m) ** 2)
    alpha = np.clip(alpha, 0.0, 1.0)
    image = np.asarray(background, dtype=float)[None, None, :] * (
        1.0 - alpha[..., None]
    ) + np.asarray(line_rgb, dtype=float)[None, None, :] * alpha[..., None]
    return np.clip(np.rint(image), 0.0, 255.0).astype(np.uint8)


class LaserLineTests(unittest.TestCase):
    def test_line_on_white_is_found_with_subpixel_accuracy(self):
        image = render_laser([(PLANE, 1.0)], 0.5)
        result = laser_line.detect_line(image)

        self.assertTrue(result["found"])
        self.assertIsNone(result["error"])
        self.assertEqual(result["orientation"], "vertical")
        points = result["points_px"]
        self.assertEqual(points.shape[1], 2)
        self.assertEqual(points.dtype, np.float64)
        self.assertEqual(result["valid"], points.shape[0])
        self.assertEqual(result["peak"].shape[0], points.shape[0])
        self.assertGreater(result["valid"], 600)
        self.assertLess(np.max(np.abs(points[:, 0] - 640.0)), 0.2)
        self.assertGreater(result["width_px"], 1.0)
        self.assertLess(result["second_line_fraction"], 0.01)

    def test_line_on_yellow_is_found(self):
        image = render_laser(
            [(PLANE, 1.0)],
            0.5,
            background=(220.0, 210.0, 50.0),
            line_rgb=(255.0, 150.0, 60.0),
        )
        result = laser_line.detect_line(image)

        self.assertTrue(result["found"])
        self.assertLess(np.max(np.abs(result["points_px"][:, 0] - 640.0)), 0.25)

    def test_line_across_black_dots_keeps_gaps(self):
        image = render_laser([(PLANE, 1.0)], 0.5)
        us, vs = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
        for row in (90, 210, 330, 450, 570, 690):
            inside = (us - 640) ** 2 + (vs - row) ** 2 <= 10**2
            image[inside] = (20, 20, 20)
        result = laser_line.detect_line(image)

        self.assertTrue(result["found"])
        self.assertLess(result["valid"], result["scanlines"])
        self.assertGreater(result["valid"], 500)

    def test_second_line_is_counted_and_not_averaged_in(self):
        secondary = plane_at_u(680.0)
        image = render_laser([(PLANE, 1.0), (secondary, 0.6)], 0.5)
        result = laser_line.detect_line(image)

        self.assertTrue(result["found"])
        self.assertGreater(result["second_line_fraction"], 0.9)
        self.assertLess(np.max(np.abs(result["points_px"][:, 0] - 640.0)), 0.25)

    def test_a_weak_second_line_below_half_is_not_counted(self):
        secondary = plane_at_u(680.0)
        image = render_laser([(PLANE, 1.0), (secondary, 0.35)], 0.5)
        result = laser_line.detect_line(image)

        self.assertTrue(result["found"])
        self.assertEqual(result["second_line_fraction"], 0.0)

    def test_a_broad_orange_object_is_not_the_line(self):
        # On the real tags photo the orange and yellow objects were as bright
        # in the red channel as the stripe, and a per-row peak took them.
        image = render_laser([(PLANE, 1.0)], 0.5)
        image[:, 200:260] = (210, 120, 30)
        result = laser_line.detect_line(image)

        self.assertTrue(result["found"])
        self.assertEqual(result["orientation"], "vertical")
        self.assertLess(np.max(np.abs(result["points_px"][:, 0] - 640.0)), 0.5)

    def test_orange_spots_do_not_pull_the_path(self):
        # A few stripe-like bright spots away from the stripe must not become
        # separate segments or second lines.
        image = render_laser([(PLANE, 1.0)], 0.5)
        us, vs = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
        for row in range(20, HEIGHT, 40):
            inside = (us - 420) ** 2 + (vs - row) ** 2 <= 4**2
            image[inside] = (235, 120, 40)
        result = laser_line.detect_line(image)

        self.assertTrue(result["found"])
        self.assertEqual(result["orientation"], "vertical")
        self.assertLess(np.max(np.abs(result["points_px"][:, 0] - 640.0)), 0.5)
        self.assertLess(result["second_line_fraction"], 0.05)

    def test_no_line_reports_not_found(self):
        image = np.full((HEIGHT, WIDTH, 3), 200, dtype=np.uint8)
        result = laser_line.detect_line(image)

        self.assertFalse(result["found"])
        self.assertEqual(result["error"], "LASER_LINE_NOT_FOUND")
        self.assertEqual(result["valid"], 0)
        self.assertEqual(result["points_px"].shape, (0, 2))

    def test_saturated_line_keeps_its_centre(self):
        shift = 0.37
        plane = plane_at_u(INTRINSIC["cx"] + shift)
        image = render_laser([(plane, 1.0)], 0.5, line_rgb=(340.0, 60.0, 45.0))
        result = laser_line.detect_line(image)

        self.assertTrue(result["found"])
        centre = float(np.mean(result["points_px"][:, 0]))
        self.assertLess(abs(centre - (640.0 + shift)), 0.2)

    def test_auto_finds_a_horizontal_line(self):
        plane = np.array([0.0, 0.5, math.sqrt(3.0) / 2.0, math.sqrt(3.0) / 4.0])
        image = render_laser([(plane, 1.0)], 0.5)
        result = laser_line.detect_line(image)

        self.assertTrue(result["found"])
        self.assertEqual(result["orientation"], "horizontal")
        self.assertLess(np.max(np.abs(result["points_px"][:, 1] - 360.0)), 0.2)

    def test_region_limits_the_scan(self):
        image = render_laser([(PLANE, 1.0)], 0.5)
        missing = laser_line.detect_line(image, region=[0.6, 0.0, 0.4, 1.0])
        self.assertFalse(missing["found"])

        present = laser_line.detect_line(image, region=[0.0, 0.0, 0.6, 1.0])
        self.assertTrue(present["found"])
        self.assertLess(float(np.max(present["points_px"][:, 0])), 0.6 * WIDTH)

    def test_wrong_image_array_raises(self):
        with self.assertRaises(LaserError) as context:
            laser_line.detect_line(np.zeros((10, 10), dtype=np.uint8))
        self.assertEqual(context.exception.code, "LASER_IMAGE_INVALID")
        with self.assertRaises(LaserError) as context:
            laser_line.detect_line(np.zeros((10, 10, 3), dtype=np.float32))
        self.assertEqual(context.exception.code, "LASER_IMAGE_INVALID")

    def test_three_heights_give_heights_and_the_laser_plane(self):
        heights = (0.48, 0.50, 0.52)

        def surface(vs):
            return np.where(vs < 240, heights[0], np.where(vs < 480, heights[1], heights[2]))

        image = render_laser([(PLANE, 1.0)], surface)
        result = laser_line.detect_line(image)
        self.assertTrue(result["found"])
        points = result["points_px"]
        rays = laser_line.pixel_rays(points, INTRINSIC, DISTORTION)
        surface_points = laser_line.intersect_plane(rays, PLANE)
        bands = np.clip((points[:, 1] // 240).astype(int), 0, 2)
        for band, height in enumerate(heights):
            selected = surface_points[bands == band, 2]
            self.assertGreater(selected.size, 100)
            self.assertLess(abs(float(np.mean(selected)) - height), 1e-4)
            self.assertLess(float(np.max(np.abs(selected - height))), 2e-4)

        # The calibration path: the surface heights are known from the dot grid,
        # so every line pixel gives a point on the unknown laser plane.
        known_depth = np.asarray(heights)[bands]
        calibration_points = rays * (known_depth / rays[:, 2])[:, None]
        fit = laser_line.fit_plane(calibration_points)
        normal = fit["plane"][:3]
        angle = math.acos(min(1.0, abs(float(normal @ NORMAL))))
        self.assertLess(angle, math.radians(0.05))
        self.assertLess(abs(float(fit["plane"][3]) - float(PLANE[3])), 1e-4)
        self.assertEqual(fit["count"], points.shape[0])
        self.assertEqual(fit["rejected"], 0)

    def test_split_segments_finds_the_step_of_a_raised_rectangle(self):
        def surface(vs):
            return np.where((vs >= 300) & (vs < 450), 0.502, 0.5)

        image = render_laser([(PLANE, 1.0)], surface)
        result = laser_line.detect_line(image)
        segments = laser_line.split_segments(result["points_px"])

        # A raised rectangle has two steps: up at its near edge, down at its
        # far edge, so the line gives three runs.
        self.assertEqual(len(segments), 3)
        self.assertGreater(len(segments[0]), 100)
        self.assertGreater(len(segments[1]), 100)
        self.assertGreater(len(segments[2]), 100)
        base = result["points_px"][segments[0], 0]
        raised = result["points_px"][segments[1], 0]
        after = result["points_px"][segments[2], 0]
        self.assertGreater(abs(float(np.mean(raised)) - float(np.mean(base))), 4.0)
        self.assertLess(abs(float(np.mean(after)) - float(np.mean(base))), 0.1)

    def test_split_segments_on_constructed_points(self):
        points = np.array(
            [[100.0, float(row)] for row in range(200)]
            + [[105.0, float(row)] for row in range(200, 400)],
            dtype=np.float64,
        )
        segments = laser_line.split_segments(points, jump_px=4.0, min_length=10)
        self.assertEqual(segments, [list(range(200)), list(range(200, 400))])
        single = laser_line.split_segments(points, jump_px=10.0)
        self.assertEqual(single, [list(range(400))])
        self.assertEqual(laser_line.split_segments(points[:9], jump_px=4.0), [])

    def test_fit_plane_rejects_outliers(self):
        rng = np.random.default_rng(1)
        x = rng.uniform(-0.05, 0.05, 200)
        y = rng.uniform(-0.05, 0.05, 200)
        points = np.column_stack((x, y, np.full(200, 0.5)))
        outliers = np.column_stack((x[:10], y[:10], np.full(10, 0.55)))
        fit = laser_line.fit_plane(np.vstack((points, outliers)))

        self.assertGreaterEqual(fit["rejected"], 8)
        self.assertGreaterEqual(fit["count"], 198)
        self.assertLess(fit["rms_m"], 1e-6)
        self.assertLess(abs(abs(float(fit["plane"][2])) - 1.0), 1e-6)
        self.assertLess(abs(float(fit["plane"][3]) - 0.5), 1e-6)

    def test_fit_plane_refuses_single_height_points(self):
        rng = np.random.default_rng(2)
        t = np.linspace(-0.05, 0.05, 300)
        points = np.column_stack(
            (t, 0.4 * t + 0.01, np.full_like(t, 0.5) + rng.normal(0.0, 1e-6, 300))
        )
        with self.assertRaises(LaserError) as context:
            laser_line.fit_plane(points)
        self.assertEqual(context.exception.code, "LASER_PLANE_DEGENERATE")

        with self.assertRaises(LaserError) as context:
            laser_line.fit_plane(points[:49])
        self.assertEqual(context.exception.code, "LASER_PLANE_DEGENERATE")

    def test_target_plane_is_the_target_z_zero_plane(self):
        angle = math.radians(20.0)
        rotation = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.cos(angle), -math.sin(angle)],
                [0.0, math.sin(angle), math.cos(angle)],
            ]
        )
        translation = np.array([0.01, 0.02, 0.5])
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = translation
        plane = laser_line.target_plane(transform)

        normal = plane[:3]
        self.assertGreaterEqual(float(plane[3]), 0.0)
        self.assertAlmostEqual(abs(float(normal @ rotation[:, 2])), 1.0, places=9)
        for x, y in ((0.0, 0.0), (0.03, -0.02), (-0.05, 0.04)):
            point = rotation @ np.array([x, y, 0.0]) + translation
            self.assertAlmostEqual(float(normal @ point), float(plane[3]), places=9)

    def test_intersect_plane_parallel_rays_are_nan(self):
        rays = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        points = laser_line.intersect_plane(rays, [1.0, 0.0, 0.0, 0.1])
        self.assertTrue(np.all(np.isnan(points[0])))
        np.testing.assert_allclose(points[1], [0.1, 0.0, 0.0], atol=1e-12)

    def test_distortion_round_trip(self):
        rng = np.random.default_rng(3)
        pixels = rng.uniform([0.0, 0.0], [WIDTH - 1.0, HEIGHT - 1.0], size=(200, 2))
        distortion = [-0.08, 0.03, 0.0015, -0.001, -0.004]
        rays = laser_line.pixel_rays(pixels, INTRINSIC, distortion)
        np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1.0, atol=1e-12)
        back = laser_line.project_points(rays, INTRINSIC, distortion)
        self.assertLess(float(np.max(np.abs(back - pixels))), 0.01)

        zero_rays = laser_line.pixel_rays(pixels, INTRINSIC, np.zeros(5))
        zero_back = laser_line.project_points(zero_rays, INTRINSIC, np.zeros(5))
        self.assertLess(float(np.max(np.abs(zero_back - pixels))), 1e-9)

    def test_points_behind_the_camera_project_to_nan(self):
        points = np.array([[0.0, 0.0, -1.0], [0.1, 0.1, 0.0], [0.1, 0.1, 1.0]])
        pixels = laser_line.project_points(points, INTRINSIC, DISTORTION)
        self.assertTrue(np.all(np.isnan(pixels[0])))
        self.assertTrue(np.all(np.isnan(pixels[1])))
        self.assertTrue(np.all(np.isfinite(pixels[2])))

    def test_triangulate_matches_the_two_steps(self):
        points = np.array([[640.0, 360.0], [700.0, 200.0]])
        direct = laser_line.triangulate(points, INTRINSIC, DISTORTION, PLANE)
        expected = laser_line.intersect_plane(
            laser_line.pixel_rays(points, INTRINSIC, DISTORTION), PLANE
        )
        np.testing.assert_allclose(direct, expected, atol=1e-12)
        self.assertTrue(np.all(np.isfinite(direct)))

    def test_axis_surface_offset_matches_hand_computed_cases(self):
        plane = np.array([0.0, 0.0, 1.0, 0.5])
        offset = laser_line.axis_surface_offset(plane, [0.0, 0.0, 0.55], [0.0, 1.0, 0.0])
        self.assertAlmostEqual(offset, 0.05, places=9)

        tilted_axis = np.array([0.0, 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)])
        offset = laser_line.axis_surface_offset(plane, [0.0, 0.0, 0.55], tilted_axis)
        self.assertAlmostEqual(offset, 0.05 / math.sqrt(0.5), places=9)

        tilted_plane = np.array([1.0 / math.sqrt(2.0), 0.0, 1.0 / math.sqrt(2.0), 0.5])
        offset = laser_line.axis_surface_offset(
            tilted_plane, [0.0, 0.0, 0.6], [0.0, 1.0, 0.0]
        )
        self.assertAlmostEqual(offset, 0.6 / math.sqrt(2.0) - 0.5, places=9)

        with self.assertRaises(LaserError) as context:
            laser_line.axis_surface_offset(plane, [0.0, 0.0, 0.55], [0.0, 0.0, 1.0])
        self.assertEqual(context.exception.code, "LASER_PLANE_DEGENERATE")


if __name__ == "__main__":
    unittest.main()


class MarkerDetourTests(unittest.TestCase):
    """Cell, 2026-11-26: over a black grid dot the stripe vanished and the path
    jumped 300 px onto a white bar of a plate marker and back."""

    def test_hidden_stripe_leaves_a_gap_instead_of_a_marker_detour(self):
        import numpy as np
        from robot_planner.laser_line import detect_line

        image = np.full((400, 1280, 3), 200, dtype=np.uint8)
        # A marker: black squares with a thin white bar between them.
        image[90:130, 205:250] = 20
        image[90:130, 254:299] = 20
        image[90:130, 250:254] = 255
        # The red stripe, hidden behind a black dot on rows 100..112.
        columns = np.arange(1280)
        alpha = np.exp(-0.5 * ((columns - 600.0) / 1.5) ** 2)[None, :, None]
        red = np.rint(image * (1 - alpha) + np.array([255, 60, 60]) * alpha).astype(np.uint8)
        red[100:113, 590:611] = 20
        result = detect_line(red)
        self.assertTrue(result["found"])
        self.assertEqual(result["orientation"], "vertical")
        points = np.asarray(result["points_px"])
        self.assertGreater(points[:, 0].min(), 590)
        self.assertFalse(np.any((points[:, 1] >= 100) & (points[:, 1] <= 112)))
