"""Synthetic subpixel edges and independently constructed parent poses."""

import math
import unittest

import numpy as np

try:
    import cv2
except ImportError as error:
    cv2 = None
    CV2_ERROR = str(error)

if cv2 is not None:
    from robot_planner.vision_tools.children import edge_pair, run_children, transform_window


def blurred_bar(center, angle, width, contrast=190, noise=.7):
    """Sample an analytic Gaussian-blurred bar, without raster rotation error."""
    yy, xx = np.indices((360, 400), dtype=float)
    along = (xx - center[0]) * math.cos(angle) + (yy - center[1]) * math.sin(angle)
    def step(values):
        return np.fromiter((math.erf(value) for value in values.flat), float,
                           count=values.size).reshape(values.shape)
    profile = .5 * (step((along + width / 2) / (math.sqrt(2) * .8))
                    - step((along - width / 2) / (math.sqrt(2) * .8)))
    pixels = 30 + contrast * profile + np.random.default_rng(841).normal(0, noise, along.shape)
    return np.rint(np.clip(pixels, 0, 255)).astype(np.uint8)


@unittest.skipIf(cv2 is None, "OpenCV is unavailable: " + (CV2_ERROR if cv2 is None else ""))
class EdgePairTests(unittest.TestCase):
    def test_rotated_scaled_parent_window_and_subpixel_edges(self):
        reference_angle = math.radians(35)
        reference = {"center_px": [110, 130], "angle_rad": reference_angle, "scale": 1}
        offset = np.array([18, -9])
        reference_rotation = np.array([[math.cos(reference_angle), -math.sin(reference_angle)],
                                       [math.sin(reference_angle), math.cos(reference_angle)]])
        window = {"center_px": (reference_rotation @ offset + [110, 130]).tolist(),
                  "size_px": [140, 18], "angle_rad": reference_angle + .24}
        tool = {"type": "edge_pair", "name": "Width", "window": window,
                "parent_ref": reference, "params": {"length_px": [40, 65]}}
        for degrees, scale in [(-179, .9), (-137, 1.1), (-83, .96), (-31, 1.04),
                               (0, 1), (41, .9), (97, 1.1), (151, .95), (179, 1.07)]:
            with self.subTest(degrees=degrees, scale=scale):
                theta = math.radians(degrees)
                rotation = np.array([[math.cos(theta), -math.sin(theta)],
                                     [math.sin(theta), math.cos(theta)]])
                center = np.array([190.35, 171.7]) + rotation @ offset * scale
                angle = theta + .24
                width = 51.7 * scale
                image = blurred_bar(center, angle, width)
                part = {"center_px": [190.35, 171.7], "angle_rad": theta,
                        "scale": scale, "model_id": 4}
                output = run_children(image, part, [tool])
                child = output["children"][0]
                self.assertTrue(child["found"], child)
                self.assertAlmostEqual(child["length_px"], width, delta=.2)
                direction = np.array([math.cos(angle), math.sin(angle)])
                for key, sign in (("edge1_px", -1), ("edge2_px", 1)):
                    self.assertLess(np.linalg.norm(np.array(child[key]) - (center + sign * width / 2 * direction)), .3)
                np.testing.assert_allclose(child["window_px"]["center_px"], center, atol=1e-10)
                np.testing.assert_allclose(child["window_px"]["size_px"], [140 * scale, 18 * scale])
                self.assertFalse(output["invalidated"])
                self.assertNotIn("children", part)

    def test_reference_scale_and_angle_wrap(self):
        window = {"center_px": [125, 110], "size_px": [100, 20], "angle_rad": math.radians(-170)}
        ref = {"center_px": [100, 100], "angle_rad": math.radians(179), "scale": 1.1}
        found = {"center_px": [200, 180], "angle_rad": math.radians(-179), "scale": .9}
        moved = transform_window(window, ref, found)
        theta = math.radians(2)
        expected = [200 + (25 * math.cos(theta) - 10 * math.sin(theta)) * .9 / 1.1,
                    180 + (25 * math.sin(theta) + 10 * math.cos(theta)) * .9 / 1.1]
        np.testing.assert_allclose(moved["center_px"], expected)
        np.testing.assert_allclose(moved["size_px"], np.array([100, 20]) * .9 / 1.1)
        self.assertAlmostEqual(math.degrees(moved["angle_rad"]), -168)

    def test_each_polarity(self):
        window = {"center_px": [190.3, 170.2], "size_px": [120, 18], "angle_rad": .41}
        image = blurred_bar(window["center_px"], .41, 53.25)
        for inverted in (False, True):
            pixels = 255 - image if inverted else image
            expected = "light_dark" if inverted else "dark_light"
            wrong = "dark_light" if inverted else "light_dark"
            for polarity in ("any", expected):
                measured = edge_pair(pixels, window, {"polarity": polarity})
                self.assertTrue(measured["found"])
                self.assertAlmostEqual(measured["length_px"], 53.25, delta=.2)
            self.assertFalse(edge_pair(pixels, window, {"polarity": wrong})["found"])

    def test_length_limits_contrast_and_standard_pair_selection(self):
        window = {"center_px": [150, 80], "size_px": [240, 20]}
        image = np.full((160, 300), 20, np.uint8)
        image[:, 60:90] = 160
        image[:, 150:210] = 240
        params = {"polarity": "dark_light"}
        strongest = edge_pair(image, window, params)
        self.assertTrue(strongest["found"])
        self.assertAlmostEqual(strongest["length_px"], 60, delta=.05)
        standard = edge_pair(image, window, {**params, "standard_px": 30})
        self.assertAlmostEqual(standard["length_px"], 30, delta=.05)
        filtered = edge_pair(image, window, {**params, "length_px": [29, 31]})
        self.assertAlmostEqual(filtered["length_px"], 30, delta=.05)
        self.assertFalse(edge_pair(image, window, {**params, "length_px": [35, 45]})["found"])
        low = blurred_bar([150, 80], 0, 50, contrast=8, noise=0)
        absent = edge_pair(low, window, {"contrast_min": 10})
        self.assertFalse(absent["found"])
        self.assertIsNone(absent["length_px"])
        self.assertIsNone(absent["edge1_px"])
        # A low but usable contrast remains measurable with a relaxed threshold.
        usable = blurred_bar([150, 80], 0, 50, contrast=65, noise=0)
        self.assertTrue(edge_pair(usable, window, {"contrast_min": 10})["found"])

    def test_clipped_window_does_not_create_border_edges(self):
        image = np.full((60, 80), 220, np.uint8)
        child = edge_pair(image, {"center_px": [10, 30], "size_px": [100, 20]}, {})
        self.assertFalse(child["found"])


if __name__ == "__main__":
    unittest.main()
