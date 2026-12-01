"""Circular color measurements, chromatic support, matching and actions."""

import math
import unittest

import numpy as np

try:
    import cv2
except ImportError as error:
    cv2 = None
    CV2_ERROR = str(error)

if cv2 is not None:
    from robot_planner.vision_tools.children import (match_color, measure_color, run_children,
                                                    teach_color, validate_child_tools)
    from robot_planner.vision_tools.common import VisionError


@unittest.skipIf(cv2 is None, "OpenCV is unavailable: " + (CV2_ERROR if cv2 is None else ""))
class ColorTests(unittest.TestCase):
    window = {"center_px": [39.5, 39.5], "size_px": [40, 40]}

    def patch(self, bgr):
        return np.full((80, 80, 3), bgr, np.uint8)

    def measured(self, hue=1, saturation=80):
        return {"found": True, "hue": hue, "saturation": saturation, "intensity": 100,
                "hue_std": 2, "sat_std": 3}

    def tool(self, **params):
        return {"type": "color_sort", "name": "Color", "window": self.window,
                "parent_ref": {"center_px": [39.5, 39.5], "angle_rad": 0, "scale": 1},
                "colors": [{"id": 3, "name": "red", "hue": 0, "saturation": 100,
                            "intensity": 76, "hue_std": 0, "sat_std": 0}], "params": params}

    def test_known_bgr_hue_saturation_and_gray_intensity(self):
        for bgr, hue, saturation, intensity in [([0, 0, 255], 0, 100, 76),
                                                ([0, 255, 0], 120, 100, 150),
                                                ([255, 0, 0], 240, 100, 29),
                                                ([0, 255, 255], 60, 100, 226),
                                                ([128, 128, 255], 0, 127 / 255 * 100, 166)]:
            with self.subTest(bgr=bgr):
                value = measure_color(self.patch(bgr), self.window, {})
                self.assertTrue(value["found"])
                self.assertAlmostEqual(value["hue"], hue, delta=.01)
                self.assertAlmostEqual(value["saturation"], saturation, delta=.01)
                self.assertAlmostEqual(value["intensity"], intensity, delta=.01)
                self.assertAlmostEqual(value["hue_std"], 0, delta=1e-5)
                self.assertAlmostEqual(value["sat_std"], 0, delta=1e-5)
                self.assertEqual(value["chromatic_fraction"], 1)

    def test_red_wrap_circular_mean_and_standard_deviation(self):
        hsv = np.full((80, 80, 3), [1, 255, 200], np.uint8)
        hsv[:, 40:, 0] = 179
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        value = measure_color(image, self.window, {})
        self.assertLess(abs((value["hue"] + 180) % 360 - 180), .01)
        expected_std = math.degrees(math.sqrt(-2 * math.log(math.cos(math.radians(2)))))
        self.assertAlmostEqual(value["hue_std"], expected_std, delta=.01)
        self.assertAlmostEqual(value["saturation"], 100)

    def test_saturation_statistics_and_configured_chromatic_cutoff(self):
        image = self.patch([0, 0, 255])
        image[:, 40:] = [128, 128, 255]
        value = measure_color(image, self.window, {})
        low_saturation = 127 / 255 * 100
        self.assertAlmostEqual(value["saturation"], (100 + low_saturation) / 2)
        self.assertAlmostEqual(value["sat_std"], (100 - low_saturation) / 2)
        self.assertEqual(value["intensity"], 121)
        selected = measure_color(image, self.window, {"min_saturation_pct": 60})
        self.assertEqual(selected["chromatic_fraction"], .5)
        self.assertEqual(selected["saturation"], 100)
        self.assertEqual(selected["sat_std"], 0)
        self.assertEqual(selected["intensity"], 76)

    def test_achromatic_pixels_ignored_and_teach_refusal(self):
        image = self.patch([230, 230, 230])
        image[20:60, 20:40] = [0, 0, 255]
        value = measure_color(image, self.window, {})
        self.assertTrue(value["found"])
        self.assertEqual(value["chromatic_fraction"], .5)
        self.assertEqual(value["intensity"], 76)
        self.assertEqual(value["saturation"], 100)
        image[20:60, 20:40] = [230, 230, 230]
        image[20:23, 20:60] = [0, 0, 255]
        self.assertFalse(measure_color(image, self.window, {})["found"])
        with self.assertRaises(VisionError) as caught:
            teach_color(image, self.window, {})
        self.assertEqual(caught.exception.code, "VISION_COLOR_ACHROMATIC")
        image[23, 20:60] = [0, 0, 255]
        taught = teach_color(image, self.window, {})
        self.assertTrue(taught["passed"])
        self.assertAlmostEqual(taught["color"]["chromatic_fraction"], .1)
        self.assertNotIn("found", taught["color"])
        # At threshold zero, gray pixels satisfy the specified saturation cutoff.
        self.assertTrue(measure_color(self.patch([100, 100, 100]), self.window,
                                      {"min_saturation_pct": 0})["found"])

    def test_hue_only_and_saturation_matching_and_tie_selection(self):
        colors = [{"id": 1, "hue": 359, "saturation": 40},
                  {"id": 2, "hue": 7, "saturation": 79}]
        self.assertEqual(match_color(self.measured(), colors, {})["color_id"], 1)
        matched = match_color(self.measured(), colors, {"use_saturation": True})
        self.assertEqual(matched["color_id"], 2)
        self.assertEqual(matched["hue_error"], 6)
        self.assertEqual(matched["sat_error"], 1)
        # Both pass: sum of hue and saturation differences selects color 2.
        self.assertEqual(match_color(self.measured(), colors,
                                    {"use_saturation": True, "sat_tol_pct": 50})["color_id"], 2)
        self.assertEqual(match_color(self.measured(359), [{"id": 3, "hue": 1, "saturation": 80}],
                                    {"hue_tol_deg": 2})["color_id"], 3)
        missing = match_color(self.measured(180), colors, {})
        self.assertTrue(missing["found"])
        self.assertIsNone(missing["color_id"])
        self.assertEqual((missing["hue_error"], missing["sat_error"]), (180, 100))

    def test_every_action_and_invalidated_flag_is_sticky(self):
        part = {"center_px": [39.5, 39.5], "angle_rad": 0, "scale": 1, "model_id": 12}
        for action, identifier, invalidated in [("none", 12, False), ("invalidate", 12, True),
                                                 ("add_id", 15, False)]:
            with self.subTest(on_match=action):
                result = run_children(self.patch([0, 0, 255]), part, [self.tool(on_match=action)])
                self.assertEqual(result["model_id"], identifier)
                self.assertEqual(result["invalidated"], invalidated)
                self.assertEqual(result["children"][0]["color_id"], 3)
        for bgr in ([255, 0, 0], [200, 200, 200]):
            for action, identifier, invalidated in [("none", 12, False), ("invalidate", 12, True),
                                                     ("add_value", 19, False)]:
                with self.subTest(otherwise=action, bgr=bgr):
                    result = run_children(self.patch(bgr), part,
                                          [self.tool(otherwise=action, otherwise_value=7)])
                    self.assertEqual(result["model_id"], identifier)
                    self.assertEqual(result["invalidated"], invalidated)
                    self.assertIsNone(result["children"][0]["color_id"])
        first, second = self.tool(on_match="invalidate"), self.tool(on_match="add_id")
        second["name"] = "Second"
        result = run_children(self.patch([0, 0, 255]), part, [first, second])
        self.assertTrue(result["invalidated"])
        self.assertEqual(result["model_id"], 15)
        self.assertEqual(len(result["children"]), 2)
        self.assertEqual(part["model_id"], 12)
        self.assertEqual(run_children(self.patch([0, 0, 255]), part, [])["children"], [])

    def test_rotated_color_window_follows_part(self):
        image = self.patch([0, 255, 0])
        image[35:55, 30:50] = [0, 0, 255]
        tool = self.tool(on_match="none")
        tool["window"] = {"center_px": [45, 30], "size_px": [10, 8], "angle_rad": .2}
        tool["parent_ref"] = {"center_px": [30, 30], "angle_rad": 0, "scale": 1}
        part = {"center_px": [40, 30], "angle_rad": math.pi / 2, "scale": 1, "model_id": 1}
        output = run_children(image, part, [tool])["children"][0]
        self.assertEqual(output["color_id"], 3)
        np.testing.assert_allclose(output["window_px"]["center_px"], [40, 45])

    def test_child_validation_rejects_bad_shapes_ranges_and_actions(self):
        mutations = [{"name": ""}, {"type": "unknown"}, {"window": {}}, {"parent_ref": {"scale": 0}},
                     {"params": {"hue_tol_deg": 0}}, {"params": {"use_saturation": 1}},
                     {"params": {"otherwise": "add_id"}}, {"params": {"on_match": "add_value"}},
                     {"params": {"min_saturation_pct": 101}}, {"params": {"otherwise_value": 1.2}},
                     {"params": []}, {"colors": [{"id": 0, "hue": 0, "saturation": 20}]},
                     {"window": {"center_px": [float("nan"), 0], "size_px": [10, 10]}}]
        for mutation in mutations:
            with self.subTest(mutation=mutation), self.assertRaises(VisionError) as caught:
                validate_child_tools([{**self.tool(), **mutation}])
            self.assertEqual(caught.exception.code, "VISION_REQUEST_INVALID")
        for tools in (None, {}, [self.tool()] * 2, [self.tool()] * 9):
            with self.subTest(tools=tools), self.assertRaises(VisionError):
                validate_child_tools(tools)


if __name__ == "__main__":
    unittest.main()
