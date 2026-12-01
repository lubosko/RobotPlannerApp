"""Exercise the file-based worker contract in a separate camera process."""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

try:
    import cv2
except ImportError as error:
    cv2 = None
    CV2_ERROR = str(error)

try:
    import zxingcpp
except (ImportError, OSError):
    zxingcpp = None

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(cv2 is None, "OpenCV is unavailable: " + (CV2_ERROR if cv2 is None else ""))
class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="vision-worker-")
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.image = np.full((240, 320), 20, np.uint8)
        cv2.rectangle(self.image, (100, 70), (210, 160), 220, -1)
        cv2.circle(self.image, (125, 96), 12, 20, -1)
        cv2.rectangle(self.image, (176, 128), (210, 160), 20, -1)
        self.image_path = self.folder / "image.png"
        cv2.imwrite(str(self.image_path), self.image)

    def request(self, value):
        request = self.folder / "request.json"
        output = self.folder / "result.json"
        output.unlink(missing_ok=True)
        request.write_text(json.dumps(value), encoding="utf-8")
        process = subprocess.run([sys.executable, str(ROOT / "robot_planner/vision_tools_worker.py"),
                                  "--request", str(request), "--output", str(output)],
                                 capture_output=True, text=True, timeout=30)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        self.assertTrue(output.is_file())
        return json.loads(output.read_text(encoding="utf-8"))

    def test_teach_then_find_gpm_and_blob(self):
        model_file = str(self.folder / "model.npz")
        taught = self.request({"op": "teach_gpm", "image": str(self.image_path),
                               "model_window": {"center_px": [155, 115], "size_px": [120, 100]},
                               "model_file": model_file})
        self.assertTrue(taught["passed"], taught)
        self.assertGreater(taught["points"], 50)
        self.assertIsNone(taught["warning"])
        found = self.request({"op": "find", "image": str(self.image_path), "model_file": model_file,
                              "process": {"type": "gpm", "model_id": 42, "params": {"angle_deg": [-10, 10]}}})
        self.assertTrue(found["passed"], found)
        self.assertEqual(found["schema"], "VisionResult.v1")
        self.assertEqual(found["image_size"], [320, 240])
        self.assertEqual(len(found["parts"]), 1)
        part = found["parts"][0]
        self.assertEqual(part["model_id"], 42)
        self.assertLess(np.linalg.norm(np.array(part["center_px"]) - [155, 115]), .5)
        self.assertEqual(len(part["corners_px"]), 4)
        taught_blob = self.request({"op": "teach_blob", "image": str(self.image_path),
                                    "search_window": [0, 0, 1, 1], "seed_px": [150, 110],
                                    "params": {"area_px": [0, 100000]}})
        self.assertTrue(taught_blob["passed"], taught_blob)
        found_blob = self.request({"op": "find", "image": str(self.image_path),
                                   "process": {"type": "blob", "params": taught_blob["ranges"]}})
        self.assertTrue(found_blob["passed"], found_blob)
        self.assertEqual(len(found_blob["parts"]), 1)

    def test_failures_always_write_result(self):
        base = {"op": "find", "image": str(self.image_path), "process": {"type": "gpm"},
                "model_file": str(self.folder / "missing.npz")}
        for changes, code in [({"image": str(self.folder / "missing.png")}, "VISION_IMAGE_UNREADABLE"),
                              ({}, "VISION_MODEL_MISSING"), ({"op": "unknown"}, "VISION_REQUEST_INVALID"),
                              ({"process": {"type": "blob", "params": {"threshold_mode": "bad"}}}, "VISION_REQUEST_INVALID")]:
            with self.subTest(code=code):
                value = self.request({**base, **changes})
                self.assertFalse(value["passed"])
                self.assertEqual(value["error"], code)
                self.assertGreaterEqual(value["time_ms"], 0)
        blank = self.folder / "blank.png"
        cv2.imwrite(str(blank), np.zeros((50, 50), np.uint8))
        value = self.request({"op": "teach_gpm", "image": str(blank), "model_file": base["model_file"],
                              "model_window": {"center_px": [25, 25], "size_px": [40, 40]}})
        self.assertEqual(value["error"], "VISION_MODEL_EMPTY")

    def test_teach_color_success_and_achromatic_error(self):
        image = np.full((80, 100, 3), [0, 0, 255], np.uint8)
        cv2.imwrite(str(self.image_path), image)
        window = {"center_px": [50, 40], "size_px": [30, 20], "angle_rad": .3}
        request = {"op": "teach_color", "image": str(self.image_path), "window": window, "params": {}}
        taught = self.request(request)
        self.assertTrue(taught["passed"], taught)
        self.assertEqual(set(taught["color"]),
                         {"hue", "saturation", "intensity", "hue_std", "sat_std", "chromatic_fraction"})
        self.assertEqual(taught["color"]["hue"], 0)
        self.assertEqual(taught["color"]["saturation"], 100)
        self.assertEqual(taught["color"]["intensity"], 76)
        self.assertEqual(taught["color"]["chromatic_fraction"], 1)
        cv2.imwrite(str(self.image_path), np.full_like(image, 180))
        self.assertEqual(self.request(request)["error"], "VISION_COLOR_ACHROMATIC")

    def test_find_both_locators_with_edge_pair_and_color_children(self):
        image = np.full((360, 520, 3), 20, np.uint8)
        image[70:160, 100:210] = [0, 140, 255]
        image[220:310, 350:460] = [0, 140, 255]
        cv2.imwrite(str(self.image_path), image)
        pose = {"center_px": [154.5, 114.5], "angle_rad": 0, "scale": 1}
        color_window = {"center_px": [154.5, 114.5], "size_px": [30, 20], "angle_rad": 0}
        taught_color = self.request({"op": "teach_color", "image": str(self.image_path),
                                     "window": color_window})
        self.assertTrue(taught_color["passed"], taught_color)
        child_tools = [
            {"type": "edge_pair", "name": "Width", "parent_ref": pose,
             "window": {"center_px": [154.5, 114.5], "size_px": [150, 16]},
             "params": {"length_px": [100, 120], "polarity": "dark_light"}},
            {"type": "color_sort", "name": "Color", "parent_ref": pose, "window": color_window,
             "colors": [{"id": 3, "name": "orange", **taught_color["color"]}],
             "params": {"on_match": "add_id"}},
        ]
        model_file = str(self.folder / "children-model.npz")
        taught = self.request({"op": "teach_gpm", "image": str(self.image_path),
                               "model_window": {"center_px": [154.5, 114.5], "size_px": [130, 110]},
                               "model_file": model_file})
        self.assertTrue(taught["passed"], taught)
        for locator, params in (("blob", {"threshold_mode": "fixed", "threshold": [100]}),
                                ("gpm", {"angle_deg": [0, 0], "scale_pct": [100, 100], "timeout_ms": 10000})):
            with self.subTest(locator=locator):
                found = self.request({"op": "find", "image": str(self.image_path), "model_file": model_file,
                                      "process": {"type": locator, "model_id": 4, "params": params,
                                                  "child_tools": child_tools}})
                self.assertTrue(found["passed"], found)
                self.assertEqual(len(found["parts"]), 2)
                for part in found["parts"]:
                    self.assertFalse(part["invalidated"])
                    self.assertEqual(part["model_id"], 7)
                    width, color = part["children"]
                    self.assertEqual((width["name"], width["type"]), ("Width", "edge_pair"))
                    self.assertTrue(width["found"], width)
                    self.assertAlmostEqual(width["length_px"], 110, delta=.2)
                    self.assertEqual(color["color_id"], 3)
                    self.assertEqual(color["window_px"]["size_px"], [30, 20])
                    self.assertNotIn("measurements", part)
                self.assertNotIn("judgment", found)

    def test_invalid_children_are_rejected_even_without_parts(self):
        cv2.imwrite(str(self.image_path), np.zeros((80, 100, 3), np.uint8))
        tool = {"type": "edge_pair", "name": "Width",
                "window": {"center_px": [50, 40], "size_px": [30, 20]},
                "parent_ref": {"center_px": [50, 40], "angle_rad": 0, "scale": 1}, "params": {}}
        variants = [None, [tool, tool], [tool] * 9,
                    [{**tool, "params": {"length_px": [50, 20]}}],
                    [{**tool, "params": {"contrast_min": 0}}],
                    [{**tool, "params": {"standard_px": -1}}],
                    [{**tool, "params": {"polarity": "bad"}}],
                    [{**tool, "parent_ref": {"center_px": [50, 40], "scale": 0}}],
                    [{**tool, "type": "color_sort", "params": {"on_match": "bad"}}]]
        for children in variants:
            with self.subTest(children=children):
                found = self.request({"op": "find", "image": str(self.image_path),
                                      "process": {"type": "blob", "child_tools": children}})
                self.assertFalse(found["passed"], found)
                self.assertEqual(found["error"], "VISION_REQUEST_INVALID")
                self.assertTrue(found["detail"])

    @unittest.skipIf(zxingcpp is None, "zxingcpp is unavailable")
    def test_reader_with_fixed_linear_and_matrix_windows(self):
        from tests.test_vision_tools_barcode import place, symbol

        image = np.full((720, 1280), 255, np.uint8)
        place(image, symbol("Code128", "RP-0042"), [350, 360])
        place(image, symbol("DataMatrix", "PART-42"), [900, 360], 37)
        cv2.imwrite(str(self.image_path), image)
        tools = [{"type": "barcode_1d", "name": "Label", "parent_ref": None,
                  "window": {"center_px": [350, 360], "size_px": [600, 300]},
                  "params": {"formats": ["code128"]}},
                 {"type": "barcode_2d", "name": "Matrix",
                  "parent_ref": {"center_px": [-500, -500], "angle_rad": 2, "scale": 3},
                  "window": {"center_px": [900, 360], "size_px": [250, 250], "angle_rad": .3},
                  "params": {"formats": ["data_matrix"]}}]
        result = self.request({"op": "find", "image": str(self.image_path),
                               "process": {"type": "reader", "model_id": 8, "child_tools": tools}})
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["image_size"], [1280, 720])
        self.assertEqual(len(result["parts"]), 1)
        part = result["parts"][0]
        self.assertTrue(part["reader"])
        self.assertEqual(part["center_px"], [640, 360])
        self.assertEqual((part["angle_rad"], part["scale"], part["score"], part["model_id"]), (0, 1, 100, 8))
        self.assertEqual(part["size_px"], [1280, 720])
        self.assertEqual(part["corners_px"], [[0, 0], [1280, 0], [1280, 720], [0, 720]])
        for child, tool, text in zip(part["children"], tools, ("RP-0042", "PART-42")):
            self.assertTrue(child["found"], child)
            self.assertEqual(child["text"], text)
            self.assertEqual(child["window_px"], tool["window"])
        self.assertNotIn("judgment", result)
        self.assertNotIn("codes", part)

    def test_reader_without_tools_and_invalid_barcode_requests(self):
        base = {"op": "find", "image": str(self.image_path), "process": {"type": "reader"}}
        result = self.request(base)
        self.assertTrue(result["passed"], result)
        self.assertEqual(len(result["parts"]), 1)
        self.assertEqual(result["parts"][0]["children"], [])
        tool = {"type": "barcode_1d", "name": "Label", "parent_ref": None,
                "window": {"center_px": [150, 100], "size_px": [100, 50]},
                "params": {"formats": ["code128"]}}
        for kind, changed in (("reader", {"params": {"formats": []}}),
                              ("reader", {"params": {"formats": ["qr"]}}),
                              ("reader", {"params": {"formats": ["code128"], "try_rotate": 1}}),
                              ("blob", {}), ("gpm", {})):
            with self.subTest(kind=kind, changed=changed):
                result = self.request({**base, "process": {"type": kind, "child_tools": [{**tool, **changed}]}})
                self.assertFalse(result["passed"], result)
                self.assertEqual(result["error"], "VISION_REQUEST_INVALID")

    @unittest.skipIf(zxingcpp is None, "zxingcpp is unavailable")
    def test_gpm_barcode_window_follows_translated_rotated_scaled_part(self):
        from tests.test_vision_tools_barcode import place, symbol

        reference = np.full((560, 800), 255, np.uint8)
        reference[180:300, 150:270] = 20
        reference[190:215, 160:195] = 255
        cv2.circle(reference, (240, 260), 15, 255, -1)
        place(reference, symbol("QRCode", "MOVING", 3), [350, 240])
        cv2.imwrite(str(self.image_path), reference)
        model_file = str(self.folder / "moving-code.npz")
        taught = self.request({"op": "teach_gpm", "image": str(self.image_path), "model_file": model_file,
                               "model_window": {"center_px": [210, 240], "size_px": [140, 140]}})
        self.assertTrue(taught["passed"], taught)
        theta, scale = math.radians(20), 1.1
        rotation = np.array([[math.cos(theta), -math.sin(theta)],
                             [math.sin(theta), math.cos(theta)]]) * scale
        translation = np.array([300, 260]) - rotation @ [210, 240]
        moved = cv2.warpAffine(reference, np.column_stack((rotation, translation)), (800, 560), borderValue=255)
        cv2.imwrite(str(self.image_path), moved)
        tool = {"type": "barcode_2d", "name": "Code",
                "parent_ref": {"center_px": [210, 240], "angle_rad": 0, "scale": 1},
                "window": {"center_px": [350, 240], "size_px": [100, 100], "angle_rad": 0},
                "params": {"formats": ["qr"]}}
        found = self.request({"op": "find", "image": str(self.image_path), "model_file": model_file,
                              "process": {"type": "gpm", "child_tools": [tool],
                                          "params": {"angle_deg": [15, 25], "scale_pct": [105, 115],
                                                     "score_min": 65, "timeout_ms": 10000, "max_parts": 1}}})
        self.assertTrue(found["passed"], found)
        self.assertEqual(len(found["parts"]), 1, found)
        child = found["parts"][0]["children"][0]
        self.assertTrue(child["found"], child)
        self.assertEqual(child["text"], "MOVING")
        np.testing.assert_allclose(child["window_px"]["center_px"], rotation @ [350, 240] + translation, atol=2)
        np.testing.assert_allclose(child["window_px"]["size_px"], [110, 110], atol=2)
        self.assertAlmostEqual(child["window_px"]["angle_rad"], theta, delta=.02)


if __name__ == "__main__":
    unittest.main()
