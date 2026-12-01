"""Lens distortion in the pixel ray, top-face centre from corners, time split, pick audit."""

import json
import math
from pathlib import Path
import shutil
import unittest
from uuid import uuid4

import numpy as np
from PIL import Image

from robot_planner.ai_vision import DatasetStore, point_on_part_top, top_face_centre
from robot_planner.lens import _distort, distortion_from_report, normalized_ray


ROOT = Path(__file__).resolve().parents[1]
# The coefficients the Gemini 335 reported on the cell (capture ed4807e2).
GEMINI = {
    "model": "OBCameraDistortionModel.BROWN_CONRADY_K6",
    "k1": 0.006656015291810036, "k2": -0.04678471013903618, "k3": 0.032166074961423874,
    "k4": 0.0, "k5": 0.0, "k6": 0.0,
    "p1": -0.0007092318846844137, "p2": -9.480590233579278e-05,
}
FX, FY, CX, CY = 690.76, 690.52, 644.66, 364.82


class LensTests(unittest.TestCase):
    def test_undistortion_inverts_the_camera_model(self):
        d = distortion_from_report({"rgb_distortion": GEMINI})
        for x, y in ((0.0, 0.0), (0.3, -0.2), (0.9, 0.5), (-0.85, -0.5)):
            xd, yd = _distort(x, y, d)
            u, v = FX * xd + CX, FY * yd + CY
            rx, ry = normalized_ray(u, v, FX, FY, CX, CY, d)
            self.assertAlmostEqual(rx, x, places=6)
            self.assertAlmostEqual(ry, y, places=6)

    def test_the_correction_is_small_in_the_middle_and_grows_to_the_corner(self):
        d = distortion_from_report({"rgb_distortion": GEMINI})

        def shift_px(u, v):
            x, y = normalized_ray(u, v, FX, FY, CX, CY, d)
            return math.hypot(x - (u - CX) / FX, y - (v - CY) / FY) * FX

        self.assertLess(shift_px(700, 400), 0.2)
        self.assertGreater(shift_px(1270, 715), 2.0)

    def test_no_coefficients_is_the_pinhole_model(self):
        self.assertEqual(normalized_ray(744.66, 364.82, FX, FY, CX, CY, None), ((744.66 - CX) / FX, 0.0))
        self.assertIsNone(distortion_from_report({"rgb_distortion": {"model": "NONE"}}))


class TopFaceTests(unittest.TestCase):
    MAPPING = {"plane": [0.0, 0.0, -1.0, 0.50], "fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}

    def test_corners_of_a_square_under_the_camera_give_its_centre(self):
        corners = [[300.0, 220.0], [340.0, 220.0], [340.0, 260.0], [300.0, 260.0]]
        detection = {"center_px": [320.0, 240.0], "corners_px": corners}
        centre = top_face_centre(self.MAPPING, detection, 0.067, np.eye(4).tolist())
        self.assertAlmostEqual(centre[0], 0.0, places=6)
        self.assertAlmostEqual(centre[1], 0.0, places=6)
        self.assertAlmostEqual(centre[2], 0.5 - 0.067, places=6)

    def test_without_corners_the_box_centre_is_projected(self):
        detection = {"center_px": [420.0, 240.0]}
        centre = top_face_centre(self.MAPPING, detection, 0.0, np.eye(4).tolist())
        self.assertEqual(centre, point_on_part_top(self.MAPPING, [420.0, 240.0], 0.0, np.eye(4).tolist()))


class TimeSplitTests(unittest.TestCase):
    def test_the_latest_fifth_is_the_validation_set(self):
        folder = ROOT / "tmp" / f"test-split-{uuid4().hex}"
        folder.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, folder, True)
        color = folder / "color.png"
        Image.new("RGB", (100, 100), (90, 90, 90)).save(color)
        store = DatasetStore(folder)
        items = []
        for _ in range(10):
            item = store.add_capture("part", "Part", "eye_in_hand", color, [0, 0, 1, 1], [], {})
            store.confirm("part", "Part", "eye_in_hand", item["id"], [[[10, 10], [40, 10], [40, 30], [10, 30]]])
            items.append(item["id"])
        store.export("part", "Part", "eye_in_hand", folder / "out")
        exported = json.loads((folder / "out" / "dataset.json").read_text())
        splits = [entry["split"] for entry in exported["items"]]
        self.assertEqual(splits, ["train"] * 8 + ["val"] * 2)
        self.assertTrue(exported["items"][-1]["image"].endswith(f"{items[-1]}.png"))


if __name__ == "__main__":
    unittest.main()
