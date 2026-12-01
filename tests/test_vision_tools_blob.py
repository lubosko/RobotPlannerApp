"""Analytic moments, segmentation, filtering and teaching tests for blobs."""

import math
import unittest

import numpy as np

try:
    import cv2
except ImportError as error:
    cv2 = None
    CV2_ERROR = str(error)

if cv2 is not None:
    from robot_planner.vision_tools import blob
    from robot_planner.vision_tools.common import VisionError


@unittest.skipIf(cv2 is None, "OpenCV is unavailable: " + (CV2_ERROR if cv2 is None else ""))
class BlobTests(unittest.TestCase):
    def find(self, image, **params):
        return blob.find(image, {"type": "blob", "params": {"threshold_mode": "fixed", "threshold": [128], **params}})["parts"]

    def test_circle_and_rectangle_features(self):
        image = np.zeros((300, 500), np.uint8)
        cv2.circle(image, (100, 150), 50, 255, -1)
        image[110:170, 280:400] = 255
        parts = self.find(image)
        self.assertEqual(len(parts), 2)
        circle, rectangle = sorted(parts, key=lambda part: part["center_px"][0])
        f = circle["features"]
        self.assertAlmostEqual(f["area_px"], math.pi * 50 ** 2, delta=50)
        # Chain-code perimeter on a pixel grid overestimates a circle by ~5%.
        self.assertAlmostEqual(f["perimeter_px"], 2 * math.pi * 50, delta=20)
        self.assertAlmostEqual(f["circularity"], 1, delta=.11)
        self.assertAlmostEqual(f["semi_major_px"], 50, delta=.2)
        self.assertAlmostEqual(f["semi_minor_px"], 50, delta=.2)
        self.assertAlmostEqual(f["elongation"], 1, places=6)
        f = rectangle["features"]
        self.assertEqual(f["area_px"], 7200)
        self.assertAlmostEqual(f["perimeter_px"], 2 * (119 + 59), places=4)
        self.assertAlmostEqual(f["circularity"], 4 * math.pi * 7200 / 356 ** 2, places=6)
        self.assertAlmostEqual(f["semi_major_px"], 2 * math.sqrt((120 ** 2 - 1) / 12), places=5)
        self.assertAlmostEqual(f["semi_minor_px"], 2 * math.sqrt((60 ** 2 - 1) / 12), places=5)
        self.assertAlmostEqual(f["elongation"], 2, delta=.001)

    def test_every_feature_filter_and_teach_ranges(self):
        image = np.zeros((160, 200), np.uint8)
        image[40:100, 50:150] = 255
        values = self.find(image)[0]["features"]
        for feature, value in values.items():
            with self.subTest(feature=feature):
                self.assertEqual(len(self.find(image, **{feature: [value * .99, value * 1.01]})), 1)
                self.assertEqual(self.find(image, **{feature: [value * 1.01, value * 2]}), [])
        params = {name: [0, 1] for name in values}
        taught = blob.teach(image, [0, 0, 1, 1], params, [60, 60])
        self.assertEqual(set(taught["ranges"]), set(values))
        for name, value in values.items():
            self.assertEqual(taught["ranges"][name], [value * .8, value * 1.2])
        self.assertEqual(blob.teach(image, [0, 0, 1, 1], {}, [60, 60])["ranges"], {})

    def test_polarity_dual_and_otsu(self):
        image = np.full((180, 240), 120, np.uint8)
        image[30:70, 30:70] = 240
        image[100:140, 160:200] = 10
        self.assertEqual(len(self.find(image, threshold=[180])), 1)
        self.assertEqual(len(self.find(image, threshold=[60], polarity="black_on_white")), 1)
        self.assertEqual(len(self.find(image, threshold_mode="dual", threshold=[20, 180], polarity="black_on_white")), 2)
        both = self.find(image, threshold_mode="dual", threshold=[20, 180], polarity="both")
        self.assertEqual(len(both), 2)
        image[image == 120] = 10
        self.assertEqual(len(self.find(image, threshold_mode="auto")), 1)

    def test_morphology_and_touching_window_masks(self):
        image = np.zeros((100, 140), np.uint8)
        image[30:70, 40:100] = 255
        area = self.find(image)[0]["features"]["area_px"]
        for op, expected in (("erode", 36 * 56), ("dilate", 44 * 64)):
            self.assertEqual(self.find(image, morphology={"op": op, "count": 2})[0]["features"]["area_px"], expected)
        noisy = image.copy()
        noisy[10, 10] = 255
        self.assertEqual(len(self.find(noisy)), 2)
        self.assertEqual(len(self.find(noisy, morphology={"op": "open", "count": 1})), 1)
        hole = image.copy()
        hole[45, 60] = 0
        self.assertEqual(self.find(hole, morphology={"op": "close", "count": 1})[0]["features"]["area_px"], area)
        image[0:10, 0:10] = 255
        self.assertEqual(len(self.find(image)), 1)
        self.assertEqual(len(self.find(image, touching_window=True)), 2)
        process = {"type": "blob", "search_window": [.25, .2, .5, .6], "runtime_mask": [[0, 0, 1, 1]]}
        self.assertEqual(blob.find(image, process)["parts"], [])
        process["runtime_mask"] = []
        self.assertEqual(len(blob.find(image, process)["parts"]), 1)
        process["search_window"] = [.4, .2, .4, .6]
        self.assertEqual(blob.find(image, process)["parts"], [])

    def test_runtime_masks_are_normalised_to_the_whole_image(self):
        # Orchestrator review of T-080: docs/VISION_TOOLS.md and the Vision page
        # give run-time masks in whole-image coordinates, like the search window.
        image = np.zeros((200, 400), np.uint8)
        cv2.circle(image, (150, 100), 20, 255, -1)
        cv2.circle(image, (250, 100), 20, 255, -1)
        process = {"type": "blob", "search_window": [0.25, 0.1, 0.5, 0.8],
                   "runtime_mask": [[0.3, 0.3, 0.15, 0.4]]}
        parts = blob.find(image, process)["parts"]
        self.assertEqual([round(part["center_px"][0]) for part in parts], [250])

    def test_angle_methods_holes_and_invalid_seed(self):
        image = np.zeros((220, 260), np.uint8)
        cv2.fillPoly(image, [np.array([[50, 40], [190, 40], [190, 70], [90, 70], [90, 170], [50, 170]])], 255)
        inertia = self.find(image, angle_method="inertia")[0]
        rectangle = self.find(image, angle_method="min_rect")[0]
        self.assertGreater(abs(inertia["angle_rad"] - rectangle["angle_rad"]), .2)
        self.assertAlmostEqual(rectangle["angle_rad"], 0, places=5)
        rotated = np.zeros((220, 260), np.uint8)
        box = cv2.boxPoints(((130, 110), (120, 42), 32))
        cv2.fillPoly(rotated, [np.rint(box).astype(np.int32)], 255)
        for method in ("inertia", "min_rect"):
            part = self.find(rotated, angle_method=method)[0]
            self.assertAlmostEqual(math.degrees(part["angle_rad"]), 32, delta=.6)
        ring = np.zeros((150, 150), np.uint8)
        cv2.circle(ring, (75, 75), 40, 255, -1)
        cv2.circle(ring, (75, 75), 15, 0, -1)
        self.assertGreater(self.find(ring)[0]["features"]["perimeter_px"], 2 * math.pi * 40)
        with self.assertRaises(VisionError):
            blob.teach(ring, [0, 0, 1, 1], {}, [75, 75])


if __name__ == "__main__":
    unittest.main()
