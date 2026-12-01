"""Synthetic pose, rejection, masking and runtime tests for GPM."""

import math
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

try:
    import cv2
except ImportError as error:
    cv2 = None
    CV2_ERROR = str(error)

if cv2 is not None:
    from robot_planner.vision_tools import gpm
    from robot_planner.vision_tools.common import VisionError, overlap


def training_image():
    image = np.full((160, 180), 28, np.uint8)
    polygon = np.array([[40, 46], [120, 46], [120, 64], [139, 64], [139, 103],
                        [102, 103], [102, 116], [40, 116]], np.int32)
    cv2.fillPoly(image, [polygon], 220)
    cv2.circle(image, (64, 70), 10, 28, -1)
    cv2.rectangle(image, (85, 86), (102, 101), 28, -1)
    return image


def instance(image, center, degrees, scale=1, size=(480, 360)):
    angle = math.radians(degrees)
    c, s = math.cos(angle) * scale, math.sin(angle) * scale
    matrix = np.array([[c, -s, center[0] - c * 90 + s * 80],
                       [s, c, center[1] - s * 90 - c * 80]])
    return cv2.warpAffine(image, matrix, size, flags=cv2.INTER_LINEAR, borderValue=28)


@unittest.skipIf(cv2 is None, "OpenCV is unavailable: " + (CV2_ERROR if cv2 is None else ""))
class GpmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = training_image()
        cls.window = {"center_px": [90, 80], "size_px": [110, 90], "angle_rad": 0}
        cls.model = gpm.teach(cls.source, cls.window, contrast_min=20)

    def process(self, **params):
        return {"type": "gpm", "model_id": 7, "search_window": [0, 0, 1, 1],
                "params": {"contrast_min": 15, "scale_pct": [90, 110], "score_min": 70,
                           "timeout_ms": 10000, "max_parts": 8, **params}}

    def assert_pose(self, part, center, degrees, scale, tolerance=.5):
        position_error = float(np.linalg.norm(np.array(part["center_px"]) - center))
        angle_error = abs((math.degrees(part["angle_rad"]) - degrees + 180) % 360 - 180)
        print(f"GPM pose angle={degrees:g} scale={scale:g}: position={position_error:.4f}px "
              f"angle={angle_error:.4f}deg score={part['score']:.2f}", flush=True)
        self.assertLess(position_error, tolerance)
        self.assertLess(angle_error, .5)
        self.assertAlmostEqual(part["scale"], scale, delta=.012)
        self.assertGreaterEqual(part["score"], 70)
        box = np.array(part["corners_px"])
        self.assertAlmostEqual(np.linalg.norm(box[1] - box[0]), part["size_px"][0], places=3)
        self.assertAlmostEqual(math.atan2(*(box[1] - box[0])[::-1]), part["angle_rad"], places=5)

    def test_pose_rotation_scale_lighting_and_noise(self):
        rng = np.random.default_rng(301)
        for degrees, scale in [(-179, .9), (-131, 1.03), (-82, 1.1), (-37, .95),
                               (0, 1), (28, 1.07), (91, .92), (147, 1.1), (179, 1)]:
            with self.subTest(degrees=degrees, scale=scale):
                center = [239.35, 176.2]
                image = instance(self.source, center, degrees, scale)
                image = np.clip(image.astype(float) * .72 + 31 + rng.normal(0, 1.2, image.shape), 0, 255).astype(np.uint8)
                found = gpm.find(image, self.model, self.process())
                self.assertFalse(found["timed_out"])
                self.assertEqual(len(found["parts"]), 1)
                self.assert_pose(found["parts"][0], center, degrees, scale)

    def test_occlusion_distractors_and_multiple_instances(self):
        first = instance(self.source, [160.3, 158.2], -47, .98, (720, 430))
        second = instance(self.source, [487.2, 296.4], 116, 1.06, (720, 430))
        image = np.maximum(first, second)
        cv2.rectangle(image, (129, 122), (145, 164), 28, -1)
        cv2.circle(image, (520, 95), 37, 220, -1)
        cv2.rectangle(image, (300, 105), (370, 170), 220, -1)
        found = gpm.find(image, self.model, self.process())
        self.assertEqual(len(found["parts"]), 2)
        ordered = sorted(found["parts"], key=lambda part: part["center_px"][0])
        self.assert_pose(ordered[0], [160.3, 158.2], -47, .98)
        self.assert_pose(ordered[1], [487.2, 296.4], 116, 1.06)
        self.assertLess(overlap(ordered[0]["corners_px"], ordered[1]["corners_px"]), 1)
        distractors = np.full((360, 480), 28, np.uint8)
        cv2.circle(distractors, (130, 130), 43, 220, -1)
        cv2.rectangle(distractors, (280, 180), (380, 250), 220, -1)
        self.assertEqual(gpm.find(distractors, self.model, self.process())["parts"], [])

    def test_ignore_polarity(self):
        image = 255 - instance(self.source, [240.1, 177.3], 53, 1)
        self.assertEqual(gpm.find(image, self.model, self.process())["parts"], [])
        found = gpm.find(image, self.model, self.process(ignore_polarity=True))
        self.assertEqual(len(found["parts"]), 1)
        self.assert_pose(found["parts"][0], [240.1, 177.3], 53, 1)

    def test_masks_origin_rotated_teach_save_and_warning(self):
        rotated = instance(self.source, [90, 80], 25, 1, (180, 160))
        model = gpm.teach(rotated, {**self.window, "angle_rad": math.radians(25)},
                          training_mask=[[45, 40, 5, 5]], origin_px=[94, 82], contrast_min=15)
        with tempfile.TemporaryDirectory(prefix="vision-gpm-") as folder:
            path = Path(folder) / "model.npz"
            gpm.save(model, path)
            loaded = gpm.load(path)
        found = gpm.find(rotated, loaded, self.process(angle_deg=[20, 30], scale_pct=[100, 100]))
        self.assertEqual(len(found["parts"]), 1)
        self.assert_pose(found["parts"][0], [94, 82], 25, 1)
        process = self.process()
        process["runtime_mask"] = [[0, 0, 1, 1]]
        self.assertEqual(gpm.find(rotated, model, process)["parts"], [])
        tiny = np.zeros((32, 32), np.uint8)
        cv2.rectangle(tiny, (12, 12), (17, 17), 255, -1)
        small = gpm.teach(tiny, {"center_px": [16, 16], "size_px": [20, 20]})
        self.assertEqual(gpm.teach_result(small)["warning"], "VISION_MODEL_FEW_POINTS")
        with self.assertRaises(VisionError) as error:
            gpm.teach(np.zeros((32, 32), np.uint8), {"center_px": [16, 16], "size_px": [20, 20]})
        self.assertEqual(error.exception.code, "VISION_MODEL_EMPTY")

    def test_large_image_runtime_and_timeout(self):
        image = instance(self.source, [651.25, 371.4], -113, 1.04, (1280, 720))
        process = self.process()
        process["search_window"] = [.25, 0, .5, 1]
        started = time.perf_counter()
        found = gpm.find(image, self.model, process)
        elapsed = time.perf_counter() - started
        print(f"GPM 1280x720 half-image full rotation: {elapsed * 1000:.2f}ms", flush=True)
        self.assertLess(elapsed, 1.5)
        self.assertEqual(len(found["parts"]), 1)
        self.assert_pose(found["parts"][0], [651.25, 371.4], -113, 1.04)
        limited = gpm.find(image, self.model, self.process(timeout_ms=100))
        self.assertTrue(limited["timed_out"])
        self.assertLess(limited["time_ms"], 500)


if __name__ == "__main__":
    unittest.main()
