"""AI vision on the server: dataset store, the match with depth, the run hook."""

import json
import math
from pathlib import Path
import shutil
import unittest
from uuid import uuid4

import numpy as np
from PIL import Image

from robot_planner.ai_vision import (
    AiVisionError,
    DatasetStore,
    match_detections,
    point_on_part_top,
)
from robot_planner.physical import PhysicalMoveAll
from robot_planner.rgbd import detect_parts, foreground_map


ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ROOT / "recordings" / "preview_debug"
CAPS = "15280a9d5f464174a84f8a518ee6f66b"


def scratch():
    folder = ROOT / "tmp" / f"test-ai-{uuid4().hex}"
    folder.mkdir(parents=True)
    return folder


class DatasetStoreTests(unittest.TestCase):
    def setUp(self):
        self.folder = scratch()
        self.addCleanup(shutil.rmtree, self.folder, True)
        self.store = DatasetStore(self.folder)
        self.color = self.folder / "color.png"
        Image.new("RGB", (200, 100), (90, 90, 90)).save(self.color)

    def capture(self):
        return self.store.add_capture("part", "Part", "eye_in_hand", self.color, [0.25, 0.0, 0.5, 1.0], [], {})

    def test_capture_is_cropped_to_the_region_and_waits_for_confirmation(self):
        item = self.capture()
        self.assertEqual(item["size_px"], [100, 100])
        self.assertFalse(item["confirmed"])
        with Image.open(self.store.folder("part", "eye_in_hand") / item["image"]) as image:
            self.assertEqual(image.size, (100, 100))

    def test_confirmed_boxes_become_normalised_obb_lines(self):
        item = self.capture()
        self.store.confirm("part", "Part", "eye_in_hand", item["id"], [[[10, 20], [60, 20], [60, 40], [10, 40]]])
        line = (self.store.folder("part", "eye_in_hand") / item["label"]).read_text().split()
        self.assertEqual(line[0], "0")
        self.assertEqual([float(v) for v in line[1:]], [0.1, 0.2, 0.6, 0.2, 0.6, 0.4, 0.1, 0.4])

    def test_bad_boxes_are_refused(self):
        item = self.capture()
        for boxes in ([[[1, 2], [3, 4], [5, 6]]], [[["a", 2], [3, 4], [5, 6], [7, 8]]], "x"):
            with self.assertRaises(AiVisionError):
                self.store.confirm("part", "Part", "eye_in_hand", item["id"], boxes)

    def test_export_takes_confirmed_items_and_needs_enough_labelled_images(self):
        items = [self.capture() for _ in range(5)]
        box = [[[10, 20], [60, 20], [60, 40], [10, 40]]]
        for item in items[:3]:
            self.store.confirm("part", "Part", "eye_in_hand", item["id"], box)
        with self.assertRaises(AiVisionError):
            self.store.export("part", "Part", "eye_in_hand", self.folder / "out1")
        self.store.confirm("part", "Part", "eye_in_hand", items[3]["id"], box)
        self.store.confirm("part", "Part", "eye_in_hand", items[4]["id"], [])
        count = self.store.export("part", "Part", "eye_in_hand", self.folder / "out2")
        self.assertEqual(count, 5)
        exported = json.loads((self.folder / "out2" / "dataset.json").read_text())
        self.assertEqual(exported["schema"], "AiVisionDataset.v1")
        self.assertEqual(len(exported["items"]), 5)

    def test_unsafe_names_are_refused(self):
        for name in ("../x", "a/b", ""):
            with self.assertRaises(AiVisionError):
                self.store.folder(name, "eye_in_hand")


class GeometryTests(unittest.TestCase):
    def test_ray_meets_the_plane_raised_by_the_part_height(self):
        # Camera looking straight down at a plate 0.30 m away; the plane's
        # normal points to the camera, so height above it is -z + 0.30.
        mapping = {"plane": [0.0, 0.0, -1.0, 0.30], "fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
        identity = np.eye(4).tolist()
        point = point_on_part_top(mapping, [420.0, 240.0], 0.015, identity)
        self.assertAlmostEqual(point[2], 0.285, places=6)
        self.assertAlmostEqual(point[0], (420.0 - 320.0) / 500.0 * 0.285, places=6)


class RecordedMatchTests(unittest.TestCase):
    def setUp(self):
        folder = RECORDINGS / CAPS
        if not (folder / f"{CAPS}.rgbd").is_dir():
            self.skipTest("recorded capture is absent")
        self.bundle = folder / f"{CAPS}.rgbd"
        self.cell = json.loads((folder / "cell_inspect_a.json").read_text())
        self.region = self.cell["detection_region"]
        detection = detect_parts(self.bundle, {"camera_to_base": self.cell["camera_to_base"]}, self.region)
        self.candidates = [c if isinstance(c, dict) else c.value() for c in detection["candidates"]]
        self.assertGreaterEqual(len(self.candidates), 3)

    def detections_at_candidates(self, score=0.9):
        return [
            {"score": score, "center_px": list(c["centroid_px"]), "angle_rad": 0.0}
            for c in self.candidates if not c["clipped"]
        ]

    def test_detections_on_depth_objects_are_matched_near_the_depth_position(self):
        detections = self.detections_at_candidates()
        result = match_detections(
            self.bundle, self.region, detections, self.candidates, self.cell["camera_to_base"], 0.015, 0.5
        )
        self.assertEqual(len(result["matches"]), len(detections))
        for match in result["matches"]:
            gap = math.dist(match["position_base_m"][:2], match["depth_position_base_m"][:2])
            # The centroid pixel is the same; only the height model differs.
            self.assertLess(gap, 0.004)

    def test_a_detection_without_a_depth_object_is_never_picked(self):
        mapping = foreground_map(self.bundle, self.region)
        x0, y0 = mapping["origin"]
        empty = {"score": 0.99, "center_px": [x0 + 3.0, y0 + 3.0], "angle_rad": 0.0}
        result = match_detections(
            self.bundle, self.region, [empty], self.candidates, self.cell["camera_to_base"], 0.015, 0.5
        )
        self.assertEqual(result["matches"], [])
        self.assertEqual(result["detections"][0]["verdict"], "no_depth_object")
        self.assertEqual(result["unmatched_count"], len([c for c in self.candidates if not c["clipped"]]))

    def test_a_second_detection_of_the_same_object_is_a_duplicate(self):
        first = self.detections_at_candidates()[0]
        second = dict(first, score=0.6)
        result = match_detections(
            self.bundle, self.region, [first, second], self.candidates, self.cell["camera_to_base"], 0.015, 0.5
        )
        self.assertEqual(len(result["matches"]), 1)
        self.assertEqual(sorted(r["verdict"] for r in result["detections"]), ["duplicate", "match"])

    def test_low_scores_are_not_picked(self):
        result = match_detections(
            self.bundle, self.region, self.detections_at_candidates(score=0.3), self.candidates,
            self.cell["camera_to_base"], 0.015, 0.5,
        )
        self.assertEqual(result["matches"], [])


class RunHookTests(unittest.TestCase):
    def test_run_loop_uses_the_classifier_it_is_given(self):
        def chosen(*_):
            return {}
        runner = PhysicalMoveAll(None, None, None, None, {}, classify=chosen)
        self.assertIs(runner.classify, chosen)
        default = PhysicalMoveAll(None, None, None, None, {})
        self.assertIsNone(default.classify)


if __name__ == "__main__":
    unittest.main()
