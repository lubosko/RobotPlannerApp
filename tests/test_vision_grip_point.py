"""Vision process grip point confirmed by depth anywhere in the outline (T-110).

The scene copies the yellow ear tag of 2026-11-30: a flat tag 2 mm thick lies
on the plate and only its pin (9 mm) stands out of the plate for depth.  The
GPM origin is the grip point; the operator puts it on the flat tag, away from
the pin.  The plate is at 287 mm, the camera looks straight down and the
camera frame is the robot base, so the base Z of a point is its camera depth.
"""

from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path
from uuid import uuid4

import numpy as np

from robot_planner.ai_vision import grip_height_m, match_detections, match_vision_detections
from robot_planner.rgbd import detect_parts, foreground_map

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 640, 360
FX = FY = 690.0
CX, CY = WIDTH / 2.0, HEIGHT / 2.0
PLATE_MM = 287
PIN_MM = PLATE_MM - 9
TAG_MM = PLATE_MM - 2
PIN_CENTRE = (320, 110)
TAG_BOX = (130, 300, 260, 380)  # top, bottom, left, right in pixels
REGION = [0.05, 0.05, 0.9, 0.9]
IDENTITY = np.eye(4).tolist()


def outline(top, bottom, left, right):
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


class GripPointTests(unittest.TestCase):
    def setUp(self):
        self.folder = ROOT / "tmp" / f"test-grip-{uuid4().hex}"
        self.addCleanup(shutil.rmtree, self.folder, True)
        depth = np.full((HEIGHT, WIDTH), PLATE_MM, dtype=np.uint16)
        top, bottom, left, right = TAG_BOX
        depth[top:bottom, left:right] = TAG_MM
        y, x = np.indices(depth.shape)
        pin = (x - PIN_CENTRE[0]) ** 2 + (y - PIN_CENTRE[1]) ** 2 <= 17 ** 2
        depth[pin] = PIN_MM
        self.depth = depth
        self.write(depth)

    def write(self, depth):
        self.folder.mkdir(parents=True, exist_ok=True)
        np.save(self.folder / "depth_raw.npy", depth)
        (self.folder / "report.json").write_text(
            json.dumps({"depth": {"scale_mm": 1.0},
                        "projection_intrinsic": {"fx": FX, "fy": FY, "cx": CX, "cy": CY}}),
            encoding="utf-8",
        )

    def candidates(self):
        detection = detect_parts(self.folder, {"camera_to_base": IDENTITY}, REGION)
        found = [c if isinstance(c, dict) else c.value() for c in detection["candidates"]]
        self.assertEqual(len(found), 1, "depth must see only the pin")
        return found

    def detection(self, grip, score=0.9, corners=None):
        return {"score": score, "center_px": list(grip), "angle_rad": 0.0, "size_px": [120, 250],
                "corners_px": corners or outline(80, 300, 260, 380)}

    def match(self, detections):
        return match_vision_detections(self.folder, REGION, detections, self.candidates(), IDENTITY)

    def test_grip_on_the_flat_tag_is_confirmed_by_the_pin_inside_the_outline(self):
        result = self.match([self.detection((320, 230))])
        self.assertEqual(result["detections"][0]["verdict"], "match")
        self.assertEqual(len(result["matches"]), 1)
        match = result["matches"][0]
        # Gripped on the tag 2 mm above the plate, not at the pin's 9 mm.
        self.assertAlmostEqual(match["grip_height_m"], 0.002, delta=0.0006)
        self.assertAlmostEqual(match["position_base_m"][2], TAG_MM / 1000.0, delta=0.0006)
        self.assertAlmostEqual(match["position_base_m"][0], (320 - CX) / FX * TAG_MM / 1000.0, places=4)
        self.assertAlmostEqual(match["position_base_m"][1], (230 - CY) / FY * TAG_MM / 1000.0, places=4)
        self.assertEqual(result["method"], "vision_process")

    def test_grip_on_the_pin_takes_the_pin_height(self):
        result = self.match([self.detection(PIN_CENTRE)])
        self.assertEqual(result["detections"][0]["verdict"], "match")
        self.assertAlmostEqual(result["matches"][0]["grip_height_m"], 0.009, delta=0.0006)

    def test_an_outline_without_a_depth_object_is_never_picked(self):
        empty = self.detection((120, 250), corners=outline(200, 300, 60, 180))
        result = self.match([empty])
        self.assertEqual(result["matches"], [])
        self.assertEqual(result["detections"][0]["verdict"], "no_depth_object")
        self.assertEqual(result["unmatched_count"], 1)

    def test_a_grip_point_outside_the_region_is_never_picked(self):
        result = self.match([self.detection((5, 230))])
        self.assertEqual(result["detections"][0]["verdict"], "outside_region")

    def test_a_second_outline_around_the_same_pin_is_a_duplicate(self):
        result = self.match([self.detection((320, 230)), self.detection((300, 240), score=0.7)])
        self.assertEqual(len(result["matches"]), 1)
        self.assertEqual(sorted(r["verdict"] for r in result["detections"]), ["duplicate", "match"])

    def test_no_depth_at_the_grip_point_refuses_instead_of_guessing(self):
        holed = self.depth.copy()
        holed[210:250, 300:340] = 0
        self.write(holed)
        result = self.match([self.detection((320, 230))])
        self.assertEqual(result["matches"], [])
        self.assertEqual(result["detections"][0]["verdict"], "grip_height_unmeasured")

    def plate_fit(self):
        # The run of 2026-11-30: markers lowered every point by 6.5 mm and
        # shifted it; a slope in Y makes Z depend on where the point lies.
        return {"centre_m": [0.0, 0.0], "rotation_deg": 0.0, "translation_m": [-0.0014, -0.0091],
                "z_offset_m": -0.0065, "z_plane": [-0.0065, 0.0, -0.0278]}

    def test_the_grip_point_gets_the_plate_correction_of_its_depth_object(self):
        plain = self.match([self.detection((320, 230))])["matches"][0]["position_base_m"]
        candidates = [dict(c, plate_fit=self.plate_fit()) for c in self.candidates()]
        result = match_vision_detections(self.folder, REGION, [self.detection((320, 230))], candidates, IDENTITY)
        corrected = result["matches"][0]["position_base_m"]
        self.assertAlmostEqual(corrected[0], plain[0] - 0.0014, places=6)
        self.assertAlmostEqual(corrected[1], plain[1] - 0.0091, places=6)
        # Z by the plane at the grip point's own Y, not at the pin's.
        self.assertAlmostEqual(corrected[2], plain[2] - 0.0065 - 0.0278 * plain[1], places=6)

    def test_ai_vision_points_get_the_plate_correction_too(self):
        candidates = self.candidates()
        detection = {"score": 0.9, "center_px": list(PIN_CENTRE), "angle_rad": 0.0}
        plain = match_detections(self.folder, REGION, [detection], candidates, IDENTITY, 0.009, 0.5)
        fitted = [dict(c, plate_fit=self.plate_fit()) for c in candidates]
        corrected = match_detections(self.folder, REGION, [detection], fitted, IDENTITY, 0.009, 0.5)
        before = plain["matches"][0]["position_base_m"]
        after = corrected["matches"][0]["position_base_m"]
        self.assertAlmostEqual(after[2], before[2] - 0.0065 - 0.0278 * before[1], places=6)

    def test_height_below_the_plate_reads_as_zero(self):
        mapping = foreground_map(self.folder, REGION)
        self.assertAlmostEqual(grip_height_m(mapping, (100, 300)), 0.0, delta=0.0005)
        self.assertIsNone(grip_height_m(mapping, (mapping["origin"][0], mapping["origin"][1])))


if __name__ == "__main__":
    unittest.main()
