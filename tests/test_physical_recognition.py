"""Physical selection requires a learned visual match before any pick skill."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from robot_planner.physical import PhysicalMoveAll, PhysicalRunError


class RecordingSockets:
    def __init__(self):
        self.skills = []

    def dispatch(self, skill, params=None, **kwargs):
        self.skills.append(skill)
        return {"state": "completed"}


class PhysicalRecognitionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.assets = Path(self.temporary.name)
        self.bundle = self.assets / "capture.rgbd"
        self.bundle.mkdir()
        self.sample_id = "a" * 32
        self._image("vertical", self.assets / f"{self.sample_id}.png")
        self.profile = {
            "id": "taught-part",
            "dimensions_mm": [40, 40, 16],
            "tolerances_mm": [2, 2, 2],
            "samples": [{"asset_id": self.sample_id, "roi": [0.26, 0.26, 0.48, 0.48]}],
            "confidence_min": 0.85,
            "orientations": "flat",
        }
        self.candidate = {
            "candidate_id": "candidate-1",
            "dimensions_m": [0.04, 0.04, 0.016],
            "bbox_px": [30, 30, 40, 40],
            "position_base_m": [0.4, 0.1, 0.2],
            "confidence": 0.95,
        }
        self.asset = {
            "asset_id": "capture",
            "bundle": self.bundle,
            "capture": {"aligned": True},
        }

    @staticmethod
    def _image(pattern, path):
        image = Image.new("RGB", (100, 100), "white")
        draw = ImageDraw.Draw(image)
        for position in range(30, 70, 8):
            if pattern == "vertical":
                draw.rectangle((position, 30, position + 3, 69), fill="black")
            else:
                draw.rectangle((30, position, 69, position + 3), fill="black")
        image.save(path)

    def test_only_learned_appearance_matches_at_equal_dimensions(self):
        self._image("vertical", self.bundle / "color.png")
        classification = PhysicalMoveAll._classify_candidates(self.asset, [self.candidate], self.profile)
        self.assertEqual(len(classification["matches"]), 1)
        self._image("horizontal", self.bundle / "color.png")
        classification = PhysicalMoveAll._classify_candidates(self.asset, [self.candidate], self.profile)
        self.assertEqual(classification["matches"], [])
        self.assertEqual(classification["unmatched_count"], 1)

    def test_unmatched_part_never_reaches_pick_and_all_mode_completes(self):
        self._image("horizontal", self.bundle / "color.png")
        sockets = RecordingSockets()
        results = iter([
            {"candidates": [self.candidate], "empty_confirmed": False},
        ])
        runner = PhysicalMoveAll(
            sockets,
            lambda location: self.asset,
            lambda asset, inspect: next(results),
            lambda kind, payload: None,
            {},
        )
        result = runner.run("run-1", self.profile, {}, {"inspect_a": {}, "inspect_b": {}})
        self.assertEqual(result, {"state": "completed", "transferred": 0, "completion_reason": "LEARNED_PARTS_EXHAUSTED", "unmatched_count": 1})
        self.assertEqual(sockets.skills, ["inspect_b", "inspect_a", "safe_home"])

    def test_requested_count_above_old_limit_is_valid_but_unmet(self):
        self._image("horizontal", self.bundle / "color.png")
        sockets = RecordingSockets()
        results = iter([
            {"candidates": [self.candidate], "empty_confirmed": False},
        ])
        runner = PhysicalMoveAll(
            sockets,
            lambda location: self.asset,
            lambda asset, inspect: next(results),
            lambda kind, payload: None,
            {},
        )
        with self.assertRaisesRegex(PhysicalRunError, "PHYSICAL_TARGET_COUNT_UNMET"):
            runner.run("run-1", self.profile, {}, {"inspect_a": {}, "inspect_b": {}}, 101)
        self.assertNotIn("pick", sockets.skills)

    def test_selected_part_must_remain_at_previewed_position(self):
        self._image("vertical", self.bundle / "color.png")
        sockets = RecordingSockets()
        runner = PhysicalMoveAll(
            sockets,
            lambda location: self.asset,
            lambda asset, inspect: {
                "candidates": [self.candidate],
                "empty_confirmed": False,
                "uncertain": False,
            },
            lambda kind, payload: None,
            {},
        )
        with self.assertRaisesRegex(PhysicalRunError, "PHYSICAL_PREVIEW_STALE"):
            runner.run(
                "run-1", self.profile, {},
                {"inspect_a": {}, "inspect_b": {}}, 1,
                selected_position_base_m=[1.0, 1.0, 1.0],
            )
        self.assertNotIn("approach_pick", sockets.skills)

    def test_missing_alignment_rejects_matching(self):
        self._image("vertical", self.bundle / "color.png")
        self.asset["capture"]["aligned"] = False
        with self.assertRaisesRegex(PhysicalRunError, "PHYSICAL_RGBD_NOT_ALIGNED"):
            PhysicalMoveAll._classify_candidates(self.asset, [self.candidate], self.profile)

    def test_single_part_releases_at_taught_point_above_box(self):
        sockets = RecordingSockets()
        observations = iter([
            {"candidates": [self.candidate], "empty_confirmed": False, "uncertain": False},
            {"candidates": [], "empty_confirmed": True, "uncertain": False},
        ])
        runner = PhysicalMoveAll(
            sockets,
            lambda location: self.asset,
            lambda asset, inspect: next(observations),
            lambda kind, payload: None,
            {"vacuum_cup_diameter_mm": 30},
        )
        manipulation = {
            "orientation_xyzw": [0, 0, 0, 1],
            "approach_m": 0.05,
            "grasp_m": 0.0,
        }
        cell = {"inspect_a": {}, "inspect_b": {"detection_region": [0, 0, 1, 1]}}
        with patch.object(PhysicalMoveAll, "_classify_candidates", return_value={
            "matches": [{**self.candidate, "match_score": 0.98}],
            "uncertain_count": 0,
            "unmatched_count": 0,
        }), patch("robot_planner.physical.verify_new_object", return_value={"verified": True}):
            result = runner.run("run-1", self.profile, manipulation, cell, 1)
        self.assertEqual(result["transferred"], 1)
        self.assertEqual(sockets.skills, [
            "inspect_b", "inspect_a", "approach_pick", "pick", "retreat",
            "inspect_a", "move_above_b", "drop", "inspect_b", "safe_home",
        ])

    def test_vacuum_cup_must_fit_part_before_approach(self):
        self._image("vertical", self.bundle / "color.png")
        sockets = RecordingSockets()
        runner = PhysicalMoveAll(
            sockets,
            lambda location: self.asset,
            lambda asset, inspect: {
                "candidates": [self.candidate], "empty_confirmed": False, "uncertain": False,
            },
            lambda kind, payload: None,
            {"vacuum_cup_diameter_mm": 45},
        )
        with self.assertRaisesRegex(PhysicalRunError, "PHYSICAL_VACUUM_FOOTPRINT_TOO_SMALL"):
            runner.run("run-1", self.profile, {}, {"inspect_a": {}, "inspect_b": {}}, 1)
        self.assertNotIn("approach_pick", sockets.skills)

    def test_low_detection_confidence_is_uncertain_and_does_not_pick(self):
        self._image("vertical", self.bundle / "color.png")
        self.candidate["confidence"] = 0.8
        classification = PhysicalMoveAll._classify_candidates(self.asset, [self.candidate], self.profile)
        self.assertEqual(classification["matches"], [])
        self.assertEqual(classification["uncertain_count"], 1)
