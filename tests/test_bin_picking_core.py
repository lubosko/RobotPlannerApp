"""T-114: the bin-picking run method wired into the server and the run loop."""

import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

from robot_planner import bin_picking
from robot_planner.core import Planner, Rejected
from robot_planner.physical import PhysicalMoveAll

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ROOT / "recordings" / "bin_picking_2026-12-01"
MANIPULATION = {"orientation_xyzw": [0, 0, 0, 1], "approach_m": 0.1, "grasp_m": [0, 0, 0]}
IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
CELL = {"inspect_a": {"camera_to_base": IDENTITY}, "inspect_b": {}}


def spot(x, y, z):
    return {
        "candidate_id": f"bin-{x}-{y}-{z}",
        "position_base_m": [x, y, z],
        "dimensions_m": [0.03, 0.03, 0.01],
        "confidence": 1.0,
        "match_score": 0.6,
        "bbox_px": [0, 0, 10, 10],
        "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
        "orientation_meaningful": False,
    }


class Pile:
    """Buttons in a box: a pick removes the top one at that place only."""

    def __init__(self, parts):
        self.parts = list(parts)
        self.skills = []
        self.events = []
        self.looks = 0

    def dispatch(self, skill, params=None, **_kwargs):
        self.skills.append((skill, params or {}))
        if skill == "approach_pick":
            # The pick point lies below the top by the pick depth; the cup takes
            # the highest button under it.
            x, y = params["position_base_m"][:2]
            under = [item for item in self.parts if math.dist(item["position_base_m"][:2], (x, y)) < 0.002]
            self.parts.remove(max(under, key=lambda item: item["position_base_m"][2]))
        return {"state": "completed"}

    def detect(self, asset, inspect):
        self.looks += 1
        visible = sorted(self.parts, key=lambda item: -item["position_base_m"][2])
        return {"candidates": visible, "uncertain": False, "empty_confirmed": not visible}

    def runner(self, **options):
        runner = PhysicalMoveAll(
            type("Link", (), {"dispatch": lambda _self, *a, **k: self.dispatch(*a, **k)})(),
            lambda location: {"asset_id": "a" * 32, "bundle": Path("."), "capture": {"aligned": True}},
            self.detect,
            lambda kind, payload: self.events.append((kind, payload)),
            {},
            classify=Planner._classify_bin,
            **options,
        )
        return runner


def run(runner):
    return runner.run(
        "run", {"id": "BinBox1", "confidence_min": 0.85}, MANIPULATION, CELL, verify_transfer=False,
    )


BIN_OPTIONS = {"remains": bin_picking.candidate_remains, "batch_limit": 1}


class RunLoopTests(unittest.TestCase):
    def test_one_pick_per_capture(self):
        pile = Pile([spot(0.10, 0.4, 0.02), spot(0.20, 0.4, 0.02), spot(0.30, 0.4, 0.02)])
        result = run(pile.runner(**BIN_OPTIONS))
        self.assertEqual(result["transferred"], 3)
        batches = [payload["batch_size"] for kind, payload in pile.events if kind == "PhysicalBatchPlanned"]
        self.assertEqual(batches, [1, 1, 1])
        self.assertEqual(pile.looks, 4)

    def test_the_button_underneath_is_not_a_failed_pick(self):
        # The lower button lies 1 mm aside and 4 mm lower: 4.1 mm away in 3D,
        # which the old 5 mm rule takes for the same part picked in vain.
        top, below = spot(0.10, 0.4, 0.024), spot(0.101, 0.4, 0.020)
        pile = Pile([top, below])
        result = run(pile.runner(**BIN_OPTIONS))
        self.assertEqual(result["transferred"], 2)
        self.assertFalse([kind for kind, _ in pile.events if kind == "PhysicalPickNotEffective"])

        old = Pile([dict(top), dict(below)])
        run(old.runner())
        self.assertTrue([kind for kind, _ in old.events if kind == "PhysicalPickNotEffective"])

    def test_a_button_still_there_is_picked_again(self):
        class Sticky(Pile):
            def dispatch(self, skill, params=None, **kwargs):
                if skill == "approach_pick" and not getattr(self, "missed", False):
                    self.missed = True
                    self.skills.append((skill, params or {}))
                    return {"state": "completed"}
                return super().dispatch(skill, params, **kwargs)

        pile = Sticky([spot(0.10, 0.4, 0.024)])
        result = run(pile.runner(**BIN_OPTIONS))
        self.assertEqual(result["transferred"], 1)
        self.assertEqual(len([kind for kind, _ in pile.events if kind == "PhysicalPickNotEffective"]), 1)


class PlannerTests(unittest.TestCase):
    def test_bin_picking_is_a_recognition_method(self):
        self.assertIn("bin_picking", Planner.RECOGNITION_METHODS)
        for method in ("part", "classic", "ai_vision", "vision_process"):
            self.assertIn(method, Planner.RECOGNITION_METHODS)

    def test_the_cup_comes_from_the_tool_or_the_bin_default(self):
        planner = SimpleNamespace(BIN_DEFAULT_CUP_MM=Planner.BIN_DEFAULT_CUP_MM)
        choice = Planner._bin_choice(planner, {}, {"vacuum_cup_diameter_mm": 0.0})
        self.assertEqual(choice["cup_diameter_mm"], 30.0)
        self.assertEqual(choice["cup_source"], "bin_default")
        self.assertEqual(choice["params"], bin_picking.DEFAULT_PARAMS)
        choice = Planner._bin_choice(
            planner,
            {"bin_params": {"inner_rise_min_mm": 3, "inner_rise_max_mm": 12}},
            {"vacuum_cup_diameter_mm": 25.0},
        )
        self.assertEqual(choice["cup_diameter_mm"], 25.0)
        self.assertEqual(choice["cup_source"], "tool_profile")
        self.assertEqual(choice["params"]["inner_rise_max_mm"], 12)

    def test_invalid_parameters_are_refused_before_any_capture(self):
        planner = SimpleNamespace(BIN_DEFAULT_CUP_MM=30.0)
        for params in ({"max_tilt_deg": 31}, {"inner_rise_min_mm": 5, "inner_rise_max_mm": 4}, "x"):
            with self.assertRaises(Rejected) as caught:
                Planner._bin_choice(planner, {"bin_params": params}, {})
            self.assertEqual(caught.exception.args[0], "BIN_PARAMS_INVALID")

    def test_every_spot_is_a_match_ranked_by_its_seal(self):
        result = Planner._classify_bin(None, [dict(spot(0.1, 0.4, 0.02), confidence=0.44)], {"confidence_min": 0.85})
        self.assertEqual(result["method"], "bin_picking")
        match = result["matches"][0]
        self.assertEqual(match["confidence"], 1.0)
        self.assertEqual(match["seal_confidence"], 0.44)
        self.assertEqual(match["match_score"], 0.44)
        self.assertEqual(result["candidates"][0]["verdict"], "match")

    def test_the_other_methods_keep_their_detector_and_classification(self):
        planner = SimpleNamespace(_detect_physical=object(), _classify_bin=Planner._classify_bin)
        for method in ("part", "classic", "ai_vision", "vision_process", None):
            self.assertIs(Planner._detector_for(planner, method), planner._detect_physical)
        self.assertIsNot(Planner._detector_for(planner, "bin_picking", {}), planner._detect_physical)


@unittest.skipUnless(RECORDINGS.is_dir(), "real capture of 2026-12-01 not on this disk")
class RealCaptureTests(unittest.TestCase):
    def test_the_server_detector_finds_the_free_buttons(self):
        inspect = json.loads((RECORDINGS / "cell_inspect_a.json").read_text(encoding="utf-8"))["inspect_a"]
        inspect = {**inspect, "detection_region": [520 / 1280, 170 / 720, 440 / 1280, 530 / 720]}
        events = []
        planner = SimpleNamespace(
            _physical_event=lambda kind, payload: events.append((kind, payload)),
            _apply_plate_correction=lambda asset, inspect, result: result,
        )
        choice = Planner._bin_choice(
            SimpleNamespace(BIN_DEFAULT_CUP_MM=30.0),
            {"bin_params": {"inner_rise_min_mm": 3, "inner_rise_max_mm": 12}},
            {"vacuum_cup_diameter_mm": 0},
        )
        asset = {"asset_id": "1e4ecf637fc64254a6e671079879f5e0",
                 "bundle": RECORDINGS / "1e4ecf637fc64254a6e671079879f5e0.rgbd"}
        result = Planner._detect_bin(planner, asset, inspect, choice)
        self.assertGreaterEqual(len(result["candidates"]), 8)
        kind, payload = events[0]
        self.assertEqual(kind, "BinPickingDetected")
        self.assertEqual(payload["cup_source"], "bin_default")
        self.assertEqual(payload["candidate_count"], len(result["candidates"]))
        json.dumps(payload)


if __name__ == "__main__":
    unittest.main()
