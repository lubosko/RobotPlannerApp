"""app_improvement_v0.1: batches from one capture, production mode, timing, drop rotation."""

import math
from pathlib import Path
import unittest

from robot_planner.physical import (
    BATCH_CLEARANCE_M,
    PhysicalMoveAll,
    PhysicalRunError,
    fold_half_turn,
    part_yaw_base_deg,
)

MANIPULATION = {"orientation_xyzw": [0, 0, 0, 1], "approach_m": 0.1, "grasp_m": [0, 0, 0]}
IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
CELL = {"inspect_a": {"camera_to_base": IDENTITY}, "inspect_b": {}}


def part(x, y=0.4, yaw_deg=0.0, meaningful=True):
    half = math.radians(yaw_deg) / 2
    return {
        "candidate_id": f"candidate-{x}-{y}",
        "position_base_m": [x, y, 0.02],
        "dimensions_m": [0.04, 0.04, 0.013],
        "confidence": 0.99,
        "match_score": 0.95,
        "bbox_px": [10, 10, 70, 70],
        "orientation_xyzw": [0.0, 0.0, math.sin(half), math.cos(half)],
        "orientation_meaningful": meaningful,
    }


class Cell:
    """A plate the camera looks at; picking a part removes it."""

    def __init__(self, scenes):
        # Each scene is what is put on the plate before that look; a look at an
        # exhausted list sees what is left.
        self.scenes = list(scenes)
        self.plate = []
        self.skills = []
        self.events = []
        self.looks = 0

    def dispatch(self, skill, params=None, **_kwargs):
        self.skills.append((skill, params or {}))
        if skill == "approach_pick":
            x, y = params["position_base_m"][:2]
            self.plate = [
                item for item in self.plate
                if math.dist(item["position_base_m"][:2], (x, y)) > 1e-9
            ]
        return {"state": "completed"}

    def detect(self, asset, inspect):
        if self.looks < len(self.scenes):
            self.plate.extend(self.scenes[self.looks])
        self.looks += 1
        return {"candidates": list(self.plate), "uncertain": False, "empty_confirmed": not self.plate}

    def runner(self, on_event=None):
        def event(kind, payload):
            self.events.append((kind, payload))
            if on_event:
                on_event(kind, payload)

        runner = PhysicalMoveAll(
            type("Link", (), {"dispatch": lambda _self, *a, **k: self.dispatch(*a, **k)})(),
            lambda location: {"asset_id": "a" * 32, "bundle": Path("."), "capture": {"aligned": True}},
            self.detect,
            event,
            {},
        )
        runner._classify_candidates = lambda asset, candidates, profile: {
            "matches": list(candidates), "uncertain_count": 0, "unmatched_count": 0,
        }
        return runner

    def names(self):
        return [skill for skill, _ in self.skills]


def run(runner, **kwargs):
    return runner.run(
        "run", {"id": "part", "confidence_min": 0.7}, MANIPULATION, CELL,
        verify_transfer=False, **kwargs,
    )


class BatchTests(unittest.TestCase):
    def test_parts_far_apart_are_taken_from_one_capture(self):
        cell = Cell([[part(0.10), part(0.20), part(0.30)]])
        result = run(cell.runner())
        self.assertEqual(result["transferred"], 3)
        self.assertEqual(cell.names().count("inspect_a"), 4)
        batches = [payload for kind, payload in cell.events if kind == "PhysicalBatchPlanned"]
        self.assertEqual(batches[0]["batch_size"], 3)
        # One capture, but every approach_pick right after inspect_a, as the
        # controller requires.
        self.assertEqual(cell.looks, 2)
        names = cell.names()
        for index, name in enumerate(names):
            if name == "approach_pick":
                self.assertEqual(names[index - 1], "inspect_a")

    def test_parts_closer_than_the_clearance_wait_for_the_next_capture(self):
        gap = BATCH_CLEARANCE_M - 0.01
        cell = Cell([[part(0.10), part(0.10 + gap)]])
        result = run(cell.runner())
        self.assertEqual(result["transferred"], 2)
        self.assertEqual(cell.names().count("inspect_a"), 3)

    def test_the_count_limits_the_batch(self):
        cell = Cell([[part(0.10), part(0.20), part(0.30)]])
        result = run(cell.runner(), target_count=2)
        self.assertEqual(result["transferred"], 2)
        self.assertEqual(cell.names().count("approach_pick"), 2)

    def test_every_look_reports_its_timing(self):
        cell = Cell([[part(0.10)]])
        run(cell.runner())
        timing = [payload for kind, payload in cell.events if kind == "PhysicalCycleTiming"]
        self.assertEqual(len(timing), 1)
        for key in ("inspect_a_ms", "capture_ms", "detect_ms", "classify_ms", "arrival_to_plan_ms"):
            self.assertIsInstance(timing[0][key], int)


class ProductionTests(unittest.TestCase):
    def test_the_robot_waits_at_inspect_a_and_takes_new_parts(self):
        holder = {}

        def on_event(kind, payload):
            waits = [1 for k, _ in cell.events if k == "PhysicalProductionWaiting"]
            if kind == "PhysicalProductionWaiting" and len(waits) == 3:
                holder["runner"].finish()

        # Empty, then two parts arrive, then empty again until the operator finishes.
        cell = Cell([[], [part(0.10), part(0.20)], []])
        runner = cell.runner(on_event)
        holder["runner"] = runner
        result = run(runner, production={"poll_s": 0.05})
        self.assertEqual(result["completion_reason"], "PRODUCTION_FINISHED")
        self.assertEqual(result["transferred"], 2)
        self.assertEqual(cell.names()[-1], "safe_home")
        self.assertEqual(cell.names().count("safe_home"), 1)
        reasons = [payload["reason"] for kind, payload in cell.events if kind == "PhysicalProductionWaiting"]
        self.assertEqual(reasons[0], "SOURCE_EMPTY")

    def test_an_uncertain_scene_while_waiting_is_not_an_error(self):
        cell = Cell([])
        looks = {"n": 0}

        def detect(asset, inspect):
            looks["n"] += 1
            if looks["n"] <= 4:
                return {"candidates": [], "uncertain": True, "empty_confirmed": False}
            return {"candidates": [], "uncertain": False, "empty_confirmed": True}

        holder = {}

        def on_event(kind, payload):
            if kind == "PhysicalProductionWaiting" and payload["reason"] == "SOURCE_EMPTY":
                holder["runner"].finish()

        runner = cell.runner(on_event)
        runner.detect = detect
        holder["runner"] = runner
        result = run(runner, production={"poll_s": 0.05})
        self.assertEqual(result["completion_reason"], "PRODUCTION_FINISHED")
        reasons = [payload["reason"] for kind, payload in cell.events if kind == "PhysicalProductionWaiting"]
        self.assertIn("DETECTION_UNCERTAIN", reasons)

    def test_stop_while_waiting_stops_the_run(self):
        holder = {}

        def on_event(kind, payload):
            if kind == "PhysicalProductionWaiting":
                holder["runner"].stop_requested.set()

        cell = Cell([[]])
        runner = cell.runner(on_event)
        holder["runner"] = runner
        with self.assertRaisesRegex(PhysicalRunError, "STOP_REQUESTED"):
            run(runner, production={"poll_s": 5.0})

    def test_without_production_an_empty_plate_ends_the_run(self):
        cell = Cell([[]])
        result = run(cell.runner())
        self.assertEqual(result["completion_reason"], "SOURCE_EMPTY_CONFIRMED")


class DropRotationTests(unittest.TestCase):
    def test_the_turn_is_folded_into_a_half_turn(self):
        self.assertAlmostEqual(fold_half_turn(100.0), -80.0)
        self.assertAlmostEqual(fold_half_turn(-100.0), 80.0)
        self.assertAlmostEqual(fold_half_turn(90.0), 90.0)
        self.assertAlmostEqual(fold_half_turn(-90.0), 90.0)
        self.assertAlmostEqual(fold_half_turn(30.0), 30.0)

    def test_the_part_direction_is_turned_into_the_base_frame(self):
        self.assertAlmostEqual(part_yaw_base_deg(part(0.1, yaw_deg=30.0), IDENTITY), 30.0)
        # A camera turned by a quarter turn about Z turns the direction too.
        quarter = [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        self.assertAlmostEqual(part_yaw_base_deg(part(0.1, yaw_deg=30.0), quarter), 120.0)
        self.assertIsNone(part_yaw_base_deg(part(0.1, meaningful=False), IDENTITY))

    def drops(self, drop_rotation, yaw_deg=20.0, target=90.0):
        cell = Cell([[part(0.10, yaw_deg=yaw_deg)]])
        points = [{"position_base_m": [0.3, 0.5, 0.05], "approach_m": 0.1, "yaw_deg": target}]
        run(cell.runner(), drop_points=points, drop_rotation=drop_rotation)
        return cell, [params for skill, params in cell.skills if skill == "drop"]

    def test_the_drop_carries_the_turn_when_the_program_takes_it(self):
        cell, drops = self.drops(True)
        self.assertEqual(set(drops[0]), {"position_base_m", "approach_m", "rotation_deg"})
        self.assertAlmostEqual(drops[0]["rotation_deg"], 70.0)

    def test_an_older_program_gets_the_plain_drop_and_the_audit_says_why(self):
        cell, drops = self.drops(False)
        self.assertEqual(set(drops[0]), {"position_base_m", "approach_m"})
        skipped = [payload for kind, payload in cell.events if kind == "PhysicalDropRotationSkipped"]
        self.assertEqual(skipped[0]["reason"], "CONTROLLER_PROGRAM_WITHOUT_DROP_YAW")

    def test_a_point_without_a_direction_sends_no_turn(self):
        cell = Cell([[part(0.10, yaw_deg=20.0)]])
        points = [{"position_base_m": [0.3, 0.5, 0.05], "approach_m": 0.1}]
        run(cell.runner(), drop_points=points, drop_rotation=True)
        drops = [params for skill, params in cell.skills if skill == "drop"]
        self.assertEqual(set(drops[0]), {"position_base_m", "approach_m"})


if __name__ == "__main__":
    unittest.main()
