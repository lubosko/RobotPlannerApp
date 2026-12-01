"""The arrival at a taught pose is compared with the cell profile's copy of it."""

import math
from pathlib import Path
import tempfile
import time
import unittest

from fastapi.testclient import TestClient

from robot_planner.api import create_app
from robot_planner.physical import PhysicalMoveAll, PhysicalRunError


CELL = {
    "id": "cell",
    "revision": 2,
    "inspect_a": {"joint_positions": [0.1, 0.2, 0.3, 0.0, 0.5, 1.0]},
    "inspect_b": {"joint_positions": [0.4, 0.2, 0.3, 0.0, 0.5, 1.0]},
    "safe_home": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "above_b": [0.4, 0.1, 0.3, 0.0, 0.5, 1.0],
}


class PoseCheckTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.app = create_app(Path(self.temp.name), interval=0.01)
        self.client = TestClient(self.app, client=("127.0.0.1", 50001))
        self.client.__enter__()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.client.__exit__, None, None, None)
        self.core = self.app.state.planner
        self.core.current_cell = lambda: CELL

    def arrive(self, skill, positions):
        self.core._note_skill_completed(skill)
        self.core.controller_joint_state = {
            "positions": positions, "received_time_ns": time.time_ns() + 1,
        }

    def test_no_answer_before_the_controller_reported_after_the_arrival(self):
        self.core.controller_joint_state = {
            "positions": CELL["inspect_a"]["joint_positions"], "received_time_ns": time.time_ns(),
        }
        time.sleep(0.002)
        self.core._note_skill_completed("inspect_a")
        self.assertIsNone(self.core.pose_check())

    def test_deviation_per_axis_in_degrees(self):
        positions = list(CELL["inspect_b"]["joint_positions"])
        positions[0] += math.radians(2.5)
        positions[5] -= math.radians(0.25)
        self.arrive("inspect_b", positions)
        check = self.core.pose_check()
        self.assertEqual(check["skill"], "inspect_b")
        self.assertAlmostEqual(check["deviation_deg"][0], 2.5, places=3)
        self.assertAlmostEqual(check["deviation_deg"][5], -0.25, places=3)
        self.assertAlmostEqual(check["max_deviation_deg"], 2.5, places=3)
        self.assertFalse(check["within_tolerance"])

    def test_each_taught_pose_uses_its_own_copy(self):
        for skill, expected in (
            ("inspect_a", CELL["inspect_a"]["joint_positions"]),
            ("safe_home", CELL["safe_home"]),
            ("move_above_b", CELL["above_b"]),
        ):
            self.arrive(skill, list(expected))
            check = self.core.pose_check()
            self.assertEqual(check["max_deviation_deg"], 0.0, skill)
            self.assertTrue(check["within_tolerance"])

    def test_another_motion_forgets_the_arrival(self):
        self.arrive("inspect_a", list(CELL["inspect_a"]["joint_positions"]))
        self.core._note_skill_completed("approach_pick")
        self.assertIsNone(self.core.pose_check())

    def test_adopting_needs_an_arrival_at_that_pose(self):
        self.arrive("inspect_a", list(CELL["inspect_a"]["joint_positions"]))
        from robot_planner.core import Rejected

        with self.assertRaises(Rejected) as refused:
            self.core._adopt_pose({"pose": "inspect_b", "cell_profile_id": "cell"}, "tester")
        self.assertEqual(refused.exception.code, "POSE_ARRIVAL_REQUIRED")


class CurrentCellTests(unittest.TestCase):
    def test_the_newest_revision_of_the_attached_cell_is_used(self):
        # Seen on the cell on 2026-10-12: the workstation was attached with
        # revision 7, an adoption made revision 8, and the check kept
        # comparing with revision 7.
        from types import SimpleNamespace
        from robot_planner.core import Planner

        asked = []

        def profile(kind, profile_id, revision=None):
            asked.append(revision)
            return {"id": profile_id, "revision": 8, "status": "verified"}

        core = SimpleNamespace(
            workstation=lambda: {"cell_profile_id": "cell", "cell_profile_revision": 7},
            database=SimpleNamespace(profile=profile, profiles=lambda kind: []),
        )
        self.assertEqual(Planner.current_cell(core)["revision"], 8)
        self.assertEqual(asked, [None])


class CyclePoseTests(unittest.TestCase):
    def test_a_moved_inspect_pose_stops_the_run_before_any_capture(self):
        events, captures, skills = [], [], []
        link = type("Link", (), {
            "dispatch": lambda self, skill, params=None, **kwargs: skills.append(skill) or {"state": "completed"},
        })()
        runner = PhysicalMoveAll(
            link,
            lambda location: captures.append(location),
            lambda asset, inspect: {"candidates": [], "uncertain": False, "empty_confirmed": True},
            lambda kind, payload: events.append((kind, payload)),
            {},
            pose_check=lambda: {"skill": "inspect_a", "max_deviation_deg": 3.0, "within_tolerance": False},
        )
        with self.assertRaisesRegex(PhysicalRunError, "INSPECT_POSE_CHANGED"):
            runner.run("run", {"id": "part"}, {}, {"inspect_a": {}, "inspect_b": {}}, verify_transfer=False)
        self.assertEqual(skills, ["inspect_a"])
        self.assertEqual(captures, [])
        self.assertIn("PhysicalInspectPoseChanged", [kind for kind, _ in events])


if __name__ == "__main__":
    unittest.main()
