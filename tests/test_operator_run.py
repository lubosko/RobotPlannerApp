"""MoveAll started on the operator's confirmation, without transfer verification."""

from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

from robot_planner.api import create_app
from robot_planner.physical import PhysicalMoveAll, PhysicalRunError


def candidate(x):
    return {
        "candidate_id": f"candidate-{x}",
        "position_base_m": [x, 0.4, 0.02],
        "dimensions_m": [0.04, 0.04, 0.013],
        "confidence": 0.99,
        "match_score": 0.95,
        "bbox_px": [10, 10, 70, 70],
    }


class UnverifiedCycleTests(unittest.TestCase):
    def runner(self, scenes):
        self.events, self.skills, self.captures = [], [], []
        scenes = iter(scenes)

        def dispatch(_self, skill, params=None, **_kwargs):
            self.skills.append((skill, params or {}))
            return {"state": "completed"}

        def capture(location):
            self.captures.append(location)
            return {"asset_id": "a" * 32, "bundle": Path("."), "capture": {"aligned": True}}

        def detect(asset, inspect):
            parts = next(scenes)
            return {"candidates": parts, "uncertain": False, "empty_confirmed": not parts}

        runner = PhysicalMoveAll(
            type("Link", (), {"dispatch": dispatch})(),
            capture,
            detect,
            lambda kind, payload: self.events.append((kind, payload)),
            {"pick_depth_mm": 3.0},
        )
        # The appearance matching is tested elsewhere; here every candidate matches.
        runner._classify_candidates = lambda asset, candidates, profile: {
            "matches": list(candidates), "uncertain_count": 0, "unmatched_count": 0,
        }
        return runner

    def run_cycle(self, runner, count="all"):
        manipulation = {"orientation_xyzw": [0, 0, 0, 1], "approach_m": 0.1, "grasp_m": [0, 0, 0]}
        return runner.run(
            "run", {"id": "part", "confidence_min": 0.7}, manipulation,
            {"inspect_a": {}, "inspect_b": {}}, target_count=count, verify_transfer=False,
        )

    def test_two_parts_are_moved_without_any_destination_capture(self):
        # Parts closer than BATCH_CLEARANCE_M wait for the next capture.
        runner = self.runner([[candidate(0.20), candidate(0.24)], [candidate(0.24)], []])
        result = self.run_cycle(runner)
        self.assertEqual(result["transferred"], 2)
        self.assertEqual(result["completion_reason"], "SOURCE_EMPTY_CONFIRMED")
        self.assertEqual(
            [skill for skill, _ in self.skills],
            ["inspect_a", "approach_pick", "pick", "retreat", "move_above_b", "drop"] * 2
            + ["inspect_a", "safe_home"],
        )
        self.assertEqual(set(self.captures), {"inspect_a"})
        first_pick = self.skills[1][1]
        self.assertAlmostEqual(first_pick["position_base_m"][2], 0.017)
        self.assertAlmostEqual(first_pick["approach_m"], 0.103)
        transfers = [payload for kind, payload in self.events if kind == "PhysicalPartTransferred"]
        self.assertEqual([payload["verified"] for payload in transfers], [False, False])

    def test_a_part_still_at_the_last_pick_position_is_tried_three_times_then_stops(self):
        runner = self.runner([[candidate(0.20)], [candidate(0.2003)], [candidate(0.2001)], [candidate(0.2002)]])
        with self.assertRaisesRegex(PhysicalRunError, "PHYSICAL_PICK_NOT_EFFECTIVE"):
            self.run_cycle(runner)
        self.assertEqual([skill for skill, _ in self.skills].count("approach_pick"), 3)

    def test_a_retried_part_counts_once_when_it_finally_leaves(self):
        runner = self.runner([[candidate(0.20)], [candidate(0.2003)], []])
        result = self.run_cycle(runner)
        self.assertEqual([skill for skill, _ in self.skills].count("approach_pick"), 2)
        self.assertEqual(result["transferred"], 1)
        self.assertEqual(result["completion_reason"], "SOURCE_EMPTY_CONFIRMED")

    def test_the_audit_records_the_top_the_requested_and_the_floored_pick_height(self):
        # Top 20 mm, 3 mm deeper is 17 mm: above the 15.2 mm floor, kept.
        runner = self.runner([[candidate(0.20)], []])
        self.run_cycle(runner)
        planned = [payload for kind, payload in self.events if kind == "PhysicalPickPlanned"]
        self.assertEqual(len(planned), 1)
        self.assertAlmostEqual(planned[0]["top_z_m"], 0.02)
        self.assertAlmostEqual(planned[0]["requested_z_m"], 0.017)
        self.assertAlmostEqual(planned[0]["pick_z_m"], 0.017)
        self.assertFalse(planned[0]["floor_applied"])
        # A deeper grasp is stopped by the floor, and the record says so.
        runner = self.runner([[candidate(0.20)], []])
        runner.gripper = {"pick_depth_mm": 7.0}
        self.events.clear()
        self.run_cycle(runner)
        planned = [payload for kind, payload in self.events if kind == "PhysicalPickPlanned"][0]
        self.assertAlmostEqual(planned["pick_z_m"], 0.0152)
        self.assertTrue(planned["floor_applied"])

    def test_holding_is_set_from_pick_until_a_completed_drop(self):
        runner = self.runner([[candidate(0.20)], []])
        seen = []
        original = runner.sockets.dispatch

        def dispatch(skill, params=None, **kwargs):
            seen.append((skill, runner.holding))
            return original(skill, params, **kwargs)

        runner.sockets.dispatch = dispatch
        self.run_cycle(runner)
        states = dict(seen)
        self.assertFalse(states["approach_pick"])
        self.assertTrue(states["pick"])
        self.assertTrue(states["retreat"])
        self.assertTrue(states["drop"])
        self.assertFalse(runner.holding)

    def test_target_count_ends_the_run_at_safe_home(self):
        runner = self.runner([[candidate(0.20), candidate(0.26)], [candidate(0.26)]])
        result = self.run_cycle(runner, count=1)
        self.assertEqual(result["completion_reason"], "TARGET_COUNT_REACHED")
        self.assertEqual(self.skills[-1][0], "safe_home")


class OperatorStartTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.app = create_app(Path(self.temp.name), interval=0.01)
        self.client = TestClient(self.app, client=("127.0.0.1", 50001))
        self.client.__enter__()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.client.__exit__, None, None, None)
        credentials = {"username": "technician", "password": "test-password-123"}
        self.client.post("/api/v1/setup", json=credentials).raise_for_status()
        login = self.client.post("/api/v1/login", json=credentials).json()
        self.client.headers.update({"x-client-id": str(uuid4()), "x-csrf-token": login["csrf"]})
        self.command("control.acquire")

    def command(self, action, params=None, expected=200):
        revision = self.client.get("/api/v1/state").json()["revision"]
        response = self.client.post(
            "/api/v1/commands",
            json={"request_id": str(uuid4()), "expected_revision": revision,
                  "action": action, "params": params or {}},
        )
        self.assertEqual(response.status_code, expected, response.text)
        return response.json()

    def test_every_confirmation_is_required(self):
        confirmed = {"automatic_mode": True, "no_alarm": True, "tool_active": True, "workspace_clear": True}
        for missing in confirmed:
            response = self.command(
                "tasks.physical.start",
                {"object_id": "x", "cell_profile_id": "y",
                 "operator_confirmation": {**confirmed, missing: False}},
                422,
            )
            self.assertEqual(response["detail"], "OPERATOR_CONFIRMATION_REQUIRED")

    def test_motion_authorizer_reads_the_database_under_the_planner_lock(self):
        # The job thread calls the authorizer while the telemetry thread writes
        # through the same connection; on 2026-10-08 an unlocked read ended a
        # run on the cell with sqlite3.InterfaceError.
        core = self.app.state.planner
        held = []
        original = core.database.setting

        def setting(*args, **kwargs):
            held.append(core.lock._is_owned())
            return original(*args, **kwargs)

        core.database.setting = setting
        self.addCleanup(setattr, core.database, "setting", original)
        self.assertFalse(core._motion_authorized())
        self.assertTrue(held)
        self.assertTrue(all(held))

    def test_unknown_outcome_is_acknowledged_only_with_the_operator_confirmation(self):
        core = self.app.state.planner
        calls = []
        core.robot_link.acknowledge_unknown_outcome = lambda: calls.append(1) or [
            {"command_id": "c", "skill": "pick", "sequence": 7, "state": "unknown_acknowledged"}
        ]
        refused = self.command("link.outcome.acknowledge", {}, 422)
        self.assertEqual(refused["detail"], "OPERATOR_CONFIRMATION_REQUIRED")
        self.assertEqual(calls, [])
        done = self.command("link.outcome.acknowledge", {"robot_checked": True})
        self.assertEqual(done["acknowledged"], 1)
        self.assertEqual(calls, [1])
        self.assertIn("outcome_unknown", self.client.get("/api/v1/state").json())

    def test_without_a_fresh_link_nothing_starts(self):
        confirmed = {"automatic_mode": True, "no_alarm": True, "tool_active": True, "workspace_clear": True}
        response = self.command(
            "tasks.physical.start",
            {"object_id": "x", "cell_profile_id": "y", "operator_confirmation": confirmed},
            409,
        )
        self.assertEqual(response["detail"], "ESTUN_COMMAND_CHANNEL_UNAVAILABLE")
        state = self.client.get("/api/v1/state").json()
        self.assertFalse(state["operator_run_available"])
        self.assertFalse(state["physical_motion_enabled"])
        self.assertRegex(state["server_version"], r"^\d+\.\d+\.\d+")
        self.assertIn("server_commit", state)
        self.assertIn("workstation_adapter", state)
        self.assertIsNone(state.get("active"))


if __name__ == "__main__":
    unittest.main()
