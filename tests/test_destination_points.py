"""Destination points, their order in a run, and the speeds sent before motion."""

from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

from robot_planner.api import create_app
from robot_planner.core import Rejected
from robot_planner.physical import PhysicalMoveAll


def candidate(x):
    return {
        "candidate_id": f"candidate-{x}",
        "position_base_m": [x, 0.4, 0.02],
        "dimensions_m": [0.04, 0.04, 0.013],
        "confidence": 0.99,
        "match_score": 0.95,
        "bbox_px": [10, 10, 70, 70],
    }


class DestinationSettingTests(unittest.TestCase):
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
        self.core = self.app.state.planner

    def command(self, action, params=None, expected=200):
        revision = self.client.get("/api/v1/state").json()["revision"]
        response = self.client.post(
            "/api/v1/commands",
            json={"request_id": str(uuid4()), "expected_revision": revision,
                  "action": action, "params": params or {}},
        )
        self.assertEqual(response.status_code, expected, response.text)
        return response.json()

    def test_fixed_mode_means_the_taught_spot(self):
        self.assertIsNone(self.core._drop_points_for_run())
        self.command("destination.save", {"mode": "fixed"})
        self.assertIsNone(self.core._drop_points_for_run())

    def test_taught_points_are_raised_by_the_release_height_and_skip_disabled_ones(self):
        saved = self.command("destination.save", {
            "mode": "taught", "release_height_m": 0.03, "approach_m": 0.12,
            "points": [
                {"position_base_m": [0.1, 0.5, 0.02]},
                {"position_base_m": [0.2, 0.5, 0.02], "enabled": False},
                {"position_base_m": [0.3, 0.5, 0.04], "label": "box 3"},
            ],
        })
        self.assertEqual([point["label"] for point in saved["points"]], ["1", "2", "box 3"])
        self.assertEqual(self.client.get("/api/v1/state").json()["destination_points"]["mode"], "taught")
        self.core._link_features = lambda: ["taught_poses_v1", "inband_params_v1", "drop_point_v1"]
        points = self.core._drop_points_for_run()
        self.assertEqual([point["position_base_m"][0] for point in points], [0.1, 0.3])
        self.assertAlmostEqual(points[0]["position_base_m"][2], 0.05)
        self.assertAlmostEqual(points[1]["position_base_m"][2], 0.07)
        self.assertEqual(points[0]["approach_m"], 0.12)

    def test_points_are_refused_when_the_program_cannot_take_them(self):
        self.command("destination.save", {"mode": "taught", "points": [{"position_base_m": [0.1, 0.5, 0.02]}]})
        self.core._link_features = lambda: ["taught_poses_v1", "inband_params_v1"]
        with self.assertRaises(Rejected) as refused:
            self.core._drop_points_for_run()
        self.assertEqual(refused.exception.code, "ESTUN_DROP_POINT_UNSUPPORTED")

    def test_grid_expands_row_by_row(self):
        self.command("destination.save", {
            "mode": "grid", "release_height_m": 0.0,
            "grid": {"rows": 2, "columns": 2, "spacing_m": [0.05, 0.08], "origin_m": [0.1, 0.5, 0.02], "yaw_rad": 0.0},
        })
        self.core._link_features = lambda: ["drop_point_v1"]
        points = [point["position_base_m"] for point in self.core._drop_points_for_run()]
        expected = [[0.1, 0.5, 0.02], [0.15, 0.5, 0.02], [0.1, 0.58, 0.02], [0.15, 0.58, 0.02]]
        for actual, wanted in zip(points, expected):
            for a, b in zip(actual, wanted):
                self.assertAlmostEqual(a, b)

    def test_invalid_settings_are_refused(self):
        for params, code in (
            ({"mode": "pallet"}, "DESTINATION_MODE_INVALID"),
            ({"mode": "grid"}, "DESTINATION_GRID_INVALID"),
            ({"mode": "taught", "points": "x"}, "DESTINATION_POINTS_INVALID"),
        ):
            self.assertEqual(self.command("destination.save", params, 422)["detail"], code)
        self.command("destination.save", {"mode": "taught", "points": []})
        self.core._link_features = lambda: ["drop_point_v1"]
        with self.assertRaises(Rejected) as refused:
            self.core._drop_points_for_run()
        self.assertEqual(refused.exception.code, "DESTINATION_POINTS_REQUIRED")

    def test_speeds_are_integers_in_range_and_wait_for_a_program_that_takes_them(self):
        for params in ({"joint_percent": 4, "linear_mm_s": 10, "override_percent": 50}, {"joint_percent": 50, "linear_mm_s": 401, "override_percent": 50},
                       {"joint_percent": 50.0, "linear_mm_s": 10, "override_percent": 50}, {"joint_percent": 50, "linear_mm_s": 10},
                       {"joint_percent": 50, "linear_mm_s": 10, "override_percent": 101}):
            self.assertEqual(self.command("motion.speeds.save", params, 422)["detail"], "MOTION_SPEED_INVALID")
        saved = self.command("motion.speeds.save", {"joint_percent": 30, "linear_mm_s": 250, "override_percent": 60})
        self.assertEqual(
            {key: saved[key] for key in ("joint_percent", "linear_mm_s", "override_percent", "applied")},
            {"joint_percent": 30, "linear_mm_s": 250, "override_percent": 60, "applied": False},
        )
        self.assertEqual(self.client.get("/api/v1/state").json()["motion_speeds"], {"joint_percent": 30, "linear_mm_s": 250, "override_percent": 60})
        sent = []
        self.core._link_features = lambda: ["speeds_v1"]
        self.core.robot_link.dispatch = lambda skill, params=None, **kwargs: sent.append((skill, params))
        speeds = {"joint_percent": 30, "linear_mm_s": 250, "override_percent": 60}
        self.assertEqual(self.core._send_speeds(), speeds)
        self.assertEqual(sent, [("set_speeds", speeds)])


class CycleDestinationTests(unittest.TestCase):
    def test_points_are_used_in_order_and_start_again_and_speeds_go_first(self):
        skills = []
        # The plate as the camera sees it: a part leaves it when it is picked,
        # so several parts of one capture can be taken before the next look.
        remaining = [candidate(0.10 + 0.05 * index) for index in range(5)]

        def dispatch(_self, skill, params=None, **_kwargs):
            skills.append((skill, params or {}))
            if skill == "approach_pick":
                remaining[:] = [
                    part for part in remaining
                    if abs(part["position_base_m"][0] - params["position_base_m"][0]) > 1e-9
                ]
            return {"state": "completed"}

        runner = PhysicalMoveAll(
            type("Link", (), {"dispatch": dispatch})(),
            lambda location: {"asset_id": "a" * 32, "bundle": Path("."), "capture": {"aligned": True}},
            lambda asset, inspect: {"candidates": list(remaining), "uncertain": False, "empty_confirmed": not remaining},
            lambda kind, payload: None,
            {},
        )
        runner._classify_candidates = lambda asset, candidates, profile: {
            "matches": list(candidates), "uncertain_count": 0, "unmatched_count": 0,
        }
        points = [{"position_base_m": [0.1 * index, 0.5, 0.05], "approach_m": 0.1} for index in (1, 2, 3)]
        result = runner.run(
            "run", {"id": "part", "confidence_min": 0.7},
            {"orientation_xyzw": [0, 0, 0, 1], "approach_m": 0.1, "grasp_m": [0, 0, 0]},
            {"inspect_a": {}, "inspect_b": {}},
            verify_transfer=False, drop_points=points, speeds={"joint_percent": 30, "linear_mm_s": 20},
        )
        self.assertEqual(result["transferred"], 5)
        self.assertEqual(skills[0], ("set_speeds", {"joint_percent": 30, "linear_mm_s": 20}))
        drops = [params["position_base_m"][0] for skill, params in skills if skill == "drop"]
        self.assertEqual([round(value, 1) for value in drops], [0.1, 0.2, 0.3, 0.1, 0.2])
        self.assertEqual([skill for skill, _ in skills].count("set_speeds"), 1)


if __name__ == "__main__":
    unittest.main()
