"""Server side of Path v1 (docs/PATH_V1.md): capture, points, preview, save, run, stop."""

import time
import unittest
from types import SimpleNamespace
from unittest import mock

from tests import test_operator_run as base

IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
CELL = {"id": "cell", "revision": 1, "status": "verified", "name": "Cell",
        "inspect_a": {"joint_positions": [0.0] * 6, "camera_to_base": IDENTITY}}
TOOL = {"id": "tool", "revision": 1, "status": "verified", "tcp_mm_deg": [0, 0, 100, 0, 0, 0]}
CONFIRMED = {"automatic_mode": True, "no_alarm": True, "tool_active": True, "workspace_clear": True}
ASSET = "a" * 32


class FakeRobot:
    names = [f"joint_{index}" for index in range(1, 7)]

    def set_positions(self, positions):
        self.positions = list(positions)

    def pose(self):
        return SimpleNamespace(position_m=(0.4, 0.0, 0.3), orientation_xyzw=(1.0, 0.0, 0.0, 0.0))

    def inverse_kinematics(self, target_position_m, target_orientation_xyzw=None, *args, **kwargs):
        return [0.1, 0.2, 0.3, 0.0, 0.5, 0.0]


class PathCommandTests(unittest.TestCase):
    setUp = base.OperatorStartTests.setUp
    command = base.OperatorStartTests.command

    def prepare(self):
        core = self.app.state.planner
        core.database.save_profile("cells", CELL)
        core._ai_at_inspect_a = lambda p: CELL
        core._capture_physical = lambda location: {"asset_id": ASSET, "bundle": "x", "capture": {}}
        core._apply_plate_correction = lambda asset, inspect, result, keep_fit=False: result
        core._path_robot = lambda: FakeRobot()
        core._path_tool = lambda: TOOL
        core.asset_path = lambda id: mock.MagicMock(with_suffix=lambda suffix: mock.MagicMock(is_dir=lambda: True))
        return core

    def body(self, points=None, **changes):
        points = points or [[0.00, 0.40, 0.012], [0.05, 0.40, 0.012], [0.05, 0.45, 0.012]]
        return {
            "asset_id": ASSET,
            "z_mode": "plane",
            "height_above_surface_m": 0.02,
            "approach_m": 0.05,
            "speed_mm_s": 20,
            "points": [{"pixel_px": [10.0 * i, 20.0], "surface_base_m": point, "process": False}
                       for i, point in enumerate(points)],
            **changes,
        }

    def test_capture_then_a_click_returns_the_surface_point(self):
        self.prepare()
        captured = self.command("paths.capture", {"cell_profile_id": "cell"})
        self.assertEqual(captured["asset_id"], ASSET)
        found = {"pixel_px": [10.0, 20.0], "position_base_m": [0.0, 0.4, 0.012], "depth_spread_m": 0.001}
        with mock.patch("robot_planner.path_service.point_from_pixel", return_value=found):
            point = self.command("paths.point_from_pixel", {"asset_id": ASSET, "pixel": [10, 20]})
        self.assertEqual(point["surface_base_m"], [0.0, 0.4, 0.012])

    def test_a_click_without_a_capture_is_refused(self):
        self.prepare()
        refused = self.command("paths.point_from_pixel", {"asset_id": "b" * 32, "pixel": [1, 1]}, 409)
        self.assertEqual(refused["detail"], "PATH_CAPTURE_REQUIRED")

    def test_preview_raises_points_and_reports_reachability(self):
        self.prepare()
        self.command("paths.capture", {"cell_profile_id": "cell"})
        preview = self.command("paths.preview", {"path": self.body()})
        self.assertEqual(preview["problems"], [])
        self.assertEqual(len(preview["points"]), 3)
        self.assertAlmostEqual(preview["points"][0]["position_base_m"][2], 0.032)
        self.assertTrue(all(point["reachable"] for point in preview["points"]))
        self.assertEqual(len(preview["joint_names"]), 6)

    def test_preview_reports_a_bad_path_as_a_problem(self):
        self.prepare()
        self.command("paths.capture", {"cell_profile_id": "cell"})
        preview = self.command("paths.preview", {"path": self.body(points=[[0.0, 0.4, 0.012]])})
        self.assertEqual(preview["problems"], ["PATH_POINTS_COUNT"])

    def test_save_creates_revisions_and_lists_them(self):
        self.prepare()
        self.command("paths.capture", {"cell_profile_id": "cell"})
        first = self.command("paths.save", {**self.body(), "name": "Edge"})
        self.assertEqual(first["revision"], 1)
        self.assertEqual(first["cell_profile_revision"], 1)
        second = self.command("paths.save", {**self.body(), "name": "Edge", "id": first["id"], "base_revision": 1})
        self.assertEqual(second["revision"], 2)
        stale = self.command("paths.save", {**self.body(), "name": "Edge", "id": first["id"], "base_revision": 1}, 409)
        self.assertEqual(stale["detail"], "STALE_PROFILE")
        listed = self.client.get("/api/v1/profiles/paths").json()
        self.assertEqual([(item["id"], item["revision"]) for item in listed], [(first["id"], 2)])

    def saved_path(self, points=None):
        self.command("paths.capture", {"cell_profile_id": "cell"})
        return self.command("paths.save", {**self.body(points), "name": "Edge"})

    def runnable(self, core, features=("path_v1",)):
        core._link_ready_for_operator_run = lambda: True
        core._link_features = lambda: list(features)
        sent = []

        def dispatch(skill, params=None, **kwargs):
            sent.append((skill, params or {}, kwargs))
            return {"state": "completed"}

        core.robot_link.dispatch = dispatch
        return sent

    def wait_finished(self, core):
        deadline = time.monotonic() + 10
        while core.active is not None and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertIsNone(core.active)

    def test_run_needs_every_confirmation_and_the_path_feature(self):
        core = self.prepare()
        path = self.saved_path()
        self.runnable(core, features=())
        for missing in CONFIRMED:
            refused = self.command("paths.run", {"path_id": path["id"],
                                                 "operator_confirmation": {**CONFIRMED, missing: False}}, 422)
            self.assertEqual(refused["detail"], "OPERATOR_CONFIRMATION_REQUIRED")
        refused = self.command("paths.run", {"path_id": path["id"], "operator_confirmation": CONFIRMED}, 409)
        self.assertEqual(refused["detail"], "ESTUN_PATH_UNSUPPORTED")

    def test_run_refuses_a_path_taught_with_another_cell_revision(self):
        core = self.prepare()
        path = self.saved_path()
        core.database.save_profile("cells", {**CELL, "revision": 2})
        self.runnable(core)
        refused = self.command("paths.run", {"path_id": path["id"], "operator_confirmation": CONFIRMED}, 409)
        self.assertEqual(refused["detail"], "PATH_CELL_CHANGED")

    def test_run_sends_points_then_chunks_and_returns_to_inspect_a(self):
        core = self.prepare()
        points = [[0.01 * index, 0.40, 0.012] for index in range(12)]
        path = self.saved_path(points)
        sent = self.runnable(core)
        started = self.command("paths.run", {"path_id": path["id"], "operator_confirmation": CONFIRMED})
        self.assertEqual(started["mode"], "path")
        self.wait_finished(core)
        skills = [skill for skill, _, _ in sent]
        self.assertEqual(skills, ["inspect_a"] + ["path_point"] * 12 + ["path_run"] * 2 + ["inspect_a"])
        self.assertEqual([params["index"] for skill, params, _ in sent if skill == "path_point"], list(range(1, 13)))
        runs = [params for skill, params, _ in sent if skill == "path_run"]
        self.assertEqual((runs[0]["first"], runs[0]["last"], runs[0]["approach"], runs[0]["retreat"]), (1, 10, True, False))
        self.assertEqual((runs[1]["first"], runs[1]["last"], runs[1]["approach"], runs[1]["retreat"]), (11, 12, False, True))
        self.assertAlmostEqual(runs[0]["approach_m"], 0.05)
        job = core.db.execute("SELECT state FROM jobs WHERE id=?", (started["job_id"],)).fetchone()
        self.assertEqual(job["state"], "completed")

    def test_stop_between_chunks_retreats_on_the_current_point(self):
        core = self.prepare()
        points = [[0.01 * index, 0.40, 0.012] for index in range(25)]
        path = self.saved_path(points)
        sent = self.runnable(core)
        original = core.robot_link.dispatch

        def dispatch(skill, params=None, **kwargs):
            result = original(skill, params, **kwargs)
            if skill == "path_run" and params["first"] == 1:
                core.active["stop"] = True
            return result

        core.robot_link.dispatch = dispatch
        self.command("paths.run", {"path_id": path["id"], "operator_confirmation": CONFIRMED})
        self.wait_finished(core)
        runs = [params for skill, params, _ in sent if skill == "path_run"]
        self.assertEqual(len(runs), 2)
        self.assertEqual((runs[1]["first"], runs[1]["last"], runs[1]["approach"], runs[1]["retreat"]), (10, 10, False, True))
        self.assertEqual(sent[-1][0], "inspect_a")
        stopped = [event for event in core.database.events(0, 100000) if event["type"] == "PathRunStopped"]
        self.assertEqual(len(stopped), 1)

    def test_a_failed_skill_ends_the_run_as_failed(self):
        from robot_planner.robot_link import RobotLinkError

        core = self.prepare()
        path = self.saved_path()
        self.runnable(core)

        def dispatch(skill, params=None, **kwargs):
            if skill == "path_point":
                raise RobotLinkError("ESTUN_SKILL_REFUSED")
            return {"state": "completed"}

        core.robot_link.dispatch = dispatch
        started = self.command("paths.run", {"path_id": path["id"], "operator_confirmation": CONFIRMED})
        self.wait_finished(core)
        job = core.db.execute("SELECT state, reason FROM jobs WHERE id=?", (started["job_id"],)).fetchone()
        self.assertEqual((job["state"], job["reason"]), ("failed", "ESTUN_SKILL_REFUSED"))

    def test_pause_is_refused_during_a_path_run(self):
        core = self.prepare()
        core.active = {"id": "x", "mode": "path", "stop": False, "pause": False, "phase": "path_run"}
        self.addCleanup(setattr, core, "active", None)
        refused = self.command("tasks.pause", {}, 409)
        self.assertEqual(refused["detail"], "TASK_PAUSE_UNSUPPORTED")


if __name__ == "__main__":
    unittest.main()
