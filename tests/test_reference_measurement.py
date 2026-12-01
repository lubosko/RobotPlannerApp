"""Reference measurement: camera point of a marked part against the robot's touch."""

from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from robot_planner.api import create_app
from robot_planner.core import Rejected


class ReferenceMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.app = create_app(Path(self.temp.name), interval=0.01)
        self.client = TestClient(self.app, client=("127.0.0.1", 50001))
        self.client.__enter__()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.client.__exit__, None, None, None)
        self.core = self.app.state.planner
        cell = {"id": "cell", "revision": 3, "status": "verified",
                "inspect_a": {"joint_positions": [0.0] * 6, "camera_to_base": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}}
        self.core.database.profile = lambda kind, id, revision=None: cell
        self.core._capture_physical = lambda location: {"asset_id": "a" * 32, "bundle": Path("x")}
        self.core.asset_path = lambda id: Path(self.temp.name) / f"{id}.png"
        self.core.controller_joint_state = {
            "positions": [0.0] * 6, "received_time_ns": time.time_ns(),
            "tcp": {"controller_pose_raw": {"xyz_mm": [460.0, -190.0, 20.28], "abc_deg": [0, 0, 180]}},
        }

    def command(self, action, **params):
        with self.core.lock:
            return self.core._reference_command(action, params, "tester")

    def test_touch_minus_camera_in_the_controller_frame(self):
        self.command("calibration.reference.capture", cell_profile_id="cell")
        # Model base point (x, y, z) = (0.19, 0.457, 0.0233) is controller
        # (y, -x, z) = (457, -190, 23.3) mm.
        point = {"pixel_px": [600, 400], "position_base_m": [0.19, 0.457, 0.0233], "depth_spread_m": 0.001}
        with patch("robot_planner.core.point_from_pixel", return_value=point):
            camera = self.command("calibration.reference.point", asset_id="a" * 32, pixel=[600, 400])
        self.assertEqual(camera["controller_mm"], [457.0, -190.0, 23.3])
        record = self.command("calibration.reference.touch", note="centre")
        self.assertEqual(record["difference_mm"], [3.0, 0.0, -3.02])
        self.assertEqual(len(self.core.database.setting("reference_measurements")), 1)

    def test_touch_needs_a_camera_point_first(self):
        with self.assertRaises(Rejected) as caught:
            self.command("calibration.reference.touch")
        self.assertEqual(caught.exception.code, "REFERENCE_POINT_REQUIRED")

    def test_stale_axes_are_refused_at_the_touch(self):
        self.command("calibration.reference.capture", cell_profile_id="cell")
        point = {"pixel_px": [1, 1], "position_base_m": [0.0, 0.0, 0.0], "depth_spread_m": 0.0}
        with patch("robot_planner.core.point_from_pixel", return_value=point):
            self.command("calibration.reference.point", asset_id="a" * 32, pixel=[1, 1])
        self.core.controller_joint_state["received_time_ns"] = 0
        with self.assertRaises(Rejected) as caught:
            self.command("calibration.reference.touch")
        self.assertEqual(caught.exception.code, "CONTROLLER_TELEMETRY_REQUIRED")


if __name__ == "__main__":
    unittest.main()
