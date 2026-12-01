"""One bounded step of the real robot, started from the application."""

import math
from pathlib import Path
import tempfile
import time
import unittest

from fastapi.testclient import TestClient

from robot_planner.api import create_app
from robot_planner.core import Rejected


class FakeLink:
    def __init__(self, features, age_ms=100):
        self.features, self.age_ms, self.sent = features, age_ms, []

    def status(self):
        return {"channels": {"command": {
            "connected": True, "age_ms": self.age_ms, "features": self.features,
        }}}

    def dispatch(self, skill, parameters, **options):
        self.sent.append((skill, parameters))
        return {"state": "completed"}


BINDING = {"joints": [{"index": i, "sign": -1 if i == 1 else 1, "zero_offset": 0.0} for i in range(6)]}
LIMITS = {"manifest": {"joints": [{"name": f"j{i}", "lower": -1.0, "upper": 1.0} for i in range(6)]}}


class PhysicalJogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.app = create_app(Path(self.temp.name), interval=0.01)
        self.client = TestClient(self.app, client=("127.0.0.1", 50001))
        self.client.__enter__()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.client.__exit__, None, None, None)
        self.core = self.app.state.planner
        self.link = FakeLink(["taught_poses_v1", "jog_step_v1"])
        # The real link is put back before the application shuts down.
        self.addCleanup(setattr, self.core, "robot_link", self.core.robot_link)
        self.core.robot_link = self.link
        self.core.workstation = lambda: {
            "id": "w", "revision": 1, "adapter": "estun_socket",
            "robot_model_id": "m", "robot_model_version": "1",
        }
        self.core.joint_binding = lambda: BINDING
        self.core.robot_models.get = lambda *_: LIMITS
        self.core._send_speeds = lambda: None
        self.core.controller_joint_state = {
            "positions": [0.0, 0.9, 0.0, 0.0, 0.0, 0.0], "received_time_ns": time.time_ns(),
        }

    def step(self, **values):
        payload = {"mode": "joint", "axis": 1, "step": 5.0, "confirmed": True, **values}
        with self.core.lock:
            return self.core._physical_jog_step(payload, "tester")

    def refused(self, code, **values):
        with self.assertRaises(Rejected) as caught:
            self.step(**values)
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(self.link.sent, [])

    def test_step_is_sent_with_the_link_parameters(self):
        record = self.step()
        self.assertEqual(self.link.sent, [("jog_step", {"mode": "joint", "axis": 1, "step": 5.0})])
        self.assertEqual(record["state"], "completed")
        self.assertIsNone(self.core.last_taught_pose)

    def test_the_link_authorizer_allows_the_step_only_on_a_fresh_channel_that_offers_it(self):
        # The link asks this before it sends any motion; without it the step
        # is refused as PHYSICAL_MOTION_DISABLED (seen on the cell, 2026-10-13).
        parameters = {"mode": "joint", "axis": 1, "step": 1.0}
        self.assertTrue(self.core._commissioning_skill_authorized("jog_step", parameters))
        self.link.age_ms = 5000
        self.assertFalse(self.core._commissioning_skill_authorized("jog_step", parameters))
        self.link.age_ms = 100
        self.link.features = ["taught_poses_v1"]
        self.assertFalse(self.core._commissioning_skill_authorized("jog_step", parameters))

    def test_needs_the_operator_confirmation(self):
        self.refused("OPERATOR_CONFIRMATION_REQUIRED", confirmed=False)

    def test_program_without_the_feature_is_refused(self):
        self.link.features = ["taught_poses_v1"]
        self.refused("ESTUN_JOG_STEP_UNAVAILABLE")

    def test_stale_channel_is_refused(self):
        self.link.age_ms = 5000
        self.refused("ESTUN_JOG_STEP_UNAVAILABLE")

    def test_parameters_outside_the_protocol_limits(self):
        self.refused("ESTUN_SKILL_PARAMS_INVALID", step=25.0)
        self.refused("ESTUN_SKILL_PARAMS_INVALID", axis=7)
        self.refused("ESTUN_SKILL_PARAMS_INVALID", mode="world", axis=4)

    def test_model_joint_limit_uses_the_binding_sign(self):
        # Axis 2 is bound with sign -1 and stands at 0.9 rad of a 1.0 rad limit.
        self.refused("JOINT_LIMIT_EXCEEDED", axis=2, step=-10.0)
        self.step(axis=2, step=10.0)
        self.assertAlmostEqual(0.9 - math.radians(10.0), 0.9 - math.radians(self.link.sent[-1][1]["step"]))

    def test_world_step_needs_no_joint_limit_but_fresh_axes(self):
        self.step(mode="world", axis=3, step=-20.0)
        self.core.controller_joint_state["received_time_ns"] = 0
        self.link.sent.clear()
        self.refused("CONTROLLER_TELEMETRY_REQUIRED", mode="world", axis=3, step=-20.0)


if __name__ == "__main__":
    unittest.main()
