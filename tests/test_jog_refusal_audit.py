"""A refused jog step keeps the request and the reported tool position (2026-10-27)."""

import unittest

from robot_planner.core import Rejected
from robot_planner.robot_link import RobotLinkError
from tests import test_physical_jog as base


class RefusingLink:
    def __init__(self, base):
        self.base = base

    def status(self):
        return self.base.status()

    def dispatch(self, skill, parameters, **options):
        raise RobotLinkError("ESTUN_SKILL_FAILED")


class JogRefusalAuditTests(unittest.TestCase):
    setUp = base.PhysicalJogTests.setUp
    step = base.PhysicalJogTests.step

    def test_refusal_is_recorded_with_the_tcp(self):
        tcp = {"position_m": [0.62, -0.23, 0.0106], "orientation_xyzw": [0, 1, 0, 0]}
        self.core.controller_joint_state["tcp"] = tcp
        self.core.robot_link = RefusingLink(self.link)
        with self.assertRaises(Rejected) as caught:
            self.step(mode="world", axis=3, step=-1.0)
        self.assertEqual(caught.exception.code, "ESTUN_SKILL_FAILED")
        rows = [e for e in self.core.database.events(limit=10000) if e["type"] == "PhysicalJogRefused"]
        self.assertEqual(len(rows), 1)
        payload = rows[0]["payload"]
        self.assertEqual((payload["mode"], payload["axis"], payload["step"]), ("world", 3, -1.0))
        self.assertEqual(payload["code"], "ESTUN_SKILL_FAILED")
        self.assertEqual(payload["tcp"]["position_m"], tcp["position_m"])


if __name__ == "__main__":
    unittest.main()
