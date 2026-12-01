"""Vision 4 C: a vision result written into RPP_VIS_* (docs/LASER_PICK_GUARD.md)."""

import threading
import unittest

from robot_planner.opcua_service import OpcuaCommandsMixin, robot_angle_deg


class Database:
    def __init__(self):
        self.settings = {}
        self.events = []

    def setting(self, key, default=None):
        return self.settings.get(key, default)

    def set_setting(self, key, value):
        self.settings[key] = value

    def event(self, kind, payload, actor=None):
        self.events.append((kind, payload))


class Link:
    def __init__(self):
        self.sent = []

    def dispatch(self, skill, params, timeout=None):
        self.sent.append((skill, params))
        return {"state": "completed"}


class Service(OpcuaCommandsMixin):
    def __init__(self, features=("vision_vars_v1",)):
        self.database = Database()
        self.lock = threading.RLock()
        self.db = threading.RLock()
        self.robot_link = Link()
        self.active = None
        self.physical_runner = None
        self.features = list(features)

    def _link_features(self):
        return self.features


ROBOT = {"x_mm": 100.0, "y_mm": -50.0, "angle_deg": 30.0}


class VisionRobotOutputTests(unittest.TestCase):
    def test_off_by_default_sends_nothing(self):
        service = Service()
        self.assertIsNone(service._vision_robot_output(4, True, 0, 1, ROBOT))
        self.assertEqual(service.robot_link.sent, [])
        self.assertEqual(service.database.events, [])

    def test_sends_with_a_growing_sequence(self):
        service = Service()
        service._vision_robot_output_save({"enabled": True}, "tester")
        first = service._vision_robot_output(4, True, 0, 2, ROBOT)
        second = service._vision_robot_output(4, False, 3, 0, None)
        self.assertEqual(first["sequence"], 1)
        self.assertEqual(second["sequence"], 2)
        self.assertEqual(service.robot_link.sent[0], ("vision_result", {
            "sequence": 1, "program": 4, "ok": 1, "reason": 0, "count": 2,
            "x_mm": 100.0, "y_mm": -50.0, "angle_deg": 30.0}))
        self.assertEqual(service.robot_link.sent[1][1]["x_mm"], 0.0)
        self.assertEqual(service.robot_link.sent[1][1]["ok"], 0)

    def test_skipped_without_the_feature_or_during_a_run(self):
        service = Service(features=())
        service._vision_robot_output_save({"enabled": True}, "tester")
        service._vision_robot_output(4, True, 0, 1, ROBOT)
        service.features = ["vision_vars_v1"]
        service.physical_runner = object()
        service._vision_robot_output(4, True, 0, 1, ROBOT)
        self.assertEqual(service.robot_link.sent, [])
        reasons = [p["reason"] for k, p in service.database.events if k == "VisionRobotOutputSkipped"]
        self.assertEqual(reasons, ["PROGRAM_WITHOUT_VISION_VARS", "RUN_ACTIVE"])

    def test_save_refuses_a_non_boolean(self):
        with self.assertRaises(Exception):
            Service()._vision_robot_output_save({"enabled": "yes"}, "tester")

    def test_angle_in_controller_world(self):
        # Camera looking straight down with image x along base x, image y
        # along base -y (the base seen from above): an image angle of 0 is base
        # +x, which is controller -Y, i.e. -90 degrees.
        down = [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]
        self.assertAlmostEqual(robot_angle_deg(0.0, down), -90.0)
        # Clockwise in the image by 90 degrees is image +y, base -y, controller -X.
        self.assertAlmostEqual(robot_angle_deg(1.5707963267948966, down), 180.0)


if __name__ == "__main__":
    unittest.main()
