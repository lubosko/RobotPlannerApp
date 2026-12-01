"""Server side of app_improvement_v0.1: method, production command, drop directions, state."""

import unittest

from robot_planner.core import Rejected
from tests import test_operator_run as base


class RunOptionTests(unittest.TestCase):
    setUp = base.OperatorStartTests.setUp
    command = base.OperatorStartTests.command

    def test_destination_points_carry_a_direction(self):
        core = self.app.state.planner
        saved = self.command("destination.save", {
            "mode": "taught",
            "points": [
                {"position_base_m": [0.1, 0.5, 0.02], "yaw_deg": 90},
                {"position_base_m": [0.2, 0.5, 0.02]},
            ],
        })
        self.assertEqual([point["yaw_deg"] for point in saved["points"]], [90.0, None])
        core._link_features = lambda: ["drop_point_v1"]
        points = core._drop_points_for_run()
        self.assertEqual(points[0]["yaw_deg"], 90.0)
        self.assertNotIn("yaw_deg", points[1])
        refused = self.command("destination.save", {
            "mode": "taught", "points": [{"position_base_m": [0.1, 0.5, 0.02], "yaw_deg": 200}],
        }, 422)
        self.assertEqual(refused["detail"], "INVALID_NUMBER")

    def test_a_grid_has_one_direction(self):
        core = self.app.state.planner
        self.command("destination.save", {
            "mode": "grid", "grid_yaw_deg": -45,
            "grid": {"origin_m": [0.1, 0.4, 0.02], "rows": 1, "columns": 2, "yaw_rad": 0.0,
                     "spacing_m": [0.06, 0.06]},
        })
        core._link_features = lambda: ["drop_point_v1"]
        self.assertEqual([point["yaw_deg"] for point in core._drop_points_for_run()], [-45.0, -45.0])

    def test_the_method_is_checked(self):
        core = self.app.state.planner
        obj = {"id": "part"}
        self.assertEqual(core._recognition_method({}, obj), "part")
        self.assertEqual(core._recognition_method({"method": "classic"}, obj), "classic")
        for method, code in (("magic", "RECOGNITION_METHOD_INVALID"), ("ai_vision", "AI_MODEL_REQUIRED")):
            with self.assertRaises(Rejected) as refused:
                core._recognition_method({"method": method}, obj)
            self.assertEqual(refused.exception.code, code)

    def test_finish_needs_a_production_run(self):
        refused = self.command("tasks.physical.finish", {}, 409)
        self.assertEqual(refused["detail"], "NO_PRODUCTION_RUN")

    def test_the_state_lists_each_parts_method(self):
        state = self.client.get("/api/v1/state").json()
        self.assertEqual(state["part_methods"], {})


if __name__ == "__main__":
    unittest.main()
