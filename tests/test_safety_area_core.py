"""The safety area as a server setting: saving, state, restart, sending to the controller."""

from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

from robot_planner.api import create_app
from robot_planner.safety_area import (
    DEFAULT_SAFETY_AREA,
    active_safety_area,
    area_to_dict,
    set_active_safety_area,
)


AREA = {"x_mm": [-500.0, 800.0], "y_mm": [-300.0, 400.0], "z_mm": [10.5, 900.0]}


class SafetyAreaSettingTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(set_active_safety_area, DEFAULT_SAFETY_AREA)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.app, self.client = self.start()
        credentials = {"username": "technician", "password": "test-password-123"}
        self.client.post("/api/v1/setup", json=credentials).raise_for_status()
        self.login(credentials)
        self.core = self.app.state.planner

    def start(self):
        app = create_app(Path(self.temp.name), interval=0.01)
        client = TestClient(app, client=("127.0.0.1", 50001))
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return app, client

    def login(self, credentials):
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

    def test_default_is_the_limits_used_before(self):
        state = self.client.get("/api/v1/state").json()
        self.assertEqual(state["safety_area"], area_to_dict(DEFAULT_SAFETY_AREA))
        self.assertEqual(state["safety_area_controller"], "not_connected")

    def test_invalid_boxes_are_refused_and_change_nothing(self):
        for params in (
            {"x_mm": [-500, 800], "y_mm": [-300, 400]},
            {**AREA, "z_mm": [-1, 900]},
            {**AREA, "z_mm": [201, 900]},
            {**AREA, "x_mm": [100, 105]},
            {**AREA, "y_mm": [-1600, 400]},
            {**AREA, "x_mm": ["a", 800]},
        ):
            self.assertEqual(self.command("safety.area.save", params, 422)["detail"], "SAFETY_AREA_INVALID")
        self.assertEqual(active_safety_area(), DEFAULT_SAFETY_AREA)

    def test_saved_box_is_active_shown_and_survives_a_restart(self):
        saved = self.command("safety.area.save", AREA)
        self.assertEqual({key: saved[key] for key in AREA}, AREA)
        self.assertFalse(saved["applied"])
        self.assertEqual(area_to_dict(active_safety_area()), AREA)
        self.assertEqual(self.client.get("/api/v1/state").json()["safety_area"], AREA)
        set_active_safety_area(DEFAULT_SAFETY_AREA)
        self.core._load_safety_area()
        self.assertEqual(area_to_dict(active_safety_area()), AREA)

    def test_box_is_sent_only_to_a_program_that_takes_it(self):
        self.command("safety.area.save", AREA)
        sent = []
        self.core.robot_link.dispatch = lambda skill, params=None, **kwargs: sent.append((skill, params))
        self.core._link_features = lambda: ["speeds_v1"]
        self.assertIsNone(self.core._send_limits())
        self.assertEqual(sent, [])
        self.core._link_features = lambda: ["safety_area_v1"]
        self.assertEqual(self.core._send_limits(), AREA)
        self.assertEqual(sent, [("set_limits", AREA)])

    def test_controller_state_follows_what_was_sent(self):
        self.command("safety.area.save", AREA)
        connected = {"channels": {"command": {"connected": True}}}
        self.core.robot_link.status = lambda: connected
        self.core.robot_link.dispatch = lambda *args, **kwargs: None
        self.core._link_features = lambda: ["speeds_v1"]
        self.assertEqual(self.core._safety_area_controller_state(), "unsupported")
        self.core._link_features = lambda: ["safety_area_v1"]
        self.assertEqual(self.core._safety_area_controller_state(), "pending")
        self.core._send_limits()
        self.assertEqual(self.core._safety_area_controller_state(), "applied")
        self.core._controller_event("EstunSocketDisconnected", {"channel": "command"})
        self.assertEqual(self.core._safety_area_controller_state(), "pending")


if __name__ == "__main__":
    unittest.main()
