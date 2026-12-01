"""Foxglove is optional and off until a technician switches it on."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock
from uuid import uuid4

from fastapi.testclient import TestClient

from robot_planner.api import create_app


class _FakeSupervisor:
    instances = []

    def __init__(self, *args, **kwargs):
        self.closed = False
        _FakeSupervisor.instances.append(self)

    def status(self):
        return {"state": "running", "port": 8765}

    def publish(self, state):
        pass

    def configure(self, workstation, tool_profile=None):
        pass

    def restart(self):
        pass

    def close(self):
        self.closed = True


class FoxgloveOptionalTests(unittest.TestCase):
    def start(self, telemetry):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        app = create_app(Path(temp.name), interval=0.01, telemetry=telemetry)
        client = TestClient(app, client=("127.0.0.1", 50001))
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        credentials = {"username": "technician", "password": "test-password-123"}
        client.post("/api/v1/setup", json=credentials).raise_for_status()
        login = client.post("/api/v1/login", json=credentials).json()
        client.headers.update({"x-client-id": str(uuid4()), "x-csrf-token": login["csrf"]})
        self.client = client
        self.command("control.acquire")
        return temp.name

    def command(self, action, params=None, expected=200):
        revision = self.client.get("/api/v1/state").json()["revision"]
        response = self.client.post(
            "/api/v1/commands",
            json={"request_id": str(uuid4()), "expected_revision": revision,
                  "action": action, "params": params or {}},
        )
        self.assertEqual(response.status_code, expected, response.text)
        return response.json()

    def foxglove(self):
        return self.client.get("/api/v1/state").json()["observability"]["foxglove"]

    def test_off_by_default_and_switched_on_and_off(self):
        _FakeSupervisor.instances.clear()
        with mock.patch("robot_planner.core.TelemetrySupervisor", _FakeSupervisor):
            self.start(telemetry=True)
            self.assertEqual(_FakeSupervisor.instances, [])
            status = self.foxglove()
            self.assertEqual(status["state"], "disabled")
            self.assertFalse(status["enabled"])
            self.assertTrue(status["available"])
            refused = self.command("observability.restart", expected=409)
            self.assertEqual(refused["detail"], "TELEMETRY_DISABLED")
            self.command("observability.set_enabled", {"enabled": True})
            self.assertEqual(len(_FakeSupervisor.instances), 1)
            self.assertTrue(self.foxglove()["enabled"])
            self.command("observability.set_enabled", {"enabled": False})
            self.assertTrue(_FakeSupervisor.instances[0].closed)
            self.assertEqual(self.foxglove()["state"], "disabled")
            self.command("observability.set_enabled", {"enabled": "yes"}, expected=422)

    def test_unavailable_runtime_refuses_to_switch_on(self):
        self.start(telemetry=False)
        status = self.foxglove()
        self.assertFalse(status["available"])
        refused = self.command("observability.set_enabled", {"enabled": True}, expected=409)
        self.assertEqual(refused["detail"], "TELEMETRY_UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
