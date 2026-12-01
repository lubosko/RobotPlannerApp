"""Archiving and deleting workstation profiles; the active one is protected."""

from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

from robot_planner.api import create_app


class WorkstationArchiveTests(unittest.TestCase):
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
        self.client.headers.update(
            {"x-client-id": str(uuid4()), "x-csrf-token": login["csrf"]}
        )
        self.command("control.acquire")

    def command(self, action, params=None, expected=200):
        revision = self.client.get("/api/v1/state").json()["revision"]
        response = self.client.post(
            "/api/v1/commands",
            json={
                "request_id": str(uuid4()),
                "expected_revision": revision,
                "action": action,
                "params": params or {},
            },
        )
        self.assertEqual(response.status_code, expected, response.text)
        return response.json()

    def stations(self, include_archived=False):
        query = "?include_archived=true" if include_archived else ""
        return self.client.get(f"/api/v1/profiles/workstations{query}").json()

    def spare_station(self):
        return self.command(
            "profiles.save",
            {
                "kind": "workstations",
                "name": "Spare simulation",
                "adapter": "simulation",
                "model": "synthetic-model-v1",
                "controller_binding": "simulation",
                "calibration": "synthetic-calibration-v1",
                "tool": "synthetic-gripper",
            },
        )

    def test_active_workstation_cannot_be_archived_or_deleted(self):
        active = self.client.get("/api/v1/state").json()["workstation"]["id"]
        refused = self.command("profiles.archive", {"kind": "workstations", "id": active}, 409)
        self.assertEqual(refused["detail"], "WORKSTATION_ACTIVE")
        refused = self.command(
            "profiles.delete_archived", {"kind": "workstations", "id": active}, 409
        )
        self.assertEqual(refused["detail"], "WORKSTATION_ACTIVE")

    def test_archive_restore_and_delete_a_spare_workstation(self):
        spare = self.spare_station()
        refused = self.command(
            "profiles.delete_archived", {"kind": "workstations", "id": spare["id"]}, 409
        )
        self.assertEqual(refused["detail"], "PROFILE_NOT_ARCHIVED")
        self.command("profiles.archive", {"kind": "workstations", "id": spare["id"]})
        self.assertNotIn(spare["id"], [value["id"] for value in self.stations()])
        self.assertIn(spare["id"], [value["id"] for value in self.stations(True)])
        refused = self.command("workstations.activate", {"id": spare["id"]}, 409)
        self.assertEqual(refused["detail"], "WORKSTATION_ARCHIVED")
        self.command("profiles.restore", {"kind": "workstations", "id": spare["id"]})
        self.assertIn(spare["id"], [value["id"] for value in self.stations()])
        self.command("profiles.archive", {"kind": "workstations", "id": spare["id"]})
        deleted = self.command(
            "profiles.delete_archived", {"kind": "workstations", "id": spare["id"]}
        )
        self.assertEqual(deleted["revisions_deleted"], 1)
        self.assertNotIn(spare["id"], [value["id"] for value in self.stations(True)])


if __name__ == "__main__":
    unittest.main()
