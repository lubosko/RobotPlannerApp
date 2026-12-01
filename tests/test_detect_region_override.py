"""The teaching detection can try a region before it is saved in the cell profile."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock
from uuid import uuid4

from fastapi.testclient import TestClient

from robot_planner import api
from robot_planner.api import create_app

ASSET = "0123456789abcdef0123456789abcdef"
CELL = {
    "id": "cell",
    "revision": 3,
    "inspect_a": {"camera_to_base": "a", "detection_region": [0.3, 0.3, 0.4, 0.4]},
    "inspect_b": {"camera_to_base": "b", "detection_region": [0.1, 0.1, 0.2, 0.2]},
}


def fake_detect(bundle, calibration, region):
    return {"region": region, "candidates": [], "camera_to_base": calibration["camera_to_base"]}


class DetectRegionOverrideTests(unittest.TestCase):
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
        revision = self.client.get("/api/v1/state").json()["revision"]
        self.client.post(
            "/api/v1/commands",
            json={"request_id": str(uuid4()), "expected_revision": revision,
                  "action": "control.acquire", "params": {}},
        ).raise_for_status()
        core = self.app.state.planner
        assets = core.data / "assets"
        assets.mkdir(parents=True, exist_ok=True)
        (assets / f"{ASSET}.png").write_bytes(b"")
        (assets / f"{ASSET}.rgbd").mkdir()
        patches = [
            mock.patch.object(core.database, "profile", lambda kind, id, revision=None: CELL),
            mock.patch.object(api, "detect_parts", fake_detect),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def detect(self, payload):
        return self.client.post(f"/api/v1/teaching/detect/{ASSET}", json=payload)

    def test_the_profile_region_is_used_without_one_in_the_request(self):
        answer = self.detect({"cell_profile_id": "cell", "location": "inspect_b"}).json()
        self.assertEqual(answer["region"], [0.1, 0.1, 0.2, 0.2])
        self.assertEqual(answer["camera_to_base"], "b")

    def test_a_drawn_region_is_tried_with_the_pose_of_its_location(self):
        drawn = [0.35, 0.32, 0.42, 0.5]
        answer = self.detect(
            {"cell_profile_id": "cell", "location": "inspect_a", "region": drawn}
        ).json()
        self.assertEqual(answer["region"], drawn)
        self.assertEqual(answer["camera_to_base"], "a")
        events = self.app.state.planner.database.events()
        detected = [event for event in events if event["type"] == "RgbdDetectionCompleted"]
        self.assertTrue(detected[-1]["payload"]["region_from_payload"])


if __name__ == "__main__":
    unittest.main()
