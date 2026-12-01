"""Camera profile, light check and operator-confirmed tool verification."""

from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from robot_planner.api import create_app
from robot_planner.physical import PhysicalMoveAll, PhysicalRunError


class CameraProfileTests(unittest.TestCase):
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
        self.core = self.app.state.planner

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

    def bundle(self, level):
        asset_id = uuid4().hex
        assets = self.core.data / "assets"
        folder = assets / f"{asset_id}.rgbd"
        folder.mkdir(parents=True)
        image = Image.new("RGB", (40, 20), (level, level, level))
        image.save(folder / "color.png")
        image.save(assets / f"{asset_id}.png")
        np.save(folder / "depth_raw.npy", np.full((20, 40), 500, dtype=np.uint16))
        return asset_id, folder

    def test_settings_shape_is_checked_and_stored(self):
        saved = self.command(
            "profiles.save",
            {"kind": "cameras", "name": "Cell light",
             "settings": {"color": {"auto_exposure": False, "exposure": 120}}},
        )
        self.assertEqual(saved["settings"], {"color": {"auto_exposure": False, "exposure": 120}})
        self.assertIsNone(saved["light_reference"])
        self.assertTrue(saved["stop_cycle_on_light_change"])
        listed = self.client.get("/api/v1/profiles/cameras").json()
        self.assertEqual([value["id"] for value in listed], [saved["id"]])
        for settings in (
            {"colour": {}},
            {"color": {"exposure": "120"}},
            {"color": {"exposure": True}},
            {"depth": {"white_balance": 1}},
            [],
        ):
            response = self.command(
                "profiles.save", {"kind": "cameras", "name": "Bad", "settings": settings}, 422
            )
            self.assertEqual(response["detail"], "CAMERA_SETTINGS_INVALID")

    def test_reference_is_computed_by_the_server_and_compared(self):
        reference_asset, _ = self.bundle(120)
        saved = self.command(
            "profiles.save",
            {"kind": "cameras", "name": "Cell light",
             "light_reference_asset_id": reference_asset,
             "light_region": [0.0, 0.0, 1.0, 1.0],
             "light_tolerance": {"mean_luminance": 10}},
        )
        self.assertEqual(saved["light_reference"]["mean_luminance"], 120.0)
        self.assertEqual(saved["light_reference"]["asset_id"], reference_asset)
        _, same = self.bundle(125)
        _, darker = self.bundle(90)
        self.assertTrue(self.core.light_check(same, saved)["ok"])
        check = self.core.light_check(darker, saved)
        self.assertFalse(check["ok"])
        self.assertIn("mean_luminance", [item["measure"] for item in check["failures"]])
        self.assertTrue(check["stop_cycle"])
        self.assertIsNone(self.core.light_check(darker, {"light_reference": None}))
        # A later revision keeps the reference unless it is cleared.
        kept = self.command(
            "profiles.save",
            {"kind": "cameras", "id": saved["id"], "base_revision": saved["revision"],
             "name": "Cell light"},
        )
        self.assertEqual(kept["light_reference"], saved["light_reference"])
        cleared = self.command(
            "profiles.save",
            {"kind": "cameras", "id": kept["id"], "base_revision": kept["revision"],
             "name": "Cell light", "clear_light_reference": True},
        )
        self.assertIsNone(cleared["light_reference"])
        response = self.command(
            "profiles.save",
            {"kind": "cameras", "name": "Bad", "light_tolerance": {"brightness": 1}}, 422,
        )
        self.assertEqual(response["detail"], "LIGHT_TOLERANCE_INVALID")

    def test_tool_can_be_confirmed_by_the_operator_without_a_readback(self):
        tools = self.client.get("/api/v1/profiles/tools").json()
        tool = next(value for value in tools if value["id"] == "estun-tool-2")
        payload = {
            **tool, "kind": "tools", "base_revision": tool["revision"],
            "gripper_control_mode": "single_output", "open_output": None,
            "close_output": None, "control_output": 10, "open_level": 1,
            "closed_level": 0, "verified": True,
        }
        refused = self.command("profiles.save", payload, 422)
        self.assertEqual(refused["detail"], "CONTROLLER_TOOL_READBACK_UNAVAILABLE")
        saved = self.command(
            "profiles.save", {**payload, "verification": "operator_confirmed"}
        )
        self.assertEqual(saved["status"], "verified")
        self.assertEqual(saved["verification"], "operator_confirmed")
        self.assertIsNone(saved["controller_readback"])
        self.assertEqual(saved["pick_depth_mm"], 3.0)


class CycleLightStopTests(unittest.TestCase):
    def run_cycle(self, light):
        events = []

        def capture(location):
            asset = {"asset_id": "a" * 32, "bundle": Path("."), "capture": {"aligned": True}}
            if location == "inspect_a":
                asset["light_check"] = light
            return asset

        runner = PhysicalMoveAll(
            type("Link", (), {"dispatch": lambda self, *a, **k: {"state": "completed"}})(),
            capture,
            lambda asset, inspect: {"candidates": [], "uncertain": False},
            lambda kind, payload: events.append((kind, payload)),
            {},
        )
        return runner, events

    def test_changed_light_stops_before_any_pick_skill(self):
        light = {"ok": False, "failures": [{"measure": "mean_luminance"}], "stop_cycle": True}
        runner, events = self.run_cycle(light)
        with self.assertRaisesRegex(PhysicalRunError, "LIGHT_CONDITIONS_CHANGED"):
            runner.run("run", {}, {}, {"inspect_a": {}, "inspect_b": {}})
        skills = [payload.get("skill") for kind, payload in events if kind == "PhysicalSkillRequested"]
        self.assertNotIn("approach_pick", skills)
        self.assertIn("PhysicalLightChanged", [kind for kind, _ in events])


if __name__ == "__main__":
    unittest.main()
