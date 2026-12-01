"""Tool-frame and Foxglove supervision regression tests."""

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from uuid import uuid4
import xml.etree.ElementTree as ET

from fastapi.testclient import TestClient

from robot_planner.api import create_app
from robot_planner.runtime_urdf import rewrite_mesh_urls, tool_transform
from robot_planner.telemetry import TelemetrySupervisor


class _RunningProcess:
    @staticmethod
    def poll():
        return None


class ToolFrameTests(unittest.TestCase):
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

    def test_seeded_tool_two_is_draft_and_exact(self):
        tools = self.client.get("/api/v1/profiles/tools").json()
        tool = next(value for value in tools if value["id"] == "estun-tool-2")
        self.assertEqual(tool["controller_tool_id"], 2)
        self.assertEqual(tool["tcp_frame"], "flange")
        self.assertEqual(
            tool["tcp_mm_deg"],
            [5.924235, -45.478601, 162.041318, 0.0, 0.0, 0.0],
        )
        self.assertEqual(tool["status"], "draft")
        self.assertIsNone(tool["open_output"])

    def test_verified_tool_rejects_client_supplied_readback_without_live_telemetry(self):
        tool = next(
            value
            for value in self.client.get("/api/v1/profiles/tools").json()
            if value["id"] == "estun-tool-2"
        )
        response = self.command(
            "profiles.save",
            {
                **tool,
                "kind": "tools",
                "base_revision": tool["revision"],
                "open_output": 10,
                "close_output": 11,
                "gripper_control_mode": "dual_output",
                "control_output": None,
                "open_level": None,
                "closed_level": None,
                "verified": True,
                "controller_readback": {
                    "active_tool_id": 1,
                    "tcp_mm_deg": tool["tcp_mm_deg"],
                },
            },
            expected=422,
        )
        self.assertEqual(response["detail"], "CONTROLLER_TOOL_READBACK_UNAVAILABLE")

    def test_single_output_gripper_keeps_confirmed_wiring_as_draft(self):
        tool = next(
            value for value in self.client.get("/api/v1/profiles/tools").json()
            if value["id"] == "estun-tool-2"
        )
        saved = self.command(
            "profiles.save",
            {
                **tool,
                "kind": "tools",
                "base_revision": tool["revision"],
                "gripper_control_mode": "single_output",
                "control_output": 10,
                "open_output": None,
                "close_output": None,
                "verified": False,
            },
        )
        self.assertEqual(saved["status"], "draft")
        self.assertEqual(saved["control_output"], 10)
        self.assertEqual(saved["open_level"], 0)
        self.assertEqual(saved["closed_level"], 1)

    def test_single_output_gripper_requires_explicit_levels_before_verification(self):
        tool = next(
            value for value in self.client.get("/api/v1/profiles/tools").json()
            if value["id"] == "estun-tool-2"
        )
        response = self.command(
            "profiles.save",
            {
                **tool,
                "kind": "tools",
                "base_revision": tool["revision"],
                "gripper_control_mode": "single_output",
                "control_output": 10,
                "open_output": None,
                "close_output": None,
                "open_level": None,
                "closed_level": None,
                "verified": True,
                "controller_readback": {
                    "active_tool_id": 2,
                    "tcp_mm_deg": tool["tcp_mm_deg"],
                },
            },
            expected=422,
        )
        self.assertEqual(response["detail"], "GRIPPER_OUTPUT_LEVELS_REQUIRED")

    def test_runtime_urdf_contains_active_tcp_without_mutating_package(self):
        station = self.client.get("/api/v1/state").json()["workstation"]
        tool = next(
            value
            for value in self.client.get("/api/v1/profiles/tools").json()
            if value["id"] == "estun-tool-2"
        )
        updated = self.command(
            "profiles.save",
            {
                **station,
                "kind": "workstations",
                "base_revision": station["revision"],
                "tool": tool["name"],
                "tool_profile_id": tool["id"],
                "tool_profile_revision": tool["revision"],
            },
        )
        self.command("workstations.activate", {"id": updated["id"]})
        response = self.client.get("/api/v1/runtime/robot.urdf")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn('link name="active_tcp"', response.text)
        self.assertIn('joint name="active_tool_tcp_fixed"', response.text)
        self.assertIsNotNone(ET.fromstring(response.text).find(".//link"))

    def test_runtime_mesh_rewrite_uses_one_package_namespace(self):
        urdf = rewrite_mesh_urls(
            '<robot name="test"><link name="base"><visual><geometry>'
            '<mesh filename="meshes/visual/link.stl" />'
            '</geometry></visual></link></robot>'
        )
        self.assertIn(
            'filename="package://robot-planner-model/meshes/visual/link.stl"',
            urdf,
        )

    def test_runtime_mesh_rewrite_rejects_traversal(self):
        for path in ("../secret.stl", "/absolute.stl", "meshes/./part.stl"):
            with self.subTest(path=path), self.assertRaisesRegex(
                ValueError, "ROBOT_MODEL_PATH_INVALID"
            ):
                rewrite_mesh_urls(
                    f'<robot name="test"><link name="base"><visual><geometry>'
                    f'<mesh filename="{path}" /></geometry></visual></link></robot>'
                )

    def test_estun_tcp_conversion_uses_metres_and_urdf_rpy(self):
        xyz, rpy = tool_transform(
            [5.924235, -45.478601, 162.041318, 10.0, 20.0, 30.0]
        )
        for actual, expected in zip(
            xyz, [0.005924235, -0.045478601, 0.162041318]
        ):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(rpy[0], 30.0 * 3.141592653589793 / 180.0)
        self.assertAlmostEqual(rpy[2], 10.0 * 3.141592653589793 / 180.0)


class TelemetrySupervisorStatusTests(unittest.TestCase):
    def test_startup_and_stream_status_are_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            supervisor = TelemetrySupervisor.__new__(TelemetrySupervisor)
            supervisor.status_path = Path(directory) / "status.json"
            supervisor.process = _RunningProcess()
            supervisor.error_code = None
            supervisor.port_available = True
            supervisor.model_id = "estun.er7-910-mi"
            supervisor.model_version = "0.1.2"
            supervisor.restart_count = 0
            supervisor.lock = threading.RLock()
            supervisor.latest = {"sequence": 1}
            supervisor.status_path.write_text(
                json.dumps(
                    {
                        "state": "starting",
                        "startup_phase": "loading_model",
                        "last_sequence": None,
                        "last_message_ns": None,
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(supervisor.status()["state"], "starting")
            supervisor.status_path.write_text(
                json.dumps(
                    {
                        "state": "running",
                        "startup_phase": "streaming",
                        "last_sequence": 12,
                        "last_message_ns": time.time_ns(),
                    }
                ),
                encoding="utf-8",
            )
            status = supervisor.status()
            self.assertEqual(status["state"], "running")
            self.assertTrue(status["joint_stream_ready"])
            self.assertEqual(status["last_sequence"], 12)
