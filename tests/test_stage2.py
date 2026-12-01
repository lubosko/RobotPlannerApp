"""Stage 2 contracts are deterministic and remain closed without commissioning."""

import json
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest

import numpy as np

from robot_planner.estun_socket import EstunSocketServer, PROTOCOL
from robot_planner.rgbd import detect_parts, verify_new_object
from robot_planner.calibration import camera_to_base, transform_from_pose
from robot_planner.commissioning import CommissioningError, pose_observation
from estun_platform.recording import export_physical_run, inspect_recording


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class EstunProtocolTests(unittest.TestCase):
    def test_telemetry_handshake_allows_controller_startup_delay(self):
        command_port, telemetry_port = free_port(), free_port()
        while telemetry_port == command_port:
            telemetry_port = free_port()
        server = EstunSocketServer(lambda _value: None)
        self.addCleanup(server.close)
        server.configure(
            {
                "adapter": "estun_socket",
                "controller": {
                    "listen_enabled": True,
                    "bind_host": "127.0.0.1",
                    "command_port": command_port,
                    "telemetry_port": telemetry_port,
                    "socket_peer_ip": "127.0.0.1",
                    "robot_id": "test-er7",
                },
            }
        )
        deadline = time.monotonic() + 2
        connection = None
        while time.monotonic() < deadline:
            try:
                connection = socket.create_connection(("127.0.0.1", telemetry_port), 0.2)
                break
            except OSError:
                time.sleep(0.02)
        self.assertIsNotNone(connection)
        self.addCleanup(connection.close)
        time.sleep(2.2)
        connection.sendall(
            json.dumps(
                {
                    "schema": PROTOCOL,
                    "type": "hello",
                    "channel": "telemetry",
                    "robot_id": "test-er7",
                }
            ).encode()
            + b"\n"
        )
        connection.settimeout(2)
        self.assertEqual(
            json.loads(connection.makefile("rb").readline())["type"], "hello_ack"
        )

    def test_controller_initiated_channels_and_idempotent_skill_result(self):
        telemetry = []
        command_port, telemetry_port = free_port(), free_port()
        while telemetry_port == command_port:
            telemetry_port = free_port()
        server = EstunSocketServer(telemetry.append, motion_authorizer=lambda: True)
        self.addCleanup(server.close)
        server.configure(
            {
                "adapter": "estun_socket",
                "controller": {
                    "listen_enabled": True,
                    "bind_host": "127.0.0.1",
                    "command_port": command_port,
                    "telemetry_port": telemetry_port,
                    "host": "192.0.2.10",
                    "socket_peer_ip": "127.0.0.1",
                    "robot_id": "test-er7",
                },
            }
        )
        self.assertEqual(server.status()["expected_robot_ip"], "127.0.0.1")
        deadline = time.monotonic() + 2
        command = telemetry_socket = None
        while time.monotonic() < deadline:
            try:
                command = socket.create_connection(("127.0.0.1", command_port), 0.2)
                telemetry_socket = socket.create_connection(("127.0.0.1", telemetry_port), 0.2)
                break
            except OSError:
                time.sleep(0.02)
        self.assertIsNotNone(command)
        self.addCleanup(command.close)
        self.addCleanup(telemetry_socket.close)
        for connection, channel in ((command, "command"), (telemetry_socket, "telemetry")):
            connection.sendall(
                json.dumps(
                    {
                        "schema": PROTOCOL,
                        "type": "hello",
                        "channel": channel,
                        "robot_id": "test-er7",
                    }
                ).encode()
                + b"\n"
            )
            self.assertEqual(json.loads(connection.makefile("rb").readline())["type"], "hello_ack")
        telemetry_socket.sendall(
            json.dumps(
                {
                    "schema": "JointState.v1",
                    "source": "controller",
                    "units": "rad_m",
                    "sequence": 1,
                    "names": [f"joint_{index}" for index in range(1, 7)],
                    "positions": [0.0] * 6,
                    "controller_pose_raw": {
                        "xyz_mm": [0.0, 0.0, 0.0],
                        "abc_deg": [0.0, 0.0, 0.0],
                    },
                    "controller_state": "ready",
                    "mode": "automatic",
                    "program": "RPP_TELEMETRY",
                    "alarms": [],
                    "io": {},
                    "source_time_ns": None,
                }
            ).encode()
            + b"\n"
        )
        reader = command.makefile("rb")

        def robot():
            request = json.loads(reader.readline())
            command.sendall(
                json.dumps(
                    {
                        "schema": "SkillResult.v1",
                        "command_id": request["command_id"],
                        "sequence": request["sequence"],
                        "state": "accepted",
                        "controller_state": "executing",
                    }
                ).encode()
                + b"\n"
            )
            time.sleep(0.02)
            command.sendall(
                json.dumps(
                    {
                        "schema": "SkillResult.v1",
                        "command_id": request["command_id"],
                        "sequence": request["sequence"],
                        "state": "completed",
                        "controller_state": "ready",
                    }
                ).encode()
                + b"\n"
            )

        worker = threading.Thread(target=robot)
        worker.start()
        result = server.dispatch("inspect_a", command_id="fixed-command", timeout=2)
        worker.join(2)
        self.assertEqual(result["state"], "completed")
        self.assertEqual(server.dispatch("inspect_a", command_id="fixed-command"), result)
        deadline = time.monotonic() + 1
        while not telemetry and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(telemetry[0]["sequence"], 1)

    def test_motion_skill_is_blocked_without_commissioning_authorization(self):
        server = EstunSocketServer(lambda _value: None)
        self.addCleanup(server.close)
        with self.assertRaisesRegex(Exception, "PHYSICAL_MOTION_DISABLED"):
            server.dispatch("inspect_a")

    def test_commissioning_authorization_is_explicit_and_skill_scoped(self):
        server = EstunSocketServer(
            lambda _value: None,
            commissioning_authorizer=lambda skill, params: (
                skill == "inspect_a" and params == {}
            ),
        )
        self.addCleanup(server.close)
        with self.assertRaisesRegex(Exception, "ESTUN_COMMAND_CHANNEL_UNAVAILABLE"):
            server.dispatch("inspect_a", commissioning=True)
        with self.assertRaisesRegex(Exception, "PHYSICAL_MOTION_DISABLED"):
            server.dispatch("inspect_b", commissioning=True)
        with self.assertRaisesRegex(Exception, "ESTUN_SKILL_PARAMS_INVALID"):
            server.dispatch("inspect_a", {"unexpected": True}, commissioning=True)

    def test_dynamic_pick_parameters_are_bounded_before_wire_dispatch(self):
        server = EstunSocketServer(
            lambda _value: None,
            commissioning_authorizer=lambda _skill, _params: True,
        )
        self.addCleanup(server.close)
        params = {
            "position_base_m": [0.4, -0.2, 0.1],
            "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
            "approach_m": 0.1,
            "grasp_offset_m": [0.0, 0.0, 0.01],
            "candidate_id": "candidate-1",
        }
        with self.assertRaisesRegex(Exception, "ESTUN_COMMAND_CHANNEL_UNAVAILABLE"):
            server.dispatch("approach_pick", params, commissioning=True)
        with self.assertRaisesRegex(Exception, "ESTUN_SKILL_PARAMS_INVALID"):
            server.dispatch(
                "approach_pick",
                {**params, "orientation_xyzw": [0.0, 0.0, 0.0, 0.5]},
                commissioning=True,
            )


class RgbdDetectionTests(unittest.TestCase):
    def test_camera_to_base_is_derived_from_flange_pose(self):
        base_to_flange = transform_from_pose([0.4, -0.2, 0.8], [0, 0, 0, 1])
        flange_to_camera = transform_from_pose([0.05, 0.0, 0.1], [0, 0, 0, 1])
        result = np.asarray(camera_to_base(base_to_flange, flange_to_camera))
        np.testing.assert_allclose(result[:3, 3], [0.45, -0.2, 0.9])

    def test_separated_part_is_reported_in_camera_and_base_coordinates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            depth = np.full((120, 160), 1000, dtype=np.uint16)
            depth[35:75, 55:105] = 960
            np.save(root / "depth_raw.npy", depth)
            (root / "report.json").write_text(
                json.dumps(
                    {
                        "depth": {"scale_mm": 1.0},
                        "intrinsics": {
                            "depth_intrinsic": {
                                "fx": 120,
                                "fy": 120,
                                "cx": 80,
                                "cy": 60,
                            }
                        },
                    }
                )
            )
            result = detect_parts(
                root,
                {"camera_to_base": np.eye(4).tolist()},
                [0, 0, 1, 1],
                minimum_pixels=100,
            )
            self.assertFalse(result["empty_confirmed"])
            self.assertEqual(len(result["candidates"]), 1)
            self.assertGreater(result["candidates"][0]["confidence"], 0.8)
            self.assertEqual(result["candidates"][0]["bbox_px"], [55, 35, 50, 40])

    def test_unresolved_foreground_is_not_reported_as_empty(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            depth = np.full((120, 160), 1000, dtype=np.uint16)
            depth[35:45, 55:65] = 960
            np.save(root / "depth_raw.npy", depth)
            (root / "report.json").write_text(json.dumps({
                "depth": {"scale_mm": 1.0},
                "intrinsics": {"depth_intrinsic": {
                    "fx": 120, "fy": 120, "cx": 80, "cy": 60,
                }},
            }))
            result = detect_parts(
                root,
                {"camera_to_base": np.eye(4).tolist()},
                [0, 0, 1, 1],
                minimum_pixels=180,
            )
            self.assertEqual(result["candidates"], [])
            self.assertTrue(result["uncertain"])
            self.assertFalse(result["empty_confirmed"])

    def test_tilted_support_plane_does_not_create_false_parts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            y, x = np.indices((120, 160))
            depth_m = 1.0 / (1.0 - 0.22 * (x - 80) / 120 - 0.12 * (y - 60) / 120)
            depth = np.rint(depth_m * 1000).astype(np.uint16)
            np.save(root / "depth_raw.npy", depth)
            (root / "report.json").write_text(json.dumps({
                "depth": {"scale_mm": 1.0},
                "intrinsics": {"depth_intrinsic": {
                    "fx": 120, "fy": 120, "cx": 80, "cy": 60,
                }},
            }))
            empty = detect_parts(root, {"camera_to_base": np.eye(4).tolist()}, [0, 0, 1, 1])
            self.assertTrue(empty["empty_confirmed"])
            depth[35:75, 55:105] -= 20
            np.save(root / "depth_raw.npy", depth)
            occupied = detect_parts(root, {"camera_to_base": np.eye(4).tolist()}, [0, 0, 1, 1])
            self.assertEqual(len(occupied["candidates"]), 1)
            self.assertEqual(occupied["candidates"][0]["bbox_px"], [55, 35, 50, 40])

    def test_destination_requires_new_depth_object(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            before, after = root / "before", root / "after"
            before.mkdir()
            after.mkdir()
            depth = np.full((120, 160), 1000, dtype=np.uint16)
            report = json.dumps({"depth": {"scale_mm": 1.0}})
            for bundle in (before, after):
                (bundle / "report.json").write_text(report)
                np.save(bundle / "depth_raw.npy", depth)
            unchanged = verify_new_object(before, after, [0, 0, 1, 1], minimum_pixels=100)
            self.assertFalse(unchanged["verified"])
            moved = depth.copy()
            moved[40:80, 60:100] -= 14
            np.save(after / "depth_raw.npy", moved)
            placed = verify_new_object(before, after, [0, 0, 1, 1], minimum_pixels=100)
            self.assertTrue(placed["verified"])
            self.assertGreaterEqual(placed["new_object_pixels"], 1400)


class PhysicalEvidenceTests(unittest.TestCase):
    def test_physical_mcap_contains_only_recorded_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "physical.mcap"
            export_physical_run(
                {
                    "physical_motion": True,
                    "run_id": "run-1",
                    "events": [
                        {
                            "sequence": 1,
                            "timestamp_ns": 100,
                            "type": "PhysicalSkillRequested",
                            "payload": {"run_id": "run-1", "skill": "inspect_a"},
                        },
                        {
                            "sequence": 2,
                            "timestamp_ns": 200,
                            "type": "PhysicalRgbdCaptured",
                            "payload": {"run_id": "run-1", "asset_id": "image-1"},
                        },
                    ],
                },
                path,
            )
            report = inspect_recording(path)
            self.assertEqual(report["topics"]["/robot/skill_commands"], 1)
            self.assertEqual(report["topics"]["/camera/rgbd_references"], 1)


class CommissioningEvidenceTests(unittest.TestCase):
    def test_world_null_tool_pose_is_normalized(self):
        observation = pose_observation(
            {
                "label": "independent_pose",
                "positions_deg": [1, 2, 3, 4, 5, 6],
                "controller_pose_raw": {
                    "xyz_mm": [100, 200, 300],
                    "abc_deg": [10, 20, 30],
                },
                "capture_context": {
                    "tool": "null_tool",
                    "tool_tcp_mm_deg": [0, 0, 0, 0, 0, 0],
                    "coordinate_system": "World",
                },
            },
            "ESTUN-ER7",
        )
        self.assertEqual(observation["robot_id"], "ESTUN-ER7")
        self.assertAlmostEqual(observation["positions_rad"][0], np.pi / 180)

    def test_non_null_tool_pose_is_rejected(self):
        with self.assertRaisesRegex(CommissioningError, "POSE_CAPTURE_CONTEXT_INVALID"):
            pose_observation(
                {
                    "label": "unsafe",
                    "positions_deg": [0] * 6,
                    "controller_pose_raw": {"xyz_mm": [0] * 3, "abc_deg": [0] * 3},
                    "capture_context": {
                        "tool": "tool_140mm",
                        "tool_tcp_mm_deg": [0, 0, 140, 0, 0, 0],
                        "coordinate_system": "World",
                    },
                },
                "ESTUN-ER7",
            )


if __name__ == "__main__":
    unittest.main()
