"""Application boundary tests with independent client sessions and real SQLite stores."""

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from robot_planner.api import create_app


class PlannerApiTests(unittest.TestCase):
    def test_calibration_records_selected_residual_limits(self):
        solved = {
            "flange_to_camera": [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            "translation_rms_m": 0.0008686,
            "rotation_rms_deg": 0.53353,
            "observations": 7,
        }
        with patch("robot_planner.core.solve_eye_in_hand", return_value=solved.copy()):
            accepted = self.command(
                "calibration.solve",
                {
                    "observations": [],
                    "translation_limit_m": 0.002,
                    "rotation_limit_deg": 0.6,
                },
            )
            default = self.command("calibration.solve", {"observations": []})

        self.assertEqual(accepted["profile"]["status"], "verified")
        self.assertEqual(accepted["profile"]["rotation_limit_deg"], 0.6)
        self.assertEqual(accepted["profile"]["translation_limit_m"], 0.002)
        self.assertEqual(default["profile"]["status"], "draft")
        self.assertEqual(default["profile"]["rotation_limit_deg"], 0.5)

    def test_camera_failure_never_returns_synthetic_image(self):
        from robot_planner.core import Rejected

        with patch(
            "robot_planner.api.Camera.capture",
            side_effect=Rejected("CAMERA_TIMEOUT", 504),
        ):
            response = self.client.post("/api/v1/teaching/capture?source=orbbec")
        self.assertEqual(response.status_code, 504)
        self.assertEqual(response.json()["detail"], "CAMERA_TIMEOUT")
        self.assertFalse((Path(self.temp.name) / "assets").exists())

    def test_camera_source_and_identity(self):
        # Phase A6: "camera" is the source, "orbbec" an alias; the response
        # names the camera from a v2 report or from the worker's "device".
        reports = {
            "camera": {"contract": 2, "passed": True, "camera": {
                "vendor": "Orbbec", "model": "Gemini 335", "serial": "CP1", "driver": "x"}},
            "orbbec": {"passed": True, "device": "Orbbec Gemini 335"},
        }
        expected = {
            "camera": {"vendor": "Orbbec", "model": "Gemini 335", "serial": "CP1"},
            "orbbec": {"vendor": None, "model": "Orbbec Gemini 335", "serial": None},
        }
        for source, report in reports.items():
            with self.subTest(source=source), patch(
                "robot_planner.api.Camera.capture", return_value=report
            ):
                response = self.client.post(f"/api/v1/teaching/capture?source={source}")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["source"], "camera")
                self.assertEqual(response.json()["camera"], expected[source])
        response = self.client.post("/api/v1/teaching/capture?source=realsense")
        self.assertEqual(response.status_code, 422)

    def test_licence_import_stores_without_judging(self):
        document = {
            "licence": 1, "key_id": "rp-test",
            "payload": {"product": "driver:orbbec-gemini", "serial": "CP 1/2",
                        "customer": "C", "issued": "2026-11-24", "expires": None,
                        "features": []},
            "signature": "not-checked-by-the-server",
        }
        response = self.client.post("/api/v1/licences", content=json.dumps(document))
        self.assertEqual(response.status_code, 200)
        name = response.json()["file"]
        self.assertRegex(name, r"^driver-orbbec-gemini-CP-1-2-[0-9a-f]{12}\.rpplicense$")
        stored = Path(self.temp.name) / "licences" / name
        self.assertEqual(json.loads(stored.read_text(encoding="utf-8")), document)
        listed = self.client.get("/api/v1/licences").json()
        self.assertEqual([item["serial"] for item in listed], ["CP 1/2"])
        for bad in (b"{", b"[]", json.dumps({**document, "licence": 2}).encode(),
                    json.dumps({**document, "payload": {"product": "x"}}).encode()):
            with self.subTest(bad=bad[:20]):
                response = self.client.post("/api/v1/licences", content=bad)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["detail"], "LICENCE_FILE_INVALID")

    def test_camera_driver_status(self):
        status = {"drivers": [], "driver": None, "error": "CAMERA_DRIVER_NOT_FOUND"}
        with patch("robot_planner.api.Camera.status", return_value=status) as call:
            response = self.client.get("/api/v1/camera/driver")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), status)
        call.assert_called_once()

    def test_camera_requires_control(self):
        self.command("control.release")
        with patch("robot_planner.api.Camera.capture") as capture:
            response = self.client.post("/api/v1/teaching/capture?source=orbbec")
        self.assertEqual(response.status_code, 403)
        capture.assert_not_called()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.app = create_app(Path(self.temp.name), interval=0.01)
        self.client = TestClient(self.app, client=("127.0.0.1", 50001))
        self.client.__enter__()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.client.__exit__, None, None, None)
        credentials = dict(username="technician", password="test-password-123")
        self.assertEqual(
            self.client.post("/api/v1/setup", json=credentials).status_code, 200
        )
        login = self.client.post("/api/v1/login", json=credentials).json()
        self.client.headers.update(
            {"x-client-id": str(uuid4()), "x-csrf-token": login["csrf"]}
        )
        self.command("control.acquire")

    def command(self, action, params=None, client=None, request_id=None, expected=200):
        client = client or self.client
        revision = client.get("/api/v1/state").json()["revision"]
        response = client.post(
            "/api/v1/commands",
            json=dict(
                request_id=request_id or str(uuid4()),
                expected_revision=revision,
                action=action,
                params=params or {},
            ),
        )
        self.assertEqual(response.status_code, expected, response.text)
        return response.json()

    def profiles(self):
        first = self.client.post("/api/v1/teaching/capture").json()
        obj = self.command(
            "profiles.save",
            dict(
                kind="objects",
                name="Test gear",
                dimensions_mm=[40, 40, 20],
                samples=[dict(asset_id=first["asset_id"], roi=[0.2, 0.2, 0.6, 0.6])],
            ),
        )
        second = self.client.post("/api/v1/teaching/capture").json()
        obj = self.command(
            "profiles.test",
            dict(
                kind="objects",
                id=obj["id"],
                revision=obj["revision"],
                asset_id=second["asset_id"],
                roi=[0.2, 0.2, 0.6, 0.6],
            ),
        )["profile"]
        manipulation = self.command(
            "profiles.save",
            dict(
                kind="manipulations",
                name="Test grasp",
                object_id=obj["id"],
                object_revision=obj["revision"],
            ),
        )
        manipulation = self.command(
            "profiles.test",
            dict(
                kind="manipulations",
                id=manipulation["id"],
                revision=manipulation["revision"],
            ),
        )["profile"]
        return obj, manipulation

    def wait_job(self):
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            state = self.client.get("/api/v1/state").json()
            if not state["active"]:
                return state["latest_job"]
            time.sleep(0.02)
        self.fail("Job did not finish")

    def test_manipulation_validation_publishes_visible_simulation(self):
        initial_positions = self.client.get("/api/v1/state").json()["joint_state"][
            "positions"
        ]
        obj, manipulation = self.profiles()
        state = self.client.get("/api/v1/state").json()
        simulation = state["simulation"]
        self.assertTrue(simulation["passed"])
        self.assertEqual(simulation["object"]["id"], obj["id"])
        self.assertEqual(simulation["manipulation"]["id"], manipulation["id"])
        self.assertEqual(
            simulation["phases"],
            ["home", "approach", "pick", "transfer", "place", "home"],
        )
        self.assertEqual(simulation["scope"], "mujoco_kinematics_and_collision_preview")
        self.assertEqual(simulation["joint_trajectory"]["source"], "planned")
        self.assertFalse(simulation["joint_trajectory"]["safety_authority"])
        self.assertIsNone(state["simulation_playback"])
        self.assertEqual(state["joint_state"]["source"], "simulation")
        self.assertEqual(state["joint_state"]["positions"], initial_positions)
        events = self.client.get("/api/v1/events?after=0").json()
        self.assertTrue(
            any(event["type"] == "SimulationValidationCompleted" for event in events)
        )
        self.assertFalse(
            any(event["type"] == "SimulationPlaybackStarted" for event in events)
        )

    def test_simulation_replay_is_explicit_single_source_and_runs_once(self):
        self.profiles()
        idle_before = self.client.get("/api/v1/state").json()
        time.sleep(0.1)
        idle_after = self.client.get("/api/v1/state").json()
        self.assertGreater(
            idle_after["joint_state"]["sequence"],
            idle_before["joint_state"]["sequence"],
        )
        self.assertEqual(
            idle_after["joint_state"]["positions"],
            idle_before["joint_state"]["positions"],
        )

        replay = self.command("simulation.replay")
        self.assertTrue(replay["playing"])
        playing = self.client.get("/api/v1/state").json()
        self.assertEqual(playing["simulation_playback"]["state"], "playing")
        self.assertEqual(playing["joint_state"]["source"], "replay")
        duplicate = self.command("simulation.replay", expected=409)
        self.assertEqual(duplicate["detail"], "SIMULATION_ALREADY_PLAYING")

        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            completed = self.client.get("/api/v1/state").json()
            if completed["simulation_playback"] is None:
                break
            time.sleep(0.02)
        else:
            self.fail("Simulation replay did not complete")
        self.assertEqual(completed["joint_state"]["source"], "simulation")
        final_positions = completed["joint_state"]["positions"]
        time.sleep(0.1)
        stationary = self.client.get("/api/v1/state").json()
        self.assertEqual(stationary["joint_state"]["positions"], final_positions)
        events = self.client.get("/api/v1/events?after=0").json()
        self.assertEqual(
            sum(event["type"] == "SimulationPlaybackStarted" for event in events),
            1,
        )
        self.assertEqual(
            sum(event["type"] == "SimulationPlaybackCompleted" for event in events),
            1,
        )

    def test_archived_part_is_hidden_blocked_and_restorable(self):
        obj, manipulation = self.profiles()
        self.command("profiles.archive", {"kind": "objects", "id": obj["id"]})
        active = self.client.get("/api/v1/profiles/objects").json()
        archived = self.client.get(
            "/api/v1/profiles/objects?include_archived=true"
        ).json()
        self.assertFalse(any(value["id"] == obj["id"] for value in active))
        self.assertTrue(
            any(value["id"] == obj["id"] and value["archived"] for value in archived)
        )
        self.command(
            "tasks.start",
            {"object_id": obj["id"], "manipulation_id": manipulation["id"]},
            expected=409,
        )
        self.command("profiles.restore", {"kind": "objects", "id": obj["id"]})
        restored = self.client.get("/api/v1/profiles/objects").json()
        self.assertTrue(any(value["id"] == obj["id"] for value in restored))

    def test_archived_part_can_be_permanently_deleted_with_manipulations(self):
        obj, manipulation = self.profiles()
        self.command(
            "profiles.delete_archived",
            {"kind": "objects", "id": obj["id"]},
            expected=409,
        )
        self.command("profiles.archive", {"kind": "objects", "id": obj["id"]})
        result = self.command(
            "profiles.delete_archived", {"kind": "objects", "id": obj["id"]}
        )
        self.assertGreaterEqual(result["object_revisions_deleted"], 1)
        self.assertEqual(result["manipulations_deleted"], 1)
        self.assertFalse(
            any(
                value["id"] == obj["id"]
                for value in self.client.get(
                    "/api/v1/profiles/objects?include_archived=true"
                ).json()
            )
        )
        self.assertFalse(
            any(
                value["id"] == manipulation["id"]
                for value in self.client.get("/api/v1/profiles/manipulations").json()
            )
        )

    def test_physical_motion_commands_are_rejected(self):
        state = self.client.get("/api/v1/state").json()
        self.assertFalse(state["physical_motion_enabled"])
        self.command(
            "controller.jog",
            {"axis": "J1", "direction": 1},
            expected=403,
        )
        self.command("controller.program.start", {"name": "MAIN"}, expected=403)

    def test_manual_world_null_tool_pose_is_persisted_as_evidence(self):
        result = self.command(
            "commissioning.pose.capture",
            {
                "label": "third_safe_pose",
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
        )
        self.assertEqual(result["observation"]["label"], "third_safe_pose")
        state = self.client.get("/api/v1/state").json()
        self.assertEqual(
            state["commissioning_evidence"]["poses"][0]["label"],
            "third_safe_pose",
        )

    def test_estun_workstation_keeps_mujoco_simulation_available(self):
        obj, manipulation = self.profiles()
        station = self.client.get("/api/v1/state").json()["workstation"]
        updated = self.command(
            "profiles.save",
            {
                **station,
                "kind": "workstations",
                "base_revision": station["revision"],
                "adapter": "estun_socket",
                "controller_binding": "simulation",
                "controller": {
                    "host": "192.168.6.63",
                    "port": None,
                    "protocol": None,
                },
            },
        )
        rebased = self.command(
            "profiles.rebase",
            {
                "id": manipulation["id"],
                "revision": manipulation["revision"],
                "workstation_id": updated["id"],
                "workstation_revision": updated["revision"],
            },
        )["profile"]
        verified = self.command(
            "profiles.test",
            {
                "kind": "manipulations",
                "id": rebased["id"],
                "revision": rebased["revision"],
            },
        )
        self.assertTrue(verified["passed"])
        state = self.client.get("/api/v1/state").json()
        self.assertEqual(state["workstation"]["adapter"], "estun_socket")
        self.assertTrue(state["simulation_available"])
        self.assertFalse(state["physical_motion_enabled"])
        self.assertEqual(
            self.command("controller.test")["error_code"],
            "CONTROLLER_CONFIGURATION_REQUIRED",
        )

    def test_duplicate_step_has_one_effect_and_conflicting_payload_rejected(self):
        request_id = str(uuid4())
        params = dict(axis="J1", direction=1, amount=0.1)
        self.command("jog.step", params, request_id=request_id)
        self.command("jog.step", params, request_id=request_id)
        self.assertAlmostEqual(
            self.client.get("/api/v1/state").json()["joints"][0], 0.1
        )
        self.command(
            "jog.step", dict(params, direction=-1), request_id=request_id, expected=409
        )

    def test_csrf_and_foreign_origin_rejected(self):
        response = self.client.post(
            "/api/v1/control/heartbeat", json={}, headers={"x-csrf-token": "invalid"}
        )
        self.assertEqual(response.status_code, 403)
        response = self.client.post(
            "/api/v1/control/heartbeat",
            json={},
            headers={"origin": "http://attacker.example"},
        )
        self.assertEqual(response.status_code, 403)

    def test_operator_cannot_take_owned_control_or_jog(self):
        self.command(
            "users.create",
            dict(username="operator", password="operator-password", role="operator"),
        )
        second = TestClient(self.app)
        login = second.post(
            "/api/v1/login",
            json=dict(username="operator", password="operator-password"),
        ).json()
        second.headers.update(
            {"x-client-id": str(uuid4()), "x-csrf-token": login["csrf"]}
        )
        self.command("control.acquire", client=second, expected=409)
        self.command(
            "jog.step", dict(axis="J1", direction=1), client=second, expected=403
        )
        self.assertFalse(second.get("/api/v1/state").json()["control"]["owned"])
        second.close()

    def test_jog_watchdog_stops_without_heartbeat(self):
        self.command("jog.start", dict(axis="J2", direction=1, speed=0.1))
        time.sleep(0.85)
        state = self.client.get("/api/v1/state").json()
        self.assertIsNone(state["jog"])
        position = state["joints"][1]
        self.assertGreater(position, 0)
        time.sleep(0.1)
        self.assertEqual(position, self.client.get("/api/v1/state").json()["joints"][1])

    def test_task_survives_client_disconnect_and_preserves_profile_snapshot(self):
        obj, manip = self.profiles()
        started = self.command(
            "tasks.start",
            dict(object_id=obj["id"], manipulation_id=manip["id"], count=3),
        )
        core = self.app.state.planner
        core.disconnect(
            dict(session=core.lease["session"]), self.client.headers["x-client-id"]
        )
        changed = self.command(
            "profiles.save",
            dict(
                obj, kind="objects", base_revision=obj["revision"], name="Changed gear"
            ),
        )
        job = self.wait_job()
        self.assertEqual(job["state"], "completed", job)
        self.assertEqual(job["snapshot"]["object"]["name"], "Test gear")
        self.assertGreater(changed["revision"], obj["revision"])
        report = self.client.get(f"/api/v1/jobs/{started['job_id']}/export/json").json()
        self.assertEqual(len(report["transfers"]), 3)

    def test_camera_failure_requires_review_not_empty_success(self):
        obj, manip = self.profiles()
        started = self.command(
            "tasks.start",
            dict(object_id=obj["id"], manipulation_id=manip["id"], fault="camera"),
        )
        self.assertEqual(self.wait_job()["state"], "review")
        evidence = self.command("review.inspect", dict(job_id=started["job_id"]))
        self.assertFalse(evidence["can_continue"])
        self.command("review.continue", dict(job_id=started["job_id"]), expected=409)

    def test_workstation_change_invalidates_manipulation(self):
        obj, manip = self.profiles()
        station = self.command(
            "profiles.save", dict(kind="workstations", name="Another cell")
        )
        self.command("workstations.activate", dict(id=station["id"]))
        self.command(
            "tasks.start",
            dict(object_id=obj["id"], manipulation_id=manip["id"]),
            expected=409,
        )

    def test_stale_manipulation_rebases_once_as_draft_then_revalidates(self):
        _, manipulation = self.profiles()
        station = self.client.get("/api/v1/state").json()["workstation"]
        updated = self.command(
            "profiles.save",
            dict(
                station,
                kind="workstations",
                base_revision=station["revision"],
                name=station["name"],
            ),
        )
        request_id = str(uuid4())
        params = dict(
            id=manipulation["id"],
            revision=manipulation["revision"],
            workstation_id=updated["id"],
            workstation_revision=updated["revision"],
        )
        first = self.command("profiles.rebase", params, request_id=request_id)
        repeated = self.command("profiles.rebase", params, request_id=request_id)
        self.assertEqual(first["profile"], repeated["profile"])
        rebased = first["profile"]
        self.assertEqual(rebased["status"], "draft")
        self.assertFalse(rebased["physical_verified"])
        self.assertEqual(
            rebased["rebased_from_revision"], manipulation["revision"]
        )
        self.assertEqual(rebased["workstation_revision"], updated["revision"])
        verified = self.command(
            "profiles.test",
            dict(
                kind="manipulations",
                id=rebased["id"],
                revision=rebased["revision"],
            ),
        )["profile"]
        self.assertEqual(verified["status"], "verified")

    def test_rebase_rejects_changed_tool(self):
        _, manipulation = self.profiles()
        station = self.client.get("/api/v1/state").json()["workstation"]
        updated = self.command(
            "profiles.save",
            dict(
                station,
                kind="workstations",
                base_revision=station["revision"],
                name=station["name"],
                tool="another-tool",
            ),
        )
        self.command(
            "profiles.rebase",
            dict(
                id=manipulation["id"],
                revision=manipulation["revision"],
                workstation_id=updated["id"],
                workstation_revision=updated["revision"],
            ),
            expected=409,
        )

    def test_verified_boundary_can_continue_without_replaying_transfers(self):
        obj, manip = self.profiles()
        self.app.state.planner.interval = 0.1
        started = self.command(
            "tasks.start",
            dict(object_id=obj["id"], manipulation_id=manip["id"], count=3),
        )
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            state = self.client.get("/api/v1/state").json()
            if state["active"] and state["active"]["phase"] == "cycle_verified":
                break
            time.sleep(0.01)
        else:
            self.fail("Verified checkpoint not reached")
        self.command("tasks.stop")
        self.assertEqual(self.wait_job()["state"], "review")
        evidence = self.command("review.inspect", dict(job_id=started["job_id"]))
        self.assertTrue(evidence["can_continue"], evidence)
        self.command("review.continue", dict(job_id=started["job_id"]))
        self.assertEqual(self.wait_job()["state"], "completed")
        report = self.client.get(f"/api/v1/jobs/{started['job_id']}/export/json").json()
        self.assertEqual(
            len([e for e in report["events"] if e["type"] == "SkillRequested"]), 6
        )

    def test_pause_occurs_after_verified_transfer_and_resume_completes(self):
        obj, manip = self.profiles()
        self.app.state.planner.interval = 0.04
        self.command(
            "tasks.start",
            dict(object_id=obj["id"], manipulation_id=manip["id"], count=3),
        )
        self.command("tasks.pause")
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            state = self.client.get("/api/v1/state").json()
            if state["active"] and state["active"]["phase"] == "paused":
                break
            time.sleep(0.01)
        else:
            self.fail("Task did not pause")
        self.command("tasks.resume")
        self.assertEqual(self.wait_job()["state"], "completed")

    def test_websocket_cursor_replays_only_new_events(self):
        cursor = self.client.get("/api/v1/state").json()["sequence"]
        self.command("jog.step", dict(axis="X", direction=1))
        with self.client.websocket_connect(
            f"/api/v1/events/ws?client_id={self.client.headers['x-client-id']}&after={cursor}"
        ) as socket:
            message = socket.receive_json()
            self.assertTrue(message["events"])
            self.assertTrue(all(e["sequence"] > cursor for e in message["events"]))
            self.assertTrue(message["state"]["control"]["owned"])


if __name__ == "__main__":
    unittest.main()
