"""Synthetic bundles exercise laser sessions without opening hardware."""

import json
import math
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np
from PIL import Image, ImageDraw

from robot_planner import laser_line as laser
from robot_planner.core import Planner, Rejected
from robot_planner.laser_service import LaserCommandsMixin, analyze_capture

INTRINSIC = {"fx": 900, "fy": 900, "cx": 640, "cy": 360}
PLANE = np.array([0.8, 0, 0.6, 0.196])


class MemoryDatabase:
    def __init__(self):
        self.settings = {}
        self.events = []

    def setting(self, key, default=None):
        return self.settings.get(key, default)

    def set_setting(self, key, value):
        json.dumps(value, allow_nan=False)
        self.settings[key] = value

    def event(self, kind, payload, actor=None):
        json.dumps(payload, allow_nan=False)
        self.events.append((kind, payload))

    def profile(self, collection, key, revision=None):
        if collection == "cells":
            return {"calibration_profile_id": "hand-eye", "calibration_profile_revision": 2, "inspect_a": {}}
        return {"id": "hand-eye", "revision": 2, "flange_to_camera": np.eye(4).tolist()}


class SyntheticCamera:
    def __init__(self):
        self.depth = 0.32
        self.line = True
        self.grid_error = None
        self.busy = False

    def capture(self, root, asset_id, settings=None):
        if self.busy:
            raise Rejected("CAMERA_BUSY")
        root.mkdir(parents=True, exist_ok=True)
        bundle = root / f"{asset_id}.rgbd"
        bundle.mkdir()
        z = self.depth
        grid = np.array([[i * .015, j * .015, z] for j in range(-3, 4) for i in range(-3, 4)])
        self.dots = laser.project_points(grid, INTRINSIC, None).tolist()
        image = Image.new("RGB", (1280, 720), (170, 170, 170))
        draw = ImageDraw.Draw(image)
        for x, y in self.dots:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(20, 20, 20))
        rgb = np.array(image)
        if self.line:
            x = (PLANE[3] - PLANE[2] * z) / PLANE[0]
            column = laser.project_points([[x, 0, z]], INTRINSIC, None)[0, 0]
            alpha = np.exp(-.5 * ((np.arange(1280) - column) / 1.5) ** 2)[None, :, None]
            rgb = np.rint(rgb * (1 - alpha) + np.array([255, 40, 30]) * alpha).astype(np.uint8)
        Image.fromarray(rgb).save(bundle / "color.png")
        Image.fromarray(rgb).save(root / f"{asset_id}.png")
        (bundle / "report.json").write_text(json.dumps({"projection_intrinsic": INTRINSIC}), encoding="utf-8")
        return {}

    def detect_dot_grid(self, bundle, grid):
        if self.grid_error:
            raise Rejected(self.grid_error, 422)
        matrix = np.eye(4)
        matrix[2, 3] = self.depth
        return {"passed": True, "camera_to_target": matrix.tolist(), "dots_px": self.dots, "reprojection_rms_px": .02}


class Service(LaserCommandsMixin):
    def __init__(self, data):
        self.data = data
        self.database = MemoryDatabase()
        self.camera = SyntheticCamera()
        self.lock = threading.RLock()
        self.active = None
        self.set_depth(.32)

    def set_depth(self, depth):
        self.camera.depth = depth
        self.controller_joint_state = {"positions": [depth, 0, 0, 0, 0, 0], "received_time_ns": time.time_ns(),
                                       "tcp": {"controller_pose_raw": {"xyz_mm": [0, 0, (depth - .12) * 1000]}}}

    def base_to_flange(self, positions):
        matrix = np.diag([1., -1., -1., 1.])
        matrix[2, 3] = positions[0] + .1
        return matrix.tolist()

    def workstation(self):
        return {"cell_profile_id": "cell", "cell_profile_revision": 1}

    def camera_profile(self):
        return None

    def _idle(self):
        if self.active:
            raise Rejected("TASK_ACTIVE")


class LaserServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.service = Service(Path(self.temp.name))

    def command(self, name, **payload):
        return self.service._laser_command(f"laser.{name}", payload, "tester")

    def test_observation_height_assets_hull_and_audit(self):
        result = self.command("observe", purpose="align")
        self.assertTrue(result["grid_found"])
        self.assertTrue(result["line_found"])
        self.assertAlmostEqual(result["tcp_height_above_grid_mm"], 100, delta=.1)
        self.assertLessEqual(len(result["line_points_px"]), 300)
        self.assertGreater(result["line_points_on_grid"], 50)
        self.assertLess(result["line_points_on_grid"], 720)
        self.assertTrue((self.service.data / "assets" / f'{result["asset_id"]}.png').exists())
        event = self.service.database.events[-1]
        self.assertEqual(event[0], "LaserObservation")
        self.assertNotIn("line_points_px", event[1])

    def test_plan_steps_distance_floor_and_rounding(self):
        self.command("observe", purpose="align")
        result = self.command("align.plan", approach_m=.28)
        self.assertEqual(result["steps_mm"], [50, 50, 50, 30])
        self.assertEqual(result["delta_mm"], 180)
        self.assertAlmostEqual(result["target_tcp_controller_mm"][2], 380)
        observation = self.service._laser_observations[-1]
        observation["tcp_height_above_grid_mm"] = 501
        with self.assertRaisesRegex(Rejected, "LASER_ALIGN_TOO_FAR"):
            self.command("align.plan")
        observation["tcp_height_above_grid_mm"] = 300
        with self.assertRaisesRegex(Rejected, "LASER_ALIGN_BELOW_FLOOR"):
            self.command("align.plan")
        observation["tcp_height_above_grid_mm"] = 223.456
        observation["tcp_controller_mm"][2] = 500
        result = self.command("align.plan")
        self.assertEqual(result["steps_mm"], [-50, -50, -23.46])
        self.assertAlmostEqual(sum(result["steps_mm"]), result["delta_mm"])

    def test_live_offset_direction_thumbnail_and_cleanup(self):
        self.command("observe", purpose="align")
        self.command("align.plan")
        result = self.service.laser_live_check()
        # The sign follows the fixed controller normal; the direction says where.
        self.assertAlmostEqual(result["offset_mm"], -5, delta=.2)
        np.testing.assert_allclose(result["offset_direction_controller"], [0, -1], atol=1e-5)
        self.assertAlmostEqual(result["height_above_grid_mm"], 100, delta=.1)
        np.testing.assert_allclose(result["axis_point_px"], [480, 270], atol=.01)
        self.assertEqual(result["scale"], .75)
        self.assertFalse(result["aligned"])
        self.assertTrue(result["image_jpeg_base64"])
        self.assertEqual(list((self.service.data / "live").iterdir()), [])
        # A live jog moves the axis in the stored base plane, not in an old image.
        self.service.controller_joint_state["tcp"]["controller_pose_raw"]["xyz_mm"][1] = -5
        result = self.service.laser_live_check()
        self.assertTrue(result["aligned"])
        self.assertAlmostEqual(result["offset_mm"], 0, delta=.2)
        self.assertTrue(result["at_approach_height"])
        self.assertAlmostEqual(result["approach_mm"], 100)
        # 10 mm higher the same line is beside the axis on purpose; never
        # "aligned" away from the approach height.
        self.service.controller_joint_state["tcp"]["controller_pose_raw"]["xyz_mm"][2] += 10
        result = self.service.laser_live_check()
        self.assertFalse(result["at_approach_height"])
        self.assertFalse(result["aligned"])

    def test_calibration_recovers_plane_figures_setting_and_audit(self):
        self.command("observe", purpose="align")
        self.command("align.plan")
        for depth in (.32, .33, .34, .35):
            self.service.set_depth(depth)
            self.command("observe", purpose="calibrate")
        result = self.command("calibration.solve")
        # Rendered stripes carry sub-pixel bias: 0.05 degrees and 0.1 mm, as in T-100.
        np.testing.assert_allclose(result["plane_camera"][:3], PLANE[:3], atol=.0009)
        self.assertAlmostEqual(result["plane_camera"][3], PLANE[3], delta=.0001)
        self.assertAlmostEqual(result["axis_offset_mm"], -5, delta=.1)
        self.assertAlmostEqual(result["tilt_deg"], math.degrees(math.asin(.6)), delta=.02)
        self.assertGreater(result["sensitivity_mm_per_px"], 0)
        self.assertTrue(result["verified"])
        self.assertEqual(result["calibration_profile_revision"], 2)
        self.assertEqual(self.service.database.setting("laser_calibration"), result)
        self.assertEqual(self.service.database.events[-1][0], "LaserCalibrationSolved")
        self.assertEqual(self.service.laser_state()["session"], {"align": 1, "calibrate": 4})

    def test_calibration_plan_drops_earlier_calibrate_pictures(self):
        self.command("observe", purpose="align")
        self.command("observe", purpose="calibrate")
        self.command("calibration.plan")
        self.assertEqual(self.service.laser_state()["session"], {"align": 1, "calibrate": 0})

    def test_pose_is_json_for_audit_events(self):
        # PhysicalLaserLook and PhysicalLaserLog store this pose as JSON.
        pose = self.service._laser_pose()
        json.dumps(pose, allow_nan=False)
        self.assertEqual(len(pose["camera_to_base"]), 4)

    def test_calibration_refuses_few_or_same_height_observations(self):
        self.command("observe", purpose="align")
        self.command("align.plan")
        for _ in range(3):
            with self.assertRaisesRegex(Rejected, "LASER_CALIBRATION_INSUFFICIENT"):
                self.command("calibration.solve")
            self.command("observe", purpose="calibrate")
        with self.assertRaisesRegex(Rejected, "LASER_CALIBRATION_INSUFFICIENT"):
            self.command("calibration.solve")

    def test_missing_grid_line_session_and_stale_telemetry(self):
        with self.assertRaisesRegex(Rejected, "LASER_GRID_REQUIRED"):
            self.command("align.plan")
        with self.assertRaisesRegex(Rejected, "LASER_ALIGN_TARGET_REQUIRED"):
            self.service.laser_live_check()
        self.service.camera.grid_error = "DOT_GRID_INCOMPLETE"
        result = self.command("observe", purpose="align")
        self.assertFalse(result["grid_found"])
        self.assertEqual(result["grid_error"], "DOT_GRID_INCOMPLETE")
        self.service.camera.grid_error = None
        self.service.camera.line = False
        result = self.command("observe", purpose="align")
        self.assertFalse(result["line_found"])
        self.command("align.plan")
        live = self.service.laser_live_check()
        self.assertFalse(live["line_found"])
        self.assertIsNone(live["offset_mm"])
        self.service.controller_joint_state["received_time_ns"] = 0
        with self.assertRaisesRegex(Rejected, "CONTROLLER_TELEMETRY_REQUIRED"):
            self.service.laser_live_check()
        self.assertEqual(list((self.service.data / "live").iterdir()), [])
        self.assertEqual(self.command("calibration.plan"), {"steps_mm": [0, 10, 10, 10, 10]})
        self.command("session.clear")
        self.assertFalse(self.service.laser_state()["align_target"])
        self.assertEqual(self.service.laser_state()["session"], {"align": 0, "calibrate": 0})

    def test_analysis_segments_and_missing_calibration(self):
        result = self.command("observe", purpose="align")
        observation = self.service._laser_observations[-1]
        bundle = self.service.data / "assets" / f'{result["asset_id"]}.rgbd'
        analysis = analyze_capture(bundle, {"plane_camera": PLANE.tolist()}, observation["pose"])
        self.assertAlmostEqual(max(s["median_base_z_m"] for s in analysis["segments"]), .1, delta=.0001)
        self.assertIn("axis_point_px", analysis)
        analysis = analyze_capture(bundle, None, observation["pose"])
        self.assertNotIn("segments", analysis)

    def test_busy_capture_and_active_run_are_refused(self):
        self.command("observe", purpose="align")
        self.command("align.plan")
        self.service.camera.busy = True
        with self.assertRaisesRegex(Rejected, "CAMERA_BUSY"):
            self.service.laser_live_check()
        self.service.active = {"id": "run"}
        for action in ("observe", "session.clear", "align.plan", "calibration.plan", "calibration.solve"):
            with self.assertRaisesRegex(Rejected, "TASK_ACTIVE"):
                self.command(action)

    def test_planner_state_includes_laser_state(self):
        # A real Planner with its default simulation configuration: no live link.
        planner = Planner(self.service.data / "planner")
        self.addCleanup(planner.close)
        self.assertEqual(planner.state()["laser"], {"calibration": None, "session": {"align": 0, "calibrate": 0}, "align_target": False, "check": {"mode": "off", "max_offset_mm": 3.0, "max_height_mm": 2.0, "output_port": None}})
