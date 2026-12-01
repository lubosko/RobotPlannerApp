"""Exact bounded skill sequences for laser looks and optional logging."""

import unittest

from robot_planner.core import Planner, Rejected
from robot_planner.laser_service import validate_run_options
from robot_planner.physical import PhysicalMoveAll, PhysicalRunError
from robot_planner.robot_link import encode_pick_parameters, RobotLinkError
from tests.test_physical_recognition import RecordingSockets

FRAME = {"model_id": "estun.er7-910-mi", "version": "0.1.3"}


class EncodingSockets(RecordingSockets):
    def __init__(self):
        super().__init__()
        self.frames = []

    def dispatch(self, skill, params=None, **kwargs):
        self.frames.append((skill, encode_pick_parameters(params, FRAME) if skill == "approach_pick" else params or {}))
        return super().dispatch(skill, params, **kwargs)


class PhysicalLaserTests(unittest.TestCase):
    def setUp(self):
        self.link = EncodingSockets()
        self.captures = []
        self.events = []
        self.candidate = {"candidate_id": "part", "confidence": .99, "dimensions_m": [.04, .04, .02],
                          "position_base_m": [.1, .2, .12]}
        self.object = {"id": "part", "confidence_min": .8}
        self.manipulation = {"orientation_xyzw": [0, 0, 0, 1], "approach_m": .1, "grasp_m": [0, 0, 0]}
        self.classification = {"matches": [self.candidate], "uncertain_count": 0, "unmatched_count": 0}
        self.pose = {"positions": [0] * 6, "tcp": {"controller_pose_raw": {"xyz_mm": [203, -95, 220]}},
                     "camera_to_base": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}
        self.runner = PhysicalMoveAll(self.link, self.capture, lambda *_: {"candidates": [self.candidate], "empty_confirmed": False},
                                      lambda k, p: self.events.append((k, p)), {},
                                      classify=lambda *_: self.classification,
                                      telemetry_snapshot=lambda: self.pose, laser_analysis=lambda *_: {"line_found": True},
                                      pick_model_frame=FRAME)

    def capture(self, location):
        self.captures.append(location)
        return {"asset_id": location, "capture": {"aligned": True}}

    def run_job(self, **options):
        return self.runner.run("run", self.object, self.manipulation, {"inspect_a": {}},
                               target_count=1, verify_transfer=False, **options)

    def test_look_exact_sequence_offset_both_axes_and_audit(self):
        result = self.run_job(laser_look={"offset_mm": [3, 5]}, speeds={"joint_percent": 10})
        self.assertEqual(self.link.skills, ["set_speeds", "inspect_a", "approach_pick", "inspect_a", "safe_home"])
        frame = next(f for skill, f in self.link.frames if skill == "approach_pick")
        self.assertEqual(frame[:3], (20300, -9500, 11700))
        self.assertEqual(self.captures, ["inspect_a", "laser_look"])
        self.assertEqual(result["completion_reason"], "LASER_LOOK_DONE")
        self.assertEqual(result["transferred"], 0)
        payload = next(p for k, p in self.events if k == "PhysicalLaserLook")
        self.assertEqual(payload["offset_mm"], [3, 5])
        self.assertEqual(payload["look_asset_id"], "laser_look")
        self.assertEqual(payload["source_asset_id"], "inspect_a")
        self.assertEqual(payload["telemetry"], self.pose)
        self.assertAlmostEqual(payload["position_base_m"][2], .117)
        self.assertAlmostEqual(payload["top_z_m"], .12)
        self.assertFalse(self.runner.holding)

    def test_negative_offset_sign(self):
        self.run_job(laser_look={"offset_mm": [-3, -5]})
        frame = next(f for skill, f in self.link.frames if skill == "approach_pick")
        self.assertEqual(frame[:3], (19700, -10500, 11700))

    def test_capture_and_analysis_failures_return_before_error(self):
        for source in ("capture", "analysis"):
            with self.subTest(source=source):
                self.link.skills.clear()
                if source == "capture":
                    def fail(location):
                        if location == "laser_look":
                            raise PhysicalRunError("CAMERA_FAILED")
                        return self.capture(location)
                    self.runner.capture = fail
                else:
                    self.runner.capture = self.capture
                    self.runner.laser_analysis = lambda *_: (_ for _ in ()).throw(PhysicalRunError("ANALYSIS_FAILED"))
                with self.assertRaisesRegex(PhysicalRunError, "CAMERA_FAILED|ANALYSIS_FAILED"):
                    self.run_job(laser_look={"offset_mm": [0, 0]})
                self.assertEqual(self.link.skills, ["inspect_a", "approach_pick", "inspect_a", "safe_home"])

    def test_invalid_payloads_refused_before_motion_and_server_readiness(self):
        invalid = [None, {}, {"offset_mm": [11, 0]}, {"offset_mm": [True, 0]},
                   {"offset_mm": [float("nan"), 0]}, {"offset_mm": [0]}, {"offset_mm": [0, 0], "other": 1}]
        for look in invalid:
            with self.subTest(look=look):
                with self.assertRaisesRegex(Rejected, "LASER_LOOK_INVALID"):
                    # This must refuse before consulting the live link or profiles.
                    Planner._start_physical_job(object(), {"laser_look": look, "count": 1})
        for payload, verify in [({"count": 2}, False), ({"count": 1, "mode": "production"}, False), ({"count": 1}, True)]:
            with self.assertRaisesRegex(Rejected, "LASER_LOOK_INVALID"):
                validate_run_options({**payload, "laser_look": {"offset_mm": [0, 0]}}, verify)
        with self.assertRaisesRegex(PhysicalRunError, "LASER_LOOK_INVALID"):
            self.runner.run("run", {}, {}, {}, target_count=1, laser_look={"offset_mm": [0, 0]})
        self.assertEqual(self.link.skills, [])

    def test_shifted_point_bounds_checked_before_approach(self):
        self.candidate["position_base_m"][0] = .330
        with self.assertRaisesRegex(PhysicalRunError, "ESTUN_PICK_TARGET_OUT_OF_RANGE"):
            self.run_job(laser_look={"offset_mm": [0, -10]})
        self.assertEqual(self.link.skills, ["inspect_a"])

    def test_unknown_approach_never_recovers_or_retries(self):
        original = self.link.dispatch
        def dispatch(skill, *args, **kwargs):
            if skill == "approach_pick":
                raise RobotLinkError("ESTUN_COMMAND_OUTCOME_UNKNOWN")
            return original(skill, *args, **kwargs)
        self.link.dispatch = dispatch
        with self.assertRaisesRegex(PhysicalRunError, "ESTUN_COMMAND_OUTCOME_UNKNOWN"):
            self.run_job(laser_look={"offset_mm": [0, 0]})
        self.assertEqual(self.link.skills, ["inspect_a"])

    def test_log_adds_only_captures_and_leaves_normal_frames_identical(self):
        self.run_job()
        normal_frames = list(self.link.frames)
        self.assertEqual(self.captures, ["inspect_a"])
        self.link.frames.clear()
        self.captures.clear()
        self.run_job(laser_log=True)
        self.assertEqual(self.link.frames, normal_frames)
        self.assertEqual(self.captures, ["inspect_a", "laser_log_approach", "laser_log_retreat"])
        logs = [p for k, p in self.events if k == "PhysicalLaserLog"]
        self.assertEqual([p["stage"] for p in logs], ["approach", "retreat"])
        self.assertTrue(all("analysis" in p and "telemetry" in p for p in logs))

    def test_log_analysis_failure_does_not_stop_normal_run(self):
        self.runner.laser_analysis = lambda *_: (_ for _ in ()).throw(ValueError("bad image"))
        result = self.run_job(laser_log=True)
        self.assertEqual(result["transferred"], 1)
        self.assertIn("drop", self.link.skills)
        logs = [p for k, p in self.events if k == "PhysicalLaserLog"]
        self.assertTrue(all(p["error"] == "ValueError" and "asset_id" in p for p in logs))
