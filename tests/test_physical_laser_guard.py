"""The laser check after approach_pick (docs/LASER_PICK_GUARD.md)."""

import unittest

from robot_planner.physical import PhysicalMoveAll, PhysicalRunError
from tests.test_physical_laser import FRAME, EncodingSockets

CHECK = {"mode": "guard", "max_offset_mm": 3.0, "max_height_mm": 2.0, "output_port": None, "features": []}


class LaserGuardTests(unittest.TestCase):
    def setUp(self):
        self.link = EncodingSockets()
        self.captures = []
        self.events = []
        self.looks = []
        self.candidate = {"candidate_id": "part", "confidence": .99, "dimensions_m": [.04, .04, .02],
                          "position_base_m": [.1, .2, .12]}
        self.object = {"id": "part", "confidence_min": .8}
        self.manipulation = {"orientation_xyzw": [0, 0, 0, 1], "approach_m": .1, "grasp_m": [0, 0, 0]}
        self.classification = {"matches": [self.candidate], "uncertain_count": 0, "unmatched_count": 0}
        self.pose = {"positions": [0] * 6, "tcp": {"controller_pose_raw": {"xyz_mm": [200, -100, 217]}},
                     "camera_to_base": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}
        self.results = []
        self.runner = PhysicalMoveAll(
            self.link, self.capture, lambda *_: {"candidates": [self.candidate], "empty_confirmed": False},
            lambda k, p: self.events.append((k, p)), {},
            classify=lambda *_: self.classification,
            telemetry_snapshot=lambda: self.pose, laser_analysis=lambda *_: {"line_found": True},
            pick_model_frame=FRAME, close_look=self.close_look)

    def capture(self, location):
        self.captures.append(location)
        return {"asset_id": location, "capture": {"aligned": True}}

    def close_look(self, asset, pose, candidate):
        self.looks.append(asset["asset_id"])
        return self.results.pop(0) if self.results else {"part_found": True, "offset_mm": [0.5, -0.4], "height_diff_mm": 0.3}

    def run_job(self, check):
        return self.runner.run("run", self.object, self.manipulation, {"inspect_a": {}}, target_count=1,
                               verify_transfer=False, laser_check=check)

    def frames(self, skill):
        return [f for s, f in self.link.frames if s == skill]

    def test_accepted_check_picks_without_correction_on_an_older_program(self):
        self.run_job(CHECK)
        self.assertEqual(self.link.skills[:4], ["inspect_a", "approach_pick", "pick", "retreat"])
        self.assertEqual(self.frames("pick"), [{}])
        self.assertEqual(self.captures, ["inspect_a", "laser_check"])
        payload = next(p for k, p in self.events if k == "PhysicalLaserCheck")
        self.assertEqual(payload["verdict"], "ok")
        self.assertIsNone(payload["corrected_position_base_m"])

    def test_corrected_pick_moves_the_cup_onto_the_part(self):
        self.results = [{"part_found": True, "offset_mm": [1.0, -2.0], "height_diff_mm": 0.0}]
        self.run_job({**CHECK, "features": ["pick_correction_v1"]})
        (params,) = self.frames("pick")
        # Controller +1 mm X, -2 mm Y = model x + 2 mm, y + 1 mm from the planned point.
        planned = next(p for k, p in self.events if k == "PhysicalPickPlanned")["position_base_m"]
        self.assertAlmostEqual(params["position_base_m"][0], planned[0] + .002)
        self.assertAlmostEqual(params["position_base_m"][1], planned[1] + .001)
        self.assertAlmostEqual(params["position_base_m"][2], planned[2])

    def test_refusal_looks_again_and_second_refusal_stops(self):
        self.results = [{"part_found": True, "offset_mm": [4.0, 0.0], "height_diff_mm": 0.0},
                        {"part_found": True, "offset_mm": [0.0, 3.5], "height_diff_mm": 0.0}]
        with self.assertRaisesRegex(PhysicalRunError, "PHYSICAL_LASER_CHECK_FAILED"):
            self.run_job(CHECK)
        self.assertNotIn("pick", self.link.skills)
        self.assertEqual(self.link.skills, ["inspect_a", "approach_pick", "inspect_a", "approach_pick"])
        verdicts = [p["reasons"] for k, p in self.events if k == "PhysicalLaserCheck"]
        self.assertEqual(verdicts, [["LASER_OFFSET_TOO_LARGE"], ["LASER_OFFSET_TOO_LARGE"]])

    def test_one_refusal_then_a_good_look_picks(self):
        self.results = [{"part_found": False, "offset_mm": None, "height_diff_mm": None},
                        {"part_found": True, "offset_mm": [0.2, 0.2], "height_diff_mm": 0.1}]
        self.run_job(CHECK)
        self.assertEqual(self.link.skills[:6], ["inspect_a", "approach_pick", "inspect_a", "approach_pick", "pick", "retreat"])
        # The refused part was not picked, so it is not "a pick that did not work".
        self.assertNotIn("PhysicalPickNotEffective", [k for k, _ in self.events])

    def test_height_mismatch_refuses(self):
        self.results = [{"part_found": True, "offset_mm": [0, 0], "height_diff_mm": 2.5}] * 2
        with self.assertRaisesRegex(PhysicalRunError, "PHYSICAL_LASER_CHECK_FAILED"):
            self.run_job(CHECK)
        self.assertEqual([p["reasons"] for k, p in self.events if k == "PhysicalLaserCheck"][0], ["LASER_HEIGHT_MISMATCH"])

    def test_measure_only_logs_and_never_corrects(self):
        self.results = [{"part_found": True, "offset_mm": [6.0, 0], "height_diff_mm": 5.0}]
        self.run_job({**CHECK, "mode": "measure", "features": ["pick_correction_v1"]})
        self.assertEqual(self.frames("pick"), [{}])
        payload = next(p for k, p in self.events if k == "PhysicalLaserCheck")
        self.assertEqual(payload["verdict"], "logged")

    def test_failed_capture_refuses_in_guard(self):
        def fail(location):
            if location == "laser_check":
                raise PhysicalRunError("CAMERA_FAILED")
            return self.capture(location)
        self.runner.capture = fail
        with self.assertRaisesRegex(PhysicalRunError, "PHYSICAL_LASER_CHECK_FAILED"):
            self.run_job(CHECK)
        self.assertEqual(next(p for k, p in self.events if k == "PhysicalLaserCheck")["reasons"], ["CAMERA_FAILED"])

    def test_relay_switches_only_with_io_set(self):
        self.run_job({**CHECK, "output_port": 11})
        self.assertNotIn("io_set", self.link.skills)
        self.link.skills.clear()
        self.link.frames.clear()
        self.captures.clear()
        self.run_job({**CHECK, "output_port": 11, "features": ["io_set_v1"]})
        self.assertEqual(self.link.skills[:6], ["io_set", "inspect_a", "approach_pick", "io_set", "io_set", "pick"])
        self.assertEqual([f for f in self.frames("io_set")][:3],
                         [{"port": 11, "value": 0}, {"port": 11, "value": 1}, {"port": 11, "value": 0}])

    def test_off_mode_keeps_todays_frames(self):
        self.run_job({**CHECK, "mode": "off"})
        self.assertEqual(self.link.skills[:4], ["inspect_a", "approach_pick", "pick", "retreat"])
        self.assertEqual(self.captures, ["inspect_a"])
        self.assertEqual(self.looks, [])


if __name__ == "__main__":
    unittest.main()
