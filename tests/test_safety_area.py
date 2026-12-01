"""Host checks for the shared safety box and its negotiated link setting."""

from dataclasses import FrozenInstanceError
from itertools import product
import threading
import unittest

import numpy as np

from robot_planner.estun_socket import EstunProtocolError, EstunSocketServer
from robot_planner.link_codecs import format_reply, parse_frame
from robot_planner.link_v2 import SKILL_CODES, V2Session
from robot_planner.path_plan import PathPlanError, run_points
from robot_planner.robot_link import (
    SKILLS, RobotLinkError, _encode_world_position, encode_set_limits_parameters,
    encode_pick_correction_parameters, lower_pick_point, validate_skill_parameters,
)
from robot_planner.safety_area import (
    DEFAULT_SAFETY_AREA, SafetyArea, SafetyAreaError, active_safety_area,
    area_to_dict, set_active_safety_area, validate_safety_area, world_mm_inside, z_floor_m,
)
from tests.test_pick_parameters import MODEL_FRAME, pick_params
from tests.test_robot_link_v2 import Peer, status, wait_for


def session(features=8191):
    link = V2Session()
    link.receive(parse_frame(f"[1,2,7910,21,{features},0,0,0]".encode()))
    return link


class SafetyAreaTests(unittest.TestCase):
    def tearDown(self):
        set_active_safety_area(DEFAULT_SAFETY_AREA)

    def test_valid_limits_serialization_and_immutable_copy(self):
        value = {"x_mm": [-1500, 1500], "y_mm": [-1500, 1500], "z_mm": [0, 1500]}
        area = validate_safety_area(value)
        self.assertEqual(area, SafetyArea((-1500., 1500.), (-1500., 1500.), (0., 1500.)))
        self.assertEqual(area_to_dict(area), value)
        value["x_mm"][0] = 0
        self.assertEqual(area.x_mm[0], -1500)
        with self.assertRaises(FrozenInstanceError):
            area.z_mm = (0, 1)
        for bounds in ((0, 10), (200, 210), (200, 1500)):
            result = validate_safety_area({**area_to_dict(area), "z_mm": bounds})
            self.assertEqual(result.z_mm, bounds)

    def test_invalid_structures_numbers_and_axis_ranges(self):
        base = area_to_dict(DEFAULT_SAFETY_AREA)
        invalid = [None, [], {}, {**base, "extra": [0, 10]}]
        for key in base:
            invalid.append({k: v for k, v in base.items() if k != key})
            for pair in (None, {}, "01", [], [0], [0, 10, 20], [0, 9.999], [10, 0], [10, 10]):
                invalid.append({**base, key: pair})
            for number in (True, False, "0", None, float("nan"), float("inf"), -float("inf"), 10 ** 1000):
                for index in (0, 1):
                    pair = list(base[key])
                    pair[index] = number
                    invalid.append({**base, key: pair})
        for key in ("x_mm", "y_mm"):
            invalid += [{**base, key: [-1500.001, 1500]}, {**base, key: [-1500, 1500.001]}]
        invalid += [{**base, "z_mm": pair} for pair in ((-.001, 1000), (200.001, 1000), (0, 1500.001))]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(SafetyAreaError) as caught:
                validate_safety_area(value)
            self.assertEqual(caught.exception.code, "SAFETY_AREA_INVALID")

    def test_default_box_inclusive_edges_and_just_outside(self):
        area = DEFAULT_SAFETY_AREA
        self.assertEqual(area, SafetyArea((-1000., 1000.), (-330.81, 398.89), (15.2, 1000.)))
        self.assertEqual(z_floor_m(area), .0152)
        for point in product(area.x_mm, area.y_mm, area.z_mm):
            self.assertTrue(world_mm_inside(area, *point))
            x, y, z = point
            self.assertEqual(_encode_world_position([-y / 1000, x / 1000, z / 1000], MODEL_FRAME),
                             tuple(round(v * 100) for v in point))
        for axis, bounds in enumerate((area.x_mm, area.y_mm, area.z_mm)):
            for value in (bounds[0] - .000001, bounds[1] + .000001):
                point = [0, 0, 100]
                point[axis] = value
                self.assertFalse(world_mm_inside(area, *point))
                x, y, z = point
                with self.assertRaisesRegex(RobotLinkError, "ESTUN_PICK_TARGET_OUT_OF_RANGE"):
                    _encode_world_position([-y / 1000, x / 1000, z / 1000], MODEL_FRAME)
        with self.assertRaisesRegex(RobotLinkError, "ESTUN_PICK_TARGET_OUT_OF_RANGE"):
            _encode_world_position([0, 1.001, .1], MODEL_FRAME)

    def test_active_floor_changes_lowering_and_corrected_pick_validation(self):
        area = validate_safety_area({**area_to_dict(DEFAULT_SAFETY_AREA), "z_mm": [10.5, 1000]})
        set_active_safety_area(area)
        self.assertEqual(active_safety_area(), area)
        params = lower_pick_point(pick_params([0, 0, .0178]), .008)
        self.assertEqual(params["position_base_m"][2], .0105)
        self.assertAlmostEqual(params["approach_m"], .1073)
        self.assertEqual(encode_pick_correction_parameters({"position_base_m": [0, 0, .0105]}, MODEL_FRAME)[2], 1050)
        self.assertAlmostEqual(lower_pick_point(pick_params([0, 0, .0104]), .008)["position_base_m"][2], .0024)
        with self.assertRaisesRegex(RobotLinkError, "ESTUN_PICK_TARGET_OUT_OF_RANGE"):
            validate_skill_parameters("pick", {"position_base_m": [0, 0, .01049]})
        set_active_safety_area(DEFAULT_SAFETY_AREA)
        self.assertEqual(lower_pick_point(pick_params([0, 0, .0178]), .008)["position_base_m"][2], .0152)

    def test_set_limits_encoding_refusals_code_and_feature_gate(self):
        params = area_to_dict(DEFAULT_SAFETY_AREA)
        expected = (-100000, 100000, -33081, 39889, 1520, 100000, 0, 0)
        self.assertIn("set_limits", SKILLS)
        self.assertEqual(SKILL_CODES["set_limits"], 19)
        self.assertEqual(encode_set_limits_parameters(params), expected)
        rounded = {**params, "x_mm": [-1000.123, 1000.456]}
        self.assertEqual(encode_set_limits_parameters(rounded)[:2], (-100012, 100046))
        for invalid in (None, [], {}, {**params, "x_mm": [0, 9.99]}, {**params, "z_mm": [True, 1000]}):
            link = session()
            with self.assertRaisesRegex(RobotLinkError, "ESTUN_SKILL_PARAMS_INVALID"):
                link.enqueue("bad", "set_limits", invalid)
            self.assertEqual(link.sequence, 0)
            self.assertIsNone(link.command)
        for features in (0, 4095):
            link = session(features)
            with self.assertRaisesRegex(RobotLinkError, "ESTUN_SKILL_PARAMS_UNSUPPORTED"):
                link.enqueue("old", "set_limits", params)
            self.assertEqual(link.sequence, 0)
        link = session(4096)
        command = link.enqueue("limits", "set_limits", params)
        reply = link.receive(parse_frame(status()))
        self.assertEqual(reply, format_reply(3, 1, 1, 19, expected))
        self.assertLessEqual(len(format_reply(3, 999999999, 999999999, 19,
            encode_set_limits_parameters({"x_mm": [-1500, 1500], "y_mm": [-1500, 1500], "z_mm": [200, 1500]}))), 80)
        link.written(reply)
        self.assertFalse(link.running)
        link.receive(parse_frame(status(2, 1, 1)))
        self.assertEqual(command.result["command_id"], "limits")
        self.assertEqual(command.result["state"], "completed")

    def test_setting_unknown_keeps_identity_without_retry_or_motion_lock(self):
        link = session()
        command = link.enqueue("limits", "set_limits", area_to_dict(DEFAULT_SAFETY_AREA))
        link.written(link.receive(parse_frame(status())))
        link.disconnected()
        link.receive(parse_frame(b"[1,2,7910,21,8191,0,0,0]"))
        self.assertTrue(link.receive(parse_frame(status())).startswith(b"[2,"))
        link.expire(command)
        self.assertEqual(command.result["state"], "unknown")
        self.assertFalse(link.motion_outcome_unknown)
        link.enqueue("motion", "safe_home", {})
        link.expire(link.command)
        link.receive(parse_frame(status(2, command.sequence, 2, detail=4)))
        self.assertEqual(link.completed["limits"]["state"], "failed")
        self.assertEqual(link.completed["limits"]["detail"], "4")

    def test_setting_does_not_clear_unknown_motion(self):
        link = session()
        motion = link.enqueue("motion", "safe_home", {})
        link.written(link.receive(parse_frame(status())))
        link.expire(motion)
        command = link.enqueue("limits", "set_limits", area_to_dict(DEFAULT_SAFETY_AREA))
        link.expire(command)
        self.assertTrue(link.motion_outcome_unknown)
        with self.assertRaisesRegex(RobotLinkError, "ESTUN_COMMAND_OUTCOME_UNKNOWN"):
            link.enqueue("blocked", "safe_home", {})

    def test_path_points_use_active_world_box_and_keep_two_error_codes(self):
        path = dict(z_mode="per_point", height_above_surface_m=0, approach_m=.05, speed_mm_s=20,
                    points=[dict(surface_base_m=[0, 0, .0105]), dict(surface_base_m=[.01, 0, .0105])])
        with self.assertRaisesRegex(PathPlanError, "PATH_BELOW_FLOOR"):
            run_points(path)
        set_active_safety_area(validate_safety_area({"x_mm": [-20, 20], "y_mm": [-20, 20], "z_mm": [10.5, 30]}))
        self.assertEqual(run_points(path)[0]["controller_mm"], [0, 0, 10.5])
        for xyz, code in (([0, .02001, .02], "PATH_OUT_OF_RANGE"), ([.02001, 0, .02], "PATH_OUT_OF_RANGE"),
                          ([0, 0, .03001], "PATH_OUT_OF_RANGE"), ([0, 0, .01049], "PATH_BELOW_FLOOR")):
            path["points"][0]["surface_base_m"] = xyz
            with self.assertRaisesRegex(PathPlanError, code):
                run_points(path)

    def test_laser_align_plan_reads_active_floor(self):
        try:
            from robot_planner.laser_service import LaserCommandsMixin
        except ImportError as error:
            if "DLL load failed" not in str(error):
                raise
            self.skipTest(f"Laser dependency unavailable: {error}")
        service = LaserCommandsMixin()
        service._laser_observations = [dict(purpose="align", grid_found=True, tcp_height_above_grid_mm=100,
            tcp_controller_mm=[0, 0, 90.5], pose={"camera_to_base": np.eye(4)}, plane=np.array([0, 0, 1, 0]))]
        with self.assertRaisesRegex(Exception, "LASER_ALIGN_BELOW_FLOOR"):
            service._laser_align_plan({"approach_m": .02})
        set_active_safety_area(validate_safety_area({**area_to_dict(DEFAULT_SAFETY_AREA), "z_mm": [10.5, 1000]}))
        self.assertEqual(service._laser_align_plan({"approach_m": .02})["target_tcp_controller_mm"][2], 10.5)


class SafetyAreaSocketTests(unittest.TestCase):
    def setUp(self):
        self.server = EstunSocketServer(lambda _record: None, motion_authorizer=lambda: False)
        self.peers = []

    def tearDown(self):
        for peer in self.peers:
            peer.close()
        self.server.close()

    def peer(self, features):
        peer = Peer(self.server)
        self.peers.append(peer)
        peer.send(f"[1,2,7910,21,{features},0,0,0]".encode())
        self.assertEqual(peer.reply()[0], 1)
        return peer

    def test_hello_feature_name_and_legacy_omission(self):
        peer = self.peer(8191)
        self.assertIn("safety_area_v1", self.server.status()["channels"]["command"]["features"])
        peer.close()
        self.peers.remove(peer)
        wait_for(lambda: "command" not in self.server.channels)
        self.peer(4095)
        self.assertNotIn("safety_area_v1", self.server.status()["channels"]["command"]["features"])

    def test_setting_requires_v2(self):
        with self.assertRaisesRegex(EstunProtocolError, "ESTUN_SKILL_PARAMS_UNSUPPORTED"):
            self.server.dispatch("set_limits", area_to_dict(DEFAULT_SAFETY_AREA))

    def test_setting_dispatch_without_motion_authority_preserves_v1_unknown(self):
        peer = self.peer(8191)
        self.server.uncertain.add("old-v1-motion")
        outcome = {}

        def dispatch():
            try:
                outcome["result"] = self.server.dispatch("set_limits", area_to_dict(DEFAULT_SAFETY_AREA), command_id="limits", timeout=2)
            except Exception as error:
                outcome["error"] = error

        thread = threading.Thread(target=dispatch)
        thread.start()
        wait_for(lambda: bool(outcome) or (self.server.v2.command is not None and self.server.v2.command.deliverable))
        self.assertNotIn("error", outcome)
        peer.send(status())
        reply = peer.reply()
        self.assertEqual(reply[3], 19)
        self.assertFalse(self.server.v2.running)
        peer.send(status(2, reply[2], 1))
        self.assertEqual(peer.reply()[0], 2)
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(outcome["result"]["state"], "completed")
        self.assertEqual(outcome["result"]["command_id"], "limits")
        self.assertIn("old-v1-motion", self.server.uncertain)


if __name__ == "__main__":
    unittest.main()
