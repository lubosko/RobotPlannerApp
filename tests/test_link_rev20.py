"""Rev20 bounded codecs, feature gates and non-motion result handling."""

import threading
import unittest
from unittest.mock import patch

from robot_planner.estun_socket import EstunSocketServer, EstunProtocolError
from robot_planner.link_codecs import parse_frame, format_reply
from robot_planner.link_v2 import SKILL_CODES, V2Session
from robot_planner.robot_link import (
    SKILLS, RobotLinkError, validate_skill_parameters, encode_pick_parameters,
    encode_pick_correction_parameters, encode_io_set_parameters, encode_vision_result_parameters,
)
from tests.test_robot_link_v2 import Peer, status, wait_for


FRAME = {"model_id": "estun.er7-910-mi", "version": "0.1.3"}
VISION = {"sequence": 1, "program": 3, "ok": 1, "reason": 0,
          "x_mm": 12.345, "y_mm": -12.345, "angle_deg": -45.125, "count": 2}
NEW_SKILLS = {"pick": {"position_base_m": [0.1, 0.2, 0.03]},
              "io_set": {"port": 9, "value": 1}, "vision_result": VISION}


def session(features=4095):
    result = V2Session()
    result.receive(parse_frame(f"[1,2,7910,20,{features},0,0,0]".encode()))
    return result


class Rev20CodecTests(unittest.TestCase):
    def test_codes_pick_conversion_rounding_and_legacy(self):
        self.assertEqual(SKILL_CODES["io_set"], 17)
        self.assertEqual(SKILL_CODES["vision_result"], 18)
        self.assertTrue({"io_set", "vision_result"} <= SKILLS)
        position = [0.100005, -0.200005, 0.015205]
        params = {"position_base_m": position}
        approach = {**params, "orientation_xyzw": [0, 0, 0, 1], "approach_m": 0.05,
                    "grasp_offset_m": [0, 0, 0], "candidate_id": "part"}
        encoded = encode_pick_correction_parameters(params, FRAME)
        self.assertEqual(encoded, (-20001, -10001, 1521, 0, 0, 0, 0, 0))
        self.assertEqual(encoded[:3], encode_pick_parameters(approach, FRAME)[:3])
        self.assertEqual(encode_pick_correction_parameters({}, None), (0,) * 8)
        self.assertEqual(session(511).enqueue("legacy", "pick", {}).parameters, (0,) * 8)
        for frame in (None, {}, {**FRAME, "version": "0.1.2"}):
            with self.assertRaisesRegex(RobotLinkError, "ESTUN_PICK_FRAME_UNVERIFIED"):
                encode_pick_correction_parameters(params, frame)

    def test_pick_invalid_keys_types_finiteness_and_floor(self):
        for params in ([], None, {"other": 1}, {"position_base_m": [0, 0, 0.1], "extra": 0},
                       {"position_base_m": [0, 0]}, {"position_base_m": (0, 0, 0.1)},
                       *({"position_base_m": [value, 0, 0.1]} for value in (True, "1", float("nan"), float("inf"), -5.01))):
            with self.subTest(params=params), self.assertRaisesRegex(RobotLinkError, "ESTUN_SKILL_PARAMS_INVALID"):
                encode_pick_correction_parameters(params, FRAME)
        for position in ([0, 0, 0.01519], [0.33082, 0, 0.1], [-0.39890, 0, 0.1]):
            with self.subTest(position=position), self.assertRaisesRegex(RobotLinkError, "ESTUN_PICK_TARGET_OUT_OF_RANGE"):
                encode_pick_correction_parameters({"position_base_m": position}, FRAME)

    def test_io_encoding_and_all_port_boundaries(self):
        for port in range(9, 65):
            if port == 10:
                continue
            for value in (0, 1):
                self.assertEqual(encode_io_set_parameters({"port": port, "value": value}), (port, value, 0, 0, 0, 0, 0, 0))
        for params in ({}, {"port": 9}, {"port": 9, "value": 1, "extra": 0},
                       *({"port": port, "value": 1} for port in (8, 10, 65, 9.0, True, "9")),
                       *({"port": 9, "value": value} for value in (-1, 2, 1.0, True, None))):
            with self.subTest(params=params), self.assertRaisesRegex(RobotLinkError, "ESTUN_SKILL_PARAMS_INVALID"):
                encode_io_set_parameters(params)

    def test_vision_encoding_ranges_rounding_and_wire_bound(self):
        self.assertEqual(encode_vision_result_parameters(VISION),
                         (1, 3, 1, 0, round(12.345 * 100), round(-12.345 * 100), round(-45.125 * 100), 2))
        maximum = {"sequence": 2147483647, "program": 9999, "ok": 1, "reason": 9999,
                   "x_mm": -20000, "y_mm": -20000, "angle_deg": -180, "count": 999}
        encoded = encode_vision_result_parameters(maximum)
        self.assertEqual(encoded, (2147483647, 9999, 1, 9999, -2000000, -2000000, -18000, 999))
        self.assertLessEqual(len(format_reply(3, 999999999, 999999999, 18, encoded)), 80)
        for key, low, high in (("sequence", 1, 2147483647), ("program", 0, 9999), ("ok", 0, 1),
                               ("reason", 0, 9999), ("count", 0, 999), ("x_mm", -20000, 20000),
                               ("y_mm", -20000, 20000), ("angle_deg", -180, 180)):
            for value in (low, high):
                validate_skill_parameters("vision_result", {**VISION, key: value})
            for value in (low - 1, high + 1, 10 ** 1000, True, "1", None, float("nan"), float("inf")):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(RobotLinkError, "ESTUN_SKILL_PARAMS_INVALID"):
                    encode_vision_result_parameters({**VISION, key: value})
            if key not in ("x_mm", "y_mm", "angle_deg"):
                with self.assertRaisesRegex(RobotLinkError, "ESTUN_SKILL_PARAMS_INVALID"):
                    encode_vision_result_parameters({**VISION, key: float(low)})
            with self.assertRaisesRegex(RobotLinkError, "ESTUN_SKILL_PARAMS_INVALID"):
                encode_vision_result_parameters({k: v for k, v in VISION.items() if k != key})
        with self.assertRaisesRegex(RobotLinkError, "ESTUN_SKILL_PARAMS_INVALID"):
            encode_vision_result_parameters({**VISION, "extra": 0})

    def test_independent_features_gate_before_reserving_sequence(self):
        for skill, bit in (("pick", 512), ("io_set", 1024), ("vision_result", 2048)):
            for features in (511, 4095 ^ bit):
                link = session(features)
                with self.subTest(skill=skill, features=features), self.assertRaisesRegex(RobotLinkError, "ESTUN_SKILL_PARAMS_UNSUPPORTED"):
                    link.enqueue("blocked", skill, NEW_SKILLS[skill], FRAME)
                self.assertEqual(link.sequence, 0)
                self.assertIsNone(link.command)
            link = session(bit)
            command = link.enqueue("accepted", skill, NEW_SKILLS[skill], FRAME)
            self.assertEqual(command.skill, skill)

    def test_non_motion_unknown_keeps_identity_without_retry_or_motion_lock(self):
        for skill in ("io_set", "vision_result"):
            with self.subTest(skill=skill):
                link = session()
                command = link.enqueue("original", skill, NEW_SKILLS[skill])
                reply = link.receive(parse_frame(status()))
                link.written(reply)
                self.assertFalse(link.running)
                link.disconnected()
                link.receive(parse_frame(b"[1,2,7910,20,4095,0,0,0]"))
                self.assertEqual(link.receive(parse_frame(status()))[:3], b"[2,")
                link.expire(command)
                self.assertEqual(link.completed["original"]["state"], "unknown")
                self.assertFalse(link.motion_outcome_unknown)
                self.assertEqual(command.result["command_id"], "original")
                link.enqueue("motion", "safe_home", {})
                link.expire(link.command)
                link.receive(parse_frame(status(2, command.sequence, 1)))
                self.assertEqual(link.completed["original"]["state"], "completed")

    def test_non_motion_allowed_after_unknown_motion_but_does_not_resolve_it(self):
        for skill in ("io_set", "vision_result"):
            link = session()
            motion = link.enqueue("motion", "safe_home", {})
            link.written(link.receive(parse_frame(status())))
            link.expire(motion)
            self.assertTrue(link.motion_outcome_unknown)
            command = link.enqueue("non-motion", skill, NEW_SKILLS[skill])
            link.expire(command)
            self.assertTrue(link.motion_outcome_unknown)
            with self.assertRaisesRegex(RobotLinkError, "ESTUN_COMMAND_OUTCOME_UNKNOWN"):
                link.enqueue("blocked", "safe_home", {})


class Rev20SocketTests(unittest.TestCase):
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
        peer.send(f"[1,2,7910,20,{features},0,0,0]".encode())
        self.assertEqual(peer.reply()[0], 1)
        return peer

    def test_hello_features_and_old_program_omits_new_names(self):
        names = {"pick_correction_v1", "io_set_v1", "vision_vars_v1"}
        peer = self.peer(4095)
        self.assertTrue(names <= set(self.server.status()["channels"]["command"]["features"]))
        peer.close()
        wait_for(lambda: "command" not in self.server.channels)
        self.peer(511)
        self.assertFalse(names & set(self.server.status()["channels"]["command"]["features"]))

    def test_new_skills_are_v2_only_and_corrected_pick_cannot_use_v1(self):
        for skill in NEW_SKILLS:
            with self.subTest(skill=skill), patch.object(self.server, "motion_authorizer", return_value=True):
                with self.assertRaisesRegex(EstunProtocolError, "ESTUN_SKILL_PARAMS_UNSUPPORTED"):
                    self.server.dispatch(skill, NEW_SKILLS[skill])

    def test_non_motion_dispatch_without_motion_authorization_and_v1_unknown(self):
        peer = self.peer(4095)
        self.server.uncertain.add("old-v1-motion")
        for poll, skill in enumerate(("io_set", "vision_result"), 1):
            outcome = {}

            def dispatch():
                try:
                    outcome["result"] = self.server.dispatch(skill, NEW_SKILLS[skill], command_id=skill, timeout=2)
                except Exception as error:
                    outcome["error"] = error

            thread = threading.Thread(target=dispatch)
            thread.start()
            wait_for(lambda: bool(outcome) or (self.server.v2.command is not None and self.server.v2.command.deliverable))
            self.assertNotIn("error", outcome)
            peer.send(status(poll * 2 - 1))
            reply = peer.reply()
            self.assertEqual(reply[3], SKILL_CODES[skill])
            self.assertFalse(self.server.v2.running)
            peer.send(status(poll * 2, reply[2], 1))
            self.assertEqual(peer.reply()[0], 2)
            thread.join(2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(outcome["result"]["command_id"], skill)
            self.assertEqual(outcome["result"]["state"], "completed")


if __name__ == "__main__":
    unittest.main()
