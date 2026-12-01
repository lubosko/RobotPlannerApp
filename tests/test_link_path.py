"""Host and localhost checks for negotiated dry-path commands."""

import threading
import unittest

from robot_planner.estun_socket import EstunSocketServer, EstunProtocolError
from robot_planner.link_codecs import format_reply, parse_frame
from robot_planner.link_v2 import SKILL_CODES, V2Session
from robot_planner.robot_link import (
    RobotLinkError, SKILLS, encode_path_point_parameters, encode_path_run_parameters,
)
from tests.test_pick_parameters import MODEL_FRAME
from tests.test_robot_link_v2 import Peer, status, wait_for


POINT = {"index": 1, "position_base_m": [0.2388703, 0.3906311, 0.4187373],
         "speed_mm_s": 20, "process": False}
RUN = {"first": 1, "last": 10, "approach": True, "retreat": False, "approach_m": 0.05}
HELLO = b"[1,2,7910,18,255,0,0,0]"


def session(features=255):
    value = V2Session()
    value.receive(parse_frame(f"[1,2,7910,18,{features},0,0,0]".encode()))
    return value


class PathTests(unittest.TestCase):
    def test_encoding_and_terminal_identity(self):
        for skill, code, params, encoded in (
            ("path_point", 14, POINT, (1, 39063, -23887, 41874, 20, 0, 0, 0)),
            ("path_run", 15, RUN, (1, 10, 1, 5000, 0, 0, 0, 0)),
        ):
            self.assertIn(skill, SKILLS)
            self.assertEqual(SKILL_CODES[skill], code)
            for result, state in ((1, "completed"), (2, "failed")):
                value = session()
                command = value.enqueue("uuid", skill, params, MODEL_FRAME)
                self.assertEqual(command.parameters, encoded)
                raw = value.receive(parse_frame(status()))
                self.assertEqual(raw, format_reply(3, 1, 1, code, encoded))
                value.written(raw)
                self.assertEqual(value.running, skill == "path_run")
                value.receive(parse_frame(status(2, 1, result, detail=4)))
                self.assertEqual(command.result["command_id"], "uuid")
                self.assertEqual(command.result["state"], state)
                self.assertEqual(command.result["detail"], "4")

    def test_rounding_flags_and_limits(self):
        params = {**POINT, "position_base_m": [0.000005, -0.000005, 0.015205], "process": True}
        self.assertEqual(encode_path_point_parameters(params, MODEL_FRAME), (1, -1, -1, 1521, 20, 1, 0, 0))
        for approach in (False, True):
            for retreat in (False, True):
                for height, encoded_height in ((0.01, 1000), (0.010005, 1001), (0.3, 30000)):
                    encoded = encode_path_run_parameters({**RUN, "first": 200, "last": 200,
                        "approach": approach, "retreat": retreat, "approach_m": height})
                    self.assertEqual(encoded, (200, 200, int(approach) + 2 * int(retreat), encoded_height, 0, 0, 0, 0))
                    self.assertLess(len(format_reply(3, 999999999, 999999999, 15, encoded)), 80)
        for y in (-0.33081, 0.39889):
            for x in (-1, 1):
                for z in (0.0152, 1):
                    for speed in (5, 400):
                        encoded = encode_path_point_parameters({**POINT, "index": 200,
                            "position_base_m": [-y, x, z], "speed_mm_s": speed, "process": True}, MODEL_FRAME)
                        raw = format_reply(3, 999999999, 999999999, 14, encoded)
                        self.assertLess(len(raw), 80)
                        self.assertEqual(len(raw[1:-1].split(b",")), 12)

    def test_invalid_parameters_reserve_nothing(self):
        for skill, good, bad_fields in (
            ("path_point", POINT, {
                "index": (0, 201, True, False, 1.0, "1", None),
                "position_base_m": (None, [], [0, 0], [0, 0, 1, 2], (0, 0, 1),
                    *([bad, 0, 1] for bad in (True, "0", None, -5.00001, 5.00001, float("nan"), float("inf")))),
                "speed_mm_s": (4, 401, True, 5.0, "5", None), "process": (0, 1, "false", None),
            }),
            ("path_run", RUN, {
                "first": (0, 201, 11, True, 1.0, "1", None),
                "last": (0, 201, True, 10.0, "10", None),
                "approach": (0, 1, "true", None), "retreat": (0, 1, "false", None),
                "approach_m": (0, -0.01, 0.009999, 0.300001, True, "0.1", None, float("nan"), float("inf")),
            }),
        ):
            cases = [None, [], {}, {**good, "extra": 0}]
            for key, values in bad_fields.items():
                cases.append({k: v for k, v in good.items() if k != key})
                cases.extend({**good, key: bad} for bad in values)
            for params in cases:
                with self.subTest(skill=skill, params=params):
                    value = session()
                    with self.assertRaisesRegex(RobotLinkError, "ESTUN_SKILL_PARAMS_INVALID"):
                        value.enqueue("uuid", skill, params, MODEL_FRAME)
                    self.assertEqual(value.sequence, 0)
                    self.assertIsNone(value.command)

    def test_frame_and_unrounded_target_refusals(self):
        for frame in (None, {}, {**MODEL_FRAME, "version": "0.1.2"}, {**MODEL_FRAME, "model_id": "other"}):
            with self.assertRaisesRegex(RobotLinkError, "ESTUN_PICK_FRAME_UNVERIFIED"):
                encode_path_point_parameters(POINT, frame)
        for position in ([0.330810001, 0, 0.1], [-0.398890001, 0, 0.1], [0, 0, 0.015199999]):
            value = session()
            with self.assertRaisesRegex(RobotLinkError, "ESTUN_PICK_TARGET_OUT_OF_RANGE"):
                value.enqueue("uuid", "path_point", {**POINT, "position_base_m": position}, MODEL_FRAME)
            self.assertEqual(value.sequence, 0)
            self.assertIsNone(value.command)

    def test_feature_gate_and_v1_refusal(self):
        for skill, params in (("path_point", POINT), ("path_run", RUN)):
            for features in range(128):
                value = session(features)
                with self.assertRaisesRegex(RobotLinkError, "ESTUN_SKILL_PARAMS_UNSUPPORTED"):
                    value.enqueue("uuid", skill, params, MODEL_FRAME)
                self.assertEqual(value.sequence, 0)
                self.assertIsNone(value.command)
            with self.assertRaisesRegex(RobotLinkError, "ESTUN_SKILL_PARAMS_UNSUPPORTED"):
                V2Session().enqueue("uuid", skill, params, MODEL_FRAME)
            session(128).enqueue("uuid", skill, params, MODEL_FRAME)
            server = EstunSocketServer(lambda _: None, motion_authorizer=lambda: True)
            self.addCleanup(server.close)
            with self.assertRaisesRegex(EstunProtocolError, "ESTUN_SKILL_PARAMS_UNSUPPORTED"):
                server.dispatch(skill, params)

    def test_unknown_outcome_and_no_retry(self):
        for skill, params in (("path_point", POINT), ("path_run", RUN)):
            value = session()
            command = value.enqueue("uuid", skill, params, MODEL_FRAME)
            value.written(value.receive(parse_frame(status())))
            value.disconnected()
            value.expire(command)
            self.assertEqual(command.result["state"], "unknown")
            self.assertEqual(command.result["command_id"], "uuid")
            self.assertEqual(value.motion_outcome_unknown, skill == "path_run")
            self.assertEqual(value.running, skill == "path_run")
            value.receive(parse_frame(HELLO))
            self.assertEqual(value.receive(parse_frame(status())), format_reply(2, 1))
            if skill == "path_point":
                value.enqueue("next", "safe_home", {})
            else:
                for next_skill, next_params in (("path_point", POINT), ("path_run", RUN)):
                    with self.assertRaisesRegex(RobotLinkError, "ESTUN_COMMAND_OUTCOME_UNKNOWN"):
                        value.enqueue("next", next_skill, next_params, MODEL_FRAME)

    def test_server_authorization_feature_and_uncertain_gate(self):
        server = EstunSocketServer(lambda _: None, motion_authorizer=lambda: False)
        self.addCleanup(server.close)
        server.config["pick_model_frame"] = MODEL_FRAME
        peer = Peer(server)
        self.addCleanup(peer.close)
        peer.send(HELLO)
        self.assertEqual(peer.reply(), [1, 2] + [0] * 10)
        self.assertIn("path_v1", server.channels["command"].features)
        with self.assertRaisesRegex(EstunProtocolError, "PHYSICAL_MOTION_DISABLED"):
            server.dispatch("path_run", RUN)
        server.uncertain.add("old-motion")
        with self.assertRaisesRegex(EstunProtocolError, "ESTUN_COMMAND_OUTCOME_UNKNOWN"):
            server.dispatch("path_point", POINT)
        server.uncertain.clear()
        outcome = {}

        def dispatch():
            try:
                outcome["result"] = server.dispatch("path_point", POINT, command_id="point", timeout=2)
            except Exception as error:
                outcome["error"] = str(error)

        thread = threading.Thread(target=dispatch, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        wait_for(lambda: outcome or (server.v2.command is not None and server.v2.command.deliverable))
        self.assertFalse(outcome)
        peer.send(status())
        reply = peer.reply()
        self.assertEqual(reply[3:], [14, 1, 39063, -23887, 41874, 20, 0, 0, 0])
        peer.send(status(2, reply[2], 1))
        self.assertEqual(peer.reply()[0], 2)
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertNotIn("error", outcome)
        self.assertEqual(outcome["result"]["state"], "completed")
