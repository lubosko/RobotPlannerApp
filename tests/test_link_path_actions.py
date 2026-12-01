"""Host and localhost checks for negotiated path action commands."""

import threading
import unittest

from robot_planner.estun_socket import EstunProtocolError, EstunSocketServer
from robot_planner.link_codecs import format_reply, parse_frame
from robot_planner.link_v2 import SKILL_CODES, V2Session
from robot_planner.robot_link import (
    RobotLinkError, SKILLS, encode_path_action_parameters, validate_skill_parameters,
)
from tests.test_link_path import RUN
from tests.test_robot_link_v2 import Peer, status, wait_for


HELLO = b"[1,2,7910,19,511,0,0,0]"
ACTIONS = (
    dict(index=1, point=1, type="set_do", port=21, value=1, ms=0),
    dict(index=2, point=1, type="wait_ms", port=0, value=0, ms=200),
    dict(index=3, point=2, type="wait_di", port=10, value=0, ms=5000),
)


def session(features=511):
    value = V2Session()
    value.receive(parse_frame(f"[1,2,7910,19,{features},0,0,0]".encode()))
    return value


class PathActionTests(unittest.TestCase):
    def test_encoding_identity_and_non_motion_terminal_results(self):
        self.assertIn("path_action", SKILLS)
        self.assertEqual(SKILL_CODES["path_action"], 16)
        for params, type_code in zip(ACTIONS, (1, 2, 3)):
            encoded = (params["index"], params["point"], type_code,
                       params["port"], params["value"], params["ms"], 0, 0)
            self.assertEqual(encode_path_action_parameters(params), encoded)
            for result, state in ((1, "completed"), (2, "failed"), (3, "unknown")):
                with self.subTest(params=params, state=state):
                    value = session()
                    command = value.enqueue("action-id", "path_action", params)
                    reply = value.receive(parse_frame(status()))
                    self.assertEqual(reply, format_reply(3, 1, 1, 16, encoded))
                    value.written(reply)
                    self.assertFalse(value.running)
                    value.receive(parse_frame(status(2, 1, result, detail=2)))
                    self.assertEqual(command.result["command_id"], "action-id")
                    self.assertEqual(command.result["sequence"], 1)
                    self.assertEqual(command.result["skill"], "path_action")
                    self.assertEqual(command.result["state"], state)
                    self.assertEqual(command.result["detail"], "2")
                    self.assertFalse(value.running)
                    self.assertFalse(value.motion_outcome_unknown)

    def test_boundaries_and_largest_frame(self):
        for kind, port, value, times in (
            ("set_do", 64, 1, (0,)), ("wait_ms", 0, 0, (1, 60000)),
            ("wait_di", 64, 1, (100, 60000)),
        ):
            for index in (1, 200):
                for point in (1, 200):
                    for ms in times:
                        params = dict(index=index, point=point, type=kind, port=port, value=value, ms=ms)
                        encoded = encode_path_action_parameters(params)
                        raw = format_reply(3, 999999999, 999999999, 16, encoded)
                        self.assertLess(len(raw), 80)
                        self.assertEqual(len(raw[1:-1].split(b",")), 12)
        # SetDO8421 accepts DO 9..256 only (ESTUN Editor instruction table).
        for port in (9, 11, 64):
            for value in (0, 1):
                encode_path_action_parameters({**ACTIONS[0], "port": port, "value": value})

    def test_every_invalid_parameter_reserves_nothing(self):
        shared = {
            "index": (0, 201, True, False, 1.0, "1", None, [], {}),
            "point": (0, 201, True, False, 1.0, "1", None, [], {}),
            "type": (None, True, 1, "SET_DO", "", [], {}),
        }
        cases = [None, [], {}, {**ACTIONS[0], "extra": 0}]
        for good in ACTIONS:
            fields = dict(shared)
            fields["port"] = (True, False, 1.0, "1", None, -1, 65, [], {})
            fields["value"] = (True, False, 0.0, "0", None, -1, 2, [], {})
            fields["ms"] = (True, False, 0.0, "0", None, -1, 60001, [], {}, float("nan"), float("inf"))
            if good["type"] == "set_do":
                fields["port"] += (0, 1, 8, 10)
                fields["ms"] += (1, 60000)
            elif good["type"] == "wait_ms":
                fields["port"] += (1, 64)
                fields["value"] += (1,)
                fields["ms"] += (0,)
            else:
                fields["port"] += (0,)
                fields["ms"] += (0, 1, 99)
            for key, values in fields.items():
                cases.append({k: v for k, v in good.items() if k != key})
                cases.extend({**good, key: bad} for bad in values)
        for params in cases:
            with self.subTest(params=params):
                value = session()
                with self.assertRaisesRegex(RobotLinkError, "ESTUN_SKILL_PARAMS_INVALID"):
                    value.enqueue("action-id", "path_action", params)
                with self.assertRaisesRegex(RobotLinkError, "ESTUN_SKILL_PARAMS_INVALID"):
                    validate_skill_parameters("path_action", params)
                self.assertEqual(value.sequence, 0)
                self.assertIsNone(value.command)

    def test_feature_gate_and_v1_refusal(self):
        for features in range(256):
            value = session(features)
            with self.assertRaisesRegex(RobotLinkError, "ESTUN_SKILL_PARAMS_UNSUPPORTED"):
                value.enqueue("action-id", "path_action", ACTIONS[0])
            self.assertEqual(value.sequence, 0)
            self.assertIsNone(value.command)
        with self.assertRaisesRegex(RobotLinkError, "ESTUN_SKILL_PARAMS_UNSUPPORTED"):
            V2Session().enqueue("action-id", "path_action", ACTIONS[0])
        session(256).enqueue("action-id", "path_action", ACTIONS[0])
        server = EstunSocketServer(lambda _: None)
        self.addCleanup(server.close)
        with self.assertRaisesRegex(EstunProtocolError, "ESTUN_SKILL_PARAMS_UNSUPPORTED"):
            server.dispatch("path_action", ACTIONS[0])

    def test_unknown_action_is_not_retried_and_allows_later_motion(self):
        value = session()
        command = value.enqueue("action-id", "path_action", ACTIONS[0])
        value.written(value.receive(parse_frame(status())))
        value.disconnected()
        value.expire(command)
        self.assertEqual(command.result["state"], "unknown")
        self.assertFalse(value.motion_outcome_unknown)
        self.assertFalse(value.running)
        value.receive(parse_frame(HELLO))
        self.assertEqual(value.receive(parse_frame(status())), format_reply(2, 1))
        value.enqueue("next-motion", "safe_home", {})

    def test_unknown_motion_refuses_action(self):
        value = session()
        command = value.enqueue("motion-id", "path_run", RUN)
        value.written(value.receive(parse_frame(status())))
        value.disconnected()
        value.expire(command)
        value.receive(parse_frame(HELLO))
        with self.assertRaisesRegex(RobotLinkError, "ESTUN_COMMAND_OUTCOME_UNKNOWN"):
            value.enqueue("action-id", "path_action", ACTIONS[0])
        self.assertEqual(value.sequence, 1)
        self.assertIsNone(value.command)

    def test_result_mapping_changes_only_failed_path_run_detail_five(self):
        for skill in ("path_run", "path_action", "path_point", "safe_home"):
            for state in ("completed", "failed", "unknown"):
                for detail in ("2", "4", "5", "05", 5):
                    with self.subTest(skill=skill, state=state, detail=detail):
                        result = dict(skill=skill, state=state, detail=detail)
                        if state == "completed":
                            self.assertEqual(EstunSocketServer._v2_result(result), result)
                        else:
                            code = "ESTUN_SKILL_" + state.upper()
                            if skill == "path_run" and state == "failed" and detail == "5":
                                code = "ESTUN_PATH_INPUT_TIMEOUT"
                            with self.assertRaisesRegex(EstunProtocolError, "^" + code + "$"):
                                EstunSocketServer._v2_result(result)

    def test_localhost_action_authorization_and_feature_advertisement(self):
        server = EstunSocketServer(lambda _: None, motion_authorizer=lambda: False)
        self.addCleanup(server.close)
        peer = Peer(server)
        self.addCleanup(peer.close)
        peer.send(HELLO)
        self.assertEqual(peer.reply(), [1, 2] + [0] * 10)
        self.assertIn("path_actions_v1", server.status()["channels"]["command"]["features"])
        server.uncertain.add("old-motion")
        with self.assertRaisesRegex(EstunProtocolError, "ESTUN_COMMAND_OUTCOME_UNKNOWN"):
            server.dispatch("path_action", ACTIONS[0])
        server.uncertain.clear()
        with self.assertRaisesRegex(EstunProtocolError, "PHYSICAL_MOTION_DISABLED"):
            server.dispatch("path_run", RUN)
        outcome = {}

        def dispatch():
            try:
                outcome["result"] = server.dispatch("path_action", ACTIONS[0], command_id="action-id", timeout=2)
            except Exception as error:
                outcome["error"] = str(error)

        thread = threading.Thread(target=dispatch, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        wait_for(lambda: outcome or (server.v2.command is not None and server.v2.command.deliverable))
        self.assertFalse(outcome)
        peer.send(status())
        reply = peer.reply()
        self.assertEqual(reply[3:], [16, 1, 1, 1, 21, 1, 0, 0, 0])
        self.assertFalse(server.v2.running)
        peer.send(status(2, reply[2], 1))
        peer.reply()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertNotIn("error", outcome)
        self.assertEqual(outcome["result"]["state"], "completed")
        self.assertEqual(server.dispatch("path_action", ACTIONS[0], command_id="action-id"), outcome["result"])

    def test_localhost_path_input_timeout_and_cached_result(self):
        server = EstunSocketServer(lambda _: None, motion_authorizer=lambda: True)
        self.addCleanup(server.close)
        peer = Peer(server)
        self.addCleanup(peer.close)
        peer.send(HELLO)
        peer.reply()
        outcome = {}

        def dispatch():
            try:
                outcome["result"] = server.dispatch("path_run", RUN, command_id="run-id", timeout=2)
            except EstunProtocolError as error:
                outcome["code"] = error.code

        thread = threading.Thread(target=dispatch, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        wait_for(lambda: outcome or (server.v2.command is not None and server.v2.command.deliverable))
        self.assertFalse(outcome)
        peer.send(status())
        reply = peer.reply()
        self.assertEqual(reply[3], 15)
        peer.send(status(2, reply[2], 2, detail=5))
        peer.reply()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(outcome, {"code": "ESTUN_PATH_INPUT_TIMEOUT"})
        self.assertEqual(server.v2.completed["run-id"]["detail"], "5")
        self.assertEqual(server.v2.completed["run-id"]["skill"], "path_run")
        with self.assertRaisesRegex(EstunProtocolError, "ESTUN_PATH_INPUT_TIMEOUT"):
            server.dispatch("path_run", RUN, command_id="run-id")

    def test_existing_v1_failures_keep_their_codes(self):
        server = EstunSocketServer(lambda _: None, motion_authorizer=lambda: True)
        self.addCleanup(server.close)

        class Channel:
            def send(self, command):
                server._message("command", dict(schema="SkillResult.v1", command_id=command["command_id"],
                                                state="failed", detail="5"))

        server.channels["command"] = Channel()
        self.addCleanup(server.channels.clear)
        for _ in range(2):
            with self.assertRaisesRegex(EstunProtocolError, "^ESTUN_SKILL_FAILED$"):
                server.dispatch("safe_home", command_id="home-id")
