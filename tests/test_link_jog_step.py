"""Host checks for bounded jog commands and legacy compatibility."""
import unittest
from robot_planner.robot_link import encode_jog_parameters
from robot_planner.link_codecs import parse_frame, format_reply
from robot_planner.link_v2 import V2Session, SKILL_CODES
from robot_planner.estun_socket import EstunSocketServer
from tests.test_link_speeds_and_drop import poll
from tests.test_pick_parameters import MODEL_FRAME, pick_params


def session(features=31):
    value = V2Session()
    value.receive(parse_frame(f"[1,2,7910,14,{features},0,0,0]".encode()))
    return value


class JogStepTests(unittest.TestCase):
    def test_frames_limits_and_signed_rounding(self):
        for mode, count, limit, code in (("joint", 6, 20, 1), ("world", 3, 50, 2)):
            for axis in range(1, count + 1):
                for step in (-limit, limit, -0.005, 0.005, 1.235):
                    value = session()
                    params = {"mode": mode, "axis": axis, "step": step}
                    command = value.enqueue("uuid", "jog_step", params)
                    expected_step = {-0.005: -1, 0.005: 1, 1.235: 124}.get(step, int(step * 100))
                    self.assertEqual(command.parameters, (code, axis, expected_step, 0, 0, 0, 0, 0))
                    self.assertEqual(value.receive(poll()), format_reply(3, 1, 1, 12, command.parameters))
                    self.assertLessEqual(len(format_reply(3, 999999999, 999999999, 12, command.parameters)), 80)

    def test_invalid_parameters_reserve_nothing(self):
        good = {"mode": "joint", "axis": 1, "step": 1}
        cases = [{}, {**good, "extra": 0}, None]
        for key, bad_values in (("mode", ("tool", 1, [], None)), ("axis", (0, 7, True, 1.0, "1")),
                                ("step", (0, 0.0049, -0.0049, 20.00001, -20.00001, True, "1", None, float("nan"), float("inf")))):
            cases.extend({**good, key: bad} for bad in bad_values)
            cases.append({k: v for k, v in good.items() if k != key})
        cases.extend(({"mode": "world", "axis": 4, "step": 1}, {"mode": "world", "axis": 1, "step": 50.00001}))
        for params in cases:
            with self.subTest(params=params):
                value = session()
                with self.assertRaisesRegex(Exception, "ESTUN_SKILL_PARAMS_INVALID"):
                    value.enqueue("uuid", "jog_step", params)
                self.assertEqual(value.sequence, 0)
                self.assertIsNone(value.command)

    def test_feature_refusal_and_v1_refusal(self):
        params = {"mode": "joint", "axis": 1, "step": 1}
        for features in range(16):
            value = session(features)
            with self.assertRaisesRegex(Exception, "ESTUN_SKILL_PARAMS_UNSUPPORTED"):
                value.enqueue("uuid", "jog_step", params)
            self.assertEqual(value.sequence, 0)
            self.assertEqual(value.receive(poll()), format_reply(2, 1))
        server = EstunSocketServer(on_telemetry=lambda _: None, motion_authorizer=lambda: True)
        with self.assertRaisesRegex(Exception, "ESTUN_SKILL_PARAMS_UNSUPPORTED"):
            server.dispatch("jog_step", params)
        self.assertEqual(server.sequence, 0)

    def test_unknown_motion_identity_and_no_retry(self):
        value = session()
        command = value.enqueue("uuid", "jog_step", {"mode": "world", "axis": 3, "step": -1})
        raw = value.receive(poll())
        value.written(raw)
        self.assertTrue(value.running)
        value.disconnected()
        value.expire(command)
        self.assertEqual(command.result["command_id"], "uuid")
        self.assertEqual(command.result["skill"], "jog_step")
        self.assertEqual(command.result["state"], "unknown")
        self.assertTrue(value.motion_outcome_unknown)
        value.receive(parse_frame(b"[1,2,7910,14,31,0,0,0]"))
        self.assertEqual(value.receive(poll()), format_reply(2, 1))
        with self.assertRaisesRegex(Exception, "ESTUN_COMMAND_OUTCOME_UNKNOWN"):
            value.enqueue("next", "jog_step", {"mode": "joint", "axis": 1, "step": 1})
        value.receive(parse_frame(b"[2,2,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0;]"))
        self.assertEqual(value.completed["uuid"]["state"], "completed")

    def test_rev13_exact_existing_frames(self):
        for skill, code in SKILL_CODES.items():
            if skill in ("jog_step", "set_tool", "path_point", "path_run", "path_action", "io_set", "vision_result", "set_limits"):  # newer skills, refused by older programs
                continue
            params = pick_params() if skill == "approach_pick" else {}
            encoded = (39063, -23887, 41874, 0, 0, 0, 10000, 0) if skill == "approach_pick" else (0,) * 8
            if skill == "set_speeds":
                params = {"joint_percent": 50, "linear_mm_s": 50, "override_percent": 10}
                encoded = (50, 50, 10, 0, 0, 0, 0, 0)
            value = session(15)
            value.enqueue("uuid", skill, params, MODEL_FRAME)
            self.assertEqual(value.receive(poll()), format_reply(3, 1, 1, code, encoded))
