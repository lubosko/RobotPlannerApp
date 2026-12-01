"""Host checks for negotiated speed and release-point commands."""

import unittest
from types import SimpleNamespace

from robot_planner.robot_link import validate_skill_parameters, encode_drop_parameters
from robot_planner.link_codecs import parse_frame, format_reply
from robot_planner.link_v2 import V2Session, SKILL_CODES
from robot_planner.estun_socket import EstunSocketServer
from tests.test_pick_parameters import MODEL_FRAME, pick_params


def session(features=15):
    value = V2Session()
    value.receive(parse_frame(f"[1,2,7910,13,{features},0,0,0]".encode()))
    return value


def poll(number=1):
    return parse_frame(f"[2,{number},0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;]".encode())


class SpeedsAndDropTests(unittest.TestCase):
    def test_exact_frames_and_identity(self):
        for skill, params, expected in (
            ("set_speeds", {"joint_percent": 50, "linear_mm_s": 10, "override_percent": 25},
             b"[3,1,1,11,50,10,25,0,0,0,0,0]"),
            ("drop", {"position_base_m": [0.2388703, 0.3906311, 0.4187373], "approach_m": 0.1},
             b"[3,1,1,7,39063,-23887,41874,0,0,0,10000,0]"),
        ):
            value = session()
            command = value.enqueue("uuid", skill, params, MODEL_FRAME)
            raw = value.receive(poll())
            self.assertEqual(raw, expected)
            value.written(raw)
            value.receive(parse_frame(b"[2,2,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0;]"))
            self.assertEqual(command.result["command_id"], "uuid")
            self.assertEqual(command.result["state"], "completed")

    def test_speed_validation(self):
        valid = {"joint_percent": 50, "linear_mm_s": 50, "override_percent": 25}
        for key, upper in (("joint_percent", 100), ("linear_mm_s", 400), ("override_percent", 100)):
            for invalid in (4, upper + 1, True, 5.0, "10", None):
                value = session()
                with self.assertRaisesRegex(Exception, "ESTUN_SKILL_PARAMS_INVALID"):
                    value.enqueue("uuid", "set_speeds", {**valid, key: invalid})
                self.assertEqual(value.sequence, 0)
            for limit in (5, upper):
                params = {**valid, key: limit}
                value = session()
                command = value.enqueue("uuid", "set_speeds", params)
                self.assertEqual(command.parameters, (params["joint_percent"], params["linear_mm_s"], params["override_percent"], 0, 0, 0, 0, 0))
                self.assertLessEqual(len(format_reply(3, 999999999, 999999999, 11, command.parameters)), 80)
            value = session()
            with self.assertRaisesRegex(Exception, "ESTUN_SKILL_PARAMS_INVALID"):
                value.enqueue("uuid", "set_speeds", {k: v for k, v in valid.items() if k != key})
            self.assertEqual(value.sequence, 0)
        for params in ({}, {**valid, "extra": 0}):
            with self.assertRaisesRegex(Exception, "ESTUN_SKILL_PARAMS_INVALID"):
                validate_skill_parameters("set_speeds", params)

    def test_drop_limits_rounding_and_frame_evidence(self):
        params = {"position_base_m": [0.000005, -0.000005, 0.015205], "approach_m": 0.001005}
        self.assertEqual(encode_drop_parameters(params, MODEL_FRAME), (-1, -1, 1521, 0, 0, 0, 101, 0))
        for y in (-0.33081, 0.39889):
            for x in (-1, 1):
                for z in (0.0152, 1):
                    encoded = encode_drop_parameters({"position_base_m": [-y, x, z], "approach_m": 1}, MODEL_FRAME)
                    self.assertLessEqual(len(format_reply(3, 999999999, 999999999, 7, encoded)), 80)
        for position in ([0.330810001, 0, 0.1], [-0.398890001, 0, 0.1], [0, 0, 0.015199999]):
            value = session()
            with self.assertRaisesRegex(Exception, "ESTUN_PICK_TARGET_OUT_OF_RANGE"):
                value.enqueue("uuid", "drop", {**params, "position_base_m": position}, MODEL_FRAME)
            self.assertEqual(value.sequence, 0)
        for frame in (None, {}, {**MODEL_FRAME, "version": "other"}):
            with self.assertRaisesRegex(Exception, "ESTUN_PICK_FRAME_UNVERIFIED"):
                encode_drop_parameters(params, frame)
        for invalid in ({**params, "approach_m": 0}, {**params, "extra": 0}, {**params, "position_base_m": [True, 0, 1]}, {**params, "approach_m": float("nan")}):
            with self.assertRaisesRegex(Exception, "ESTUN_SKILL_PARAMS_INVALID"):
                encode_drop_parameters(invalid, MODEL_FRAME)

    def test_missing_features_reserve_nothing(self):
        for features in range(16):
            for skill, bit, params in (
                ("set_speeds", 4, {"joint_percent": 50, "linear_mm_s": 10, "override_percent": 25}),
                ("drop", 8, {"position_base_m": [0, 0, 0.1], "approach_m": 0.1}),
            ):
                if features & bit:
                    continue
                value = session(features)
                saved = []
                value.sequence_store = (lambda: 0, saved.append)
                with self.assertRaisesRegex(Exception, "ESTUN_SKILL_PARAMS_UNSUPPORTED"):
                    value.enqueue("uuid", skill, params, MODEL_FRAME)
                self.assertEqual(value.sequence, 0)
                self.assertIsNone(value.command)
                self.assertEqual(saved, [])

    def test_rev12_existing_frames(self):
        for skill, code in SKILL_CODES.items():
            if skill in ("set_speeds", "set_limits", "jog_step", "set_tool", "path_point", "path_run", "path_action", "io_set", "vision_result"):
                continue
            value = session(3)
            value.enqueue("uuid", skill, pick_params() if skill == "approach_pick" else {}, MODEL_FRAME)
            parameters = "39063,-23887,41874,0,0,0,10000,0" if skill == "approach_pick" else "0,0,0,0,0,0,0,0"
            self.assertEqual(value.receive(poll()), f"[3,1,1,{code},{parameters}]".encode())

    def test_speeds_do_not_track_or_block_motion(self):
        value = session()
        value.completed["motion"] = {"state": "unknown", "sequence": 9}
        command = value.enqueue("speed", "set_speeds", {"joint_percent": 5, "linear_mm_s": 5, "override_percent": 5})
        raw = value.receive(poll())
        value.written(raw)
        value.expire(command)
        self.assertTrue(value.motion_outcome_unknown)
        del value.completed["motion"]
        self.assertFalse(value.running)
        value.enqueue("move", "safe_home", {})

    def test_dispatch_skips_motion_authorization_and_refuses_v1(self):
        server = EstunSocketServer(on_telemetry=lambda _record: None, motion_authorizer=lambda: False)
        with self.assertRaisesRegex(Exception, "ESTUN_SKILL_PARAMS_UNSUPPORTED"):
            server.dispatch("set_speeds", {"joint_percent": 50, "linear_mm_s": 10, "override_percent": 25})
        self.assertEqual(server.sequence, 0)
        server.channels["command"] = SimpleNamespace(codec="bracket")
        server._dispatch_v2_locked = lambda *args: {"state": "completed"}
        self.assertEqual(server.dispatch("set_speeds", {"joint_percent": 50, "linear_mm_s": 10, "override_percent": 25}), {"state": "completed"})


if __name__ == "__main__":
    unittest.main()
