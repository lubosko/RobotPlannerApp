"""Host contract tests for bounded drop rotation."""
import unittest

from robot_planner.robot_link import encode_drop_parameters, RobotLinkError
from robot_planner.link_codecs import parse_frame, format_reply
from robot_planner.link_v2 import V2Session

FRAME = {"model_id": "estun.er7-910-mi", "version": "0.1.3"}
POINT = {"position_base_m": [0.2, 0.3, 0.1], "approach_m": 0.1}


class DropYawTests(unittest.TestCase):
    def test_rounding_and_inclusive_limits(self):
        for angle, encoded in ((-90, -9000), (90, 9000), (1.005, 101),
                               (-1.005, -101), (0.004, 0), (0, 0)):
            with self.subTest(angle=angle):
                self.assertEqual(encode_drop_parameters({**POINT, "rotation_deg": angle}, FRAME),
                                 (30000, -20000, 10000, encoded, 0, 0, 10000, 0))

    def test_invalid_rotation_and_payloads(self):
        for angle in (-90.00001, 90.00001, True, None, "1", float("nan"), float("inf")):
            with self.subTest(angle=angle), self.assertRaisesRegex(RobotLinkError, "PARAMS_INVALID"):
                encode_drop_parameters({**POINT, "rotation_deg": angle}, FRAME)
        for params in ({"rotation_deg": 1}, {**POINT, "extra": 0}):
            with self.assertRaisesRegex(RobotLinkError, "PARAMS_INVALID"):
                encode_drop_parameters(params, FRAME)

    def test_legacy_frames_are_identical(self):
        self.assertEqual(format_reply(3, 1, 1, 7, encode_drop_parameters(POINT, FRAME)),
                         b"[3,1,1,7,30000,-20000,10000,0,0,0,10000,0]")
        self.assertEqual(format_reply(3, 1, 1, 7, encode_drop_parameters({}, None)),
                         b"[3,1,1,7,0,0,0,0,0,0,0,0]")

    def test_both_features_required_before_reserving_identity(self):
        for features in (0, 8, 32, 40, 63):
            for angle in (0, 0.004, -90, 90):
                session = V2Session()
                session.receive(parse_frame(f"[1,2,7910,16,{features},0,0,0]".encode()))
                params = {**POINT, "rotation_deg": angle}
                supported = features & 8 and (angle == 0 or features & 32)
                if supported:
                    command = session.enqueue("drop-id", "drop", params, FRAME)
                    self.assertEqual(command.parameters, encode_drop_parameters(params, FRAME))
                else:
                    with self.assertRaisesRegex(RobotLinkError, "PARAMS_UNSUPPORTED"):
                        session.enqueue("drop-id", "drop", params, FRAME)
                    self.assertEqual(session.sequence, 0)
                    self.assertIsNone(session.command)

    def test_rotation_frame_and_terminal_identity(self):
        session = V2Session()
        session.receive(parse_frame(b"[1,2,7910,16,63,0,0,0]"))
        command = session.enqueue("drop-id", "drop", {**POINT, "rotation_deg": -12.345}, FRAME)
        reply = session.receive(parse_frame(b"[2,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0;]"))
        self.assertEqual(reply, b"[3,1,1,7,30000,-20000,10000,-1235,0,0,10000,0]")
        session.written(reply)
        session.receive(parse_frame(b"[2,2,1,2,5,0,0,0,0,0,0,0,0,0,0,0,0;]"))
        self.assertEqual(command.result["command_id"], "drop-id")
        self.assertEqual(command.result["state"], "failed")
        self.assertEqual(command.result["detail"], "5")
