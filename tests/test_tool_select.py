"""Host and localhost checks for bounded tool selection."""
import threading
import unittest

from robot_planner.estun_socket import EstunSocketServer, EstunProtocolError
from robot_planner.robot_link import RobotLinkError, SKILLS, validate_skill_parameters
from robot_planner.link_v2 import SKILL_CODES, V2Session, telemetry_record
from robot_planner.link_codecs import parse_frame
from tests.test_robot_link_v2 import BINDING, Peer, status, wait_for

HELLO = b"[1,2,7910,17,127,0,0,0]"


class ToolSelectTests(unittest.TestCase):
    def session(self):
        session = V2Session()
        session.receive(parse_frame(HELLO))
        return session

    def test_validation(self):
        self.assertIn("set_tool", SKILLS)
        self.assertEqual(SKILL_CODES["set_tool"], 13)
        for number in range(1, 256):
            validate_skill_parameters("set_tool", {"number": number})
        for params in ({}, None, [], {"number": 1, "extra": 0}, *(
                {"number": n} for n in (0, 256, -1, True, False, 1.0, "2", None))):
            with self.subTest(params=params), self.assertRaisesRegex(RobotLinkError, "PARAMS_INVALID"):
                validate_skill_parameters("set_tool", params)

    def test_feature_gate_and_encoding(self):
        for features in (0, 63, 64, 127):
            for number in (1, 2, 3, 4, 5, 128, 255):
                session = V2Session()
                session.receive(parse_frame(f"[1,2,7910,17,{features},0,0,0]".encode()))
                if not features & 64:
                    with self.assertRaisesRegex(RobotLinkError, "PARAMS_UNSUPPORTED"):
                        session.enqueue("tool", "set_tool", {"number": number})
                    self.assertEqual(session.sequence, 0)
                    self.assertIsNone(session.command)
                    continue
                command = session.enqueue("tool", "set_tool", {"number": number})
                reply = session.receive(parse_frame(status()))
                self.assertEqual(reply, f"[3,1,1,13,{number},0,0,0,0,0,0,0]".encode())
                session.written(reply)
                self.assertFalse(session.running)
                session.receive(parse_frame(status(2, 1, 1)))
                self.assertEqual(command.result["command_id"], "tool")
                self.assertEqual(command.result["state"], "completed")
                self.assertIn("tool", session.non_motion_commands)
        with self.assertRaisesRegex(RobotLinkError, "PARAMS_UNSUPPORTED"):
            V2Session().enqueue("tool", "set_tool", {"number": 1})

    def test_unknown_tool_is_not_retried_or_a_motion_gate(self):
        session = self.session()
        command = session.enqueue("tool", "set_tool", {"number": 2})
        session.written(session.receive(parse_frame(status())))
        session.disconnected()
        session.expire(command)
        self.assertEqual(command.result["state"], "unknown")
        self.assertFalse(session.motion_outcome_unknown)
        self.assertFalse(session.running)
        session.receive(parse_frame(HELLO))
        self.assertTrue(session.receive(parse_frame(status())).startswith(b"[2,"))
        session.enqueue("motion", "safe_home", {})

    def test_unknown_motion_stays_unknown_after_tool_selection(self):
        session = self.session()
        motion = session.enqueue("motion", "safe_home", {})
        session.written(session.receive(parse_frame(status())))
        session.expire(motion)
        command = session.enqueue("tool", "set_tool", {"number": 2})
        session.written(session.receive(parse_frame(status(2))))
        session.receive(parse_frame(status(3, command.sequence, 1)))
        self.assertEqual(session.completed["motion"]["state"], "unknown")
        self.assertTrue(session.motion_outcome_unknown)
        with self.assertRaisesRegex(RobotLinkError, "OUTCOME_UNKNOWN"):
            session.enqueue("next", "safe_home", {})

    def test_tool_validity_bit(self):
        for valid in (64, 72, 104):
            record = telemetry_record(parse_frame(status(valid=valid)), BINDING, 17)
            if valid & 8:
                self.assertEqual(record["active_tool_id"], 2)
            else:
                self.assertNotIn("active_tool_id", record)

    def test_server_non_motion_dispatch_and_feature_name(self):
        server = EstunSocketServer(lambda _: None, lambda *_: None, motion_authorizer=lambda: False)
        self.addCleanup(server.close)
        with self.assertRaisesRegex(EstunProtocolError, "PARAMS_UNSUPPORTED"):
            server.dispatch("set_tool", {"number": 2})
        peer = Peer(server)
        self.addCleanup(peer.close)
        peer.send(HELLO)
        self.assertEqual(peer.reply(), [1, 2] + [0] * 10)
        self.assertIn("tool_select_v1", server.channels["command"].features)
        server.uncertain.add("old-motion")
        outcome = {}

        def dispatch():
            try:
                outcome["result"] = server.dispatch("set_tool", {"number": 2}, command_id="tool", timeout=2)
            except Exception as error:
                outcome["error"] = str(error)

        thread = threading.Thread(target=dispatch, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        wait_for(lambda: outcome or (server.v2.command is not None and server.v2.command.deliverable))
        self.assertFalse(outcome)
        peer.send(status())
        reply = peer.reply()
        self.assertEqual(reply[3:], [13, 2, 0, 0, 0, 0, 0, 0, 0])
        peer.send(status(2, reply[2], 1, valid=72))
        self.assertEqual(peer.reply()[0], 2)
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertNotIn("error", outcome)
        self.assertEqual(outcome["result"]["state"], "completed")
        self.assertEqual(server.uncertain, {"old-motion"})
