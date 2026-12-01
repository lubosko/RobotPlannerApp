"""Operator acknowledgement preserves unknown identities and releases motion gates."""

import threading
import unittest
from types import SimpleNamespace

from robot_planner.estun_socket import EstunSocketServer, EstunProtocolError
from robot_planner.link_codecs import parse_frame
from tests.test_robot_link_v2 import Peer, status, wait_for


class UnknownOutcomeTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.server = EstunSocketServer(lambda _: None,
            lambda kind, payload: self.events.append((kind, payload)),
            motion_authorizer=lambda: True)
        self.peers = []
        self.threads = []

    def tearDown(self):
        self.server.close()
        for peer in self.peers:
            peer.close()
        for thread in self.threads:
            thread.join(2)
            self.assertFalse(thread.is_alive())

    def dispatch(self, command_id, skill="safe_home", params=None, timeout=1):
        outcome = {}

        def run():
            try:
                outcome["result"] = self.server.dispatch(skill, params, command_id=command_id, timeout=timeout)
            except EstunProtocolError as error:
                outcome["error"] = error.code

        thread = threading.Thread(target=run)
        self.threads.append(thread)
        thread.start()
        wait_for(lambda: self.server.v2.command is not None or outcome)
        return thread, outcome

    def test_v2_unknown_speeds_acknowledgement_and_next_motion(self):
        peer = Peer(self.server)
        self.peers.append(peer)
        peer.send(b"[1,2,7910,13,5,0,0,0]")
        peer.reply()
        thread, outcome = self.dispatch("motion")
        with self.assertRaisesRegex(EstunProtocolError, "ESTUN_COMMAND_IN_PROGRESS"):
            self.server.acknowledge_unknown_outcome()
        peer.send(status(1))
        sequence = peer.reply()[2]
        with self.assertRaisesRegex(EstunProtocolError, "ESTUN_COMMAND_IN_PROGRESS"):
            self.server.acknowledge_unknown_outcome()
        peer.send(status(2, sequence, 3))
        peer.reply()
        thread.join(2)
        self.assertEqual(outcome["error"], "ESTUN_SKILL_UNKNOWN")
        self.assertTrue(self.server.status()["outcome_unknown"])
        with self.assertRaisesRegex(EstunProtocolError, "ESTUN_COMMAND_OUTCOME_UNKNOWN"):
            self.server.dispatch("safe_home", command_id="blocked")
        thread, outcome = self.dispatch("speeds", "set_speeds",
            {"joint_percent": 5, "linear_mm_s": 5, "override_percent": 5})
        peer.send(status(3, sequence, 3))
        speed_sequence = peer.reply()[2]
        peer.send(status(4, speed_sequence, 1))
        peer.reply()
        thread.join(2)
        self.assertEqual(outcome["result"]["state"], "completed")
        self.assertTrue(self.server.status()["outcome_unknown"])
        entries = self.server.acknowledge_unknown_outcome()
        self.assertEqual([(entry["command_id"], entry["skill"], entry["sequence"], entry["state"])
                          for entry in entries], [("motion", "safe_home", sequence, "unknown_acknowledged")])
        self.assertFalse(self.server.status()["outcome_unknown"])
        self.assertEqual(self.server.acknowledge_unknown_outcome(), [])
        wait_for(lambda: any(kind == "EstunUnknownOutcomeAcknowledged" for kind, _ in self.events))
        self.assertEqual([payload for kind, payload in self.events
                          if kind == "EstunUnknownOutcomeAcknowledged"], [{"entries": entries}])
        # Even an old terminal readback must not turn acknowledgement into success.
        with self.server.lock:
            self.server.v2.receive(parse_frame(status(5, sequence, 1)))
        with self.assertRaisesRegex(EstunProtocolError, "ESTUN_SKILL_UNKNOWN$"):
            self.server.dispatch("safe_home", command_id="motion")
        self.assertIsNone(self.server.v2.command)
        thread, outcome = self.dispatch("next")
        peer.send(status(6, speed_sequence, 1))
        next_sequence = peer.reply()[2]
        self.assertGreater(next_sequence, speed_sequence)
        peer.send(status(7, next_sequence, 1))
        peer.reply()
        thread.join(2)
        self.assertEqual(outcome["result"]["state"], "completed")

    def test_empty_and_unknown_speed(self):
        self.assertEqual(self.server.acknowledge_unknown_outcome(), [])
        self.assertFalse(self.server.status()["outcome_unknown"])
        session = self.server.v2
        session.receive(parse_frame(b"[1,2,7910,13,5,0,0,0]"))
        command = session.enqueue("speed", "set_speeds",
            {"joint_percent": 5, "linear_mm_s": 5, "override_percent": 5})
        command.sent = True
        session.expire(command)
        self.assertFalse(self.server.status()["outcome_unknown"])
        self.assertEqual(self.server.acknowledge_unknown_outcome()[0]["command_id"], "speed")

    def test_v1_timeout_and_failed_send_keep_identity(self):
        for failed_send in (False, True):
            with self.subTest(failed_send=failed_send):
                sent = []

                def send(command):
                    sent.append(command)
                    with self.assertRaisesRegex(EstunProtocolError, "ESTUN_COMMAND_IN_PROGRESS"):
                        self.server.acknowledge_unknown_outcome()
                    if failed_send:
                        raise OSError("Write failed")

                self.server.channels["command"] = SimpleNamespace(send=send, close=lambda: None,
                    address=("127.0.0.1", 0), features=[], last_message_ns=0)
                command_id = str(failed_send)
                with self.assertRaisesRegex(EstunProtocolError, "ESTUN_COMMAND_OUTCOME_UNKNOWN"):
                    self.server.dispatch("safe_home", command_id=command_id, timeout=0)
                self.assertTrue(self.server.status()["outcome_unknown"])
                entries = self.server.acknowledge_unknown_outcome()
                self.assertEqual(entries[0]["command_id"], command_id)
                self.assertEqual(entries[0]["sequence"], sent[0]["sequence"])
                self.assertEqual(entries[0]["skill"], "safe_home")
                self.assertFalse(self.server.status()["outcome_unknown"])
                with self.assertRaisesRegex(EstunProtocolError, "ESTUN_SKILL_UNKNOWN$"):
                    self.server.dispatch("safe_home", command_id=command_id)
                self.assertEqual(len(sent), 1)
                self.server.channels["command"].codec = "bracket"
                with self.assertRaisesRegex(EstunProtocolError, "ESTUN_SKILL_UNKNOWN$"):
                    self.server.dispatch("safe_home", command_id=command_id)

    def test_v1_controller_unknown_is_acknowledged_and_stays_unknown(self):
        def send(command):
            self.server._message("command", {"schema": "SkillResult.v1",
                "command_id": command["command_id"], "state": "unknown"})

        self.server.channels["command"] = SimpleNamespace(send=send, close=lambda: None,
            address=("127.0.0.1", 0), features=[], last_message_ns=0)
        with self.assertRaisesRegex(EstunProtocolError, "ESTUN_SKILL_UNKNOWN$"):
            self.server.dispatch("safe_home", command_id="controller-unknown")
        self.assertTrue(self.server.status()["outcome_unknown"])
        entries = self.server.acknowledge_unknown_outcome()
        self.assertEqual(entries[0]["skill"], "safe_home")
        self.server._message("command", {"schema": "SkillResult.v1",
            "command_id": "controller-unknown", "state": "completed"})
        with self.assertRaisesRegex(EstunProtocolError, "ESTUN_SKILL_UNKNOWN$"):
            self.server.dispatch("safe_home", command_id="controller-unknown")


if __name__ == "__main__":
    unittest.main()
