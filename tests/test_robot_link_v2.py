"""Localhost protocol exchanges and socket-independent v2 session checks."""

import json
import math
import select
import socket
import threading
import time
import unittest
from unittest.mock import patch

from robot_planner.estun_socket import EstunSocketServer, EstunProtocolError, PROTOCOL
from robot_planner.link_codecs import parse_frame
from robot_planner.link_v2 import V2Session, telemetry_record
from tests.test_link_codecs import HELLO


BINDING = {"schema_version": 1, "joints": [
    {"name": f"joint{index}", "index": index, "sign": -1 if index == 1 else 1,
     "unit": "rad", "zero_offset": 0.1} for index in range(6)
]}


def status(poll=1, sequence=0, result=0, valid=64, detail=0):
    return (f"[2,{poll},{sequence},{result},{detail},{valid},1,2,42,2,5,1,2,3,4,5,6;"
            "0; 10,20,30,40,50,60,0,0,0,0,0,0,0,0,0,0;]").encode()


def wait_for(predicate, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        threading.Event().wait(0.01)
    raise AssertionError("Condition did not become true")


class Peer:
    def __init__(self, server, channel="command"):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        self.socket = socket.create_connection(listener.getsockname(), timeout=2)
        host, address = listener.accept()
        listener.close()
        self.thread = threading.Thread(target=server._connection, args=(host, address, channel), daemon=True)
        self.thread.start()
        self.buffer = b""

    def send(self, raw):
        self.socket.sendall(raw)

    def reply(self):
        while b"]" not in self.buffer:
            raw = self.socket.recv(4096)
            if not raw:
                raise AssertionError("Peer closed before replying")
            self.buffer += raw
        raw, self.buffer = self.buffer.split(b"]", 1)
        raw += b"]"
        values = [int(token) for token in raw[1:-1].split(b",")]
        if len(values) != 12 or len(raw) > 80:
            raise AssertionError("Reply violated frame contract")
        return values

    def close(self):
        try:
            self.socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.socket.close()
        self.thread.join(2)


class SessionTests(unittest.TestCase):
    def test_sequence_store_and_controller_floor(self):
        values = [3]
        store = (lambda: values[0], lambda value: values.__setitem__(0, value))
        session = V2Session(store)
        session.receive(parse_frame(HELLO.replace(b",0,0,0]", b",41,1,0]")))
        command = session.enqueue("uuid", "safe_home", {})
        self.assertEqual(command.sequence, 42)
        self.assertEqual(V2Session(store).sequence, 42)
        # A newer controller number arriving before write cannot complete the queued command.
        reply = session.receive(parse_frame(status(1, 100, 1)))
        self.assertEqual(int(reply.split(b",")[2]), 101)
        self.assertIsNone(command.result)
        session.written(reply)
        session.receive(parse_frame(status(2, 101, 1)))
        self.assertEqual(command.result["command_id"], "uuid")
        self.assertEqual(command.result["state"], "completed")

    def test_telemetry_validity_and_binding(self):
        frame = parse_frame(status(valid=64))
        record = telemetry_record(frame, BINDING, 11)
        self.assertAlmostEqual(record["positions"][1], -math.radians(20) + 0.1)
        self.assertEqual(record["names"], [joint["name"] for joint in BINDING["joints"]])
        self.assertEqual(record["controller_positions_deg"], [10, 20, 30, 40, 50, 60])
        self.assertIsNone(record["source_time_ns"])
        self.assertEqual(record["alarms"], ["CONTROLLER_STATUS_UNMAPPED"])
        self.assertEqual(record["controller_state"], "not_ready")
        self.assertEqual(record["mode"], "unknown")
        self.assertNotIn("active_tool_id", record)
        self.assertNotIn("controller_pose_raw", record)
        self.assertIsNone(telemetry_record(frame, None, 11))
        self.assertIsNone(telemetry_record(parse_frame(status(valid=0)), BINDING, 11))
        record = telemetry_record(parse_frame(status(valid=127)), BINDING, 11)
        self.assertEqual(record["controller_state"], "ready")
        self.assertEqual(record["mode"], "automatic")
        self.assertEqual(record["alarms"], ["CONTROLLER_ALARM_42"])
        self.assertEqual(record["active_tool_id"], 2)
        self.assertEqual(record["io"], {"dout": 5})
        self.assertEqual(record["controller_pose_raw"], {"xyz_mm": [1, 2, 3], "abc_deg": [4, 5, 6]})

    def test_wrong_poll_and_sequence_exhaustion(self):
        session = V2Session()
        session.receive(parse_frame(HELLO))
        with self.assertRaisesRegex(Exception, "ESTUN_TELEMETRY_SEQUENCE_INVALID"):
            session.receive(parse_frame(status(2)))
        session.sequence = 999999999
        with self.assertRaisesRegex(Exception, "ESTUN_COMMAND_SEQUENCE_EXHAUSTED"):
            session.enqueue("uuid", "safe_home", {})


class SocketTests(unittest.TestCase):
    def test_callbacks_blocked_by_dispatch_caller_do_not_block_replies(self):
        application_lock = threading.RLock()
        delivered = []
        expected = []
        entered = threading.Event()

        def event(kind, data):
            entered.set()
            with application_lock:
                delivered.append((kind, data))

        def telemetry(record):
            with application_lock:
                delivered.append(("telemetry", record))

        self.server.on_event = event
        self.server.on_telemetry = telemetry
        original_queue = self.server._queue_v2

        def queue(callback, *args):
            expected.append((args[0], args[1]) if callback == event else ("telemetry", args[0]))
            original_queue(callback, *args)

        self.server._queue_v2 = queue
        with application_lock:
            peer = self.peer()
            self.assertTrue(entered.wait(1))
            thread, outcome = self.dispatch(timeout=2)
            for poll, sequence, result in ((1, 0, 0), (2, 1, 1), (3, 1, 1)):
                if poll == 2:
                    time.sleep(0.05)
                started = time.monotonic()
                peer.send(status(poll, sequence, result))
                peer.reply()
                self.assertLess(time.monotonic() - started, 1)
            thread.join(1)
            self.assertFalse(thread.is_alive())
            self.assertEqual(outcome["result"]["state"], "completed")
            self.assertFalse(delivered)
        wait_for(lambda: len(delivered) == len(expected))
        self.assertEqual(delivered, expected)

    def test_callback_exception_does_not_stop_delivery(self):
        delivered = []

        def event(kind, data):
            delivered.append(kind)
            if kind == "first":
                raise RuntimeError("Application callback failure")

        self.server.on_event = event
        self.server._queue_v2(event, "first", {})
        self.server._queue_v2(event, "second", {})
        wait_for(lambda: delivered == ["first", "second"])

    def test_close_does_not_wait_for_blocked_callback(self):
        entered = threading.Event()
        release = threading.Event()

        def blocked(kind, data):
            entered.set()
            release.wait(5)

        self.server._queue_v2(blocked, "blocked", {})
        self.assertTrue(entered.wait(1))
        try:
            started = time.monotonic()
            self.server.close()
            self.assertLess(time.monotonic() - started, 1)
        finally:
            release.set()
        self.server.delivery_thread.join(1)
        self.assertFalse(self.server.delivery_thread.is_alive())

    def test_bounded_queue_drops_oldest_telemetry_before_events(self):
        entered = threading.Event()
        release = threading.Event()
        delivered = []

        def blocked():
            entered.set()
            release.wait(5)

        self.server.delivery_limit = 3
        self.server._queue_v2(blocked)
        self.assertTrue(entered.wait(1))
        self.server.on_telemetry = lambda record: delivered.append(record)
        self.server.on_event = lambda kind, data: delivered.append(kind)
        try:
            self.server._queue_v2(self.server.on_telemetry, 1)
            self.server._queue_v2(self.server.on_event, "event", {})
            self.server._queue_v2(self.server.on_telemetry, 2)
            self.server._queue_v2(self.server.on_telemetry, 3)
            self.assertEqual(len(self.server.delivery_queue), 3)
        finally:
            release.set()
        wait_for(lambda: len(delivered) == 3)
        self.assertEqual(delivered, ["event", 2, 3])

    def test_event_only_queue_overflow_preserves_accepted_events(self):
        entered = threading.Event()
        release = threading.Event()
        delivered = []

        def blocked():
            entered.set()
            release.wait(5)

        self.server.delivery_limit = 2
        self.server._queue_v2(blocked)
        self.assertTrue(entered.wait(1))
        self.server.on_event = lambda kind, data: delivered.append(kind)
        try:
            self.server._queue_v2(self.server.on_event, "first", {})
            self.server._queue_v2(self.server.on_event, "second", {})
            with self.assertRaisesRegex(EstunProtocolError, "ESTUN_APPLICATION_QUEUE_FULL"):
                self.server._queue_v2(self.server.on_event, "overflow", {})
            self.assertEqual(len(self.server.delivery_queue), 2)
        finally:
            release.set()
        wait_for(lambda: delivered == ["first", "second"])

    def test_reader_sequence_floor_is_saved_by_dispatch_caller(self):
        application_lock = threading.RLock()
        saved = []

        def save(sequence):
            with application_lock:
                saved.append(sequence)

        self.server.sequence_store = (lambda: 0, save)
        peer = self.peer(HELLO.replace(b",0,0,0]", b",41,1,0]"))
        outcome = {}
        with application_lock:
            # A HELLO floor must not call save from the reader.
            started = time.monotonic()
            peer.send(status(1, 41, 1))
            peer.reply()
            self.assertLess(time.monotonic() - started, 1)

        def dispatch():
            with application_lock:
                outcome["result"] = self.server.dispatch("safe_home", timeout=2)

        thread = threading.Thread(target=dispatch, daemon=True)
        thread.start()
        wait_for(lambda: self.server.v2.command is not None)
        peer.send(status(2, 100, 1))
        self.assertEqual(peer.reply()[0], 2)
        wait_for(lambda: self.server.persisted_sequence == 101)
        peer.send(status(3, 100, 1))
        self.assertEqual(peer.reply()[2], 101)
        peer.send(status(4, 101, 1))
        peer.reply()
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(outcome["result"]["state"], "completed")
        self.assertEqual(saved, [42, 101])

    def test_late_status_after_timeout_and_four_seconds_silence(self):
        peer = self.peer()
        thread, outcome = self.dispatch(timeout=0.2)
        peer.send(status(1))
        seq = peer.reply()[2]
        thread.join(1)
        self.assertEqual(outcome["error"], "ESTUN_SKILL_UNKNOWN")
        with self.assertRaisesRegex(EstunProtocolError, "ESTUN_STOP_NOT_DELIVERABLE"):
            self.server.dispatch("hold")
        self.assertFalse(select.select([peer.socket], [], [], 4)[0])
        peer.send(status(2, seq, 1))
        self.assertEqual(peer.reply()[0], 2)
        self.assertEqual(self.server.dispatch("safe_home", command_id="uuid")["state"], "completed")
        self.assertFalse(any(data.get("code") == "ESTUN_POLL_STALE" for _, data in self.events))
        thread, outcome = self.dispatch("next")
        peer.send(status(3, seq, 1))
        next_seq = peer.reply()[2]
        peer.send(status(4, next_seq, 1))
        peer.reply()
        thread.join(1)
        self.assertEqual(outcome["result"]["state"], "completed")

    def test_late_hello_failure_and_nonterminal_reports(self):
        peer = self.peer()
        thread, outcome = self.dispatch(timeout=0.2)
        peer.send(status(1))
        seq = peer.reply()[2]
        thread.join(1)
        for poll, number, result in ((2, seq, 3), (3, seq + 1, 1), (4, 0, 1), (5, seq, 0)):
            peer.send(status(poll, number, result))
            peer.reply()
            self.assertEqual(self.server.v2.completed["uuid"]["state"], "unknown")
        peer.close()
        wait_for(lambda: "command" not in self.server.channels)
        self.peer(HELLO.replace(b",0,0,0]", f",{seq},2,99]".encode()))
        with self.assertRaisesRegex(EstunProtocolError, "ESTUN_SKILL_FAILED"):
            self.server.dispatch("safe_home", command_id="uuid")
        wait_for(lambda: any(kind == "EstunSkillResult" and data["state"] == "failed"
                             for kind, data in self.events))

    def test_handshake_timeout_before_protocol_detection(self):
        with patch("robot_planner.estun_socket.HANDSHAKE_TIMEOUT_S", 0.1):
            peer = self.peer(None)
            self.assertEqual(peer.socket.recv(1), b"")
        wait_for(lambda: any(data.get("code") == "ESTUN_HANDSHAKE_TIMEOUT" for _, data in self.events))

    def test_status_hides_binding_and_disconnected_codec(self):
        self.assertNotIn("joint_binding", self.server.status())
        self.assertIsNone(self.server.status()["codec"])
        peer = self.peer()
        self.assertNotIn("joint_binding", self.server.status())
        peer.close()
        wait_for(lambda: "command" not in self.server.channels)
        self.assertIsNone(self.server.status()["codec"])

    def setUp(self):
        self.events = []
        self.telemetry = []
        self.server = EstunSocketServer(self.telemetry.append,
            lambda kind, data: self.events.append((kind, data)), motion_authorizer=lambda: True)
        self.server.config.update(joint_binding=BINDING)
        self.peers = []
        self.dispatches = []

    def tearDown(self):
        self.server.close()
        for peer in self.peers:
            peer.close()
        for thread, _ in self.dispatches:
            thread.join(2)
            self.assertFalse(thread.is_alive())

    def peer(self, hello=HELLO, channel="command"):
        peer = Peer(self.server, channel)
        self.peers.append(peer)
        if hello:
            peer.send(hello)
            self.assertEqual(peer.reply(), [1, 2] + [0] * 10)
        return peer

    def dispatch(self, command_id="uuid", skill="safe_home", timeout=2, params=None):
        outcome = {}

        def run():
            try:
                outcome["result"] = self.server.dispatch(skill, params=params, command_id=command_id, timeout=timeout)
            except EstunProtocolError as error:
                outcome["error"] = error.code

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.dispatches.append((thread, outcome))
        wait_for(lambda: self.server.v2.command is not None or outcome)
        return thread, outcome

    def test_pick_parameters_from_configuration_reach_socket(self):
        model_frame = {"model_id": "estun.er7-910-mi", "version": "0.1.3"}
        with patch.object(self.server, "restart"):
            self.server.configure({
                "adapter": "estun_socket", "controller": {"listen_enabled": False},
                "joint_binding": BINDING, "pick_model_frame": model_frame,
            })
        peer = self.peer(b"[1,2,7910,12,3,0,0,0]")
        params = {
            "position_base_m": [0.2388703, 0.3906311, 0.4187373],
            "orientation_xyzw": [0, 0, 0, 1], "approach_m": 0.1,
            "grasp_offset_m": [0, 0, 0], "candidate_id": "candidate-1",
        }
        thread, outcome = self.dispatch(skill="approach_pick", params=params)
        peer.send(status(1))
        self.assertEqual(peer.reply(), [3, 1, 1, 3, 39063, -23887, 41874, 0, 0, 0, 10000, 0])
        peer.send(status(2, 1, 1))
        self.assertEqual(peer.reply()[0], 2)
        thread.join(1)
        self.assertEqual(outcome["result"]["state"], "completed")
        self.assertEqual(outcome["result"]["command_id"], "uuid")

    def test_split_frames_coalesced_status_and_derived_status(self):
        peer = self.peer(hello=None)
        peer.send(HELLO[:5])
        self.assertFalse(select.select([peer.socket], [], [], 0.1)[0])
        peer.send(HELLO[5:] + status(1) + status(2))
        self.assertEqual(peer.reply()[0], 1)
        self.assertEqual(peer.reply()[:2], [2, 1])
        self.assertEqual(peer.reply()[:2], [2, 2])
        wait_for(lambda: len(self.telemetry) == 2)
        snapshot = self.server.status()
        self.assertEqual(snapshot["codec"], "bracket")
        self.assertEqual(snapshot["protocol"], "RobotPlanner.Link.v2")
        self.assertTrue(snapshot["ready"])
        self.assertTrue(snapshot["channels"]["telemetry"]["connected"])
        self.assertEqual(snapshot["channels"]["command"]["features"], ["taught_poses_v1"])
        self.assertFalse(select.select([peer.socket], [], [], 0.1)[0])

    def test_dispatch_completion_exact_number_and_idempotency(self):
        peer = self.peer()
        thread, outcome = self.dispatch()
        self.assertFalse(select.select([peer.socket], [], [], 0.1)[0])
        peer.send(status(1))
        reply = peer.reply()
        self.assertEqual(reply[:4], [3, 1, 1, 8])
        peer.send(status(2, 2, 1))
        self.assertEqual(peer.reply()[:2], [2, 2])
        self.assertNotIn("result", outcome)
        peer.send(status(3, 1, 1))
        self.assertEqual(peer.reply()[:2], [2, 3])
        thread.join(1)
        self.assertEqual(outcome["result"]["command_id"], "uuid")
        connected = next(data for kind, data in self.events if kind == "EstunSocketConnected")
        self.assertEqual({key: connected[key] for key in
                          ("protocol", "codec", "program_rev", "robot_code", "features")},
                         {"protocol": "RobotPlanner.Link.v2", "codec": "bracket", "program_rev": 11,
                          "robot_code": 7910, "features": ["taught_poses_v1"]})
        dispatched = next(data for kind, data in self.events if kind == "EstunSkillDispatched")
        self.assertEqual(dispatched["sequence"], 1)
        self.assertEqual(self.server.dispatch("safe_home", command_id="uuid"), outcome["result"])
        peer.send(status(4, 1, 1))
        self.assertEqual(peer.reply()[0], 2)

    def test_failure_and_unknown_match_v1_codes(self):
        for result, code in ((2, "ESTUN_SKILL_FAILED"), (3, "ESTUN_SKILL_UNKNOWN")):
            with self.subTest(result=result):
                peer = self.peer()
                thread, outcome = self.dispatch(f"uuid{result}")
                peer.send(status(1))
                seq = peer.reply()[2]
                peer.send(status(2, seq, result, detail=99))
                self.assertEqual(peer.reply()[0], 2)
                thread.join(1)
                self.assertEqual(outcome["error"], code)
                peer.close()
                wait_for(lambda: "command" not in self.server.channels)

    def test_reconnect_resolves_sent_command_without_resend(self):
        peer = self.peer()
        thread, outcome = self.dispatch(timeout=5)
        peer.send(status(1))
        seq = peer.reply()[2]
        peer.close()
        wait_for(lambda: "command" not in self.server.channels)
        self.assertTrue(thread.is_alive())
        peer = self.peer(HELLO.replace(b",0,0,0]", f",{seq},1,0]".encode()))
        thread.join(1)
        self.assertEqual(outcome["result"]["state"], "completed")
        peer.send(status(1, seq, 1))
        self.assertEqual(peer.reply()[0], 2)

    def test_disconnect_before_write_is_not_sent(self):
        peer = self.peer()
        thread, outcome = self.dispatch()
        peer.close()
        thread.join(1)
        self.assertEqual(outcome["error"], "ESTUN_COMMAND_NOT_SENT")
        self.assertIsNone(self.server.v2.command)
        self.assertFalse(self.server.uncertain)

    def test_silent_running_skill_and_stop(self):
        peer = self.peer()
        thread, outcome = self.dispatch(timeout=8)
        peer.send(status(1))
        seq = peer.reply()[2]
        with self.assertRaisesRegex(EstunProtocolError, "ESTUN_STOP_NOT_DELIVERABLE"):
            self.server.dispatch("stop")
        with self.assertRaisesRegex(EstunProtocolError, "ESTUN_STOP_NOT_DELIVERABLE"):
            self.server.dispatch("hold")
        self.assertFalse(select.select([peer.socket], [], [], 5.1)[0])
        self.assertTrue(thread.is_alive())
        peer.send(status(2, seq, 1))
        self.assertEqual(peer.reply()[0], 2)
        thread.join(1)
        self.assertEqual(outcome["result"]["state"], "completed")

    def test_idle_poll_stale_sends_nothing(self):
        peer = self.peer()
        self.assertTrue(select.select([peer.socket], [], [], 4)[0])
        self.assertEqual(peer.socket.recv(1), b"")
        wait_for(lambda: any(data.get("code") == "ESTUN_POLL_STALE" for _, data in self.events))

    def test_bad_handshake_wrong_robot_and_telemetry_port(self):
        for hello, channel, robot_code, code in (
            (HELLO.replace(b"1,2,", b"1,3,"), "command", None, "ESTUN_HANDSHAKE_REJECTED"),
            (HELLO, "command", 123, "ESTUN_ROBOT_ID_MISMATCH"),
            (HELLO, "telemetry", None, "ESTUN_HANDSHAKE_REJECTED"),
        ):
            with self.subTest(channel=channel, code=code):
                self.server.config["robot_code"] = robot_code
                peer = self.peer(None, channel)
                peer.send(hello)
                self.assertEqual(peer.socket.recv(1), b"")
                wait_for(lambda: any(data.get("code") == code for _, data in self.events))
                peer.close()

    def test_missing_binding_event_once_and_frame_sample_limit(self):
        self.server.config["joint_binding"] = None
        peer = self.peer()
        for poll in range(1, 25):
            peer.send(status(poll))
            self.assertEqual(peer.reply()[0], 2)
        wait_for(lambda: len([1 for kind, _ in self.events if kind == "EstunLinkFrameSample"]) == 40)
        self.assertEqual(len([1 for kind, _ in self.events if kind == "EstunLinkTelemetryUnavailable"]), 1)
        self.assertFalse(self.telemetry)
        peer.send(b"[bad]")
        self.assertEqual(peer.socket.recv(1), b"")
        wait_for(lambda: any(kind == "EstunLinkFrameSample" and data["malformed"]
                             and data["raw"] == "[bad]" for kind, data in self.events))
        self.assertEqual(len([1 for kind, data in self.events if kind == "EstunLinkFrameSample"
                              and data["raw"] == "[bad]"]), 1)

    def test_parameters_without_capability_send_nothing(self):
        peer = self.peer()
        params = {"position_base_m": [0, 0, 0], "orientation_xyzw": [0, 0, 0, 1],
                  "approach_m": 0.1, "grasp_offset_m": [0, 0, 0], "candidate_id": "part"}
        with self.assertRaisesRegex(EstunProtocolError, "ESTUN_SKILL_PARAMS_UNSUPPORTED"):
            self.server.dispatch("approach_pick", params)
        self.assertFalse(select.select([peer.socket], [], [], 0.1)[0])
        self.assertIsNone(self.server.v2.command)

    def test_v1_handshake_and_skill_on_same_server(self):
        peer = self.peer()
        peer.close()
        wait_for(lambda: "command" not in self.server.channels)
        peer = self.peer(None)
        peer.send(json.dumps({"schema": PROTOCOL, "type": "hello", "channel": "command",
                              "features": [], "robot_id": "ESTUN-ER7"}).encode() + b"\n")
        reader = peer.socket.makefile("rb")
        try:
            self.assertEqual(json.loads(reader.readline())["type"], "hello_ack")
            outcome = {}

            def dispatch_v1():
                outcome["result"] = self.server.dispatch("safe_home", command_id="v1", timeout=2)

            thread = threading.Thread(target=dispatch_v1)
            thread.start()
            command = json.loads(reader.readline())
            self.assertEqual(command["schema"], "SkillCommand.v1")
            self.assertEqual(command["command_id"], "v1")
            peer.send(json.dumps({"schema": "SkillResult.v1", "command_id": "v1",
                                  "state": "completed"}).encode() + b"\n")
            thread.join(1)
            self.assertEqual(outcome["result"]["state"], "completed")
            self.assertEqual(self.server.status()["codec"], "json")
        finally:
            reader.close()

    def test_robot_code_config_validation(self):
        self.assertNotIn("robot_code", self.server.validate_controller_config({}))
        self.assertEqual(self.server.validate_controller_config({"robot_code": 7910})["robot_code"], 7910)
        for value in (True, "7910", 7910.0):
            with self.assertRaisesRegex(EstunProtocolError, "INVALID_CONTROLLER_ROBOT_CODE"):
                self.server.validate_controller_config({"robot_code": value})
